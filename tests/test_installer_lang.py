# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""The production installer picks one qualified language when it runs."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import pty
import re
import select
import shutil
import subprocess
import tempfile
import time
import unittest

from tests.install_test_helpers import HermeticInstallerTestCase, write_path_stub
from tests.test_install_prerequisites import restricted_path

from solstone_platform.installer_strings import (
    ENGLISH_CATALOG,
    QUALIFIED_LOCALES,
    REFERENCE,
    emit_runtime_messages,
    fresh_locale_messages,
    number_runtime_calls,
    message_command,
    parse_pattern,
    quote_shell_arg,
    read_catalog,
    reject_embedded_newlines,
    read_locale_catalog,
    render_installer_strings,
    rewrite_printf_calls,
    rewrite_runtime_calls,
    update_source_lock,
)
from solstone_platform import packed_text
from solstone_platform.packed_text import unpack_text
from solstone_platform.refusals import Refusal
from tools.build_installer import build_installer, install_hint_block

REPO_ROOT = Path(__file__).resolve().parent.parent
HINT_SHA256 = "04cfc9ebb8d4a4c5f786399b50a8582d7f197d26b9cdd06543a3be78d412842e"
SETSID = shutil.which("setsid")

# One tag in, one packaged tag out. Encoding and @modifier are already stripped
# by the matcher before these comparisons, and the cases below include both.
MATCHES = {
    "te": "te",
    "TE": "te",
    "  te  ": "te",
    "te_IN.UTF-8": "te",
    "te-IN": "te",
    "es": "es-419",
    "es-ES": "es-419",
    "es-MX": "es-419",
    "es-419": "es-419",
    "es-JP": "es-419",
    "es-Latn": "es-419",
    "es_AR.UTF-8": "es-419",
    "es-1996": "en-US",
    "es-ES-1996": "en-US",
    "fr-CA": "fr",
    "fr_FR.UTF-8": "fr",
    "de": "de",
    "de-AT": "de",
    "de_DE.UTF-8": "de",
    "de_DE.UTF-8@euro": "de",
    "de,fr": "en-US",
    "de;q=0.9": "en-US",
    "zh-TW,zh-CN;q=0.8": "en-US",
    "hi-IN": "hi",
    "hi-Latn": "en-US",
    "it-IT": "it",
    "th-TH": "th",
    "my-MM": "my",
    "zh": "zh-Hans",
    "zh-CN": "zh-Hans",
    "zh-SG": "zh-Hans",
    "zh-MY": "zh-Hans",
    "zh-Hans": "zh-Hans",
    "zh-Hans-CN": "zh-Hans",
    "zh-Hans-HK": "zh-Hans",
    "zh_CN": "zh-Hans",
    "zh_SG.UTF-8": "zh-Hans",
    "zh-TW": "en-US",
    "zh-HK": "en-US",
    "zh-MO": "en-US",
    "zh-Hant": "en-US",
    "zh-Hant-TW": "en-US",
    "zh-Hant-HK": "en-US",
    "zh-Latn": "en-US",
    "en-US": "en-US",
    "en_US.UTF-8": "en-US",
    "en": "en-US",
    "en-GB": "en-US",
    "C": "en-US",
    "POSIX": "en-US",
    "c.utf-8": "en-US",
    "C.UTF-8": "en-US",
    "": "en-US",
    "*": "en-US",
    "und": "en-US",
    "pt": "pt-BR",
    "pt-BR": "pt-BR",
    "pt-PT": "pt-BR",
    "pt-AO": "pt-BR",
    "pt-Latn-BR": "pt-BR",
    "pt_BR.UTF-8": "pt-BR",
    "pt_PT.UTF-8": "pt-BR",
    "pt-Cyrl": "en-US",
    "id": "id",
    "id-ID": "id",
    "id-Latn-ID": "id",
    "id_ID.UTF-8": "id",
    "in": "id",
    "in_ID": "id",
    "id-Arab": "en-US",
    "ms_MY.UTF-8": "en-US",
    "ja": "ja",
    "ja-JP": "ja",
    "ja-Jpan-JP": "ja",
    "ja_JP.UTF-8": "ja",
    "ja-Latn": "en-US",
    "ko": "ko",
    "ko-KR": "ko",
    "ko-Kore-KR": "ko",
    "ko_KR.UTF-8": "ko",
    "ko-Latn": "en-US",
    "mr": "mr",
    "mr-IN": "mr",
    "mr-Deva-IN": "mr",
    "mr_IN.UTF-8": "mr",
    "mr-Latn": "en-US",
    "kok-IN": "en-US",
    "vi": "vi",
    "vi-VN": "vi",
    "vi-Latn-VN": "vi",
    "vi_VN.UTF-8": "vi",
    "vi-Hani": "en-US",
    "tr": "en-US",
}


def speak(pieces, *args):
    return "".join(args[piece - 1] if isinstance(piece, int) else piece for piece in pieces)


def fields(text):
    found = {}
    for line in text.replace("\r", "").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            found[key] = value
    return found


def capture(argv, env, *, terminal, detach_stderr=False, devnull_stdin=False, timeout=20):
    """Run argv. A terminal is a pty; without one, a new session so /dev/tty fails."""
    if not terminal:
        command = [SETSID, *argv] if SETSID else argv
        proc = subprocess.run(
            command,
            env=env,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            start_new_session=SETSID is None,
        )
        return proc.returncode, proc.stdout.replace("\r", ""), proc.stderr.replace("\r", "")
    pid, master = pty.fork()
    if pid == 0:
        if devnull_stdin:
            fd = os.open("/dev/null", os.O_RDONLY)
            os.dup2(fd, 0)
            os.close(fd)
        if detach_stderr:
            fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(fd, 2)
            os.close(fd)
        os.execvpe(argv[0], argv, env)
    chunks = bytearray()
    status = None
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], 0.1)
            if ready:
                try:
                    data = os.read(master, 4096)
                except OSError:
                    data = b""
                if not data and status is not None:
                    break
                chunks.extend(data)
            waited, status = os.waitpid(pid, os.WNOHANG)
            if waited == pid:
                while True:
                    ready, _, _ = select.select([master], [], [], 0)
                    if not ready:
                        break
                    try:
                        data = os.read(master, 4096)
                    except OSError:
                        break
                    if not data:
                        break
                    chunks.extend(data)
                break
        else:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
            raise AssertionError("timed out\n" + chunks.decode(errors="replace"))
    finally:
        os.close(master)
    return os.waitstatus_to_exitcode(status), chunks.decode(errors="replace").replace("\r", ""), ""


def _message_lines(script: str) -> dict[str, int]:
    marker = "<<'SOLSTONE_PACK_IDS'\n"
    start = script.index(marker) + len(marker)
    end = script.index("\nSOLSTONE_PACK_IDS\n", start)
    return {key: number for number, key in enumerate(script[start:end].split("\n"), start=1)}


def _packed_languages(script: str) -> dict[str, str]:
    found = re.findall(r"_sol_pack_load <<'(SOLSTONE_PACK_\w+)'\n(.*?)\n\1\n", script, re.DOTALL)
    return {name.removeprefix("SOLSTONE_PACK_").replace("_", "-"): body for name, body in found}


def _reader_without_payloads(script: str) -> str:
    start = script.index("# packed-reader-start\n")
    end = script.index("# packed-reader-end\n")
    kept = []
    skipping = None
    for line in script[start:end].split("\n"):
        if skipping is not None:
            if line == skipping:
                skipping = None
            continue
        if "<<'" in line:
            skipping = line.split("<<'", 1)[1].split("'", 1)[0]
            continue
        kept.append(line)
    return "\n".join(kept)


def locale_path(directory, charmap):
    write_path_stub(
        directory,
        "locale",
        "if [ \"$1\" = charmap ]; then printf '%s\\n' \"" + charmap + "\"; exit 0; fi\nexit 0\n",
    )
    return str(directory)


class TestMessageData(unittest.TestCase):
    def test_a_tty_write_drops_its_language_assignment(self):
        menu = '    printf "@{installer-solstone-for-linux:p}@" > /dev/tty'
        self.assertEqual(
            rewrite_printf_calls(menu),
            "    (SOLSTONE_LANG=$SOLSTONE_HUMAN_LANG solstone_msg installer-solstone-for-linux > /dev/tty)",
        )
        choice = '        printf "@{installer-is-not-one-of-the-choices:p ["%s"]}@" "$choice" > /dev/tty'
        self.assertEqual(
            rewrite_printf_calls(choice),
            '        (SOLSTONE_LANG=$SOLSTONE_HUMAN_LANG solstone_msg installer-is-not-one-of-the-choices "$choice" > /dev/tty)',
        )
        catalogue = '            printf "@{installer-solstone-platform-catalogue:p}@"'
        self.assertEqual(
            rewrite_printf_calls(catalogue),
            "            solstone_msg installer-solstone-platform-catalogue",
        )

    def test_nested_command_substitutions_keep_their_quotes(self):
        line = (
            'report_exit "refusal" "$rmp_code" "@{installer-and-nothing-was-changed-to-fix-then:d '
            '["$rmp_missing", "$rmp_found", "$rmp_purpose", "$(install_hint \\"$rmp_package\\" \\"$(os_release_path)\\")"]}@"'
        )
        self.assertEqual(
            rewrite_runtime_calls(line),
            'report_exit "refusal" "$rmp_code" "$(solstone_msg installer-and-nothing-was-changed-to-fix-then '
            '"$rmp_missing" "$rmp_found" "$rmp_purpose" "$(install_hint "$rmp_package" "$(os_release_path)")")"',
        )
        expr = '$(install_hint "$rmp_package" "$(os_release_path)")'
        self.assertEqual(quote_shell_arg(expr), f'"{expr}"')

    def test_a_body_with_shell_metacharacters_is_shown_and_not_run(self):
        body = "it's \"quoted\" $HOME `date` \\ 100% $(exit 9)"
        script = "\n".join([
            "SOLSTONE_LANG=en-US",
            "solstone_msg() {",
            "    SOLSTONE_MSG_ID=$1",
            "    shift",
            '    case "${SOLSTONE_LANG:-en-US}:$SOLSTONE_MSG_ID" in',
            "    *:installer-example)",
            "        " + message_command([body]),
            "        return ;;",
            "    esac",
            "}",
            "solstone_msg installer-example",
            "printf '\\n%s\\n' \"$?\"",
        ])
        proc = subprocess.run(["sh", "-c", script], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, body + "\n0\n")

    def test_a_body_of_command_substitution_does_not_exit(self):
        body = "$(exit 9)"
        script = "\n".join([
            "SOLSTONE_LANG=en-US",
            "solstone_msg() {",
            "    SOLSTONE_MSG_ID=$1",
            "    shift",
            '    case "${SOLSTONE_LANG:-en-US}:$SOLSTONE_MSG_ID" in',
            "    *:installer-example)",
            "        " + message_command([body]),
            "        return ;;",
            "    esac",
            "}",
            "solstone_msg installer-example",
        ])
        proc = subprocess.run(["sh", "-c", script], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, body)

    def test_a_trap_body_with_a_quote_and_a_command_is_data(self):
        body = "it's $(exit 9)"
        script = "\n".join([
            "SOLSTONE_LANG=en-US",
            "solstone_msg() {",
            "    SOLSTONE_MSG_ID=$1",
            "    shift",
            '    case "${SOLSTONE_LANG:-en-US}:$SOLSTONE_MSG_ID" in',
            "    *:installer-example)",
            "        " + message_command([body]),
            "        return ;;",
            "    esac",
            "}",
            "trap 'printf %s \"$(solstone_msg installer-example)\"' USR1",
            "kill -USR1 $$",
        ])
        syntax = subprocess.run(["sh", "-n", "-c", script], capture_output=True, text=True)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)
        proc = subprocess.run(["sh", "-c", script], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, body)

    def test_a_brace_in_a_default_does_not_end_the_expansion(self):
        script = "\n".join([
            "SOLSTONE_LANG=en-US",
            "solstone_msg() {",
            "    SOLSTONE_MSG_ID=$1",
            "    shift",
            '    case "${SOLSTONE_LANG:-en-US}:$SOLSTONE_MSG_ID" in',
            "    *:installer-example)",
            "        " + message_command(["a}b $(exit 9)"]),
            "        return ;;",
            "    esac",
            "}",
            "unset unset_var",
            'x=${unset_var:-$(solstone_msg installer-example)}',
            'printf %s "$x"',
        ])
        proc = subprocess.run(["sh", "-c", script], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "a}b $(exit 9)")

    def test_a_guarded_message_stays_on_the_failing_command(self):
        source = (
            'mkdir "$dir" || macos_refuse mount-failed '
            '"@{installer-could-not-prepare-a-mount-point-for:d ["$name"]}@"'
        )
        rewritten = rewrite_runtime_calls(source)
        self.assertEqual(
            rewritten,
            'mkdir "$dir" || macos_refuse mount-failed '
            '"$(solstone_msg installer-could-not-prepare-a-mount-point-for "$name")"',
        )
        self.assertNotIn("_sol_m", rewritten)

    def test_a_direct_write_keeps_the_trailing_newline_a_substitution_strips(self):
        script = "\n".join([
            "SOLSTONE_LANG=en-US",
            "solstone_msg() {",
            "    SOLSTONE_MSG_ID=$1",
            "    shift",
            '    case "${SOLSTONE_LANG:-en-US}:$SOLSTONE_MSG_ID" in',
            "    *:installer-example)",
            "        " + message_command(["line\n"]),
            "        return ;;",
            "    esac",
            "}",
            'solstone_msg installer-example > "$1"',
            'captured=$(solstone_msg installer-example)',
            'printf %s "$captured" > "$2"',
        ])
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            direct = Path(tmp) / "direct"
            captured = Path(tmp) / "captured"
            proc = subprocess.run(["sh", "-c", script, "sh", str(direct), str(captured)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(direct.read_bytes(), b"line\n")
            self.assertEqual(captured.read_bytes(), b"line")

    def test_a_runtime_translation_cannot_add_a_newline_to_a_one_line_message(self):
        with self.assertRaisesRegex(Refusal, "must fit on one line"):
            reject_embedded_newlines({"installer-example": ["line\nbreak"]}, {"installer-example"})
        reject_embedded_newlines({"installer-example": ["line\nbreak"]}, set())

    def test_a_newline_is_rejected_where_the_context_rejects_one(self):
        catalog = {"installer-example": ["line\nbreak"]}
        with self.assertRaisesRegex(Refusal, "must fit on one line"):
            render_installer_strings(
                '"@{installer-example:d}@"', catalog, pseudo_locale=False, require_all=True,
            )
        rendered = render_installer_strings(
            'printf "@{installer-example:p}@"', catalog, pseudo_locale=False, require_all=True,
        )
        self.assertIn("line", rendered)

    def test_a_grammar_message_need_not_start_with_neither(self):
        rendered = render_installer_strings(
            '"@{installer-example:g ["curl"]}@"',
            {"installer-example": parse_pattern("found { $arg1 } beside wget", "example")},
            pseudo_locale=False,
            require_all=True,
        )
        self.assertIn("found curl beside wget", rendered)
        embedded = emit_runtime_messages(
            {"installer-example": ["found ", 1]},
            {"te": {"installer-example": ["కనబడింది ", 1]}},
        )
        self.assertIn("కనబడింది ", embedded)
        self.assertNotIn("te:installer-example", embedded)
        proc = subprocess.run(
            ["sh", "-c", embedded + "\nSOLSTONE_LANG=te\nsolstone_msg installer-example curl\n"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "కనబడింది curl")

    def test_a_newline_stays_inside_its_sentence_and_arguments_follow_the_translation(self):
        english = {
            "installer-first": ["\nsolstone for linux:\n"],
            "installer-second": ["plain"],
            "installer-third": [1, " then ", 2],
        }
        telugu = {
            "installer-first": ["\nlinux కోసం solstone:\n"],
            "installer-second": ["తెలుగు"],
            "installer-third": [2, " then ", 1],
        }
        script = emit_runtime_messages(english, {"te": telugu})
        script += (
            "SOLSTONE_LANG=te\n"
            "solstone_msg installer-first\n"
            "printf '%s' '---'\n"
            "solstone_msg installer-second\n"
            "printf '%s' '---'\n"
            "solstone_msg installer-third AAA BBB\n"
            "printf '%s' '---'\n"
            "SOLSTONE_LANG=nope\n"
            "solstone_msg installer-second\n"
            "printf '%s' '---'\n"
            "unset SOLSTONE_LANG\n"
            "solstone_msg installer-third AAA BBB\n"
        )
        proc = subprocess.run(["sh", "-c", script], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            proc.stdout,
            "\nlinux కోసం solstone:\n---తెలుగు---BBB then AAA---plain---AAA then BBB",
        )

    def test_packed_text_is_printed_and_not_executed(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            marker = str(Path(tmp) / "pwned")
            literal = f"it's 100% `touch {marker}` $(touch {marker}) "
            script = emit_runtime_messages(
                {"installer-danger": [literal, 1]},
                {},
            )
            script += "solstone_msg installer-danger MID\n"
            proc = subprocess.run(["sh", "-c", script], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, literal + "MID")
            self.assertFalse((Path(tmp) / "pwned").exists())

    def test_a_packed_line_cannot_close_the_heredoc(self):
        with self.assertRaisesRegex(Refusal, "heredoc delimiter"):
            emit_runtime_messages({"installer-example": ["before\nSOLSTONE_PACK_en_US"]}, {})
        with self.assertRaisesRegex(Refusal, "heredoc delimiter"):
            emit_runtime_messages({"installer-example": ["before\nSOLSTONE_PACK_en_US\nafter"]}, {})

    def test_a_shorter_message_id_is_not_a_prefix_of_a_longer_one(self):
        numbered = number_runtime_calls(
            "solstone_msg installer-a\nsolstone_msg installer-a-long\n"
            'solstone_msg "$SOLSTONE_TEST_SHOW" "$@"',
            ["installer-a", "installer-a-long"],
        )
        self.assertEqual(
            numbered,
            "solstone_msg 1\nsolstone_msg 2\n" 'solstone_msg "$SOLSTONE_TEST_SHOW" "$@"',
        )
        with self.assertRaisesRegex(Refusal, "not a runtime message"):
            number_runtime_calls("solstone_msg installer-usage", ["installer-a"])

    def test_a_parameter_default_still_escapes_a_brace_on_the_preview_path(self):
        rendered = render_installer_strings(
            '"${4:-@{installer-example:b}@}"',
            {"installer-example": ["a}b"]},
            pseudo_locale=False,
            require_all=True,
        )
        self.assertIn(r"a\}b", rendered)


class TestInstallerLanguage(HermeticInstallerTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir="/var/tmp")
        cls.work = Path(cls.tmp.name)
        cls.dev = cls.work / "install-dev.sh"
        cls.production = cls.work / "install.sh"
        build_installer(REPO_ROOT, cls.dev)
        build_installer(REPO_ROOT, cls.production, is_production=True)
        cls.lines = _message_lines(cls.production.read_text(encoding="utf-8"))
        for path in (cls.dev, cls.production):
            proc = subprocess.run(["sh", "-n", str(path)], capture_output=True, text=True)
            if proc.returncode != 0:
                raise AssertionError(f"{path}: {proc.stderr}")
        cls.debian = cls.work / "debian-os-release"
        cls.debian.write_text("ID=debian\n", encoding="utf-8")
        cls.english = read_catalog(REPO_ROOT / ENGLISH_CATALOG)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def match(self, tag):
        env = os.environ.copy()
        env["SOLSTONE_TEST_MATCH"] = tag
        proc = subprocess.run([str(self.dev)], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), MATCHES[tag])

    def test_one_tag_matches_the_packaged_languages(self):
        for tag in MATCHES:
            with self.subTest(tag=tag):
                self.match(tag)

    def probe(self, extra, *, terminal=True, detach_stderr=False, devnull_stdin=False, path=None):
        env = os.environ.copy()
        env.pop("LC_ALL", None)
        env.pop("LC_CTYPE", None)
        env.pop("LC_MESSAGES", None)
        env.pop("SOLSTONE_INSTALL_LANG", None)
        env.update(extra)
        env["SOLSTONE_TEST_LANG_PROBE"] = "1"
        if path is not None:
            env["PATH"] = path
        code, out, err = capture(
            [str(self.dev)],
            env,
            terminal=terminal,
            detach_stderr=detach_stderr,
            devnull_stdin=devnull_stdin,
        )
        self.assertEqual(code, 0, out + err)
        return fields(out), env

    def test_the_first_nonempty_language_source_wins(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            path = locale_path(Path(tmp), "UTF-8") + ":" + os.environ["PATH"]
            cases = (
                ({"SOLSTONE_INSTALL_LANG": "en-US", "LC_ALL": "te_IN.UTF-8", "LANG": "de"}, "en-US"),
                ({"SOLSTONE_INSTALL_LANG": "", "LC_ALL": "es_AR.UTF-8", "LC_MESSAGES": "de", "LANG": "fr"}, "es-419"),
                ({"LC_MESSAGES": "fr_FR.UTF-8", "LANG": "de"}, "fr"),
                ({"LANG": "es_AR.UTF-8"}, "es-419"),
                ({"LANG": "de"}, "de"),
                ({"LANG": "zh_SG.UTF-8"}, "zh-Hans"),
                ({"LANG": "zh-Hans-HK"}, "zh-Hans"),
                ({"LANG": "zh-Hant-HK"}, "en-US"),
                ({"LANG": "hi-Latn"}, "en-US"),
                ({"LANG": "de_DE.UTF-8@euro"}, "de"),
                ({"LANG": "zh-TW"}, "en-US"),
                ({"LANG": "TE"}, "te"),
            )
            for extra, tag in cases:
                with self.subTest(extra=extra):
                    found, parent = self.probe(extra, path=path)
                    self.assertEqual(found["tag"], tag)
                    self.assertEqual(found["exported"], "no")
                    self.assertEqual(found["child_install_lang"], "no")
                    self.assertEqual(found["lang"], parent.get("LANG", ""))
                    self.assertEqual(found["lc_all"], parent.get("LC_ALL", ""))

    def test_english_when_utf8_or_a_terminal_is_unavailable(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            utf8 = locale_path(root / "utf8", "UTF-8") + ":" + os.environ["PATH"]
            latin = locale_path(root / "latin", "ISO-8859-1") + ":" + os.environ["PATH"]
            blank = locale_path(root / "blank", "") + ":" + os.environ["PATH"]
            absent = root / "absent"
            absent.mkdir()
            for name in ("sh", "tr", "env", "grep"):
                (absent / name).symlink_to(shutil.which(name))
            # Real locale: C is not UTF-8, C.UTF-8 is, and a missing tty wins over both.
            found, _ = self.probe(
                {"LC_ALL": "C", "SOLSTONE_INSTALL_LANG": "te"},
                terminal=True,
            )
            self.assertEqual(found["tag"], "en-US")
            found, _ = self.probe(
                {"LC_ALL": "C.UTF-8", "SOLSTONE_INSTALL_LANG": "te"},
                terminal=True,
            )
            self.assertEqual(found["tag"], "te")
            found, _ = self.probe(
                {"LC_ALL": "C.UTF-8", "SOLSTONE_INSTALL_LANG": "te"},
                terminal=False,
            )
            self.assertEqual(found["tag"], "en-US")
            # A non-empty charmap that is not UTF-8 loses even when the tag says UTF-8.
            found, _ = self.probe(
                {"LC_ALL": "C.UTF-8", "SOLSTONE_INSTALL_LANG": "te"},
                path=latin,
            )
            self.assertEqual(found["tag"], "en-US")
            # No charmap output: the environment string decides, and the tag is still matched.
            found, _ = self.probe({"LANG": "de_DE.UTF-8@euro"}, path=blank)
            self.assertEqual(found["tag"], "de")
            found, _ = self.probe({"LANG": "de"}, path=blank)
            self.assertEqual(found["tag"], "en-US")
            found, _ = self.probe({"LANG": "de.UTF-8"}, path=str(absent))
            self.assertEqual(found["tag"], "de")
            found, _ = self.probe({"LANG": "de"}, path=str(absent))
            self.assertEqual(found["tag"], "en-US")
            # Piped stdin, stderr not a terminal, and /dev/tty still a terminal.
            found, _ = self.probe(
                {"LC_ALL": "C.UTF-8", "SOLSTONE_INSTALL_LANG": "te"},
                path=utf8,
                detach_stderr=True,
                devnull_stdin=True,
            )
            self.assertEqual(found["tag"], "te")

    def show(self, key, args, locale):
        env = os.environ.copy()
        env["SOLSTONE_TEST_SHOW"] = key
        env["SOLSTONE_INSTALL_LANG"] = locale
        proc = subprocess.run([str(self.dev), *args], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout

    def test_placeables_follow_the_translation_order(self):
        cases = (
            ("de", "installer-installed-package-version-is-newer-than-candidate", ("AAA", "BBB", "CCC")),
            ("es-419", "installer-installed-package-version-is-newer-than-candidate", ("AAA", "BBB", "CCC")),
            ("it", "installer-installed-package-version-is-newer-than-candidate", ("AAA", "BBB", "CCC")),
            ("te", "installer-http-status-from", ("one", "two", "three")),
        )
        for locale, key, args in cases:
            with self.subTest(locale=locale, key=key):
                catalog = read_locale_catalog(REPO_ROOT, locale)
                self.assertEqual(self.show(key, args, locale), speak(catalog[key], *args))
                english_order = speak(self.english[key], *args)
                if catalog[key] != self.english[key]:
                    self.assertNotEqual(self.show(key, args, locale), english_order)

    def test_menu_headers_and_the_receipt_line_keep_their_newlines(self):
        self.assertEqual(self.show("installer-solstone-for-linux", (), "en-US"), "\nsolstone for linux:\n")
        self.assertEqual(
            self.show("installer-an-empty-package-receipt-was-left-at", ("/var/empty",), "en-US"),
            "an empty package receipt was left at /var/empty\n",
        )
        self.assertEqual(self.show("installer-solstone-for-linux", (), "te"), "\nlinux కోసం solstone:\n")
        self.assertEqual(
            self.show("installer-an-empty-package-receipt-was-left-at", ("/var/empty",), "te"),
            "ఖాళీ ప్యాకేజీ రిసీప్ట్ ఇక్కడ వదిలివేయబడింది: /var/empty\n",
        )

    def test_yes_approves_and_the_telugu_word_does_not(self):
        def consent(answer):
            env = os.environ.copy()
            env["SOLSTONE_TEST_CONSENT"] = answer
            return subprocess.run([str(self.dev)], env=env, capture_output=True, text=True)

        approved = consent("yes")
        self.assertEqual(approved.returncode, 0, approved.stderr)
        self.assertEqual(approved.stdout.strip(), "yes")
        declined = consent("అవును")
        self.assertEqual(declined.returncode, 1, declined.stderr)
        self.assertEqual(declined.stdout.strip(), "no")
        prompt = self.show("installer-run-this-package-command-answer-or", ("yes", "no"), "te")
        catalog = read_locale_catalog(REPO_ROOT, "te")
        self.assertEqual(prompt, speak(catalog["installer-run-this-package-command-answer-or"], "yes", "no"))
        text = self.dev.read_text(encoding="utf-8")
        prompt = self.lines["installer-run-this-package-command-answer-or"]
        self.assertEqual(
            text.count(
                'printf \'%s\\n\' "$(SOLSTONE_LANG=$SOLSTONE_HUMAN_LANG '
                f'solstone_msg {prompt} "yes" "no")" > /dev/tty'
            ),
            2,
        )
        self.assertEqual(
            text.count(
                'printf \'%s\\n\' "$(solstone_msg '
                f'{prompt} "yes" "no")" >&2'
            ),
            2,
        )

    def test_help_keeps_the_home_spelling_and_translates_the_prose(self):
        def help_text(extra, *, terminal):
            env = os.environ.copy()
            env.update(extra)
            code, out, err = capture([str(self.dev), "--help"], env, terminal=terminal, timeout=20)
            self.assertEqual(code, 0, out + err)
            return out

        for home in ({}, {"HOME": "/tmp"}):
            with self.subTest(home=home):
                text = help_text({"LC_ALL": "C", **home}, terminal=False)
                self.assertIn("$HOME/.local", text)
                self.assertNotIn("/tmp/.local", text)
                self.assertIn(speak(self.english["installer-absolute-install-directory-default"], "$HOME/.local"), text)
        telugu = help_text({"LC_ALL": "C.UTF-8", "SOLSTONE_INSTALL_LANG": "te", "HOME": "/tmp"}, terminal=True)
        self.assertIn("$HOME/.local", telugu)
        self.assertNotIn("/tmp/.local", telugu)
        te = read_locale_catalog(REPO_ROOT, "te")
        self.assertIn(speak(te["installer-absolute-install-directory-default"], "$HOME/.local"), telugu)

    def _run_with_one_stream_in_a_file(self, args, which):
        """A controlling terminal stays open. One of stdout or stderr is a file."""
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            target = Path(tmp) / "out"
            env = os.environ.copy()
            env.update({"LC_ALL": "C.UTF-8", "SOLSTONE_INSTALL_LANG": "te", "HOME": "/tmp"})
            pid, master = pty.fork()
            if pid == 0:
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                os.dup2(fd, 1 if which == "stdout" else 2)
                os.close(fd)
                os.execvpe(str(self.dev), [str(self.dev), *args], env)
            status = None
            deadline = time.monotonic() + 20
            try:
                while time.monotonic() < deadline:
                    ready, _, _ = select.select([master], [], [], 0.1)
                    if ready:
                        try:
                            os.read(master, 4096)
                        except OSError:
                            pass
                    waited, status = os.waitpid(pid, os.WNOHANG)
                    if waited == pid:
                        break
                else:
                    os.kill(pid, 9)
                    os.waitpid(pid, 0)
                    self.fail("redirected run timed out")
            finally:
                os.close(master)
            return os.waitstatus_to_exitcode(status), target.read_text(encoding="utf-8", errors="replace")

    def test_a_redirected_file_stays_english(self):
        te = read_locale_catalog(REPO_ROOT, "te")
        code, help_file = self._run_with_one_stream_in_a_file(["--help"], "stdout")
        self.assertEqual(code, 0, help_file)
        self.assertIn(speak(self.english["installer-absolute-install-directory-default"], "$HOME/.local"), help_file)
        self.assertNotIn(speak(te["installer-absolute-install-directory-default"], "$HOME/.local"), help_file)
        code, err_file = self._run_with_one_stream_in_a_file(["--not-a-real-flag"], "stderr")
        self.assertEqual(code, 1, err_file)
        self.assertIn(speak(self.english["installer-unknown-argument"], "--not-a-real-flag"), err_file)
        self.assertNotIn(speak(te["installer-unknown-argument"], "--not-a-real-flag"), err_file)

    def test_absent_curl_and_wget_expand_the_debian_command(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            path = restricted_path(root / "bin", drop=("curl", "wget"))
            env = os.environ.copy()
            env.update({
                "LC_ALL": "C",
                "PATH": path,
                "SOLSTONE_TEST_HOST_OS": "Linux",
                "SOLSTONE_TEST_OS_RELEASE": str(self.debian),
                "HOME": str(root / "home"),
                "XDG_DATA_HOME": str(root / "data"),
            })
            proc = subprocess.run(
                [str(self.dev), "--components", "journal", "--dry-run", "--prefix", str(root / "prefix")],
                env=env,
                capture_output=True,
                text=True,
            )
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        sentence = speak(
            self.english["installer-and-nothing-was-changed-to-fix-then"],
            speak(self.english["installer-nor"], "Neither", "curl", "wget"),
            speak(self.english["installer-was-found"]),
            speak(self.english["installer-one-of-them-is-needed-to-download"]),
            "sudo apt install curl",
        )
        self.assertIn(sentence, proc.stderr)
        self.assertNotIn("was not found", proc.stderr)
        self.assertNotIn('"curl"', proc.stderr)

    def test_json_stays_english_with_the_same_keys_and_code(self):
        def run(extra):
            env = os.environ.copy()
            env.update(extra)
            return subprocess.run(
                [str(self.dev), "--json", "--not-a-real-flag"],
                env=env,
                capture_output=True,
                text=True,
            )

        english = run({"LC_ALL": "C"})
        telugu = run({"LC_ALL": "C.UTF-8", "SOLSTONE_INSTALL_LANG": "te"})
        self.assertEqual(english.returncode, 1, english.stdout + english.stderr)
        self.assertEqual(telugu.returncode, 1, telugu.stdout + telugu.stderr)
        import json
        left = json.loads(english.stdout)
        right = json.loads(telugu.stdout)
        self.assertEqual(set(left), set(right))
        self.assertEqual(left["root_code"], "unknown-argument")
        self.assertEqual(right["root_code"], "unknown-argument")
        sentence = speak(self.english["installer-unknown-argument"], "--not-a-real-flag")
        self.assertEqual(left["message"], sentence)
        self.assertEqual(right["message"], sentence)

    def test_the_verb_comes_from_the_call_and_the_debian_hint_is_expanded(self):
        def refuse(grammar, code, subject, package, purpose):
            env = os.environ.copy()
            env.update({
                "LC_ALL": "C",
                "SOLSTONE_INSTALL_LANG": "te",
                "SOLSTONE_TEST_GRAMMAR": grammar,
                "SOLSTONE_TEST_OS_RELEASE": str(self.debian),
            })
            return subprocess.run(
                [str(self.dev), code, subject, package, purpose],
                env=env,
                capture_output=True,
                text=True,
            )

        neither = refuse("neither", "missing-fetch-tool", "curl alone", "curl", "to download the release")
        self.assertEqual(neither.returncode, 1, neither.stdout + neither.stderr)
        verb = speak(self.english["installer-was-found"])
        sentence = speak(
            self.english["installer-and-nothing-was-changed-to-fix-then"],
            "curl alone",
            verb,
            "to download the release",
            "sudo apt install curl",
        )
        self.assertIn(sentence, neither.stderr)
        self.assertIn("ERROR: missing-fetch-tool:", neither.stderr)
        self.assertNotIn("was not found", neither.stderr)
        missing = refuse("one", "missing-tool", "tar", "tar", "to unpack the release")
        self.assertEqual(missing.returncode, 1, missing.stdout + missing.stderr)
        other = speak(
            self.english["installer-and-nothing-was-changed-to-fix-then"],
            "tar",
            speak(self.english["installer-was-not-found"]),
            "to unpack the release",
            "sudo apt install tar",
        )
        self.assertIn(other, missing.stderr)
        self.assertIn("ERROR: missing-tool:", missing.stderr)

    def test_menus_are_direct_writes_and_the_hint_calls_are_shell(self):
        text = self.dev.read_text(encoding="utf-8")
        line = self.lines["installer-solstone-for-linux"]
        wrapped = f"(SOLSTONE_LANG=$SOLSTONE_HUMAN_LANG solstone_msg {line} > /dev/tty)\n"
        self.assertIn(wrapped, text)
        self.assertIn(wrapped, self.production.read_text(encoding="utf-8"))
        self.assertNotIn(" SOLSTONE_LANG=$SOLSTONE_HUMAN_LANG solstone_msg", text)
        self.assertNotIn(f"$(solstone_msg {line})", text)
        self.assertIn('$(install_hint "$rmp_package" "$(os_release_path)")', text)
        self.assertIn('$(native_recovery "$rcr_component")', text)
        self.assertNotIn('install_hint \\"', text)
        self.assertEqual(text.count('SOLSTONE_INSTALL_LANG="$SOLSTONE_HUMAN_LANG"'), 2)
        self.assertIn('SOLSTONE_INSTALL_LANG="$SOLSTONE_HUMAN_LANG" SOLSTONE_INSTALLER_NO_HANDOFF=1', text)
        self.assertNotIn("@{installer-", text)
        self.assertNotIn("@{installer-", self.production.read_text(encoding="utf-8"))

    def test_a_failure_sentence_is_not_prepared_before_its_command(self):
        text = self.production.read_text(encoding="utf-8")
        mount = self.lines["installer-could-not-prepare-a-mount-point-for"]
        unknown = self.lines["installer-unknown-argument"]
        self.assertIn(
            'mkdir "$mic_mount" || macos_refuse mount-failed '
            f'"$(solstone_msg {mount} "$MAC_COMPONENT_NAME")"',
            text,
        )
        self.assertNotRegex(text, r"_sol_m[0-9]")
        self.assertIn(
            f"_sol_unknown=$(solstone_msg {unknown} \"$1\"; printf '%s' x)",
            text,
        )
        self.assertIn('report_exit "refusal" "unknown-argument" "${_sol_unknown%x}"', text)

    def test_production_embeds_every_fresh_language_and_the_english_hint(self):
        prod = self.production.read_bytes()
        text = prod.decode("utf-8")
        packs = _packed_languages(text)
        for locale in QUALIFIED_LOCALES:
            merged = fresh_locale_messages(REPO_ROOT, locale, self.english)
            literal = None
            for key, pieces in merged.items():
                if pieces == self.english[key]:
                    continue
                for piece in pieces:
                    if isinstance(piece, str) and "'" not in piece and len(piece.strip()) >= 8:
                        literal = piece
                        break
                if literal:
                    break
            self.assertIsNotNone(literal, locale)
            self.assertIn(literal, unpack_text(packs[locale]))
        rendered = render_installer_strings(
            install_hint_block(REPO_ROOT), self.english, pseudo_locale=False, require_all=False,
        )
        block = (rendered + "\n").encode("utf-8")
        self.assertEqual(hashlib.sha256(block).hexdigest(), HINT_SHA256)
        self.assertIn(block, prod)
        self.assertNotIn(b"@{installer-install-from", prod)
        for context in ("a", "j", "n"):
            token = next(match.group(0) for match in REFERENCE.finditer((REPO_ROOT / "install.sh.in").read_text()) if match.group(2) == context)
            rendered_token = render_installer_strings(token, self.english, pseudo_locale=False, require_all=False)
            self.assertIn(rendered_token, text)
        self.assertIn("duplicate-key", text)
        self.assertIn("<<'SOLSTONE_HELP'", text)
        for locale in QUALIFIED_LOCALES:
            self.assertIn("SOLSTONE_HELP_" + locale.replace("-", "_"), text)
        calls = re.findall(r"solstone_msg ([^ \n);]+)", text)
        non_decimal = [call for call in calls if not call.isdigit()]
        self.assertEqual(non_decimal, ['"$SOLSTONE_TEST_SHOW"'])
        reader = _reader_without_payloads(text)
        for word in ("eval", "source", "gzip", "base64", "python3", "python", "sed", "awk"):
            self.assertNotIn(word, reader, word)
        self.assertNotRegex(reader, r"(?m)^[ \t]*\.[ \t]")
        self.assertIn("printf '%s'", reader)

    def test_every_packed_message_prints_as_its_translation(self):
        text = self.production.read_text(encoding="utf-8")
        reader = text[text.index("# packed-reader-start\n"):text.index("# packed-reader-end\n")]
        arguments = ["A*A", "$(false)", "C C", "`false`", "E'E", "F", "G", "H", "I"]
        jobs = [(["sh"], locale) for locale in ("en-US", *QUALIFIED_LOCALES)]
        jobs += [
            (shell, locale)
            for shell in (["bash", "--posix"], ["busybox", "sh"]) if shutil.which(shell[0])
            for locale in ("de", "my")
        ]

        def check(shell, locale):
            catalog = fresh_locale_messages(REPO_ROOT, locale, self.english)
            wanted = "".join(speak(catalog[key], *arguments) + "\n--\n" for key in self.lines)
            script = reader + (
                f"SOLSTONE_LANG={locale}\nn=1\n"
                f"while [ $n -le {len(self.lines)} ]; do solstone_msg $n \"$@\"; printf '\\n--\\n'; n=$((n + 1)); done\n"
            )
            path = self.work / f"every-message-{shell[0]}-{locale}.sh"
            path.write_text(script, encoding="utf-8")
            env = {**os.environ, "LC_ALL": "C.UTF-8"}
            proc = subprocess.run([*shell, str(path), *arguments], env=env, capture_output=True)
            return shell, locale, proc.returncode, proc.stderr, proc.stdout.decode("utf-8") == wanted

        with ThreadPoolExecutor(max_workers=8) as pool:
            for shell, locale, code, stderr, same in pool.map(lambda job: check(*job), jobs):
                self.assertEqual((code, stderr, same), (0, b"", True), (shell, locale))

    def test_a_shell_that_misreads_accented_letters_shows_english(self):
        text = self.production.read_text(encoding="utf-8")
        reader = text[text.index("# packed-reader-start\n"):text.index("# packed-reader-end\n")]
        key = "installer-preview-complete-no-changes-made"
        number = list(self.lines).index(key) + 1
        misread = 'read() { command read -r "$2" || return; eval "[ \\"\\$$2\\" != é ] || $2=broken"; }\n'
        say = f"SOLSTONE_LANG=de\nsolstone_msg {number}\n"
        shown = []
        for script in (reader + say, reader + misread + say):
            path = self.work / "misread.sh"
            path.write_text(script, encoding="utf-8")
            proc = subprocess.run(["sh", str(path)], env={**os.environ, "LC_ALL": "C.UTF-8"}, capture_output=True, text=True)
            self.assertEqual((proc.returncode, proc.stderr), (0, ""))
            shown.append(proc.stdout)
        german = fresh_locale_messages(REPO_ROOT, "de", self.english)
        self.assertEqual(shown, [speak(german[key]), speak(self.english[key])])
        self.assertNotEqual(*shown)

    def test_english_is_embedded_as_written(self):
        packed = _packed_languages(self.production.read_text(encoding="utf-8"))["en-US"]
        self.assertTrue(packed.startswith("\x1c"))
        self.assertTrue(packed_text.RESERVED.isdisjoint(packed))

    def test_the_production_installer_fits_the_released_updater_and_repeats(self):
        first = self.production.read_bytes()
        self.assertLessEqual(len(first), 1048576, len(first))
        other = self.work / "install-again.sh"
        build_installer(REPO_ROOT, other, is_production=True)
        second = other.read_bytes()
        self.assertEqual(first, second)

    def test_dropping_comment_lines_changes_nothing_bash_reads(self):
        import tools.build_installer as builder
        unstripped = self.work / "with-comments.sh"
        original = builder.strip_comment_lines, builder.INSTALLER_SIZE_LIMIT
        builder.strip_comment_lines = lambda script: script
        builder.INSTALLER_SIZE_LIMIT = 10 * original[1]
        try:
            build_installer(REPO_ROOT, unstripped, is_production=True)
        finally:
            builder.strip_comment_lines, builder.INSTALLER_SIZE_LIMIT = original
        self.assertLess(self.production.stat().st_size, unstripped.stat().st_size)
        readings = []
        for path in (unstripped, self.production):
            shown = subprocess.run(["bash", "--pretty-print", str(path)], capture_output=True)
            if shown.returncode != 0:
                self.skipTest("this bash cannot pretty-print a script")
            readings.append(shown.stdout)
        self.assertEqual(readings[0], readings[1])

    def test_comment_stripping_keeps_heredocs_and_the_shared_hint(self):
        from tools.build_installer import strip_comment_lines
        script = (
            "#!/bin/sh\n# SPDX-License-Identifier: AGPL-3.0-only\n# drop\n# BEGIN shared install_hint\n# keep\n# END shared install_hint\n"
            "  # drop\ncat <<'END'\n# keep\nEND\n# drop\necho x # keep\n"
        )
        self.assertEqual(
            strip_comment_lines(script),
            "#!/bin/sh\n# SPDX-License-Identifier: AGPL-3.0-only\n# BEGIN shared install_hint\n# keep\n# END shared install_hint\n"
            "cat <<'END'\n# keep\nEND\necho x # keep\n",
        )

    def test_an_oversized_production_build_leaves_the_output_alone(self):
        import tools.build_installer as builder
        marker = self.work / "marker.sh"
        marker.write_text("marker-bytes\n", encoding="utf-8")
        fresh = self.work / "absent.sh"
        original = builder.INSTALLER_SIZE_LIMIT
        builder.INSTALLER_SIZE_LIMIT = 1
        try:
            with self.assertRaisesRegex(Refusal, "installer-too-large"):
                build_installer(REPO_ROOT, marker, is_production=True)
            self.assertEqual(marker.read_text(encoding="utf-8"), "marker-bytes\n")
            with self.assertRaisesRegex(Refusal, "installer-too-large"):
                build_installer(REPO_ROOT, fresh, is_production=True)
            self.assertFalse(fresh.exists())
            dev = self.work / "dev-under-a-forced-ceiling.sh"
            build_installer(REPO_ROOT, dev, is_production=False)
            self.assertGreater(dev.stat().st_size, 1)
        finally:
            builder.INSTALLER_SIZE_LIMIT = original

    def test_production_refuses_a_pseudo_locale_and_a_single_locale(self):
        path = self.work / "refused.sh"
        for kwargs in ({"pseudo_locale": True}, {"locale": "te"}):
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(Refusal, "production installer must use en-US"):
                    build_installer(REPO_ROOT, path, is_production=True, **kwargs)
                self.assertFalse(path.exists())

    def test_a_locale_preview_bakes_that_language(self):
        path = self.work / "preview-te.sh"
        build_installer(REPO_ROOT, path, locale="te")
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("solstone_msg() {", text)
        te = read_locale_catalog(REPO_ROOT, "te")
        self.assertIn(speak(te["installer-preview-complete-no-changes-made"]), text)
        self.assertIn("solstone_msg() {", self.dev.read_text(encoding="utf-8"))

    def test_the_readme_describes_the_runtime_embed(self):
        readme = (REPO_ROOT / "i18n/README.md").read_text(encoding="utf-8")
        self.assertIn("embeds en-US and every fresh qualified translation", readme)
        self.assertIn("`--locale` builds a separate one-language preview", readme)

    def _mac_lines(self, locale):
        catalog = read_locale_catalog(REPO_ROOT, locale)
        keys = (
            "installer-solstone-for-mac",
            "installer-1-journal-app-and-solstone-app",
            "installer-2-journal-app-only",
            "installer-3-solstone-app-only",
        )
        return [speak(catalog[key]) for key in keys] + [
            speak(catalog["installer-select-1-3-or-press-for-the"], "Enter"),
        ]

    def test_the_mac_menu_follows_the_selected_language(self):
        stub = self.work / "mac-bin"
        write_path_stub(stub, "sw_vers", "printf '%s\\n' 15.0\n")
        for locale, lang in (("te", "te"), ("en-US", "en-US")):
            with self.subTest(locale=locale):
                env = os.environ.copy()
                env.update({
                    "LC_ALL": "C.UTF-8",
                    "SOLSTONE_INSTALL_LANG": lang,
                    "SOLSTONE_TEST_HOST_OS": "Darwin",
                    "SOLSTONE_TEST_HOST_ARCH": "arm64",
                    "SOLSTONE_TEST_SW_VERS": str(stub / "sw_vers"),
                    "HOME": str(self.work / "mac-home"),
                })
                (self.work / "mac-home").mkdir(exist_ok=True)
                lines = self._mac_lines(locale)
                code, out, _ = self._answer_menu([str(self.dev)], env, lines[-1].encode(), [b"x\n", b"y\n", b"z\n"])
                self.assertEqual(code, 1, out)
                for line in lines:
                    self.assertIn(line, out)
                if locale == "te":
                    self.assertNotIn("solstone for mac:", out)
        text = self.dev.read_text(encoding="utf-8")
        made = self.lines["installer-no-component-selection-was-made"]
        self.assertNotIn(f"SOLSTONE_LANG=$SOLSTONE_HUMAN_LANG solstone_msg {made}", text)
        self.assertIn(f"$(solstone_msg {made})", text)

    def test_a_mac_refusal_after_the_menu_keeps_stderr_english(self):
        """A tty menu must not leave its language on the refusal that follows."""
        stub = self.work / "mac-bin"
        write_path_stub(stub, "sw_vers", "printf '%s\\n' 15.0\n")
        key = "installer-invalid-component-selection"
        english = speak(self.english[key], "z")
        telugu = speak(read_locale_catalog(REPO_ROOT, "te")[key], "z")
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            target = Path(tmp) / "err"
            env = os.environ.copy()
            env.update({
                "LC_ALL": "C.UTF-8",
                "SOLSTONE_INSTALL_LANG": "te",
                "SOLSTONE_TEST_HOST_OS": "Darwin",
                "SOLSTONE_TEST_HOST_ARCH": "arm64",
                "SOLSTONE_TEST_SW_VERS": str(stub / "sw_vers"),
                "HOME": str(self.work / "mac-home"),
            })
            (self.work / "mac-home").mkdir(exist_ok=True)
            prompt = self._mac_lines("te")[-1].encode()
            answers = [b"x\n", b"y\n", b"z\n"]
            pid, master = pty.fork()
            if pid == 0:
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                os.dup2(fd, 2)
                os.close(fd)
                os.execvpe(str(self.dev), [str(self.dev)], env)
            status = None
            seen = bytearray()
            answered = 0
            deadline = time.monotonic() + 20
            try:
                while time.monotonic() < deadline:
                    ready, _, _ = select.select([master], [], [], 0.1)
                    if ready:
                        try:
                            seen.extend(os.read(master, 4096))
                        except OSError:
                            pass
                        while answered < len(answers) and seen.count(prompt) > answered:
                            os.write(master, answers[answered])
                            answered += 1
                    waited, status = os.waitpid(pid, os.WNOHANG)
                    if waited == pid:
                        break
                else:
                    os.kill(pid, 9)
                    os.waitpid(pid, 0)
                    self.fail("menu refusal timed out\n" + seen.decode(errors="replace"))
            finally:
                os.close(master)
            text = target.read_text(encoding="utf-8", errors="replace")
            self.assertIn(prompt.decode(), seen.decode(errors="replace"))
            self.assertIn(english, text)
            self.assertNotIn(telugu, text)
            self.assertEqual(os.waitstatus_to_exitcode(status), 1, text)

    def test_a_mac_hangup_on_a_redirected_stderr_is_english(self):
        """Closing the terminal delivers SIGHUP. That refusal follows stderr."""
        stub = self.work / "mac-bin"
        write_path_stub(stub, "sw_vers", "printf '%s\\n' 15.0\n")
        key = "installer-installation-interrupted-no-existing-app-was-replaced"
        english = speak(self.english[key])
        telugu = speak(read_locale_catalog(REPO_ROOT, "te")[key])
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            target = Path(tmp) / "err"
            env = os.environ.copy()
            env.update({
                "LC_ALL": "C.UTF-8",
                "SOLSTONE_INSTALL_LANG": "te",
                "SOLSTONE_TEST_HOST_OS": "Darwin",
                "SOLSTONE_TEST_HOST_ARCH": "arm64",
                "SOLSTONE_TEST_SW_VERS": str(stub / "sw_vers"),
                "HOME": str(self.work / "mac-home"),
            })
            (self.work / "mac-home").mkdir(exist_ok=True)
            prompt = self._mac_lines("te")[-1].encode()
            pid, master = pty.fork()
            if pid == 0:
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                os.dup2(fd, 2)
                os.close(fd)
                os.execvpe(str(self.dev), [str(self.dev)], env)
            status = None
            seen = bytearray()
            deadline = time.monotonic() + 20
            try:
                while time.monotonic() < deadline:
                    ready, _, _ = select.select([master], [], [], 0.1)
                    if ready:
                        try:
                            seen.extend(os.read(master, 4096))
                        except OSError:
                            pass
                    if prompt in seen:
                        break
                    waited, status = os.waitpid(pid, os.WNOHANG)
                    if waited == pid:
                        self.fail("menu exited before its prompt\n" + seen.decode(errors="replace"))
                else:
                    self.fail("menu prompt timed out\n" + seen.decode(errors="replace"))
                os.close(master)
                master = -1
                while time.monotonic() < deadline:
                    waited, raw = os.waitpid(pid, os.WNOHANG)
                    if waited == pid:
                        status = raw
                        break
                    time.sleep(0.05)
                else:
                    os.kill(pid, 9)
                    os.waitpid(pid, 0)
                    self.fail("eof refusal timed out")
            finally:
                if master >= 0:
                    os.close(master)
            text = target.read_text(encoding="utf-8", errors="replace")
            self.assertIn(english, text)
            self.assertNotIn(telugu, text)
            self.assertEqual(os.waitstatus_to_exitcode(status), 1, text)

    def _answer_menu(self, argv, env, prompt, answers):
        pid, master = pty.fork()
        if pid == 0:
            os.execvpe(argv[0], argv, env)
        chunks = bytearray()
        answered = 0
        status = None
        deadline = time.monotonic() + 20
        try:
            while time.monotonic() < deadline:
                ready, _, _ = select.select([master], [], [], 0.1)
                if ready:
                    try:
                        chunks.extend(os.read(master, 4096))
                    except OSError:
                        pass
                    while answered < len(answers) and chunks.count(prompt) > answered:
                        os.write(master, answers[answered])
                        answered += 1
                waited, status = os.waitpid(pid, os.WNOHANG)
                if waited == pid:
                    break
            else:
                os.kill(pid, 9)
                os.waitpid(pid, 0)
                raise AssertionError("menu timed out\n" + chunks.decode(errors="replace"))
        finally:
            os.close(master)
        text = chunks.decode(errors="replace").replace("\r", "")
        return os.waitstatus_to_exitcode(status), text, ""


class TestStaleTranslation(unittest.TestCase):
    def test_a_stale_message_stays_english_beside_a_fresh_neighbor(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            for directory in ("compat", "pins", "helpers", "handlers", "i18n"):
                shutil.copytree(REPO_ROOT / directory, root / directory)
            shutil.copy2(REPO_ROOT / "install.sh.in", root / "install.sh.in")
            te = root / "i18n/catalog/translations/te.ftl"
            te.write_text(
                "installer-preview-complete-no-changes-made = FRESHTE one stays\n"
                "installer-install-directory = FRESHTE two { $arg1 }\n",
                encoding="utf-8",
            )
            update_source_lock(root, acknowledge_locale="te")
            preview = root / "preview.sh"
            build_installer(root, preview, locale="te")
            preview_text = preview.read_text(encoding="utf-8")
            self.assertIn("FRESHTE one stays", preview_text)
            self.assertIn("downloading ", preview_text)
            self.assertNotIn("solstone_msg() {", preview_text)

            dev = root / "dev.sh"
            prod = root / "prod.sh"
            build_installer(root, dev)
            build_installer(root, prod, is_production=True)

            def show(key, *args):
                env = os.environ.copy()
                env["SOLSTONE_TEST_SHOW"] = key
                env["SOLSTONE_INSTALL_LANG"] = "te"
                proc = subprocess.run([str(dev), *args], env=env, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return proc.stdout

            self.assertEqual(show("installer-preview-complete-no-changes-made"), "FRESHTE one stays")
            self.assertEqual(show("installer-install-directory", "/opt/x"), "FRESHTE two /opt/x")
            self.assertEqual(show("installer-downloading", "payload"), "downloading payload")
            packed = _packed_languages(prod.read_text(encoding="utf-8"))["te"]
            self.assertIn("FRESHTE one stays", unpack_text(packed))
            self.assertIn("FRESHTE two ", unpack_text(packed))

            english = (root / ENGLISH_CATALOG).read_text(encoding="utf-8")
            old = "installer-install-directory = install directory: { $arg1 }\n"
            new = "installer-install-directory = moved now: { $arg1 }\n"
            self.assertEqual(english.count(old), 1)
            (root / ENGLISH_CATALOG).write_text(english.replace(old, new), encoding="utf-8")
            update_source_lock(root)
            build_installer(root, dev)
            build_installer(root, prod, is_production=True)
            self.assertEqual(show("installer-install-directory", "/opt/x"), "moved now: /opt/x")
            self.assertEqual(show("installer-preview-complete-no-changes-made"), "FRESHTE one stays")
            self.assertNotIn("FRESHTE two", show("installer-install-directory", "/opt/x"))
            stale_bytes = prod.read_bytes()
            stale = unpack_text(_packed_languages(prod.read_text(encoding="utf-8"))["te"])
            self.assertIn("FRESHTE one stays", stale)
            self.assertNotIn("FRESHTE two", stale)
            self.assertIn("moved now: ", stale)

            te.write_text(
                "installer-preview-complete-no-changes-made = FRESHTE one stays\n"
                "installer-install-directory = STALEEDIT { $arg1 }\n"
                "installer-downloading = MISMATCH no argument\n",
                encoding="utf-8",
            )
            update_source_lock(root, acknowledge_locale="te", ids={"installer-downloading"})
            build_installer(root, dev)
            build_installer(root, prod, is_production=True)
            self.assertEqual(prod.read_bytes(), stale_bytes)
            self.assertEqual(show("installer-downloading", "payload"), "downloading payload")
            packed = unpack_text(_packed_languages(prod.read_text(encoding="utf-8"))["te"])
            self.assertNotIn("MISMATCH", packed)
            self.assertNotIn("STALEEDIT", packed)


if __name__ == "__main__":
    unittest.main()
