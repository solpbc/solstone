# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Locale precedence, catalogue list language, and the missing-tool refusal."""

import json
import os
from pathlib import Path
import pty
import select
import shutil
import subprocess
import tempfile
import time
import unittest

from tests.install_test_helpers import HermeticInstallerTestCase, setup_test_release_server, write_path_stub
from tests.test_install_prerequisites import restricted_path

from solstone_platform.installer_strings import QUALIFIED_LOCALES, read_catalog, read_locale_catalog
from solstone_platform.packed_text import unpack_text
from solstone_platform.sign import ephemeral_keypair
from tools.build_installer import build_installer

REPO_ROOT = Path(__file__).resolve().parent.parent

# Measured 2026-12-13 with Node 24 Intl.Locale.maximize, then checked against
# the website matcher. Two-letter codes are every pair Node accepts. Numeric
# codes are the ones that maximize to Hant.
HANT_ALPHA = ("AU", "BN", "GB", "GF", "HK", "ID", "MO", "PA", "PF", "PH", "PZ", "SR", "TH", "TW", "UK", "US", "VD", "VN")
HANT_NUMERIC = ("036", "096", "158", "254", "258", "344", "360", "446", "591", "608", "704", "740", "764", "826", "840")
HANS_TAGS = ("zh", "zh-CN", "zh-SG", "zh-MY", "zh-JP", "zh-DE", "zh-CA", "zh-ZZ", "zh-156", "zh-Hans", "zh-Hans-US", "zh-Hans-TW")
CATALOGUE_KEYS = (
    "installer-solstone-platform-catalogue",
    "installer-journal-solstone-journal-role-journal-cli-version",
    "installer-desktop-solstone-desktop-role-desktop-version",
    "installer-tmux-solstone-tmux-integration-role-tmux-version",
)
ENGLISH_REFUSAL = (
    "Neither curl nor wget was found, and one of them is needed to download solstone. "
    "Nothing was changed. To fix: sudo apt install curl, then run the installer again."
)
# The words a language review accepted. The outer sentence is composed from the catalog.
REVIEWED = {
    "de": ("Weder", "wurde gefunden"),
    "es-419": ("Ni", "se encontraron"),
    "fr": ("Ni", "n’a été trouvé"),
    "hi": ("न तो", "मिला"),
    "it": ("Né", "è stato trovato"),
    "my": ("တို့ကို", "မတွေ့ပါ"),
    "te": ("రెండూ", "కనబడలేదు"),
    "th": ("ไม่พบ", "เลย"),
    "zh-Hans": ("这两个", "都没有找到"),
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


def leading_text(pieces):
    text = []
    for piece in pieces:
        if isinstance(piece, int):
            break
        text.append(piece)
    return "".join(text)


def locale_stub(directory, body):
    write_path_stub(directory, "locale", body)
    return str(directory)


def pack_ids(script):
    marker = "<<'SOLSTONE_PACK_IDS'\n"
    start = script.index(marker) + len(marker)
    end = script.index("\nSOLSTONE_PACK_IDS\n", start)
    return script[start:end].split("\n")


def message_number(script, key):
    return str(pack_ids(script).index(key) + 1)


def packed_record(script, locale, key):
    token = "SOLSTONE_PACK_" + locale.replace("-", "_")
    marker = f"<<'{token}'\n"
    start = script.index(marker) + len(marker)
    end = script.index(f"\n{token}\n", start)
    return unpack_text(script[start:end]).split("\x1c")[pack_ids(script).index(key)]


def absent_tools(directory):
    directory.mkdir(parents=True)
    for name in ("sh", "tr", "env", "grep"):
        target = shutil.which(name)
        if target:
            (directory / name).symlink_to(target)
    return str(directory)


def capture(argv, env, *, timeout=30):
    """Run argv on a pty, so the child has a controlling terminal."""
    pid, master = pty.fork()
    if pid == 0:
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
            waited, raw = os.waitpid(pid, os.WNOHANG)
            if waited == 0:
                continue
            status = raw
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
    return os.waitstatus_to_exitcode(status), chunks.decode(errors="replace").replace("\r", "")


def run_setsid(argv, env, *, stdout_tty, timeout=90):
    """No controlling terminal. One stream is a pty and the other is a file."""
    master, slave = pty.openpty()
    raw_fd, raw_name = tempfile.mkstemp(dir="/var/tmp")
    os.close(raw_fd)
    file_path = Path(raw_name)
    file_fd = os.open(file_path, os.O_WRONLY | os.O_TRUNC)
    stdout = slave if stdout_tty else file_fd
    stderr = file_fd if stdout_tty else slave
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=stderr,
        env=env,
        start_new_session=True,
    )
    os.close(slave)
    os.close(file_fd)
    chunks = bytearray()
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], 0.1)
            if ready:
                try:
                    data = os.read(master, 4096)
                except OSError:
                    data = b""
                if data:
                    chunks.extend(data)
            if proc.poll() is not None:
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
            proc.kill()
            proc.wait()
            raise AssertionError("timed out\n" + chunks.decode(errors="replace"))
        code = proc.wait(timeout=5)
    finally:
        os.close(master)
    file_text = file_path.read_text(encoding="utf-8", errors="replace")
    file_path.unlink()
    pty_text = chunks.decode(errors="replace").replace("\r", "")
    if stdout_tty:
        return code, pty_text, file_text
    return code, file_text, pty_text


class TestLocalePrecedence(HermeticInstallerTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir="/var/tmp")
        cls.work = Path(cls.tmp.name)
        cls.dev = cls.work / "install-dev.sh"
        build_installer(REPO_ROOT, cls.dev)
        proc = subprocess.run(["sh", "-n", str(cls.dev)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssertionError(proc.stderr)
        cls.script = cls.dev.read_text(encoding="utf-8")
        cls.english = read_catalog(REPO_ROOT / "i18n/catalog/source/en-US.ftl")
        cls.debian = cls.work / "debian-os-release"
        cls.debian.write_text("ID=debian\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def match(self, tag):
        env = os.environ.copy()
        env["SOLSTONE_TEST_MATCH"] = tag
        proc = subprocess.run([str(self.dev)], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout.strip()

    def test_implicit_chinese_regions_follow_the_measured_script(self):
        for region in HANT_ALPHA + HANT_NUMERIC:
            with self.subTest(region=region):
                self.assertEqual(self.match("zh-" + region), "en-US")
        for tag in HANS_TAGS:
            with self.subTest(tag=tag):
                self.assertEqual(self.match(tag), "zh-Hans")
        for tag in ("zh-Hant-SG", "zh-Hant-CN", "zh-Hant", "zh-Latn", "zh-Latn-GB"):
            with self.subTest(tag=tag):
                self.assertEqual(self.match(tag), "en-US")
        self.assertEqual(self.match("es-Latn-419"), "es-419")
        self.assertEqual(self.match("es-419"), "es-419")

    def probe(self, extra, path):
        env = os.environ.copy()
        for key in ("LC_ALL", "LC_CTYPE", "LC_MESSAGES", "LANG", "SOLSTONE_INSTALL_LANG"):
            env.pop(key, None)
        env.update(extra)
        env["SOLSTONE_TEST_LANG_PROBE"] = "1"
        env["PATH"] = path
        code, out = capture([str(self.dev)], env)
        self.assertEqual(code, 0, out)
        return fields(out)["tag"]

    def test_utf8_fallback_reads_the_first_nonempty_name(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            absent = absent_tools(root / "absent")
            empty = locale_stub(root / "empty", "exit 0\n") + ":" + absent
            failed = locale_stub(root / "failed", "exit 1\n") + ":" + absent
            utf8 = locale_stub(
                root / "utf8",
                "if [ \"$1\" = charmap ]; then printf '%s\\n' UTF-8; exit 0; fi\nexit 0\n",
            ) + ":" + absent
            ascii_map = locale_stub(
                root / "ascii",
                "if [ \"$1\" = charmap ]; then printf '%s\\n' ANSI_X3.4-1968; exit 0; fi\nexit 0\n",
            ) + ":" + absent
            ask = {"SOLSTONE_INSTALL_LANG": "te"}
            # LC_CTYPE is UTF-8 and must not beat LC_ALL=C.
            self.assertEqual(
                self.probe({**ask, "LC_ALL": "C", "LC_CTYPE": "en_US.UTF-8", "LANG": "en_US.UTF-8"}, absent),
                "en-US",
            )
            # An empty LC_ALL is not a name. LC_CTYPE wins over LANG=C.
            self.assertEqual(
                self.probe({**ask, "LC_ALL": "", "LC_CTYPE": "en_US.UTF-8", "LANG": "C"}, absent),
                "te",
            )
            self.assertEqual(
                self.probe({**ask, "LC_ALL": "C", "LANG": "en_US.UTF-8"}, absent),
                "en-US",
            )
            self.assertEqual(
                self.probe({**ask, "LC_ALL": "C", "LANG": "en_US.UTF-8"}, empty),
                "en-US",
            )
            self.assertEqual(
                self.probe({**ask, "LC_ALL": "C", "LANG": "en_US.UTF-8"}, failed),
                "en-US",
            )
            self.assertEqual(self.probe({**ask, "LC_ALL": "C.UTF-8"}, absent), "te")
            self.assertEqual(self.probe({**ask, "LC_ALL": "C"}, utf8), "te")
            self.assertEqual(self.probe({**ask, "LC_ALL": "C.UTF-8"}, ascii_map), "en-US")

    def test_help_without_a_controlling_terminal_stays_english(self):
        te = read_locale_catalog(REPO_ROOT, "te")
        english = speak(self.english["installer-absolute-install-directory-default"], "$HOME/.local")
        telugu = speak(te["installer-absolute-install-directory-default"], "$HOME/.local")
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            stub = locale_stub(
                Path(tmp),
                "if [ \"$1\" = charmap ]; then printf '%s\\n' UTF-8; exit 0; fi\nexit 0\n",
            )
            env = os.environ.copy()
            env.update({"LC_ALL": "C", "SOLSTONE_INSTALL_LANG": "te", "PATH": stub + ":" + env["PATH"]})
            code, out, err = run_setsid([str(self.dev), "--help"], env, stdout_tty=True)
        self.assertEqual(code, 0, out + err)
        self.assertIn(english, out)
        self.assertNotIn(telugu, out)

    def test_mac_list_still_reports_on_stderr(self):
        self.assertIn('printf "%s\\n" "$1" >&2', self.script)
        listed = message_number(self.script, "installer-available-mac-components-journal-app-solstone-app")
        self.assertIn(
            f'macos_report_exit success list "$(solstone_msg {listed})"',
            self.script,
        )

    def test_neither_is_a_fresh_embedded_word(self):
        neither = message_number(self.script, "installer-neither")
        nor = message_number(self.script, "installer-nor")
        self.assertIn(f'_sol_neither="$(solstone_msg {neither})"', self.script)
        self.assertIn(f'$(solstone_msg {nor} "$_sol_neither" "curl" "wget")', self.script)
        self.assertNotIn('"Neither"', self.script)
        for locale, (word, found) in REVIEWED.items():
            catalog = read_locale_catalog(REPO_ROOT, locale)
            self.assertEqual(speak(catalog["installer-neither"]), word)
            self.assertEqual(speak(catalog["installer-was-found"]), found)
            indexes = sorted(piece for piece in catalog["installer-nor"] if isinstance(piece, int))
            self.assertEqual(indexes, [1, 2, 3])
            self.assertIn(word, packed_record(self.script, locale, "installer-neither"))
            self.assertNotIn("Neither", word)

    def refusal(self, locale, *, terminal):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            path = restricted_path(root / "bin", drop=("curl", "wget"))
            locale_bin = root / "bin" / "locale"
            if locale_bin.is_symlink() or locale_bin.exists():
                locale_bin.unlink()
            write_path_stub(
                root / "bin",
                "locale",
                "if [ \"$1\" = charmap ]; then printf '%s\\n' UTF-8; exit 0; fi\nexit 0\n",
            )
            env = os.environ.copy()
            for key in ("LC_ALL", "LC_CTYPE", "LC_MESSAGES", "LANG", "SOLSTONE_INSTALL_LANG"):
                env.pop(key, None)
            env.update({
                "LC_ALL": "C" if locale == "en-US" else "C.UTF-8",
                "PATH": path,
                "SOLSTONE_TEST_HOST_OS": "Linux",
                "SOLSTONE_TEST_OS_RELEASE": str(self.debian),
                "HOME": str(root / "home"),
                "XDG_DATA_HOME": str(root / "data"),
            })
            if locale != "en-US":
                env["SOLSTONE_INSTALL_LANG"] = locale
            argv = [str(self.dev), "--components", "journal", "--dry-run", "--prefix", str(root / "prefix")]
            if terminal:
                code, out = capture(argv, env)
                return code, out
            proc = subprocess.run(argv, env=env, capture_output=True, text=True)
            return proc.returncode, proc.stderr

    def test_english_refusal_is_unchanged(self):
        code, err = self.refusal("en-US", terminal=False)
        self.assertEqual(code, 1, err)
        self.assertIn(ENGLISH_REFUSAL, err)
        self.assertNotIn("was not found", err)

    def test_each_language_says_both_tools_are_missing(self):
        for locale in QUALIFIED_LOCALES:
            with self.subTest(locale=locale):
                catalog = read_locale_catalog(REPO_ROOT, locale)
                sentence = speak(
                    catalog["installer-and-nothing-was-changed-to-fix-then"],
                    speak(catalog["installer-nor"], speak(catalog["installer-neither"]), "curl", "wget"),
                    speak(catalog["installer-was-found"]),
                    speak(catalog["installer-one-of-them-is-needed-to-download"]),
                    "sudo apt install curl",
                )
                code, out = self.refusal(locale, terminal=True)
                self.assertEqual(code, 1, out)
                self.assertIn(sentence, out)
                self.assertIn("curl", out)
                self.assertIn("wget", out)
                self.assertIn("sudo apt install curl", out)
                self.assertNotIn("Neither", out)
                if locale == "zh-Hans":
                    self.assertNotIn("已找到", out)


class TestListFollowsStdout(HermeticInstallerTestCase):
    def test_catalogue_language_follows_stdout(self):
        english = read_catalog(REPO_ROOT / "i18n/catalog/source/en-US.ftl")
        telugu = read_locale_catalog(REPO_ROOT, "te")
        en_lines = [leading_text(english[key]) for key in CATALOGUE_KEYS]
        te_lines = [leading_text(telugu[key]) for key in CATALOGUE_KEYS]
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            utf8 = locale_stub(
                root / "utf8",
                "if [ \"$1\" = charmap ]; then printf '%s\\n' UTF-8; exit 0; fi\nexit 0\n",
            )
            latin = locale_stub(
                root / "latin",
                "if [ \"$1\" = charmap ]; then printf '%s\\n' ANSI_X3.4-1968; exit 0; fi\nexit 0\n",
            )
            with ephemeral_keypair("test locale list") as (sec, pub, pin):
                server, _ = setup_test_release_server(root / "server", sec, pin)
                try:
                    installer = root / "install.sh"
                    build_installer(
                        repo_root=REPO_ROOT,
                        output_path=installer,
                        platform_pub_path=pub,
                        platform_key_id=pin.key_id,
                        origin=server.origin,
                        native_test_pins=server.native_pins,
                    )
                    prefix = root / "prefix"
                    prefix.mkdir()

                    def listed(extra, *, stdout_tty, args=("--list",)):
                        env = os.environ.copy()
                        for key in ("LC_ALL", "LC_CTYPE", "LC_MESSAGES", "LANG", "SOLSTONE_INSTALL_LANG"):
                            env.pop(key, None)
                        env.update(extra)
                        env["PATH"] = extra["PATH"]
                        # macOS sh refuses an explicit prefix before --list.
                        # The test seam keeps this invocation on the Linux catalogue path.
                        env["SOLSTONE_TEST_HOST_OS"] = "Linux"
                        return run_setsid(
                            [str(installer), *args, "--prefix", str(prefix)],
                            env,
                            stdout_tty=stdout_tty,
                        )

                    base = {"SOLSTONE_INSTALL_LANG": "te", "PATH": utf8 + ":" + os.environ["PATH"]}
                    code, out, err = listed(base, stdout_tty=True)
                    self.assertEqual(code, 0, out + err)
                    for line in te_lines:
                        self.assertIn(line, out)
                        self.assertNotIn(line, err)
                    for line in en_lines:
                        self.assertNotIn(line, out)

                    code, out, err = listed(base, stdout_tty=False)
                    self.assertEqual(code, 0, out + err)
                    for line in en_lines:
                        self.assertIn(line, out)
                    for line in te_lines:
                        self.assertNotIn(line, out)

                    code, out, err = listed(base, stdout_tty=True, args=("--list", "--json"))
                    self.assertEqual(code, 0, out + err)
                    payload = json.loads(out.strip())
                    self.assertEqual(payload["root_code"], "list")
                    self.assertEqual(payload["message"], speak(english["installer-catalogue-retrieved"]))
                    self.assertNotIn(te_lines[0], out)

                    code, out, err = listed(base, stdout_tty=False, args=("--list", "--json"))
                    self.assertEqual(code, 0, out + err)
                    self.assertEqual(json.loads(out.strip())["message"], speak(english["installer-catalogue-retrieved"]))

                    code, out, err = listed(base, stdout_tty=True, args=("--list", "--non-interactive"))
                    self.assertEqual(code, 0, out + err)
                    self.assertIn(en_lines[0], out)
                    self.assertNotIn(te_lines[0], out)

                    latin_env = {**base, "PATH": latin + ":" + os.environ["PATH"]}
                    code, out, err = listed(latin_env, stdout_tty=True)
                    self.assertEqual(code, 0, out + err)
                    self.assertIn(en_lines[0], out)
                    self.assertNotIn(te_lines[0], out)
                finally:
                    server.stop()


if __name__ == "__main__":
    unittest.main()
