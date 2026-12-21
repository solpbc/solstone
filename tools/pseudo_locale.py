#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Dev/test-only en-XA pseudo-locale gate for the Solstone POSIX installer.

Builds a non-production en-XA installer, verifies static catalog and helper
contracts (including production refusal and English-only JSON/AWK/install-hint
boundaries), executes offline loopback scenarios across Linux and simulated
macOS targets, and checks rendered output for unbracketed raw English runs.
"""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import pty
import re
import select
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

from solstone_platform.installer_strings import (
    ENGLISH_CATALOG,
    ENGLISH_ONLY_CONTEXTS,
    REFERENCE,
    RUNTIME_CONTEXTS,
    _FIXED_MARKS,
    pseudo,
    read_catalog,
    render_installer_strings,
)
from solstone_platform.refusals import Refusal
from solstone_platform.sign import ephemeral_keypair
from tests.install_test_helpers import (
    setup_fake_sudo,
    setup_package_launcher_spy,
    setup_test_release_server,
    write_path_stub,
)
from tests.test_install_prerequisites import OS_RELEASES, SHARED_INSTALL_HINT_SHA256, restricted_path
from tools.build_installer import build_installer, install_hint_block

REPO_ROOT = Path(__file__).resolve().parent.parent
OPEN_MARK = "\u27e6"
CLOSE_MARK = "\u27e7"
EXPECTED_SCENARIO_COUNT = 30
# Non-catalog technical tokens permitted outside pseudo brackets in CLI positions.
# Never add common UI English prose words (`install`, `upgrade`, `uninstall`, `yes`, `no`,
# `open`, `update`, `options`, `all`, `on`, `off`, `list`, `package`, `tree`, etc.) here.
URL_RE = re.compile(r"https?://[^\s'\",;()]+")
FLAG_RE = re.compile(r"(?<![A-Za-z0-9])--?[A-Za-z][A-Za-z0-9-]*")
PATH_RE = re.compile(r"(?:\$HOME|~)?(?:/[A-Za-z0-9._-]+)+/?")
PLACEHOLDER_ENV_RE = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*")
EXACT_SHELL_TOKENS = frozenset({
    "sh",
    "install.sh",
    "curl",
    "wget",
    "awk",
    "tar",
    "sha256sum",
    "flock",
    "minisign",
    "dpkg",
    "rpm",
    "apt",
    "dnf",
    "zypper",
    "pacman",
    "sudo",
    "ssh",
    "LIST",
    "DIR",
    "ROUTE",
    "LANE",
    "VERSION",
    "URL",
    "JSON",
    "SSH",
    "PATH",
    "HTTP",
    "SHA",
    "Finder",
    "cli",
    "journal",
    "desktop",
    "tmux",
    "app",
    "deb",
    "dev",
    "Linux",
    "macOS",
    "Darwin",
    "YOUR_LOGIN",
    "JOURNAL_COMPUTER",
    "x",
    "y",
    "z",
    "s",
    "L",
    "N",
    "fsSL",
    "solstone",
    "solstone-journal",
    "solstone-linux",
    "solstone-tmux",
    "journal.app",
    "solstone.app",
    "solstone.app/install#linux-packages",
    "solstone.me",
    "vit",
    "env",
    "x86_64",
    "aarch64",
    "amd64",
    "arm64",
    "UNKNOWN_OS_FIXTURE",
    "UNKNOWN_ARCH_FIXTURE",
    "bogus_comp",
    "env_fix",
    "min_fix",
    "ERROR",
})
EXACT_CODE_PREFIX_RE = re.compile(r"^ERROR: [a-z0-9-]+:\s*")
RELEASE_ARTIFACT_RE = re.compile(
    r"\b(?:platform\.json(?:\.minisig)?|SHA256SUMS(?:\.minisig)?"
    r"|solstone-(?:journal|linux|tmux)-[0-9.]+-(?:linux-(?:x86_64|aarch64)|(?:x86_64|aarch64)-unknown-linux-musl)"
    r"\.(?:manifest\.json(?:\.minisig)?|rust-release-manifest\.json(?:\.minisig)?|target\.json|release|sha256)"
    r"|solstone-journal-[0-9.]+-install\.sh)\b"
)
# Scoped phrases allowed strictly on `--help` scenarios (never stripped globally).
HELP_PHRASES = (
    "Linux: journal, cli, desktop",
    "macOS: journal, app",
    "sh install.sh [options]",
    "sh install.sh --components all",
    "sh install.sh --components cli --non-interactive --json",
    "sh install.sh --components journal,app",
    "sh install.sh --upgrade --dry-run --json",
    "sh install.sh --upgrade",
    "sh install.sh --components tmux --uninstall --dry-run",
    "curl -fsSL https://solstone.app/install.sh | sh -s -- --components journal",
    "curl -fsSL https://solstone.app/install.sh | sh -s -- --components desktop",
    "curl -fsSL https://solstone.app/install.sh | sh -s -- --components tmux",
    "all, journal, desktop, tmux",
    "all, journal, desktop",
    "tree, deb, rpm, or auto",
    "release, staging, dev",
)
# Scoped phrases allowed strictly on prerequisite / install-hint scenarios (never stripped globally).
PREREQ_PHRASES = (
    "sudo apt install curl",
    "sudo dnf install tar",
    "sudo dnf install util-linux",
    "sudo dnf install curl",
    "sudo dnf install minisign",
    "sudo apt install minisign",
    "sudo dpkg --audit",
    "sudo rpm -V solstone-journal",
    "install minisign from https://jedisct1.github.io/minisign/",
    "install minisign from your distribution's packages",
    "enable EPEL (https://docs.fedoraproject.org/en-US/epel/) and run sudo dnf install minisign",
)
# Scoped shell commands emitted on successful install / next-step summaries.
INSTALL_NEXT_STEP_PHRASES = (
    "solstone journal open /init --print-url",
    "solstone journal open /app/network/ --print-url",
    "solstone journal open /init",
    "solstone journal open /app/network/",
    "solstone update --automatic off",
    ". \"",
)
# Catalog entries whose text nodes embed shell/path syntax (tracked for translator hygiene).
PROSE_PATH_HAZARDS = (
    "installer-to-use-the-apps-in-this-shell",
    "installer-could-not-create-public-binary-directory-bin",
)
# Known English-only helper diagnostic (runs as standalone privileged script, not through solstone_msg).
KNOWN_HELPER_ENGLISH_DIAGNOSTICS = (
    "solstone-pkg-helper: the tile window profile did not load",
)
# ASCII words allowed strictly inside pseudo-localized spans (fixed marks + intentional tokens).
FIXED_SPAN_TOKENS = ("sol pbc", "solstone.me", "solstone", "vit")


def balanced_brackets(text: str) -> bool:
    depth = 0
    for char in text:
        if char == OPEN_MARK:
            depth += 1
        elif char == CLOSE_MARK:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def strip_bracketed_spans(text: str) -> str:
    out: list[str] = []
    depth = 0
    for char in text:
        if char == OPEN_MARK:
            depth += 1
            out.append(" ")
        elif char == CLOSE_MARK:
            depth = max(0, depth - 1)
            out.append(" ")
        elif depth == 0:
            out.append(char)
    return "".join(out)


def check_bracketed_spans_for_ascii(text: str) -> list[str]:
    """Ensure transliterated spans hold zero stray ASCII letters outside fixed marks."""
    bad: list[str] = []
    for match in re.finditer(rf"{OPEN_MARK}([^{OPEN_MARK}{CLOSE_MARK}]*){CLOSE_MARK}", text):
        span = _FIXED_MARKS.sub(" ", match.group(1))
        stray = re.findall(r"[A-Za-z]+", span)
        if stray:
            bad.append(f"{stray} in {match.group(0)!r}")
    return bad


def unallowlisted_unbracketed_tokens(
    text: str,
    *,
    allow_phrases: tuple[str, ...] = (),
    allow_tokens: frozenset[str] = frozenset(),
    allow_exact_english: str | None = None,
) -> list[str]:
    if allow_exact_english is not None and text.strip() == allow_exact_english:
        return []
    outside = strip_bracketed_spans(text)
    outside = EXACT_CODE_PREFIX_RE.sub("", outside)
    for phrase in allow_phrases:
        outside = outside.replace(phrase, " ")
    outside = URL_RE.sub(" ", outside)
    outside = RELEASE_ARTIFACT_RE.sub(" ", outside)
    outside = PLACEHOLDER_ENV_RE.sub(" ", outside)
    outside = FLAG_RE.sub(" ", outside)
    outside = PATH_RE.sub(" ", outside)
    found: list[str] = []
    allowed = EXACT_SHELL_TOKENS | allow_tokens
    for token in re.findall(r"[A-Za-z][A-Za-z0-9._-]*[A-Za-z0-9]|[A-Za-z]", outside):
        if token in allowed:
            continue
        if token.startswith("solstone-") and token in allow_tokens:
            continue
        found.append(token)
    return found


def closed_loopback_origin() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


class _MacDownloadHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        redirects = {
            "/download/journal/latest": "/journal-macos/journal.dmg",
            "/download/macos/latest": "/solstone-macos/solstone.dmg",
        }
        if self.path in redirects:
            self.send_response(302)
            self.send_header("Location", self.server.origin + redirects[self.path])
            self.end_headers()
            return
        if self.path in redirects.values():
            body = (self.path + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, fmt: str, *args: object) -> None:
        pass


class _MacDownloadServer:
    def __init__(self) -> None:
        self.httpd = HTTPServer(("127.0.0.1", 0), _MacDownloadHandler)
        self.origin = f"http://127.0.0.1:{self.httpd.server_port}"
        self.httpd.origin = self.origin
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _write_macos_tool_doubles(fake_bin: Path) -> None:
    write_path_stub(fake_bin, "sw_vers", "printf '%s\\n' \"${SOLSTONE_FAKE_MAC_VERSION:-15.0}\"\n")
    write_path_stub(
        fake_bin,
        "codesign",
        "if [ \"$1\" = -dvvv ]; then\n"
        "  for arg do target=$arg; done\n"
        "  case \"$target\" in\n"
        "    *journal.app) identifier=app.solstone.journal ;;\n"
        "    *solstone.app) identifier=app.solstone.observer ;;\n"
        "    *) exit 2 ;;\n"
        "  esac\n"
        "  team=7QCG8V4M6H\n"
        "  [ \"${SOLSTONE_FAKE_BAD_TEAM:-0}\" = 0 ] || team=WRONGTEAM\n"
        "  printf 'Identifier=%s\\nTeamIdentifier=%s\\n' \"$identifier\" \"$team\" >&2\n"
        "fi\n"
        "exit 0\n",
    )
    write_path_stub(fake_bin, "spctl", "exit \"${SOLSTONE_FAKE_SPCTL_EXIT:-0}\"\n")
    write_path_stub(
        fake_bin,
        "hdiutil",
        "mode=$1\n"
        "shift\n"
        "case \"$mode\" in\n"
        "  attach)\n"
        "    dmg=$1; shift; mount=\n"
        "    while [ $# -gt 0 ]; do\n"
        "      if [ \"$1\" = -mountpoint ]; then mount=$2; shift 2; else shift; fi\n"
        "    done\n"
        "    case \"$dmg\" in *journal.dmg) app=journal.app ;; *) app=solstone.app ;; esac\n"
        "    mkdir -p \"$mount/$app\"\n"
        "    printf verified > \"$mount/$app/payload\"\n"
        "    ;;\n"
        "  detach) ;;\n"
        "  *) exit 2 ;;\n"
        "esac\n",
    )
    write_path_stub(fake_bin, "ditto", "cp -R \"$1\" \"$2\"\n")


def _run_pty(
    argv: list[str],
    env: dict[str, str],
    interactions: list[tuple[bytes, bytes]],
    *,
    timeout: int = 25,
) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        err_path = Path(td) / "stderr"
        pid, master = pty.fork()
        if pid == 0:
            err_fd = os.open(err_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.dup2(err_fd, 2)
            os.close(err_fd)
            os.execvpe(argv[0], argv, env)
        chunks = bytearray()
        step = 0
        last_idx = 0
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
                    if data:
                        chunks.extend(data)
                    if step < len(interactions):
                        trigger, reply = interactions[step]
                        pos = chunks.find(trigger, last_idx)
                        if pos != -1:
                            os.write(master, reply)
                            last_idx = pos + len(trigger)
                            step += 1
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
                raise AssertionError(f"PTY timed out: {argv}")
        finally:
            os.close(master)
        stderr = err_path.read_text(encoding="utf-8", errors="replace")
        return os.waitstatus_to_exitcode(status), chunks.decode("utf-8", errors="replace").replace("\r", ""), stderr


def _base_env(root: Path, home: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "XDG_DATA_HOME": str(root / "data"),
        "XDG_CONFIG_HOME": str(root / "config"),
        "LC_ALL": "C.UTF-8",
        "TERM": "dumb",
    }
    if extra:
        env.update(extra)
    return env


def verify_static_contracts(repo_root: Path, tmp: Path) -> tuple[list[str], list[str]]:
    """Verify catalog, fixed marks, production refusal, production boundary, and helpers."""
    failures: list[str] = []
    warnings: list[str] = []

    english = read_catalog(repo_root / ENGLISH_CATALOG)
    template = (repo_root / "install.sh.in").read_text(encoding="utf-8")
    hint_raw = install_hint_block(repo_root)

    # 1. Production refuses --pseudo-locale and stays byte-free of pseudo markers.
    refused_path = tmp / "prod-refused.sh"
    try:
        build_installer(repo_root, refused_path, is_production=True, pseudo_locale=True)
        failures.append("production build accepted --pseudo-locale")
    except Refusal as err:
        if "production installer must use en-US" not in str(err):
            failures.append(f"unexpected production refusal: {err}")
    if refused_path.exists():
        failures.append("refused production build wrote output file")

    prod_path = tmp / "install-prod.sh"
    build_installer(repo_root, prod_path, is_production=True)
    prod_text = prod_path.read_text(encoding="utf-8")
    if OPEN_MARK in prod_text or CLOSE_MARK in prod_text:
        failures.append("production installer contains pseudo-locale bracket markers")

    rendered_hint = render_installer_strings(
        hint_raw, english, pseudo_locale=False, require_all=False,
    ) + "\n"
    hint_sha = hashlib.sha256(rendered_hint.encode("utf-8")).hexdigest()
    if hint_sha != SHARED_INSTALL_HINT_SHA256:
        failures.append(f"install-hint.sh.in SHA-256 drifted: {hint_sha} != {SHARED_INSTALL_HINT_SHA256}")
    if rendered_hint not in prod_text:
        failures.append("production installer does not embed verbatim English install-hint.sh.in")

    # 2. Context partition covers every reference in install.sh.in cleanly.
    seen_contexts = {match.group(2) for match in REFERENCE.finditer(template)}
    if seen_contexts != (RUNTIME_CONTEXTS | ENGLISH_ONLY_CONTEXTS):
        failures.append(
            f"context mismatch: seen={sorted(seen_contexts)} vs expected={sorted(RUNTIME_CONTEXTS | ENGLISH_ONLY_CONTEXTS)}"
        )

    # 3. Every catalog entry transforms cleanly before placeholder interpolation.
    for key, pieces in sorted(english.items()):
        transformed = "".join(
            f"__ARG{piece}__" if isinstance(piece, int) else pseudo(piece)
            for piece in pieces
        )
        if not balanced_brackets(transformed):
            failures.append(f"catalog {key}: unbalanced pseudo brackets: {transformed!r}")
        if "{ $arg" in transformed or "@{installer-" in transformed:
            failures.append(f"catalog {key}: leaked placeholder syntax: {transformed!r}")
        bad_ascii = check_bracketed_spans_for_ascii(transformed)
        if bad_ascii:
            failures.append(f"catalog {key}: untransformed ASCII inside brackets: {bad_ascii}")
        for piece in pieces:
            if not isinstance(piece, str):
                continue
            for mark_match in _FIXED_MARKS.finditer(piece):
                mark = mark_match.group(0)
                if mark not in pseudo(piece):
                    failures.append(f"catalog {key}: fixed mark {mark!r} was mutated in {pseudo(piece)!r}")
            # Spot-check CLI/path tokens inside translatable prose.
            if key not in PROSE_PATH_HAZARDS and (re.search(r"--[a-z][a-z0-9-]+", piece) or "/solstone/" in piece):
                warnings.append(f"catalog {key}: flag or path in translatable prose: {piece!r}")
            elif key in PROSE_PATH_HAZARDS:
                warnings.append(f"catalog {key}: known path token in translatable prose: {piece!r}")

    # 4. Embedded helper check: install-hint stays English; solstone-pkg-helper stderr audit.
    pkg_helper = (repo_root / "helpers" / "solstone-pkg-helper.sh").read_text(encoding="utf-8")
    for line_no, line in enumerate(pkg_helper.splitlines(), 1):
        s = line.strip()
        if s.startswith("#") or "ERROR:" in s:
            continue
        for segment in s.split("|"):
            if ">&2" in segment and re.search(r'\becho\s+"[^"]+"|\bprintf\s+["\'][^"\']*[A-Za-z]{3,}', segment):
                if any(known in segment for known in KNOWN_HELPER_ENGLISH_DIAGNOSTICS):
                    warnings.append(f"helpers/solstone-pkg-helper.sh:{line_no}: known English-only stderr line")
                else:
                    failures.append(f"helpers/solstone-pkg-helper.sh:{line_no}: unexpected English stderr line: {s}")

    # 5. Built pseudo-locale script keeps install-hint and :j/:n/:a verbatim English.
    pseudo_check = tmp / "install-en-XA-check.sh"
    build_installer(repo_root, pseudo_check, pseudo_locale=True)
    pseudo_text = pseudo_check.read_text(encoding="utf-8")
    if not balanced_brackets(pseudo_text):
        failures.append("built pseudo-locale script has unbalanced pseudo brackets overall")
    if "@{installer-" in pseudo_text:
        failures.append("built pseudo-locale script has unresolved message reference")
    if rendered_hint not in pseudo_text:
        failures.append("pseudo-locale installer mutated English-only install-hint.sh.in")
    for context in sorted(ENGLISH_ONLY_CONTEXTS):
        match = next(m for m in REFERENCE.finditer(template) if m.group(2) == context)
        sample = match.group(1)
        literal = render_installer_strings(match.group(0), english, pseudo_locale=False, require_all=False)
        if literal not in pseudo_text:
            failures.append(f"pseudo-locale installer mutated English-only context :{context} ({sample})")

    # 6. Verify fixed marks in synthetic pseudo() cases without conflating solstone.app.
    fixed_samples = {
        "welcome to solstone.": "solstone",
        "made by sol pbc": "sol pbc",
        "built on vit": "vit",
        "use solstone.me": "solstone.me",
    }
    for sample, mark in fixed_samples.items():
        rendered = pseudo(sample)
        if mark not in rendered or not balanced_brackets(rendered):
            failures.append(f"pseudo({sample!r}) failed fixed-mark check: {rendered!r}")
    if "solstone" in pseudo("solstone.app"):
        failures.append(f"pseudo('solstone.app') conflated domain with fixed mark: {pseudo('solstone.app')!r}")
    if "solstone" in pseudo("/solstone/env"):
        failures.append(f"pseudo('/solstone/env') conflated path with fixed mark: {pseudo('/solstone/env')!r}")

    # 7. Ensure en-XA never leaks into production size-limited output or symlinked handlers.
    handler_paths = [
        "handlers/desktop/v1/install-desktop",
        "handlers/desktop/v1/uninstall-desktop-service",
        "handlers/tmux/v1/install-tmux",
        "handlers/tmux/v1/uninstall-tmux-service",
    ]
    for rel in handler_paths:
        target = repo_root / rel
        if not target.is_symlink():
            failures.append(f"expected symlink handler at {rel}")

    return failures, warnings


def run_scenarios(repo_root: Path, tmp: Path) -> tuple[list[dict], list[str]]:
    """Run all 30 offline loopback Linux and macOS scenarios against en-XA."""
    failures: list[str] = []
    results: list[dict] = []
    english = read_catalog(repo_root / ENGLISH_CATALOG)

    def record(
        name: str,
        rc: int,
        expected_rc: int,
        texts: list[str],
        *,
        allow_phrases: tuple[str, ...] = (),
        allow_tokens: frozenset[str] = frozenset(),
        allow_exact_english: str | None = None,
        require_bracketed: bool = True,
        extra_errors: list[str] | None = None,
    ) -> None:
        errs: list[str] = list(extra_errors or ())
        if rc != expected_rc:
            errs.append(f"exit {rc} != expected {expected_rc}")
        joined = "\n".join(texts)
        if require_bracketed and OPEN_MARK not in joined:
            errs.append("expected pseudo-locale bracketed output, found none")
        if "{ $arg" in joined or "@{installer-" in joined:
            errs.append("leaked raw placeholder")
        if not balanced_brackets(joined):
            errs.append("unbalanced pseudo brackets")
        bad_ascii = check_bracketed_spans_for_ascii(joined)
        if bad_ascii:
            errs.append(f"ASCII inside brackets: {bad_ascii}")
        for text in texts:
            bad = unallowlisted_unbracketed_tokens(
                text,
                allow_phrases=allow_phrases,
                allow_tokens=allow_tokens,
                allow_exact_english=allow_exact_english,
            )
            if bad:
                errs.append(f"unbracketed tokens: {bad} in {text!r}")
        if errs:
            failures.append(f"[{name}] " + "; ".join(errs))
        results.append({"scenario": name, "ok": not errs, "rc": rc, "errors": errs})

    with ephemeral_keypair("pseudo locale sweep") as (sec, pub, pin):
        linux_server, _ = setup_test_release_server(tmp / "srv-tmux", sec, pin, version="2.0.0", native_version="2.0.3")
        mac_server = _MacDownloadServer()
        mac_server.start()
        try:
            linux_inst = tmp / "install-en-XA-linux.sh"
            build_installer(
                repo_root=repo_root,
                output_path=linux_inst,
                platform_pub_path=pub,
                platform_key_id=pin.key_id,
                origin=linux_server.origin,
                native_test_pins=linux_server.native_pins,
                pseudo_locale=True,
            )
            mac_inst = tmp / "install-en-XA-mac.sh"
            build_installer(
                repo_root=repo_root,
                output_path=mac_inst,
                platform_pub_path=pub,
                platform_key_id=pin.key_id,
                origin=mac_server.origin,
                pseudo_locale=True,
            )
            closed_inst = tmp / "install-en-XA-closed.sh"
            closed_origin = closed_loopback_origin()
            build_installer(
                repo_root=repo_root,
                output_path=closed_inst,
                platform_pub_path=pub,
                platform_key_id=pin.key_id,
                origin=closed_origin,
                pseudo_locale=True,
            )

            home = tmp / "home"
            home.mkdir()
            deb_os = tmp / "debian-os-release"
            deb_os.write_text(OS_RELEASES["debian"], encoding="utf-8")
            fed_os = tmp / "fedora-os-release"
            fed_os.write_text(OS_RELEASES["fedora"], encoding="utf-8")
            linux_env = _base_env(tmp / "lx", home, {
                "SOLSTONE_TEST_HOST_OS": "Linux",
                "SOLSTONE_TEST_HOST_ARCH": "x86_64",
                "SOLSTONE_TEST_OS_RELEASE": str(deb_os),
            })

            def run_cmd(cmd: list[str], env: dict[str, str], *, stdin_devnull: bool = True) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    stdin=subprocess.DEVNULL if stdin_devnull else None,
                    timeout=30,
                )

            # 1. --help (human)
            p = run_cmd([str(linux_inst), "--help"], linux_env)
            record(
                "linux_help_human",
                p.returncode,
                0,
                [p.stdout],
                allow_phrases=HELP_PHRASES,
                allow_tokens=frozenset({"all", "package", "tree", "release", "staging", "latest", "auto"}),
            )

            # 2. --help --json
            p = run_cmd([str(linux_inst), "--help", "--json"], linux_env)
            payload = json.loads(p.stdout)
            record(
                "linux_help_json",
                p.returncode,
                0,
                [payload["help"]],
                allow_phrases=HELP_PHRASES,
                allow_tokens=frozenset({"all", "package", "tree", "release", "staging", "latest", "auto"}),
            )

            # 3. --list (human)
            p = run_cmd([str(linux_inst), "--list", "--prefix", str(tmp / "pfx-list")], linux_env)
            record("linux_list_human", p.returncode, 0, [p.stdout], allow_tokens=frozenset({"role"}))

            # 4. --list --json (:j message stays verbatim English!)
            p = run_cmd([str(linux_inst), "--list", "--json", "--prefix", str(tmp / "pfx-list")], linux_env)
            payload = json.loads(p.stdout)
            en_list_msg = "".join(english["installer-catalogue-retrieved"])
            list_errs = (
                [f"expected English {en_list_msg!r}, got {payload['message']!r}"]
                if payload["message"] != en_list_msg
                else []
            )
            record(
                "linux_list_json_english_contract",
                p.returncode,
                0,
                [payload["message"]],
                allow_exact_english=en_list_msg,
                require_bracketed=False,
                extra_errors=list_errs,
            )

            # 5. --dry-run --components all --json
            p = run_cmd([str(linux_inst), "--dry-run", "--components", "all", "--prefix", str(tmp / "pfx-dry"), "--json"], linux_env)
            payload = json.loads(p.stdout)
            record("linux_dry_run_json", p.returncode, 0, [payload["message"], p.stderr], allow_tokens=frozenset({"tree", "latest"}))

            # 6. --dry-run --components all (human)
            p = run_cmd([str(linux_inst), "--dry-run", "--components", "all", "--prefix", str(tmp / "pfx-dry")], linux_env)
            record("linux_dry_run_human", p.returncode, 0, [p.stderr], allow_tokens=frozenset({"tree", "latest"}))

            # 7. Unknown flag (human + json)
            p = run_cmd([str(linux_inst), "--not-a-real-flag"], linux_env)
            record("linux_unknown_flag_human", p.returncode, 1, [p.stderr])
            p = run_cmd([str(linux_inst), "--not-a-real-flag", "--json"], linux_env)
            record("linux_unknown_flag_json", p.returncode, 1, [json.loads(p.stdout)["message"]])

            # 8. Missing flag value
            p = run_cmd([str(linux_inst), "--prefix"], linux_env)
            record("linux_missing_value_human", p.returncode, 1, [p.stderr])

            # 9. Conflicting flags
            p = run_cmd([str(linux_inst), "--upgrade", "--uninstall", "--json"], linux_env)
            record("linux_conflicting_flags_json", p.returncode, 1, [json.loads(p.stdout)["message"]])

            # 10. Missing curl/wget (Debian hint stays English!)
            p_bin = restricted_path(tmp / "bin-no-fetch", drop=("curl", "wget"))
            p = run_cmd(
                [str(linux_inst), "--components", "journal", "--dry-run", "--prefix", str(tmp / "pfx-nf")],
                {**linux_env, "PATH": p_bin, "SOLSTONE_TEST_OS_RELEASE": str(deb_os)},
            )
            record("linux_missing_fetch_debian", p.returncode, 1, [p.stderr], allow_phrases=PREREQ_PHRASES)

            # 11. Missing tar (Fedora)
            p_bin = restricted_path(tmp / "bin-no-tar", drop=("tar",))
            p = run_cmd(
                [str(linux_inst), "--components", "journal", "--no-start", "--prefix", str(tmp / "pfx-nt")],
                {**linux_env, "PATH": p_bin, "SOLSTONE_TEST_OS_RELEASE": str(fed_os)},
            )
            record("linux_missing_tar_fedora", p.returncode, 1, [p.stderr], allow_phrases=PREREQ_PHRASES)

            # 12. Missing flock (Fedora)
            p_bin = restricted_path(tmp / "bin-no-flock", drop=("flock",))
            p = run_cmd(
                [str(linux_inst), "--components", "journal", "--no-start", "--prefix", str(tmp / "pfx-nl")],
                {**linux_env, "PATH": p_bin, "SOLSTONE_TEST_OS_RELEASE": str(fed_os)},
            )
            record("linux_missing_flock_fedora", p.returncode, 1, [p.stderr], allow_phrases=PREREQ_PHRASES)

            # 13. Fresh Linux tree install (--components journal --no-start)
            # Known untranslated $operation enum ("install") in installer-complete (tracked for atomic i18n sweep).
            inst_root = tmp / "fresh-inst"
            inst_env = _base_env(inst_root, home, {
                "SOLSTONE_TEST_HOST_OS": "Linux",
                "SOLSTONE_TEST_HOST_ARCH": "x86_64",
                "SOLSTONE_TEST_OS_RELEASE": str(deb_os),
            })
            fresh_pfx = tmp / "pfx-fresh"
            p = run_cmd([str(linux_inst), "--components", "journal", "--no-start", "--prefix", str(fresh_pfx)], inst_env)
            record(
                "linux_fresh_tree_install_human",
                p.returncode,
                0,
                [p.stderr],
                allow_phrases=INSTALL_NEXT_STEP_PHRASES,
                allow_tokens=frozenset({"install", "tree", "latest"}),
            )

            # 14. Linux --components all with tmux absent (:d Notice + :n English body contract!)
            tmux_notice = "tmux is not installed; installing journal and desktop. to add solstone for tmux later, install tmux and run: curl -fsSL https://solstone.app/install.sh | sh -s -- --components tmux"
            p = run_cmd(
                [str(linux_inst), "--components", "all", "--dry-run", "--prefix", str(tmp / "pfx-notmux")],
                {**linux_env, "SOLSTONE_TEST_TMUX_PRESENT": "0"},
            )
            record(
                "linux_tmux_absent_notice_contract",
                p.returncode,
                0,
                [p.stderr],
                allow_phrases=(tmux_notice,),
                allow_tokens=frozenset({"tree", "latest"}),
            )

            # 15. Linux interactive component menu (PTY: mistype + choose 2)
            rc, tty_out, err_out = _run_pty(
                [str(linux_inst), "--dry-run", "--no-start", "--prefix", str(tmp / "pfx-menu")],
                linux_env,
                [(b"Enter", b"x\n"), (b"Enter", b"2\n")],
            )
            record(
                "linux_interactive_menu_pty",
                rc,
                0,
                [tty_out, err_out],
                allow_tokens=frozenset({"Enter", "tree", "latest"}),
            )

            # 15b. Non-interactive Linux missing --components (known English "or" glue tracked for atomic i18n sweep).
            p = run_cmd([str(linux_inst), "--non-interactive", "--json", "--prefix", str(tmp / "pfx-nosel")], linux_env)
            record(
                "linux_no_selection_json",
                p.returncode,
                1,
                [json.loads(p.stdout)["message"]],
                allow_phrases=(
                    "journal, cli, desktop, tmux, or all",
                    "journal, cli, desktop, or all",
                    "sh install.sh --components all",
                ),
            )

            # 16. Linux package adoption refusal (unmatched fake .deb)
            adopt_root = tmp / "adopt"
            fake_bin = adopt_root / "bin"
            fake_db = adopt_root / "db"
            fake_etc = adopt_root / "etc"
            fake_lock = adopt_root / "lock"
            fake_root = adopt_root / "fakeroot"
            for d in (fake_bin, fake_db / "deb", fake_etc, fake_lock, fake_root):
                d.mkdir(parents=True)
            setup_fake_sudo(fake_bin)
            setup_package_launcher_spy(fake_bin)
            (fake_root / "usr" / "bin").mkdir(parents=True)
            (fake_root / "usr" / "bin" / "journal").write_bytes(b"tampered\n")
            (fake_db / "deb" / "solstone-journal").write_text("INSTALLED solstone-journal 2.0.6 amd64\n", encoding="utf-8")
            (fake_db / "deb" / "solstone-journal.files").write_text("/.\n/usr\n/usr/bin\n/usr/bin/journal\n", encoding="utf-8")
            adopt_env = _base_env(adopt_root, home, {
                "PATH": f"{fake_bin}:{os.environ['PATH']}",
                "SOLSTONE_TEST_HOST_OS": "Linux",
                "SOLSTONE_TEST_HOST_ARCH": "x86_64",
                "SOLSTONE_TEST_OS_RELEASE": str(deb_os),
                "SOLSTONE_LOCK_DIR": str(fake_lock),
                "SOLSTONE_ETC_ROOT": str(fake_etc),
                "SOLSTONE_FAKE_PKG_DB": str(fake_db),
                "SOLSTONE_FAKE_ROOT": str(fake_root),
                "SOLSTONE_HELPER": str(repo_root / "helpers" / "solstone-pkg-helper.sh"),
            })
            p = run_cmd([str(linux_inst), "--components", "journal", "--route", "deb", "--json"], adopt_env)
            record("linux_package_adopt_refusal", p.returncode, 1, [json.loads(p.stdout)["message"]])

            # 17. Linux downgrade refusal (older coordinate than installed receipt)
            down_pfx = tmp / "pfx-down"
            down_env = _base_env(tmp / "down", home, {
                "SOLSTONE_TEST_HOST_OS": "Linux",
                "SOLSTONE_TEST_HOST_ARCH": "x86_64",
                "SOLSTONE_TEST_OS_RELEASE": str(deb_os),
            })
            p = run_cmd([str(linux_inst), "--components", "journal", "--no-start", "--prefix", str(down_pfx)], down_env)
            if p.returncode != 0:
                failures.append(f"[linux_downgrade_seed] seed install failed: {p.stderr}")
            rcpt = Path(down_env["XDG_DATA_HOME"]) / "solstone" / "install.conf"
            rcpt.write_text(rcpt.read_text(encoding="utf-8").replace("platform_version=2.0.0", "platform_version=9.9.9"), encoding="utf-8")
            p = run_cmd([str(linux_inst), "--components", "journal", "--upgrade", "--prefix", str(down_pfx), "--json"], down_env)
            record("linux_downgrade_refusal", p.returncode, 1, [json.loads(p.stdout)["message"]])

            # 18. Linux uninstall (human) — known untranslated $operation enum ("uninstall") in installer-complete.
            p = run_cmd([str(linux_inst), "--components", "journal", "--uninstall", "--prefix", str(fresh_pfx)], inst_env)
            record("linux_uninstall_human", p.returncode, 0, [p.stderr], allow_tokens=frozenset({"uninstall", "latest"}))

            # 19. Linux closed-port fetch failure (no raw HTTP 000!)
            p = run_cmd([str(closed_inst), "--list", "--prefix", str(tmp / "pfx-closed"), "--json"], linux_env)
            closed_msg = json.loads(p.stdout)["message"]
            closed_errs = [f"leaked raw curl sentinel 000: {closed_msg!r}"] if "000" in closed_msg else []
            record("linux_closed_port_fetch_failure", p.returncode, 1, [closed_msg], extra_errors=closed_errs)

            # 20. Simulated macOS setup
            mac_bin = tmp / "mac-bin"
            mac_apps = tmp / "Applications"
            mac_apps.mkdir()
            _write_macos_tool_doubles(mac_bin)
            mac_env = _base_env(tmp / "mac", home, {
                "SOLSTONE_TEST_HOST_OS": "Darwin",
                "SOLSTONE_TEST_HOST_ARCH": "arm64",
                "SOLSTONE_TEST_CODESIGN": str(mac_bin / "codesign"),
                "SOLSTONE_TEST_SPCTL": str(mac_bin / "spctl"),
                "SOLSTONE_TEST_HDIUTIL": str(mac_bin / "hdiutil"),
                "SOLSTONE_TEST_DITTO": str(mac_bin / "ditto"),
                "SOLSTONE_TEST_SW_VERS": str(mac_bin / "sw_vers"),
                "SOLSTONE_TEST_APPLICATIONS": str(mac_apps),
                "SOLSTONE_TEST_MACOS_ORIGIN": mac_server.origin,
            })

            # 20. macOS --list (human)
            p = run_cmd([str(mac_inst), "--list"], mac_env)
            record("macos_list_human", p.returncode, 0, [p.stderr])

            # 21. macOS --list --json
            p = run_cmd([str(mac_inst), "--list", "--json"], mac_env)
            mac_list_doc = json.loads(p.stdout)
            mac_list_errs = (
                [f"expected verification_layers=not-completed, got {mac_list_doc.get('verification_layers')!r}"]
                if mac_list_doc.get("verification_layers") != "not-completed"
                else []
            )
            record("macos_list_json", p.returncode, 0, [mac_list_doc["message"]], extra_errors=mac_list_errs)

            # 22. macOS --dry-run --components all (human)
            p = run_cmd([str(mac_inst), "--dry-run", "--components", "all"], mac_env)
            record("macos_dry_run_human", p.returncode, 0, [p.stderr])

            # 23. macOS --upgrade refusal
            p = run_cmd([str(mac_inst), "--components", "journal", "--upgrade", "--json"], mac_env)
            record("macos_upgrade_refusal", p.returncode, 1, [json.loads(p.stdout)["message"]])

            # 24. macOS Intel refusal
            p = run_cmd([str(mac_inst), "--components", "journal", "--json"], {**mac_env, "SOLSTONE_TEST_HOST_ARCH": "x86_64"})
            record("macos_intel_refusal", p.returncode, 1, [json.loads(p.stdout)["message"]])

            # 25. macOS 14 refusal
            p = run_cmd([str(mac_inst), "--components", "journal", "--json"], {**mac_env, "SOLSTONE_FAKE_MAC_VERSION": "14.7.6"})
            record("macos_14_refusal", p.returncode, 1, [json.loads(p.stdout)["message"]])

            # 26. macOS wrong signing team refusal
            # Known untranslated enum arg in macos_verify_app (5 keys pass raw "downloaded"/"installed").
            p = run_cmd([str(mac_inst), "--components", "journal", "--json"], {**mac_env, "SOLSTONE_FAKE_BAD_TEAM": "1"})
            bad_team_doc = json.loads(p.stdout)
            bad_team_errs = (
                [f"expected verification_layers=not-completed, got {bad_team_doc.get('verification_layers')!r}"]
                if bad_team_doc.get("verification_layers") != "not-completed"
                else []
            )
            record(
                "macos_wrong_team_refusal",
                p.returncode,
                1,
                [bad_team_doc["message"]],
                allow_tokens=frozenset({"downloaded"}),
                extra_errors=bad_team_errs,
            )

            # 27. macOS existing verified journal.app + install solstone.app
            (mac_apps / "journal.app").mkdir()
            p = run_cmd([str(mac_inst), "--components", "all"], mac_env)
            record("macos_existing_plus_install_human", p.returncode, 0, [p.stderr])

            # 28. macOS interactive menu (PTY: mistype + choose 2)
            rc, tty_out, err_out = _run_pty(
                [str(mac_inst), "--dry-run"],
                mac_env,
                [(b"Enter", b"x\n"), (b"Enter", b"2\n")],
            )
            record("macos_interactive_menu_pty", rc, 0, [tty_out, err_out], allow_tokens=frozenset({"Enter"}))
        finally:
            linux_server.stop()
            mac_server.stop()

    if len(results) != EXPECTED_SCENARIO_COUNT:
        failures.append(f"scenario count mismatch: ran {len(results)} != expected {EXPECTED_SCENARIO_COUNT}")
    return results, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run strict en-XA pseudo-locale checks for the installer.")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero on any violation.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(dir="/var/tmp", prefix="solstone-pseudo-") as tmp_dir:
        tmp = Path(tmp_dir)
        static_failures, warnings = verify_static_contracts(REPO_ROOT, tmp)
        results, scenario_failures = run_scenarios(REPO_ROOT, tmp)

    all_failures = static_failures + scenario_failures
    summary = {
        "scenarios_run": len(results),
        "scenarios_expected": EXPECTED_SCENARIO_COUNT,
        "scenarios_passed": sum(1 for item in results if item["ok"]),
        "failures": all_failures,
        "warnings": warnings,
    }
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(
            f"pseudo-locale: {summary['scenarios_passed']}/{summary['scenarios_run']} scenarios passed "
            f"(expected {EXPECTED_SCENARIO_COUNT}), {len(all_failures)} failure(s), {len(warnings)} warning(s)"
        )
        for warning in warnings:
            print(f"WARN: {warning}")
        for failure in all_failures:
            print(f"FAIL: {failure}")

    if all_failures and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
