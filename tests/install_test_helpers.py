# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Helper utilities and mock loopback servers for installer unit tests."""

import atexit
from contextlib import ExitStack, contextmanager
from functools import cache, partial
import hashlib
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from solstone_platform.generate import generate_platform_manifest
from solstone_platform.pins import MinisignPin
from solstone_platform.publish import compare_semver
from solstone_platform.schema import TMUX_RETIREMENT_FLOOR
from solstone_platform.sign import ephemeral_keypair
from tools.fixture_builder import build_tiny_natives

REPO_ROOT = Path(__file__).resolve().parent.parent


def _host_config_snapshot(home: Path) -> dict[str, tuple[str, str]]:
    """Detect installer tests that mutate the invoking user's configuration."""
    state = {}
    for relative in (".config/solstone", ".config/systemd/user"):
        root = home / relative
        if not root.exists():
            continue
        for path in (root, *root.rglob("*")):
            key = str(path.relative_to(home))
            if path.is_symlink():
                state[key] = ("symlink", os.readlink(path))
            elif path.is_file():
                state[key] = ("file", hashlib.sha256(path.read_bytes()).hexdigest())
            elif path.is_dir():
                state[key] = ("directory", "")
    return state


class HermeticInstallerTestCase(unittest.TestCase):
    """Give each installer test a private home and refuse host service access."""

    def run(self, result=None):
        real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        before = _host_config_snapshot(real_home)
        with tempfile.TemporaryDirectory(prefix="solstone-install-test-", dir="/var/tmp") as temporary:
            root = Path(temporary)
            for name in ("home", "config", "data", "runtime", "bin"):
                (root / name).mkdir(mode=0o700)
            marker = root / "host-systemctl-attempted"
            write_path_stub(
                root / "bin",
                "systemctl",
                f'printf "%s\\n" "$*" >> "{marker}"\nexit 97\n',
            )
            isolated = {
                "HOME": str(root / "home"),
                "XDG_CONFIG_HOME": str(root / "config"),
                "XDG_DATA_HOME": str(root / "data"),
                "XDG_RUNTIME_DIR": str(root / "runtime"),
                "DBUS_SESSION_BUS_ADDRESS": f"unix:path={root / 'no-user-bus'}",
                "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
            }
            with patch.dict(os.environ, isolated):
                outcome = super().run(result)
            if marker.exists():
                raise AssertionError(f"installer test reached host systemctl: {marker.read_text()}")
        after = _host_config_snapshot(real_home)
        if before != after:
            changed = sorted(before.keys() ^ after.keys())
            changed.extend(key for key in before.keys() & after.keys() if before[key] != after[key])
            raise AssertionError(f"installer test changed real user configuration: {changed}")
        return outcome


def receipt_section(receipt: bytes, name: str) -> bytes:
    marker = f"[{name}]\n".encode()
    start = receipt.index(marker)
    next_section = receipt.find(b"\n[", start + len(marker))
    return receipt[start:] if next_section == -1 else receipt[start:next_section + 1]


def write_path_stub(bin_dir: Path, name: str, body: str) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    path = bin_dir / name
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def setup_package_launcher_spy(bin_dir: Path) -> Path:
    return write_path_stub(
        bin_dir,
        "package-journal-spy",
        'if [ "$1" = settings ]; then printf \'{\\n  "dashboard_url": "http://localhost:6234"\\n}\\n\'; exit 0; fi\n'
        "if [ -n \"${SOLSTONE_PACKAGE_SETUP_LOG:-}\" ]; then\n"
        "  printf 'argv0=%s\\n' \"$0\" >> \"$SOLSTONE_PACKAGE_SETUP_LOG\"\n"
        "  for arg do printf 'arg=%s\\n' \"$arg\" >> \"$SOLSTONE_PACKAGE_SETUP_LOG\"; done\n"
        "  printf '%s\\n' -- >> \"$SOLSTONE_PACKAGE_SETUP_LOG\"\n"
        "fi\n"
        "exit \"${SOLSTONE_PACKAGE_SETUP_EXIT:-0}\"\n",
    )


class QuietHTTPRequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        self.server.request_paths.append(self.path)
        super().do_GET()

    def log_message(self, format, *args):
        pass


class LoopbackServer:
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.native_pins = None
        handler = partial(QuietHTTPRequestHandler, directory=str(root_dir))
        self.httpd = HTTPServer(("127.0.0.1", 0), handler)
        self.httpd.request_paths = []
        self.port = self.httpd.server_port
        self.origin = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def request_paths(self):
        return self.httpd.request_paths

    def start(self):
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def setup_fake_sudo(bin_dir: Path) -> Path:
    """Create a mock sudo binary in bin_dir that enforces -n flag and delegates without root."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    sudo_script = bin_dir / "sudo"
    sudo_script.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = \"-v\" ]; then\n"
        "  exit 0\n"
        "fi\n"
        "if [ \"$1\" != \"-n\" ]; then\n"
        "  echo 'sudo: a password is required' >&2\n"
        "  exit 1\n"
        "fi\n"
        "shift\n"
        "exec \"$@\"\n",
        encoding="utf-8",
    )
    sudo_script.chmod(0o755)
    return sudo_script


def make_v2_bootstrap_script(revision: int = 2, takeover: bool = True, journal_cli: bool = False) -> bytes:
    # With journal_cli, the payload also carries a solstone command that logs what
    # it is asked and answers with SOLSTONE_TEST_JOURNAL_STATUS.
    solstone_cli = (
        '  printf \'%s\\n\' \'#!/bin/sh\' \'[ -z "${SOLSTONE_TEST_JOURNAL_LOG:-}" ] || printf "%s\\n" "$*" >> "$SOLSTONE_TEST_JOURNAL_LOG"\' \'exit "${SOLSTONE_TEST_JOURNAL_STATUS:-0}"\' > "$PREFIX/versions/2.0.6-fixture/bin/solstone"\n'
        f"  chmod +x \"$PREFIX/versions/2.0.6-fixture/bin/solstone\"\n"
    ) if journal_cli else ""
    return (
        f"#!/bin/sh\n"
        f"BOOTSTRAP_REVISION={revision}\n"
        f"BOOTSTRAP_CONTRACT_VERSION=2\n"
        + ("BOOTSTRAP_PLATFORM_TAKEOVER=1\n" if takeover else "")
        + f"ROLE='journal'\n"
        f"PREFIX=''\n"
        f"DRY_RUN=0\n"
        f"if [ -n \"${{SOLSTONE_BOOTSTRAP_ARGS_LOG:-}}\" ]; then\n"
        f"  : > \"$SOLSTONE_BOOTSTRAP_ARGS_LOG\"\n"
        f"  for ARG do printf '%s\\n' \"$ARG\" >> \"$SOLSTONE_BOOTSTRAP_ARGS_LOG\"; done\n"
        f"fi\n"
        f"if [ -n \"${{SOLSTONE_BOOTSTRAP_ENV_LOG:-}}\" ]; then\n"
        f"  printf '%s\\n' \"lang=${{SOLSTONE_INSTALL_LANG-}}\" >> \"$SOLSTONE_BOOTSTRAP_ENV_LOG\"\n"
        f"  printf '%s\\n' \"handoff=${{SOLSTONE_INSTALLER_NO_HANDOFF-}}\" >> \"$SOLSTONE_BOOTSTRAP_ENV_LOG\"\n"
        f"  printf '%s\\n' solstone-bootstrap-stdout-marker\n"
        f"fi\n"
        f"while [ $# -gt 0 ]; do\n"
        f"  case \"$1\" in\n"
        f"    --role) ROLE=\"$2\"; shift 2 ;;\n"
        f"    --prefix) PREFIX=\"$2\"; shift 2 ;;\n"
        f"    --dry-run) DRY_RUN=1; shift 1 ;;\n"
        f"    *) shift 1 ;;\n"
        f"  esac\n"
        f"done\n"
        f"[ \"${{SOLSTONE_BOOTSTRAP_FAIL_EARLY:-0}}\" = 0 ] || exit 2\n"
        f"[ \"${{SOLSTONE_BOOTSTRAP_INTERRUPT:-0}}\" = 0 ] || {{ kill -INT \"$PPID\"; exit 130; }}\n"
        f"if [ -n \"$PREFIX\" ] && [ \"$DRY_RUN\" -eq 0 ]; then\n"
        f"  mkdir -p \"$PREFIX/bin\" \"$PREFIX/versions/2.0.6-fixture/bin\"\n"
        '  printf \'%s\\n\' \'#!/bin/sh\' \'if [ "$1" = settings ]; then printf "{\\n  \\"dashboard_url\\": \\"http://localhost:%s\\"\\n}\\n" "${SOLSTONE_FIXTURE_PORT:-6123}"; exit 0; fi\' "echo $ROLE 2.0.6" > "$PREFIX/versions/2.0.6-fixture/bin/journal"\n'
        f"  chmod +x \"$PREFIX/versions/2.0.6-fixture/bin/journal\"\n"
        + solstone_cli +
        f"  ln -sfn \"versions/2.0.6-fixture\" \"$PREFIX/current\"\n"
        f"  printf 'schema_version=1\\njournal_version=2.0.6\\nlane=release\\norigin=fixture\\narchitecture=x86_64\\ninstaller_revision=1\\nbootstrap_revision={revision}\\nroute=tree\\nsignature_verification=verified\\nrole=%s\\njournal_state=existing\\nservice_policy=skip-service\\nsetup_status=complete\\n' \"$ROLE\" > \"$PREFIX/install-receipt\"\n"
        f"fi\n"
        f"[ \"${{SOLSTONE_BOOTSTRAP_FAIL:-0}}\" = 0 ] || exit \"${{SOLSTONE_BOOTSTRAP_FAIL_STATUS:-7}}\"\n"
        f"exit 0\n"
    ).encode("utf-8")


@cache
def _fixture_native_keys():
    # Multiple catalogues served to the same installer share a trust root.
    with ExitStack() as stack:
        keys = tuple(stack.enter_context(ephemeral_keypair("installer fixture native key")) for _ in range(3))
        atexit.register(stack.pop_all().close)
    return keys


def sign_fixture_file(path: Path, key: Path) -> None:
    """Sign the bytes as given, including fixtures with deliberately invalid JSON."""
    subprocess.run(["minisign", "-S", "-s", str(key), "-m", str(path)], check=True, capture_output=True)


def setup_test_release_server(
    work_dir: Path,
    sec_key_path: Path,
    pin: MinisignPin,
    lane: str = "release",
    version: str = "2.0.0",
    min_installer_revision: int = 1,
    bootstrap_revision: int = 2,
    bootstrap_takeover: bool = True,
    corrupt_manifest: bool = False,
    corrupt_signature: bool = False,
    duplicate_key: bool = False,
    native_version: str = "2.0.3",
    desktop_version: str | None = None,
    tmux_version: str | None = None,
    desktop_runtime_version: str | None = None,
    native_build_marker: str = "",
    desktop_arches: tuple[str, ...] = ("x86_64",),
    bootstrap_journal_cli: bool = False,
) -> tuple[LoopbackServer, Path]:
    server_root = work_dir / "www"
    server_root.mkdir(parents=True, exist_ok=True)

    repo_retirement_floor = TMUX_RETIREMENT_FLOOR
    repo_desktop_min = (REPO_ROOT / "compat" / "terminal_capture_desktop_minimum").read_text(encoding="utf-8").strip()

    effective_desktop_version = desktop_version
    if min_installer_revision >= repo_retirement_floor:
        cur_desk = desktop_version or native_version
        if compare_semver(cur_desk, repo_desktop_min) < 0:
            effective_desktop_version = repo_desktop_min

    # Build tiny natives with ephemeral keys and v2 bootstrap double
    v2_boot = make_v2_bootstrap_script(
        revision=bootstrap_revision, takeover=bootstrap_takeover, journal_cli=bootstrap_journal_cli
    )
    fixture_keys = iter(_fixture_native_keys())

    @contextmanager
    def retained_key(_comment):
        yield next(fixture_keys)

    with patch("tools.fixture_builder.ephemeral_keypair", retained_key):
        pin_set, native_dirs = build_tiny_natives(
            target_dir=work_dir / "natives",
            bootstrap_script=v2_boot,
            min_bootstrap_revision=bootstrap_revision,
            native_version=native_version,
            desktop_version=effective_desktop_version,
            tmux_version=tmux_version,
            desktop_runtime_version=desktop_runtime_version,
            native_build_marker=native_build_marker,
            desktop_arches=desktop_arches,
        )

    server = LoopbackServer(server_root)
    server.native_pins = pin_set
    server.start()

    if min_installer_revision < repo_retirement_floor:
        gen_floor = min_installer_revision
        gen_tmux_dir = native_dirs["tmux"]
    else:
        gen_floor = min_installer_revision
        gen_tmux_dir = None

    manifest_bytes = generate_platform_manifest(
        version=version,
        lane=lane,
        created_unix=1773820000,
        source_commit="3075c36b12fad469d4c9c0ab4555908fe8ecca1b",
        platform_key_id=pin.key_id,
        repo_root=REPO_ROOT,
        journal_dir=native_dirs["journal"],
        desktop_dir=native_dirs["desktop"],
        tmux_dir=gen_tmux_dir,
        minimum_installer_revision=gen_floor,
        journal_origin=server.origin,
        pins=pin_set,
    )

    if duplicate_key:
        manifest_bytes = manifest_bytes.replace(b'"schema_version":1,', b'"schema_version":1,"schema_version":1,')
    elif corrupt_manifest:
        manifest_bytes = manifest_bytes + b"\nINVALID_EXTRA_JSON"

    # Setup web root structure: solstone/{lane}/latest and solstone/{lane}/{version}/...
    lane_dir = server_root / "solstone" / lane
    ver_dir = lane_dir / version
    ver_dir.mkdir(parents=True, exist_ok=True)

    # Write latest
    (lane_dir / "latest").write_text(f"{version}\n", encoding="utf-8")

    # Write manifest
    manifest_path = ver_dir / "platform.json"
    manifest_path.write_bytes(manifest_bytes)

    sign_fixture_file(manifest_path, sec_key_path)
    if corrupt_signature:
        (ver_dir / "platform.json.minisig").write_bytes(b"corrupted signature bytes\n")

    # Copy journal bootstrap
    j_ver = "2.0.6"
    j_bootstrap_dir = server_root / "solstone-journal" / lane / j_ver
    j_bootstrap_dir.mkdir(parents=True, exist_ok=True)
    (j_bootstrap_dir / f"solstone-journal-{j_ver}-install.sh").write_bytes(v2_boot)

    # Copy all component variant archives (tar.gz, deb, rpm) to ver_dir.
    for comp_dir in native_dirs.values():
        for archive in comp_dir.rglob("*"):
            if archive.is_file() and archive.suffix in (".gz", ".deb", ".rpm"):
                shutil.copy2(archive, ver_dir / archive.name)

    # Journal native authority objects publish beside platform.json. The delegated
    # bootstrap remains under its separate solstone-journal coordinate above.
    for authority_file in native_dirs["journal"].rglob("*"):
        if not authority_file.is_file():
            continue
        if authority_file.name.endswith((".manifest.json", ".manifest.json.minisig", ".release", ".sha256")):
            shutil.copy2(authority_file, ver_dir / authority_file.name)

    # Desktop's signed producer manifest is also verified by the orchestrator
    # before payload work, so publish the exact authority pair beside platform.json.
    for authority_file in native_dirs["desktop"].glob("*.rust-release-manifest.json*"):
        if authority_file.is_file():
            shutil.copy2(authority_file, ver_dir / authority_file.name)

    # Tmux delegates trust to its signed aggregate sums plus one arch target.
    for authority_file in native_dirs["tmux"].iterdir():
        if authority_file.is_file() and (
            authority_file.name in ("SHA256SUMS", "SHA256SUMS.minisig")
            or authority_file.name.endswith(".target.json")
        ):
            shutil.copy2(authority_file, ver_dir / authority_file.name)

    return server, server_root


def snapshot_paths(*roots: Path) -> dict:
    """Capture file bytes and links without following links into owner data."""
    snapshot = {}
    for root in roots:
        paths = [root, *root.rglob("*")] if root.is_dir() else [root]
        for path in paths:
            if path.is_symlink():
                snapshot[str(path)] = ("link", os.readlink(path))
            elif path.is_file():
                snapshot[str(path)] = ("file", path.read_bytes(), path.stat().st_mode)
            elif path.is_dir():
                snapshot[str(path)] = ("directory",)
    return snapshot
