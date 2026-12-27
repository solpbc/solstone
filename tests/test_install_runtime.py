# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""The downloadable script carries its own exact, trusted runtime."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests.install_test_helpers import HermeticInstallerTestCase

from solstone_platform.sign import ephemeral_keypair
from tests.test_install_tmux_authority import TmuxFixture
from tools.build_installer import build_installer

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestInstallRuntime(HermeticInstallerTestCase):
    def test_pending_tree_uses_selected_owned_version_for_readback_and_cleanup(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            script = build_installer(REPO_ROOT, root / "install.sh", is_production=True)
            content = script.read_text()
            entry = ('OPT_PREFIX="$1"; HOST_ARCH=x86_64; '
                     'tree_component_authority journal removal; '
                     'run_installed_journal "$OPT_PREFIX/current/bin" "$TREE_JOURNAL_VERSION" '
                     'setup --clean-uninstall --yes --installer-transaction')
            script.write_text(content.replace('main "$@"', entry))
            for selected in ("2.0.29", "2.0.30"):
                with self.subTest(selected=selected):
                    prefix = root / f"owned prefix {selected}"
                    binaries = prefix / "versions" / f"{selected}-abcdef" / "bin"
                    binaries.mkdir(parents=True)
                    (prefix / "current").symlink_to(f"versions/{selected}-abcdef")
                    (prefix / "install-receipt").write_text(
                        "route=tree\nrole=journal\njournal_version=2.0.29\n")
                    data_home = prefix / "data"
                    receipt = data_home / "solstone" / "install.conf"
                    receipt.parent.mkdir(parents=True)
                    receipt.write_text(
                        f"[component:journal]\nrole=journal\nroute=tree\nprefix={prefix}\n"
                        "arch=x86_64\nversion=2.0.30\nprior_version=2.0.29\nstatus=pending\n")
                    log = root / f"argv-{selected}.jsonl"
                    for name in ("journal", "solstone"):
                        executable = binaries / name
                        executable.write_text(
                            '#!/usr/bin/env python3\nimport json, os, sys\n'
                            'from pathlib import Path\n'
                            'with Path(os.environ["ARGUMENT_LOG"]).open("a") as f: '
                            'f.write(json.dumps(sys.argv) + "\\n")\n'
                            f'print("journal (solstone) {selected}")\n')
                        executable.chmod(0o755)
                    result = subprocess.run(
                        [str(script), str(prefix)],
                        env={**os.environ, "XDG_DATA_HOME": str(data_home), "ARGUMENT_LOG": str(log)},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    canonical = selected == "2.0.30"
                    command = [str(prefix / "current" / "bin" / ("solstone" if canonical else "journal"))]
                    if canonical:
                        command.append("journal")
                    self.assertEqual([json.loads(line) for line in log.read_text().splitlines()], [
                        [*command, "--version"],
                        [*command, "setup", "--clean-uninstall", "--yes", "--installer-transaction"],
                    ])
                    if canonical:
                        # A second entry point cannot escape the ownership proof.
                        launcher = binaries / "solstone"
                        launcher.rename(root / "foreign-solstone")
                        launcher.symlink_to(root / "foreign-solstone")
                        log.unlink()
                        result = subprocess.run(
                            [str(script), str(prefix)],
                            env={**os.environ, "XDG_DATA_HOME": str(data_home), "ARGUMENT_LOG": str(log)},
                            capture_output=True, text=True, timeout=10)
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("ownership-unknown", result.stderr)
                        self.assertFalse(log.exists())

    def _recording_executable(self, path: Path, version: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            '#!/usr/bin/env python3\nimport json, os, sys\n'
            'from pathlib import Path\n'
            'with Path(os.environ["ARGUMENT_LOG"]).open("a") as f: '
            'f.write(json.dumps(sys.argv) + "\\n")\n'
            f'print("journal (solstone) {version}")\n')
        path.chmod(0o755)

    def test_tree_without_journal_launcher_is_owned_and_cleaned_through_solstone(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            script = build_installer(REPO_ROOT, root / "install.sh", is_production=True)
            content = script.read_text()
            script.write_text(content.replace(
                'main "$@"', 'OPT_PREFIX="$1"; HOST_ARCH=x86_64; uninstall_tree_component journal'))
            version = "2.0.61"
            prefix = root / "owned prefix"
            binaries = prefix / "versions" / f"{version}-abcdef" / "bin"
            self._recording_executable(binaries / "solstone", version)
            (prefix / "current").symlink_to(f"versions/{version}-abcdef")
            (prefix / "install-receipt").write_text(
                f"route=tree\nrole=journal\njournal_version={version}\n")
            data_home = root / "data"
            receipt = data_home / "solstone" / "install.conf"
            receipt.parent.mkdir(parents=True)
            receipt.write_text(
                f"[component:journal]\nrole=journal\nroute=tree\nprefix={prefix}\n"
                f"arch=x86_64\nversion={version}\nstatus=installed\n")
            log = root / "argv.jsonl"
            # An update reads the installation as complete and owned.
            audit = root / "audit.sh"
            audit.write_text(content.replace(
                'main "$@"',
                'OPT_PREFIX="$1"; HOST_ARCH=x86_64; tree_component_authority journal complete; '
                'printf "%s\\n" "$TREE_JOURNAL_VERSION"'))
            audit.chmod(0o755)
            audited = subprocess.run(
                [str(audit), str(prefix)],
                env={**os.environ, "XDG_DATA_HOME": str(data_home), "ARGUMENT_LOG": str(log)},
                capture_output=True, text=True, timeout=10)
            self.assertEqual(audited.returncode, 0, audited.stderr)
            self.assertEqual(audited.stdout.splitlines()[-1], version)
            log.unlink()
            result = subprocess.run(
                [str(script), str(prefix)],
                env={**os.environ, "XDG_DATA_HOME": str(data_home), "ARGUMENT_LOG": str(log)},
                capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((binaries / "journal").exists())
            command = [str(prefix / "current" / "bin" / "solstone"), "journal"]
            log_lines = log.read_text().splitlines()
            self.assertEqual([json.loads(line) for line in log_lines], [
                [*command, "--version"],
                [*command, "setup", "--clean-uninstall", "--yes", "--installer-transaction"],
            ])

    def test_package_setup_runs_solstone_when_the_package_has_no_journal_launcher(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            script = build_installer(REPO_ROOT, root / "install.sh", is_production=True)
            content = script.read_text()
            script.write_text(content.replace(
                'main "$@"',
                'TEST_SEAM=1; OPT_NO_START=1; PC_ROLE=journal; PC_VERSION="$1"; package_run_setup'))
            fake_root = root / "fake root"
            for version, name in (("2.0.61", "solstone"), ("2.0.6", "journal")):
                with self.subTest(version=version):
                    bin_dir = fake_root / version / "usr" / "bin"
                    self._recording_executable(bin_dir / name, version)
                    log = root / f"argv-{version}.jsonl"
                    result = subprocess.run(
                        [str(script), version],
                        env={**os.environ, "SOLSTONE_FAKE_PKG_DB": str(root / "db"),
                             "SOLSTONE_FAKE_ROOT": str(fake_root / version), "ARGUMENT_LOG": str(log)},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    command = [str(bin_dir / name)] + (["journal"] if name == "solstone" else [])
                    self.assertEqual([json.loads(line) for line in log.read_text().splitlines()], [
                        [*command, "setup", "--yes", "--installer-transaction", "--skip-service"],
                    ])

    def test_a_fresh_journal_opens_with_a_link_and_setup_leaves_the_handoff_to_the_installer(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            script = build_installer(REPO_ROOT, root / "install.sh", is_production=True)
            content = script.read_text()
            script.write_text(content.replace(
                'main "$@"',
                'TEST_SEAM=1; HOST_OS=linux; HOST_ARCH=x86_64; OPT_PREFIX="$1"; SCRATCH_DIR="$2"; '
                'OPT_NO_PATH="$3"; SELECTED_COMPONENTS=journal; finish_journal_install'))
            log = root / "argv.jsonl"
            prefix = root / "prefix"
            executable = prefix / "current" / "bin" / "solstone"
            executable.parent.mkdir(parents=True)
            executable.write_text(
                '#!/usr/bin/env python3\nimport json, os, sys\n'
                'from pathlib import Path\n'
                'with Path(os.environ["ARGUMENT_LOG"]).open("a") as f: '
                'f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
                'if sys.argv[2] == "settings": print(\'{\\n  "dashboard_url": "http://localhost:6123"\\n}\')\n'
                'if sys.argv[2] == "open": sys.exit(int(os.environ.get("OPEN_EXIT", "0")))\n')
            executable.chmod(0o755)
            opener = root / "bin" / "xdg-open"
            opener.parent.mkdir()
            opener.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$ARGUMENT_LOG"\n')
            opener.chmod(0o755)
            scratch = root / "scratch"
            (scratch / "manifest/components/journal").mkdir(parents=True)
            status = ["journal", "settings", "convey", "status", "--json"]

            def run(version, display, open_exit="0", no_path="0"):
                (scratch / "manifest/components/journal/version").write_text(version + "\n")
                log.unlink(missing_ok=True)
                result = subprocess.run(
                    [str(script), str(prefix), str(scratch), no_path],
                    env={**os.environ, "ARGUMENT_LOG": str(log), "OPEN_EXIT": open_exit,
                         "PATH": f"{opener.parent}:{os.environ['PATH']}",
                         "DISPLAY": display, "WAYLAND_DISPLAY": ""},
                    capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                return [json.loads(line) if line.startswith("[") else line
                        for line in log.read_text().splitlines()], result.stderr

            calls, said = run("2.0.68", ":1")
            self.assertEqual(calls, [status, ["journal", "open", "/init"]])
            self.assertIn("finish setup in the browser that just opened. if you close it, run: solstone journal open /init", said)
            self.assertNotIn("localhost:6123", said)

            calls, said = run("2.0.68", ":1", open_exit="1")
            self.assertIn("finish setup: solstone journal open /init\nthe browser could not open.", said)

            calls, said = run("2.0.69", "")
            self.assertEqual(calls, [status])
            self.assertIn("-L 6123:127.0.0.1:6123", said)
            self.assertIn("then run solstone journal open /init --print-url on this computer", said)
            self.assertIn("after setup, run solstone journal open /app/network/ --print-url on this computer", said)
            self.assertNotIn("http://localhost", said)

            calls, said = run("2.0.68", "", no_path="1")
            self.assertIn(f"finish setup: '{executable}' journal open /init", said)

            # A journal from before the one-time link still opens at its address.
            calls, said = run("2.0.67", ":1")
            self.assertEqual(calls, [status, "http://localhost:6123/init"])

        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            script = build_installer(REPO_ROOT, root / "install.sh", is_production=True)
            script.write_text(script.read_text().replace(
                'main "$@"',
                'TEST_SEAM=1; OPT_NO_START="$1"; PC_ROLE=journal; PC_VERSION=2.0.68; package_run_setup'))
            bin_dir = root / "usr" / "bin"
            bin_dir.mkdir(parents=True)
            spy = bin_dir / "solstone"
            spy.write_text('#!/bin/sh\nprintf "%s\\n" "${SOLSTONE_INSTALLER_NO_HANDOFF:-unset}" > "$FLAG_LOG"\n')
            spy.chmod(0o755)
            flag = root / "flag"
            for no_start, expected in (("0", "1"), ("1", "unset")):
                with self.subTest(no_start=no_start):
                    result = subprocess.run(
                        [str(script), no_start],
                        env={**os.environ, "SOLSTONE_FAKE_PKG_DB": str(root / "db"),
                             "SOLSTONE_FAKE_ROOT": str(root), "FLAG_LOG": str(flag)},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(flag.read_text().strip(), expected)

    def test_the_app_says_what_keeps_its_windows_from_opening(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            script = build_installer(REPO_ROOT, root / "install.sh", is_production=True)
            script.write_text(script.read_text().replace(
                'main "$@"',
                'HOST_OS=linux; OPT_PREFIX="$1"; SELECTED_COMPONENTS="$2"; desktop_windows_hint'))
            app = root / "bin" / "solstone-linux"
            app.parent.mkdir()
            knows = '[ "$*" = "doctor --windows" ] && printf "a is missing\\nrun b\\n"'
            too_old = 'echo usage; echo "unexpected argument" >&2; exit 2'
            for body, components, display, said in (
                (knows, "journal desktop", ":1", "\na is missing\nrun b\n"),
                (knows, "desktop", "", ""),
                (knows, "journal", ":1", ""),
                ("exit 0", "desktop", ":1", ""),
                (too_old, "desktop", ":1", ""),
            ):
                with self.subTest(body=body, components=components, display=display):
                    app.write_text(f"#!/bin/sh\n{body}\n")
                    app.chmod(0o755)
                    result = subprocess.run(
                        [str(script), str(root), components],
                        env={**os.environ, "DISPLAY": display, "WAYLAND_DISPLAY": ""},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", said))

    def test_the_windows_hint_asks_the_app_that_was_just_installed(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            script = build_installer(REPO_ROOT, root / "install.sh", is_production=True)
            script.write_text(script.read_text().replace(
                'main "$@"',
                'HOST_OS=linux; TEST_SEAM=1; OPT_PREFIX="$1/tree"; SELECTED_COMPONENTS="$2"; '
                'PACKAGE_SELECTED_COMPONENTS="$3"; MOVE_DESKTOP_BIN="$4"; desktop_windows_hint'))
            for place in ("tree/bin", "fake/usr/bin", "moved/bin"):
                app = root / place / "solstone-linux"
                app.parent.mkdir(parents=True)
                app.write_text(f"#!/bin/sh\necho {place}\n")
                app.chmod(0o755)
            for components, packages, moved, asked in (
                ("desktop", "", "", "tree/bin"),
                ("desktop", "desktop", "", "fake/usr/bin"),
                ("tmux", "", str(root / "moved/bin/solstone-linux"), "moved/bin"),
            ):
                with self.subTest(asked=asked):
                    result = subprocess.run(
                        [str(script), str(root), components, packages, moved],
                        env={**os.environ, "DISPLAY": ":1", "SOLSTONE_FAKE_ROOT": str(root / "fake")},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual((result.returncode, result.stderr), (0, f"\n{asked}\n"))

    def test_current_and_historical_journal_invocations_preserve_argv_and_exit(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            script = build_installer(REPO_ROOT, root / "install.sh", is_production=True)
            content = script.read_text()
            script.write_text(content.replace('main "$@"', 'run_installed_journal "$@"'))
            binaries = root / "owned bin with spaces"
            binaries.mkdir()
            log = root / "argv.json"
            for name in ("journal", "solstone"):
                executable = binaries / name
                executable.write_text(
                    '#!/usr/bin/env python3\nimport json, os, sys\n'
                    'from pathlib import Path\n'
                    'Path(os.environ["ARGUMENT_LOG"]).write_text(json.dumps(sys.argv))\n'
                    'sys.exit(int(os.environ["COMMAND_EXIT"]))\n'
                )
                executable.chmod(0o755)
            tail = ["setup", "--journal", str(root / "journal with spaces"), "--skip-service"]
            for version in ("1.0.22", "2.0.9", "2.0.29", "2.0.30", "2.0.31-abcdef", "2.1.0"):
                canonical = version in ("2.0.30", "2.0.31-abcdef", "2.1.0")
                expected = [str(binaries / ("solstone" if canonical else "journal"))]
                if canonical:
                    expected.append("journal")
                for exit_code in (0, 80, 9):
                    with self.subTest(version=version, exit_code=exit_code):
                        result = subprocess.run(
                            [str(script), str(binaries), version, *tail],
                            env={**os.environ, "ARGUMENT_LOG": str(log), "COMMAND_EXIT": str(exit_code)},
                            capture_output=True, text=True, timeout=10,
                        )
                        self.assertEqual(result.returncode, exit_code, result.stderr)
                        self.assertEqual(json.loads(log.read_text()), [*expected, *tail])

    def test_materialized_runtime_preserves_source_bytes(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            root = Path(tmp)
            script = build_installer(REPO_ROOT, root / "install.sh", is_production=True)
            content = script.read_text()
            script.write_text(content.replace('main "$@"', 'SCRATCH_DIR="$1"; init_bundled_runtime'))
            staged = root / "staged"
            staged.mkdir()
            result = subprocess.run([str(script), str(staged)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            for source in [*REPO_ROOT.glob("handlers/*/v1/*"), REPO_ROOT / "helpers/solstone-pkg-helper.sh"]:
                target = staged / "runtime" / source.relative_to(REPO_ROOT)
                expected = source.read_bytes()
                if source.name == "solstone-pkg-helper.sh":
                    expected = expected.replace(b"\nALLOW_TEST_FLAGS=1\n", b"\nALLOW_TEST_FLAGS=0\n", 1)
                    self.assertIn(b"\nALLOW_TEST_FLAGS=0\n", expected)
                self.assertEqual(target.read_bytes(), expected)
                self.assertEqual(target.stat().st_mode & 0o777, 0o700)
            # An unwritable staging destination must fail, never continue.
            bad = root / "not-a-directory"
            bad.write_text("sentinel")
            failure = subprocess.run([str(script), str(bad)], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(failure.returncode, 0)
            self.assertIn("runtime-unavailable", failure.stderr)
            self.assertEqual(bad.read_text(), "sentinel")

    def test_signed_install_outside_checkout_ignores_ambient_handlers(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp, ephemeral_keypair("runtime platform") as (sec, pub, pin), ephemeral_keypair("runtime tmux") as (native_sec, _native_pub, native_pin):
            root = Path(tmp)
            fixture = TmuxFixture(root, sec, pub, pin, native_sec, native_pin)
            try:
                cwd = root / "empty"
                cwd.mkdir()
                poison = cwd / "handlers/tmux/v1/install-tmux"
                poison.parent.mkdir(parents=True)
                poison.write_text("#!/bin/sh\nexit 93\n")
                poison.chmod(0o755)
                env = {**os.environ, "HOME": str(root / "home"), "XDG_DATA_HOME": str(root / "data"), "XDG_CONFIG_HOME": str(root / "config")}
                args = [str(fixture.installer), "--components", "tmux", "--prefix", str(root / "prefix"), "--no-start", "--json"]
                for extra in ([], [], ["--uninstall"]):
                    result = subprocess.run([*args, *extra], cwd=cwd, env=env, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                    self.assertEqual(json.loads(result.stdout)["verification_layers"], "minisign+digest")
                fixture.signature.write_text("tampered\n")
                result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(json.loads(result.stdout)["root_code"], ("signature-invalid", "digest-mismatch"))
            finally:
                fixture.close()
