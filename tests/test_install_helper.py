# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Test Families 10 & 11: Privileged helper opcode protocols and package phase recovery."""

import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import tempfile
import unittest

from tests.install_test_helpers import HermeticInstallerTestCase

from solstone_platform.sign import ephemeral_keypair
from tests.install_test_helpers import (
    receipt_section,
    setup_fake_sudo,
    setup_package_launcher_spy,
    setup_test_release_server,
    write_path_stub,
)
from tools.fixture_builder import create_tiny_deb, create_tiny_synthetic_rpm
from tools.build_installer import build_installer

REPO_ROOT = Path(__file__).resolve().parent.parent
HELPER_SCRIPT = REPO_ROOT / "helpers" / "solstone-pkg-helper.sh"


class TestInstallHelper(HermeticInstallerTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/var/tmp")
        self.work_dir = Path(self.tmp.name)
        self.lock_dir = self.work_dir / "lock"
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self.etc_root = self.work_dir / "etc"
        self.etc_root.mkdir(parents=True, exist_ok=True)
        self.fake_pkg_db = self.work_dir / "fake_db"
        self.fake_pkg_db.mkdir(parents=True, exist_ok=True)
        self.stage_dir = self.work_dir / "stage"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.bin_dir = self.work_dir / "bin"
        setup_fake_sudo(self.bin_dir)

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def _file_meta(path: Path) -> tuple[str, int]:
        data = path.read_bytes()
        return hashlib.sha256(data).hexdigest(), len(data)

    def _plan_cmd(self, pkg_type: str, archive: Path, extra: str = "", caller_pid: int | None = None) -> str:
        sha, size = self._file_meta(archive)
        pid = os.getpid() if caller_pid is None else caller_pid
        return f"PLAN_PKG {pkg_type} {archive} {sha} {size} {pid}{extra}\n"

    def _apply_cmd(self, pkg_type: str, staged: str, action: str, sha: str, size: int, extra: str = "") -> str:
        return f"APPLY_PKG {pkg_type} {staged} {action} {sha} {size}{extra}\n"

    def _install_cmd(self, pkg_type: str, archive: Path, extra: str = "") -> str:
        sha, size = self._file_meta(archive)
        return f"INSTALL_PKG {pkg_type} {archive} {sha} {size}{extra}\n"

    def run_helper(
        self,
        stdin_text: str,
        extra_flags: list[str] | None = None,
        *,
        fake_db: bool = True,
        env: dict[str, str] | None = None,
        include_stage_dir: bool = True,
    ) -> subprocess.CompletedProcess:
        flags = ["--lock-dir", str(self.lock_dir), "--etc-root", str(self.etc_root)]
        if include_stage_dir:
            flags.extend(["--stage-dir", str(self.stage_dir)])
        if fake_db:
            flags.extend(["--fake-pkg-db", str(self.fake_pkg_db)])
        if extra_flags:
            flags.extend(extra_flags)
        cmd = [str(HELPER_SCRIPT)] + flags
        return subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, env=env)

    def test_helper_ping_pong(self):
        proc = self.run_helper("PING\n")
        self.assertEqual(proc.returncode, 0, f"Helper failed: {proc.stderr}")
        self.assertEqual(proc.stdout.strip(), "PONG")

    def test_real_removal_diagnostics_and_failure_stay_out_of_protocol(self):
        manager_bin = self.work_dir / "manager-bin"
        env = {**os.environ, "PATH": f"{manager_bin}:{os.environ['PATH']}"}
        for manager, route in (("dpkg", "deb"), ("rpm", "rpm")):
            for code in (0, 1):
                write_path_stub(manager_bin, manager, f"echo removing; echo diagnostic >&2; exit {code}\n")
                result = self.run_helper(f"REMOVE_PKG {route} solstone-tmux\n", fake_db=False, env=env)
                self.assertEqual(result.returncode, code)
                self.assertEqual(result.stdout.strip(), "OK" if code == 0 else "ERROR:remove-failed")
                self.assertIn("removing", result.stderr)
                self.assertIn("diagnostic", result.stderr)

    def test_delete_receipt_removes_only_a_receipt_without_components(self):
        receipt = self.etc_root / "solstone" / "install.conf"
        receipt.parent.mkdir(parents=True, exist_ok=True)

        for body in (b"", b"[solstone]\nschema_version=1\nplatform_version=2.0.0\nlane=release\n"):
            with self.subTest(size=len(body)):
                receipt.write_bytes(body)
                proc = self.run_helper("DELETE_ETC_RECEIPT\n")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stdout.strip(), "OK")
                self.assertFalse(receipt.exists())

        proc = self.run_helper("DELETE_ETC_RECEIPT\n")
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_delete_receipt_refuses_a_receipt_that_records_a_component(self):
        receipt = self.etc_root / "solstone" / "install.conf"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        body = (
            b"[solstone]\nschema_version=1\nplatform_version=2.0.0\nlane=release\n"
            b"[component:tmux]\nphase=complete\nstatus=installed\nrole=tmux\n"
        )
        receipt.write_bytes(body)
        proc = self.run_helper("DELETE_ETC_RECEIPT\n")
        self.assertNotEqual(proc.stdout.strip(), "OK")
        self.assertTrue(proc.stdout.startswith("ERROR:"))
        self.assertEqual(receipt.read_bytes(), body)

    def test_helper_unknown_opcode_refused(self):
        proc = self.run_helper("FOOBAR\n")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ERROR:unknown-opcode", proc.stderr)

    def test_helper_metacharacters_refused_before_mutation(self):
        canary = self.work_dir / "canary.txt"
        proc = self.run_helper(f"INSTALL_PKG deb /tmp/pkg.deb; touch {canary}\n")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ERROR:metacharacters-rejected", proc.stderr)
        self.assertFalse(canary.exists(), "Command injection executed!")

    def test_helper_newline_and_extra_operands_refused(self):
        proc = self.run_helper("PING extra operand\n")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ERROR:invalid-ping-operands", proc.stderr)

    def test_helper_relative_and_escaped_path_refused(self):
        dummy_sha = "0" * 64
        proc = self.run_helper(f"INSTALL_PKG deb relative/path.deb {dummy_sha} 12\n")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ERROR:path-not-absolute", proc.stderr)

        proc2 = self.run_helper(f"INSTALL_PKG deb /tmp/../etc/passwd {dummy_sha} 12\n")
        self.assertNotEqual(proc2.returncode, 0)
        self.assertIn("ERROR:path-unsafe", proc2.stderr)

    def test_helper_write_etc_receipt_and_lock_preservation(self):
        body = "[solstone]\nphase=complete\n"
        body_len = len(body.encode("utf-8"))
        proc = self.run_helper(f"WRITE_ETC_RECEIPT {body_len}\n{body}")
        self.assertEqual(proc.returncode, 0, f"Write receipt failed: {proc.stderr}")

        receipt_file = self.etc_root / "solstone" / "install.conf"
        self.assertTrue(receipt_file.is_file())
        self.assertEqual(receipt_file.read_text(encoding="utf-8"), body)

        # Ensure lock file is intact and not unlinked
        lock_file = self.lock_dir / "lock"
        self.assertTrue(lock_file.exists(), "Lock file inode was deleted")

    def test_helper_query_protocol_and_fake_archive_identity(self):
        query_bin = self.work_dir / "query-bin"
        query_env = {**os.environ, "PATH": f"{query_bin}:{os.environ['PATH']}"}
        write_path_stub(
            query_bin,
            "dpkg-query",
            "printf 'install ok installed\\tsolstone-journal\\t2.0.6\\tamd64\\n'\n",
        )
        installed = self.run_helper("QUERY_PKG deb solstone-journal\n", fake_db=False, env=query_env)
        self.assertEqual(installed.returncode, 0)
        self.assertEqual(installed.stdout, "INSTALLED solstone-journal 2.0.6 amd64\n")

        write_path_stub(
            query_bin,
            "dpkg-query",
            "printf 'deinstall ok config-files\\tsolstone-journal\\t2.0.6\\tamd64\\n'\n",
        )
        config_files = self.run_helper("QUERY_PKG deb solstone-journal\n", fake_db=False, env=query_env)
        self.assertEqual(config_files.returncode, 0)
        self.assertEqual(config_files.stdout, "CONFIG_FILES solstone-journal 2.0.6 amd64\n")

        write_path_stub(query_bin, "dpkg-query", "printf 'hold ok installed\\tsolstone-journal\\t2.0.6\\tamd64\\n'\n")
        malformed = self.run_helper("QUERY_PKG deb solstone-journal\n", fake_db=False, env=query_env)
        self.assertNotEqual(malformed.returncode, 0)
        self.assertEqual(malformed.stdout, "ERROR:query-malformed\n")

        write_path_stub(query_bin, "dpkg-query", "exit 1\n")
        absent = self.run_helper("QUERY_PKG deb solstone-journal\n", fake_db=False, env=query_env)
        self.assertEqual(absent.returncode, 0)
        self.assertEqual(absent.stdout, "ABSENT\n")

        write_path_stub(query_bin, "dpkg-query", "exit 2\n")
        failed = self.run_helper("QUERY_PKG deb solstone-journal\n", fake_db=False, env=query_env)
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(failed.stdout, "ERROR:query-failed\n")

        write_path_stub(
            query_bin,
            "rpm",
            "printf 'solstone-journal\\t2.0.6-1\\tx86_64\\n'\n",
        )
        rpm = self.run_helper("QUERY_PKG rpm solstone-journal\n", fake_db=False, env=query_env)
        self.assertEqual(rpm.returncode, 0)
        self.assertEqual(rpm.stdout, "INSTALLED solstone-journal 2.0.6-1 x86_64\n")

        archive = self.work_dir / "solstone-journal_2.0.6_amd64.deb"
        create_tiny_deb(archive, "solstone-journal", "2.0.6", "amd64", "journal", b"#!/bin/sh\nexit 0\n")
        fake = self.run_helper(self._install_cmd("deb", archive))
        self.assertEqual(fake.returncode, 0, fake.stderr + fake.stdout)
        self.assertEqual(fake.stdout, "OK\n")
        record = self.fake_pkg_db / "deb" / "solstone-journal"
        self.assertEqual(record.read_text(encoding="utf-8"), "INSTALLED solstone-journal 2.0.6 amd64\n")

        epoch_archive = self.work_dir / "solstone-journal_epoch_amd64.deb"
        create_tiny_deb(
            epoch_archive,
            "solstone-journal",
            "1:2.0.6",
            "amd64",
            "journal",
            b"#!/bin/sh\nexit 0\n",
        )
        epoch_fake = self.run_helper(self._install_cmd("deb", epoch_archive))
        self.assertEqual(epoch_fake.returncode, 0, epoch_fake.stderr + epoch_fake.stdout)
        self.assertEqual(epoch_fake.stdout, "OK\n")
        self.assertEqual(record.read_text(encoding="utf-8"), "INSTALLED solstone-journal 1:2.0.6 amd64\n")

        rpm_archive = self.work_dir / "solstone-journal-2.0.6-1.x86_64.rpm"
        create_tiny_synthetic_rpm(rpm_archive, "solstone-journal", "2.0.6", "x86_64", "journal", b"#!/bin/sh\nexit 0\n")
        fake_rpm = self.run_helper(self._install_cmd("rpm", rpm_archive))
        self.assertEqual(fake_rpm.returncode, 0, fake_rpm.stderr + fake_rpm.stdout)
        self.assertEqual(fake_rpm.stdout, "OK\n")
        rpm_record = self.fake_pkg_db / "rpm" / "solstone-journal"
        self.assertEqual(rpm_record.read_text(encoding="utf-8"), "INSTALLED solstone-journal 2.0.6-1 x86_64\n")

        record.write_text("INSTALLED solstone-journal 2.0.6 arm64\n", encoding="utf-8")
        wrong_arch = self.run_helper("QUERY_PKG deb solstone-journal\n")
        self.assertEqual(wrong_arch.returncode, 0)
        self.assertEqual(wrong_arch.stdout, "INSTALLED solstone-journal 2.0.6 arm64\n")

    def test_helper_missing_query_tool_and_real_install_stdout_isolated(self):
        minimal_bin = self.work_dir / "minimal-bin"
        for command in ("mkdir", "chmod", "flock"):
            write_path_stub(minimal_bin, command, f"exec /usr/bin/{command} \"$@\"\n")
        missing_env = {**os.environ, "PATH": str(minimal_bin)}
        missing = self.run_helper("QUERY_PKG deb solstone-journal\n", fake_db=False, env=missing_env)
        self.assertNotEqual(missing.returncode, 0)
        self.assertEqual(missing.stdout, "ERROR:query-unavailable\n")

        archive = self.work_dir / "solstone-journal_2.0.6_amd64.deb"
        create_tiny_deb(archive, "solstone-journal", "2.0.6", "amd64", "journal", b"#!/bin/sh\nexit 0\n")
        manager_bin = self.work_dir / "manager-bin"
        state_file = self.work_dir / "manager-state"
        write_path_stub(
            manager_bin,
            "apt-get",
            "printf 'ordinary package-manager warning\\n'\n"
            ": > \"$SOLSTONE_MANAGER_STATE\"\n"
            "exit 0\n",
        )
        write_path_stub(
            manager_bin,
            "dpkg-query",
            "if [ -f \"$SOLSTONE_MANAGER_STATE\" ]; then\n"
            "  printf 'install ok installed\\tsolstone-journal\\t2.0.6\\tamd64\\n'\n"
            "  exit 0\n"
            "fi\n"
            "exit 1\n",
        )
        manager_env = {
            **os.environ,
            "PATH": f"{manager_bin}:{os.environ['PATH']}",
            "SOLSTONE_MANAGER_STATE": str(state_file),
        }
        installed = self.run_helper(self._install_cmd("deb", archive), fake_db=False, env=manager_env)
        self.assertEqual(installed.returncode, 0, installed.stderr + installed.stdout)
        self.assertIn("ordinary package-manager warning", installed.stderr)
        self.assertEqual(installed.stdout, "OK\n")

    def test_helper_receipt_failures_preserve_existing_file(self):
        receipt_file = self.etc_root / "solstone" / "install.conf"
        receipt_file.parent.mkdir()
        receipt_file.write_bytes(b"old-receipt\n")

        truncated = self.run_helper("WRITE_ETC_RECEIPT 12\nshort")
        self.assertNotEqual(truncated.returncode, 0)
        self.assertEqual(truncated.stdout, "ERROR:receipt-truncated\n")
        self.assertEqual(receipt_file.read_bytes(), b"old-receipt\n")

        empty = self.run_helper("WRITE_ETC_RECEIPT 0\n\n")
        self.assertEqual(empty.returncode, 0, empty.stderr)
        self.assertEqual(empty.stdout, "OK\n")
        self.assertTrue(receipt_file.is_file())
        self.assertEqual(receipt_file.read_bytes(), b"")

        receipt_file.unlink()
        receipt_file.mkdir()
        directory = self.run_helper("WRITE_ETC_RECEIPT 1\nx")
        self.assertNotEqual(directory.returncode, 0)
        self.assertEqual(directory.stdout, "ERROR:receipt-dest-invalid\n")
        self.assertTrue(receipt_file.is_dir())

        receipt_file.rmdir()
        receipt_file.symlink_to(self.work_dir / "other")
        symlink = self.run_helper("WRITE_ETC_RECEIPT 1\nx")
        self.assertNotEqual(symlink.returncode, 0)
        self.assertEqual(symlink.stdout, "ERROR:receipt-dest-invalid\n")

        receipt_file.unlink()
        receipt_file.mkdir()
        unreadable = self.run_helper("READ_ETC_RECEIPT\n")
        self.assertNotEqual(unreadable.returncode, 0)
        self.assertEqual(unreadable.stdout, "ERROR:receipt-read-failed\n")

    def test_family_11_package_crash_recovery_and_downgrade(self):
        with ephemeral_keypair("test pkg helper family 11") as (sec, pub, pin):
            server, _ = setup_test_release_server(self.work_dir, sec, pin)
            try:
                installer = self.work_dir / "install.sh"
                build_installer(
                    repo_root=REPO_ROOT,
                    output_path=installer,
                    platform_pub_path=pub,
                    platform_key_id=pin.key_id,
                    origin=server.origin,
                    override_installer_revision=23,
                    native_test_pins=server.native_pins,
                )

                env = os.environ.copy()
                env["PATH"] = f"{self.bin_dir}:{env['PATH']}"
                env["SOLSTONE_LOCK_DIR"] = str(self.lock_dir)
                env["SOLSTONE_ETC_ROOT"] = str(self.etc_root)
                env["SOLSTONE_FAKE_PKG_DB"] = str(self.fake_pkg_db)
                env["SOLSTONE_HELPER"] = str(HELPER_SCRIPT)
                fake_root = self.work_dir / "fake-root"
                launcher = setup_package_launcher_spy(self.bin_dir)
                setup_log = self.work_dir / "setup.log"
                env["SOLSTONE_FAKE_ROOT"] = str(fake_root)
                env["SOLSTONE_FAKE_JOURNAL_LAUNCHER"] = str(launcher)
                env["SOLSTONE_PACKAGE_SETUP_LOG"] = str(setup_log)

                # 1. First installation via --route package
                proc = subprocess.run(
                    [str(installer), "--route", "package", "--components", "journal", "--json"],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertEqual(proc.returncode, 0, f"Package install failed: {proc.stderr}\n{proc.stdout}")
                res = json.loads(proc.stdout.strip())
                self.assertEqual(res["status"], "success")

                # Verify install.log has 1 entry
                log_file = self.fake_pkg_db / "install.log"
                self.assertTrue(log_file.is_file())
                installs = [l for l in log_file.read_text().splitlines() if l.strip()]
                self.assertEqual(len(installs), 1)

                # 2. Simulate death at package payload phase.
                receipt_file = self.etc_root / "solstone" / "install.conf"
                content = receipt_file.read_text(encoding="utf-8")
                journal_section = receipt_section(content.encode("utf-8"), "component:journal").decode("utf-8")
                payload_section = journal_section.replace("phase=complete", "phase=payload").replace("status=installed", "status=payload")
                receipt_file.write_text(content.replace(journal_section, payload_section), encoding="utf-8")

                # Rerun installer --route package --components journal
                proc2 = subprocess.run(
                    [str(installer), "--route", "package", "--components", "journal", "--json"],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertEqual(proc2.returncode, 0, f"Recovery install failed: {proc2.stderr}\n{proc2.stdout}")

                # Verify recovery completed setup without re-installing package.
                content_after = receipt_file.read_text(encoding="utf-8")
                self.assertIn("phase=complete", receipt_section(content_after.encode("utf-8"), "component:journal").decode("utf-8"))
                installs_after = [l for l in log_file.read_text().splitlines() if l.strip()]
                self.assertEqual(len(installs_after), 1, f"Expected exactly 1 install line in install.log, got {len(installs_after)}")
                setup_lines = setup_log.read_text(encoding="utf-8").splitlines()
                self.assertEqual(sum(line == "arg=setup" for line in setup_lines), 2)

                # 3. Test exact-version downgrade refusal with a matching owned record.
                # Version 3.0.0 is post-namespace (>= 2.0.30), so plant a pre-bridge solstone launcher.
                pre_bridge_sol = fake_root / "usr" / "bin" / "solstone"
                pre_bridge_sol.write_text(
                    "#!/bin/sh\necho 'unrecognized flag: --verify-target' >&2\nexit 64\n",
                    encoding="utf-8",
                )
                pre_bridge_sol.chmod(0o755)
                pkg_file = self.fake_pkg_db / "deb" / "solstone-journal"
                pkg_file.write_text("INSTALLED solstone-journal 3.0.0 amd64\n", encoding="utf-8")
                content = receipt_file.read_text(encoding="utf-8")
                journal_section = receipt_section(content.encode("utf-8"), "component:journal").decode("utf-8")
                owned_newer = journal_section.replace("package_version=2.0.6", "package_version=3.0.0")
                receipt_file.write_text(content.replace(journal_section, owned_newer), encoding="utf-8")

                receipt_before = receipt_file.read_bytes()
                db_before = pkg_file.read_bytes()
                installs_before = log_file.read_bytes()
                server.request_paths.clear()
                proc3 = subprocess.run(
                    [str(installer), "--route", "package", "--components", "journal", "--json"],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertNotEqual(proc3.returncode, 0)
                res3 = json.loads(proc3.stdout.strip())
                self.assertEqual(res3["status"], "refusal")
                self.assertEqual(res3["root_code"], "downgrade-refused")
                self.assertEqual(receipt_file.read_bytes(), receipt_before)
                self.assertEqual(pkg_file.read_bytes(), db_before)
                self.assertEqual(log_file.read_bytes(), installs_before)
                self.assertFalse(any(path.endswith((".deb", ".rpm")) for path in server.request_paths))

                # Sibling with --confirm-package-command
                server.request_paths.clear()
                proc4 = subprocess.run(
                    [str(installer), "--confirm-package-command", "--route", "package", "--components", "journal", "--json"],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertNotEqual(proc4.returncode, 0)
                res4 = json.loads(proc4.stdout.strip())
                self.assertEqual(res4["status"], "refusal")
                self.assertEqual(res4["root_code"], "downgrade-refused")
                self.assertEqual(receipt_file.read_bytes(), receipt_before)
                self.assertEqual(pkg_file.read_bytes(), db_before)
                self.assertEqual(log_file.read_bytes(), installs_before)
                self.assertFalse(any(path.endswith((".deb", ".rpm")) for path in server.request_paths))
            finally:
                server.stop()

    def test_helper_deb_plan_and_apply_argv_and_isolation(self):
        archive = self.work_dir / "solstone-journal_2.0.6_amd64.deb"
        create_tiny_deb(archive, "solstone-journal", "2.0.6", "amd64", "journal", b"#!/bin/sh\nexit 0\n")
        manager_bin = self.work_dir / "deb-manager-bin"
        spy_log = self.work_dir / "apt-spy.log"
        write_path_stub(
            manager_bin,
            "apt-get",
            f'printf "env=%s argv=%s\\n" "$DEBIAN_FRONTEND" "$*" >> "{spy_log}"\n'
            'printf "apt-get stdout message\\n"\n'
            'printf "apt-get stderr message\\n" >&2\n'
            'exit 0\n',
        )
        write_path_stub(
            manager_bin,
            "dpkg-query",
            f'if [ -f "{spy_log}" ]; then\n'
            '  printf "install ok installed\\tsolstone-journal\\t2.0.6\\tamd64\\n"\n'
            '  exit 0\n'
            'fi\n'
            'exit 1\n',
        )
        env = {
            **os.environ,
            "PATH": f"{manager_bin}:{os.environ['PATH']}",
        }
        # 1. PLAN_PKG stages the exact package into helper-owned storage
        sha, size = self._file_meta(archive)
        plan = self.run_helper(self._plan_cmd("deb", archive), fake_db=False, env=env)
        self.assertEqual(plan.returncode, 0, plan.stderr + plan.stdout)
        tokens = plan.stdout.strip().split()
        staged_path = tokens[3]
        self.assertTrue(staged_path.startswith(f"{self.stage_dir}/pkg."), staged_path)
        self.assertTrue(staged_path.endswith(f"/{archive.name}"), staged_path)
        self.assertTrue(Path(staged_path).is_file())
        expected_plan = f"PLAN deb reinstall {staged_path} apt-get update; DEBIAN_FRONTEND=noninteractive apt-get install -y --reinstall --no-remove {staged_path}\n"
        self.assertEqual(plan.stdout, expected_plan)
        self.assertFalse(spy_log.exists(), "apt-get ran during PLAN_PKG")

        # 2. APPLY_PKG executes the exact displayed staged pathname and removes the slot
        applied = self.run_helper(self._apply_cmd("deb", staged_path, "reinstall", sha, size), fake_db=False, env=env)
        self.assertEqual(applied.returncode, 0, applied.stderr + applied.stdout)
        self.assertEqual(applied.stdout, "OK\n")
        self.assertIn("apt-get stdout message", applied.stderr)
        self.assertIn("apt-get stderr message", applied.stderr)
        self.assertTrue(spy_log.exists())
        self.assertEqual(
            spy_log.read_text(encoding="utf-8").splitlines(),
            ["env= argv=update", f"env=noninteractive argv=install -y --reinstall --no-remove {staged_path}"],
        )
        self.assertFalse(Path(staged_path).exists())

    def test_helper_rpm_plan_and_apply_install_vs_reinstall(self):
        archive = self.work_dir / "solstone-journal-2.0.6-1.x86_64.rpm"
        create_tiny_synthetic_rpm(archive, "solstone-journal", "2.0.6", "x86_64", "journal", b"#!/bin/sh\nexit 0\n")
        manager_bin = self.work_dir / "rpm-manager-bin"
        dnf_log = self.work_dir / "dnf-spy.log"
        state_file = self.work_dir / "rpm-state.txt"
        state_file.write_text("ABSENT\n", encoding="utf-8")
        write_path_stub(
            manager_bin,
            "dnf",
            f'printf "argv=%s\\n" "$*" >> "{dnf_log}"\n'
            f'printf "INSTALLED\\n" > "{state_file}"\n'
            'exit 0\n',
        )
        write_path_stub(
            manager_bin,
            "rpm",
            'for arg do\n'
            '  case "$arg" in\n'
            '    *-qp*|-qp)\n'
            '      exec /usr/bin/rpm "$@"\n'
            '      ;;\n'
            '  esac\n'
            'done\n'
            f'state=$(cat "{state_file}" 2>/dev/null || echo ABSENT)\n'
            'if [ "$state" = "INSTALLED" ]; then\n'
            '  printf "solstone-journal\\t2.0.6-1\\tx86_64\\n"\n'
            '  exit 0\n'
            'fi\n'
            'exit 1\n',
        )
        env = {
            **os.environ,
            "PATH": f"{manager_bin}:{os.environ['PATH']}",
        }
        # Case A: Absent identity -> plans and applies "install"
        sha, size = self._file_meta(archive)
        plan_install = self.run_helper(self._plan_cmd("rpm", archive), fake_db=False, env=env)
        self.assertEqual(plan_install.returncode, 0, plan_install.stderr + plan_install.stdout)
        staged_install = plan_install.stdout.strip().split()[3]
        self.assertTrue(staged_install.startswith(f"{self.stage_dir}/pkg."), staged_install)
        expected_plan_install = f"PLAN rpm install {staged_install} dnf -y --setopt=localpkg_gpgcheck=False install {staged_install}\n"
        self.assertEqual(plan_install.stdout, expected_plan_install)

        apply_install = self.run_helper(self._apply_cmd("rpm", staged_install, "install", sha, size), fake_db=False, env=env)
        self.assertEqual(apply_install.returncode, 0, apply_install.stderr + apply_install.stdout)
        self.assertEqual(apply_install.stdout, "OK\n")
        self.assertTrue(dnf_log.exists())
        self.assertEqual(
            dnf_log.read_text(encoding="utf-8").strip(),
            f"argv=-y --setopt=localpkg_gpgcheck=False install {staged_install}",
        )

        # Now state_file has INSTALLED.
        # Case B: Installed identity -> plans and applies "reinstall"
        dnf_log.unlink()
        plan_reinstall = self.run_helper(self._plan_cmd("rpm", archive), fake_db=False, env=env)
        self.assertEqual(plan_reinstall.returncode, 0, plan_reinstall.stderr + plan_reinstall.stdout)
        staged_reinstall = plan_reinstall.stdout.strip().split()[3]
        expected_plan_reinstall = f"PLAN rpm reinstall {staged_reinstall} dnf -y --setopt=localpkg_gpgcheck=False reinstall {staged_reinstall}\n"
        self.assertEqual(plan_reinstall.stdout, expected_plan_reinstall)

        apply_reinstall = self.run_helper(self._apply_cmd("rpm", staged_reinstall, "reinstall", sha, size), fake_db=False, env=env)
        self.assertEqual(apply_reinstall.returncode, 0, apply_reinstall.stderr + apply_reinstall.stdout)
        self.assertEqual(apply_reinstall.stdout, "OK\n")
        self.assertEqual(
            dnf_log.read_text(encoding="utf-8").strip(),
            f"argv=-y --setopt=localpkg_gpgcheck=False reinstall {staged_reinstall}",
        )

    def test_zypper_desktop_requests_recommendations_on_minimal_systems(self):
        archive = self.work_dir / "solstone-linux-2.0.6-1.x86_64.rpm"
        create_tiny_synthetic_rpm(archive, "solstone-linux", "2.0.6", "x86_64", "solstone-linux", b"#!/bin/sh\nexit 0\n")
        # Run with the utilities from this host, except for dnf. This reproduces
        # the command selection even when the test runner has both managers.
        manager_bin = self.work_dir / "suse-bin"
        manager_bin.mkdir()
        for utility in ("mkdir", "flock", "awk", "dirname", "cat", "rm", "mktemp", "dd", "stat", "sha256sum", "chmod", "mv", "id"):
            (manager_bin / utility).symlink_to(Path("/usr/bin") / utility)
        write_path_stub(manager_bin, "rpm", 'case "$1" in -qp*) exec /usr/bin/rpm "$@";; *) exit 1;; esac\n')
        write_path_stub(manager_bin, "zypper", 'exit 0\n')
        env = {**os.environ, "PATH": str(manager_bin)}
        for extra, switch in (("", "--recommends"), (" no-weak-deps", "--no-recommends")):
            plan = self.run_helper(self._plan_cmd("rpm", archive, extra=extra), fake_db=False, env=env)
            self.assertEqual(plan.returncode, 0, plan.stderr + plan.stdout)
            staged = plan.stdout.strip().split()[3]
            self.assertIn(f"zypper --non-interactive install --allow-unsigned-rpm {switch} {staged}", plan.stdout)
            self.run_helper(f"CLEAN_PKG_STAGE {staged} {os.getpid()}\n", fake_db=False, env=env)

    def test_helper_rpm_stale_plan_refused(self):
        archive = self.work_dir / "solstone-journal-2.0.6-1.x86_64.rpm"
        create_tiny_synthetic_rpm(archive, "solstone-journal", "2.0.6", "x86_64", "journal", b"#!/bin/sh\nexit 0\n")
        manager_bin = self.work_dir / "stale-manager-bin"
        dnf_log = self.work_dir / "dnf-stale.log"
        state_file = self.work_dir / "stale-state.txt"
        state_file.write_text("ABSENT\n", encoding="utf-8")
        write_path_stub(
            manager_bin,
            "dnf",
            f'printf "%s\\n" "$*" >> "{dnf_log}"\nexit 0\n',
        )
        write_path_stub(
            manager_bin,
            "rpm",
            'for arg do\n'
            '  case "$arg" in\n'
            '    *-qp*|-qp)\n'
            '      exec /usr/bin/rpm "$@"\n'
            '      ;;\n'
            '  esac\n'
            'done\n'
            f'state=$(cat "{state_file}" 2>/dev/null || echo ABSENT)\n'
            'if [ "$state" = "INSTALLED" ]; then\n'
            '  printf "solstone-journal\\t2.0.6-1\\tx86_64\\n"\n'
            '  exit 0\n'
            'fi\n'
            'exit 1\n',
        )
        env = {
            **os.environ,
            "PATH": f"{manager_bin}:{os.environ['PATH']}",
        }
        sha, size = self._file_meta(archive)
        plan = self.run_helper(self._plan_cmd("rpm", archive), fake_db=False, env=env)
        self.assertEqual(plan.returncode, 0, plan.stderr + plan.stdout)
        self.assertIn("install", plan.stdout)
        staged = plan.stdout.strip().split()[3]

        # State flips to INSTALLED before apply
        state_file.write_text("INSTALLED\n", encoding="utf-8")
        applied = self.run_helper(self._apply_cmd("rpm", staged, "install", sha, size), fake_db=False, env=env)
        self.assertNotEqual(applied.returncode, 0)
        self.assertEqual(applied.stdout, "ERROR:stale-plan\n")
        self.assertFalse(dnf_log.exists())
        self.assertFalse(Path(staged).exists())

    def test_helper_archive_missing_and_unparseable_with_basename(self):
        dummy_sha = "a" * 64
        missing = self.work_dir / "missing-solstone-journal.deb"
        plan_missing = self.run_helper(f"PLAN_PKG deb {missing} {dummy_sha} 12 {os.getpid()}\n", fake_db=False)
        self.assertNotEqual(plan_missing.returncode, 0)
        self.assertEqual(plan_missing.stdout, f"ERROR:archive-missing {missing.name}\n")

        apply_missing = self.run_helper(f"APPLY_PKG deb {missing} reinstall {dummy_sha} 12\n", fake_db=False)
        self.assertNotEqual(apply_missing.returncode, 0)
        self.assertEqual(apply_missing.stdout, "ERROR:stale-plan\n")

        install_missing = self.run_helper(f"INSTALL_PKG deb {missing} {dummy_sha} 12\n", fake_db=False)
        self.assertNotEqual(install_missing.returncode, 0)
        self.assertEqual(install_missing.stdout, f"ERROR:archive-missing {missing.name}\n")

        garbage = self.work_dir / "garbage-solstone-journal.deb"
        garbage.write_bytes(b"not a deb file\n")
        g_sha, g_size = self._file_meta(garbage)
        plan_garbage = self.run_helper(f"PLAN_PKG deb {garbage} {g_sha} {g_size} {os.getpid()}\n", fake_db=False)
        self.assertNotEqual(plan_garbage.returncode, 0)
        self.assertEqual(plan_garbage.stdout, f"ERROR:archive-unparseable {garbage.name}\n")

        apply_garbage = self.run_helper(f"APPLY_PKG deb {garbage} reinstall {g_sha} {g_size}\n", fake_db=False)
        self.assertNotEqual(apply_garbage.returncode, 0)
        self.assertEqual(apply_garbage.stdout, "ERROR:stale-plan\n")

        install_garbage = self.run_helper(f"INSTALL_PKG deb {garbage} {g_sha} {g_size}\n", fake_db=False)
        self.assertNotEqual(install_garbage.returncode, 0)
        self.assertEqual(install_garbage.stdout, f"ERROR:archive-unparseable {garbage.name}\n")

    def test_helper_rpm_query_failure_before_manager(self):
        archive = self.work_dir / "solstone-journal-2.0.6-1.x86_64.rpm"
        create_tiny_synthetic_rpm(archive, "solstone-journal", "2.0.6", "x86_64", "journal", b"#!/bin/sh\nexit 0\n")
        manager_bin = self.work_dir / "query-fail-manager-bin"
        dnf_log = self.work_dir / "dnf-query-fail.log"
        write_path_stub(
            manager_bin,
            "dnf",
            f'printf "%s\\n" "$*" >> "{dnf_log}"\nexit 0\n',
        )
        write_path_stub(
            manager_bin,
            "rpm",
            'for arg do\n'
            '  case "$arg" in\n'
            '    *-qp*|-qp)\n'
            '      exec /usr/bin/rpm "$@"\n'
            '      ;;\n'
            '  esac\n'
            'done\n'
            'exit 2\n',
        )
        env = {
            **os.environ,
            "PATH": f"{manager_bin}:{os.environ['PATH']}",
        }
        plan = self.run_helper(self._plan_cmd("rpm", archive), fake_db=False, env=env)
        self.assertNotEqual(plan.returncode, 0)
        self.assertEqual(plan.stdout, "ERROR:query-failed\n")
        self.assertFalse(dnf_log.exists())

        sha, size = self._file_meta(archive)
        apply_res = self.run_helper(self._apply_cmd("rpm", str(archive), "install", sha, size), fake_db=False, env=env)
        self.assertNotEqual(apply_res.returncode, 0)
        self.assertEqual(apply_res.stdout, "ERROR:stale-plan\n")
        self.assertFalse(dnf_log.exists())

    def test_helper_staging_bounds_symlink_fifo_umask_and_tamper(self):
        archive = self.work_dir / "solstone-journal_2.0.6_amd64.deb"
        create_tiny_deb(archive, "solstone-journal", "2.0.6", "amd64", "journal", b"#!/bin/sh\nexit 0\n")
        sha, size = self._file_meta(archive)

        # Missing operands and > 16 GiB expected_bytes rejected
        self.assertNotEqual(self.run_helper(f"PLAN_PKG deb {archive}\n").returncode, 0)
        self.assertNotEqual(self.run_helper(f"APPLY_PKG deb {archive} reinstall\n").returncode, 0)
        self.assertNotEqual(self.run_helper(f"INSTALL_PKG deb {archive}\n").returncode, 0)
        huge = self.run_helper(f"PLAN_PKG deb {archive} {sha} 17179869185 {os.getpid()}\n")
        self.assertNotEqual(huge.returncode, 0)

        # Symlink source rejected (O_NOFOLLOW)
        sym = self.work_dir / "sym-solstone-journal.deb"
        sym.symlink_to(archive)
        sym_res = self.run_helper(f"PLAN_PKG deb {sym} {sha} {size} {os.getpid()}\n")
        self.assertNotEqual(sym_res.returncode, 0)
        self.assertEqual(sym_res.stdout, f"ERROR:archive-missing {sym.name}\n")

        # FIFO source rejected without hanging (O_NONBLOCK)
        fifo = self.work_dir / "fifo-solstone-journal.deb"
        os.mkfifo(fifo)
        fifo_res = subprocess.run(
            [
                str(HELPER_SCRIPT),
                "--lock-dir", str(self.lock_dir),
                "--etc-root", str(self.etc_root),
                "--stage-dir", str(self.stage_dir),
            ],
            input=f"PLAN_PKG deb {fifo} {sha} {size} {os.getpid()}\n",
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertNotEqual(fifo_res.returncode, 0)
        self.assertEqual(fifo_res.stdout, f"ERROR:archive-missing {fifo.name}\n")

        # Non-root umask 022 still produces 0600 staged file and 0700 .meta / 0600 .plan
        old_umask = os.umask(0o022)
        try:
            plan = self.run_helper(self._plan_cmd("deb", archive))
        finally:
            os.umask(old_umask)
        self.assertEqual(plan.returncode, 0, plan.stderr + plan.stdout)
        staged = Path(plan.stdout.strip().split()[3])
        slot_name = staged.parent.name
        plan_file = self.stage_dir / ".meta" / f"{slot_name}.plan"
        self.assertEqual(stat.S_IMODE(staged.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE((self.stage_dir / ".meta").stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(plan_file.stat().st_mode), 0o600)

        # Modified staged bytes -> ERROR:digest-mismatch and slot removed
        data = bytearray(staged.read_bytes())
        data[-1] ^= 0xFF
        staged.write_bytes(bytes(data))
        bad_bytes = self.run_helper(self._apply_cmd("deb", str(staged), "reinstall", sha, size))
        self.assertNotEqual(bad_bytes.returncode, 0)
        self.assertEqual(bad_bytes.stdout, "ERROR:digest-mismatch\n")
        self.assertFalse(staged.parent.exists())
        self.assertFalse(plan_file.exists())

        # Hardlink alias (nlink > 1) -> refused and slot removed
        plan2 = self.run_helper(self._plan_cmd("deb", archive))
        staged2 = Path(plan2.stdout.strip().split()[3])
        alias = self.work_dir / "alias.deb"
        os.link(staged2, alias)
        bad_link = self.run_helper(self._apply_cmd("deb", str(staged2), "reinstall", sha, size))
        self.assertNotEqual(bad_link.returncode, 0)
        self.assertTrue(bad_link.stdout.startswith("ERROR:"), bad_link.stdout)
        self.assertFalse(staged2.parent.exists())

        # Modified .plan -> ERROR:stale-plan and slot removed
        plan3 = self.run_helper(self._plan_cmd("deb", archive))
        staged3 = Path(plan3.stdout.strip().split()[3])
        pf3 = self.stage_dir / ".meta" / f"{staged3.parent.name}.plan"
        pf3.write_text(pf3.read_text().replace("action=reinstall", "action=install"))
        bad_plan = self.run_helper(self._apply_cmd("deb", str(staged3), "reinstall", sha, size))
        self.assertNotEqual(bad_plan.returncode, 0)
        self.assertEqual(bad_plan.stdout, "ERROR:stale-plan\n")
        self.assertFalse(staged3.parent.exists())

        # Wrong size operand -> ERROR:digest-mismatch and slot removed
        plan4 = self.run_helper(self._plan_cmd("deb", archive))
        staged4 = Path(plan4.stdout.strip().split()[3])
        bad_size = self.run_helper(self._apply_cmd("deb", str(staged4), "reinstall", sha, size + 1))
        self.assertNotEqual(bad_size.returncode, 0)
        self.assertEqual(bad_size.stdout, "ERROR:digest-mismatch\n")
        self.assertFalse(staged4.parent.exists())

    def test_helper_live_slot_concurrency_spoofed_pid_rss_and_sigkill_sweep(self):
        archive = self.work_dir / "solstone-journal_2.0.6_amd64.deb"
        create_tiny_deb(archive, "solstone-journal", "2.0.6", "amd64", "journal", b"#!/bin/sh\nexit 0\n")
        sha, size = self._file_meta(archive)

        # Spawn a live owner Python process that stages a slot with its own PID,
        # then allocates memory (shifting /proc/<pid>/stat field 22 rss, keeping field 20 starttime).
        owner_code = (
            "import os, subprocess, sys\n"
            f"cmd = [{str(HELPER_SCRIPT)!r}, '--lock-dir', {str(self.lock_dir)!r}, "
            f"'--etc-root', {str(self.etc_root)!r}, '--stage-dir', {str(self.stage_dir)!r}]\n"
            f"line = f'PLAN_PKG deb {archive} {sha} {size} {{os.getpid()}}\\n'\n"
            "r = subprocess.run(cmd, input=line, capture_output=True, text=True)\n"
            "print(f'PID={os.getpid()}', flush=True)\n"
            "print(r.stdout.strip(), flush=True)\n"
            "buf = bytearray(16 * 1024 * 1024)\n"
            "for i in range(0, len(buf), 4096): buf[i] = 1\n"
            "print('RSS_BUMPED', flush=True)\n"
            "sys.stdin.read()\n"
        )
        owner = subprocess.Popen(
            ["python3", "-c", owner_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert owner.stdout is not None
            pid_line = owner.stdout.readline().strip()
            plan_line = owner.stdout.readline().strip()
            rss_line = owner.stdout.readline().strip()
            self.assertEqual(rss_line, "RSS_BUMPED")
            owner_pid = int(pid_line.split("=", 1)[1])
            staged = Path(plan_line.split()[3])
            self.assertTrue(staged.is_file())

            # Sibling concurrent PLAN_PKG refuses ERROR:package-locked without deleting owner's slot
            sibling = self.run_helper(self._plan_cmd("deb", archive))
            self.assertNotEqual(sibling.returncode, 0)
            self.assertEqual(sibling.stdout, "ERROR:package-locked\n")
            self.assertTrue(staged.is_file(), "live slot must remain intact after RSS bump")

            # Non-ancestor spoofing owner_pid is refused on SWEEP, CLEAN, and PLAN
            for spoof_cmd in (
                f"SWEEP_PKG_STAGE {owner_pid}\n",
                f"CLEAN_PKG_STAGE {staged} {owner_pid}\n",
                f"PLAN_PKG deb {archive} {sha} {size} {owner_pid}\n",
            ):
                sp = self.run_helper(spoof_cmd)
                self.assertNotEqual(sp.returncode, 0, spoof_cmd)
                self.assertEqual(sp.stdout, "ERROR:package-locked\n", spoof_cmd)
                self.assertTrue(staged.is_file(), spoof_cmd)

            # SIGKILL the owner (exit trap cannot run)
            os.kill(owner.pid, signal.SIGKILL)
            owner.wait(timeout=5)
            self.assertTrue(staged.is_file(), "SIGKILL leaves orphaned slot")

            # Restarting SWEEP_PKG_STAGE sweeps the dead slot cleanly
            swept = self.run_helper(f"SWEEP_PKG_STAGE {os.getpid()}\n")
            self.assertEqual(swept.returncode, 0, swept.stderr + swept.stdout)
            self.assertEqual(swept.stdout, "OK\n")
            self.assertFalse(staged.parent.exists())
            self.assertEqual(list((self.stage_dir / ".meta").glob("*.plan")), [])
        finally:
            if owner.poll() is None:
                owner.kill()
                owner.wait(timeout=5)
            for stream in (owner.stdin, owner.stdout, owner.stderr):
                if stream is not None:
                    stream.close()

    def test_helper_forbids_test_flags_in_production_mode(self):
        prod_helper = self.work_dir / "prod-helper.sh"
        src_text = HELPER_SCRIPT.read_text(encoding="utf-8")
        self.assertEqual(src_text.count("\nALLOW_TEST_FLAGS=1\n"), 1)
        prod_helper.write_text(src_text.replace("\nALLOW_TEST_FLAGS=1\n", "\nALLOW_TEST_FLAGS=0\n", 1), encoding="utf-8")
        prod_helper.chmod(0o755)
        for flag in (
            "--lock-dir",
            "--etc-root",
            "--stage-dir",
            "--fake-pkg-db",
            "--fake-root",
            "--fake-journal-launcher",
        ):
            proc = subprocess.run(
                [str(prod_helper), flag, str(self.work_dir)],
                input="PING\n",
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, flag)
            self.assertEqual(proc.stdout, "ERROR:test-flags-forbidden\n", flag)

        dist_text = (REPO_ROOT / "dist" / "install.sh").read_text(encoding="utf-8")
        self.assertIn("EMBEDDED_PKG_HELPER_SHA256=", dist_text)
        self.assertIn("ALLOW_TEST_FLAGS=0", dist_text)


if __name__ == "__main__":
    unittest.main()

