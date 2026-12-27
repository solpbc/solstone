# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Package-route identity, ownership, phase, and launcher lifecycle coverage."""

import fcntl
import json
import os
from pathlib import Path
import pty
import select
import signal
import subprocess
import tempfile
import time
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
from tools.build_installer import build_installer


REPO_ROOT = Path(__file__).resolve().parent.parent
HELPER_SCRIPT = REPO_ROOT / "helpers" / "solstone-pkg-helper.sh"


DESKTOP_APP_COMMAND = "--components desktop"


class TestInstallPackageLifecycle(HermeticInstallerTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/var/tmp")
        self.work_dir = Path(self.tmp.name)
        self.bin_dir = self.work_dir / "bin"
        setup_fake_sudo(self.bin_dir)
        self.lock_dir = self.work_dir / "lock"
        self.etc_root = self.work_dir / "etc"
        self.fake_db = self.work_dir / "db"
        self.fake_root = self.work_dir / "fake-root"
        self.prefix = self.work_dir / "package-prefix"
        for path in (self.lock_dir, self.etc_root, self.fake_db):
            path.mkdir()
        self.app_log = self.work_dir / "apps.log"
        for app in ("solstone-linux", "solstone-tmux"):
            write_path_stub(self.fake_root / "usr/bin", app, 'printf "%s %s\\n" "$0" "$*" >> "$SOLSTONE_APP_LOG"\n[ "${SOLSTONE_APP_FAIL:-0}" != 1 ]\n')
        self.setup_log = self.work_dir / "setup.log"
        self.shadow_log = self.work_dir / "shadow.log"
        self.launcher = setup_package_launcher_spy(self.bin_dir)
        write_path_stub(self.bin_dir, "journal", "printf 'journal\\n' >> \"$SOLSTONE_SHADOW_LOG\"\nexit 99\n")
        write_path_stub(self.bin_dir, "solstone-journal", "printf 'solstone-journal\\n' >> \"$SOLSTONE_SHADOW_LOG\"\nexit 99\n")
        self.env = {
            **os.environ,
            "PATH": f"{self.bin_dir}:{os.environ['PATH']}",
            "XDG_DATA_HOME": str(self.work_dir / "tree-data"),
            "SOLSTONE_LOCK_DIR": str(self.lock_dir),
            "SOLSTONE_ETC_ROOT": str(self.etc_root),
            "SOLSTONE_FAKE_PKG_DB": str(self.fake_db),
            "SOLSTONE_FAKE_ROOT": str(self.fake_root),
            "SOLSTONE_FAKE_JOURNAL_LAUNCHER": str(self.launcher),
            "SOLSTONE_HELPER": str(HELPER_SCRIPT),
            "SOLSTONE_PACKAGE_SETUP_LOG": str(self.setup_log),
            "SOLSTONE_APP_LOG": str(self.app_log),
            "SOLSTONE_SHADOW_LOG": str(self.shadow_log),
        }

    def tearDown(self):
        self.tmp.cleanup()

    @property
    def receipt(self) -> Path:
        return self.etc_root / "solstone" / "install.conf"

    def build_release(self, sec: Path, pub: Path, pin):
        server, _ = setup_test_release_server(self.work_dir, sec, pin)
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
        return server, installer

    def run_install(self, installer: Path, components: str, *, no_start: bool = False):
        args = [
            str(installer), "--route", "deb", "--components", components,
            "--prefix", str(self.prefix), "--json",
        ]
        if no_start:
            args.append("--no-start")
        return subprocess.run(args, capture_output=True, text=True, env=self.env)

    def installs(self) -> list[str]:
        log = self.fake_db / "install.log"
        return [] if not log.exists() else [line for line in log.read_text(encoding="utf-8").splitlines() if line]

    def setup_records(self) -> list[list[str]]:
        if not self.setup_log.exists():
            return []
        records: list[list[str]] = []
        current: list[str] = []
        for line in self.setup_log.read_text(encoding="utf-8").splitlines():
            if line == "--":
                records.append(current)
                current = []
            else:
                current.append(line)
        return records

    def removals(self) -> list[str]:
        log = self.fake_db / "remove.log"
        return [] if not log.exists() else log.read_text(encoding="utf-8").splitlines()

    def test_package_handoff_uses_package_owned_runtime(self):
        with ephemeral_keypair("package browser handoff") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                opened = self.work_dir / "opened"
                write_path_stub(self.bin_dir, "xdg-open", 'printf "%s\\n" "$@" >> "$OPENED"\n')
                result = subprocess.run(
                    [str(installer), "--route", "deb", "--components", "journal", "--prefix", str(self.prefix)],
                    capture_output=True, text=True,
                    env={**self.env, "DISPLAY": ":1", "WAYLAND_DISPLAY": "", "OPENED": str(opened)},
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(opened.read_text().splitlines(), ["http://localhost:6234/init"])
                self.assertIn(DESKTOP_APP_COMMAND, result.stdout + result.stderr)
                self.assertEqual(len(self.setup_records()), 1)
                self.assertFalse(self.shadow_log.exists())
            finally:
                server.stop()

    def test_package_install_points_to_the_repository_until_it_is_set_up(self):
        pointer = "add the solstone repository: solstone.app/install#linux-packages"
        with ephemeral_keypair("package repository pointer") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                env = {**self.env, "DISPLAY": "", "WAYLAND_DISPLAY": ""}
                args = [str(installer), "--route", "deb", "--components", "journal", "--prefix", str(self.prefix)]
                first = subprocess.run(args, capture_output=True, text=True, env=env)
                self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
                self.assertIn(pointer, first.stderr)

                sources = self.etc_root / "apt" / "sources.list.d" / "solstone.sources"
                sources.parent.mkdir(parents=True)
                sources.write_text("Types: deb\nURIs: https://updates.solstone.app/linux/apt\nSuites: release\n")
                second = subprocess.run(args, capture_output=True, text=True, env=env)
                self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
                self.assertNotIn(pointer, second.stderr)
            finally:
                server.stop()

    def test_headless_handoff_leaves_out_the_desktop_app_step(self):
        with ephemeral_keypair("package headless handoff") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                result = subprocess.run(
                    [str(installer), "--route", "deb", "--components", "journal", "--prefix", str(self.prefix)],
                    capture_output=True, text=True,
                    env={**self.env, "DISPLAY": "", "WAYLAND_DISPLAY": ""},
                )
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 0, output)
                self.assertIn("-L 7659:127.0.0.1:7659", output)
                self.assertIn("http://localhost:6234/app/network/", output)
                self.assertNotIn(DESKTOP_APP_COMMAND, output)
            finally:
                server.stop()

    @staticmethod
    def package_requests(paths: list[str]) -> list[str]:
        return [path for path in paths if path.endswith((".deb", ".rpm"))]

    def test_unconfigured_retry_requires_matching_intent(self):
        with ephemeral_keypair("unconfigured retry") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                first = self.run_install(installer, "cli", no_start=True)
                self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
                owned = self.receipt.read_bytes()
                db_file = self.fake_db / "deb/solstone-journal"
                self.receipt.write_bytes(owned.replace(b"phase=complete", b"phase=intended").replace(b"status=installed", b"status=intended"))
                db_file.write_text("UNCONFIGURED solstone-journal 2.0.6 amd64\n")
                retry = self.run_install(installer, "cli", no_start=True)
                self.assertEqual(retry.returncode, 0, retry.stderr + retry.stdout)
                self.assertEqual(len(self.installs()), 2)
                self.assertIn(b"phase=complete", self.receipt.read_bytes())
                self.receipt.unlink()
                db_file.write_text("UNCONFIGURED solstone-journal 2.0.6 amd64\n")
                refused = self.run_install(installer, "cli", no_start=True)
                self.assertNotEqual(refused.returncode, 0)
                self.assertEqual(json.loads(refused.stdout)["root_code"], "package-unconfigured")
                self.assertEqual(len(self.installs()), 2)
            finally:
                server.stop()

    def test_journal_setup_failure_names_the_model_command_only_as_a_condition(self):
        with ephemeral_keypair("package models unfinished") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                self.env["SOLSTONE_PACKAGE_SETUP_EXIT"] = "80"
                models = self.run_install(installer, "journal", no_start=True)
                self.assertNotEqual(models.returncode, 0)
                message = json.loads(models.stdout)["message"]
                self.assertIn("The journal is installed, but its model installation did not finish.", message)
                self.assertIn("install-models --variant auto, then run the same install.sh command again", message)
                self.env["SOLSTONE_PACKAGE_SETUP_EXIT"] = "3"
                other = self.run_install(installer, "journal", no_start=True)
                self.assertNotEqual(other.returncode, 0)
                message = json.loads(other.stdout)["message"]
                self.assertIn("Once the problem is fixed, run the same install.sh command again. If model installation did not finish, run ", message)
            finally:
                server.stop()

    def test_app_service_failure_retries_setup_without_reinstall(self):
        with ephemeral_keypair("app service retry") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                self.env["SOLSTONE_APP_FAIL"] = "1"
                failed = self.run_install(installer, "tmux")
                self.assertNotEqual(failed.returncode, 0)
                self.assertEqual(json.loads(failed.stdout)["root_code"], "setup-failed")
                self.assertIn(b"phase=payload", self.receipt.read_bytes())
                self.env.pop("SOLSTONE_APP_FAIL")
                retry = self.run_install(installer, "tmux")
                self.assertEqual(retry.returncode, 0, retry.stderr + retry.stdout)
                self.assertEqual(len(self.installs()), 1)
                self.assertIn(b"phase=complete", self.receipt.read_bytes())
                self.assertEqual(len(self.app_log.read_text().splitlines()), 2)
                deferred = self.run_install(installer, "tmux", no_start=True)
                self.assertEqual(deferred.returncode, 0, deferred.stderr + deferred.stdout)
                self.assertEqual(len(self.app_log.read_text().splitlines()), 2)
                removed = subprocess.run([str(installer), "--components", "tmux", "--uninstall", "--json"], env=self.env, capture_output=True, text=True)
                self.assertEqual(removed.returncode, 0, removed.stderr + removed.stdout)
                self.assertTrue(self.app_log.read_text().splitlines()[-1].endswith("uninstall-service"))
            finally:
                server.stop()

    def test_package_uninstall_preview_never_invokes_helper(self):
        with ephemeral_keypair("preview package") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                first = self.run_install(installer, "journal", no_start=True)
                self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
                from tests.install_test_helpers import snapshot_paths
                before = snapshot_paths(self.fake_db, self.etc_root, self.fake_root, self.setup_log, self.lock_dir)
                forbidden = write_path_stub(self.bin_dir, "forbidden-helper", "exit 97\n")
                preview = subprocess.run(
                    [str(installer), "--components", "journal", "--route", "deb", "--uninstall", "--dry-run", "--json"],
                    capture_output=True, text=True, env={**self.env, "SOLSTONE_HELPER": str(forbidden)}, timeout=30,
                )
                self.assertEqual(preview.returncode, 0, preview.stderr + preview.stdout)
                result = json.loads(preview.stdout)
                self.assertEqual(result["root_code"], "dry-run-completed")
                self.assertEqual(result["components"]["journal"]["status"], "planned")
                self.assertEqual(snapshot_paths(self.fake_db, self.etc_root, self.fake_root, self.setup_log, self.lock_dir), before)
            finally:
                server.stop()

    def test_fresh_exact_identity_is_unchanged_without_fetch_or_setup(self):
        with ephemeral_keypair("package lifecycle exact") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                first = self.run_install(installer, "journal", no_start=True)
                self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
                self.assertEqual(len(self.installs()), 1)
                section = receipt_section(self.receipt.read_bytes(), "component:journal")
                for value in (
                    b"phase=complete\n", b"status=installed\n", b"role=journal\n", b"route=deb\n",
                    b"service_policy=skip-service\n", b"package_name=solstone-journal\n",
                    b"package_version=2.0.6\n", b"package_arch=amd64\n",
                ):
                    self.assertIn(value, section)
                section_text = section.decode("utf-8")
                self.assertRegex(section_text, r"(?m)^artifact_sha256=.+$")
                self.assertRegex(section_text, r"(?m)^payload_build_id=.+$")
                self.assertNotIn(b"prior_", section)
                first_receipt = self.receipt.read_bytes()
                records = self.setup_records()
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0][0], f"argv0={self.fake_root}/usr/bin/journal")
                self.assertIn("arg=setup", records[0])
                self.assertIn("arg=--skip-service", records[0])

                server.request_paths.clear()
                second = self.run_install(installer, "journal", no_start=True)
                self.assertEqual(second.returncode, 0, second.stderr + second.stdout)
                self.assertEqual(json.loads(second.stdout)["components"]["journal"]["status"], "unchanged")
                self.assertEqual(len(self.installs()), 1)
                self.assertEqual(self.setup_records(), records)
                self.assertEqual(self.receipt.read_bytes(), first_receipt)
                self.assertEqual(self.package_requests(server.request_paths), [])
                self.assertFalse(self.shadow_log.exists())
            finally:
                server.stop()

    def test_installed_unknown_owner_and_wrong_arch_refuse_without_fetch(self):
        with ephemeral_keypair("package lifecycle unknown") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                db_file = self.fake_db / "deb" / "solstone-journal"
                db_file.parent.mkdir()
                db_file.write_text("INSTALLED solstone-journal 2.0.6 amd64\n", encoding="utf-8")
                # Without a readable file list, the unrecorded package cannot be authenticated.
                unknown = self.run_install(installer, "journal")
                self.assertNotEqual(unknown.returncode, 0)
                self.assertEqual(json.loads(unknown.stdout)["root_code"], "query-failed")
                self.assertEqual(self.package_requests(server.request_paths), [])
                self.assertEqual(self.installs(), [])

                server.request_paths.clear()
                db_file.write_text("INSTALLED solstone-journal 2.0.6 arm64\n", encoding="utf-8")
                wrong_arch = self.run_install(installer, "journal")
                self.assertNotEqual(wrong_arch.returncode, 0)
                self.assertEqual(json.loads(wrong_arch.stdout)["root_code"], "ownership-unknown")
                self.assertEqual(self.package_requests(server.request_paths), [])
            finally:
                server.stop()

    def test_wrong_route_section_incomplete_prior_and_epoch_downgrade_refuse(self):
        with ephemeral_keypair("package lifecycle ownership binding") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                desktop = self.run_install(installer, "desktop")
                self.assertEqual(desktop.returncode, 0, desktop.stderr + desktop.stdout)
                receipt_complete = self.receipt.read_bytes()
                db_before = (self.fake_db / "deb" / "solstone-linux").read_bytes()
                installs_before = self.installs()

                desktop_section = receipt_section(receipt_complete, "component:desktop")
                wrong_route = desktop_section.replace(b"route=deb\n", b"route=rpm\n")
                self.receipt.write_bytes(receipt_complete.replace(desktop_section, wrong_route))
                server.request_paths.clear()
                refused_route = self.run_install(installer, "desktop")
                self.assertNotEqual(refused_route.returncode, 0)
                self.assertEqual(json.loads(refused_route.stdout)["root_code"], "ownership-unknown")
                self.assertEqual(self.installs(), installs_before)
                self.assertEqual(self.package_requests(server.request_paths), [])
                self.assertEqual((self.fake_db / "deb" / "solstone-linux").read_bytes(), db_before)

                wrong_section = desktop_section.replace(b"[component:desktop]\n", b"[component:journal]\n")
                self.receipt.write_bytes(receipt_complete.replace(desktop_section, wrong_section))
                server.request_paths.clear()
                refused_section = self.run_install(installer, "desktop")
                self.assertNotEqual(refused_section.returncode, 0)
                self.assertEqual(json.loads(refused_section.stdout)["root_code"], "ownership-unknown")
                self.assertEqual(self.installs(), installs_before)
                self.assertEqual(self.package_requests(server.request_paths), [])

                incomplete_prior = desktop_section.replace(
                    b"phase=complete\nstatus=installed\n",
                    b"phase=intended\nstatus=intended\n"
                    b"prior_role=\nprior_route=\nprior_service_policy=\n"
                    b"prior_package_name=solstone-linux\nprior_package_version=2.0.3-1\n"
                    b"prior_package_arch=amd64\nprior_artifact_sha256=\nprior_payload_build_id=\n",
                )
                self.receipt.write_bytes(receipt_complete.replace(desktop_section, incomplete_prior))
                server.request_paths.clear()
                refused_prior = self.run_install(installer, "desktop")
                self.assertNotEqual(refused_prior.returncode, 0)
                self.assertEqual(json.loads(refused_prior.stdout)["root_code"], "ownership-unknown")
                self.assertEqual(self.installs(), installs_before)
                self.assertEqual(self.package_requests(server.request_paths), [])

                missing_prior_role = incomplete_prior.replace(b"prior_role=\n", b"")
                self.receipt.write_bytes(receipt_complete.replace(desktop_section, missing_prior_role))
                server.request_paths.clear()
                refused_missing = self.run_install(installer, "desktop")
                self.assertNotEqual(refused_missing.returncode, 0)
                self.assertEqual(json.loads(refused_missing.stdout)["root_code"], "ownership-unknown")
                self.assertEqual(self.installs(), installs_before)
                self.assertEqual(self.package_requests(server.request_paths), [])

                colon_hash = incomplete_prior.replace(
                    b"prior_role=\nprior_route=\nprior_service_policy=\n",
                    b"prior_role=desktop\nprior_route=deb\nprior_service_policy=start\n",
                ).replace(
                    b"prior_artifact_sha256=\nprior_payload_build_id=\n",
                    b"prior_artifact_sha256=:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
                    b"prior_payload_build_id=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n",
                )
                self.receipt.write_bytes(receipt_complete.replace(desktop_section, colon_hash))
                server.request_paths.clear()
                refused_hash = self.run_install(installer, "desktop")
                self.assertNotEqual(refused_hash.returncode, 0)
                self.assertEqual(json.loads(refused_hash.stdout)["root_code"], "ownership-unknown")
                self.assertEqual(self.installs(), installs_before)
                self.assertEqual(self.package_requests(server.request_paths), [])

                self.receipt.unlink()
                (self.fake_db / "deb" / "solstone-linux").unlink()
                journal = self.run_install(installer, "journal")
                self.assertEqual(journal.returncode, 0, journal.stderr + journal.stdout)
                journal_receipt = self.receipt.read_bytes()
                journal_section = receipt_section(journal_receipt, "component:journal")
                epoch_section = journal_section.replace(b"package_version=2.0.6\n", b"package_version=1:1.0\n")
                self.receipt.write_bytes(journal_receipt.replace(journal_section, epoch_section))
                journal_db = self.fake_db / "deb" / "solstone-journal"
                journal_db.write_text("INSTALLED solstone-journal 1:1.0 amd64\n", encoding="utf-8")
                pre_bridge_sol = self.fake_root / "usr" / "bin" / "solstone"
                pre_bridge_sol.parent.mkdir(parents=True, exist_ok=True)
                pre_bridge_sol.write_text(
                    "#!/bin/sh\necho 'unrecognized flag: --verify-target' >&2\nexit 64\n",
                    encoding="utf-8",
                )
                pre_bridge_sol.chmod(0o755)
                receipt_before = self.receipt.read_bytes()
                db_epoch_before = journal_db.read_bytes()
                epoch_installs = self.installs()
                server.request_paths.clear()
                downgrade = self.run_install(installer, "journal")
                self.assertNotEqual(downgrade.returncode, 0)
                self.assertEqual(json.loads(downgrade.stdout)["root_code"], "downgrade-refused")
                self.assertEqual(self.receipt.read_bytes(), receipt_before)
                self.assertEqual(journal_db.read_bytes(), db_epoch_before)
                self.assertEqual(self.installs(), epoch_installs)
                self.assertEqual(self.package_requests(server.request_paths), [])
            finally:
                server.stop()

    def test_intended_and_payload_recovery_skip_package_fetch(self):
        with ephemeral_keypair("package lifecycle recovery") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                first = self.run_install(installer, "journal")
                self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
                complete = receipt_section(self.receipt.read_bytes(), "component:journal")

                target = {
                    key: value
                    for key, value in (line.split(b"=", 1) for line in complete.splitlines() if b"=" in line)
                }
                prior = b"".join((
                    b"prior_role=journal\n",
                    b"prior_route=deb\n",
                    b"prior_service_policy=skip-service\n",
                    b"prior_package_name=" + target[b"package_name"] + b"\n",
                    b"prior_package_version=" + target[b"package_version"] + b"\n",
                    b"prior_package_arch=" + target[b"package_arch"] + b"\n",
                    b"prior_artifact_sha256=" + target[b"artifact_sha256"] + b"\n",
                    b"prior_payload_build_id=" + target[b"payload_build_id"] + b"\n",
                ))
                intended = complete.replace(
                    b"phase=complete\nstatus=installed\n", b"phase=intended\nstatus=intended\n"
                ) + prior
                intended_receipt = self.receipt.read_bytes().replace(complete, intended)
                self.receipt.write_bytes(intended_receipt)
                server.request_paths.clear()
                intended_recovery = self.run_install(installer, "journal")
                self.assertEqual(intended_recovery.returncode, 0, intended_recovery.stderr + intended_recovery.stdout)
                self.assertEqual(len(self.installs()), 1)
                self.assertEqual(self.package_requests(server.request_paths), [])
                recovered_receipt = self.receipt.read_bytes()
                self.assertNotIn(
                    b"prior_", receipt_section(recovered_receipt, "component:journal")
                )

                db_file = self.fake_db / "deb" / "solstone-journal"
                self.receipt.write_bytes(intended_receipt)
                db_file.write_text("INSTALLED solstone-journal 2.0.9 amd64\n", encoding="utf-8")
                twin_receipt = self.receipt.read_bytes()
                twin_db = db_file.read_bytes()
                server.request_paths.clear()
                intended_twin = self.run_install(installer, "journal")
                self.assertNotEqual(intended_twin.returncode, 0)
                self.assertEqual(json.loads(intended_twin.stdout)["root_code"], "ownership-unknown")
                self.assertEqual(self.receipt.read_bytes(), twin_receipt)
                self.assertEqual(db_file.read_bytes(), twin_db)
                self.assertEqual(len(self.installs()), 1)
                self.assertEqual(self.package_requests(server.request_paths), [])

                self.receipt.write_bytes(recovered_receipt)
                db_file.write_text("INSTALLED solstone-journal 2.0.6 amd64\n", encoding="utf-8")

                current = receipt_section(self.receipt.read_bytes(), "component:journal")
                payload = current.replace(b"phase=complete\nstatus=installed\n", b"phase=payload\nstatus=payload\n")
                self.receipt.write_bytes(self.receipt.read_bytes().replace(current, payload))
                server.request_paths.clear()
                payload_recovery = self.run_install(installer, "journal")
                self.assertEqual(payload_recovery.returncode, 0, payload_recovery.stderr + payload_recovery.stdout)
                self.assertEqual(len(self.installs()), 1)
                self.assertEqual(self.package_requests(server.request_paths), [])
                self.assertEqual(len(self.setup_records()), 3)

                current = receipt_section(self.receipt.read_bytes(), "component:journal")
                intended_again = current.replace(b"phase=complete\nstatus=installed\n", b"phase=intended\nstatus=intended\n")
                self.receipt.write_bytes(self.receipt.read_bytes().replace(current, intended_again))
                (self.fake_db / "deb" / "solstone-journal").unlink()
                server.request_paths.clear()
                absent_recovery = self.run_install(installer, "journal")
                self.assertEqual(absent_recovery.returncode, 0, absent_recovery.stderr + absent_recovery.stdout)
                self.assertEqual(len(self.installs()), 2)
                self.assertEqual(len(self.package_requests(server.request_paths)), 1)
            finally:
                server.stop()

    def test_role_conflict_and_unselected_receipt_custody(self):
        with ephemeral_keypair("package lifecycle custody") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                desktop = self.run_install(installer, "desktop")
                self.assertEqual(desktop.returncode, 0, desktop.stderr + desktop.stdout)
                desktop_section = receipt_section(self.receipt.read_bytes(), "component:desktop")
                cli = self.run_install(installer, "cli")
                self.assertEqual(cli.returncode, 0, cli.stderr + cli.stdout)
                self.assertEqual(receipt_section(self.receipt.read_bytes(), "component:desktop"), desktop_section)
                before = len(self.installs())
                receipt_before = self.receipt.read_bytes()
                db_file = self.fake_db / "deb" / "solstone-journal"
                db_before = db_file.read_bytes()
                server.request_paths.clear()
                journal = self.run_install(installer, "journal")
                self.assertNotEqual(journal.returncode, 0)
                self.assertEqual(json.loads(journal.stdout)["root_code"], "role-conflict")
                self.assertEqual(self.receipt.read_bytes(), receipt_before)
                self.assertEqual(db_file.read_bytes(), db_before)
                self.assertEqual(len(self.installs()), before)
                self.assertEqual(self.package_requests(server.request_paths), [])
                self.assertEqual(self.setup_records(), [])
                self.assertFalse(self.shadow_log.exists())
            finally:
                server.stop()

    def test_owned_policy_replacement_and_negative_twin(self):
        with ephemeral_keypair("package lifecycle replacement") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                first = self.run_install(installer, "journal")
                self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
                server.request_paths.clear()
                replacement = self.run_install(installer, "journal", no_start=True)
                self.assertEqual(replacement.returncode, 0, replacement.stderr + replacement.stdout)
                self.assertEqual(len(self.installs()), 1)
                self.assertEqual(len(self.package_requests(server.request_paths)), 0)
                section = receipt_section(self.receipt.read_bytes(), "component:journal")
                self.assertIn(b"service_policy=skip-service\n", section)
                self.assertNotIn(b"prior_", section)
                records = self.setup_records()
                self.assertEqual(len(records), 2)
                self.assertNotIn("arg=--skip-service", records[0])
                self.assertIn("arg=--skip-service", records[1])

                db_file = self.fake_db / "deb" / "solstone-journal"
                db_file.write_text("INSTALLED solstone-journal 2.0.9 amd64\n", encoding="utf-8")
                server.request_paths.clear()
                twin = self.run_install(installer, "journal", no_start=True)
                self.assertNotEqual(twin.returncode, 0)
                self.assertEqual(json.loads(twin.stdout)["root_code"], "ownership-unknown")
                self.assertEqual(len(self.installs()), 1)
                self.assertEqual(self.package_requests(server.request_paths), [])
            finally:
                server.stop()

    def test_mixed_package_failure_keeps_completed_earlier_component(self):
        with ephemeral_keypair("package lifecycle mixed") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                tmux_section = (
                    b"[component:tmux]\n"
                    b"phase=complete\nstatus=installed\nrole=tmux\nroute=deb\nservice_policy=start\n"
                    b"package_name=solstone-tmux\npackage_version=seed\npackage_arch=amd64\n"
                    b"artifact_sha256=seed\npayload_build_id=seed\n"
                )
                self.receipt.parent.mkdir(parents=True)
                self.receipt.write_bytes(b"[solstone]\nseed=1\n" + tmux_section)
                db_file = self.fake_db / "deb" / "solstone-journal"
                db_file.parent.mkdir()
                db_file.write_text("INSTALLED solstone-journal 2.0.6 amd64\n", encoding="utf-8")
                server.request_paths.clear()

                mixed = self.run_install(installer, "desktop,journal")
                self.assertNotEqual(mixed.returncode, 0)
                mixed_json = json.loads(mixed.stdout)
                # The unrecorded journal package cannot be authenticated without its file list.
                self.assertEqual(mixed_json["root_code"], "query-failed")
                self.assertEqual(mixed_json["components"]["desktop"]["status"], "failed")
                self.assertEqual(mixed_json["components"]["journal"]["status"], "failed")
                self.assertNotIn(b"[component:desktop]\n", self.receipt.read_bytes())
                self.assertEqual(receipt_section(self.receipt.read_bytes(), "component:tmux"), tmux_section)
                self.assertNotIn(b"[component:journal]\n", self.receipt.read_bytes())
                installs = self.installs()
                self.assertEqual(installs, [])
                self.assertEqual(db_file.read_text(encoding="utf-8"), "INSTALLED solstone-journal 2.0.6 amd64\n")

                self.assertEqual(self.package_requests(server.request_paths), [])
            finally:
                server.stop()

    def test_upgrade_detection_and_selective_uninstall_recovery(self):
        with ephemeral_keypair("package route lifecycle") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                installed = self.run_install(installer, "desktop,tmux", no_start=True)
                self.assertEqual(installed.returncode, 0, installed.stderr + installed.stdout)
                tmux_section = receipt_section(self.receipt.read_bytes(), "component:tmux")

                upgrade = subprocess.run(
                    [str(installer), "--upgrade", "--prefix", str(self.prefix), "--no-start", "--json"],
                    capture_output=True,
                    text=True,
                    env=self.env,
                )
                self.assertEqual(upgrade.returncode, 0, upgrade.stderr + upgrade.stdout)
                upgrade_json = json.loads(upgrade.stdout)
                self.assertEqual(set(upgrade_json["components"]), {"desktop", "tmux"})
                self.assertEqual(upgrade_json["components"]["desktop"]["route"], "deb")
                self.assertEqual(upgrade_json["components"]["tmux"]["status"], "unchanged")

                owner_data = self.fake_root / "owner-data" / "journal.db"
                owner_data.parent.mkdir(parents=True)
                owner_data.write_bytes(b"owner-data-sentinel")
                uninstall_args = [
                    str(installer), "--uninstall", "--components", "desktop", "--prefix", str(self.prefix), "--json",
                ]
                removed = subprocess.run(uninstall_args, capture_output=True, text=True, env=self.env)
                self.assertEqual(removed.returncode, 0, removed.stderr + removed.stdout)
                self.assertEqual(json.loads(removed.stdout)["components"]["desktop"]["status"], "removed")
                self.assertFalse((self.fake_db / "deb" / "solstone-linux").exists())
                self.assertEqual(receipt_section(self.receipt.read_bytes(), "component:tmux"), tmux_section)
                self.assertNotIn(b"[component:desktop]\n", self.receipt.read_bytes())
                self.assertEqual(owner_data.read_bytes(), b"owner-data-sentinel")
                self.assertEqual(self.removals(), ["solstone-linux"])

                rerun = subprocess.run(uninstall_args, capture_output=True, text=True, env=self.env)
                self.assertEqual(rerun.returncode, 0, rerun.stderr + rerun.stdout)
                self.assertEqual(json.loads(rerun.stdout)["components"]["desktop"]["status"], "unchanged")
                self.assertEqual(self.removals(), ["solstone-linux"])

                reinstall = self.run_install(installer, "desktop", no_start=True)
                self.assertEqual(reinstall.returncode, 0, reinstall.stderr + reinstall.stdout)
                failing_env = {**self.env, "SOLSTONE_TEST_FAIL_UNINSTALL_RECEIPT": "desktop"}
                failed = subprocess.run(uninstall_args, capture_output=True, text=True, env=failing_env)
                self.assertNotEqual(failed.returncode, 0)
                self.assertEqual(json.loads(failed.stdout)["root_code"], "receipt-write-failed")
                self.assertFalse((self.fake_db / "deb" / "solstone-linux").exists())
                self.assertIn(b"[component:desktop]\n", self.receipt.read_bytes())
                self.assertEqual(self.removals(), ["solstone-linux", "solstone-linux"])

                recovered = subprocess.run(uninstall_args, capture_output=True, text=True, env=self.env)
                self.assertEqual(recovered.returncode, 0, recovered.stderr + recovered.stdout)
                self.assertNotIn(b"[component:desktop]\n", self.receipt.read_bytes())
                self.assertEqual(self.removals(), ["solstone-linux", "solstone-linux"])
                self.assertEqual(owner_data.read_bytes(), b"owner-data-sentinel")
            finally:
                server.stop()

    def test_a_package_beside_an_older_tree_leaves_both_receipts_on_one_release(self):
        with ephemeral_keypair("mixed route receipts") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                prefix = self.work_dir / "beside-prefix"
                data_home = self.work_dir / "beside-data"
                env = {**self.env, "XDG_DATA_HOME": str(data_home)}

                def install(route, component):
                    result = subprocess.run(
                        [str(installer), "--route", route, "--components", component,
                         "--prefix", str(prefix), "--no-start", "--json"],
                        capture_output=True, text=True, env=env,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

                def release(receipt):
                    header = receipt_section(receipt.read_bytes(), "solstone")
                    return next(line for line in header.splitlines() if line.startswith(b"platform_version="))

                install("tree", "desktop")
                tree_receipt = data_home / "solstone" / "install.conf"
                current = release(tree_receipt)
                older = tree_receipt.read_bytes().replace(current, b"platform_version=1.9.9")
                tree_receipt.write_bytes(older)

                install("deb", "tmux")
                self.assertEqual(release(tree_receipt), current)
                self.assertEqual(release(self.receipt), current)
                # What is recorded about the older app itself stays.
                self.assertEqual(
                    receipt_section(tree_receipt.read_bytes(), "component:desktop"),
                    receipt_section(older, "component:desktop"),
                )

                # The older release stays where it is the only sign that something is owed.
                stays = b"platform_version=1.9.9"
                for journal, status, phase, lane, expected in (
                    ("2.0.82", "installed", "complete", b"release", current),
                    ("2.0.81", "installed", "complete", b"release", stays),
                    ("2.0.82", "pending", "complete", b"release", stays),
                    ("2.0.82", "installed", "pending", b"release", stays),
                    ("2.0.82", "installed", "complete", b"staging", stays),
                ):
                    with self.subTest(journal=journal, status=status, phase=phase, lane=lane):
                        header, rest = older.split(b"[component:desktop]", 1)
                        section = f"[component:journal]\nrole=journal\nversion={journal}\nstatus={status}\n"
                        tree_receipt.write_bytes(
                            header.replace(b"phase=complete", b"phase=" + phase.encode())
                            .replace(b"lane=release", b"lane=" + lane)
                            + b"[component:desktop]" + rest + section.encode()
                        )
                        install("deb", "tmux")
                        self.assertEqual(release(tree_receipt), expected)
                        self.assertIn(b"lane=" + lane, receipt_section(tree_receipt.read_bytes(), "solstone"))

                # Another run that holds the lock writes this receipt itself.
                tree_receipt.write_bytes(older)
                with open(prefix / ".solstone-platform.lock", "a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    install("deb", "tmux")
                self.assertEqual(release(tree_receipt), stays)
            finally:
                server.stop()

    def test_mixed_route_upgrade_dispatches_each_recorded_owner(self):
        with ephemeral_keypair("mixed route upgrade") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                prefix = self.work_dir / "mixed-prefix"
                data_home = self.work_dir / "mixed-data"
                env = {**self.env, "XDG_DATA_HOME": str(data_home)}
                tree = subprocess.run(
                    [str(installer), "--route", "tree", "--components", "desktop", "--prefix", str(prefix), "--no-start", "--json"],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertEqual(tree.returncode, 0, tree.stderr + tree.stdout)
                package = subprocess.run(
                    [str(installer), "--route", "deb", "--components", "tmux", "--prefix", str(prefix), "--no-start", "--json"],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertEqual(package.returncode, 0, package.stderr + package.stdout)

                server.request_paths.clear()
                mixed = subprocess.run(
                    [str(installer), "--upgrade", "--prefix", str(prefix), "--no-start", "--json"],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertEqual(mixed.returncode, 0, mixed.stderr + mixed.stdout)
                result = json.loads(mixed.stdout)
                self.assertEqual(result["route"], "mixed")
                self.assertEqual(result["components"]["desktop"]["route"], "tree")
                self.assertEqual(result["components"]["tmux"]["route"], "deb")
                self.assertEqual(result["components"]["desktop"]["status"], "unchanged")
                self.assertEqual(result["components"]["tmux"]["status"], "unchanged")
                self.assertEqual(self.package_requests(server.request_paths), [])
            finally:
                server.stop()

    def setup_deb_manager_spies(self, bin_dir: Path, spy_log: Path, *, fail_apply: bool = False):
        bin_dir.mkdir(parents=True, exist_ok=True)
        installed_db = bin_dir / "dpkg-installed.db"
        apt_action = (
            "exit 1\n"
            if fail_apply
            else (
                'if [ -f "$deb_path" ]; then\n'
                '  ident=$(/usr/bin/dpkg-deb --show --showformat=\'${Package} ${Version} ${Architecture}\\n\' "$deb_path") || exit 1\n'
                '  # shellcheck disable=SC2086\n'
                '  set -- $ident\n'
                '  [ "$#" -eq 3 ] || exit 1\n'
                f'  printf \'install ok installed\\t%s\\t%s\\t%s\\n\' "$1" "$2" "$3" >> "{installed_db}"\n'
                'fi\n'
                'exit 0\n'
            )
        )
        write_path_stub(
            bin_dir,
            "apt-get",
            # A source that doesn't answer fails the refresh, and the install goes on.
            f'[ "$1" != update ] || {{ printf "apt-get update; " >> "{spy_log}"; exit 100; }}\n'
            f'printf "DEBIAN_FRONTEND=%s apt-get %s\\n" "$DEBIAN_FRONTEND" "$*" >> "{spy_log}"\n'
            'for arg do deb_path="$arg"; done\n'
            f'{apt_action}',
        )
        write_path_stub(
            bin_dir,
            "dpkg-query",
            f'for arg do pkg_name="$arg"; done\n'
            f'if [ -f "{installed_db}" ]; then\n'
            f'  awk -F \'\\t\' -v pkg="$pkg_name" \'$2 == pkg {{ line = $0 }} END {{ if (line) {{ print line; exit 0 }} exit 1 }}\' "{installed_db}" && exit 0\n'
            f'fi\n'
            f'exit 1\n',
        )

    def setup_rpm_manager_spies(self, bin_dir: Path, spy_log: Path, *, fail_apply: bool = False):
        bin_dir.mkdir(parents=True, exist_ok=True)
        installed_db = bin_dir / "rpm-installed.db"
        dnf_action = (
            "exit 1\n"
            if fail_apply
            else (
                'if [ -f "$rpm_path" ]; then\n'
                f'  /usr/bin/rpm -qp --queryformat=\'%{{NAME}}\\t%{{VERSION}}-%{{RELEASE}}\\t%{{ARCH}}\\n\' "$rpm_path" 2>/dev/null >> "{installed_db}"\n'
                'fi\n'
                'exit 0\n'
            )
        )
        write_path_stub(
            bin_dir,
            "dnf",
            f'printf "dnf %s\\n" "$*" >> "{spy_log}"\n'
            'for arg do rpm_path="$arg"; done\n'
            f'{dnf_action}',
        )
        write_path_stub(
            bin_dir,
            "rpm",
            'for arg do\n'
            '  case "$arg" in\n'
            '    *-qp*|-qp)\n'
            '      exec /usr/bin/rpm "$@" 2>/dev/null\n'
            '      ;;\n'
            '  esac\n'
            'done\n'
            f'for arg do pkg_name="$arg"; done\n'
            f'if [ -f "{installed_db}" ]; then\n'
            f'  awk -v pkg="$pkg_name" \'$1 == pkg {{ line = $0 }} END {{ if (line) {{ print line; exit 0 }} exit 1 }}\' "{installed_db}" && exit 0\n'
            f'fi\n'
            'exit 1\n',
        )

    def run_pty_command(
        self,
        command_list: list[str],
        env: dict[str, str],
        responses: list[bytes] | bytes | None = None,
        timeout: float = 30.0,
    ):
        if isinstance(responses, bytes):
            responses = [responses]
        elif responses is None:
            responses = []
        stdout_path = self.work_dir / f"pty-stdout-{time.monotonic_ns()}"
        stderr_path = self.work_dir / f"pty-stderr-{time.monotonic_ns()}"
        pid, master = pty.fork()
        if pid == 0:
            out_fd = os.open(stdout_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            err_fd = os.open(stderr_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.dup2(out_fd, 1)
            os.dup2(err_fd, 2)
            os.execve("/bin/sh", ["sh"] + command_list, env)

        tty_output = bytearray()
        sent_index = 0
        status = None
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                ready, _, _ = select.select([master], [], [], 0.05)
                if ready:
                    try:
                        chunk = os.read(master, 4096)
                    except OSError:
                        chunk = b""
                    tty_output.extend(chunk)
                if sent_index < len(responses):
                    stderr_content = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
                    tty_content = tty_output.decode(encoding="utf-8", errors="replace")
                    combined = stderr_content + "\n" + tty_content
                    cmd_count = sum(
                        1
                        for line in combined.splitlines()
                        if "apt-get install -y --reinstall --no-remove" in line
                        or "dnf -y --setopt=localpkg_gpgcheck=False" in line
                    )
                    if cmd_count > sent_index:
                        os.write(master, responses[sent_index])
                        sent_index += 1
                waited, status = os.waitpid(pid, os.WNOHANG)
                if waited == pid:
                    break
            else:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                self.fail("PTY installer invocation timed out")
        finally:
            os.close(master)
        return (
            os.waitstatus_to_exitcode(status),
            bytes(tty_output),
            stdout_path.read_text(encoding="utf-8") if stdout_path.exists() else "",
            stderr_path.read_text(encoding="utf-8") if stderr_path.exists() else "",
        )

    def test_confirm_package_command_embedded_helper_argv_recorded(self):
        with ephemeral_keypair("confirm package embedded helper") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                # 1. DEB route
                deb_bin = self.work_dir / "emb-deb-bin"
                deb_spy_log = self.work_dir / "emb-deb-spy.log"
                self.setup_deb_manager_spies(deb_bin, deb_spy_log)

                deb_env = dict(self.env)
                deb_env.pop("SOLSTONE_HELPER", None)
                deb_env.pop("SOLSTONE_FAKE_PKG_DB", None)
                deb_env["PATH"] = f"{deb_bin}:{self.bin_dir}:{os.environ['PATH']}"

                deb_proc = subprocess.run(
                    [
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--yes",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    capture_output=True,
                    text=True,
                    env=deb_env,
                    timeout=30,
                )
                self.assertEqual(deb_proc.returncode, 0, deb_proc.stderr + deb_proc.stdout)
                deb_json = json.loads(deb_proc.stdout.strip())
                self.assertEqual(deb_json["status"], "success")
                self.assertEqual(deb_json["components"]["desktop"]["status"], "succeeded")
                self.assertEqual(deb_json["components"]["desktop"]["phase"], "complete")
                self.assertIn(b"phase=complete", receipt_section(self.receipt.read_bytes(), "component:desktop"))
                deb_spy = deb_spy_log.read_text(encoding="utf-8").strip()
                deb_stderr_lines = [l for l in deb_proc.stderr.splitlines() if l.startswith("apt-get update; ")]
                self.assertTrue(deb_stderr_lines, "DEB command display missing from stderr")
                self.assertEqual(deb_spy, deb_stderr_lines[0])

                # 2. RPM sibling
                rpm_bin = self.work_dir / "emb-rpm-bin"
                rpm_spy_log = self.work_dir / "emb-rpm-spy.log"
                self.setup_rpm_manager_spies(rpm_bin, rpm_spy_log)

                rpm_etc_root = self.work_dir / "rpm-etc"
                rpm_etc_root.mkdir()
                rpm_env = dict(self.env)
                rpm_env.pop("SOLSTONE_HELPER", None)
                rpm_env.pop("SOLSTONE_FAKE_PKG_DB", None)
                rpm_env["SOLSTONE_ETC_ROOT"] = str(rpm_etc_root)
                rpm_env["PATH"] = f"{rpm_bin}:{self.bin_dir}:{os.environ['PATH']}"

                rpm_prefix = self.work_dir / "rpm-prefix"
                rpm_proc = subprocess.run(
                    [
                        str(installer),

                        "--route", "rpm",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--yes",
                        "--json",
                        "--prefix", str(rpm_prefix),
                    ],
                    capture_output=True,
                    text=True,
                    env=rpm_env,
                    timeout=30,
                )
                self.assertEqual(rpm_proc.returncode, 0, rpm_proc.stderr + rpm_proc.stdout)
                rpm_json = json.loads(rpm_proc.stdout.strip())
                self.assertEqual(rpm_json["status"], "success")
                self.assertEqual(rpm_json["components"]["desktop"]["status"], "succeeded")
                self.assertEqual(rpm_json["components"]["desktop"]["phase"], "complete")
                rpm_receipt = rpm_etc_root / "solstone" / "install.conf"
                self.assertIn(b"phase=complete", receipt_section(rpm_receipt.read_bytes(), "component:desktop"))
                rpm_spy = rpm_spy_log.read_text(encoding="utf-8").strip()
                rpm_stderr_lines = [l for l in rpm_proc.stderr.splitlines() if l.startswith("dnf ")]
                self.assertTrue(rpm_stderr_lines, "RPM command display missing from stderr")
                self.assertEqual(rpm_spy, rpm_stderr_lines[0])
            finally:
                server.stop()

    def test_confirm_package_command_pty_yes_approves(self):
        with ephemeral_keypair("pty yes approves") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                deb_bin = self.work_dir / "pty-yes-bin"
                spy_log = self.work_dir / "pty-yes-spy.log"
                self.setup_deb_manager_spies(deb_bin, spy_log)
                env = dict(self.env)
                env.pop("SOLSTONE_HELPER", None)
                env.pop("SOLSTONE_FAKE_PKG_DB", None)
                env["PATH"] = f"{deb_bin}:{self.bin_dir}:{os.environ['PATH']}"

                code, tty_bytes, stdout, stderr = self.run_pty_command(
                    [
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    env,
                    responses=b"yes\n",
                )
                self.assertEqual(code, 0, f"exit={code}\nstderr={stderr}\nstdout={stdout}")
                res = json.loads(stdout.strip())
                self.assertEqual(res["status"], "success")
                self.assertEqual(res["components"]["desktop"]["status"], "succeeded")
                self.assertEqual(res["components"]["desktop"]["phase"], "complete")
                self.assertTrue(spy_log.exists())
                spy_cmd = spy_log.read_text(encoding="utf-8").strip()
                self.assertIn(spy_cmd, stderr)
                self.assertIn(b"phase=complete", receipt_section(self.receipt.read_bytes(), "component:desktop"))
            finally:
                server.stop()

    def test_confirm_package_command_pty_no_declines(self):
        with ephemeral_keypair("pty no declines") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                deb_bin = self.work_dir / "pty-no-bin"
                spy_log = self.work_dir / "pty-no-spy.log"
                self.setup_deb_manager_spies(deb_bin, spy_log)
                env = dict(self.env)
                env.pop("SOLSTONE_HELPER", None)
                env.pop("SOLSTONE_FAKE_PKG_DB", None)
                env["PATH"] = f"{deb_bin}:{self.bin_dir}:{os.environ['PATH']}"

                code, tty_bytes, stdout, stderr = self.run_pty_command(
                    [
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    env,
                    responses=b"no\n",
                )
                self.assertNotEqual(code, 0)
                res = json.loads(stdout.strip())
                self.assertEqual(res["status"], "refusal")
                self.assertEqual(res["root_code"], "consent-declined")
                self.assertFalse(spy_log.exists(), "Spy should not have run after decline")
                if self.receipt.exists():
                    self.assertNotIn(b"phase=complete", self.receipt.read_bytes())
                    self.assertNotIn(b"[component:desktop]", self.receipt.read_bytes())
            finally:
                server.stop()

    def test_confirm_package_command_no_tty_requires_consent(self):
        with ephemeral_keypair("no tty consent required") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                deb_bin = self.work_dir / "no-tty-bin"
                spy_log = self.work_dir / "no-tty-spy.log"
                self.setup_deb_manager_spies(deb_bin, spy_log)
                env = dict(self.env)
                env.pop("SOLSTONE_HELPER", None)
                env.pop("SOLSTONE_FAKE_PKG_DB", None)
                env["PATH"] = f"{deb_bin}:{self.bin_dir}:{os.environ['PATH']}"

                # 1. setsid without controlling terminal
                proc = subprocess.run(
                    [
                        "setsid",
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=30,
                )
                self.assertNotEqual(proc.returncode, 0)
                res = json.loads(proc.stdout.strip())
                self.assertEqual(res["status"], "refusal")
                self.assertEqual(res["root_code"], "consent-required")
                self.assertFalse(spy_log.exists())

                # 2. EOF on PTY
                code, tty_bytes, stdout, stderr = self.run_pty_command(
                    [
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    env,
                    responses=b"\x04",
                )
                self.assertNotEqual(code, 0)
                res_eof = json.loads(stdout.strip())
                self.assertEqual(res_eof["status"], "refusal")
                self.assertEqual(res_eof["root_code"], "consent-required")
                self.assertFalse(spy_log.exists())
            finally:
                server.stop()

    def test_confirm_package_command_non_interactive_requires_consent(self):
        with ephemeral_keypair("non interactive consent required") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                deb_bin = self.work_dir / "non-int-bin"
                spy_log = self.work_dir / "non-int-spy.log"
                self.setup_deb_manager_spies(deb_bin, spy_log)
                env = dict(self.env)
                env.pop("SOLSTONE_HELPER", None)
                env.pop("SOLSTONE_FAKE_PKG_DB", None)
                env["PATH"] = f"{deb_bin}:{self.bin_dir}:{os.environ['PATH']}"

                code, tty_bytes, stdout, stderr = self.run_pty_command(
                    [
                        str(installer),

                        "--non-interactive",
                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    env,
                    responses=b"yes\n",
                )
                self.assertNotEqual(code, 0)
                res = json.loads(stdout.strip())
                self.assertEqual(res["status"], "refusal")
                self.assertEqual(res["root_code"], "consent-required")
                self.assertFalse(spy_log.exists())
            finally:
                server.stop()

    def test_confirm_package_command_json_without_tty_requires_consent(self):
        with ephemeral_keypair("json no tty consent required") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                deb_bin = self.work_dir / "json-notty-bin"
                spy_log = self.work_dir / "json-notty-spy.log"
                self.setup_deb_manager_spies(deb_bin, spy_log)
                env = dict(self.env)
                env.pop("SOLSTONE_HELPER", None)
                env.pop("SOLSTONE_FAKE_PKG_DB", None)
                env["PATH"] = f"{deb_bin}:{self.bin_dir}:{os.environ['PATH']}"

                proc = subprocess.run(
                    [
                        "setsid",
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=30,
                )
                self.assertNotEqual(proc.returncode, 0)
                res = json.loads(proc.stdout.strip())
                self.assertEqual(res["status"], "refusal")
                self.assertEqual(res["root_code"], "consent-required")
                self.assertFalse(spy_log.exists())
            finally:
                server.stop()

    def test_confirm_package_command_json_yes_succeeds(self):
        with ephemeral_keypair("json yes succeeds") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                deb_bin = self.work_dir / "json-yes-bin"
                spy_log = self.work_dir / "json-yes-spy.log"
                self.setup_deb_manager_spies(deb_bin, spy_log)
                env = dict(self.env)
                env.pop("SOLSTONE_HELPER", None)
                env.pop("SOLSTONE_FAKE_PKG_DB", None)
                env["PATH"] = f"{deb_bin}:{self.bin_dir}:{os.environ['PATH']}"

                proc = subprocess.run(
                    [
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--yes",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                res = json.loads(proc.stdout.strip())
                self.assertEqual(res["status"], "success")
                self.assertEqual(res["components"]["desktop"]["status"], "succeeded")
                self.assertEqual(res["components"]["desktop"]["phase"], "complete")
                self.assertTrue(spy_log.exists())
                spy_cmd = spy_log.read_text(encoding="utf-8").strip()
                self.assertIn(spy_cmd, proc.stderr)
            finally:
                server.stop()

    def test_confirm_package_command_malformed_plan_refused(self):
        for edit in (
            "s#^PLAN deb reinstall [^ ]*#PLAN deb reinstall /var/tmp/corrupted-archive.deb#",
            "s/apt-get update; //",
            "s/ DEBIAN_FRONTEND=.*//",
        ):
            with self.subTest(edit=edit):
                self.answer_edited_plan(edit, accepted=False)
        # The plan as the helper gives it: the edits above are what is refused.
        self.answer_edited_plan("", accepted=True)

    def answer_edited_plan(self, edit: str, *, accepted: bool):
        with ephemeral_keypair("plan invalid refused") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                deb_bin = self.work_dir / "plan-inv-bin"
                spy_log = self.work_dir / "plan-inv-spy.log"
                self.setup_deb_manager_spies(deb_bin, spy_log)

                stub_helper = self.work_dir / "bad-plan-helper.sh"
                write_path_stub(
                    self.work_dir,
                    "bad-plan-helper.sh",
                    'if IFS= read -r line; then\n'
                    '  case "$line" in\n'
                    '    PLAN_PKG*)\n'
                    f'      {{ printf "%s\\n" "$line"; cat; }} | "{HELPER_SCRIPT}" "$@" | sed "{edit}"\n'
                    '      exit 0\n'
                    '      ;;\n'
                    '  esac\n'
                    f'  {{ printf "%s\\n" "$line"; cat; }} | exec "{HELPER_SCRIPT}" "$@"\n'
                    'fi\n',
                )

                env = dict(self.env)
                env["SOLSTONE_HELPER"] = str(stub_helper)
                env.pop("SOLSTONE_FAKE_PKG_DB", None)
                env["PATH"] = f"{deb_bin}:{self.bin_dir}:{os.environ['PATH']}"

                proc = subprocess.run(
                    [
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--yes",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=30,
                )
                res = json.loads(proc.stdout.strip())
                if accepted:
                    self.assertEqual((proc.returncode, res["status"]), (0, "success"), proc.stderr)
                    self.assertTrue(spy_log.exists())
                    return
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(res["status"], "refusal")
                self.assertEqual(res["root_code"], "plan-invalid")
                self.assertFalse(spy_log.exists())
                if self.receipt.exists():
                    self.assertNotIn(b"phase=complete", self.receipt.read_bytes())
            finally:
                server.stop()

    def test_confirm_package_command_manager_failure_leaves_intended_and_resume_preserves(self):
        with ephemeral_keypair("manager failure intended resume") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                deb_bin = self.work_dir / "fail-mgr-bin"
                spy_log = self.work_dir / "fail-mgr-spy.log"
                self.setup_deb_manager_spies(deb_bin, spy_log, fail_apply=True)

                env = dict(self.env)
                env.pop("SOLSTONE_HELPER", None)
                env.pop("SOLSTONE_FAKE_PKG_DB", None)
                env["PATH"] = f"{deb_bin}:{self.bin_dir}:{os.environ['PATH']}"

                proc = subprocess.run(
                    [
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--yes",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=30,
                )
                self.assertNotEqual(proc.returncode, 0)
                res = json.loads(proc.stdout.strip())
                self.assertIn(res["root_code"], ("install-failed", "package-install-failed"))
                self.assertTrue(self.receipt.exists())
                section = receipt_section(self.receipt.read_bytes(), "component:desktop")
                self.assertIn(b"phase=intended", section)
                self.assertNotIn(b"phase=complete", section)

                # Resume: run again with the flag and answer 'no'
                receipt_before = self.receipt.read_bytes()
                code, tty_bytes, stdout, stderr = self.run_pty_command(
                    [
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop",
                        "--no-start",
                        "--confirm-package-command",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    env,
                    responses=b"no\n",
                )
                self.assertNotEqual(code, 0)
                res_resume = json.loads(stdout.strip())
                self.assertEqual(res_resume["root_code"], "consent-declined")
                self.assertEqual(self.receipt.read_bytes(), receipt_before)
            finally:
                server.stop()

    def test_confirm_package_command_two_components_partial_consent(self):
        with ephemeral_keypair("two components partial consent") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin)
            try:
                deb_bin = self.work_dir / "two-comp-bin"
                spy_log = self.work_dir / "two-comp-spy.log"
                self.setup_deb_manager_spies(deb_bin, spy_log)

                env = dict(self.env)
                env.pop("SOLSTONE_HELPER", None)
                env.pop("SOLSTONE_FAKE_PKG_DB", None)
                env["PATH"] = f"{deb_bin}:{self.bin_dir}:{os.environ['PATH']}"

                code, tty_bytes, stdout, stderr = self.run_pty_command(
                    [
                        str(installer),

                        "--route", "deb",
                        "--components", "desktop,tmux",
                        "--no-start",
                        "--confirm-package-command",
                        "--json",
                        "--prefix", str(self.prefix),
                    ],
                    env,
                    responses=[b"yes\n", b"no\n"],
                )
                self.assertNotEqual(code, 0)
                res = json.loads(stdout.strip())
                self.assertEqual(res["root_code"], "consent-declined")
                self.assertEqual(res["components"]["desktop"]["status"], "succeeded")
                self.assertEqual(res["components"]["tmux"]["status"], "failed")

                self.assertTrue(self.receipt.exists())
                section_desktop = receipt_section(self.receipt.read_bytes(), "component:desktop")
                self.assertIn(b"phase=complete", section_desktop)
                if b"[component:tmux]\n" in self.receipt.read_bytes():
                    section_tmux = receipt_section(self.receipt.read_bytes(), "component:tmux")
                    self.assertNotIn(b"phase=complete", section_tmux)

                # Verify only the first manager invocation occurred
                spy_content = spy_log.read_text(encoding="utf-8")
                self.assertIn("solstone-linux", spy_content)
                self.assertNotIn("solstone-tmux", spy_content)
            finally:
                server.stop()


if __name__ == "__main__":
    unittest.main()
