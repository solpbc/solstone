# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Exercise Mac listing without installing or verifying either app."""

from tests.test_install_macos import MacInstallerCase


class TestMacList(MacInstallerCase):
    def test_list_before_and_after_installing_one_app(self):
        log = self.root / "codesign.log"
        for partial in (False, True):
            if partial:
                install = self.run_installer("--components", "journal")
                self.assertEqual(install.returncode, 0, install.stdout)
                self.assertEqual(self.result(install)["components"]["journal"]["status"], "installed")
                self.server.request_paths.clear()
            for flags, expected in (([], "listed"), (["--dry-run"], "planned")):
                with self.subTest(partial=partial, flags=flags):
                    proc = self.run_installer("--list", *flags, extra_env={"SOLSTONE_FAKE_CODESIGN_LOG": str(log)})
                    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    report = self.result(proc)
                    self.assertEqual((report["status"], report["root_code"]), ("success", "list"))
                    self.assertEqual(report["verification_layers"], "not-completed")
                    self.assertEqual(report["components"], {
                        role: {"role": role, "route": "app", "phase": expected, "status": expected, "target_version": None}
                        for role in ("journal", "app")
                    })
                    self.assertFalse(log.exists())
                    self.assertEqual(self.server.request_paths, [])
                    self.assertEqual((self.applications / "journal.app" / "payload").exists(), partial)
                    self.assertFalse((self.applications / "solstone.app").exists())

    def test_selected_app_can_still_fail(self):
        proc = self.run_installer("--components", "app", extra_env={"SOLSTONE_FAKE_BAD_TEAM": "1"})
        self.assertEqual(proc.returncode, 1, proc.stdout)
        report = self.result(proc)
        self.assertEqual(report["root_code"], "identity-mismatch")
        app = report["components"]["app"]
        self.assertEqual((app["phase"], app["status"]), ("failed", "failed"))
