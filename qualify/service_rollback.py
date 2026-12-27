# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Exercise rollback against generated installers and local release servers."""

import json
import os

from solstone_platform.sign import ephemeral_keypair
from tests.install_test_helpers import receipt_section
from tests.test_install_tree_lifecycle import TreeInstallerCase


class TestServiceRollback(TreeInstallerCase):
    def test_desktop_recovery_only_rolls_back_attempted_services(self):
        with ephemeral_keypair("desktop service") as (sec, pub, pin):
            base, installer = self.build_release("base", sec, pub, pin, "2.0.0", "2.0.3")
            update, _ = self.build_release("update", sec, pub, pin, "2.0.1", "2.0.4")
            try:
                log = self.work_dir / "service.log"
                home = self.work_dir / "home"
                home.mkdir()
                env = {**self.env, "HOME": str(home), "SOLSTONE_TEST_SERVICE_LOG": str(log)}
                first = self.run_install(installer, "desktop", start=True, env=env)
                self.assertEqual(first.returncode, 0, first.stderr)
                install = "desktop 2.0.3 install-service"
                self.assertEqual(log.read_text().splitlines(), [install])
                receipt = self.receipt.read_bytes()
                self.assertIn(b"no_start=0\n", receipt_section(receipt, "component:desktop"))
                links = [self.prefix / "opt/solstone/desktop/current", self.prefix / "bin/solstone-linux"]
                original = [os.readlink(path) for path in links]

                # With no unit, a repeat install really attempts service repair.
                # Fail both the repair and the restore of that same version.
                base.request_paths.clear()
                failed = self.run_install(
                    installer, "desktop", start=True,
                    env={**env, "SOLSTONE_TEST_SERVICE_FAIL": "desktop:2.0.3:install-service"},
                )
                self.assertNotEqual(failed.returncode, 0)
                self.assertEqual(json.loads(failed.stdout)["root_code"], "rollback-failed")
                calls = [install, install, "desktop 2.0.3 uninstall-service", install]
                self.assertEqual(log.read_text().splitlines(), calls)
                self.assertFalse(any(path.endswith(".tar.gz") for path in base.request_paths))

                # Keep the managed bytes identical for the convergence check.
                # The handler itself refuses to write through a symlink.
                unit = home / ".config/systemd/user/solstone-linux.service"
                unit.parent.mkdir(parents=True)
                unit.touch()
                config = self.config_home / "solstone/env"
                saved = config.rename(self.work_dir / "saved-env")
                config.symlink_to(saved)
                for version in ("2.0.0", "2.0.1"):
                    if version == "2.0.1":
                        installer = self.merge_release(update, base, version, pub, pin)
                    for code, extra in (
                        ("handler-missing", {"SOLSTONE_HANDLER_ROOT": str(self.work_dir / "absent")}),
                        ("handler-failed", {}),
                    ):
                        with self.subTest(version=version, code=code):
                            base.request_paths.clear()
                            refused = self.run_install(installer, "desktop", start=True, env={**env, **extra})
                            self.assertNotEqual(refused.returncode, 0)
                            self.assertEqual(json.loads(refused.stdout)["root_code"], code)
                            fetched = any(path.endswith(".tar.gz") for path in base.request_paths)
                            self.assertEqual(fetched, version == "2.0.1")
                            self.assertEqual(log.read_text().splitlines(), calls)
                            self.assertEqual([os.readlink(path) for path in links], original)
                            self.assertEqual(self.receipt.read_bytes(), receipt)
                            self.assertEqual(config.readlink(), saved)
            finally:
                base.stop()
                update.stop()
