# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Exercise rollback against generated installers and local release servers."""

import json
import os
from pathlib import Path
import re

from solstone_platform.sign import ephemeral_keypair
from tests.install_test_helpers import receipt_section
from tests.test_install_tree_lifecycle import REPO_ROOT, TreeInstallerCase
from tests.test_pq_installer import _build_offer_for_server_root, _write_pq_verifier_double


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

                config.unlink()
                saved.rename(config)
                interrupted = self.run_install(installer, "desktop", start=True, env={
                    **env, "SOLSTONE_TEST_FAIL_BEFORE_CURRENT": "1",
                })
                self.assertEqual(interrupted.returncode, 1)
                self.assertEqual(json.loads(interrupted.stdout)["root_code"], "test-before-current")
                calls.extend(["desktop 2.0.4 install-service", "desktop 2.0.4 uninstall-service", install])
                self.assertEqual(log.read_text().splitlines(), calls)
                self.assertEqual([os.readlink(path) for path in links], original)
                self.assertEqual(self.receipt.read_bytes(), receipt)
            finally:
                base.stop()
                update.stop()

    def test_desktop_handler_on_receipt_refresh(self):
        with ephemeral_keypair("desktop refresh") as (sec, pub, pin):
            server, installer = self.build_release("base", sec, pub, pin, "2.0.0", "2.0.37")
            self.addCleanup(server.stop)

        # Record the actual argument boundaries, then run the normal handler.
        handlers = self.work_dir / "handlers"
        handler = handlers / "desktop/v1/install-desktop"
        handler.parent.mkdir(parents=True)
        handler.write_text(
            '#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGV"\nexec "$HANDLER" "$@"\n'
        )
        argv = self.work_dir / "args"
        log = self.work_dir / "services"
        env = dict(self.env, SOLSTONE_HANDLER_ROOT=str(handlers), ARGV=str(argv),
                   HANDLER=str(REPO_ROOT / "handlers/install-app"), SOLSTONE_TEST_SERVICE_LOG=str(log))
        public = self.prefix / "bin/solstone-linux"
        unit = Path(env["HOME"]) / ".config/systemd/user/solstone-linux.service"
        unit.parent.mkdir(parents=True)
        flags = []

        def run(status, *, skip=False, start=True, no_path=False):
            argv.unlink(missing_ok=True)
            log.unlink(missing_ok=True)
            result = self.run_install(installer, "desktop", flags + (["--no-path"] if no_path else []),
                                      start=start, env=env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout)["components"]["desktop"]["status"], status)
            binary = public if status == "unchanged" else public.resolve(strict=True)
            expected = ["--prefix", str(self.prefix), "--binary", str(binary), "--route", "tree", "--role", "desktop"]
            if skip or not start:
                expected.append("--no-start")
                self.assertFalse(log.exists())
            else:
                self.assertEqual(log.read_text().splitlines(), ["desktop 2.0.37 install-service"])
            if no_path:
                expected.append("--no-path")
            self.assertEqual(argv.read_text().splitlines(), expected)
            self.assertIn(f"no_start={int(not start)}\n".encode(), receipt_section(self.receipt.read_bytes(), "component:desktop"))

        def age(section):
            before = self.receipt.read_bytes()
            part = receipt_section(before, section)
            older = re.sub(rb"(?m)^installer_revision=\d+$", b"installer_revision=37", part)
            self.assertNotEqual(part, older)
            self.receipt.write_bytes(before.replace(part, older))
            return before

        run("succeeded")
        unit.touch()
        # Even with service setup skipped, refresh PATH and the menu entry.
        source = public.resolve().parents[1] / "share/applications/org.solpbc.solstone.Window.desktop"
        source.parent.mkdir(parents=True)
        source.write_text("[Desktop Entry]\nExec=solstone-linux\n")
        launcher = self.data_home / "applications" / source.name
        launcher.parent.touch()  # block mkdir, without relying on permissions
        run("unchanged", skip=True)
        self.assertTrue(launcher.parent.is_file())
        launcher.parent.unlink()
        path_file = self.config_home / "solstone/env"
        path_file.chmod(0o600)
        current = age("solstone")
        run("unchanged", skip=True)
        self.assertEqual(self.receipt.read_bytes(), current)
        self.assertEqual(path_file.stat().st_mode & 0o777, 0o644)
        self.assertIn(str(public), launcher.read_text())
        source.unlink()
        source.parent.rmdir()
        source.parent.parent.rmdir()
        age("component:desktop")
        run("succeeded")  # Ordinary overlay still runs service setup.

        trust, offer = _build_offer_for_server_root(server.root_dir, lane="release", coordinate="2.0.0")
        verifier = _write_pq_verifier_double(self.work_dir / "verifier", log_file=self.work_dir / "calls")
        tf, of = self.work_dir / "trust", self.work_dir / "offer"
        tf.write_bytes(trust)
        of.write_bytes(offer)
        flags = ["--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of)]
        run("succeeded", skip=True)
        current = age("component:desktop")
        run("succeeded", skip=True)
        self.assertEqual(self.receipt.read_bytes(), current)
        unit.unlink()
        age("component:desktop")
        run("succeeded")
        run("unchanged")
        run("succeeded", start=False, no_path=True)
        run("unchanged", start=False, no_path=True)
        unit.touch()
        run("succeeded")  # The prior no-start choice prevents the extra skip.
