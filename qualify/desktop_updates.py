# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""App-only update controls and production verifier binding."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from unittest.mock import patch

from tools import fixture_builder
from tests.test_pq_installer import _build_offer_for_server_root

from solstone_platform.sign import ephemeral_keypair
from tests import test_install_tree_lifecycle as lifecycle
from tests.test_install_tree_lifecycle import TreeInstallerCase
from tests.install_test_helpers import snapshot_paths
from tests.test_install_tmux_move import TmuxMoveCase
from tests.test_pq_installer import _write_pq_verifier_double
from tools.build_installer import build_installer


class TestDesktopUpdates(TreeInstallerCase):
    def test_production_binds_the_installed_app_before_trust(self):
        script = self.work_dir / "installer"
        build_installer(Path(__file__).resolve().parents[1], script, is_production=True)
        script.chmod(0o755)
        home = self.work_dir / "owner"
        data = home / "data/solstone"
        data.mkdir(parents=True)
        prefix = home / ".local"
        current = prefix / "opt/solstone/desktop/current"
        target = "2.0.99-0123456789ab"
        app = current.parent / target / "bin/solstone-linux"
        app.parent.mkdir(parents=True)
        log = home / "verifier.log"
        _write_pq_verifier_double(app, log_file=log)
        public = prefix / "bin/solstone-linux"
        public.parent.mkdir()
        public.symlink_to(current / "bin/solstone-linux")
        current.symlink_to(target)
        trust = home / "trust"
        trust.write_text(json.dumps({"valid": True, "policy_generation": 1}))
        missing = home / "missing-offer"
        receipt = data / "install.conf"
        shared = (
            f"prefix={prefix}\norigin=https://updates.solstone.app\nroute=tree\nlane=release\n"
            f"arch={os.uname().machine}\nverification=minisign\ninstaller_revision=37\nplatform_version=2.0.99-r1\n"
        )
        original = (
            f"[solstone]\nschema_version=1\nphase=complete\n{shared}[component:desktop]\n{shared}"
            f"role=desktop\nversion=2.0.99\nstatus=installed\nno_start=0\nno_path=0\n"
            f"current={current}\npublic_path={public}\ncurrent_target={target}\nexecutable_relpath=bin/solstone-linux\n"
            f"archive_sha256=0123456789abaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nexecutable_sha256={hashlib.sha256(app.read_bytes()).hexdigest()}\n"
        )
        receipt.write_text(original)

        def run(*, verifier=app, components="desktop", state=data, extra=()):
            result = subprocess.run([
                str(script), *extra, "--upgrade", "--json", "--no-path", "--non-interactive",
                "--components", components, "--route", "tree", "--prefix", str(prefix),
                "--version", "2.0.100-r1", "--pq-verifier", str(verifier), "--pq-state-dir", str(state),
                "--pq-trust", str(trust), "--pq-offer", str(missing),
            ], env={"HOME": str(home), "XDG_DATA_HOME": str(data.parent), "PATH": os.environ["PATH"]},
                text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(receipt.read_text(), expected)
            return json.loads(result.stdout)["root_code"]

        expected = original
        for case in ({"components": "journal,desktop"}, {"verifier": public}, {"state": home}):
            self.assertIn(run(**case), ("verifier-missing", "signature-invalid"))
        for key in ("--pq-verifier", "--pq-state-dir", "--components", "--route"):
            self.assertEqual(run(extra=(key + "=ignored",)), "verifier-missing")
        self.assertEqual(run(extra=("--all",)), "verifier-missing")
        self.assertFalse(log.exists())
        for expected in (
            original.replace("phase=complete", "phase=pending"),
            original.replace("lane=release", "lane=dev"),
            original.replace("no_start=0", "no_start=1"),
            original.replace("executable_sha256=", "executable_sha256=f"),
            original.replace("archive_sha256=0", "archive_sha256=9"),
            original.replace("archive_sha256=", "broken="),
            original.replace("installer_revision=37", "installer_revision=36"),
            original.replace("2.0.99-r1", "2.0.99", 1),
            original + "status=installed\n",
            original + "[component:cli]\nrole=cli\n",
        ):
            receipt.write_text(expected)
            self.assertEqual(run(), "verifier-missing")
        expected = original
        receipt.write_text(original)
        public.unlink()
        public.symlink_to(app)
        self.assertEqual(run(), "verifier-missing")
        public.unlink()
        public.symlink_to(current / "bin/solstone-linux")
        self.assertFalse(log.exists())
        self.assertFalse((data / "update-auth/state.json").exists())
        self.assertEqual(run(), "signature-invalid")
        self.assertTrue((data / "update-auth/state.json").is_file())
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([line["mode"] for line in calls], ["verify-trust"])
        self.assertEqual(calls[0]["argv0"], str(app))

    def test_fresh_app_only(self):
        with ephemeral_keypair("app timer") as (sec, pub, pin):
            base, installer = self.build_release("base", sec, pub, pin, "2.0.0", "2.0.3")
            try:
                home = self.work_dir / "home"
                home.mkdir()
                log = home / "calls"
                env = {**self.env, "HOME": str(home), "SOLSTONE_TEST_UPDATE_LOG": str(log)}
                old = self.run_install(installer, "desktop", ["--no-path"], start=True,
                                       env={**env, "SOLSTONE_TEST_OLD_APP": "1"})
                self.assertEqual(old.returncode, 0, old.stdout + old.stderr)
                self.assertFalse(json.loads(old.stdout)["notices"])
                self.assertFalse(log.exists())
                removed = self.run_install(installer, "desktop", ["--uninstall"], env=env)
                self.assertEqual(removed.returncode, 0, removed.stdout + removed.stderr)
                first = self.run_install(installer, "desktop", ["--no-path"], start=True, env=env)
                self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
                self.assertEqual(log.read_text(), "update --automatic on --fresh\n")
                self.assertIn(f"{self.prefix}/bin/solstone-linux", first.stdout)
                self.assertIn("update --automatic off", first.stdout)
                for extra in ([], ["--upgrade"]):
                    again = self.run_install(installer, "desktop", extra, start=True, env=env)
                    self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
                self.assertEqual(log.read_text(), "update --automatic on --fresh\n")
            finally:
                base.stop()

    def test_app_only_recovery(self):
        home = self.work_dir / "home"
        home.mkdir()
        env = {**self.env, "HOME": str(home)}
        log = home / "calls"
        verifier = _write_pq_verifier_double(home / "verifier", log_file=log)
        body = verifier.read_text().replace("    args = sys.argv[1:]", """    args = sys.argv[1:]
    if args[:1] != ["update"]:
        print("2.0.3")
        return""")
        make_tar = fixture_builder.create_tiny_tar

        def archive(path, files):
            if path.name.startswith("solstone-linux-"):
                files = {name: body.encode() for name in files}
            return make_tar(path, files)

        with ephemeral_keypair("app recovery") as (sec, pub, pin), patch.object(
            fixture_builder, "create_tiny_tar", archive
        ):
            base, installer = self.build_release("base", sec, pub, pin, "2.0.0", "2.0.3")
            self.addCleanup(base.stop)

        def run(*flags, fail=False, **extra):
            result = self.run_install(installer, "desktop", list(flags), env={**env, **extra})
            self.assertEqual(result.returncode != 0, fail, result.stdout + result.stderr)
            return json.loads(result.stdout)

        run()
        trust, offer = _build_offer_for_server_root(base.root_dir, lane="release", coordinate="2.0.0")
        root = base.root_dir / "solstone/update-auth/v1"
        (root / "solstone-linux-tree/release").mkdir(parents=True, exist_ok=True)
        (root / "trust.cbor").write_bytes(trust)
        (root / "solstone-linux-tree/release/offer.cose").write_bytes(offer)
        floor = self.receipt.parent / "update-auth/state.json"
        floor.parent.mkdir(mode=0o700, exist_ok=True)
        floor.write_text("{}")
        run("--upgrade")
        self.assertIn("verification=minisign+ml-dsa-65", self.receipt.read_text())
        # A killed first bootstrap leaves a pending receipt before the
        # native payload exists. The menu resolves after trust verification.
        installed = self.receipt.read_text()
        for role, bundle in (("journal", "all"), ("cli", "capture")):
            pending = installed + (
                f"[component:{role}]\nrole={role}\nplatform_version=2.0.0\nlane=release\n"
                f"origin={base.origin}\nroute=tree\nprefix={self.prefix}\narch=x86_64\n"
                "version=2.0.6\nprior_version=\nstatus=pending\ninstaller_revision=37\n"
            )
            self.receipt.write_text(pending)
            wrong = self.run_install(installer, "desktop", ["--dry-run"], env=env)
            self.assertNotEqual(wrong.returncode, 0)
            for selection in (bundle, f"{role},desktop"):
                preview = self.run_install(installer, selection, ["--dry-run"], env=env)
                self.assertEqual(preview.returncode, 0, preview.stdout + preview.stderr)
            if role == "journal":
                command = shlex.join([str(installer), "--prefix", str(self.prefix), "--no-start", "--dry-run"])
                code, tty, out, err = lifecycle.TestInstallTreeLifecycle.run_pty_command(self, command, env, b"2\n")
                self.assertEqual(code, 0, err + out + tty.decode(errors="replace"))
            self.assertEqual(self.receipt.read_text(), pending)
        self.receipt.write_text(installed)
        # A native removal can stop after deleting the native tree but
        # before publishing the remaining app-only receipt. Retry with the
        # installed app as verifier without touching the saved floor.
        for role in ("journal", "cli"):
            original = self.receipt.read_text()
            if role == "journal":
                floor.unlink()
                original = original.replace("verification=minisign+ml-dsa-65", "verification=minisign")
            self.receipt.write_text(original + (
                f"[component:{role}]\nrole={role}\nplatform_version=2.0.0\nlane=release\n"
                f"origin={base.origin}\nroute=tree\nprefix={self.prefix}\narch=x86_64\n"
                "version=2.0.6\nstatus=installed\n"
            ))
            versions = self.prefix / "versions"
            versions.mkdir()
            left = versions / "remaining"
            left.write_text("partly removed")
            marker = self.receipt.parent / "native-removal"
            binaries = versions / "2.0.6-test/bin"
            binaries.mkdir(parents=True)
            (self.prefix / "current").symlink_to("versions/2.0.6-test")
            (self.prefix / "install-receipt").write_text(
                f"role={role}\nbootstrap_revision=6\nroute=tree\njournal_version=2.0.6\nsignature_verification=verified\n"
            )
            _write_pq_verifier_double(binaries / "solstone", log_file=log)
            launcher = binaries / "journal"
            launcher.write_text("#!/bin/sh\necho journal 2.0.6\n")
            launcher.chmod(0o755)
            interrupted = self.run_install(installer, role, ["--uninstall"], env={
                **env, "SOLSTONE_TEST_FAIL_BEFORE_VERSIONS": role,
            })
            self.assertNotEqual(interrupted.returncode, 0)
            self.assertEqual(json.loads(interrupted.stdout)["root_code"], "remove-failed", interrupted.stdout)
            self.assertTrue(marker.is_file())
            self.assertFalse((self.prefix / "current").is_symlink())
            saved_versions = self.prefix / "moved"
            versions.rename(saved_versions)
            versions.mkdir()
            left.write_text("unrelated")
            refusal = self.run_install(installer, role, ["--uninstall"], env=env)
            self.assertNotEqual(refusal.returncode, 0)
            self.assertEqual(left.read_text(), "unrelated")
            left.unlink()
            versions.rmdir()
            saved_versions.rename(versions)
            for fail in [True, False]:
                result = self.run_install(installer, role, ["--uninstall"], env={
                    **env, "SOLSTONE_TEST_FAIL_UNINSTALL_RECEIPT": role if fail else "",
                })
                self.assertEqual(result.returncode != 0, fail, result.stdout + result.stderr)
                if fail:
                    self.assertEqual(json.loads(result.stdout)["root_code"], "receipt-write-failed")
            self.assertFalse(versions.exists())
            self.assertFalse(marker.exists())
            self.assertNotIn(f"[component:{role}]", self.receipt.read_text())
            self.assertTrue(floor.exists())
        run("--uninstall", fail=True, SOLSTONE_TEST_FAIL_TREE_UNINSTALL_AFTER_PUBLIC="desktop")
        saved = floor.parent / "desktop-install.conf"
        self.assertEqual(saved.read_bytes(), self.receipt.read_bytes())
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        active = self.prefix / "opt/solstone/desktop/current"
        installed = active.resolve(strict=True)
        active.unlink()
        next(installed.rglob("solstone-linux")).unlink()
        held = self.prefix / "held"
        installed.rename(held)
        installed.mkdir()
        unrelated = installed / "unrelated"
        unrelated.touch()
        run("--uninstall", fail=True)
        self.assertTrue(unrelated.exists())
        unrelated.unlink()
        installed.rmdir()
        held.rename(installed)
        run("--uninstall")
        self.assertFalse(installed.exists())
        self.assertTrue(floor.is_file())
        self.assertFalse(self.receipt.exists())
        log.unlink()
        signed = saved.read_text()
        for field in ("archive_sha256", "executable_sha256"):
            saved.write_text(signed.replace(field + "=", field + "=0"))
            run(fail=True)
            self.assertFalse(log.exists())
        saved.write_text(signed)
        payload = base.root_dir / "solstone/release/2.0.0/solstone-linux-2.0.3-linux-x86_64.tar.gz"
        good = payload.read_bytes()
        payload.write_bytes(good + b"!")
        run(fail=True)
        self.assertFalse(log.exists())
        payload.write_bytes(good)
        run()
        self.assertTrue(floor.is_file())
        self.assertFalse(saved.exists())
        self.assertIn("verification=minisign+ml-dsa-65", self.receipt.read_text())
        self.assertEqual(json.loads(log.read_text().splitlines()[0])["mode"], "verify-trust")

    def test_paused_app_adds_and_removes_native_tools(self):
        with ephemeral_keypair("timer handoff") as (sec, pub, pin):
            base, installer = self.build_release("native", sec, pub, pin, "2.0.0", "2.0.3")
            self.addCleanup(base.stop)
        home = self.work_dir / "timer home"
        units = home / ".config/systemd/user"
        units.mkdir(parents=True)
        commands = home / "commands"
        commands.mkdir()
        ctl = commands / "systemctl"
        ctl.write_text("""#!/bin/sh
echo "$*" >>"$HOME/unit-calls"
case "$2" in
    daemon-reload) test ! -f "$HOME/fail-reload" ;;
    enable) rm -f "$HOME/inactive" ;;
    is-active) test ! -f "$HOME/inactive" ;;
esac
""")
        ctl.chmod(0o755)
        log = home / "app-calls"
        self.prefix = home / ".local"
        self.data_home = home / "data %"
        env = {**self.env, "PATH": f"{commands}:{self.env['PATH']}", "HOME": str(home),
               "XDG_DATA_HOME": str(self.data_home), "XDG_CONFIG_HOME": str(home / ".config"),
               "SOLSTONE_TEST_UPDATE_LOG": str(log)}

        def run(role, *flags, fail=False, **extra):
            result = self.run_install(installer, role, list(flags), start=True, env={**env, **extra})
            self.assertEqual(result.returncode != 0, fail, result.stdout + result.stderr)
            return json.loads(result.stdout)

        run("desktop", "--no-auto-update")
        self.assertFalse(log.exists())
        choice = self.receipt.parent / "automatic-update"
        state = self.receipt.parent / "automatic-update-state.json"
        paused = '{"paused":true,"consecutive_failures":2}'
        choice.write_text("on\n")
        state.write_text(paused)
        service = units / "solstone-update.service"
        timer = units / "solstone-update.timer"
        app = ('[Unit]\nDescription=solstone automatic update\n\n[Service]\nType=oneshot\n'
               f'ExecStart="{self.prefix}/bin/solstone-linux" update --unattended\n'
               'Nice=10\nIOSchedulingClass=idle\nTimeoutStartSec=2h\n'
               f'Environment="XDG_DATA_HOME={home}/data %%"\n')
        for role in ("cli", "journal"):
            service.write_text(app)
            daily = ("[Unit]\nDescription=solstone daily update check\n\n[Timer]\nOnCalendar=daily\n"
                     "RandomizedDelaySec=4h\nPersistent=true\n\n[Install]\nWantedBy=timers.target\n")
            timer.write_text(daily)
            (home / "fail-reload").touch()
            (home / "inactive").touch()
            self.assertTrue(run(role)["notices"])
            (home / "fail-reload").unlink()
            self.assertTrue((home / "inactive").exists())
            self.assertFalse(run(role)["notices"])
            self.assertFalse((home / "inactive").exists())
            self.assertEqual(state.read_text(), paused)
            self.assertEqual(service.read_text(), app.replace("/bin/solstone-linux", "/current/bin/solstone"))
            self.assertEqual(choice.read_text(), "on\n")
            self.assertFalse(log.exists())
            service.write_text(app)
            timer.write_text(daily + "# foreign\n")
            run(role, "--uninstall", fail=True)
            self.assertEqual(service.read_text(), app)
            self.assertEqual(timer.read_text(), daily + "# foreign\n")
            timer.write_text(daily)
            run(role)
            self.assertEqual(service.read_text(), app.replace("/bin/solstone-linux", "/current/bin/solstone"))
            run(role, "--uninstall", fail=True, SOLSTONE_TEST_FAIL_TREE_UNINSTALL_AFTER_PUBLIC=role)
            self.assertFalse(timer.exists())
            self.assertFalse(service.exists())
            self.assertEqual(choice.read_text(), "on\n")
            run(role, "--uninstall")
            self.assertEqual(log.read_text(), "update --automatic on --restore\n")
            self.assertEqual(state.read_text(), paused)
            log.unlink()
        # Never execute an unverified app on the path back from a journal.
        public = self.prefix / "bin/solstone-linux"
        binary = public.resolve()
        original = binary.read_bytes()
        target = public.readlink()
        foreign = home / "changed"
        foreign.write_text('#!/bin/sh\necho changed >> "$SOLSTONE_TEST_UPDATE_LOG"\n')
        foreign.chmod(0o755)
        for change in ("public", "binary"):
            service.write_text(app)
            timer.write_text(daily)
            run("journal")
            if change == "public":
                public.unlink()
                public.symlink_to(foreign)
            else:
                binary.write_bytes(foreign.read_bytes())
            result = run("journal", "--uninstall")
            self.assertTrue(result["notices"])
            self.assertFalse(log.exists())
            if change == "public":
                public.unlink()
                public.symlink_to(target)
            else:
                binary.write_bytes(original)
        choice.write_text("off\n")
        run("journal")
        launcher = self.prefix / "current/bin/journal"
        with launcher.open("r+") as f:
            body = f.read()
            f.seek(0)
            f.write(body.replace("#!/bin/sh", """#!/bin/sh
if [ "$1" = setup ] && [ "$2" = --clean-uninstall ]; then
    touch "$HOME/cleaned"
    if [ -f "$HOME/.config/systemd/user/solstone-update.timer" ]; then
        rm -f "$HOME/.config/systemd/user/solstone-update.timer"
        echo off >"$XDG_DATA_HOME/solstone/automatic-update"
    fi
    exit 0
fi""", 1))
        timer.write_text("unrelated")
        for saved_choice in ("off", None):
            if saved_choice is None:
                choice.unlink()
            run("journal", "--uninstall", fail=True)
            self.assertEqual(timer.read_text(), "unrelated")
            self.assertFalse((home / "cleaned").exists())
        choice.write_text("off\n")
        timer.unlink()
        run("journal", "--uninstall")
        self.assertTrue((home / "cleaned").exists())
        self.assertFalse(log.exists())
        self.assertEqual(choice.read_text(), "off\n")
        run("desktop", "--uninstall")
        run("desktop")
        self.assertFalse(log.exists())
        for order in ("cli,desktop", "desktop,cli"):
            choice.write_text("on\n")
            service.write_text(app)
            timer.write_text(daily)
            run("cli")
            self.assertIn("/current/bin/solstone", service.read_text())
            timer.write_text("unrelated")
            run(order, "--uninstall", fail=True)
            self.assertEqual(timer.read_text(), "unrelated")
            timer.write_text(daily)
            run(order, "--uninstall")
            self.assertFalse(timer.exists())
            self.assertFalse(service.exists())
            self.assertFalse(log.exists())
            choice.write_text("off\n")
            run("desktop")
        for old_choice in ("off", None):
            if old_choice is None:
                choice.unlink()
            self.receipt.write_text(re.sub(r"(?m)^installer_revision=\d+$", "installer_revision=36", self.receipt.read_text()))
            run("journal")
            self.assertFalse(log.exists())
            self.assertEqual(choice.read_text().strip() if choice.exists() else None, old_choice)
            run("journal", "--uninstall")


class TestDesktopLoader(TmuxMoveCase):
    def check_refusal(self, *, move=False, newer=False, pq=False, skipped=False):
        with ephemeral_keypair("desktop loader") as (sec, pub, pin):
            server, installer = self.build_release(sec, pub, pin, desktop_version="2.0.37")
            self.addCleanup(server.stop)
            upgrade = ["--upgrade", "--yes", "--json"]
            if move:
                self.seed_tree_tmux(version="0.1.0", lane="staging")
                result = self.assert_ran(self.run_installer(installer, *upgrade))
                self.assertEqual(result["components"]["tmux"]["status"], "moved")
            else:
                self.assert_ran(self.run_installer(installer, "--components", "desktop", "--route", "tree", "--json"))

            prefix = Path(self.env["HOME"]) / ".local"
            root = prefix / "opt/solstone/desktop"
            public = prefix / "bin/solstone-linux"
            public.chmod(0o700)
            neighbor = root / "2.0.36-123456789abc"
            neighbor.mkdir()
            (neighbor / "keep").write_bytes(b"previous")
            coordinate = "2.0.0"
            if newer:
                coordinate = "2.0.1"
                self.add_catalogue(sec, pin, platform_version=coordinate, desktop_version="2.0.38")
                manifest = json.loads((server.root_dir / "solstone/release/2.0.1/platform.json").read_bytes())
                digest = manifest["components"]["desktop"]["arches"]["x86_64"]["tree"]["sha256"]
                dest = root / f"2.0.38-{digest[:12]}"
                old = dest / "solstone-linux-2.0.38-linux-x86_64/bin/solstone-linux"
                old.parent.mkdir(parents=True)
                old.write_bytes(b"prior copy")
                extra = dest / "extra"
                extra.write_bytes(b"keep on overlay")
            if pq:
                trust, offer = _build_offer_for_server_root(server.root_dir, lane="release", coordinate=coordinate)
                verifier = _write_pq_verifier_double(self.work_dir / "verifier", log_file=self.work_dir / "calls")
                tf, of = self.work_dir / "trust", self.work_dir / "offer"
                tf.write_bytes(trust)
                of.write_bytes(offer)
                upgrade.extend(["--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of)])
            if skipped:
                self.tree_receipt.write_bytes(self.tree_receipt.read_bytes().replace(
                    b"verification=minisign", b"verification=digest-matched; signatures skipped"
                ))

            def version():
                return subprocess.check_output([public, "--version"], env=self.env, text=True).strip()

            self.assertEqual(version(), "2.0.37")
            log = self.work_dir / "updates"
            blocked = dict(self.env, SOLSTONE_DESKTOP_UNLOADABLE="1", SOLSTONE_TEST_UPDATE_LOG=str(log))
            paths = (root, public, self.tree_receipt, self.marker_path, self.service_log, log)
            if skipped or (pq and not newer):
                unexpected = root / "current/unverified"
                unexpected.write_bytes(b"extra")
                original = snapshot_paths(*paths)
                mismatch = self.assert_ran(self.run_installer(installer, *upgrade, env=blocked), 1)
                self.assertEqual(mismatch["root_code"], "digest-mismatch")
                self.assertEqual(snapshot_paths(*paths), original)
                unexpected.unlink()
            before = snapshot_paths(*paths)
            refusal = self.assert_ran(self.run_installer(installer, *upgrade, env=blocked), 1)
            self.assertEqual(refusal["root_code"], "runtime-libraries-missing")
            self.assertEqual(refusal["mutation_state"], "none")
            self.assertEqual(snapshot_paths(*paths), before)
            self.assertEqual(version(), "2.0.37")
            self.assert_ran(self.run_installer(installer, *upgrade))
            self.assertEqual(version(), "2.0.38" if newer else "2.0.37")
            if newer:
                self.assertEqual(extra.exists(), not pq)

    def test_repeat(self):
        self.check_refusal()

    def test_repeat_after_move(self):
        self.check_refusal(move=True)

    def test_reverify_skipped(self):
        self.check_refusal(skipped=True)

    def test_reverify_current(self):
        self.check_refusal(pq=True)

    def test_overlay(self):
        self.check_refusal(newer=True)

    def test_replacement(self):
        self.check_refusal(newer=True, pq=True)
