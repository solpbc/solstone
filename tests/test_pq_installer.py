# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Tests for installer ML-DSA-65 verification, self-detection, comp_dest safety, and forward-only checks."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from solstone_platform.canonical import canonical_json_bytes, parse_json_strict
from solstone_platform.sign import ephemeral_keypair
from tests.install_test_helpers import (
    HermeticInstallerTestCase,
    receipt_section,
    setup_fake_sudo,
    setup_package_launcher_spy,
    setup_test_release_server,
    sign_fixture_file,
    write_path_stub,
)
from tools.build_installer import build_installer

REPO_ROOT = Path(__file__).resolve().parent.parent
HELPER_SCRIPT = REPO_ROOT / "helpers" / "solstone-pkg-helper.sh"


def _write_pq_verifier_double(path: Path, *, log_file: Path, tag: str = "v1") -> Path:
    """Create an executable solstone verifier double matching `solstone update --verify-target`."""
    script = f"""#!{sys.executable}
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    args = sys.argv[1:]
    if len(args) >= 2 and args[0] == "update" and args[1] == "--verify-minisig":
        flags = {{}}
        i = 2
        while i < len(args):
            tok = args[i]
            if not tok.startswith("--") or i + 1 >= len(args):
                sys.exit(2)
            flags[tok[2:]] = args[i + 1]
            i += 2
        for req in ("pubkey", "file", "sig"):
            if req not in flags:
                sys.exit(2)
        for pkey in ("file", "sig"):
            fp = Path(flags[pkey])
            if fp.is_symlink() or not fp.is_file():
                sys.stderr.write("refused: signature-invalid: not regular\\n")
                sys.exit(1)
        rec = {{
            "mode": "verify-minisig",
            "tag": {tag!r},
            "argv0": sys.argv[0],
            "pubkey": flags["pubkey"],
            "file": flags["file"],
            "sig": flags["sig"],
        }}
        with open({str(log_file)!r}, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\\n")
        if os.environ.get("SOLSTONE_TEST_BUILTIN_MINISIG_FAIL") == "1":
            sys.stderr.write("refused: signature-invalid: injected minisig refusal\\n")
            sys.exit(1)
        real_ms = os.environ.get("SOLSTONE_TEST_REAL_MINISIGN")
        if real_ms:
            import subprocess
            proc = subprocess.run(
                [real_ms, "-V", "-P", flags["pubkey"], "-m", flags["file"], "-x", flags["sig"]],
                capture_output=True,
            )
            if proc.returncode != 0:
                sys.stderr.write("refused: signature-invalid: real minisign rejected\\n")
                sys.exit(1)
        return
    if len(args) >= 2 and args[0] == "update" and args[1] == "--verify-trust":
        flags = {{}}
        i = 2
        while i < len(args):
            tok = args[i]
            if not tok.startswith("--") or i + 1 >= len(args):
                sys.stderr.write("usage: solstone update --verify-trust --trust <FILE> --state-dir <DIR>\\n")
                sys.exit(2)
            flags[tok[2:]] = args[i + 1]
            i += 2
        for req in ("trust", "state-dir"):
            if req not in flags:
                sys.stderr.write("usage: solstone update --verify-trust --trust <FILE> --state-dir <DIR>\\n")
                sys.exit(2)
        tp = Path(flags["trust"])
        if tp.is_symlink() or not tp.is_file():
            sys.stderr.write("refused: policy-invalid: trust not regular\\n")
            sys.exit(1)
        trust = json.loads(tp.read_text(encoding="utf-8"))
        if not trust.get("valid", True):
            sys.stderr.write("refused: policy-invalid: bad trust\\n")
            sys.exit(1)
        sd = Path(flags["state-dir"])
        auth_d = sd / "update-auth"
        sf = auth_d / "state.json"
        if sd.is_symlink() or auth_d.is_symlink() or sf.is_symlink():
            sys.stderr.write("refused: pq-state-corrupt: symlink\\n")
            sys.exit(1)
        cur = {{}}
        if sf.exists():
            txt = sf.read_text(encoding="utf-8").strip()
            if txt == "REVOKED":
                sys.stderr.write("refused: signer-revoked: revoked in state\\n")
                sys.exit(1)
            if txt:
                cur = json.loads(txt)
        new_gen = int(trust.get("policy_generation", 1))
        old_gen = int(cur.get("policy_generation", 0))
        if new_gen < old_gen:
            sys.stderr.write("refused: policy-rollback: trust generation regressed\\n")
            sys.exit(1)
        cur["policy_generation"] = max(old_gen, new_gen)
        if "revoked_key" in trust:
            cur["revoked_key"] = trust["revoked_key"]
        auth_d.mkdir(parents=True, exist_ok=True)
        sf.write_text(json.dumps(cur), encoding="utf-8")
        rec = {{
            "mode": "verify-trust",
            "tag": {tag!r},
            "argv0": sys.argv[0],
            "trust": flags["trust"],
            "state_dir": flags["state-dir"],
            "policy_generation": new_gen,
        }}
        with open({str(log_file)!r}, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\\n")
        return
    if len(args) < 2 or args[0] != "update" or args[1] != "--verify-target":
        if args[:2] == ["journal", "--version"] or args == ["--version"]:
            print("2.0.6")
            return
        sys.exit(2)
    flags = {{}}
    i = 2
    while i < len(args):
        tok = args[i]
        if not tok.startswith("--") or i + 1 >= len(args):
            sys.stderr.write("usage: solstone update --verify-target --trust FILE --offer FILE --lane LANE --arch ARCH --path REL_PATH --file FILE\\n")
            sys.exit(2)
        flags[tok[2:]] = args[i + 1]
        i += 2
    for req in ("trust", "offer", "lane", "arch", "path", "file"):
        if req not in flags:
            sys.stderr.write("usage: solstone update --verify-target --trust FILE --offer FILE --lane LANE --arch ARCH --path REL_PATH --file FILE\\n")
            sys.exit(2)

    file_p = Path(flags["file"])
    if file_p.is_symlink() or not file_p.is_file():
        sys.stderr.write("refused: target-file: not regular\\n")
        sys.exit(1)
    digest = hashlib.sha256(file_p.read_bytes()).hexdigest()
    rec = {{
        "tag": {tag!r},
        "argv0": sys.argv[0],
        "path": flags["path"],
        "lane": flags["lane"],
        "arch": flags["arch"],
        "coordinate": flags.get("coordinate"),
        "state_dir": flags.get("state-dir"),
        "sha256": digest,
        "length": file_p.stat().st_size,
    }}
    with open({str(log_file)!r}, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\\n")

    offer = json.loads(Path(flags["offer"]).read_text(encoding="utf-8"))
    trust = json.loads(Path(flags["trust"]).read_text(encoding="utf-8"))
    if not trust.get("valid", True):
        sys.stderr.write("refused: policy-invalid: bad trust\\n")
        sys.exit(1)
    if offer.get("lane") != flags["lane"]:
        sys.stderr.write("refused: offer-scope: lane mismatch\\n")
        sys.exit(1)
    coord = flags.get("coordinate")
    if coord is not None and offer.get("coordinate") != coord:
        sys.stderr.write("refused: pq-offer-mismatch: coordinate mismatch\\n")
        sys.exit(1)
    if flags.get("state-dir"):
        sf = Path(flags["state-dir"]) / "update-auth" / "state.json"
        if sf.is_symlink():
            sys.stderr.write("refused: pq-state-corrupt: symlink state\\n")
            sys.exit(1)
        if sf.exists():
            raw_state = sf.read_text(encoding="utf-8").strip()
            if raw_state == "REVOKED":
                sys.stderr.write("refused: signer-revoked: revoked in state\\n")
                sys.exit(1)
            if raw_state:
                st_obj = json.loads(raw_state)
                if st_obj.get("revoked_key") and offer.get("signer") == st_obj["revoked_key"]:
                    sys.stderr.write("refused: signer-revoked: offer signer revoked\\n")
                    sys.exit(1)
                min_seq = int(st_obj.get("highest_offer_sequence", 0))
                if int(offer.get("sequence", 1)) < min_seq:
                    sys.stderr.write("refused: offer-rollback: stale offer sequence\\n")
                    sys.exit(1)
                min_coord = st_obj.get("installed_coordinate")
                if min_coord and offer.get("coordinate", "") < min_coord:
                    sys.stderr.write("refused: downgrade-refused: lower coordinate\\n")
                    sys.exit(1)
    expected = offer.get("targets", {{}}).get(flags["path"])
    if expected is None:
        sys.stderr.write(f"refused: target-missing: {{flags['path']}}\\n")
        sys.exit(1)
    if expected["arch"] not in ("any", flags["arch"]):
        sys.stderr.write("refused: target-arch: arch mismatch\\n")
        sys.exit(1)
    if expected["sha256"] != digest or expected["length"] != file_p.stat().st_size:
        sys.stderr.write(f"refused: target-mismatch: {{flags['path']}}\\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def _build_offer_for_server_root(
    www_root: Path,
    *,
    lane: str,
    coordinate: str,
    arch: str = "x86_64",
    omit_paths: set[str] | None = None,
    corrupt_path: str | None = None,
) -> tuple[bytes, bytes]:
    omit = omit_paths or set()
    targets = {}
    for fp in sorted(www_root.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(www_root).as_posix()
        if rel.startswith("solstone/update-auth/") or rel.endswith("/latest"):
            continue
        if rel in omit:
            continue
        data = fp.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if rel == corrupt_path:
            digest = "0" * 64
        t_arch = "any"
        if "x86_64" in rel or "amd64" in rel:
            t_arch = "x86_64"
        elif "aarch64" in rel or "arm64" in rel:
            t_arch = "aarch64"
        targets[rel] = {"arch": t_arch, "length": len(data), "sha256": digest}
    trust_bytes = json.dumps({"valid": True, "generation": 1}).encode("utf-8")
    offer_bytes = json.dumps({"lane": lane, "coordinate": coordinate, "targets": targets}).encode("utf-8")
    return trust_bytes, offer_bytes


class TestPQInstaller(HermeticInstallerTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/var/tmp", prefix="solstone-pq-inst-")
        self.work = Path(self.tmp.name)
        self.prefix = self.work / "prefix"
        self.data_home = self.work / "data"
        self.config_home = self.work / "config"
        self.etc_root = self.work / "etc"
        self.lock_dir = self.work / "lock"
        self.bin_dir = self.work / "bin"
        self.fake_db = self.work / "db"
        self.fake_root = self.work / "fake-root"
        for d in (self.data_home, self.config_home, self.etc_root, self.lock_dir, self.bin_dir, self.fake_db, self.fake_root):
            d.mkdir(parents=True)
        setup_fake_sudo(self.bin_dir)
        self.service_log = self.work / "service.log"
        self.boot_args_log = self.work / "boot-args.log"
        self.verifier_log = self.work / "verifier.jsonl"
        self.env = {
            **os.environ,
            "PATH": f"{self.bin_dir}:{os.environ['PATH']}",
            "XDG_DATA_HOME": str(self.data_home),
            "XDG_CONFIG_HOME": str(self.config_home),
            "SOLSTONE_ETC_ROOT": str(self.etc_root),
            "SOLSTONE_LOCK_DIR": str(self.lock_dir),
            "SOLSTONE_FAKE_PKG_DB": str(self.fake_db),
            "SOLSTONE_FAKE_ROOT": str(self.fake_root),
            "SOLSTONE_HELPER": str(HELPER_SCRIPT),
            "SOLSTONE_TEST_SERVICE_LOG": str(self.service_log),
            "SOLSTONE_BOOTSTRAP_ARGS_LOG": str(self.boot_args_log),
            "SOLSTONE_FAKE_JOURNAL_LAUNCHER": str(setup_package_launcher_spy(self.bin_dir)),
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _read_verifier_calls(self) -> list[dict]:
        if not self.verifier_log.exists():
            return []
        return [json.loads(ln) for ln in self.verifier_log.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def _build_server_and_installer(self, tag: str, sec, pub, pin, *, version="2.0.0", desktop_version="2.0.37", min_rev=20, boot_rev=5):
        sdir = self.work / tag
        sdir.mkdir(parents=True, exist_ok=True)
        server, www = setup_test_release_server(
            sdir,
            sec,
            pin,
            version=version,
            desktop_version=desktop_version,
            min_installer_revision=min_rev,
            bootstrap_revision=boot_rev,
            bootstrap_journal_cli=True,
        )
        self.addCleanup(server.stop)
        installer = sdir / "install.sh"
        build_installer(
            REPO_ROOT,
            installer,
            platform_pub_path=pub,
            platform_key_id=pin.key_id,
            origin=server.origin,
            native_test_pins=server.native_pins,
        )
        return server, www, installer

    def test_pq_flag_validation_and_production_loopback_refusal(self):
        prod_inst = build_installer(REPO_ROOT, self.work / "prod-install.sh", is_production=True)
        # Production build (TEST_SEAM=0) refuses http://127.0.0.1
        proc_origin = subprocess.run(
            [str(prod_inst), "--origin", "http://127.0.0.1:8080", "--json"],
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_origin.returncode, 0)
        self.assertEqual(json.loads(proc_origin.stdout)["root_code"], "origin-invalid")

        # Partial PQ flags refused offline
        for partial in (
            ["--pq-verifier", "/bin/true"],
            ["--pq-verifier=/bin/true", "--pq-trust=/dev/null"],
            ["--pq-offer", "/dev/null"],
            ["--pq-state-dir", str(self.work)],
            ["--pq-verifier="],
            ["--pq-trust", "--json"],
        ):
            with self.subTest(partial=partial):
                proc = subprocess.run(
                    [str(prod_inst), *partial, "--json"],
                    env=self.env,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(json.loads(proc.stdout)["root_code"], "missing-value")

        # No skip-PQ flag accepted
        for flag in ("--skip-pq", "--no-pq", "--disable-pq"):
            proc = subprocess.run([str(prod_inst), flag, "--json"], env=self.env, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(json.loads(proc.stdout)["root_code"], "unknown-argument")

    def test_tree_pq_verification_flag_forwarding_and_canonicalized_verifier(self):
        with ephemeral_keypair("pq tree") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("tree", sec, pub, pin)
            trust_b, offer_b = _build_offer_for_server_root(www, lane="release", coordinate="2.0.0")
            trust_f = self.work / "trust.cbor"
            offer_f = self.work / "offer.cose"
            state_d = self.work / "state"
            state_d.mkdir(mode=0o700)
            trust_f.write_bytes(trust_b)
            offer_f.write_bytes(offer_b)

            # First establish an owned journal install, then point $PREFIX/current to versions/2.0.6-pre
            # holding our canonical verifier double. During the PQ upgrade, bootstrap flips $PREFIX/current
            # to versions/2.0.6-fixture (whose solstone binary is NOT our verifier double)!
            p_init = subprocess.run(
                [
                    str(installer), "--components", "journal", "--prefix", str(self.prefix),
                    "--no-start", "--no-path", "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(p_init.returncode, 0, p_init.stdout + p_init.stderr)
            pre_dir = self.prefix / "versions" / "2.0.6-pre"
            shutil.copytree(self.prefix / "versions" / "2.0.6-fixture", pre_dir)
            shutil.rmtree(self.prefix / "versions" / "2.0.6-fixture")
            pre_bin = pre_dir / "bin" / "solstone"
            _write_pq_verifier_double(pre_bin, log_file=self.verifier_log, tag="pre-canonical")
            (self.prefix / "current").unlink()
            (self.prefix / "current").symlink_to("versions/2.0.6-pre")
            symlink_verifier = self.prefix / "current" / "bin" / "solstone"

            proc = subprocess.run(
                [
                    str(installer),
                    "--components", "journal,desktop",
                    "--prefix", str(self.prefix),
                    "--no-start", "--no-path",
                    f"--pq-verifier={symlink_verifier}",
                    "--pq-trust", str(trust_f),
                    f"--pq-offer={offer_f}",
                    "--pq-state-dir", str(state_d),
                    "--json",
                ],
                env=self.env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(os.readlink(self.prefix / "current"), "versions/2.0.6-fixture")
            report = json.loads(proc.stdout)
            self.assertEqual(report["verification_layers"], "minisign+ml-dsa-65+digest")

            calls = self._read_verifier_calls()
            verified_paths = {c["path"] for c in calls}
            expected_paths = {
                "solstone/release/2.0.0/platform.json",
                "solstone/release/2.0.0/platform.json.minisig",
                "solstone/release/2.0.0/solstone-journal-2.0.6-linux-x86_64.manifest.json",
                "solstone/release/2.0.0/solstone-journal-2.0.6-linux-x86_64.manifest.json.minisig",
                "solstone/release/2.0.0/solstone-journal-2.0.6-linux-x86_64.release",
                "solstone/release/2.0.0/solstone-journal-2.0.6-linux-x86_64.sha256",
                "solstone/release/2.0.0/solstone-linux-2.0.37-linux-x86_64.rust-release-manifest.json",
                "solstone/release/2.0.0/solstone-linux-2.0.37-linux-x86_64.rust-release-manifest.json.minisig",
                "solstone-journal/release/2.0.6/solstone-journal-2.0.6-install.sh",
                "solstone/release/2.0.0/solstone-linux-2.0.37-linux-x86_64.tar.gz",
            }
            self.assertTrue(expected_paths.issubset(verified_paths), f"missing: {expected_paths - verified_paths}")
            # platform.json verified with --coordinate
            plat_call = next(c for c in calls if c["path"] == "solstone/release/2.0.0/platform.json")
            self.assertEqual(plat_call["coordinate"], "2.0.0")
            # EVERY call (including desktop .tar.gz AFTER journal flipped current!) used pre-upgrade canonical path!
            for c in calls:
                self.assertEqual(c["tag"], "pre-canonical")
                self.assertEqual(c["argv0"], str(pre_bin.resolve()))
                self.assertEqual(c["state_dir"], str(state_d.resolve()))

            # Delegated bootstrap received canonicalized --pq-* flags as --flag val
            boot_args = self.boot_args_log.read_text(encoding="utf-8").splitlines()
            idx_v = boot_args.index("--pq-verifier")
            self.assertEqual(boot_args[idx_v + 1], str(pre_bin.resolve()))
            self.assertIn("--pq-trust", boot_args)
            self.assertIn("--pq-offer", boot_args)
            idx_s = boot_args.index("--pq-state-dir")
            self.assertEqual(boot_args[idx_s + 1], str(state_d.resolve()))

            # Receipts record verification=minisign+ml-dsa-65
            receipt_bytes = (self.data_home / "solstone" / "install.conf").read_bytes()
            self.assertIn(b"verification=minisign+ml-dsa-65\n", receipt_section(receipt_bytes, "solstone"))
            self.assertIn(b"verification=minisign+ml-dsa-65\n", receipt_section(receipt_bytes, "component:desktop"))

    def test_tampered_fetched_files_refused_in_pq_mode(self):
        with ephemeral_keypair("pq tamper") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("tamper", sec, pub, pin)
            verifier = _write_pq_verifier_double(self.work / "solstone-v", log_file=self.verifier_log)
            target_cases = [
                "solstone/release/2.0.0/platform.json",
                "solstone/release/2.0.0/platform.json.minisig",
                "solstone/release/2.0.0/solstone-journal-2.0.6-linux-x86_64.manifest.json",
                "solstone/release/2.0.0/solstone-journal-2.0.6-linux-x86_64.manifest.json.minisig",
                "solstone/release/2.0.0/solstone-journal-2.0.6-linux-x86_64.release",
                "solstone/release/2.0.0/solstone-journal-2.0.6-linux-x86_64.sha256",
                "solstone/release/2.0.0/solstone-linux-2.0.37-linux-x86_64.rust-release-manifest.json",
                "solstone/release/2.0.0/solstone-linux-2.0.37-linux-x86_64.rust-release-manifest.json.minisig",
                "solstone-journal/release/2.0.6/solstone-journal-2.0.6-install.sh",
                "solstone/release/2.0.0/solstone-linux-2.0.37-linux-x86_64.tar.gz",
            ]
            for victim in target_cases:
                with self.subTest(victim=victim):
                    pfx = self.work / f"pfx-{abs(hash(victim))}"
                    trust_b, offer_b = _build_offer_for_server_root(www, lane="release", coordinate="2.0.0", corrupt_path=victim)
                    tf = self.work / "t.cbor"
                    of = self.work / "o.cose"
                    tf.write_bytes(trust_b)
                    of.write_bytes(offer_b)
                    proc = subprocess.run(
                        [
                            str(installer),
                            "--components", "journal,desktop" if "journal" in victim else "desktop",
                            "--prefix", str(pfx),
                            "--no-start", "--no-path",
                            "--pq-verifier", str(verifier),
                            "--pq-trust", str(tf),
                            "--pq-offer", str(of),
                            "--json",
                        ],
                        env=self.env,
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(proc.returncode, 0, victim)
                    self.assertEqual(json.loads(proc.stdout)["root_code"], "signature-invalid", victim)
                    self.assertFalse((pfx / "opt/solstone/desktop/current").exists())

            # Latest coordinate mismatch against offer refused
            trust_b, offer_b = _build_offer_for_server_root(www, lane="release", coordinate="2.0.99")
            (self.work / "t.cbor").write_bytes(trust_b)
            (self.work / "o.cose").write_bytes(offer_b)
            proc_coord = subprocess.run(
                [
                    str(installer), "--components", "desktop", "--prefix", str(self.work / "pfx-coord"),
                    "--no-start", "--no-path",
                    "--pq-verifier", str(verifier), "--pq-trust", str(self.work / "t.cbor"),
                    "--pq-offer", str(self.work / "o.cose"), "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_coord.returncode, 0)
            self.assertEqual(json.loads(proc_coord.stdout)["root_code"], "signature-invalid")

            # Tampered package .deb refused before package manager invocation
            trust_b, offer_b = _build_offer_for_server_root(
                www, lane="release", coordinate="2.0.0",
                corrupt_path="solstone/release/2.0.0/solstone-linux_2.0.37-1_amd64.deb",
            )
            (self.work / "t.cbor").write_bytes(trust_b)
            (self.work / "o.cose").write_bytes(offer_b)
            proc_pkg = subprocess.run(
                [
                    str(installer), "--route", "deb", "--components", "desktop",
                    "--prefix", str(self.work / "pfx-pkg"),
                    "--no-start", "--no-path",
                    "--pq-verifier", str(verifier), "--pq-trust", str(self.work / "t.cbor"),
                    "--pq-offer", str(self.work / "o.cose"), "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_pkg.returncode, 0)
            self.assertEqual(json.loads(proc_pkg.stdout)["root_code"], "signature-invalid")
            self.assertFalse((self.fake_db / "install.log").exists())

    def test_desktop_comp_dest_dirty_replace_and_current_tamper_refusal(self):
        with ephemeral_keypair("pq comp_dest") as (sec, pub, pin):
            server_old, www_old, _ = self._build_server_and_installer(
                "compdest-old", sec, pub, pin, version="2.0.0", desktop_version="2.0.37", boot_rev=2
            )
            _, www_new, installer = self._build_server_and_installer(
                "compdest-new", sec, pub, pin, version="2.0.1", desktop_version="2.0.38", boot_rev=2
            )
            shutil.copytree(www_old / "solstone/release/2.0.0", www_new / "solstone/release/2.0.0")
            # Install 2.0.37 cleanly first so desktop is owned and current points to 2.0.37.
            p_old = subprocess.run(
                [
                    str(installer), "--components", "desktop", "--version", "2.0.0",
                    "--prefix", str(self.prefix), "--no-start", "--no-path", "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(p_old.returncode, 0, p_old.stdout + p_old.stderr)
            self.assertTrue(server_old.origin)

            trust_b, offer_b = _build_offer_for_server_root(www_new, lane="release", coordinate="2.0.1")
            tf = self.work / "t.cbor"
            of = self.work / "o.cose"
            tf.write_bytes(trust_b)
            of.write_bytes(offer_b)
            verifier = _write_pq_verifier_double(self.work / "solstone-v", log_file=self.verifier_log)

            manifest = json.loads((www_new / "solstone/release/2.0.1/platform.json").read_text())
            d_sha = manifest["components"]["desktop"]["arches"]["x86_64"]["tree"]["sha256"]
            comp_dest = self.prefix / "opt/solstone/desktop" / f"2.0.38-{d_sha[:12]}"

            # Case 1: leftover dirty comp_dest (NOT current) -> atomically replaced, planted file removed!
            comp_dest.mkdir(parents=True)
            planted = comp_dest / "planted-evil.txt"
            planted.write_text("evil")
            proc = subprocess.run(
                [
                    str(installer), "--components", "desktop", "--upgrade", "--version", "2.0.1",
                    "--prefix", str(self.prefix), "--no-start", "--no-path",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of), "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertFalse(planted.exists())

            # Case 2: comp_dest IS current and receipt has pre-bridge verification=minisign -> NOT skipped!
            # Planting a file inside active comp_dest MUST fail diff with digest-mismatch!
            rcpt = self.data_home / "solstone" / "install.conf"
            rcpt.write_text(rcpt.read_text().replace("verification=minisign+ml-dsa-65", "verification=minisign"))
            planted.write_text("tampered-in-place")
            proc_bad = subprocess.run(
                [
                    str(installer), "--components", "desktop", "--upgrade", "--version", "2.0.1",
                    "--prefix", str(self.prefix), "--no-start", "--no-path",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of), "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            self.assertEqual(json.loads(proc_bad.stdout)["root_code"], "digest-mismatch")

            # Removing the planted file allows clean re-verification and upgrades receipt to minisign+ml-dsa-65.
            planted.unlink()
            proc_ok = subprocess.run(
                [
                    str(installer), "--components", "desktop", "--upgrade", "--version", "2.0.1",
                    "--prefix", str(self.prefix), "--no-start", "--no-path",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of), "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stdout + proc_ok.stderr)
            self.assertIn(b"verification=minisign+ml-dsa-65\n", receipt_section(rcpt.read_bytes(), "component:desktop"))

    def test_pre_bridge_package_not_skipped_under_pq_mode(self):
        with ephemeral_keypair("pq pkg upgrade") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("pkgconv", sec, pub, pin)
            # First do a non-PQ fresh install of desktop (records verification=minisign).
            p1 = subprocess.run(
                [
                    str(installer), "--route", "deb", "--components", "desktop",
                    "--prefix", str(self.prefix), "--no-start", "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)
            pkg_rcpt = self.etc_root / "solstone" / "install.conf"
            self.assertIn(b"verification=minisign\n", pkg_rcpt.read_bytes())

            # Now run in PQ mode against the SAME version: must NOT skip without fetching & PQ-verifying .deb!
            trust_b, offer_b = _build_offer_for_server_root(www, lane="release", coordinate="2.0.0")
            tf = self.work / "pt.cbor"
            of = self.work / "po.cose"
            tf.write_bytes(trust_b)
            of.write_bytes(offer_b)
            verifier = _write_pq_verifier_double(self.work / "solstone-v", log_file=self.verifier_log)
            p2 = subprocess.run(
                [
                    str(installer), "--route", "deb", "--components", "desktop",
                    "--prefix", str(self.prefix), "--no-start",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of), "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            self.assertIn(
                "solstone/release/2.0.0/solstone-linux_2.0.37-1_amd64.deb",
                {c["path"] for c in self._read_verifier_calls() if "path" in c},
            )
            self.assertIn(b"verification=minisign+ml-dsa-65\n", pkg_rcpt.read_bytes())

    def test_early_self_detection_tree_package_and_state_dir(self):
        with ephemeral_keypair("pq selfdetect") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("selfdet", sec, pub, pin)
            trust_b, offer_b = _build_offer_for_server_root(www, lane="release", coordinate="2.0.0")

            # (a) PlatformPackage with installer_revision=24 and NO state.json activates PQ mode even on plain install.sh!
            pkg_rcpt = self.etc_root / "solstone" / "install.conf"
            pkg_rcpt.parent.mkdir(parents=True, exist_ok=True)
            pkg_rcpt.write_text(
                "[solstone]\nschema_version=1\nplatform_version=2.0.0\nlane=release\n"
                f"origin=http://127.0.0.1:1\narch=x86_64\nverification=minisign\ninstaller_revision=24\n"
                "[component:journal]\nrole=journal\nroute=deb\nphase=complete\nstatus=installed\n"
                "package_name=solstone-journal\npackage_version=2.0.6\npackage_arch=amd64\n"
                "service_policy=skip-service\nartifact_sha256=" + "a" * 64 + "\npayload_build_id=x\n",
                encoding="utf-8",
            )
            # Without solstone binary -> fails closed BEFORE parsing platform.json!
            saved_plat = (www / "solstone/release/2.0.0/platform.json").read_bytes()
            (www / "solstone/release/2.0.0/platform.json").write_bytes(b"{broken json")
            proc_fail = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_fail.returncode, 0)
            self.assertEqual(json.loads(proc_fail.stdout)["root_code"], "verifier-missing")

            # Add fake packaged solstone without trust.cbor/offer.cose -> fails closed with fetch-failed!
            _write_pq_verifier_double(self.fake_root / "usr/bin/solstone", log_file=self.verifier_log, tag="pkg-self")
            proc_no_pq = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_no_pq.returncode, 0)
            self.assertEqual(json.loads(proc_no_pq.stdout)["root_code"], "fetch-failed")

            # Publish trust.cbor and offer.cose + restore platform.json -> self-detected PQ succeeds!
            (www / "solstone/release/2.0.0/platform.json").write_bytes(saved_plat)
            ua = www / "solstone/update-auth/v1"
            (ua / "solstone-linux-tree/release").mkdir(parents=True)
            (ua / "trust.cbor").write_bytes(trust_b)
            (ua / "solstone-linux-tree/release/offer.cose").write_bytes(offer_b)
            proc_ok = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stdout + proc_ok.stderr)
            self.assertEqual(json.loads(proc_ok.stdout)["verification_layers"], "minisign+ml-dsa-65+digest")
            calls_ok = self._read_verifier_calls()
            self.assertTrue(any(c["tag"] == "pkg-self" for c in calls_ok))
            expected_data_dir = str((self.data_home / "solstone").resolve())
            trust_calls = [c for c in calls_ok if c.get("mode") == "verify-trust"]
            target_calls = [c for c in calls_ok if c.get("mode") is None]
            self.assertGreaterEqual(len(trust_calls), 1)
            self.assertGreaterEqual(len(target_calls), 1)
            for c in trust_calls + target_calls:
                self.assertEqual(c["state_dir"], expected_data_dir)
                self.assertFalse(c["state_dir"].endswith("/update-auth"))
            self.assertTrue((self.data_home / "solstone/update-auth/state.json").is_file())

            # (b) Existing production origin refuses loopback override on self-detection.
            pkg_rcpt.write_text(pkg_rcpt.read_text().replace("http://127.0.0.1:1", "https://updates.solstone.app"))
            proc_orig = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_orig.returncode, 0)
            self.assertEqual(json.loads(proc_orig.stdout)["root_code"], "origin-invalid")
            pkg_rcpt.unlink()
            (self.fake_root / "usr/bin/solstone").unlink()
            shutil.rmtree(self.data_home / "solstone/update-auth", ignore_errors=True)

            # (c) bootstrap_revision=5 in standalone receipt triggers PQ self-detection and fails closed without verifier.
            standalone = Path(os.environ["HOME"]) / ".local/solstone-journal"
            standalone.mkdir(parents=True)
            (standalone / "install-receipt").write_text("schema_version=1\nbootstrap_revision=5\norigin=http://127.0.0.1:1\n")
            (self.data_home / "solstone/install.conf").unlink()
            proc_sa = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_sa.returncode, 0)
            self.assertEqual(json.loads(proc_sa.stdout)["root_code"], "verifier-missing")
            shutil.rmtree(standalone)

            # (d) <data_dir>/update-auth/state.json triggers PQ self-detection even with no receipts.
            st_dir = self.data_home / "solstone/update-auth"
            st_dir.mkdir(parents=True)
            (st_dir / "state.json").write_text("{}")
            proc_st = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_st.returncode, 0)
            self.assertEqual(json.loads(proc_st.stdout)["root_code"], "verifier-missing")

    def test_bootstrap_takeover_verified_in_pq_mode(self):
        with ephemeral_keypair("pq takeover") as (sec, pub, pin):
            server, www, installer = self._build_server_and_installer("takeover", sec, pub, pin)
            standalone = Path(os.environ["HOME"]) / ".local/solstone-journal"
            vdir = standalone / "versions" / ("2.0.6-" + "a" * 12)
            (vdir / "bin").mkdir(parents=True)
            (vdir / ".release").write_text("version=2.0.6\n")
            (vdir / ".archive-sha256").write_text("a" * 64 + "\n")
            jbin = vdir / "bin" / "journal"
            jbin.write_text("#!/bin/sh\necho journal 2.0.6\n")
            jbin.chmod(0o755)
            (standalone / "current").symlink_to(f"versions/{vdir.name}")
            (standalone / "install-receipt").write_text(
                f"schema_version=1\njournal_version=2.0.6\nlane=release\norigin={server.origin}\n"
                "route=tree\nsignature_verification=verified\nrole=journal\nservice_policy=no-start\nsetup_status=complete\n"
            )
            trust_b, offer_b = _build_offer_for_server_root(
                www, lane="release", coordinate="2.0.0",
                corrupt_path="solstone-journal/release/2.0.6/solstone-journal-2.0.6-install.sh",
            )
            tf = self.work / "tt.cbor"
            of = self.work / "to.cose"
            tf.write_bytes(trust_b)
            of.write_bytes(offer_b)
            verifier = _write_pq_verifier_double(self.work / "solstone-v", log_file=self.verifier_log)
            proc = subprocess.run(
                [
                    str(installer), "--components", "journal", "--prefix", str(self.prefix),
                    "--no-start", "--no-path",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of), "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(json.loads(proc.stdout)["root_code"], "signature-invalid")

    def test_forward_only_recut_desktop_package_and_tmux_retirement(self):
        with ephemeral_keypair("pq forward only") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("fwd", sec, pub, pin, desktop_version="2.0.38", boot_rev=2)
            # Create schema-2 recuts 2.0.6-r1 and 2.0.6-r2 alongside base release.
            for rev in (1, 2):
                dst = www / "solstone/release" / f"2.0.6-r{rev}"
                shutil.copytree(www / "solstone/release/2.0.0", dst)
                obj = parse_json_strict((dst / "platform.json").read_bytes())
                obj.update(schema_version=2, version="2.0.6", catalogue_revision=rev, minimum_installer_revision=20)
                mp = dst / "platform.json"
                mp.write_bytes(canonical_json_bytes(obj))
                sign_fixture_file(mp, sec)

            # Install 2.0.6-r2 desktop on tree route
            p1 = subprocess.run(
                [str(installer), "--components", "desktop", "--version", "2.0.6-r2", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)

            # Lower recut revision 2.0.6-r1 refused with downgrade-refused!
            p_recut = subprocess.run(
                [str(installer), "--components", "desktop", "--upgrade", "--version", "2.0.6-r1", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(p_recut.returncode, 0)
            self.assertEqual(json.loads(p_recut.stdout)["root_code"], "downgrade-refused")

            # Lower desktop version (2.0.37 < 2.0.38) refused even when platform coordinate advances to 2.0.6-r3!
            _, www_older_desk, _ = self._build_server_and_installer(
                "fwd-older-desk", sec, pub, pin, version="2.0.0", desktop_version="2.0.37", boot_rev=2
            )
            rcpt = self.data_home / "solstone" / "install.conf"
            dst3 = www / "solstone/release/2.0.6-r3"
            shutil.copytree(www_older_desk / "solstone/release/2.0.0", dst3)
            obj3 = parse_json_strict((dst3 / "platform.json").read_bytes())
            obj3.update(schema_version=2, version="2.0.6", catalogue_revision=3, minimum_installer_revision=20)
            mp3 = dst3 / "platform.json"
            mp3.write_bytes(canonical_json_bytes(obj3))
            sign_fixture_file(mp3, sec)
            p_desk = subprocess.run(
                [str(installer), "--components", "desktop", "--upgrade", "--version", "2.0.6-r3", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(p_desk.returncode, 0)
            self.assertEqual(json.loads(p_desk.stdout)["root_code"], "downgrade-refused")

            # Add 2.0.6-r4 carrying 2.0.38 desktop for package downgrade and tmux retirement checks below.
            dst4 = www / "solstone/release/2.0.6-r4"
            shutil.copytree(www / "solstone/release/2.0.6-r2", dst4)
            obj4 = parse_json_strict((dst4 / "platform.json").read_bytes())
            obj4["catalogue_revision"] = 4
            mp4 = dst4 / "platform.json"
            mp4.write_bytes(canonical_json_bytes(obj4))
            sign_fixture_file(mp4, sec)

            # Package route desktop downgrade refused with downgrade-refused!
            rcpt.unlink()
            shutil.rmtree(self.prefix)
            pkg1 = subprocess.run(
                [str(installer), "--route", "deb", "--components", "desktop", "--version", "2.0.6-r2", "--prefix", str(self.prefix), "--no-start", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(pkg1.returncode, 0, pkg1.stdout + pkg1.stderr)
            (self.fake_db / "deb" / "solstone-linux").write_text("INSTALLED solstone-linux 2.0.99-1 amd64\n")
            pkg_rcpt = self.etc_root / "solstone" / "install.conf"
            pkg_rcpt.write_text(pkg_rcpt.read_text().replace("package_version=2.0.38", "package_version=2.0.99-1"))
            pkg_down = subprocess.run(
                [str(installer), "--route", "deb", "--components", "desktop", "--version", "2.0.6-r4", "--prefix", str(self.prefix), "--no-start", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(pkg_down.returncode, 0)
            self.assertEqual(json.loads(pkg_down.stdout)["root_code"], "downgrade-refused")

            # Retiring tmux (installed component:tmux, omitted from candidate 2.0.6-r4) is NOT refused as a downgrade!
            pkg_rcpt.unlink()
            (self.fake_db / "deb" / "solstone-linux").unlink()
            if self.prefix.exists():
                shutil.rmtree(self.prefix)
            p_base = subprocess.run(
                [str(installer), "--components", "desktop", "--version", "2.0.6-r2", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(p_base.returncode, 0, p_base.stdout + p_base.stderr)
            # Add a recorded retired component:tmux to the tree receipt.
            tmux_sec = (
                "[component:tmux]\nrole=tmux\nplatform_version=2.0.6-r2\nlane=release\n"
                f"origin=http://127.0.0.1:1\nroute=tree\nprefix={self.prefix}\narch=x86_64\n"
                "version=2.0.38\nstatus=installed\n"
            )
            rcpt.write_text(rcpt.read_text() + tmux_sec)
            p_retire = subprocess.run(
                [str(installer), "--components", "desktop", "--upgrade", "--version", "2.0.6-r4", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(p_retire.returncode, 0, p_retire.stdout + p_retire.stderr)

    def test_pq_mode_without_minisign_on_path_uses_builtin_verify_minisig(self):
        real_minisign = shutil.which("minisign")
        self.assertIsNotNone(real_minisign)
        with ephemeral_keypair("pq builtin minisig") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("builtin-ms", sec, pub, pin)
            trust_b, offer_b = _build_offer_for_server_root(www, lane="release", coordinate="2.0.0")
            tf = self.work / "bt.cbor"
            of = self.work / "bo.cose"
            tf.write_bytes(trust_b)
            of.write_bytes(offer_b)
            verifier = _write_pq_verifier_double(self.work / "solstone-ms", log_file=self.verifier_log, tag="builtin")

            # Construct a clean PATH containing required host tools EXCEPT minisign, and a curl guard
            # ensuring install.sh never fetches solstone.app/install-tools in PQ mode.
            no_ms_bin = self.work / "no-minisign-bin"
            no_ms_bin.mkdir()
            real_curl = shutil.which("curl")
            self.assertIsNotNone(real_curl)
            write_path_stub(
                no_ms_bin,
                "curl",
                'for a do case "$a" in *install-tools*) echo "forbidden install-tools fetch" >&2; exit 99 ;; esac; done\n'
                f'exec "{real_curl}" "$@"\n',
            )
            for tool in (
                "sh", "awk", "sed", "grep", "head", "tail", "cut", "tr", "wc", "od", "dd",
                "sha256sum", "tar", "gzip", "mkdir", "rm", "mv", "cp", "ln", "chmod",
                "readlink", "mktemp", "dirname", "basename", "cat", "uname", "id", "flock",
                "diff", "cmp", "sort", "ls", "python3", "ldd", "systemctl",
            ):
                if tool == "systemctl":
                    write_path_stub(no_ms_bin, "systemctl", "exit 97\n")
                    continue
                found = shutil.which(tool)
                if found:
                    (no_ms_bin / tool).symlink_to(found)
            self.assertFalse((no_ms_bin / "minisign").exists())

            env_no_ms = {
                **self.env,
                "PATH": str(no_ms_bin),
                "SOLSTONE_TEST_REAL_MINISIGN": real_minisign,
            }
            proc = subprocess.run(
                [
                    str(installer), "--components", "desktop",
                    "--prefix", str(self.prefix), "--no-start", "--no-path",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of),
                    "--json",
                ],
                env=env_no_ms,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            calls = self._read_verifier_calls()
            ms_calls = [c for c in calls if c.get("mode") == "verify-minisig"]
            self.assertGreaterEqual(len(ms_calls), 2)
            self.assertIn(pin.pubkey, {c["pubkey"] for c in ms_calls})
            self.assertEqual(json.loads(proc.stdout)["verification_layers"], "minisign+ml-dsa-65+digest")

            # Refusal twin: --verify-minisig returning 1 fails closed with signature-invalid.
            env_fail = {**env_no_ms, "SOLSTONE_TEST_BUILTIN_MINISIG_FAIL": "1"}
            proc_fail = subprocess.run(
                [
                    str(installer), "--components", "desktop",
                    "--prefix", str(self.work / "pfx-ms-fail"), "--no-start", "--no-path",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of),
                    "--json",
                ],
                env=env_fail,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_fail.returncode, 0)
            self.assertEqual(json.loads(proc_fail.stdout)["root_code"], "signature-invalid")

    def test_predeployed_rev24_with_prebridge_binary_not_stranded_while_hard_triggers_fail_closed(self):
        with ephemeral_keypair("pq predeploy") as (sec, pub, pin):
            server, www, installer = self._build_server_and_installer("predeploy", sec, pub, pin)
            pre_bin = self.prefix / "current" / "bin" / "solstone"
            pre_bin.parent.mkdir(parents=True, exist_ok=True)
            # Soft-only signal: bootstrap_revision=5 (no PQ receipt, no state.json).
            (self.prefix / "install-receipt").write_text(
                f"schema_version=1\nbootstrap_revision=5\norigin={server.origin}\nsignature_verification=verified\n",
                encoding="utf-8",
            )
            tree_rcpt = self.data_home / "solstone/install.conf"
            tree_rcpt.parent.mkdir(parents=True, exist_ok=True)
            tree_rcpt.write_text(
                "[solstone]\nschema_version=1\nplatform_version=1.9.9\nlane=release\n"
                f"origin={server.origin}\ninstaller_revision=24\nverification=minisign\n"
                f"[component:journal]\nroute=tree\nstatus=installed\nprefix={self.prefix}\n",
                encoding="utf-8",
            )
            # F17: broken/unreadable/crashing binary (exit 126) or unexpected exit 0 MUST fail closed
            # and NEVER degrade to pre-bridge behavior on a soft revision receipt!
            for label, body in (
                ("exit126", "#!/bin/sh\necho 'exec format error' >&2\nexit 126\n"),
                ("exit2-generic", "#!/bin/sh\necho 'unrecognized option' >&2\nexit 2\n"),
                ("exit0-empty", "#!/bin/sh\nexit 0\n"),
            ):
                pre_bin.write_text(body, encoding="utf-8")
                pre_bin.chmod(0o755)
                proc_broken = subprocess.run(
                    [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                    env=self.env, capture_output=True, text=True,
                )
                self.assertNotEqual(proc_broken.returncode, 0, label)
                self.assertEqual(json.loads(proc_broken.stdout)["root_code"], "verifier-missing", (label, proc_broken.stdout))

            # Authentic pre-bridge binary response (exact exit 64 + "unrecognized flag: --verify-target") -> NOT stranded!
            pre_script = "#!/bin/sh\necho 'unrecognized flag: --verify-target' >&2\nexit 64\n"
            pre_bin.write_text(pre_script, encoding="utf-8")
            pre_bin.chmod(0o755)
            proc_tree = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(proc_tree.returncode, 0, proc_tree.stdout + proc_tree.stderr)
            self.assertEqual(json.loads(proc_tree.stdout)["verification_layers"], "minisign+digest")

            # Same for pre-deployed rev-24 package receipt (/etc/solstone/install.conf) with old packaged binary.
            if tree_rcpt.exists():
                tree_rcpt.unlink()
            (self.prefix / "install-receipt").unlink()
            pre_bin.unlink()
            pkg_old = self.fake_root / "usr/bin/solstone"
            pkg_old.parent.mkdir(parents=True, exist_ok=True)
            pkg_old.write_text("#!/bin/sh\necho 'segfault' >&2\nexit 139\n", encoding="utf-8")
            pkg_old.chmod(0o755)
            pkg_rcpt = self.etc_root / "solstone" / "install.conf"
            pkg_rcpt.parent.mkdir(parents=True, exist_ok=True)
            pkg_rcpt.write_text(
                "[solstone]\nschema_version=1\nplatform_version=1.9.9\nlane=release\n"
                f"origin={server.origin}\narch=x86_64\ninstaller_revision=24\nverification=minisign\n"
                "[component:journal]\nrole=journal\nroute=deb\nphase=complete\nstatus=installed\n"
                "package_name=solstone-journal\npackage_version=1.9.9\npackage_arch=amd64\n"
                "service_policy=skip-service\nartifact_sha256=" + "a" * 64 + "\npayload_build_id=x\n",
                encoding="utf-8",
            )
            proc_pkg_broken = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.work / "pfx-pkg-broken"), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_pkg_broken.returncode, 0)
            self.assertEqual(json.loads(proc_pkg_broken.stdout)["root_code"], "verifier-missing", proc_pkg_broken.stdout)

            pkg_old.write_text(pre_script, encoding="utf-8")
            pkg_old.chmod(0o755)
            proc_pkg = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.work / "pfx-pkg-old"), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(proc_pkg.returncode, 0, proc_pkg.stdout + proc_pkg.stderr)
            self.assertEqual(json.loads(proc_pkg.stdout)["verification_layers"], "minisign+digest")

            # Hard trigger (verification=minisign+ml-dsa-65) with authentic pre-bridge binary MUST fail closed!
            pkg_rcpt.write_text(
                pkg_rcpt.read_text(encoding="utf-8").replace("verification=minisign", "verification=minisign+ml-dsa-65"),
                encoding="utf-8",
            )
            if tree_rcpt.exists():
                tree_rcpt.unlink()
            ua = www / "solstone/update-auth/v1"
            ua.mkdir(parents=True, exist_ok=True)
            (ua / "trust.cbor").write_text('{"valid": true, "policy_generation": 1}', encoding="utf-8")
            proc_hard_rcpt = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.work / "pfx-hard1"), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_hard_rcpt.returncode, 0)
            self.assertEqual(json.loads(proc_hard_rcpt.stdout)["root_code"], "signature-invalid", proc_hard_rcpt.stdout)
            pkg_rcpt.unlink()

            # Hard trigger (pq_verification=verified in install-receipt) with old binary MUST fail closed!
            (self.prefix / "install-receipt").write_text(
                f"schema_version=1\nbootstrap_revision=5\norigin={server.origin}\n"
                "signature_verification=verified\npq_verification=verified\n",
                encoding="utf-8",
            )
            proc_hard_ir = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_hard_ir.returncode, 0)
            self.assertEqual(json.loads(proc_hard_ir.stdout)["root_code"], "signature-invalid")
            (self.prefix / "install-receipt").unlink()

            # Hard trigger (update-auth/state.json) with old binary MUST fail closed!
            st_file = self.data_home / "solstone/update-auth/state.json"
            st_file.parent.mkdir(parents=True, exist_ok=True)
            st_file.write_text('{"policy_generation": 1}', encoding="utf-8")
            proc_hard_st = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.work / "pfx-hard2"), "--no-start", "--no-path", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_hard_st.returncode, 0)
            self.assertEqual(json.loads(proc_hard_st.stdout)["root_code"], "signature-invalid")

    def test_self_detected_trust_persists_before_missing_offer_and_owner_data_dir_contract(self):
        with ephemeral_keypair("pq trust-first") as (sec, pub, pin):
            server, www, installer = self._build_server_and_installer("trustfirst", sec, pub, pin)
            fresh_xdg = self.work / "fresh-xdg"  # Does NOT exist yet (first use, no state.json!)
            self.assertFalse(fresh_xdg.exists())
            env_fresh = {**self.env, "XDG_DATA_HOME": str(fresh_xdg), "SOLSTONE_DATA_DIR": str(self.work / "ignored-override")}
            standalone = Path(os.environ["HOME"]) / ".local/solstone-journal"
            standalone.mkdir(parents=True, exist_ok=True)
            (standalone / "install-receipt").write_text(
                f"schema_version=1\nbootstrap_revision=5\norigin={server.origin}\nsignature_verification=verified\n",
                encoding="utf-8",
            )
            _write_pq_verifier_double(standalone / "current/bin/solstone", log_file=self.verifier_log, tag="trust-first")

            # Publish valid gen-2 trust revoking leaf1, while offer.cose is MISSING (404).
            ua = www / "solstone/update-auth/v1"
            ua.mkdir(parents=True, exist_ok=True)
            (ua / "trust.cbor").write_text(
                '{"valid": true, "policy_generation": 2, "revoked_key": "leaf1"}',
                encoding="utf-8",
            )
            proc_missing_offer = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=env_fresh, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_missing_offer.returncode, 0)
            self.assertEqual(json.loads(proc_missing_offer.stdout)["root_code"], "fetch-failed")

            # Learned gen-2 revocation persisted in canonical <XDG_DATA_HOME>/solstone/update-auth/state.json!
            canon_state = fresh_xdg / "solstone/update-auth/state.json"
            self.assertTrue(canon_state.is_file(), "expected trust persisted before missing offer on first use")
            self.assertFalse((fresh_xdg / "solstone/update-auth/update-auth/state.json").exists())
            self.assertFalse((self.work / "ignored-override").exists())
            persisted = json.loads(canon_state.read_text(encoding="utf-8"))
            self.assertEqual(persisted["policy_generation"], 2)
            self.assertEqual(persisted["revoked_key"], "leaf1")

            # Replay of gen-1 trust is refused immediately by --verify-trust!
            (ua / "trust.cbor").write_text('{"valid": true, "policy_generation": 1}', encoding="utf-8")
            _, offer_b = _build_offer_for_server_root(www, lane="release", coordinate="2.0.0")
            offer_obj = json.loads(offer_b.decode("utf-8"))
            offer_obj["signer"] = "leaf1"
            (ua / "solstone-linux-tree/release").mkdir(parents=True, exist_ok=True)
            (ua / "solstone-linux-tree/release/offer.cose").write_text(json.dumps(offer_obj), encoding="utf-8")
            proc_rollback = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=env_fresh, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_rollback.returncode, 0)
            self.assertEqual(json.loads(proc_rollback.stdout)["root_code"], "signature-invalid")

            # Even with gen-2 trust restored, offer signed by revoked leaf1, stale sequence, or lower coordinate refuses!
            (ua / "trust.cbor").write_text(
                '{"valid": true, "policy_generation": 2, "revoked_key": "leaf1"}',
                encoding="utf-8",
            )
            proc_revoked = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=env_fresh, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_revoked.returncode, 0)
            self.assertEqual(json.loads(proc_revoked.stdout)["root_code"], "signature-invalid")

            # Seed stale-offer watermark and test non-revoked leaf2 fails on stale sequence & lower coordinate.
            offer_obj["signer"] = "leaf2"
            offer_obj["sequence"] = 2
            (ua / "solstone-linux-tree/release/offer.cose").write_text(json.dumps(offer_obj), encoding="utf-8")
            canon_state.write_text(json.dumps({"policy_generation": 2, "highest_offer_sequence": 5}), encoding="utf-8")
            proc_stale = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=env_fresh, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_stale.returncode, 0)
            self.assertEqual(json.loads(proc_stale.stdout)["root_code"], "signature-invalid")

            offer_obj["sequence"] = 6
            (ua / "solstone-linux-tree/release/offer.cose").write_text(json.dumps(offer_obj), encoding="utf-8")
            canon_state.write_text(json.dumps({"policy_generation": 2, "highest_offer_sequence": 5, "installed_coordinate": "2.1.0"}), encoding="utf-8")
            proc_lower = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=env_fresh, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_lower.returncode, 0)
            self.assertEqual(json.loads(proc_lower.stdout)["root_code"], "signature-invalid")

            # Relative XDG_DATA_HOME falls back to HOME/.local/share/solstone (Rust owner_data_dir parity).
            rel_cwd = self.work / "rel-cwd"
            rel_cwd.mkdir(parents=True, exist_ok=True)
            env_rel = {**self.env, "XDG_DATA_HOME": "relative/xdg"}
            home_state = Path(os.environ["HOME"]) / ".local/share/solstone/update-auth/state.json"
            if home_state.exists():
                home_state.unlink()
            proc_rel = subprocess.run(
                [str(installer), "--components", "desktop", "--prefix", str(self.prefix), "--no-start", "--no-path", "--json"],
                env=env_rel, cwd=str(rel_cwd), capture_output=True, text=True,
            )
            self.assertEqual(proc_rel.returncode, 0, proc_rel.stdout + proc_rel.stderr)
            self.assertTrue(home_state.is_file())
            self.assertFalse((rel_cwd / "relative/xdg/solstone/update-auth").exists())

    def test_pq_multicomponent_tampered_desktop_refuses_before_journal_activation(self):
        with ephemeral_keypair("pq preverify") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("preverify", sec, pub, pin)
            verifier = _write_pq_verifier_double(self.work / "solstone-v", log_file=self.verifier_log)
            conf = self.data_home / "solstone/install.conf"
            if conf.exists():
                conf.unlink()

            victim = "solstone/release/2.0.0/solstone-linux-2.0.37-linux-x86_64.tar.gz"
            bad_trust, bad_offer = _build_offer_for_server_root(www, lane="release", coordinate="2.0.0", corrupt_path=victim)
            tf = self.work / "pv-t.cbor"
            of = self.work / "pv-o.cose"
            tf.write_bytes(bad_trust)
            of.write_bytes(bad_offer)

            # (a) Fresh multi-component install: tampered desktop refuses BEFORE journal installs or writes receipts.
            pfx_fresh = self.work / "pfx-preverify-fresh"
            proc_fresh = subprocess.run(
                [
                    str(installer),
                    "--components", "journal,desktop",
                    "--prefix", str(pfx_fresh),
                    "--no-start", "--no-path",
                    "--pq-verifier", str(verifier),
                    "--pq-trust", str(tf),
                    "--pq-offer", str(of),
                    "--json",
                ],
                env=self.env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_fresh.returncode, 0, proc_fresh.stdout + proc_fresh.stderr)
            self.assertEqual(json.loads(proc_fresh.stdout)["root_code"], "signature-invalid", proc_fresh.stdout)
            self.assertFalse((pfx_fresh / "current").exists())
            self.assertFalse((pfx_fresh / "install-receipt").exists())
            self.assertFalse(conf.exists())

            # (b) Existing multi-component install (product-written receipts): when desktop needs fetch and is tampered,
            #     journal/desktop symlinks, install-receipt, and install.conf stay byte-identical.
            good_trust, good_offer = _build_offer_for_server_root(www, lane="release", coordinate="2.0.0")
            tf.write_bytes(good_trust)
            of.write_bytes(good_offer)
            pfx = self.work / "pfx-preverify"
            proc_seed = subprocess.run(
                [
                    str(installer),
                    "--components", "journal,desktop",
                    "--prefix", str(pfx),
                    "--no-start", "--no-path",
                    "--pq-verifier", str(verifier),
                    "--pq-trust", str(tf),
                    "--pq-offer", str(of),
                    "--json",
                ],
                env=self.env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_seed.returncode, 0, proc_seed.stdout + proc_seed.stderr)
            # Mark desktop unconverged (prior Ed-only verification) so upgrade must fetch & verify desktop archive.
            raw_conf = conf.read_text(encoding="utf-8")
            head, sep, tail = raw_conf.partition("[component:desktop]")
            self.assertTrue(sep, raw_conf)
            conf.write_text(head + sep + tail.replace("verification=minisign+ml-dsa-65", "verification=minisign", 1), encoding="utf-8")
            conf_before = conf.read_bytes()
            jrcpt = pfx / "install-receipt"
            jrcpt_before = jrcpt.read_bytes()
            jcur_before = os.readlink(pfx / "current")
            dcur_before = os.readlink(pfx / "opt/solstone/desktop/current")

            tf.write_bytes(bad_trust)
            of.write_bytes(bad_offer)
            proc = subprocess.run(
                [
                    str(installer),
                    "--components", "journal,desktop",
                    "--prefix", str(pfx),
                    "--upgrade", "--no-start", "--no-path",
                    "--pq-verifier", str(verifier),
                    "--pq-trust", str(tf),
                    "--pq-offer", str(of),
                    "--json",
                ],
                env=self.env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["root_code"], "signature-invalid", proc.stdout)
            self.assertEqual(os.readlink(pfx / "current"), jcur_before)
            self.assertEqual(os.readlink(pfx / "opt/solstone/desktop/current"), dcur_before)
            self.assertEqual(conf.read_bytes(), conf_before)
            self.assertEqual(jrcpt.read_bytes(), jrcpt_before)

    def test_pq_single_transaction_no_start_components_single_fetch_and_pending_partial_receipt(self):
        with ephemeral_keypair("pq single txn") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("singletxn", sec, pub, pin)
            verifier = _write_pq_verifier_double(self.work / "solstone-v", log_file=self.verifier_log)
            conf = self.data_home / "solstone/install.conf"
            if conf.exists():
                conf.unlink()
            self.verifier_log.write_text("", encoding="utf-8")

            good_trust, good_offer = _build_offer_for_server_root(www, lane="release", coordinate="2.0.0")
            tf = self.work / "st-t.cbor"
            of = self.work / "st-o.cose"
            tf.write_bytes(good_trust)
            of.write_bytes(good_offer)

            # Invalid --no-start-components fails closed.
            proc_bad = subprocess.run(
                [str(installer), "--components", "desktop", "--no-start-components", "bogus", "--json"],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            self.assertEqual(json.loads(proc_bad.stdout)["root_code"], "unknown-component")

            # Single-transaction mixed policy: journal Start (no --no-start), desktop NoStart (no_start=1).
            pfx = self.work / "pfx-singletxn"
            boot_log = self.work / "boot-args.log"
            env_boot = {**self.env, "SOLSTONE_BOOTSTRAP_ARGS_LOG": str(boot_log)}
            proc = subprocess.run(
                [
                    str(installer),
                    "--components", "journal,desktop",
                    "--prefix", str(pfx),
                    "--no-start-components", "desktop",
                    "--no-path",
                    "--pq-verifier", str(verifier),
                    "--pq-trust", str(tf),
                    "--pq-offer", str(of),
                    "--json",
                ],
                env=env_boot, capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            boot_args = boot_log.read_text(encoding="utf-8").splitlines()
            self.assertNotIn("--no-start", boot_args, boot_args)
            conf_txt = conf.read_text(encoding="utf-8")
            self.assertIn("platform_version=2.0.0\n", conf_txt)
            self.assertIn("phase=complete\n", conf_txt)
            _, _, desk_sec = conf_txt.partition("[component:desktop]")
            self.assertIn("no_start=1\n", desk_sec, conf_txt)
            # Desktop archive verified exactly ONCE (retained across preverify -> install, zero second read).
            vlog_lines = self.verifier_log.read_text(encoding="utf-8").splitlines()
            desk_verifies = [l for l in vlog_lines if "solstone-linux-2.0.37-linux-x86_64.tar.gz" in l]
            self.assertEqual(len(desk_verifies), 1, desk_verifies)

            # Partial-failure receipt honesty: if journal upgrades cleanly and desktop then fails
            # (valid dual-signed desktop downgrade 2.0.37 -> 2.0.36 at newer platform 2.0.1),
            # install.conf MUST record phase=pending with prior platform_version=2.0.0, NEVER phase=complete!
            # Also assert early bootstrap refusal (zero native mutation) restores install.conf byte-identical.
            conf_snap = conf.read_bytes()
            proc_early = subprocess.run(
                [
                    str(installer),
                    "--components", "journal,desktop",
                    "--prefix", str(pfx),
                    "--upgrade", "--no-start-components", "journal",
                    "--no-path",
                    "--pq-verifier", str(verifier),
                    "--pq-trust", str(tf),
                    "--pq-offer", str(of),
                    "--json",
                ],
                env={**env_boot, "SOLSTONE_BOOTSTRAP_FAIL_EARLY": "1"},
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc_early.returncode, 0)
            self.assertIn("--no-start", boot_log.read_text(encoding="utf-8").splitlines())
            self.assertEqual(conf.read_bytes(), conf_snap)
            # Partial-failure receipt honesty: if journal completes in a multi-component upgrade (2.0.0 -> 2.0.1)
            # and desktop then fails during component install (tampered comp_dest on unconverged desktop),
            # install.conf MUST record phase=pending with prior platform_version=2.0.0, NEVER phase=complete!
            _, www2, installer2 = self._build_server_and_installer("singletxn2", sec, pub, pin, version="2.0.1")
            t2, o2 = _build_offer_for_server_root(www2, lane="release", coordinate="2.0.1")
            tf2 = self.work / "st-t2.cbor"
            of2 = self.work / "st-o2.cose"
            tf2.write_bytes(t2)
            of2.write_bytes(o2)
            raw_c = conf.read_text(encoding="utf-8")
            hd, sp, tl = raw_c.partition("[component:desktop]")
            conf.write_text(hd + sp + tl.replace("verification=minisign+ml-dsa-65", "verification=minisign", 1), encoding="utf-8")
            d_dest = pfx / "opt/solstone/desktop" / os.readlink(pfx / "opt/solstone/desktop/current")
            (d_dest / "tampered-extra").write_text("bad\n", encoding="utf-8")
            proc_part = subprocess.run(
                [
                    str(installer2),
                    "--components", "journal,desktop",
                    "--prefix", str(pfx),
                    "--upgrade", "--no-start-components", "desktop",
                    "--no-path",
                    "--pq-verifier", str(verifier),
                    "--pq-trust", str(tf2),
                    "--pq-offer", str(of2),
                    "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertNotEqual(proc_part.returncode, 0, proc_part.stdout + proc_part.stderr)
            self.assertEqual(json.loads(proc_part.stdout)["root_code"], "digest-mismatch", proc_part.stdout)
            part_txt = conf.read_text(encoding="utf-8")
            hdr, _, _ = part_txt.partition("[component:")
            self.assertIn("phase=pending\n", hdr, hdr)
            self.assertIn("platform_version=2.0.0\n", hdr, hdr)
            self.assertNotIn("phase=complete\n", hdr, hdr)
            self.assertNotIn("platform_version=2.0.1\n", hdr, hdr)
            # Clean retry after removing tamper restores phase=complete at 2.0.1.
            (d_dest / "tampered-extra").unlink()
            proc_retry = subprocess.run(
                [
                    str(installer2),
                    "--components", "journal,desktop",
                    "--prefix", str(pfx),
                    "--upgrade", "--no-start-components", "desktop",
                    "--no-path",
                    "--pq-verifier", str(verifier),
                    "--pq-trust", str(tf2),
                    "--pq-offer", str(of2),
                    "--json",
                ],
                env=self.env, capture_output=True, text=True,
            )
            self.assertEqual(proc_retry.returncode, 0, proc_retry.stdout + proc_retry.stderr)
            retry_hdr, _, _ = conf.read_text(encoding="utf-8").partition("[component:")
            self.assertIn("phase=complete\n", retry_hdr, retry_hdr)
            self.assertIn("platform_version=2.0.1\n", retry_hdr, retry_hdr)

    def _write_pq_files(self, tag: str, www: Path, coordinate: str, *, lane: str = "release") -> tuple[Path, Path]:
        tb, ob = _build_offer_for_server_root(www, lane=lane, coordinate=coordinate)
        d = self.work / f"pq-{tag}"
        d.mkdir(parents=True, exist_ok=True)
        tf = d / "trust.cbor"
        of = d / "offer.cose"
        tf.write_bytes(tb)
        of.write_bytes(ob)
        return tf, of

    def test_single_copy_helper_tamper_ping_codes_and_direct_tampered_package(self):
        with ephemeral_keypair("pq pkg helper integrity") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("pkg-int", sec, pub, pin, version="2.0.50")
            verifier = _write_pq_verifier_double(self.work / "solstone", log_file=self.verifier_log)
            tf, of = self._write_pq_files("int", www, "2.0.50")
            # 1. Tampering EMBEDDED_PKG_HELPER_SHA256 fails closed inside run_pkg_helper (single-copy check)
            bad_inst = self.work / "bad-helper-install.sh"
            txt = installer.read_text(encoding="utf-8")
            import re as _re
            bad_txt, n = _re.subn(r'EMBEDDED_PKG_HELPER_SHA256="[0-9a-f]{64}"', 'EMBEDDED_PKG_HELPER_SHA256="' + ("0" * 64) + '"', txt)
            self.assertEqual(n, 1)
            bad_inst.write_text(bad_txt, encoding="utf-8")
            bad_inst.chmod(0o755)
            env = dict(self.env)
            env.pop("SOLSTONE_HELPER", None)
            stage_dir = self.work / "stage-int"
            env["SOLSTONE_STAGE_DIR"] = str(stage_dir)
            r_bad = subprocess.run(
                [
                    str(bad_inst), "--route", "deb", "--components", "desktop", "--no-start",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of), "--json",
                ],
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(r_bad.returncode, 0)
            j_bad = json.loads(r_bad.stdout.strip())
            self.assertEqual(j_bad["root_code"], "helper-missing")
            self.assertEqual(j_bad["mutation_state"], "none")

            # 2. PING errors (ERROR:package-locked, ERROR:test-flags-forbidden) surface verbatim with mutation_state:none
            for code in ("package-locked", "test-flags-forbidden"):
                stub = self.work / f"stub-{code}.sh"
                stub.write_text(f"#!/bin/sh\necho 'ERROR:{code}'\nexit 1\n", encoding="utf-8")
                stub.chmod(0o755)
                env_s = {**self.env, "SOLSTONE_HELPER": str(stub)}
                rs = subprocess.run(
                    [
                        str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                        "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of), "--json",
                    ],
                    env=env_s, capture_output=True, text=True,
                )
                self.assertNotEqual(rs.returncode, 0)
                js = json.loads(rs.stdout.strip())
                self.assertEqual(js["root_code"], code)
                self.assertEqual(js["mutation_state"], "none")

            # 3. Direct install.sh (no --confirm-package-command) with tampered .deb writes ZERO intended receipt
            deb_files = list((www / "solstone/release/2.0.50").glob("solstone-linux*.deb"))
            self.assertEqual(len(deb_files), 1)
            orig = deb_files[0].read_bytes()
            deb_files[0].write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
            try:
                rt = subprocess.run(
                    [
                        str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                        "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of), "--json",
                    ],
                    env=env, capture_output=True, text=True,
                )
                self.assertNotEqual(rt.returncode, 0)
                jt = json.loads(rt.stdout.strip())
                self.assertEqual(jt["root_code"], "signature-invalid")
                self.assertEqual(jt["mutation_state"], "none")
                self.assertFalse((self.etc_root / "solstone" / "install.conf").exists())
            finally:
                deb_files[0].write_bytes(orig)

            # 4. Valid direct install.sh stages through PLAN_PKG -> verify_pq_target -> APPLY_PKG and cleans stage
            rv = subprocess.run(
                [
                    str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of), "--json",
                ],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(rv.returncode, 0, rv.stdout + rv.stderr)
            jv = json.loads(rv.stdout.strip())
            self.assertEqual(jv["status"], "success")
            self.assertEqual(list(stage_dir.glob("pkg.*")), [])
            calls = [c for c in self._read_verifier_calls() if c.get("path", "").endswith(".deb")]
            self.assertTrue(any(c.get("coordinate") == "2.0.50" for c in calls), calls)

    def test_post_consent_revocation_recheck_and_zypper_plan_validation(self):
        import fcntl
        import pty
        import termios
        import time as _time

        with ephemeral_keypair("pq post consent and zypper") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("pkg-pc", sec, pub, pin, version="2.0.50")
            verifier = _write_pq_verifier_double(self.work / "solstone-pc", log_file=self.verifier_log)
            tf, of = self._write_pq_files("pc", www, "2.0.50")
            state_dir = self.data_home / "solstone"
            (state_dir / "update-auth").mkdir(parents=True, exist_ok=True)
            state_file = state_dir / "update-auth" / "state.json"
            state_file.write_text(json.dumps({"policy_generation": 1}), encoding="utf-8")
            stage_dir = self.work / "stage-pc"
            env = dict(self.env)
            env.pop("SOLSTONE_HELPER", None)
            env["SOLSTONE_STAGE_DIR"] = str(stage_dir)

            # Advance state.json to REVOKED while waiting at PTY consent prompt
            master_fd, slave_fd = pty.openpty()

            def _attach_ctty():
                os.setsid()
                fcntl.ioctl(0, termios.TIOCSCTTY, 0)

            proc = subprocess.Popen(
                [
                    str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                    "--confirm-package-command",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of),
                    "--pq-state-dir", str(state_dir), "--json",
                ],
                env=env,
                stdin=slave_fd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=_attach_ctty,
            )
            os.close(slave_fd)
            try:
                assert proc.stderr is not None
                # Wait until the consent prompt line prints on stderr (after pre-consent
                # verify_pq_target has succeeded and PLAN is displayed) so REVOKED hits
                # the post-consent verify_pq_target re-check deterministically.
                displayed_lines: list[bytes] = []
                while True:
                    ln = proc.stderr.readline()
                    if not ln:
                        break
                    displayed_lines.append(ln)
                    if b"yes" in ln and b"no" in ln:
                        break
                err_head = b"".join(displayed_lines)
                self.assertIn(f"{stage_dir}/pkg.".encode("utf-8"), err_head, err_head.decode("utf-8", "replace"))
                self.assertTrue(list(stage_dir.glob("pkg.*")), "expected staged package during consent wait")
                state_file.write_text("REVOKED\n", encoding="utf-8")
                os.write(master_fd, b"yes\n")
                out_b, err_tail = proc.communicate(timeout=15)
                err_b = err_head + err_tail
            finally:
                os.close(master_fd)
            self.assertNotEqual(proc.returncode, 0)
            j = json.loads(out_b.decode("utf-8").strip())
            self.assertEqual(j["root_code"], "signature-invalid")
            self.assertEqual(j["mutation_state"], "none")
            self.assertFalse((self.etc_root / "solstone" / "install.conf").exists())
            self.assertEqual(list(stage_dir.glob("pkg.*")), [], "staged slot must be cleaned on post-consent refusal")
            self.assertIn(f"{stage_dir}/pkg.", err_b.decode("utf-8"))

            # G8: Direct zypper PLAN validation (10-token install, 11-token reinstall --force, bad token rejected)
            state_file.write_text(json.dumps({"policy_generation": 1}), encoding="utf-8")
            zbin = self.work / "zypper-bin"
            zbin.mkdir()
            for entry in Path("/usr/bin").iterdir():
                if entry.name not in ("dnf", "rpm", "zypper", "sudo"):
                    try:
                        (zbin / entry.name).symlink_to(entry)
                    except OSError:
                        pass
            zlog = self.work / "zypper.log"
            zstate = self.work / "zypper.state"
            write_path_stub(zbin, "zypper", f'printf "%s\\n" "$*" >> "{zlog}"\n: > "{zstate}"\nexit 0\n')
            rpm_stub = (
                'for a do case "$a" in *-qp*|-qp) exec /usr/bin/rpm "$@";; esac; done\n'
                'case "$*" in *solstone-linux*) ;; *) exit 1 ;; esac\n'
                f'if [ -f "{zstate}" ]; then\n'
                '  case "$*" in\n'
                '    *NAME*) printf "solstone-linux\\t2.0.37-1\\tx86_64\\n" ;;\n'
                '    *) printf "2.0.37-1 x86_64\\n" ;;\n'
                '  esac\n'
                '  exit 0\n'
                'fi\n'
                'exit 1\n'
            )
            write_path_stub(zbin, "rpm", rpm_stub)
            zenv = {**env, "PATH": f"{zbin}:{self.bin_dir}", "SOLSTONE_TEST_REAL_PKG_PROBE": "1"}
            zenv.pop("SOLSTONE_FAKE_PKG_DB", None)
            # 10-token install
            rz1 = subprocess.run(
                [
                    str(installer), "--route", "rpm", "--components", "desktop", "--no-start",
                    "--confirm-package-command", "--yes",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of),
                    "--pq-state-dir", str(state_dir), "--json",
                ],
                env=zenv, capture_output=True, text=True,
            )
            self.assertEqual(rz1.returncode, 0, rz1.stdout + rz1.stderr)
            self.assertIn("zypper --non-interactive install --allow-unsigned-rpm --recommends", rz1.stderr)
            self.assertIn("--allow-unsigned-rpm --recommends", zlog.read_text(encoding="utf-8"))
            # 11-token reinstall (--force) when package is already in DB with pre-PQ receipt verification
            rcpt_p = self.etc_root / "solstone" / "install.conf"
            rcpt_p.write_text(rcpt_p.read_text().replace("verification=minisign+ml-dsa-65", "verification=minisign"), encoding="utf-8")
            zlog.unlink()
            rz2 = subprocess.run(
                [
                    str(installer), "--route", "rpm", "--components", "desktop", "--no-start",
                    "--confirm-package-command", "--yes",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of),
                    "--pq-state-dir", str(state_dir), "--json",
                ],
                env=zenv, capture_output=True, text=True,
            )
            self.assertEqual(rz2.returncode, 0, rz2.stdout + rz2.stderr)
            self.assertIn("zypper --non-interactive install --allow-unsigned-rpm --recommends --force", rz2.stderr)
            self.assertIn("--recommends --force", zlog.read_text(encoding="utf-8"))
            rcpt_p.unlink()
            bad_z = self.work / "bad-zypper-helper.sh"
            bad_z.write_text(
                "#!/bin/sh\n"
                "read -r line\n"
                "case \"$line\" in\n"
                "  PING*) echo PONG ;;\n"
                "  SWEEP_PKG_STAGE*|CLEAN_PKG_STAGE*) echo OK ;;\n"
                "  READ_ETC_RECEIPT*) ;;\n"
                "  QUERY_PKG*) echo ABSENT ;;\n"
                f"  PLAN_PKG*) d=\"{stage_dir}/pkg.bad\"; mkdir -p \"$d\"; src=$(echo \"$line\" | awk '{{print $3}}'); f=\"$d/$(basename \"$src\")\"; cp \"$src\" \"$f\"; echo \"PLAN rpm install $f zypper --non-interactive install --allow-unsigned-rpm --recommends --evil $f\" ;;\n"
                "  *) echo OK ;;\n"
                "esac\n",
                encoding="utf-8",
            )
            bad_z.chmod(0o755)
            rz_bad = subprocess.run(
                [
                    str(installer), "--route", "rpm", "--components", "desktop", "--no-start",
                    "--confirm-package-command", "--yes",
                    "--pq-verifier", str(verifier), "--pq-trust", str(tf), "--pq-offer", str(of),
                    "--pq-state-dir", str(state_dir), "--json",
                ],
                env={**env, "SOLSTONE_HELPER": str(bad_z)}, capture_output=True, text=True,
            )
            self.assertNotEqual(rz_bad.returncode, 0)
            jbz = json.loads(rz_bad.stdout.strip())
            self.assertEqual(jbz["root_code"], "plan-invalid")
            self.assertEqual(jbz["mutation_state"], "none")

    def test_g6_package_owned_bridge_detection_version_boundaries_and_anti_shadowing(self):
        with ephemeral_keypair("pq g6 self detection") as (sec, pub, pin):
            _, _, installer = self._build_server_and_installer("pkg-g6", sec, pub, pin, version="2.0.50")
            fake_root = self.work / "g6-root"
            (fake_root / "usr" / "bin").mkdir(parents=True)
            pkg_sol = _write_pq_verifier_double(fake_root / "usr" / "bin" / "solstone", log_file=self.verifier_log, tag="pkg-owned")
            shadow_dir = self.prefix / "current" / "bin"
            shadow_dir.mkdir(parents=True)
            shadow_sol = shadow_dir / "solstone"
            shadow_sol.write_text("#!/bin/sh\necho 'unrecognized flag: --verify-target' >&2\nexit 64\n", encoding="utf-8")
            shadow_sol.chmod(0o755)

            (self.fake_db / "deb").mkdir(parents=True, exist_ok=True)
            db_file = self.fake_db / "deb" / "solstone-journal"
            db_file.write_text("INSTALLED solstone-journal 2.0.50 amd64\n", encoding="utf-8")

            g6_env = {
                **self.env,
                "SOLSTONE_FAKE_ROOT": str(fake_root),
                "SOLSTONE_STAGE_DIR": str(self.work / "stage-g6"),
            }
            g6_env.pop("SOLSTONE_HELPER", None)

            # Unreceipted bridge-capable package-owned solstone activates PQ and refuses Ed-only origin (not shadowed!)
            r_ed = subprocess.run(
                [str(installer), "--route", "deb", "--components", "desktop", "--no-start", "--prefix", str(self.prefix), "--json"],
                env=g6_env, capture_output=True, text=True,
            )
            self.assertNotEqual(r_ed.returncode, 0)
            self.assertEqual(json.loads(r_ed.stdout.strip())["root_code"], "fetch-failed")

            # Pre-update 2.0.30-1 / 2.0.48-1 returning "Unsupported native solstone command." keep legacy path;
            # negative twins 2.0.49-1, 2.0.300-1, 1:2.0.30-1 fail closed with verifier-missing.
            pkg_sol.write_text("#!/bin/sh\necho 'Unsupported native solstone command.' >&2\nexit 64\n", encoding="utf-8")
            pkg_sol.chmod(0o755)
            for ver, should_allow in (
                ("2.0.30-1", True),
                ("2.0.48-1", True),
                ("2.0.49-1", False),
                ("2.0.300-1", False),
                ("1:2.0.30-1", False),
            ):
                db_file.write_text(f"INSTALLED solstone-journal {ver} amd64\n", encoding="utf-8")
                (self.etc_root / "solstone" / "install.conf").unlink(missing_ok=True)
                (self.fake_db / "deb" / "solstone-linux").unlink(missing_ok=True)
                rr = subprocess.run(
                    [str(installer), "--route", "deb", "--components", "desktop", "--no-start", "--prefix", str(self.prefix), "--json"],
                    env=g6_env, capture_output=True, text=True,
                )
                jr = json.loads(rr.stdout.strip())
                if should_allow:
                    self.assertEqual(rr.returncode, 0, (ver, jr, rr.stderr))
                else:
                    self.assertNotEqual(rr.returncode, 0, (ver, jr))
                    self.assertEqual(jr["root_code"], "verifier-missing", (ver, jr))

    def test_g4_g5_multicomponent_cli_desktop_pending_header_and_partial_retry(self):
        with ephemeral_keypair("pq g5 cli desktop") as (sec, pub, pin):
            s1_dir = self.work / "g5-v1"
            s2_dir = self.work / "g5-v2"
            s1_dir.mkdir()
            s2_dir.mkdir()
            s1, www1 = setup_test_release_server(
                s1_dir, sec, pin, version="2.0.50", native_version="2.0.50", desktop_version="2.0.37",
                native_build_marker="g5-v1", min_installer_revision=20, bootstrap_revision=5, bootstrap_journal_cli=True,
            )
            self.addCleanup(s1.stop)
            s2, www2 = setup_test_release_server(
                s2_dir, sec, pin, version="2.0.51", native_version="2.0.51", desktop_version="2.0.38",
                native_build_marker="g5-v2", min_installer_revision=20, bootstrap_revision=5, bootstrap_journal_cli=True,
            )
            self.addCleanup(s2.stop)
            inst1 = s1_dir / "install.sh"
            inst2 = s2_dir / "install.sh"
            build_installer(REPO_ROOT, inst1, platform_pub_path=pub, platform_key_id=pin.key_id, origin=s1.origin, native_test_pins=s1.native_pins)
            build_installer(REPO_ROOT, inst2, platform_pub_path=pub, platform_key_id=pin.key_id, origin=s2.origin, native_test_pins=s2.native_pins)
            g5_root = self.work / "g5-root"
            (g5_root / "usr" / "bin").mkdir(parents=True)
            verifier = _write_pq_verifier_double(g5_root / "usr" / "bin" / "solstone", log_file=self.verifier_log)
            tf1, of1 = self._write_pq_files("g5-1", www1, "2.0.50")
            tf2, of2 = self._write_pq_files("g5-2", www2, "2.0.51")
            stage_dir = self.work / "stage-g5"
            env = {**self.env, "SOLSTONE_STAGE_DIR": str(stage_dir), "SOLSTONE_FAKE_ROOT": str(g5_root)}
            env.pop("SOLSTONE_HELPER", None)
            # Install v1 cli + desktop
            r1 = subprocess.run(
                [str(inst1), "--route", "deb", "--components", "cli,desktop", "--no-start",
                 "--pq-verifier", str(verifier), "--pq-trust", str(tf1), "--pq-offer", str(of1), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            rcpt = self.etc_root / "solstone" / "install.conf"
            self.assertIn("platform_version=2.0.50\n", rcpt.read_text())
            self.assertIn("phase=complete\n", rcpt.read_text())

            # Simulate cli lagging an older journal artifact digest so cli -> journal mapping is exercised
            cli_sec = receipt_section(rcpt.read_bytes(), "component:cli").decode("utf-8")
            old_cli_sha = next(ln.split("=", 1)[1] for ln in cli_sec.splitlines() if ln.startswith("artifact_sha256="))
            rcpt.write_text(rcpt.read_text().replace(f"artifact_sha256={old_cli_sha}", "artifact_sha256=" + ("0" * 64), 1), encoding="utf-8")

            # Partial upgrade of desktop only (cli lags v2) -> header stays pending at 2.0.50!
            r_part = subprocess.run(
                [str(inst2), "--route", "deb", "--components", "desktop", "--no-start",
                 "--pq-verifier", str(verifier), "--pq-trust", str(tf2), "--pq-offer", str(of2), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r_part.returncode, 0, r_part.stdout + r_part.stderr)
            hdr_part = rcpt.read_text().partition("[component:")[0]
            self.assertIn("platform_version=2.0.50\n", hdr_part)
            self.assertIn("phase=pending\n", hdr_part)
            self.assertIn("intended_platform_version=2.0.51\n", hdr_part)

            # Re-running desktop only (all_pkg_selected_unchanged) MUST still keep header pending while cli lags!
            r_unch = subprocess.run(
                [str(inst2), "--route", "deb", "--components", "desktop", "--no-start",
                 "--pq-verifier", str(verifier), "--pq-trust", str(tf2), "--pq-offer", str(of2), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r_unch.returncode, 0, r_unch.stdout + r_unch.stderr)
            hdr_unch = rcpt.read_text().partition("[component:")[0]
            self.assertIn("platform_version=2.0.50\n", hdr_unch)
            self.assertIn("phase=pending\n", hdr_unch)

            # Upgrading cli completes all recorded components -> header advances to 2.0.51 + phase=complete!
            r_fin = subprocess.run(
                [str(inst2), "--route", "deb", "--components", "cli,desktop", "--no-start",
                 "--pq-verifier", str(verifier), "--pq-trust", str(tf2), "--pq-offer", str(of2), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r_fin.returncode, 0, r_fin.stdout + r_fin.stderr)
            hdr_fin = rcpt.read_text().partition("[component:")[0]
            self.assertIn("platform_version=2.0.51\n", hdr_fin)
            self.assertIn("phase=complete\n", hdr_fin)
            self.assertNotIn("intended_platform_version=", hdr_fin)

    def test_explicit_pq_args_bind_installed_verifier_and_durable_owner_state(self):
        with ephemeral_keypair("pq explicit bind") as (sec, pub, pin):
            _, www, installer = self._build_server_and_installer("pkg-bind", sec, pub, pin, version="2.0.50")
            fake_root = self.work / "bind-root"
            (fake_root / "usr" / "bin").mkdir(parents=True)
            _write_pq_verifier_double(fake_root / "usr" / "bin" / "solstone", log_file=self.verifier_log, tag="pkg-wrap")
            core_sol = _write_pq_verifier_double(
                fake_root / "usr" / "bin" / "solstone-core-sol", log_file=self.verifier_log, tag="pkg-elf",
            )
            spoof = _write_pq_verifier_double(self.work / "spoof-solstone", log_file=self.verifier_log, tag="spoof")
            (self.fake_db / "deb").mkdir(parents=True, exist_ok=True)
            (self.fake_db / "deb" / "solstone-journal").write_text("INSTALLED solstone-journal 2.0.50 amd64\n", encoding="utf-8")

            owner_state = self.data_home / "solstone"
            alt_state = self.work / "alt-empty-state"
            alt_state.mkdir(parents=True)
            base_trust_b, offer_g1_b = _build_offer_for_server_root(www, lane="release", coordinate="2.0.50")
            trust_g1_obj = json.loads(base_trust_b.decode("utf-8"))
            trust_g1_obj["policy_generation"] = 1
            trust_g1_b = json.dumps(trust_g1_obj).encode("utf-8")
            trust_g2_b = json.dumps({**trust_g1_obj, "policy_generation": 2}).encode("utf-8")
            trust_g3_b = json.dumps({**trust_g1_obj, "policy_generation": 3}).encode("utf-8")
            bad_offer_b = _build_offer_for_server_root(
                www, lane="release", coordinate="2.0.50",
                corrupt_path="solstone/release/2.0.50/solstone-linux_2.0.37-1_amd64.deb",
            )[1]
            t1, o1 = self.work / "bind-t1.cbor", self.work / "bind-o1.cose"
            t2, t3, o_bad = self.work / "bind-t2.cbor", self.work / "bind-t3.cbor", self.work / "bind-obad.cose"
            missing_offer = self.work / "bind-missing-offer.cose"
            t1.write_bytes(trust_g1_b)
            o1.write_bytes(offer_g1_b)
            t2.write_bytes(trust_g2_b)
            t3.write_bytes(trust_g3_b)
            o_bad.write_bytes(bad_offer_b)

            env = {
                **self.env,
                "SOLSTONE_FAKE_ROOT": str(fake_root),
                "SOLSTONE_STAGE_DIR": str(self.work / "stage-bind"),
            }
            env.pop("SOLSTONE_HELPER", None)

            # 1. Spoofed --pq-verifier (including root-owned /usr/bin/true) is refused on installed package host.
            for bad_v in (str(spoof), "/usr/bin/true"):
                r_bad = subprocess.run(
                    [str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                     "--pq-verifier", bad_v, "--pq-trust", str(t1), "--pq-offer", str(o1), "--json"],
                    env=env, capture_output=True, text=True,
                )
                self.assertNotEqual(r_bad.returncode, 0, bad_v)
                self.assertEqual(json.loads(r_bad.stdout)["root_code"], "verifier-missing", (bad_v, r_bad.stdout))

            # 2. Alternate --pq-state-dir diverging from owner data dir is refused (before trust commit).
            r_alt = subprocess.run(
                [str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                 "--pq-verifier", str(core_sol), "--pq-trust", str(t1), "--pq-offer", str(o1),
                 "--pq-state-dir", str(alt_state), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(r_alt.returncode, 0)
            self.assertEqual(json.loads(r_alt.stdout)["root_code"], "signature-invalid", r_alt.stdout)
            self.assertFalse((owner_state / "update-auth" / "state.json").exists())

            # 3a. Missing --pq-offer on explicit path (omitting --pq-state-dir) STILL commits supplied trust gen 2
            # durably BEFORE offer staging refuses, with zero package mutation.
            self.assertFalse(missing_offer.exists())
            r_miss = subprocess.run(
                [str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                 "--pq-verifier", str(core_sol), "--pq-trust", str(t2), "--pq-offer", str(missing_offer), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(r_miss.returncode, 0)
            self.assertEqual(json.loads(r_miss.stdout)["root_code"], "signature-invalid", r_miss.stdout)
            self.assertFalse((self.fake_db / "deb" / "solstone-linux").exists())
            persisted_g2 = json.loads((owner_state / "update-auth" / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted_g2["policy_generation"], 2)

            # 3b. Replay of older gen-1 trust is refused after the missing-offer trust commit.
            for extra in ([], ["--pq-state-dir", str(owner_state)]):
                r_old1 = subprocess.run(
                    [str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                     "--pq-verifier", str(core_sol), "--pq-trust", str(t1), "--pq-offer", str(o1), *extra, "--json"],
                    env=env, capture_output=True, text=True,
                )
                self.assertNotEqual(r_old1.returncode, 0)
                self.assertEqual(json.loads(r_old1.stdout)["root_code"], "signature-invalid", r_old1.stdout)

            # 3c. Corrupt offer with explicit --pq-state-dir commits trust gen 3 durably before bad offer refusal.
            r_g3 = subprocess.run(
                [str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                 "--pq-verifier", str(core_sol), "--pq-trust", str(t3), "--pq-offer", str(o_bad),
                 "--pq-state-dir", str(owner_state), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(r_g3.returncode, 0)
            self.assertEqual(json.loads(r_g3.stdout)["root_code"], "signature-invalid", r_g3.stdout)
            persisted_g3 = json.loads((owner_state / "update-auth" / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted_g3["policy_generation"], 3)

            # 4. Replay of older gen-2 trust is refused both with and without --pq-state-dir.
            for extra in ([], ["--pq-state-dir", str(owner_state)]):
                r_old = subprocess.run(
                    [str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                     "--pq-verifier", str(core_sol), "--pq-trust", str(t2), "--pq-offer", str(o1), *extra, "--json"],
                    env=env, capture_output=True, text=True,
                )
                self.assertNotEqual(r_old.returncode, 0)
                self.assertEqual(json.loads(r_old.stdout)["root_code"], "signature-invalid", r_old.stdout)

            # 5. Valid canonical package-owned solstone-core-sol + matching owner state + gen-3 trust succeeds.
            _, o2_b = _build_offer_for_server_root(www, lane="release", coordinate="2.0.50")
            o2 = self.work / "bind-o2.cose"
            o2.write_bytes(o2_b)
            r_ok = subprocess.run(
                [str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                 "--pq-verifier", str(core_sol), "--pq-trust", str(t3), "--pq-offer", str(o2),
                 "--pq-state-dir", str(owner_state), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)

            # 6. PlatformMixed (tree journal prefix recorded, no package solstone-journal): binds to recorded tree prefix.
            (self.fake_db / "deb" / "solstone-journal").unlink()
            (self.fake_db / "deb" / "solstone-linux").unlink(missing_ok=True)
            (self.etc_root / "solstone" / "install.conf").unlink(missing_ok=True)
            tree_pfx = self.work / "mixed-tree-pfx"
            tree_bin_dir = tree_pfx / "versions" / "2.0.50-abc123" / "bin"
            tree_bin_dir.mkdir(parents=True)
            tree_core = _write_pq_verifier_double(tree_bin_dir / "solstone-core-sol", log_file=self.verifier_log, tag="tree-elf")
            (tree_pfx / "current").symlink_to("versions/2.0.50-abc123")
            (owner_state / "install.conf").write_text(
                f"[solstone]\nroute=tree\nphase=complete\nprefix={tree_pfx}\nverification=minisign+ml-dsa-65\n"
                f"[component:journal]\nrole=journal\nroute=tree\nstatus=installed\nprefix={tree_pfx}\n",
                encoding="utf-8",
            )
            r_mix_bad = subprocess.run(
                [str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                 "--pq-verifier", str(spoof), "--pq-trust", str(t3), "--pq-offer", str(o2),
                 "--pq-state-dir", str(owner_state), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(r_mix_bad.returncode, 0)
            self.assertEqual(json.loads(r_mix_bad.stdout)["root_code"], "verifier-missing", r_mix_bad.stdout)
            r_mix_ok = subprocess.run(
                [str(installer), "--route", "deb", "--components", "desktop", "--no-start",
                 "--pq-verifier", str(tree_core), "--pq-trust", str(t3), "--pq-offer", str(o2),
                 "--pq-state-dir", str(owner_state), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r_mix_ok.returncode, 0, r_mix_ok.stdout + r_mix_ok.stderr)

    def _make_standalone_tree(
        self,
        sa_root: Path,
        *,
        version: str = "2.0.102",
        digest_char: str = "a",
        lane: str = "release",
        origin: str = "https://updates.solstone.app",
        role: str = "journal",
        service_policy: str = "no-start",
        setup_status: str = "complete",
        sig_verif: str = "verified",
        tag: str = "sa-core",
        log_file: Path | None = None,
        with_wrapper: bool = True,
    ) -> tuple[Path, Path, Path]:
        digest = digest_char * 64
        vdir = sa_root / "versions" / f"{version}-{digest[:12]}"
        bdir = vdir / "bin"
        bdir.mkdir(parents=True, exist_ok=True)
        (vdir / ".release").write_text(
            f"product=solstone-journal\nversion={version}\nmin_bootstrap_revision=5\n",
            encoding="utf-8",
        )
        (vdir / ".archive-sha256").write_text(f"{digest}\n", encoding="utf-8")
        v_log = log_file if log_file is not None else self.verifier_log
        core = _write_pq_verifier_double(bdir / "solstone-core-sol", log_file=v_log, tag=tag)
        wrap = bdir / "solstone"
        if with_wrapper:
            wrap.write_text(
                '#!/bin/sh\nd=$(cd -P -- "$(dirname -- "$0")" && pwd)\nexec "$d/solstone-core-sol" "$@"\n',
                encoding="utf-8",
            )
            wrap.chmod(0o755)
        cur = sa_root / "current"
        if cur.is_symlink() or cur.exists():
            if cur.is_dir() and not cur.is_symlink():
                shutil.rmtree(cur)
            else:
                cur.unlink()
        cur.symlink_to(f"versions/{vdir.name}")
        (sa_root / "install-receipt").write_text(
            f"schema_version=1\njournal_version={version}\nlane={lane}\norigin={origin}\n"
            f"route=tree\nsignature_verification={sig_verif}\npq_verification=verified\n"
            f"bootstrap_revision=5\nrole={role}\nservice_policy={service_policy}\n"
            f"setup_status={setup_status}\n",
            encoding="utf-8",
        )
        return vdir, wrap, core

    def test_production_mode_standalone_takeover_and_tree_binding(self):
        prod_installer = self.work / "prod-install.sh"
        build_installer(REPO_ROOT, prod_installer, is_production=True)
        prod_installer.chmod(0o755)

        t1 = self.work / "prod-t1.cbor"
        t2 = self.work / "prod-t2.cbor"
        t3 = self.work / "prod-t3.cbor"
        t1.write_text(json.dumps({"valid": True, "policy_generation": 1}), encoding="utf-8")
        t2.write_text(json.dumps({"valid": True, "policy_generation": 2}), encoding="utf-8")
        t3.write_text(json.dumps({"valid": True, "policy_generation": 3}), encoding="utf-8")
        missing_offer = self.work / "prod-missing.cose"
        base_path = os.environ["PATH"]

        def run_prod(home_dir: Path, xdg_dir: Path, extra_args: list[str], *, path_env: str = base_path):
            env = {"HOME": str(home_dir), "XDG_DATA_HOME": str(xdg_dir), "PATH": path_env}
            return subprocess.run(
                [str(prod_installer), "--upgrade", "--json", "--no-path", "--confirm-package-command", *extra_args],
                env=env, capture_output=True, text=True,
            )

        def log_lines(log_p: Path) -> list[dict]:
            if not log_p.exists():
                return []
            return [json.loads(line) for line in log_p.read_text(encoding="utf-8").splitlines() if line.strip()]

        # 1. Standalone-only bridge (role=journal): diverging --pq-state-dir refuses before
        # creating owner_data_dir or invoking verifier; valid core & wrapper binaries both
        # pass ownership binding and commit trust durably before missing --pq-offer refuses.
        h1 = self.work / "h-sa-journal"
        x1 = self.work / "x-sa-journal"
        log1 = self.work / "log-sa-journal.jsonl"
        sa1 = h1 / ".local" / "solstone-journal"
        _, wrap1, core1 = self._make_standalone_tree(sa1, log_file=log1, tag="sa-j")
        alt_state = self.work / "alt-state-prod"
        alt_state.mkdir(parents=True)
        owner_state1 = x1 / "solstone"

        r_div = run_prod(h1, x1, [
            "--lane", "release", "--components", "journal", "--version", "2.0.103", "--no-start",
            "--pq-verifier", str(core1), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
            "--pq-state-dir", str(alt_state),
        ])
        self.assertNotEqual(r_div.returncode, 0)
        self.assertEqual(json.loads(r_div.stdout)["root_code"], "signature-invalid", r_div.stdout)
        self.assertFalse(owner_state1.exists(), "owner_data_dir must remain absent on diverging --pq-state-dir")
        self.assertEqual(log_lines(log1), [])

        # Trailing-slash symlink --pq-state-dir refused with 0 invocations.
        sym_state = self.work / "sym-state-prod"
        sym_state.symlink_to(alt_state)
        r_sym_sd = run_prod(h1, x1, [
            "--lane", "release", "--components", "journal", "--version", "2.0.103", "--no-start",
            "--pq-verifier", str(core1), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
            "--pq-state-dir", f"{sym_state}/",
        ])
        self.assertNotEqual(r_sym_sd.returncode, 0)
        self.assertEqual(json.loads(r_sym_sd.stdout)["root_code"], "signature-invalid", r_sym_sd.stdout)
        self.assertEqual(log_lines(log1), [])

        # Offline TEST_SEAM=0 witness (omitted --pq-state-dir): commits gen-2 trust before missing offer.
        r_core = run_prod(h1, x1, [
            "--lane", "release", "--components", "journal", "--version", "2.0.103", "--no-start",
            "--pq-verifier", str(core1), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
        ])
        self.assertNotEqual(r_core.returncode, 0)
        self.assertEqual(json.loads(r_core.stdout)["root_code"], "signature-invalid", r_core.stdout)
        entries = log_lines(log1)
        self.assertEqual(len(entries), 1, entries)
        self.assertEqual(entries[0]["mode"], "verify-trust")
        self.assertEqual(entries[0]["argv0"], str(core1.resolve()))
        self.assertEqual(entries[0]["policy_generation"], 2)
        st1 = json.loads((owner_state1 / "update-auth" / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(st1["policy_generation"], 2)

        # Replay of gen-1 trust refused after durable gen-2 commit (both with and without --pq-state-dir).
        for extra in ([], ["--pq-state-dir", str(owner_state1)]):
            r_rep = run_prod(h1, x1, [
                "--lane", "release", "--components", "journal", "--version", "2.0.103", "--no-start",
                "--pq-verifier", str(core1), "--pq-trust", str(t1), "--pq-offer", str(missing_offer), *extra,
            ])
            self.assertNotEqual(r_rep.returncode, 0)
            self.assertEqual(json.loads(r_rep.stdout)["root_code"], "signature-invalid", r_rep.stdout)

        # Valid wrapper current/bin/solstone with regular sibling solstone-core-sol succeeds binding.
        r_wrap = run_prod(h1, x1, [
            "--lane", "release", "--components", "journal", "--version", "2.0.103", "--no-start",
            "--pq-verifier", str(sa1 / "current" / "bin" / "solstone"),
            "--pq-trust", str(t3), "--pq-offer", str(missing_offer),
            "--pq-state-dir", str(owner_state1),
        ])
        self.assertNotEqual(r_wrap.returncode, 0)
        self.assertEqual(json.loads(r_wrap.stdout)["root_code"], "signature-invalid", r_wrap.stdout)
        st1_after = json.loads((owner_state1 / "update-auth" / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(st1_after["policy_generation"], 3)

        # Dotfile symlinks inside cache/, staging/, and staged/ refused before --verify-trust.
        for subname in ("cache", "staging", "staged"):
            subdir = owner_state1 / "update-auth" / subname
            subdir.mkdir(parents=True, exist_ok=True)
            dotlink = subdir / ".evil"
            dotlink.symlink_to(t3)
            before_n = len(log_lines(log1))
            r_dot = run_prod(h1, x1, [
                "--lane", "release", "--components", "journal", "--version", "2.0.103", "--no-start",
                "--pq-verifier", str(core1), "--pq-trust", str(t3), "--pq-offer", str(missing_offer),
            ])
            dotlink.unlink()
            self.assertNotEqual(r_dot.returncode, 0, subname)
            self.assertEqual(json.loads(r_dot.stdout)["root_code"], "signature-invalid", (subname, r_dot.stdout))
            self.assertEqual(len(log_lines(log1)), before_n, subname)

        # Explicit --route deb|rpm|package refuses standalone-only verifier under TEST_SEAM=0.
        for pkg_route in ("deb", "rpm", "package"):
            before_n = len(log_lines(log1))
            r_rt = run_prod(h1, x1, [
                "--route", pkg_route, "--lane", "release", "--components", "journal", "--version", "2.0.103",
                "--no-start", "--pq-verifier", str(core1), "--pq-trust", str(t3), "--pq-offer", str(missing_offer),
            ])
            self.assertNotEqual(r_rt.returncode, 0, pkg_route)
            rc_code = json.loads(r_rt.stdout)["root_code"]
            self.assertIn(rc_code, ("verifier-missing", "missing-package-tool"), (pkg_route, r_rt.stdout))
            self.assertEqual(len(log_lines(log1)), before_n, pkg_route)

        # 2. Standalone-only bridge (role=cli) succeeds binding under TEST_SEAM=0.
        h_cli = self.work / "h-sa-cli"
        x_cli = self.work / "x-sa-cli"
        log_cli = self.work / "log-sa-cli.jsonl"
        _, _, core_cli = self._make_standalone_tree(
            h_cli / ".local" / "solstone-journal",
            role="cli", service_policy="none", setup_status="not-applicable",
            log_file=log_cli, tag="sa-cli",
        )
        r_cli = run_prod(h_cli, x_cli, [
            "--lane", "release", "--components", "cli", "--version", "2.0.103",
            "--pq-verifier", str(core_cli), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
        ])
        self.assertEqual(json.loads(r_cli.stdout)["root_code"], "signature-invalid", r_cli.stdout)
        self.assertEqual(len(log_lines(log_cli)), 1)

        # 3. Desktop-only tree install.conf + standalone bridge succeeds binding under TEST_SEAM=0.
        h_dt = self.work / "h-dt-only"
        x_dt = self.work / "x-dt-only"
        log_dt = self.work / "log-dt-only.jsonl"
        _, _, core_dt = self._make_standalone_tree(
            h_dt / ".local" / "solstone-journal", log_file=log_dt, tag="sa-dt",
        )
        (x_dt / "solstone").mkdir(parents=True)
        (x_dt / "solstone" / "install.conf").write_text(
            f"[solstone]\nschema_version=1\nroute=tree\nphase=complete\nprefix={h_dt / '.local'}\n"
            f"origin=https://updates.solstone.app\nlane=release\nverification=minisign+ml-dsa-65\n"
            f"[component:desktop]\nrole=desktop\nroute=tree\nstatus=installed\nprefix={h_dt / '.local'}\n"
            f"version=2.0.102\n",
            encoding="utf-8",
        )
        r_dt = run_prod(h_dt, x_dt, [
            "--lane", "release", "--components", "journal", "--version", "2.0.103", "--no-start",
            "--pq-verifier", str(core_dt), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
        ])
        self.assertEqual(json.loads(r_dt.stdout)["root_code"], "signature-invalid", r_dt.stdout)
        self.assertEqual(len(log_lines(log_dt)), 1)

        # 4. Post-takeover recorded tree prefix: active v2 accepted, older retained v1 refused,
        # stray standalone refused when recorded prefix points elsewhere.
        h_post = self.work / "h-post"
        x_post = self.work / "x-post"
        log_post = self.work / "log-post.jsonl"
        sa_post = h_post / ".local" / "solstone-journal"
        _, _, core_old = self._make_standalone_tree(
            sa_post, version="2.0.102", digest_char="a", log_file=log_post, tag="old",
        )
        _, _, core_new = self._make_standalone_tree(
            sa_post, version="2.0.103", digest_char="b", log_file=log_post, tag="new",
        )
        (x_post / "solstone").mkdir(parents=True)
        ic_post = x_post / "solstone" / "install.conf"
        ic_post.write_text(
            f"[solstone]\nschema_version=1\nroute=tree\nphase=complete\nprefix={h_post / '.local'}\n"
            f"origin=https://updates.solstone.app\nlane=release\nverification=minisign+ml-dsa-65\n"
            f"[component:journal]\nrole=journal\nroute=tree\nstatus=installed\nlane=release\n"
            f"prefix={sa_post}\nversion=2.0.103\n",
            encoding="utf-8",
        )
        r_stale = run_prod(h_post, x_post, [
            "--lane", "release", "--components", "journal", "--version", "2.0.104", "--no-start",
            "--pq-verifier", str(core_old), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
        ])
        self.assertEqual(json.loads(r_stale.stdout)["root_code"], "verifier-missing", r_stale.stdout)
        self.assertEqual(log_lines(log_post), [])

        r_lane_rec = run_prod(h_post, x_post, [
            "--lane", "dev", "--components", "journal", "--version", "2.0.104", "--no-start",
            "--pq-verifier", str(core_new), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
        ])
        self.assertEqual(json.loads(r_lane_rec.stdout)["root_code"], "lane-mismatch", r_lane_rec.stdout)
        self.assertEqual(log_lines(log_post), [])

        r_active = run_prod(h_post, x_post, [
            "--lane", "release", "--components", "journal", "--version", "2.0.104", "--no-start",
            "--pq-verifier", str(core_new), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
        ])
        self.assertEqual(json.loads(r_active.stdout)["root_code"], "signature-invalid", r_active.stdout)
        self.assertEqual(len(log_lines(log_post)), 1)

        # Recorded prefix elsewhere wins over stray standalone tree.
        other_pfx = self.work / "other-recorded-pfx"
        self._make_standalone_tree(other_pfx, version="2.0.103", digest_char="c", log_file=log_post, tag="other")
        ic_post.write_text(
            f"[solstone]\nroute=tree\nphase=complete\nprefix={other_pfx}\nverification=minisign+ml-dsa-65\n"
            f"[component:journal]\nrole=journal\nroute=tree\nstatus=installed\nprefix={other_pfx}\n",
            encoding="utf-8",
        )
        before_n = len(log_lines(log_post))
        r_shadow = run_prod(h_post, x_post, [
            "--lane", "release", "--components", "journal", "--version", "2.0.104", "--no-start",
            "--pq-verifier", str(core_new), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
        ])
        self.assertEqual(json.loads(r_shadow.stdout)["root_code"], "verifier-missing", r_shadow.stdout)
        self.assertEqual(len(log_lines(log_post)), before_n)

        # 5. Corrupt, duplicate, conflicting, symlinked, or unreadable install.conf fails closed
        # instead of falling through to the valid standalone bridge.
        bad_configs = {
            "missing_prefix": (
                f"[solstone]\nroute=tree\nphase=complete\nprefix={h_post / '.local'}\n"
                "[component:journal]\nrole=journal\nroute=tree\nstatus=installed\n"
            ),
            "dup_prefix": (
                f"[solstone]\nroute=tree\nphase=complete\nprefix={h_post / '.local'}\n"
                f"[component:journal]\nrole=journal\nroute=tree\nprefix={sa_post}\nprefix={sa_post}\n"
            ),
            "dup_section": (
                f"[solstone]\nroute=tree\nprefix={h_post / '.local'}\n"
                f"[component:journal]\nrole=journal\nprefix={sa_post}\n"
                f"[component:journal]\nrole=journal\nprefix={sa_post}\n"
            ),
            "both_journal_and_cli": (
                f"[solstone]\nroute=tree\nprefix={h_post / '.local'}\n"
                f"[component:journal]\nrole=journal\nprefix={sa_post}\n"
                f"[component:cli]\nrole=cli\nprefix={sa_post}\n"
            ),
        }
        for label, body in bad_configs.items():
            ic_post.write_text(body, encoding="utf-8")
            before_n = len(log_lines(log_post))
            r_bad = run_prod(h_post, x_post, [
                "--lane", "release", "--components", "journal", "--version", "2.0.104", "--no-start",
                "--pq-verifier", str(core_new), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
            ])
            self.assertEqual(json.loads(r_bad.stdout)["root_code"], "verifier-missing", (label, r_bad.stdout))
            self.assertEqual(len(log_lines(log_post)), before_n, label)

        ic_post.unlink()
        ic_target = self.work / "real-ic.conf"
        ic_target.write_text("[solstone]\nroute=tree\n", encoding="utf-8")
        ic_post.symlink_to(ic_target)
        r_sym_ic = run_prod(h_post, x_post, [
            "--lane", "release", "--components", "journal", "--version", "2.0.104", "--no-start",
            "--pq-verifier", str(core_new), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
        ])
        self.assertEqual(json.loads(r_sym_ic.stdout)["root_code"], "verifier-missing", r_sym_ic.stdout)
        ic_post.unlink()
        ic_post.write_text("[solstone]\nroute=tree\n", encoding="utf-8")
        ic_post.chmod(0o000)
        try:
            r_unr_ic = run_prod(h_post, x_post, [
                "--lane", "release", "--components", "journal", "--version", "2.0.104", "--no-start",
                "--pq-verifier", str(core_new), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
            ])
            self.assertEqual(json.loads(r_unr_ic.stdout)["root_code"], "verifier-missing", r_unr_ic.stdout)
        finally:
            ic_post.chmod(0o600)

        # 6. Wrapper sibling, raw symlink leaf, current pointer, receipt & version negative controls.
        neg_log = self.work / "log-neg.jsonl"

        def expect_neg(case_name: str, mutate_fn, expected_code: str = "verifier-missing", use_wrap: bool = False, extra_args=None):
            h_n = self.work / f"h-neg-{case_name}"
            x_n = self.work / f"x-neg-{case_name}"
            sa_n = h_n / ".local" / "solstone-journal"
            vdir_n, wrap_n, core_n = self._make_standalone_tree(sa_n, log_file=neg_log, tag=case_name)
            v_arg = mutate_fn(h_n, sa_n, vdir_n, wrap_n, core_n)
            if v_arg is None:
                v_arg = wrap_n if use_wrap else core_n
            before_n = len(log_lines(neg_log))
            args = [
                "--lane", "release", "--components", "journal", "--version", "2.0.103", "--no-start",
                "--pq-verifier", str(v_arg), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
            ]
            if extra_args is not None:
                args = extra_args(v_arg)
            r_n = run_prod(h_n, x_n, args)
            self.assertNotEqual(r_n.returncode, 0, case_name)
            self.assertEqual(json.loads(r_n.stdout)["root_code"], expected_code, (case_name, r_n.stdout))
            self.assertEqual(len(log_lines(neg_log)), before_n, case_name)

        expect_neg("spoof-true", lambda h, sa, vd, w, c: Path("/usr/bin/true"))
        expect_neg("raw-symlink-leaf", lambda h, sa, vd, w, c: (
            (h / "vlink").symlink_to(c) or (h / "vlink")
        ))
        expect_neg("wrap-missing-sib", lambda h, sa, vd, w, c: c.unlink(), use_wrap=True)
        expect_neg("wrap-nonexec-sib", lambda h, sa, vd, w, c: c.chmod(0o644), use_wrap=True)
        expect_neg("wrap-symlink-sib", lambda h, sa, vd, w, c: (
            c.rename(h / "moved-core") and False or c.symlink_to(h / "moved-core")
        ), use_wrap=True)
        expect_neg("wrap-symlink-self", lambda h, sa, vd, w, c: (w.unlink() or w.symlink_to(c)), use_wrap=True)
        expect_neg("current-trailing-slash", lambda h, sa, vd, w, c: (
            (sa / "current").unlink() or (sa / "current").symlink_to(f"versions/{vd.name}/")
        ))
        expect_neg("current-abs-target", lambda h, sa, vd, w, c: (
            (sa / "current").unlink() or (sa / "current").symlink_to(str(vd))
        ))
        expect_neg("current-dotdot", lambda h, sa, vd, w, c: (
            (sa / "current").unlink() or (sa / "current").symlink_to(f"versions/../versions/{vd.name}")
        ))
        expect_neg("current-real-dir", lambda h, sa, vd, w, c: (
            (sa / "current").unlink() or shutil.copytree(vd, sa / "current") and None
        ))
        expect_neg("skipped-sig", lambda h, sa, vd, w, c: (
            (sa / "install-receipt").write_text(
                (sa / "install-receipt").read_text(encoding="utf-8").replace(
                    "signature_verification=verified", "signature_verification=skipped"
                ),
                encoding="utf-8",
            ) and None
        ))
        expect_neg("symlink-receipt", lambda h, sa, vd, w, c: (
            (sa / "install-receipt").rename(h / "rcpt") and False or (sa / "install-receipt").symlink_to(h / "rcpt")
        ))
        expect_neg("oversized-receipt", lambda h, sa, vd, w, c: (
            (sa / "install-receipt").write_text(
                (sa / "install-receipt").read_text(encoding="utf-8") + ("# " + "x" * 4100 + "\n"),
                encoding="utf-8",
            ) and None
        ))
        expect_neg("wrong-origin", lambda h, sa, vd, w, c: (
            (sa / "install-receipt").write_text(
                (sa / "install-receipt").read_text(encoding="utf-8").replace(
                    "origin=https://updates.solstone.app", "origin=local"
                ),
                encoding="utf-8",
            ) and None
        ))
        expect_neg("bad-sha", lambda h, sa, vd, w, c: (
            (vd / ".archive-sha256").write_text("b" * 64 + "\n", encoding="utf-8") and None
        ))
        expect_neg("pre-namespace", lambda h, sa, vd, w, c: (
            shutil.rmtree(sa) or self._make_standalone_tree(sa, version="2.0.29", log_file=neg_log, tag="old29")[2]
        ))
        # Lane mismatches (default omitted lane and explicit cross-lane).
        expect_neg(
            "lane-explicit-mismatch",
            lambda h, sa, vd, w, c: None,
            expected_code="lane-mismatch",
            extra_args=lambda v: [
                "--lane", "dev", "--components", "journal", "--version", "2.0.103", "--no-start",
                "--pq-verifier", str(v), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
            ],
        )
        expect_neg(
            "lane-default-mismatch",
            lambda h, sa, vd, w, c: (
                (sa / "install-receipt").write_text(
                    (sa / "install-receipt").read_text(encoding="utf-8").replace("lane=release", "lane=staging"),
                    encoding="utf-8",
                ) and None
            ),
            expected_code="lane-mismatch",
            extra_args=lambda v: [
                "--components", "journal", "--version", "2.0.103", "--no-start",
                "--pq-verifier", str(v), "--pq-trust", str(t2), "--pq-offer", str(missing_offer),
            ],
        )

        # Relative HOME fails positive standalone check cleanly (even with an absolute --prefix).
        r_rel = subprocess.run(
            [str(prod_installer), "--upgrade", "--json", "--no-path", "--confirm-package-command",
             "--prefix", str(self.work / "abs-pfx"),
             "--lane", "release", "--components", "journal", "--version", "2.0.103", "--no-start",
             "--pq-verifier", str(core1), "--pq-trust", str(t2), "--pq-offer", str(missing_offer)],
            env={"HOME": "relative/home", "XDG_DATA_HOME": str(x1), "PATH": base_path},
            capture_output=True, text=True,
        )
        self.assertNotEqual(r_rel.returncode, 0)
        self.assertEqual(json.loads(r_rel.stdout)["root_code"], "verifier-missing", r_rel.stdout)

        # 7. Implicit self-detection (TEST_SEAM=0): unverified standalone on PATH or via --prefix
        # must NOT bypass pq_positive_standalone_prefix; valid standalone with wrong lane refuses lane-mismatch.
        h_imp = self.work / "h-imp"
        x_imp = self.work / "x-imp"
        log_imp = self.work / "log-imp.jsonl"
        sa_imp = h_imp / ".local" / "solstone-journal"
        self._make_standalone_tree(sa_imp, sig_verif="skipped", log_file=log_imp, tag="imp-skip")
        poisoned_path = f"{sa_imp / 'current' / 'bin'}:{base_path}"
        for extra in ([], ["--prefix", str(sa_imp)]):
            r_imp = run_prod(h_imp, x_imp, ["--components", "journal", "--no-start", *extra], path_env=poisoned_path)
            self.assertNotEqual(r_imp.returncode, 0, extra)
            self.assertEqual(json.loads(r_imp.stdout)["root_code"], "verifier-missing", (extra, r_imp.stdout))
            self.assertEqual(log_lines(log_imp), [], extra)

        (sa_imp / "install-receipt").write_text(
            (sa_imp / "install-receipt").read_text(encoding="utf-8")
            .replace("signature_verification=skipped", "signature_verification=verified")
            .replace("lane=release", "lane=staging"),
            encoding="utf-8",
        )
        r_imp_lane = run_prod(h_imp, x_imp, ["--components", "journal", "--no-start"], path_env=poisoned_path)
        self.assertNotEqual(r_imp_lane.returncode, 0)
        self.assertEqual(json.loads(r_imp_lane.stdout)["root_code"], "lane-mismatch", r_imp_lane.stdout)
        self.assertEqual(log_lines(log_imp), [])

        # Valid standalone tree whose wrapper sibling is a symlink must fail closed in implicit
        # TEST_SEAM=0 discovery even when --prefix points at the standalone tree, ~/.local/bin/solstone
        # is poisoned, and PATH contains a spoofed solstone.
        spoof_bin_dir = self.work / "imp-spoof-bin"
        spoof_bin_dir.mkdir()
        spoof_log = self.work / "log-imp-spoof.jsonl"
        spoof_sol = _write_pq_verifier_double(spoof_bin_dir / "solstone", log_file=spoof_log, tag="spoof")
        (h_imp / ".local" / "bin").mkdir(parents=True, exist_ok=True)
        (h_imp / ".local" / "bin" / "solstone").symlink_to(spoof_sol)
        imp_vdir = (sa_imp / "current").resolve()
        imp_core = imp_vdir / "bin" / "solstone-core-sol"
        imp_moved = h_imp / "moved-imp-core"
        imp_core.rename(imp_moved)
        imp_core.symlink_to(imp_moved)
        (sa_imp / "install-receipt").write_text(
            (sa_imp / "install-receipt").read_text(encoding="utf-8").replace("lane=staging", "lane=release"),
            encoding="utf-8",
        )
        spoof_path = f"{spoof_bin_dir}:{base_path}"
        for extra in ([], ["--prefix", str(sa_imp)]):
            r_imp_sib = run_prod(h_imp, x_imp, ["--components", "journal", "--no-start", *extra], path_env=spoof_path)
            self.assertNotEqual(r_imp_sib.returncode, 0, extra)
            self.assertEqual(json.loads(r_imp_sib.stdout)["root_code"], "verifier-missing", (extra, r_imp_sib.stdout))
        self.assertEqual(log_lines(log_imp), [])
        self.assertEqual(log_lines(spoof_log), [])

        # Recorded tree whose active bin/solstone is replaced by a symlink and lacks solstone-core-sol
        # must also fail closed in implicit TEST_SEAM=0 discovery without falling back to --prefix or PATH.
        imp_core.unlink()
        imp_wrap = imp_vdir / "bin" / "solstone"
        imp_wrap.unlink()
        imp_wrap.symlink_to(spoof_sol)
        (x_imp / "solstone").mkdir(parents=True, exist_ok=True)
        (x_imp / "solstone" / "install.conf").write_text(
            f"[solstone]\nroute=tree\nphase=complete\nprefix={h_imp / '.local'}\n"
            f"origin=https://updates.solstone.app\nlane=release\nverification=minisign+ml-dsa-65\n"
            f"[component:journal]\nrole=journal\nroute=tree\nstatus=installed\nlane=release\n"
            f"prefix={sa_imp}\nversion=2.0.102\n",
            encoding="utf-8",
        )
        for extra in ([], ["--prefix", str(sa_imp)]):
            r_rec_sym = run_prod(h_imp, x_imp, ["--components", "journal", "--no-start", *extra], path_env=spoof_path)
            self.assertNotEqual(r_rec_sym.returncode, 0, extra)
            self.assertEqual(json.loads(r_rec_sym.stdout)["root_code"], "verifier-missing", (extra, r_rec_sym.stdout))
        self.assertEqual(log_lines(spoof_log), [])

    def test_package_precedence_over_standalone_takeover(self):
        with ephemeral_keypair("pq pkg-over-sa") as (sec, pub, pin):
            server, www, installer = self._build_server_and_installer("pkg-sa", sec, pub, pin, version="2.0.50")
            sa = Path(self.env["HOME"]) / ".local" / "solstone-journal"
            log_sa = self.work / "log-pkg-sa.jsonl"
            _, _, sa_core = self._make_standalone_tree(sa, origin=server.origin, log_file=log_sa, tag="sa")
            fake_root = self.work / "pkg-sa-root"
            (fake_root / "usr" / "bin").mkdir(parents=True)
            _write_pq_verifier_double(fake_root / "usr" / "bin" / "solstone", log_file=log_sa, tag="pkg")
            (self.fake_db / "deb").mkdir(parents=True, exist_ok=True)
            (self.fake_db / "deb" / "solstone-journal").write_text(
                "INSTALLED solstone-journal 2.0.50 amd64\n", encoding="utf-8",
            )
            trust_b, offer_b = _build_offer_for_server_root(www, lane="release", coordinate="2.0.50")
            tf = self.work / "pkg-sa-t.cbor"
            of = self.work / "pkg-sa-o.cose"
            tf.write_bytes(trust_b)
            of.write_bytes(offer_b)
            env = {**self.env, "SOLSTONE_FAKE_ROOT": str(fake_root)}
            env.pop("SOLSTONE_HELPER", None)

            # Installed solstone-journal package wins over valid standalone bridge.
            r_pkg = subprocess.run(
                [str(installer), "--upgrade", "--components", "journal", "--no-start",
                 "--pq-verifier", str(sa_core), "--pq-trust", str(tf), "--pq-offer", str(of), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(json.loads(r_pkg.stdout)["root_code"], "verifier-missing", r_pkg.stdout)

            # Package DB absent, package receipt records component:journal (including duplicate section)
            # or is a symlink -> still wins over valid standalone bridge.
            (self.fake_db / "deb" / "solstone-journal").unlink()
            pkg_rcpt = self.etc_root / "solstone" / "install.conf"
            pkg_rcpt.parent.mkdir(parents=True, exist_ok=True)
            for label, body in (
                ("single_pkg_j", "[solstone]\nroute=deb\nphase=complete\n[component:journal]\nrole=journal\n"),
                ("dup_pkg_j", "[solstone]\nroute=deb\n[component:journal]\nrole=journal\n[component:journal]\nrole=journal\n"),
            ):
                pkg_rcpt.write_text(body, encoding="utf-8")
                r_pr = subprocess.run(
                    [str(installer), "--upgrade", "--components", "journal", "--no-start",
                     "--pq-verifier", str(sa_core), "--pq-trust", str(tf), "--pq-offer", str(of), "--json"],
                    env=env, capture_output=True, text=True,
                )
                self.assertEqual(json.loads(r_pr.stdout)["root_code"], "verifier-missing", (label, r_pr.stdout))
            pkg_rcpt.unlink()
            target_pr = self.work / "sym-pkg-rcpt.conf"
            target_pr.write_text("[solstone]\nroute=deb\n", encoding="utf-8")
            pkg_rcpt.symlink_to(target_pr)
            r_spr = subprocess.run(
                [str(installer), "--upgrade", "--components", "journal", "--no-start",
                 "--pq-verifier", str(sa_core), "--pq-trust", str(tf), "--pq-offer", str(of), "--json"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(json.loads(r_spr.stdout)["root_code"], "verifier-missing", r_spr.stdout)
            self.assertFalse(log_sa.exists(), "standalone verifier must never run when package authority exists")

            # Implicit soft-only discovery with installed package alongside a soft-only staging
            # standalone tree preserves package precedence: package verifier probes, standalone does not.
            pkg_rcpt.unlink()
            (self.fake_db / "deb" / "solstone-journal").write_text(
                "INSTALLED solstone-journal 2.0.50 amd64\n", encoding="utf-8",
            )
            sa_rcpt = sa / "install-receipt"
            sa_rcpt.write_text(
                sa_rcpt.read_text(encoding="utf-8")
                .replace("pq_verification=verified\n", "")
                .replace("lane=release\n", "lane=staging\n"),
                encoding="utf-8",
            )
            pkg_probe_log = self.work / "log-pkg-soft-probe.txt"
            sa_probe_log = self.work / "log-sa-soft-probe.txt"
            for dst_p, plog, tag in (
                (fake_root / "usr" / "bin" / "solstone", pkg_probe_log, "pkg"),
                (sa / "current" / "bin" / "solstone-core-sol", sa_probe_log, "sa"),
            ):
                dst_p.write_text(
                    f"#!/bin/sh\nprintf '%s %s\\n' '{tag}' \"$*\" >> '{plog}'\n"
                    "printf 'unrecognized flag: --verify-target\\n' >&2\nexit 64\n",
                    encoding="utf-8",
                )
                dst_p.chmod(0o755)
            r_pkg_soft = subprocess.run(
                [str(installer), "--upgrade", "--route", "deb", "--components", "journal", "--no-start", "--json"],
                env=env, capture_output=True, text=True,
            )
            pkg_soft_payload = json.loads(r_pkg_soft.stdout)
            # init_pq_mode probed the package verifier (not blocked by standalone's staging lane)
            # and advanced past manifest fetch (platform_version populated); standalone never ran.
            self.assertEqual(pkg_soft_payload.get("platform_version"), "2.0.50", r_pkg_soft.stdout)
            self.assertTrue(pkg_probe_log.exists(), "package verifier should be probed under package precedence")
            self.assertIn("pkg update --verify-target", pkg_probe_log.read_text(encoding="utf-8"))
            self.assertFalse(sa_probe_log.exists(), "standalone verifier must never run when package exists")

    def test_production_mode_implicit_soft_only_lane_refused_before_probe(self):
        """Soft-only (bootstrap_revision=5, no pq_verification, no state.json) cross-lane
        trees must refuse lane-mismatch BEFORE probing the verifier, including for legacy
        (exit 64) binaries, while same-lane legacy trees still probe and return cleanly."""
        prod_installer = self.work / "prod-soft-lane-install.sh"
        build_installer(REPO_ROOT, prod_installer, is_production=True)
        prod_installer.chmod(0o755)

        stub_bin = self.work / "soft-stub-bin"
        stub_bin.mkdir()
        curl_log = self.work / "soft-curl.log"
        for tool in ("curl", "wget"):
            tp = stub_bin / tool
            tp.write_text(
                f"#!/bin/sh\nprintf '%s %s\\n' '{tool}' \"$*\" >> '{curl_log}'\nexit 22\n",
                encoding="utf-8",
            )
            tp.chmod(0o755)
        path_env = f"{stub_bin}:{os.environ['PATH']}"

        def write_all_call_verifier(vdir: Path, vlog: Path, *, legacy: bool):
            body = (
                "printf 'unrecognized flag: --verify-target\\n' >&2\nexit 64\n"
                if legacy
                else "printf 'usage: solstone update --verify-target --trust FILE --offer FILE\\n' >&2\nexit 2\n"
            )
            core = vdir / "bin" / "solstone-core-sol"
            core.write_text(
                f"#!/bin/sh\nprintf 'core:%s\\n' \"$*\" >> '{vlog}'\n{body}",
                encoding="utf-8",
            )
            core.chmod(0o755)
            wrap = vdir / "bin" / "solstone"
            wrap.write_text(
                f"#!/bin/sh\nprintf 'wrap:%s\\n' \"$*\" >> '{vlog}'\n"
                "d=$(CDPATH= cd -P -- \"$(dirname -- \"$0\")\" && pwd)\n"
                "exec \"$d/solstone-core-sol\" \"$@\"\n",
                encoding="utf-8",
            )
            wrap.chmod(0o755)

        def make_soft_standalone(sa: Path, vlog: Path, *, lane: str, legacy: bool):
            vdir, _, _ = self._make_standalone_tree(sa, lane=lane, log_file=self.work / "unused.jsonl")
            rcpt = sa / "install-receipt"
            txt = rcpt.read_text(encoding="utf-8").replace("pq_verification=verified\n", "")
            self.assertNotIn("pq_verification=", txt)
            self.assertIn("bootstrap_revision=5\n", txt)
            rcpt.write_text(txt, encoding="utf-8")
            write_all_call_verifier(vdir, vlog, legacy=legacy)
            return vdir

        def run_soft(home_dir: Path, xdg_dir: Path, extra_args: list[str]):
            self.assertFalse((xdg_dir / "solstone" / "update-auth" / "state.json").exists())
            env = {"HOME": str(home_dir), "XDG_DATA_HOME": str(xdg_dir), "PATH": path_env}
            return subprocess.run(
                [str(prod_installer), "--upgrade", "--json", "--no-path", "--confirm-package-command", *extra_args],
                env=env, capture_output=True, text=True,
            )

        def read_calls(p: Path) -> list[str]:
            return p.read_text(encoding="utf-8").splitlines() if p.exists() else []

        # 1. Cross-lane soft-only standalone (both legacy exit-64 and capable exit-2):
        #    refuses lane-mismatch with ZERO verifier invocations and ZERO network fetches.
        for label, is_legacy in (("standalone-legacy", True), ("standalone-capable", False)):
            h = self.work / f"h-soft-{label}"
            x = self.work / f"x-soft-{label}"
            vlog = self.work / f"vlog-{label}.txt"
            make_soft_standalone(h / ".local" / "solstone-journal", vlog, lane="staging", legacy=is_legacy)
            if curl_log.exists():
                curl_log.unlink()
            r = run_soft(h, x, ["--lane", "release", "--components", "journal", "--no-start"])
            self.assertNotEqual(r.returncode, 0, (label, r.stdout, r.stderr))
            self.assertEqual(json.loads(r.stdout)["root_code"], "lane-mismatch", (label, r.stdout))
            self.assertEqual(read_calls(vlog), [], f"{label} invoked verifier before lane check")
            self.assertEqual(read_calls(curl_log), [], f"{label} hit fetcher before lane check")

        # 2. Cross-lane soft-only recorded tree (install.conf without verification=minisign+ml-dsa-65):
        #    refuses lane-mismatch with ZERO verifier invocations even for a legacy exit-64 binary.
        h_rec = self.work / "h-soft-rec-legacy"
        x_rec = self.work / "x-soft-rec-legacy"
        vlog_rec = self.work / "vlog-rec-legacy.txt"
        sa_rec = h_rec / "custom-journal"
        make_soft_standalone(sa_rec, vlog_rec, lane="staging", legacy=True)
        (x_rec / "solstone").mkdir(parents=True, exist_ok=True)
        (x_rec / "solstone" / "install.conf").write_text(
            f"[solstone]\nroute=tree\nphase=complete\nprefix={h_rec / '.local'}\n"
            "origin=https://updates.solstone.app\nlane=staging\n"
            "[component:journal]\nrole=journal\nroute=tree\nstatus=installed\nlane=staging\n"
            f"prefix={sa_rec}\nversion=2.0.102\n",
            encoding="utf-8",
        )
        if curl_log.exists():
            curl_log.unlink()
        r_rec = run_soft(h_rec, x_rec, ["--lane", "release", "--components", "journal", "--no-start"])
        self.assertNotEqual(r_rec.returncode, 0, r_rec.stdout + r_rec.stderr)
        self.assertEqual(json.loads(r_rec.stdout)["root_code"], "lane-mismatch", r_rec.stdout)
        self.assertEqual(read_calls(vlog_rec), [], "recorded soft-only tree invoked verifier before lane check")
        self.assertEqual(read_calls(curl_log), [], "recorded soft-only tree hit fetcher before lane check")

        # 3. Same-lane soft-only standalone with legacy (exit-64) binary:
        #    probes verifier once, degrades cleanly out of PQ (returns 0 from init_pq_mode),
        #    and proceeds to native catalogue fetch (never refusing lane-mismatch or trust.cbor).
        h_same = self.work / "h-soft-same-legacy"
        x_same = self.work / "x-soft-same-legacy"
        vlog_same = self.work / "vlog-same-legacy.txt"
        make_soft_standalone(h_same / ".local" / "solstone-journal", vlog_same, lane="release", legacy=True)
        if curl_log.exists():
            curl_log.unlink()
        r_same = run_soft(h_same, x_same, ["--lane", "release", "--components", "journal", "--no-start"])
        same_code = json.loads(r_same.stdout)["root_code"]
        self.assertNotEqual(same_code, "lane-mismatch", r_same.stdout)
        self.assertEqual(
            read_calls(vlog_same),
            ["wrap:update --verify-target", "core:update --verify-target"],
            "same-lane soft-only legacy binary should be probed exactly once",
        )
        fetches = read_calls(curl_log)
        self.assertTrue(fetches, "same-lane soft-only legacy install should proceed past init_pq_mode to fetch")
        self.assertFalse(any("trust.cbor" in f for f in fetches), f"legacy probe should not fetch PQ trust.cbor: {fetches}")


if __name__ == "__main__":
    unittest.main()
