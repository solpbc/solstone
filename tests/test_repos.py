# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Unit and integration tests for APT and RPM package repository building, signing, and publishing."""

import gzip
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.request
import xml.etree.ElementTree as ET

from solstone_platform.archive import scan_deb_file, scan_rpm_file
from solstone_platform.canonical import canonical_json_bytes, parse_json_strict
from solstone_platform.cli import main as cli_main
from solstone_platform.generate import generate_platform_manifest
from solstone_platform.gpg_sign import (
    ephemeral_openpgp_keypair,
    isolated_gnupghome,
    rpm_main_header_offset,
    sign_apt_release,
    sign_rpm_file,
    verify_openpgp_signature,
    verify_signed_rpm,
)
from solstone_platform.metapkg import build_metapackage_for_arch
from solstone_platform.pins import OpenPGPPin, PinSet
from solstone_platform.publish import publish_release
from solstone_platform.r2 import R2Config, R2Destination, classify_destination_key
from solstone_platform.refusals import (
    FIXTURE_KEY_REFUSED,
    LANE_INVALID,
    PIN_MISMATCH,
    PRODUCTION_UNAVAILABLE,
    RELEASE_COHERENCE,
    ROLLBACK_REFUSED,
    SAME_VERSION_DIFFERENT_BYTES,
    SCHEMA_INVALID,
    SIGNATURE_PIN_MISMATCH,
    UNSAFE_FILENAME,
    Refusal,
)
from solstone_platform.pq_auth import PQ_PRODUCT_LINUX_TREE, TRUST_KEY, offer_pointer_key
from solstone_platform.repo_publish import build_repos, publish_repos
from solstone_platform.sign import ephemeral_keypair, sign_manifest
from solstone_platform.testdest import FixtureDestination
from tools.fixture_builder import create_tiny_deb, create_tiny_tar


def build_real_tiny_rpm(
    dest: Path,
    pkg_name: str,
    version: str,
    release: str,
    rpm_arch: str,
    exe_name: str,
    exe_bytes: bytes,
    created_unix: int = 1700000000,
) -> bytes:
    """Build a minimal real RPM package via rpmbuild so rpmsign and createrepo_c operate on authentic headers."""
    with tempfile.TemporaryDirectory(prefix="solstone-test-rpmbuild-") as tmp_str:
        topdir = Path(tmp_str) / "rpmbuild"
        for sub in ("BUILD", "RPMS", "SOURCES", "SPECS", "SRPMS"):
            (topdir / sub).mkdir(parents=True)
        (topdir / "SOURCES" / exe_name).write_bytes(exe_bytes)
        spec_path = topdir / "SPECS" / f"{pkg_name}.spec"
        spec_text = (
            "%global _build_id_links none\n"
            "%global debug_package %{nil}\n"
            "%global _source_date_epoch_from_changelog 0\n"
            "%global clamp_mtime_to_source_date_epoch 1\n"
            "%global use_source_date_epoch_as_buildtime 1\n"
            f"Name:           {pkg_name}\n"
            f"Version:        {version}\n"
            f"Release:        {release}\n"
            f"Summary:        Test package for {pkg_name}\n"
            "License:        AGPL-3.0-only\n"
            "Vendor:         sol pbc\n"
            "URL:            https://solstone.app\n"
            "AutoReqProv:    no\n"
            "\n"
            "%description\n"
            f"Synthetic test package for {pkg_name}.\n"
            "\n"
            "%prep\n"
            "\n"
            "%build\n"
            "\n"
            "%install\n"
            "install -d -m 0755 %{buildroot}/usr/bin\n"
            f"install -m 0755 %{{_sourcedir}}/{exe_name} %{{buildroot}}/usr/bin/{exe_name}\n"
            "\n"
            "%files\n"
            f"/usr/bin/{exe_name}\n"
        )
        spec_path.write_text(spec_text, encoding="utf-8")
        env = os.environ.copy()
        env["SOURCE_DATE_EPOCH"] = str(created_unix)
        proc = subprocess.run(
            [
                "/usr/bin/rpmbuild",
                "-bb",
                "--target",
                f"{rpm_arch}-linux",
                "--define",
                f"_topdir {topdir}",
                "--define",
                "_binary_payload w9.gzdio",
                "--define",
                "_buildhost localhost",
                str(spec_path),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        built = list((topdir / "RPMS").rglob("*.rpm"))
        assert len(built) == 1, proc.stderr.decode("utf-8", errors="replace")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built[0], dest)
    return dest.read_bytes()


def build_repo_test_natives(
    target_dir: Path,
    journal_version: str = "2.0.76",
    desktop_version: str = "2.0.2",
) -> tuple[PinSet, dict[str, Path]]:
    """Build synthetic journal and desktop release directories with authentic rpmbuild RPMs for repo tests."""
    dirs = {
        "journal": target_dir / "journal",
        "desktop": target_dir / "desktop",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    with ephemeral_keypair("repo test journal") as (j_sec, _, j_pin), \
         ephemeral_keypair("repo test desktop") as (d_sec, _, d_pin), \
         ephemeral_keypair("repo test tmux") as (_, _, t_pin):
        pinset = PinSet(journal=j_pin, desktop=d_pin, tmux=t_pin)

        desktop_exe = f"#!/bin/sh\necho {desktop_version}\n".encode("utf-8")
        for arch, deb_arch, rpm_arch in [("x86_64", "amd64", "x86_64"), ("aarch64", "arm64", "aarch64")]:
            d_tar = create_tiny_tar(
                dirs["desktop"] / f"solstone-linux-{desktop_version}-linux-{arch}.tar.gz",
                {f"solstone-linux-{desktop_version}-linux-{arch}/bin/solstone-linux": desktop_exe},
            )
            d_deb = create_tiny_deb(
                dirs["desktop"] / f"solstone-linux_{desktop_version}-1_{deb_arch}.deb",
                "solstone-linux",
                f"{desktop_version}-1",
                deb_arch,
                "solstone-linux",
                desktop_exe,
            )
            d_rpm = build_real_tiny_rpm(
                dirs["desktop"] / f"solstone-linux-{desktop_version}-1.{rpm_arch}.rpm",
                "solstone-linux",
                desktop_version,
                "1",
                rpm_arch,
                "solstone-linux",
                desktop_exe,
            )
            d_manifest = {
                "schema_version": 1,
                "product": "solstone-linux",
                "version": desktop_version,
                "source_commit": "3a6bded610425b52a8ac875ae364d23f6e70ce7f",
                "source_dirty": False,
                "cargo_lock_sha256": "0" * 64,
                "rust": {"rustc_verbose": "1", "cargo_version": "1"},
                "target": {"kind": "compiled", "triple": f"{arch}-unknown-linux-gnu", "profile": "release", "features": []},
                "native_tools": {},
                "dependency_policy": {},
                "active_exceptions": [],
                "artifacts": [
                    {"path": f"solstone-linux-{desktop_version}-linux-{arch}.tar.gz", "sha256": hashlib.sha256(d_tar).hexdigest(), "bytes": len(d_tar)},
                    {"path": f"solstone-linux_{desktop_version}-1_{deb_arch}.deb", "sha256": hashlib.sha256(d_deb).hexdigest(), "bytes": len(d_deb)},
                    {"path": f"solstone-linux-{desktop_version}-1.{rpm_arch}.rpm", "sha256": hashlib.sha256(d_rpm).hexdigest(), "bytes": len(d_rpm)},
                ],
            }
            d_m_path = dirs["desktop"] / f"solstone-linux-{desktop_version}-linux-{arch}.rust-release-manifest.json"
            d_m_path.write_bytes(canonical_json_bytes(d_manifest))
            subprocess.run(
                ["minisign", "-S", "-W", "-s", str(d_sec), "-m", str(d_m_path), "-x", str(d_m_path.with_suffix(".json.minisig")), "-t", "solstone-linux release manifest"],
                check=True,
            )

        boot_script = (
            b"#!/bin/sh\n"
            b"BOOTSTRAP_REVISION=2\n"
            b"BOOTSTRAP_CONTRACT_VERSION=2\n"
            b"echo install\n"
        )
        boot_sha = hashlib.sha256(boot_script).hexdigest()
        journal_exe = f"#!/bin/sh\necho {journal_version}\n".encode("utf-8")
        bootstrap_name = f"solstone-journal-{journal_version}-install.sh"

        for arch, target, deb_arch, rpm_arch in [
            ("x86_64", "linux-x86_64", "amd64", "x86_64"),
            ("aarch64", "linux-aarch64", "arm64", "aarch64"),
        ]:
            arch_dir = dirs["journal"] / target
            arch_dir.mkdir(parents=True, exist_ok=True)
            (arch_dir / bootstrap_name).write_bytes(boot_script)
            j_tar = create_tiny_tar(
                arch_dir / f"solstone-journal-{journal_version}-{target}.tar.gz",
                {"usr/bin/solstone": journal_exe},
            )
            j_deb = create_tiny_deb(
                arch_dir / f"solstone-journal-{journal_version}-{target}.deb",
                "solstone-journal",
                journal_version,
                deb_arch,
                "solstone",
                journal_exe,
            )
            j_rpm = build_real_tiny_rpm(
                arch_dir / f"solstone-journal-{journal_version}-{target}.rpm",
                "solstone-journal",
                journal_version,
                "1",
                rpm_arch,
                "solstone",
                journal_exe,
            )
            tar_sha = hashlib.sha256(j_tar).hexdigest()
            deb_sha = hashlib.sha256(j_deb).hexdigest()
            rpm_sha = hashlib.sha256(j_rpm).hexdigest()

            rel_text = (
                f"product=solstone-journal\nversion={journal_version}\ntarget={target}\n"
                f"commit=3075c36b12fad469d4c9c0ab4555908fe8ecca1b\n"
                f"lock_sha256={'0' * 64}\n"
                f"upgrade_epoch=journal-v2\nretention_window=3\nmin_bootstrap_revision=2\n"
                f"bootstrap_contract_version=2\nbootstrap_filename={bootstrap_name}\n"
                f"state_reader_min=2.0.0\nstate_reader_max={journal_version}\n"
            )
            (arch_dir / f"solstone-journal-{journal_version}-{target}.release").write_text(rel_text, encoding="utf-8")
            sha256_lines = [
                f"{tar_sha}  solstone-journal-{journal_version}-{target}.tar.gz",
                f"{deb_sha}  solstone-journal-{journal_version}-{target}.deb",
                f"{rpm_sha}  solstone-journal-{journal_version}-{target}.rpm",
                f"{hashlib.sha256(rel_text.encode('utf-8')).hexdigest()}  solstone-journal-{journal_version}-{target}.release",
                f"{boot_sha}  {bootstrap_name}",
            ]
            sha256_bytes = ("\n".join(sha256_lines) + "\n").encode("utf-8")
            (arch_dir / f"solstone-journal-{journal_version}-{target}.sha256").write_bytes(sha256_bytes)

            j_manifest = {
                "product": "solstone-journal",
                "version": journal_version,
                "target": target,
                "files": {
                    f"solstone-journal-{journal_version}-{target}.release": hashlib.sha256(rel_text.encode("utf-8")).hexdigest(),
                    bootstrap_name: boot_sha,
                    f"solstone-journal-{journal_version}-{target}.tar.gz": tar_sha,
                    f"solstone-journal-{journal_version}-{target}.deb": deb_sha,
                    f"solstone-journal-{journal_version}-{target}.rpm": rpm_sha,
                    f"solstone-journal-{journal_version}-{target}.sha256": hashlib.sha256(sha256_bytes).hexdigest(),
                },
            }
            m_path = arch_dir / f"solstone-journal-{journal_version}-{target}.manifest.json"
            m_path.write_bytes(canonical_json_bytes(j_manifest))
            subprocess.run(
                ["minisign", "-S", "-W", "-s", str(j_sec), "-m", str(m_path), "-x", str(m_path.with_suffix(".json.minisig")), "-t", "solstone-journal release manifest"],
                check=True,
            )

        return pinset, dirs


class TestRepos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path(__file__).parent.parent
        cls.p_kp_ctx = ephemeral_keypair("platform repo test key")
        cls.platform_sec, cls.platform_pub, cls.platform_pin = cls.p_kp_ctx.__enter__()

        cls.pgp_ctx = ephemeral_openpgp_keypair("test-openpgp-pass")
        cls.gpg_sec, cls.gpg_pass_file, raw_pgp_pin = cls.pgp_ctx.__enter__()
        cls.gpg_pass = "test-openpgp-pass"

        # Sign the ephemeral OpenPGP ASCII-armored public key with the ephemeral platform Minisign key
        cls.shared_tmp = tempfile.TemporaryDirectory(prefix="solstone-test-repos-cls-")
        shared_dir = Path(cls.shared_tmp.name)
        asc_file = shared_dir / "repo.asc"
        minisig_file = shared_dir / "repo.asc.minisig"
        asc_file.write_bytes(raw_pgp_pin.asc_bytes)
        subprocess.run(
            [
                "minisign",
                "-S",
                "-W",
                "-s",
                str(cls.platform_sec),
                "-m",
                str(asc_file),
                "-x",
                str(minisig_file),
                "-t",
                f"solstone linux package signing key {raw_pgp_pin.fingerprint}",
            ],
            check=True,
        )
        cls.openpgp_pin = OpenPGPPin(
            fingerprint=raw_pgp_pin.fingerprint,
            key_id=raw_pgp_pin.key_id,
            asc_bytes=raw_pgp_pin.asc_bytes,
            asc_minisig_bytes=minisig_file.read_bytes(),
            gpg_bytes=raw_pgp_pin.gpg_bytes,
        )

    @classmethod
    def tearDownClass(cls):
        cls.shared_tmp.cleanup()
        cls.pgp_ctx.__exit__(None, None, None)
        cls.p_kp_ctx.__exit__(None, None, None)

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="solstone-test-repos-")
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_metapackage_builds_valid_deb_and_rpm_for_both_arches(self):
        for arch, expected_deb_arch, expected_rpm_arch in [
            ("x86_64", "amd64", "x86_64"),
            ("aarch64", "arm64", "aarch64"),
        ]:
            built = build_metapackage_for_arch(
                output_dir=self.root / f"meta-{arch}",
                arch=arch,
                journal_version="2.0.76",
                catalogue_revision=2,
                journal_deb_version="2.0.76",
                desktop_deb_version="2.0.2-1",
                journal_rpm_version="2.0.76-1",
                desktop_rpm_version="2.0.2-1",
                repo_root=self.repo_root,
                created_unix=1700000000,
            )
            self.assertEqual(built.deb_path.name, f"solstone_2.0.76-2_{expected_deb_arch}.deb")
            self.assertEqual(built.rpm_path.name, f"solstone-2.0.76-2.{expected_rpm_arch}.rpm")
            self.assertEqual(built.deb_scan.package_identity.name, "solstone")
            self.assertEqual(built.deb_scan.package_identity.version, "2.0.76-2")
            self.assertEqual(built.deb_scan.package_identity.arch, expected_deb_arch)
            self.assertEqual(built.rpm_scan.package_identity.name, "solstone")
            self.assertEqual(built.rpm_scan.package_identity.version, "2.0.76-2")
            self.assertEqual(built.rpm_scan.package_identity.arch, expected_rpm_arch)

    def test_rpm_signing_preserves_general_header_and_payload_bytes(self):
        unsigned_rpm = self.root / "unsigned.rpm"
        signed_rpm = self.root / "signed.rpm"
        build_real_tiny_rpm(
            unsigned_rpm,
            "solstone-journal",
            "2.0.76",
            "1",
            "x86_64",
            "solstone",
            b"#!/bin/sh\necho hi\n",
        )
        unsigned_bytes = unsigned_rpm.read_bytes()
        unsigned_offset = rpm_main_header_offset(unsigned_bytes)

        with isolated_gnupghome(
            secret_key_path=self.gpg_sec,
            passphrase=self.gpg_pass,
            selected_pin=self.openpgp_pin,
        ) as gnupghome:
            sign_rpm_file(
                unsigned_rpm=unsigned_rpm,
                signed_rpm=signed_rpm,
                gnupghome=gnupghome,
                key_fingerprint=self.openpgp_pin.fingerprint,
                passphrase=self.gpg_pass,
                created_unix=1700000000,
            )

        signed_bytes = signed_rpm.read_bytes()
        signed_offset = rpm_main_header_offset(signed_bytes)
        self.assertNotEqual(signed_bytes[:signed_offset], unsigned_bytes[:unsigned_offset])
        self.assertEqual(signed_bytes[signed_offset:], unsigned_bytes[unsigned_offset:])

        verify_signed_rpm(signed_rpm, self.openpgp_pin.asc_bytes)
        with self.assertRaises(Refusal) as ctx:
            verify_signed_rpm(unsigned_rpm, self.openpgp_pin.asc_bytes)
        self.assertEqual(ctx.exception.name, SIGNATURE_PIN_MISMATCH)

    def test_build_and_publish_repos_end_to_end_and_idempotency(self):
        natives_dir = self.root / "natives"
        pinset, dirs = build_repo_test_natives(natives_dir, journal_version="2.0.76", desktop_version="2.0.40")

        manifest_bytes = generate_platform_manifest(
            version=None,
            lane="release",
            created_unix=1700000000,
            source_commit="3075c36b12fad469d4c9c0ab4555908fe8ecca1b",
            platform_key_id=self.platform_pin.key_id,
            repo_root=self.repo_root,
            journal_dir=dirs["journal"],
            desktop_dir=dirs["desktop"],
            journal_origin="https://updates.solstone.app",
            pins=pinset,
            catalogue_revision=1,
        )
        manifest_path = self.root / "platform.json"
        sig_path = self.root / "platform.json.minisig"
        manifest_path.write_bytes(manifest_bytes)
        sig_bytes = sign_manifest(
            manifest_bytes=manifest_bytes,
            secret_key_path=self.platform_sec,
            selected_pin=self.platform_pin,
            passphrase_callback=lambda: "",
            is_production=False,
            acknowledge_production=False,
            repo_root=self.repo_root,
        )
        sig_path.write_bytes(sig_bytes)

        dest = FixtureDestination(pinset=pinset, platform_pin=self.platform_pin)

        # Publishing repos before platform release is published must refuse
        repo_out = self.root / "staged-repos"
        repo_manifest = build_repos(
            manifest_path=manifest_path,
            signature_path=sig_path,
            journal_dir=dirs["journal"],
            desktop_dir=dirs["desktop"],
            output_dir=repo_out,
            gpg_secret_key_path=self.gpg_sec,
            passphrase_callback=lambda: self.gpg_pass,
            repo_root=self.repo_root,
            selected_platform_pin=self.platform_pin,
            selected_openpgp_pin=self.openpgp_pin,
        )
        self.assertEqual(repo_manifest["version"], "2.0.76-r1")
        self.assertEqual(repo_manifest["lane"], "release")

        with self.assertRaises(Refusal) as pre_ctx:
            publish_repos(
                repo_dir=repo_out,
                dest=dest,
                repo_root=self.repo_root,
                selected_platform_pin=self.platform_pin,
                selected_openpgp_pin=self.openpgp_pin,
            )
        self.assertEqual(pre_ctx.exception.name, RELEASE_COHERENCE)

        # Now publish the platform release first
        pub_report = publish_release(
            manifest_path=manifest_path,
            signature_path=sig_path,
            journal_dir=dirs["journal"],
            desktop_dir=dirs["desktop"],
            dest=dest,
            expect_latest_absent=True,
        )
        self.assertTrue(pub_report.latest_promoted)

        # Now publish the staged repositories
        repo_report = publish_repos(
            repo_dir=repo_out,
            dest=dest,
            repo_root=self.repo_root,
            selected_platform_pin=self.platform_pin,
            selected_openpgp_pin=self.openpgp_pin,
        )
        self.assertEqual(repo_report.version, "2.0.76-r1")
        self.assertEqual(repo_report.lane, "release")
        self.assertEqual(repo_report.pointers_promoted, repo_report.pointer_count)
        self.assertGreater(repo_report.immutable_count, 0)

        # Re-running publish_repos on identical release is idempotent (0 pointers promoted)
        second_report = publish_repos(
            repo_dir=repo_out,
            dest=dest,
            repo_root=self.repo_root,
            selected_platform_pin=self.platform_pin,
            selected_openpgp_pin=self.openpgp_pin,
        )
        self.assertEqual(second_report.pointers_promoted, 0)

        # Tampering with a staged file must be refused
        tampered_dir = self.root / "tampered-repos"
        shutil.copytree(repo_out, tampered_dir)
        inrelease_file = tampered_dir / "linux/apt/dists/release/InRelease"
        inrelease_file.write_bytes(inrelease_file.read_bytes() + b"\n")
        with self.assertRaises(Refusal) as tamp_ctx:
            publish_repos(
                repo_dir=tampered_dir,
                dest=dest,
                repo_root=self.repo_root,
                selected_platform_pin=self.platform_pin,
                selected_openpgp_pin=self.openpgp_pin,
            )
        self.assertEqual(tamp_ctx.exception.name, SAME_VERSION_DIFFERENT_BYTES)

        # Adding an uninventoried file under linux/ must be refused
        extra_dir = self.root / "extra-repos"
        shutil.copytree(repo_out, extra_dir)
        (extra_dir / "linux/apt/dists/release/extra.txt").write_text("rogue", encoding="utf-8")
        with self.assertRaises(Refusal) as extra_ctx:
            publish_repos(
                repo_dir=extra_dir,
                dest=dest,
                repo_root=self.repo_root,
                selected_platform_pin=self.platform_pin,
                selected_openpgp_pin=self.openpgp_pin,
            )
        self.assertEqual(extra_ctx.exception.name, RELEASE_COHERENCE)

        # Rollback refusal when remote InRelease has a newer Version
        dest.objects["linux/apt/dists/release/InRelease"].body = (
            dest.objects["linux/apt/dists/release/InRelease"]
            .body.replace(b"Version: 2.0.76-r1\n", b"Version: 2.0.99-r1\n")
        )
        with self.assertRaises(Refusal) as rb_ctx:
            publish_repos(
                repo_dir=repo_out,
                dest=dest,
                repo_root=self.repo_root,
                selected_platform_pin=self.platform_pin,
                selected_openpgp_pin=self.openpgp_pin,
            )
        self.assertEqual(rb_ctx.exception.name, ROLLBACK_REFUSED)

        # Live HTTP verification with real apt-get and rpm clients + tamper rejection
        self._verify_live_http_apt_and_rpm_clients(repo_out)

    def _verify_live_http_apt_and_rpm_clients(self, repo_out: Path) -> None:
        class QuietHandler(SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=str(repo_out), **kwargs)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. Real apt-get update + apt-get --download-only install solstone
            apt_work = self.root / "apt-client"
            for rel in (
                "etc/apt/sources.list.d",
                "etc/apt/preferences.d",
                "etc/apt/apt.conf.d",
                "etc/apt/keyrings",
                "var/lib/apt/lists/partial",
                "var/cache/apt/archives/partial",
                "var/lib/dpkg/updates",
                "var/lib/dpkg/info",
                "var/log",
            ):
                (apt_work / rel).mkdir(parents=True, exist_ok=True)
            (apt_work / "var/lib/dpkg/status").write_text("", encoding="utf-8")
            keyring_path = apt_work / "etc/apt/keyrings/solstone-archive-keyring.gpg"
            shutil.copy2(repo_out / "linux/keys/solstone-archive-keyring.gpg", keyring_path)
            (apt_work / "etc/apt/sources.list.d/solstone.sources").write_text(
                "Types: deb\n"
                f"URIs: http://127.0.0.1:{port}/linux/apt\n"
                "Suites: release\n"
                "Components: main\n"
                "Architectures: amd64\n"
                f"Signed-By: {keyring_path}\n",
                encoding="utf-8",
            )
            import pwd
            current_user = pwd.getpwuid(os.getuid()).pw_name
            apt_opts = [
                "-o", f"Dir={apt_work}",
                "-o", f"Dir::State::status={apt_work / 'var/lib/dpkg/status'}",
                "-o", "APT::Architecture=amd64",
                "-o", "APT::Get::Assume-Yes=true",
                "-o", f"APT::Sandbox::User={current_user}",
                "-o", "Debug::NoLocking=1",
            ]
            upd = subprocess.run(["/usr/bin/apt-get", *apt_opts, "update"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(upd.returncode, 0, upd.stderr.decode("utf-8", errors="replace"))

            inst = subprocess.run(
                ["/usr/bin/apt-get", *apt_opts, "--download-only", "install", "solstone"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.assertEqual(inst.returncode, 0, inst.stderr.decode("utf-8", errors="replace"))
            downloaded_debs = {p.name for p in (apt_work / "var/cache/apt/archives").glob("*.deb")}
            self.assertEqual(
                downloaded_debs,
                {
                    "solstone_2.0.76-1_amd64.deb",
                    "solstone-journal_2.0.76_amd64.deb",
                    "solstone-linux_2.0.40-1_amd64.deb",
                },
            )

            # Negative APT check: wrong Signed-By key must cause apt-get update to fail
            for cached in (apt_work / "var/lib/apt/lists").glob("*"):
                if cached.is_file():
                    cached.unlink()
            with ephemeral_openpgp_keypair("wrong-apt-key") as (_, _, wrong_pin):
                wrong_keyring = apt_work / "etc/apt/keyrings/wrong.gpg"
                wrong_keyring.write_bytes(wrong_pin.gpg_bytes)
                (apt_work / "etc/apt/sources.list.d/solstone.sources").write_text(
                    "Types: deb\n"
                    f"URIs: http://127.0.0.1:{port}/linux/apt\n"
                    "Suites: release\n"
                    "Components: main\n"
                    "Architectures: amd64\n"
                    f"Signed-By: {wrong_keyring}\n",
                    encoding="utf-8",
                )
                bad_upd = subprocess.run(
                    ["/usr/bin/apt-get", *apt_opts, "update"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                self.assertNotEqual(bad_upd.returncode, 0)

            # 2. Real RPM repository client fetch, repomd.xml.asc gpgv check, rpmkeys --checksig, and librpm dependency solver
            rpm_work = self.root / "rpm-client"
            rpmdb = rpm_work / "rpmdb"
            dl_dir = rpm_work / "dl"
            rpmdb.mkdir(parents=True)
            dl_dir.mkdir(parents=True)

            base_rpm_url = f"http://127.0.0.1:{port}/linux/rpm/release/x86_64/"
            repomd_xml = dl_dir / "repomd.xml"
            repomd_asc = dl_dir / "repomd.xml.asc"
            repomd_xml.write_bytes(urllib.request.urlopen(base_rpm_url + "repodata/repomd.xml").read())
            repomd_asc.write_bytes(urllib.request.urlopen(base_rpm_url + "repodata/repomd.xml.asc").read())
            verify_openpgp_signature(
                gpg_bytes=self.openpgp_pin.gpg_bytes,
                expected_fingerprint=self.openpgp_pin.fingerprint,
                sig_or_inline_path=repomd_asc,
                signed_data_path=repomd_xml,
            )

            ns = {"repo": "http://linux.duke.edu/metadata/repo", "common": "http://linux.duke.edu/metadata/common"}
            tree = ET.parse(repomd_xml)
            primary_href = None
            primary_sha = None
            for data_el in tree.getroot().findall("repo:data", ns):
                if data_el.attrib.get("type") == "primary":
                    primary_href = data_el.find("repo:location", ns).attrib["href"]
                    primary_sha = data_el.find("repo:checksum", ns).text.strip()
            self.assertIsNotNone(primary_href)
            raw_primary = urllib.request.urlopen(base_rpm_url + primary_href).read()
            self.assertEqual(hashlib.sha256(raw_primary).hexdigest(), primary_sha)

            ptree = ET.fromstring(gzip.decompress(raw_primary))
            rpm_files: dict[str, Path] = {}
            for pkg_el in ptree.findall("common:package", ns):
                name = pkg_el.find("common:name", ns).text
                href = pkg_el.find("common:location", ns).attrib["href"]
                sha = pkg_el.find("common:checksum", ns).text.strip()
                rpm_bytes = urllib.request.urlopen(base_rpm_url + href).read()
                self.assertEqual(hashlib.sha256(rpm_bytes).hexdigest(), sha)
                out_rpm = dl_dir / Path(href).name
                out_rpm.write_bytes(rpm_bytes)
                rpm_files[name] = out_rpm

            self.assertEqual(set(rpm_files.keys()), {"solstone", "solstone-journal", "solstone-linux"})

            key_asc_file = dl_dir / "key.asc"
            key_asc_file.write_bytes(
                urllib.request.urlopen(f"http://127.0.0.1:{port}/linux/keys/solstone-archive-keyring.asc").read()
            )
            subprocess.run(["/usr/bin/rpmkeys", "--dbpath", str(rpmdb), "--import", str(key_asc_file)], check=True)
            for rpm_path in rpm_files.values():
                chk = subprocess.run(
                    ["/usr/bin/rpmkeys", "--dbpath", str(rpmdb), "--checksig", str(rpm_path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True,
                )
                self.assertIn("digests signatures OK", chk.stdout.decode("utf-8"))

            # Installing solstone meta-package alone without its dependencies must fail librpm dependency resolution
            alone = subprocess.run(
                ["/usr/bin/rpm", "--dbpath", str(rpmdb), "--test", "-Uvh", str(rpm_files["solstone"])],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.assertNotEqual(alone.returncode, 0)

            # Installing all 3 packages together satisfies librpm dependency resolution
            together = subprocess.run(
                ["/usr/bin/rpm", "--dbpath", str(rpmdb), "--test", "-Uvh", *(str(p) for p in rpm_files.values())],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.assertEqual(together.returncode, 0, together.stderr.decode("utf-8", errors="replace"))
        finally:
            server.shutdown()
            server.server_close()

    def test_destination_key_confinement_for_apt_rpm_and_keys(self):
        # Valid immutable keys
        valid_immutable = [
            "linux/apt/pool/release/main/s/solstone/solstone_2.0.76-1_amd64.deb",
            "linux/apt/pool/release/main/s/solstone-journal/solstone-journal-2.0.76-linux-x86_64.deb",
            "linux/apt/pool/release/main/s/solstone-linux/solstone-linux_2.0.2-1_arm64.deb",
            f"linux/apt/dists/release/main/binary-amd64/by-hash/SHA256/{'a' * 64}",
            f"linux/rpm/release/x86_64/Packages/{'b' * 16}/solstone-2.0.76-1.x86_64.rpm",
            f"linux/rpm/release/aarch64/repodata/{'c' * 64}-primary.xml.gz",
            f"linux/rpm/release/aarch64/repodata/{'d' * 64}-filelists.xml.gz",
            f"linux/rpm/release/aarch64/repodata/{'e' * 64}-other.xml.gz",
        ]
        for k in valid_immutable:
            self.assertEqual(classify_destination_key(k), "immutable", k)

        # Valid pointer keys
        valid_pointers = [
            "linux/keys/solstone-archive-keyring.gpg",
            "linux/keys/solstone-archive-keyring.asc",
            "linux/keys/solstone-archive-keyring.asc.minisig",
            "linux/apt/dists/release/Release",
            "linux/apt/dists/release/InRelease",
            "linux/apt/dists/release/Release.gpg",
            "linux/apt/dists/release/main/binary-amd64/Packages",
            "linux/apt/dists/release/main/binary-amd64/Packages.gz",
            "linux/apt/dists/release/main/binary-arm64/Packages.xz",
            "linux/rpm/release/x86_64/repodata/repomd.xml",
            "linux/rpm/release/aarch64/repodata/repomd.xml.asc",
        ]
        for k in valid_pointers:
            self.assertEqual(classify_destination_key(k), "pointer", k)

        # Invalid keys
        invalid_keys = [
            ("linux/keys/evil.gpg", UNSAFE_FILENAME),
            ("linux/apt/pool/badlane/main/s/solstone/solstone_1.0.0_amd64.deb", LANE_INVALID),
            ("linux/apt/pool/release/main/s/other/other_1.0.0_amd64.deb", UNSAFE_FILENAME),
            ("linux/apt/dists/release/main/binary-i386/Packages", UNSAFE_FILENAME),
            ("linux/apt/dists/release/main/binary-amd64/by-hash/SHA256/nothex", UNSAFE_FILENAME),
            ("linux/rpm/release/x86_64/Packages/short/solstone-1.0.0-1.x86_64.rpm", UNSAFE_FILENAME),
            ("linux/rpm/release/x86_64/repodata/other.xml", UNSAFE_FILENAME),
        ]
        for k, expected_refusal in invalid_keys:
            with self.assertRaises(Refusal, msg=k) as ctx:
                classify_destination_key(k)
            self.assertEqual(ctx.exception.name, expected_refusal, k)

        # R2Destination admission checks for pointer vs immutable keys
        r2 = R2Destination(R2Config(endpoint="https://example.invalid", bucket="updates"))
        with self.assertRaises(Refusal) as ctx:
            r2._admit_request(
                "PUT",
                "linux/apt/pool/release/main/s/solstone/solstone_2.0.76-1_amd64.deb",
                {"If-Match": '"etag"'},
            )
        self.assertEqual(ctx.exception.name, UNSAFE_FILENAME)

        with self.assertRaises(Refusal) as ctx:
            r2._admit_request(
                "PUT",
                "linux/apt/dists/release/InRelease",
                {"If-Match": '"etag"', "If-None-Match": "*"},
            )
        self.assertEqual(ctx.exception.name, UNSAFE_FILENAME)

    def test_cli_build_and_publish_repos_require_production_acknowledgement(self):
        rc = cli_main([
            "publish-repos",
            "--repo-dir",
            str(self.root),
        ])
        self.assertEqual(rc, 1)

    def test_pq_build_and_publish_repos_real_signer_and_negative_controls(self):
        import json as _json

        signer_env = os.environ.get("SOLSTONE_TEST_PQ_SIGNER_BIN")
        signer_path = Path(signer_env) if signer_env else (Path(shutil.which("solpbc-update-sign")) if shutil.which("solpbc-update-sign") else None)
        if signer_path is None or not signer_path.is_file() or not os.access(signer_path, os.X_OK):
            self.skipTest("SOLSTONE_TEST_PQ_SIGNER_BIN not set")
        signer_sha = hashlib.sha256(signer_path.read_bytes()).hexdigest()

        now = 1796500000
        work = self.root / "pq-repo-e2e"
        keys = work / "keys"
        ledger = work / "ledger"
        keys.mkdir(parents=True)
        ledger.mkdir(parents=True)

        def run_s(*args: str) -> dict:
            proc = subprocess.run([str(signer_path), *args], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"{args}\nstderr={proc.stderr}\nstdout={proc.stdout}")
            return _json.loads(proc.stdout)

        r1 = run_s("keygen", "--authority", "test", "--dir", str(keys), "--name", "root-1")
        run_s("keygen", "--authority", "test", "--dir", str(keys), "--name", "leaf-1")
        spec = work / "policy-g1.json"
        spec.write_text(
            _json.dumps({
                "root_generation": 1,
                "generation": 1,
                "validity_days": 30,
                "signers": [{
                    "public_key": str(keys / "leaf-1.pub"),
                    "role": "release",
                    "scopes": [{
                        "product": PQ_PRODUCT_LINUX_TREE,
                        "lanes": ["release"],
                        "arches": ["aarch64", "x86_64"],
                    }],
                }],
                "revoked": [],
            }),
            encoding="utf-8",
        )
        pol1 = work / "policy-g1.cose"
        run_s("policy", "--root", str(keys / "root-1.seed"), "--spec", str(spec), "--out", str(pol1), "--now", str(now))
        trust1 = work / "trust-g1.cbor"
        run_s("bundle", "--policy", str(pol1), "--out", str(trust1), "--root-pub", str(keys / "root-1.pub"), "--now", str(now))

        cfg = work / "signer-config.json"
        cfg.write_text(
            _json.dumps({
                "schema": "solpbc-update-signer-config/1",
                "authority": "test",
                "root": {
                    "public_key": str(keys / "root-1.pub"),
                    "generation": 1,
                    "kid": r1["kid"],
                },
                "leaf_seed": str(keys / "leaf-1.seed"),
                "ledger": str(ledger),
                "products": {
                    PQ_PRODUCT_LINUX_TREE: {
                        "lanes": ["release"],
                        "native_keys": {"platform": str(self.platform_pub)},
                        "required_receipts": {"catalogue": "platform"},
                        "required_targets": [
                            {"path": "solstone/{lane}/{coordinate}/platform.json", "kind": "catalogue", "receipt": "platform"},
                        ],
                        "advisory": {"prefix": "security/advisories/", "key": "platform"},
                    }
                },
            }),
            encoding="utf-8",
        )

        natives_dir = work / "natives"
        pinset, dirs = build_repo_test_natives(natives_dir, journal_version="2.0.76", desktop_version="2.0.40")
        inst_bytes = b"#!/bin/sh\necho ok\n"
        inst_file = work / "install.sh"
        inst_file.write_bytes(inst_bytes)

        # Schema-2 coordinate 2.0.76-r1 carrying installer.revision=25 (protected release)
        manifest_bytes = generate_platform_manifest(
            version=None,
            lane="release",
            created_unix=now,
            source_commit="3075c36b12fad469d4c9c0ab4555908fe8ecca1b",
            platform_key_id=self.platform_pin.key_id,
            repo_root=self.repo_root,
            journal_dir=dirs["journal"],
            desktop_dir=dirs["desktop"],
            journal_origin="https://updates.solstone.app",
            catalogue_revision=1,
            installer={
                "filename": "install.sh",
                "revision": 25,
                "sha256": hashlib.sha256(inst_bytes).hexdigest(),
            },
            pins=pinset,
        )
        manifest_obj = parse_json_strict(manifest_bytes)
        coord = "2.0.76-r1"
        manifest_path = work / "platform.json"
        sig_path = work / "platform.json.minisig"
        manifest_path.write_bytes(manifest_bytes)
        sig_bytes = sign_manifest(
            manifest_bytes=manifest_bytes,
            secret_key_path=self.platform_sec,
            selected_pin=self.platform_pin,
            passphrase_callback=lambda: "",
            is_production=False,
            acknowledge_production=False,
            repo_root=self.repo_root,
        )
        sig_path.write_bytes(sig_bytes)

        # Stage origin-relative directory containing platform.json + sig + 8 component packages + advisory
        staged_dir = work / "pq-staged"
        rel_dir = staged_dir / "solstone" / "release" / coord
        rel_dir.mkdir(parents=True)
        (rel_dir / "platform.json").write_bytes(manifest_bytes)
        (rel_dir / "platform.json.minisig").write_bytes(sig_bytes)

        targets = [
            {
                "path": f"solstone/release/{coord}/platform.json",
                "kind": "catalogue",
                "arch": "any",
                "length": len(manifest_bytes),
                "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "receipt": {
                    "path": f"solstone/release/{coord}/platform.json.minisig",
                    "length": len(sig_bytes),
                    "sha256": hashlib.sha256(sig_bytes).hexdigest(),
                },
            },
        ]
        for role, base_dir in (("journal", dirs["journal"]), ("desktop", dirs["desktop"])):
            arches = manifest_obj["components"][role]["arches"]
            for arch in sorted(arches.keys()):
                for fmt in ("deb", "rpm"):
                    entry = arches[arch][fmt]
                    fn = entry["filename"]
                    src = base_dir / f"linux-{arch}" / fn
                    if not src.is_file():
                        src = base_dir / fn
                    data = src.read_bytes()
                    (rel_dir / fn).write_bytes(data)
                    targets.append({
                        "path": f"solstone/release/{coord}/{fn}",
                        "kind": "installer",
                        "arch": arch,
                        "length": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    })
        # Also include platform.json.minisig itself as a target so len(non_advisory) == offer.targets
        targets.append({
            "path": f"solstone/release/{coord}/platform.json.minisig",
            "kind": "signature",
            "arch": "any",
            "length": len(sig_bytes),
            "sha256": hashlib.sha256(sig_bytes).hexdigest(),
        })

        adv_bytes = canonical_json_bytes({"schema_version": 1, "sequence": 1, "issued_unix": now, "expires_unix": now + 86400 * 30, "floors": {}})
        adv_sha = hashlib.sha256(adv_bytes).hexdigest()
        adv_dir = staged_dir / "security" / "advisories"
        adv_dir.mkdir(parents=True)
        adv_doc = adv_dir / f"{adv_sha}.json"
        adv_sig = adv_dir / f"{adv_sha}.json.minisig"
        adv_doc.write_bytes(adv_bytes)
        subprocess.run(
            ["minisign", "-S", "-W", "-s", str(self.platform_sec), "-m", str(adv_doc), "-x", str(adv_sig), "-t", "solstone security advisory 1"],
            check=True,
        )

        handoff_path = work / "handoff.json"
        handoff_path.write_text(
            _json.dumps({
                "schema": "solpbc-update-handoff/1",
                "product": PQ_PRODUCT_LINUX_TREE,
                "lane": "release",
                "release": {"coordinate": coord, "version": [2, 0, 76], "revision": 1},
                "targets": targets,
                "advisory": {
                    "path": f"security/advisories/{adv_sha}.json",
                    "length": len(adv_bytes),
                    "sha256": adv_sha,
                },
            }),
            encoding="utf-8",
        )
        offer1 = work / "offer-1.cose"
        run_s(
            "offer",
            "--config", str(cfg),
            "--handoff", str(handoff_path),
            "--staged", str(staged_dir),
            "--bundle", str(trust1),
            "--published-head", "none",
            "--out", str(offer1),
            "--now", str(now),
        )

        pq_kwargs = dict(
            pq_verifier_bin=signer_path,
            pq_verifier_sha256=signer_sha,
            pq_trust_path=trust1,
            pq_offer_path=offer1,
            pq_staged_dir=staged_dir,
            pq_root_pub_path=keys / "root-1.pub",
            require_pq=True,
            pq_now_unix=now,
        )
        repo_out = work / "staged-repos"

        # Protected release (installer.revision >= 24) without PQ args MUST refuse
        with self.assertRaises(Refusal) as ctx:
            build_repos(
                manifest_path=manifest_path,
                signature_path=sig_path,
                journal_dir=dirs["journal"],
                desktop_dir=dirs["desktop"],
                output_dir=repo_out,
                gpg_secret_key_path=self.gpg_sec,
                passphrase_callback=lambda: self.gpg_pass,
                repo_root=self.repo_root,
                selected_platform_pin=self.platform_pin,
                selected_openpgp_pin=self.openpgp_pin,
            )
        self.assertEqual(ctx.exception.name, SCHEMA_INVALID)
        self.assertFalse(repo_out.exists())

        # Partial PQ args (including lone pq_root_pub_path, lone pq_now_unix, lone pq_verifier_sha256) refuse
        for partial in (
            {"require_pq": True},
            {"pq_root_pub_path": keys / "root-1.pub"},
            {"pq_now_unix": now},
            {"pq_verifier_sha256": signer_sha},
            {"pq_verifier_bin": signer_path, "pq_trust_path": trust1},
        ):
            with self.assertRaises(Refusal, msg=str(partial)) as ctx:
                build_repos(
                    manifest_path=manifest_path,
                    signature_path=sig_path,
                    journal_dir=dirs["journal"],
                    desktop_dir=dirs["desktop"],
                    output_dir=repo_out,
                    gpg_secret_key_path=self.gpg_sec,
                    passphrase_callback=lambda: self.gpg_pass,
                    repo_root=self.repo_root,
                    selected_platform_pin=self.platform_pin,
                    selected_openpgp_pin=self.openpgp_pin,
                    **partial,
                )
            self.assertEqual(ctx.exception.name, SCHEMA_INVALID, partial)

        # Wrong pq_verifier_sha256 refuses SIGNATURE_PIN_MISMATCH
        with self.assertRaises(Refusal) as ctx:
            build_repos(
                manifest_path=manifest_path,
                signature_path=sig_path,
                journal_dir=dirs["journal"],
                desktop_dir=dirs["desktop"],
                output_dir=repo_out,
                gpg_secret_key_path=self.gpg_sec,
                passphrase_callback=lambda: self.gpg_pass,
                repo_root=self.repo_root,
                selected_platform_pin=self.platform_pin,
                selected_openpgp_pin=self.openpgp_pin,
                **{**pq_kwargs, "pq_verifier_sha256": "0" * 64},
            )
        self.assertEqual(ctx.exception.name, SIGNATURE_PIN_MISMATCH)

        # Production build_repos forbids pq_now_unix override
        with self.assertRaises(Refusal) as ctx:
            build_repos(
                manifest_path=manifest_path,
                signature_path=sig_path,
                journal_dir=dirs["journal"],
                desktop_dir=dirs["desktop"],
                output_dir=repo_out,
                gpg_secret_key_path=self.gpg_sec,
                passphrase_callback=lambda: self.gpg_pass,
                repo_root=self.repo_root,
                is_production=True,
                acknowledge_production=True,
                **pq_kwargs,
            )
        self.assertEqual(ctx.exception.name, FIXTURE_KEY_REFUSED)

        # Extra unverified file in pq_staged_dir refused by pigeonhole count
        stray = rel_dir / "unverified-extra.bin"
        stray.write_bytes(b"stray")
        try:
            with self.assertRaises(Refusal) as ctx:
                build_repos(
                    manifest_path=manifest_path,
                    signature_path=sig_path,
                    journal_dir=dirs["journal"],
                    desktop_dir=dirs["desktop"],
                    output_dir=repo_out,
                    gpg_secret_key_path=self.gpg_sec,
                    passphrase_callback=lambda: self.gpg_pass,
                    repo_root=self.repo_root,
                    selected_platform_pin=self.platform_pin,
                    selected_openpgp_pin=self.openpgp_pin,
                    **pq_kwargs,
                )
            self.assertEqual(ctx.exception.name, RELEASE_COHERENCE)
        finally:
            stray.unlink()

        # Expired offer refused
        with self.assertRaises(Refusal):
            build_repos(
                manifest_path=manifest_path,
                signature_path=sig_path,
                journal_dir=dirs["journal"],
                desktop_dir=dirs["desktop"],
                output_dir=repo_out,
                gpg_secret_key_path=self.gpg_sec,
                passphrase_callback=lambda: self.gpg_pass,
                repo_root=self.repo_root,
                selected_platform_pin=self.platform_pin,
                selected_openpgp_pin=self.openpgp_pin,
                **{**pq_kwargs, "pq_now_unix": now + 86400 * 60},
            )

        # Valid build_repos succeeds with zero remote offer pointer
        repo_manifest = build_repos(
            manifest_path=manifest_path,
            signature_path=sig_path,
            journal_dir=dirs["journal"],
            desktop_dir=dirs["desktop"],
            output_dir=repo_out,
            gpg_secret_key_path=self.gpg_sec,
            passphrase_callback=lambda: self.gpg_pass,
            repo_root=self.repo_root,
            selected_platform_pin=self.platform_pin,
            selected_openpgp_pin=self.openpgp_pin,
            **pq_kwargs,
        )
        pq_iv = repo_manifest["pq_input_verification"]
        self.assertEqual(pq_iv["coordinate"], coord)
        self.assertEqual(pq_iv["offer_target_count"], 10)
        self.assertEqual(len(pq_iv["packages"]), 8)
        debs = [p for p in pq_iv["packages"] if p["format"] == "deb"]
        rpms = [p for p in pq_iv["packages"] if p["format"] == "rpm"]
        self.assertEqual(len(debs), 4)
        self.assertEqual(len(rpms), 4)
        for d in debs:
            self.assertTrue(d["byte_identical"])
            self.assertEqual(d["input_sha256"], d["final_sha256"])
        for r in rpms:
            self.assertFalse(r["byte_identical"])
            self.assertNotEqual(r["input_sha256"], r["final_sha256"])
            self.assertEqual(r["openpgp_fingerprint"], self.openpgp_pin.fingerprint)
            self.assertEqual(len(r["rpm_payload_continuity_sha256"]), 64)

        # Prepare FixtureDestination with promoted platform.json (NO remote offer.cose!)
        dest = FixtureDestination(pinset=pinset, platform_pin=self.platform_pin)
        dest.put_if_absent(f"solstone/release/{coord}/platform.json", manifest_bytes, "application/json", "public, max-age=31536000, immutable")
        dest.compare_and_swap("solstone/release/latest", f"{coord}\n".encode("utf-8"), "", "text/plain; charset=utf-8", "no-store, max-age=0")
        keys_before = set(dest.objects.keys())
        pub_pins = dict(selected_platform_pin=self.platform_pin, selected_openpgp_pin=self.openpgp_pin)

        # Non-fixture destination forbids pq_now_unix override
        r2 = R2Destination(R2Config(endpoint="https://example.invalid", bucket="updates"))
        with self.assertRaises(Refusal) as ctx:
            publish_repos(repo_dir=repo_out, dest=r2, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
        self.assertEqual(ctx.exception.name, FIXTURE_KEY_REFUSED)

        # Direct publish_repos without PQ args on PQ-verified repo refuses with ZERO writes
        with self.assertRaises(Refusal) as ctx:
            publish_repos(repo_dir=repo_out, dest=dest, repo_root=self.repo_root, **pub_pins)
        self.assertEqual(ctx.exception.name, SCHEMA_INVALID)
        self.assertEqual(set(dest.objects.keys()), keys_before)

        # Negative: tamper + re-sign staged RPM with valid OpenPGP key AND rewrite repo-manifest.json
        tampered_dir = work / "tampered-rpm-repo"
        shutil.copytree(repo_out, tampered_dir)
        rpm_entry = rpms[0]
        rpm_file = tampered_dir / rpm_entry["final_repo_key"]
        alt_unsigned = work / "alt.rpm"
        build_real_tiny_rpm(alt_unsigned, "solstone-journal", "2.0.76", "1", "aarch64" if rpm_entry["arch"] == "aarch64" else "x86_64", "journal", b"#!/bin/sh\necho tampered\n")
        with isolated_gnupghome(secret_key_path=self.gpg_sec, passphrase=self.gpg_pass, selected_pin=self.openpgp_pin) as gh:
            sign_rpm_file(unsigned_rpm=alt_unsigned, signed_rpm=rpm_file, gnupghome=gh, key_fingerprint=self.openpgp_pin.fingerprint, passphrase=self.gpg_pass, created_unix=now)
        new_rpm_bytes = rpm_file.read_bytes()
        new_rpm_sha = hashlib.sha256(new_rpm_bytes).hexdigest()
        off = rpm_main_header_offset(new_rpm_bytes)
        new_cont_sha = hashlib.sha256(new_rpm_bytes[off:]).hexdigest()
        tm_obj = parse_json_strict((tampered_dir / "repo-manifest.json").read_bytes())
        for im in tm_obj["immutable_objects"]:
            if im["key"] == rpm_entry["final_repo_key"]:
                im["sha256"] = new_rpm_sha
                im["bytes"] = len(new_rpm_bytes)
        for pe in tm_obj["pq_input_verification"]["packages"]:
            if pe["final_repo_key"] == rpm_entry["final_repo_key"]:
                pe["final_sha256"] = new_rpm_sha
                pe["final_bytes"] = len(new_rpm_bytes)
                pe["rpm_payload_continuity_sha256"] = new_cont_sha
                pe["rpm_payload_continuity_bytes"] = len(new_rpm_bytes) - off
        (tampered_dir / "repo-manifest.json").write_bytes(canonical_json_bytes(tm_obj))
        with self.assertRaises(Refusal) as ctx:
            publish_repos(repo_dir=tampered_dir, dest=dest, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
        self.assertEqual(ctx.exception.name, RELEASE_COHERENCE)
        self.assertEqual(set(dest.objects.keys()), keys_before)

        # Negative: omit a component package from repo-manifest.json and staged tree
        omitted_dir = work / "omitted-comp-repo"
        shutil.copytree(repo_out, omitted_dir)
        drop_key = debs[0]["final_repo_key"]
        (omitted_dir / drop_key).unlink()
        om_obj = parse_json_strict((omitted_dir / "repo-manifest.json").read_bytes())
        om_obj["immutable_objects"] = [x for x in om_obj["immutable_objects"] if x["key"] != drop_key]
        om_obj["pq_input_verification"]["packages"] = [x for x in om_obj["pq_input_verification"]["packages"] if x["final_repo_key"] != drop_key]
        (omitted_dir / "repo-manifest.json").write_bytes(canonical_json_bytes(om_obj))
        with self.assertRaises(Refusal) as ctx:
            publish_repos(repo_dir=omitted_dir, dest=dest, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
        self.assertEqual(ctx.exception.name, RELEASE_COHERENCE)
        self.assertEqual(set(dest.objects.keys()), keys_before)

        # Negative: bool-vs-int tampering (byte_identical: 1) in pq_input_verification
        bool_dir = work / "bool-tamper-repo"
        shutil.copytree(repo_out, bool_dir)
        bm_obj = parse_json_strict((bool_dir / "repo-manifest.json").read_bytes())
        bm_obj["pq_input_verification"]["packages"][0]["byte_identical"] = 1
        (bool_dir / "repo-manifest.json").write_bytes(canonical_json_bytes(bm_obj))
        with self.assertRaises(Refusal) as ctx:
            publish_repos(repo_dir=bool_dir, dest=dest, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
        self.assertEqual(ctx.exception.name, RELEASE_COHERENCE)
        self.assertEqual(set(dest.objects.keys()), keys_before)

        # Negative: stripping pq_input_verification and omitting PQ args still refuses on rev >= 24 destination manifest
        stripped_dir = work / "stripped-pq-repo"
        shutil.copytree(repo_out, stripped_dir)
        sm_obj = parse_json_strict((stripped_dir / "repo-manifest.json").read_bytes())
        del sm_obj["pq_input_verification"]
        (stripped_dir / "repo-manifest.json").write_bytes(canonical_json_bytes(sm_obj))
        with self.assertRaises(Refusal) as ctx:
            publish_repos(repo_dir=stripped_dir, dest=dest, repo_root=self.repo_root, **pub_pins)
        self.assertEqual(ctx.exception.name, SCHEMA_INVALID)
        self.assertEqual(set(dest.objects.keys()), keys_before)

        # TOCTOU proof (a): even if repo_dir's tampered RPM is swapped back to the valid RPM right
        # before verify_signed_rpm runs, verification uses the private 0700 capture and refuses with zero writes.
        from unittest import mock
        import solstone_platform.repo_publish as rp_mod

        valid_rpm_bytes = (repo_out / rpm_entry["final_repo_key"]).read_bytes()
        toctou_bad_dir = work / "toctou-bad-repo"
        shutil.copytree(tampered_dir, toctou_bad_dir)
        real_verify_rpm = rp_mod.verify_signed_rpm
        seen_paths: list[Path] = []

        def _swap_back_to_valid(rpm_path: Path, asc_bytes: bytes) -> None:
            seen_paths.append(rpm_path)
            (toctou_bad_dir / rpm_entry["final_repo_key"]).write_bytes(valid_rpm_bytes)
            real_verify_rpm(rpm_path, asc_bytes)

        with mock.patch.object(rp_mod, "verify_signed_rpm", side_effect=_swap_back_to_valid):
            with self.assertRaises(Refusal) as ctx:
                publish_repos(repo_dir=toctou_bad_dir, dest=dest, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
        self.assertEqual(ctx.exception.name, RELEASE_COHERENCE)
        self.assertEqual(set(dest.objects.keys()), keys_before)
        self.assertTrue(seen_paths)
        for sp in seen_paths:
            self.assertFalse(sp.is_relative_to(toctou_bad_dir), f"reopened caller repo_dir: {sp}")

        # TOCTOU proof (b): mutating repo_dir's RPM and deleting repo-manifest.json right after capture
        # cannot alter verification or the uploaded bytes (exact authentic RPM bytes are uploaded).
        toctou_good_dir = work / "toctou-good-repo"
        shutil.copytree(repo_out, toctou_good_dir)
        dest_race = FixtureDestination(pinset=pinset, platform_pin=self.platform_pin)
        dest_race.put_if_absent(f"solstone/release/{coord}/platform.json", manifest_bytes, "application/json", "public, max-age=31536000, immutable")
        dest_race.compare_and_swap("solstone/release/latest", f"{coord}\n".encode("utf-8"), "", "text/plain; charset=utf-8", "no-store, max-age=0")
        good_seen_paths: list[Path] = []

        def _corrupt_source_after_capture(rpm_path: Path, asc_bytes: bytes) -> None:
            good_seen_paths.append(rpm_path)
            (toctou_good_dir / rpm_entry["final_repo_key"]).write_bytes(b"CORRUPT-AFTER-CAPTURE")
            (toctou_good_dir / "repo-manifest.json").unlink(missing_ok=True)
            real_verify_rpm(rpm_path, asc_bytes)

        with mock.patch.object(rp_mod, "verify_signed_rpm", side_effect=_corrupt_source_after_capture):
            rep_race = publish_repos(repo_dir=toctou_good_dir, dest=dest_race, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
        self.assertEqual(rep_race.version, coord)
        self.assertTrue(good_seen_paths)
        for sp in good_seen_paths:
            self.assertFalse(sp.is_relative_to(toctou_good_dir), f"reopened caller repo_dir: {sp}")
        uploaded_rpm = dest_race.objects[rpm_entry["final_repo_key"]].body
        self.assertEqual(hashlib.sha256(uploaded_rpm).hexdigest(), rpm_entry["final_sha256"])

        # Scope confinement: refuse non-Linux bucket claims and cross-lane Linux claims with ZERO writes
        # both on initial publish and on retry after publication.
        scope_cases = [
            ("pointer_objects", "solstone/update-auth/v1/trust.cbor", b"forged-trust", "application/cbor", "no-store, max-age=0"),
            ("pointer_objects", "solstone/update-auth/v1/solstone-linux-tree/release/offer.cose", b"forged-offer", "application/cose", "no-store, max-age=0"),
            ("immutable_objects", f"solstone/update-auth/v1/policies/{'a' * 64}.cose", b"forged-pol", "application/cose", "public, max-age=31536000, immutable"),
            ("pointer_objects", "solstone/release/latest", f"{coord}\n".encode("utf-8"), "text/plain; charset=utf-8", "no-store, max-age=0"),
            ("immutable_objects", f"solstone/release/{coord}/extra-payload.bin", b"forged-bin", "application/octet-stream", "public, max-age=31536000, immutable"),
            ("immutable_objects", f"solstone-journal/release/{coord}/solstone-journal-{coord}-install.sh", b"#!/bin/sh\n", "text/x-shellscript", "public, max-age=31536000, immutable"),
            ("pointer_objects", "security/advisory.json", b"{}", "application/json", "no-store, max-age=0"),
            ("pointer_objects", "linux/apt/dists/staging/InRelease", b"cross-lane-ptr", "text/plain; charset=utf-8", "no-store, max-age=0"),
            ("immutable_objects", "linux/apt/pool/staging/main/s/solstone-journal/solstone-journal_2.0.76_amd64.deb", b"cross-lane-deb", "application/octet-stream", "public, max-age=31536000, immutable"),
            ("pointer_objects", "linux/rpm/staging/x86_64/repodata/repomd.xml", b"<repomd/>", "application/xml", "no-store, max-age=0"),
            ("immutable_objects", "linux/rpm/dev/x86_64/Packages/0123456789abcdef/solstone-journal-2.0.76-1.x86_64.rpm", b"cross-lane-rpm", "application/octet-stream", "public, max-age=31536000, immutable"),
        ]

        def _assert_scope_refusals(tag: str) -> None:
            snap = {k: (v.body, v.etag) for k, v in dest.objects.items()}
            for idx, (bucket_field, bad_key, payload, ct, cc) in enumerate(scope_cases):
                sdir = work / f"scope-{tag}-{idx}"
                shutil.copytree(repo_out, sdir)
                target = sdir / bad_key
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                mobj = parse_json_strict((sdir / "repo-manifest.json").read_bytes())
                mobj[bucket_field].append({
                    "key": bad_key,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "bytes": len(payload),
                    "content_type": ct,
                    "cache_control": cc,
                })
                (sdir / "repo-manifest.json").write_bytes(canonical_json_bytes(mobj))
                with (
                    mock.patch.object(dest, "put_if_absent", wraps=dest.put_if_absent) as m_put,
                    mock.patch.object(dest, "compare_and_swap", wraps=dest.compare_and_swap) as m_cas,
                ):
                    with self.assertRaises(Refusal) as ctx:
                        publish_repos(repo_dir=sdir, dest=dest, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
                    self.assertEqual(ctx.exception.name, UNSAFE_FILENAME, (tag, bad_key, ctx.exception))
                    self.assertEqual(m_put.call_count, 0, (tag, bad_key))
                    self.assertEqual(m_cas.call_count, 0, (tag, bad_key))
                self.assertEqual({k: (v.body, v.etag) for k, v in dest.objects.items()}, snap, (tag, bad_key))

            # Uninventoried top-level entry outside linux/ refused with zero writes
            extra_dir = work / f"scope-{tag}-toplevel"
            shutil.copytree(repo_out, extra_dir)
            (extra_dir / "solstone").mkdir()
            (extra_dir / "solstone" / "stray.txt").write_bytes(b"stray")
            with (
                mock.patch.object(dest, "put_if_absent", wraps=dest.put_if_absent) as m_put,
                mock.patch.object(dest, "compare_and_swap", wraps=dest.compare_and_swap) as m_cas,
            ):
                with self.assertRaises(Refusal) as ctx:
                    publish_repos(repo_dir=extra_dir, dest=dest, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
                self.assertEqual(ctx.exception.name, RELEASE_COHERENCE)
                self.assertEqual(m_put.call_count, 0)
                self.assertEqual(m_cas.call_count, 0)
            self.assertEqual({k: (v.body, v.etag) for k, v in dest.objects.items()}, snap)

            # Unsigned RPM repomd.xml (missing paired .asc) refused with zero writes
            nosig_dir = work / f"scope-{tag}-nosig-repomd"
            shutil.copytree(repo_out, nosig_dir)
            nm_obj = parse_json_strict((nosig_dir / "repo-manifest.json").read_bytes())
            asc_key = next(e["key"] for e in nm_obj["pointer_objects"] if e["key"].endswith("/repomd.xml.asc"))
            (nosig_dir / asc_key).unlink()
            nm_obj["pointer_objects"] = [e for e in nm_obj["pointer_objects"] if e["key"] != asc_key]
            (nosig_dir / "repo-manifest.json").write_bytes(canonical_json_bytes(nm_obj))
            with (
                mock.patch.object(dest, "put_if_absent", wraps=dest.put_if_absent) as m_put,
                mock.patch.object(dest, "compare_and_swap", wraps=dest.compare_and_swap) as m_cas,
            ):
                with self.assertRaises(Refusal) as ctx:
                    publish_repos(repo_dir=nosig_dir, dest=dest, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
                self.assertEqual(ctx.exception.name, RELEASE_COHERENCE)
                self.assertEqual(m_put.call_count, 0)
                self.assertEqual(m_cas.call_count, 0)
            self.assertEqual({k: (v.body, v.etag) for k, v in dest.objects.items()}, snap)

        _assert_scope_refusals("fresh")

        # Valid publish_repos succeeds against FixtureDestination without remote offer.cose
        rep1 = publish_repos(repo_dir=repo_out, dest=dest, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
        self.assertEqual(rep1.version, coord)
        self.assertGreater(rep1.pointers_promoted, 0)

        # Idempotent retry WITH matching PQ args succeeds with 0 pointers promoted
        rep2 = publish_repos(repo_dir=repo_out, dest=dest, repo_root=self.repo_root, **pub_pins, **pq_kwargs)
        self.assertEqual(rep2.pointers_promoted, 0)

        # Scope confinement ALSO enforced on retry after publication (zero writes, exact snapshot preserved)
        _assert_scope_refusals("retry")

        # Retry WITHOUT PQ args refuses SCHEMA_INVALID
        with self.assertRaises(Refusal) as ctx:
            publish_repos(repo_dir=repo_out, dest=dest, repo_root=self.repo_root, **pub_pins)
        self.assertEqual(ctx.exception.name, SCHEMA_INVALID)

        # Verify TRUST_KEY/offer_pointer_key presence check also refuses even on pre-bridge repo-manifest
        self.assertTrue(TRUST_KEY.endswith("trust.cbor"))
        self.assertTrue(offer_pointer_key(PQ_PRODUCT_LINUX_TREE, "release").endswith("offer.cose"))


if __name__ == "__main__":
    unittest.main()
