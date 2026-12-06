# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Tests for ML-DSA-65 destination confinement, handoff builder, publish ordering, and renewal."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from solstone_platform.cli import main as cli_main
from solstone_platform.destination import ResultStatus
from solstone_platform.generate import generate_platform_manifest
from solstone_platform.pins import UPDATE_PQ_ROOT_BYTES
from solstone_platform.pq_auth import (
    ADVISORY_DOC_KEY,
    ADVISORY_SIG_KEY,
    CT_ADVISORY_SIG,
    CT_CBOR,
    CT_COSE,
    CT_JSON,
    IMMUTABLE_CACHE_CONTROL,
    POINTER_CACHE_CONTROL,
    PQ_PRODUCT_LINUX_TREE,
    TRUST_KEY,
    advisory_immutable_doc_key,
    advisory_immutable_sig_key,
    build_pq_handoff,
    offer_immutable_key,
    offer_pointer_key,
    policy_key,
    publish_pq_renewal,
    sha256_hex,
    transition_key,
)
from solstone_platform.publish import _snapshot_prepared_inventory, publish_release
from solstone_platform.r2 import R2Config, R2Destination, classify_destination_key
from solstone_platform.refusals import (
    FIXTURE_KEY_REFUSED,
    LANE_INVALID,
    PUBLISH_INDETERMINATE,
    RELEASE_COHERENCE,
    ROLLBACK_REFUSED,
    SAME_VERSION_DIFFERENT_BYTES,
    SCHEMA_INVALID,
    SIGNATURE_PIN_MISMATCH,
    UNSAFE_FILENAME,
    Refusal,
)
from solstone_platform.sign import ephemeral_keypair, sign_manifest
from solstone_platform.testdest import FixtureDestination, StoredObject
from tools.fixture_builder import build_tiny_natives

REPO_ROOT = Path(__file__).resolve().parent.parent
HEX64_A = "a" * 64
HEX64_B = "b" * 64


def _write_fake_pq_verifier(path: Path) -> Path:
    """Create a deterministic JSON-envelope verifier stub matching the external CLI contract."""
    script = f"""#!{sys.executable}
import hashlib
import json
from pathlib import Path
import sys


def refuse(code: str, detail: str) -> None:
    sys.stderr.write(f"refused: {{code}}: {{detail}}\\n")
    sys.exit(1)


def parse_args(argv):
    flags = {{}}
    i = 0
    while i < len(argv):
        tok = argv[i]
        if not tok.startswith("--") or i + 1 >= len(argv):
            sys.exit(2)
        flags.setdefault(tok[2:], []).append(argv[i + 1])
        i += 2
    return flags


def one(flags, key, req=True):
    vals = flags.get(key)
    if not vals:
        if req:
            sys.exit(2)
        return None
    return vals[0]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(p: Path, code: str):
    try:
        return json.loads(p.read_bytes().decode("utf-8"))
    except Exception as err:
        refuse(code, str(err))


def bundle_bytes(policy_bytes: bytes, transition_bytes: list[bytes]) -> bytes:
    obj = {{
        "v": 1,
        "policy": policy_bytes.decode("utf-8"),
        "transitions": [t.decode("utf-8") for t in transition_bytes],
    }}
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def verify_bundle(root_pub: Path, bundle_path: Path, now):
    root_kid = sha(root_pub.read_bytes())
    b = load_json(bundle_path, "bundle-decode")
    pol = json.loads(b["policy"])
    if pol.get("root_kid") != root_kid:
        refuse("policy-root", "root kid mismatch")
    if now is not None and now >= pol.get("expires", 0):
        refuse("policy-expired", "policy expired")
    return root_kid, pol


def verify_offer(offer_path: Path, pol: dict, product: str, lane: str, now):
    o = load_json(offer_path, "offer-decode")
    if o.get("product") != product or o.get("lane") != lane:
        refuse("offer-scope", "product or lane mismatch")
    if o.get("signer") not in pol.get("signers", []):
        refuse("signer-unknown", "signer not authorized by policy")
    if now is not None and now >= o.get("expires", 0):
        refuse("expired", "offer expired")
    if o.get("bad_sig"):
        refuse("signature", "invalid signature")
    return o


def main():
    cmd = sys.argv[1]
    flags = parse_args(sys.argv[2:])
    now_raw = one(flags, "now", req=False)
    now = int(now_raw) if now_raw is not None else None

    if cmd == "bundle":
        pol_b = Path(one(flags, "policy")).read_bytes()
        trans_b = [Path(t).read_bytes() for t in flags.get("transition", [])]
        out_p = Path(one(flags, "out"))
        raw = bundle_bytes(pol_b, trans_b)
        out_p.write_bytes(raw)
        if one(flags, "root-pub", req=False):
            verify_bundle(Path(one(flags, "root-pub")), out_p, now)
        print(json.dumps({{"result": "bundled", "sha256": sha(raw)}}))
        return

    if cmd == "verify":
        root_pub = Path(one(flags, "root-pub"))
        bundle_p = Path(one(flags, "bundle"))
        root_kid, pol = verify_bundle(root_pub, bundle_p, now)
        rep = {{
            "result": "accepted",
            "root_generation": pol.get("root_generation", 1),
            "root_kid": root_kid,
            "policy_generation": pol["generation"],
            "policy_expires": pol["expires"],
            "signers": pol.get("signers", []),
        }}
        offer_raw = one(flags, "offer", req=False)
        if offer_raw is not None:
            o = verify_offer(Path(offer_raw), pol, one(flags, "product"), one(flags, "lane"), now)
            staged_raw = one(flags, "staged", req=False)
            if staged_raw is not None:
                staged = Path(staged_raw)
                items = list(o["targets"]) + list(o.get("advisories", []))
                for item in items:
                    fp = staged / item["path"]
                    if not fp.is_file():
                        refuse("io", f"missing staged file: {{item['path']}}")
                    data = fp.read_bytes()
                    if len(data) != item["length"] or sha(data) != item["sha256"]:
                        refuse("staged-mismatch", f"digest mismatch for {{item['path']}}")
                rep["bytes"] = "all targets match"
            advs = o.get("advisories", [])
            rep["offer"] = {{
                "sequence": o["sequence"],
                "coordinate": o["release"]["coordinate"],
                "expires": o["expires"],
                "targets": len(o["targets"]),
                "advisory_sequence": advs[0]["sequence"] if advs else None,
            }}
        print(json.dumps(rep))
        return

    if cmd == "promote-check":
        root_pub = Path(one(flags, "root-pub"))
        bundle_p = Path(one(flags, "bundle"))
        product = one(flags, "product")
        lane = one(flags, "lane")
        cand_p = Path(one(flags, "candidate"))
        cur_arg = one(flags, "current")
        _, pol = verify_bundle(root_pub, bundle_p, now)
        cand_bytes = cand_p.read_bytes()
        cand_sha = sha(cand_bytes)
        c = verify_offer(cand_p, pol, product, lane, now)
        if cur_arg == "none":
            print(json.dumps({{
                "result": "promote",
                "expected_previous": None,
                "candidate_sha256": cand_sha,
                "sequence": c["sequence"],
            }}))
            return
        cur_bytes = Path(cur_arg).read_bytes()
        cur_sha = sha(cur_bytes)
        if cur_bytes == cand_bytes:
            print(json.dumps({{
                "result": "noop",
                "expected_previous": cur_sha,
                "candidate_sha256": cand_sha,
                "sequence": c["sequence"],
            }}))
            return
        cur = load_json(Path(cur_arg), "offer-decode")
        if cur.get("product") != product or cur.get("lane") != lane:
            refuse("head-scope", "current pointer holds another scope")
        if c["sequence"] <= cur["sequence"]:
            refuse(
                "promotion-backward",
                f"candidate sequence {{c['sequence']}} is not above current {{cur['sequence']}}",
            )
        ck = (tuple(c["release"]["version"]), c["release"]["revision"])
        rk = (tuple(cur["release"]["version"]), cur["release"]["revision"])
        if ck < rk:
            refuse(
                "promotion-backward",
                f"candidate {{c['release']['coordinate']}} is lower than current {{cur['release']['coordinate']}}",
            )
        print(json.dumps({{
            "result": "promote",
            "expected_previous": cur_sha,
            "candidate_sha256": cand_sha,
            "sequence": c["sequence"],
            "previous_sequence": cur["sequence"],
            "previous_authentication": "current-policy",
        }}))
        return

    sys.exit(2)


if __name__ == "__main__":
    main()
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def _sign_advisory(root: Path, sec_path: Path, seq: int, expires_unix: int = 1900000000) -> tuple[Path, Path, bytes, bytes]:
    doc = {
        "schema_version": 1,
        "sequence": seq,
        "issued_unix": 1700000000 + seq,
        "expires_unix": expires_unix,
        "journal": {"linux": {"fixed_in": "2.0.1", "notes": "https://solstone.app/security"}},
        "clients": {},
    }
    doc_bytes = (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    doc_path = root / f"advisory-{seq}.json"
    sig_path = root / f"advisory-{seq}.json.minisig"
    doc_path.write_bytes(doc_bytes)
    subprocess.run(
        [
            "minisign",
            "-S",
            "-s",
            str(sec_path),
            "-m",
            str(doc_path),
            "-x",
            str(sig_path),
            "-t",
            f"solstone security advisory {seq}",
        ],
        input=b"\n",
        capture_output=True,
        check=True,
    )
    return doc_path, sig_path, doc_bytes, sig_path.read_bytes()


def _make_fake_trust(root: Path, root_kid: str, gen: int, signers: list[str], *, transitions: list[bytes] | None = None, expires: int = 1900000000) -> tuple[Path, Path, list[Path]]:
    pol_obj = {
        "root_generation": 1,
        "root_kid": root_kid,
        "generation": gen,
        "expires": expires,
        "signers": signers,
    }
    pol_bytes = json.dumps(pol_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pol_path = root / f"policy-g{gen}.cose"
    pol_path.write_bytes(pol_bytes)
    t_paths: list[Path] = []
    t_list = transitions or []
    for idx, tb in enumerate(t_list):
        tp = root / f"transition-g{gen}-{idx}.cbor"
        tp.write_bytes(tb)
        t_paths.append(tp)
    bundle_obj = {
        "v": 1,
        "policy": pol_bytes.decode("utf-8"),
        "transitions": [tb.decode("utf-8") for tb in t_list],
    }
    trust_path = root / f"trust-g{gen}.cbor"
    trust_path.write_bytes(json.dumps(bundle_obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return trust_path, pol_path, t_paths


def _make_fake_offer(
    out_path: Path,
    handoff: dict,
    *,
    sequence: int,
    signer: str = "leaf-1",
    expires: int = 1900000000,
    advisory_sequence: int | None = None,
    targets_override: list[dict] | None = None,
    coordinate_override: str | None = None,
    bad_sig: bool = False,
) -> Path:
    targets = targets_override if targets_override is not None else [
        {k: t[k] for k in ("path", "kind", "arch", "length", "sha256")}
        for t in handoff["targets"]
    ]
    advisories = []
    if "advisory" in handoff and advisory_sequence is not None:
        adv = handoff["advisory"]
        advisories.append({
            "path": adv["path"],
            "length": adv["length"],
            "sha256": adv["sha256"],
            "sequence": advisory_sequence,
        })
    release = dict(handoff["release"])
    if coordinate_override is not None:
        release["coordinate"] = coordinate_override
    offer_obj = {
        "product": handoff["product"],
        "lane": handoff["lane"],
        "sequence": sequence,
        "signer": signer,
        "expires": expires,
        "release": release,
        "targets": targets,
        "advisories": advisories,
        "bad_sig": bad_sig,
    }
    out_path.write_bytes(json.dumps(offer_obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return out_path


class TestPQKeyConfinement(unittest.TestCase):
    def test_valid_pq_and_advisory_and_journal_native_keys(self):
        self.assertEqual(classify_destination_key("solstone/update-auth/v1/trust.cbor"), "pointer")
        self.assertEqual(classify_destination_key(f"solstone/update-auth/v1/policies/{HEX64_A}.cose"), "immutable")
        self.assertEqual(classify_destination_key(f"solstone/update-auth/v1/transitions/{HEX64_B}.cbor"), "immutable")
        for lane in ("release", "staging", "dev"):
            self.assertEqual(
                classify_destination_key(f"solstone/update-auth/v1/solstone-linux-tree/{lane}/offer.cose"),
                "pointer",
            )
            self.assertEqual(
                classify_destination_key(f"solstone/update-auth/v1/solstone-linux-tree/{lane}/offers/{HEX64_A}.cose"),
                "immutable",
            )
        self.assertEqual(classify_destination_key("security/advisory.json"), "pointer")
        self.assertEqual(classify_destination_key("security/advisory.json.minisig"), "pointer")
        self.assertEqual(classify_destination_key(f"security/advisories/{HEX64_A}.json"), "immutable")
        self.assertEqual(classify_destination_key(f"security/advisories/{HEX64_A}.json.minisig"), "immutable")
        for arch in ("x86_64", "aarch64"):
            for suffix in ("manifest.json", "manifest.json.minisig", "release", "sha256", "tar.gz"):
                key = f"solstone-journal/release/2.0.101/solstone-journal-2.0.101-linux-{arch}.{suffix}"
                self.assertEqual(classify_destination_key(key), "immutable")

    def test_invalid_pq_and_advisory_and_journal_keys_rejected(self):
        bad_unsafe = [
            "solstone/update-auth/v2/trust.cbor",
            "solstone/update-auth/v1/trust.cose",
            f"solstone/update-auth/v1/policies/{'A' * 64}.cose",
            f"solstone/update-auth/v1/policies/{'a' * 63}.cose",
            f"solstone/update-auth/v1/policies/{HEX64_A}.cbor",
            f"solstone/update-auth/v1/transitions/{HEX64_A}.cose",
            "solstone/update-auth/v1/other-product/release/offer.cose",
            f"solstone/update-auth/v1/other-product/release/offers/{HEX64_A}.cose",
            f"solstone/update-auth/v1/solstone-linux-tree/release/offers/{'a' * 65}.cose",
            "solstone/update-auth/v1/solstone-linux-tree/release/offer.cose/extra",
            "solstone/update-auth/v1/../release/latest",
            "security/other.json",
            f"security/advisories/{'A' * 64}.json",
            f"security/advisories/{HEX64_A}.txt",
            f"security/advisories/{HEX64_A}.json.sig",
            "security/advisories/extra/file.json",
            "solstone-journal/release/2.0.101/solstone-journal-2.0.102-linux-x86_64.tar.gz",
            "solstone-journal/release/2.0.101/solstone-journal-2.0.101-linux-riscv64.tar.gz",
            "solstone-journal/release/2.0.101/solstone-journal-2.0.101-linux-x86_64.deb",
            "solstone-journal/release/2.0.101/solstone-journal-2.0.101-linux-x86_64.rpm",
        ]
        for key in bad_unsafe:
            with self.subTest(key=key):
                with self.assertRaises(Refusal) as ctx:
                    classify_destination_key(key)
                self.assertEqual(ctx.exception.name, UNSAFE_FILENAME)

        for bad_lane_key in (
            "solstone/update-auth/v1/solstone-linux-tree/canary/offer.cose",
            f"solstone/update-auth/v1/solstone-linux-tree/canary/offers/{HEX64_A}.cose",
        ):
            with self.subTest(key=bad_lane_key):
                with self.assertRaises(Refusal) as ctx:
                    classify_destination_key(bad_lane_key)
                self.assertEqual(ctx.exception.name, LANE_INVALID)


class TestPQPublishAndRenewal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/var/tmp", prefix="solstone-pq-pub-")
        self.root = Path(self.tmp.name)
        self.kp_ctx = ephemeral_keypair("pq publish platform key")
        self.sec_path, self.pub_path, self.platform_pin = self.kp_ctx.__enter__()
        self.verifier = _write_fake_pq_verifier(self.root / "fake-pq-verify")
        self.pq_root_bytes = bytes([i % 251 for i in range(UPDATE_PQ_ROOT_BYTES)])
        self.pq_root_pub = self.root / "test-pq-root.pub"
        self.pq_root_pub.write_bytes(self.pq_root_bytes)
        self.pq_root_kid = sha256_hex(self.pq_root_bytes)

    def tearDown(self):
        self.kp_ctx.__exit__(None, None, None)
        self.tmp.cleanup()

    def _build_release_bundle(
        self,
        tag: str,
        *,
        catalogue_revision: int = 1,
        desktop_version: str = "2.0.37",
        lane: str = "release",
        advisory_seq: int = 1,
        dest: FixtureDestination | None = None,
        native_pinset=None,
        native_dirs=None,
        seed_journal_natives: bool = True,
    ) -> dict:
        rdir = self.root / tag
        rdir.mkdir(parents=True, exist_ok=True)
        if native_pinset is None or native_dirs is None:
            built_pinset, dirs = build_tiny_natives(
                rdir / "natives",
                desktop_version=desktop_version,
                desktop_arches=("x86_64", "aarch64"),
            )
        else:
            built_pinset, dirs = native_pinset, native_dirs

        installer_file = rdir / "install.sh"
        installer_bytes = f"#!/bin/sh\n# fixture {tag}\n".encode("utf-8")
        installer_file.write_bytes(installer_bytes)

        manifest_bytes = generate_platform_manifest(
            version=None,
            catalogue_revision=catalogue_revision,
            lane=lane,
            created_unix=1700000000 + catalogue_revision,
            minimum_installer_revision=20,
            source_commit="3075c36b12fad469d4c9c0ab4555908fe8ecca1b",
            platform_key_id=self.platform_pin.key_id,
            repo_root=REPO_ROOT,
            journal_dir=dirs["journal"],
            desktop_dir=dirs["desktop"],
            journal_origin="https://updates.solstone.app",
            pins=built_pinset,
            installer={
                "filename": "install.sh",
                "revision": 24,
                "sha256": sha256_hex(installer_bytes),
            },
        )
        manifest_path = rdir / "platform.json"
        manifest_path.write_bytes(manifest_bytes)
        sig_bytes = sign_manifest(
            manifest_bytes=manifest_bytes,
            secret_key_path=self.sec_path,
            selected_pin=self.platform_pin,
            passphrase_callback=lambda: "",
            repo_root=REPO_ROOT,
        )
        sig_path = rdir / "platform.json.minisig"
        sig_path.write_bytes(sig_bytes)

        adv_path, adv_sig_path, adv_bytes, adv_sig_bytes = _sign_advisory(rdir, self.sec_path, advisory_seq)
        handoff_path = rdir / "handoff.json"
        staged_dir = rdir / "staged"
        handoff = build_pq_handoff(
            manifest_path=manifest_path,
            signature_path=sig_path,
            journal_dir=dirs["journal"],
            desktop_dir=dirs["desktop"],
            installer_file=installer_file,
            advisory_path=adv_path,
            advisory_sig_path=adv_sig_path,
            platform_pin=self.platform_pin,
            handoff_out=handoff_path,
            staged_out=staged_dir,
        )
        if dest is None:
            dest = FixtureDestination(pinset=built_pinset, platform_pin=self.platform_pin)
        if seed_journal_natives:
            for item in handoff["targets"]:
                rel = item["path"]
                if rel.startswith("solstone-journal/") and not rel.endswith("-install.sh"):
                    data = (staged_dir / rel).read_bytes()
                    dest.objects[rel] = StoredObject(
                        body=data,
                        etag=dest._make_etag(data),
                        content_type="application/octet-stream",
                        cache_control=IMMUTABLE_CACHE_CONTROL,
                    )

        return {
            "dir": rdir,
            "pinset": built_pinset,
            "dirs": dirs,
            "manifest_path": manifest_path,
            "signature_path": sig_path,
            "manifest_bytes": manifest_bytes,
            "sig_bytes": sig_bytes,
            "installer_file": installer_file,
            "advisory_path": adv_path,
            "advisory_sig_path": adv_sig_path,
            "advisory_bytes": adv_bytes,
            "advisory_sig_bytes": adv_sig_bytes,
            "advisory_seq": advisory_seq,
            "handoff_path": handoff_path,
            "handoff": handoff,
            "staged_dir": staged_dir,
            "coordinate": handoff["release"]["coordinate"],
            "dest": dest,
        }

    def test_strict_allowed_kw_and_production_pin_guards(self):
        rel = self._build_release_bundle("kw")
        with self.assertRaises(Refusal) as ctx:
            publish_release(
                manifest_path=rel["manifest_path"],
                signature_path=rel["signature_path"],
                journal_dir=rel["dirs"]["journal"],
                desktop_dir=rel["dirs"]["desktop"],
                dest=rel["dest"],
                installer_file=rel["installer_file"],
                unexpected_kw=True,
            )
        self.assertEqual(ctx.exception.name, UNSAFE_FILENAME)

        with self.assertRaises(Refusal) as ctx:
            publish_release(
                manifest_path=rel["manifest_path"],
                signature_path=rel["signature_path"],
                journal_dir=rel["dirs"]["journal"],
                desktop_dir=rel["dirs"]["desktop"],
                dest=rel["dest"],
                installer_file=rel["installer_file"],
                pq_verifier_bin=self.verifier,
            )
        self.assertEqual(ctx.exception.name, SCHEMA_INVALID)

        # Non-production PQ root pub and pq_now_unix refused on R2Destination before any HTTP call.
        trust_p, pol_p, _ = _make_fake_trust(rel["dir"], self.pq_root_kid, 1, ["leaf-1"])
        offer_p = _make_fake_offer(rel["dir"] / "offer.cose", rel["handoff"], sequence=10, advisory_sequence=1)
        r2 = R2Destination(R2Config(endpoint="http://127.0.0.1:1", bucket="b"))
        with self.assertRaises(Refusal) as ctx:
            publish_release(
                manifest_path=rel["manifest_path"],
                signature_path=rel["signature_path"],
                journal_dir=rel["dirs"]["journal"],
                desktop_dir=rel["dirs"]["desktop"],
                dest=r2,
                installer_file=rel["installer_file"],
                expect_latest_absent=True,
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust_p,
                pq_offer_path=offer_p,
                pq_policy_path=pol_p,
                pq_advisory_path=rel["advisory_path"],
                pq_advisory_sig_path=rel["advisory_sig_path"],
                pq_root_pub_path=self.pq_root_pub,
            )
        self.assertEqual(ctx.exception.name, FIXTURE_KEY_REFUSED)
        self.assertEqual(r2.network_sentinel, [])

        with self.assertRaises(Refusal) as ctx:
            publish_release(
                manifest_path=rel["manifest_path"],
                signature_path=rel["signature_path"],
                journal_dir=rel["dirs"]["journal"],
                desktop_dir=rel["dirs"]["desktop"],
                dest=r2,
                installer_file=rel["installer_file"],
                expect_latest_absent=True,
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust_p,
                pq_offer_path=offer_p,
                pq_policy_path=pol_p,
                pq_advisory_path=rel["advisory_path"],
                pq_advisory_sig_path=rel["advisory_sig_path"],
                pq_now_unix=1700000100,
            )
        self.assertEqual(ctx.exception.name, FIXTURE_KEY_REFUSED)
        self.assertEqual(r2.network_sentinel, [])

    def test_build_pq_handoff_cli_and_inventory(self):
        rel = self._build_release_bundle("handoff-cli")
        out_json = self.root / "cli-handoff.json"
        out_staged = self.root / "cli-staged"
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            rc = cli_main([
                "build-pq-handoff",
                "--manifest", str(rel["manifest_path"]),
                "--signature", str(rel["signature_path"]),
                "--journal-dir", str(rel["dirs"]["journal"]),
                "--desktop-dir", str(rel["dirs"]["desktop"]),
                "--installer-file", str(rel["installer_file"]),
                "--advisory", str(rel["advisory_path"]),
                "--advisory-sig", str(rel["advisory_sig_path"]),
                "--platform-pub", str(self.pub_path),
                "--out", str(out_json),
                "--staged-out", str(out_staged),
            ])
        self.assertEqual(rc, 0, stderr.getvalue())
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "solpbc-update-handoff/1")
        self.assertEqual(doc["product"], PQ_PRODUCT_LINUX_TREE)
        self.assertEqual(doc["lane"], "release")
        paths = [t["path"] for t in doc["targets"]]
        self.assertEqual(paths, sorted(set(paths)))
        # Covers both solstone/<lane>/<coord>/* and all 10 solstone-journal/<lane>/<jver>/* natives + bootstrap
        j_natives = [p for p in paths if p.startswith("solstone-journal/release/2.0.6/") and not p.endswith("-install.sh")]
        self.assertEqual(len(j_natives), 10)
        plat = next(t for t in doc["targets"] if t["path"].endswith("/platform.json"))
        self.assertEqual(plat["kind"], "catalogue")
        self.assertEqual(plat["native"]["key"], "platform")
        self.assertTrue((out_staged / doc["advisory"]["path"]).is_file())
        self.assertTrue((out_staged / (doc["advisory"]["path"] + ".minisig")).is_file())

        # Refuses non-empty staged_out
        with self.assertRaises(Refusal) as ctx:
            build_pq_handoff(
                manifest_path=rel["manifest_path"],
                signature_path=rel["signature_path"],
                journal_dir=rel["dirs"]["journal"],
                desktop_dir=rel["dirs"]["desktop"],
                installer_file=rel["installer_file"],
                advisory_path=rel["advisory_path"],
                advisory_sig_path=rel["advisory_sig_path"],
                platform_pin=self.platform_pin,
                handoff_out=self.root / "dup.json",
                staged_out=out_staged,
            )
        self.assertEqual(ctx.exception.name, RELEASE_COHERENCE)

    def test_publish_exact_promotion_ordering_metadata_and_readback(self):
        rel = self._build_release_bundle("order")
        trans_bytes = b'{"from":1,"to":2}'
        trust_p, pol_p, t_paths = _make_fake_trust(
            rel["dir"], self.pq_root_kid, 1, ["leaf-1"], transitions=[trans_bytes]
        )
        offer_p = _make_fake_offer(rel["dir"] / "offer.cose", rel["handoff"], sequence=100, advisory_sequence=1)
        dest = rel["dest"]

        report = publish_release(
            manifest_path=rel["manifest_path"],
            signature_path=rel["signature_path"],
            journal_dir=rel["dirs"]["journal"],
            desktop_dir=rel["dirs"]["desktop"],
            dest=dest,
            installer_file=rel["installer_file"],
            expect_latest_absent=True,
            pq_verifier_bin=self.verifier,
            pq_trust_path=trust_p,
            pq_offer_path=offer_p,
            pq_policy_path=pol_p,
            pq_transition_paths=t_paths,
            pq_advisory_path=rel["advisory_path"],
            pq_advisory_sig_path=rel["advisory_sig_path"],
            pq_root_pub_path=self.pq_root_pub,
            pq_expect_offer_absent=True,
            pq_expect_trust_absent=True,
            pq_expect_advisory_absent=True,
            pq_now_unix=1700000100,
        )
        self.assertTrue(report.latest_promoted)
        self.assertTrue(report.pq_offer_promoted)
        self.assertEqual(report.pq_offer_sequence, 100)
        self.assertEqual(report.pq_policy_generation, 1)
        self.assertEqual(report.pq_advisory_sequence, 1)

        cas_keys = [e.key for e in dest.ledger if e.method == "compare_and_swap"]
        offer_ptr = offer_pointer_key(PQ_PRODUCT_LINUX_TREE, "release")
        self.assertEqual(
            cas_keys,
            [
                ADVISORY_DOC_KEY,
                ADVISORY_SIG_KEY,
                TRUST_KEY,
                offer_ptr,
                "solstone/release/latest",
            ],
        )

        first_cas_idx = next(i for i, e in enumerate(dest.ledger) if e.method == "compare_and_swap")
        last_put_idx = max(i for i, e in enumerate(dest.ledger) if e.method == "put_if_absent")
        self.assertLess(last_put_idx, first_cas_idx)

        # Verify all 10 solstone-journal/* natives were read back before first CAS pointer write.
        readback_gets = {e.key for e in dest.ledger[last_put_idx + 1 : first_cas_idx] if e.method == "get"}
        j_natives = {
            t["path"]
            for t in rel["handoff"]["targets"]
            if t["path"].startswith("solstone-journal/release/2.0.6/") and not t["path"].endswith("-install.sh")
        }
        self.assertTrue(j_natives.issubset(readback_gets), f"missing readback: {j_natives - readback_gets}")

        # Exact metadata on immutable and pointer PQ/advisory objects
        adv_sha = sha256_hex(rel["advisory_bytes"])
        pol_sha = sha256_hex(pol_p.read_bytes())
        tr_sha = sha256_hex(trans_bytes)
        off_sha = sha256_hex(offer_p.read_bytes())
        expected_meta = {
            advisory_immutable_doc_key(adv_sha): (CT_JSON, IMMUTABLE_CACHE_CONTROL),
            advisory_immutable_sig_key(adv_sha): (CT_ADVISORY_SIG, IMMUTABLE_CACHE_CONTROL),
            policy_key(pol_sha): (CT_COSE, IMMUTABLE_CACHE_CONTROL),
            transition_key(tr_sha): (CT_CBOR, IMMUTABLE_CACHE_CONTROL),
            offer_immutable_key(PQ_PRODUCT_LINUX_TREE, "release", off_sha): (CT_COSE, IMMUTABLE_CACHE_CONTROL),
            ADVISORY_DOC_KEY: (CT_JSON, POINTER_CACHE_CONTROL),
            ADVISORY_SIG_KEY: (CT_ADVISORY_SIG, POINTER_CACHE_CONTROL),
            TRUST_KEY: (CT_CBOR, POINTER_CACHE_CONTROL),
            offer_ptr: (CT_COSE, POINTER_CACHE_CONTROL),
        }
        for key, (exp_ct, exp_cc) in expected_meta.items():
            obj = dest.objects[key]
            self.assertEqual((obj.content_type, obj.cache_control), (exp_ct, exp_cc), key)

    def test_snapshot_mismatch_extra_omitted_target_refuses_with_zero_puts(self):
        rel = self._build_release_bundle("mismatch")
        trust_p, pol_p, _ = _make_fake_trust(rel["dir"], self.pq_root_kid, 1, ["leaf-1"])
        base_targets = [
            {k: t[k] for k in ("path", "kind", "arch", "length", "sha256")}
            for t in rel["handoff"]["targets"]
        ]
        tampered = [dict(t) for t in base_targets]
        tampered[0]["sha256"] = "0" * 64
        omitted = base_targets[:-1]
        extra = base_targets + [{
            "path": "solstone/release/2.0.6-r1/stray.txt",
            "kind": "checksum",
            "arch": "any",
            "length": 1,
            "sha256": sha256_hex(b"x"),
        }]

        for label, targets, coord, bad_sig, expected_code in (
            ("altered-digest", tampered, None, False, RELEASE_COHERENCE),
            ("omitted-target", omitted, None, False, RELEASE_COHERENCE),
            ("extra-target", extra, None, False, RELEASE_COHERENCE),
            ("wrong-coordinate", base_targets, "2.0.6-r99", False, RELEASE_COHERENCE),
            ("bad-signature", base_targets, None, True, SIGNATURE_PIN_MISMATCH),
        ):
            with self.subTest(case=label):
                dest = FixtureDestination(pinset=rel["pinset"], platform_pin=self.platform_pin)
                offer_p = _make_fake_offer(
                    rel["dir"] / f"offer-{label}.cose",
                    rel["handoff"],
                    sequence=10,
                    advisory_sequence=1,
                    targets_override=targets,
                    coordinate_override=coord,
                    bad_sig=bad_sig,
                )
                with self.assertRaises(Refusal) as ctx:
                    publish_release(
                        manifest_path=rel["manifest_path"],
                        signature_path=rel["signature_path"],
                        journal_dir=rel["dirs"]["journal"],
                        desktop_dir=rel["dirs"]["desktop"],
                        dest=dest,
                        installer_file=rel["installer_file"],
                        expect_latest_absent=True,
                        pq_verifier_bin=self.verifier,
                        pq_trust_path=trust_p,
                        pq_offer_path=offer_p,
                        pq_policy_path=pol_p,
                        pq_advisory_path=rel["advisory_path"],
                        pq_advisory_sig_path=rel["advisory_sig_path"],
                        pq_root_pub_path=self.pq_root_pub,
                        pq_now_unix=1700000100,
                    )
                self.assertEqual(ctx.exception.name, expected_code)
                writes = [e for e in dest.ledger if e.method in ("put_if_absent", "compare_and_swap")]
                self.assertEqual(writes, [], label)

    def test_tampered_journal_native_readback_blocks_all_pointer_writes(self):
        rel = self._build_release_bundle("bad-jnative")
        dest = rel["dest"]
        victim = "solstone-journal/release/2.0.6/solstone-journal-2.0.6-linux-x86_64.tar.gz"
        dest.objects[victim] = StoredObject(
            body=b"corrupted",
            etag='"bad"',
            content_type="application/octet-stream",
            cache_control=IMMUTABLE_CACHE_CONTROL,
        )
        trust_p, pol_p, _ = _make_fake_trust(rel["dir"], self.pq_root_kid, 1, ["leaf-1"])
        offer_p = _make_fake_offer(rel["dir"] / "offer.cose", rel["handoff"], sequence=10, advisory_sequence=1)
        with self.assertRaises(Refusal) as ctx:
            publish_release(
                manifest_path=rel["manifest_path"],
                signature_path=rel["signature_path"],
                journal_dir=rel["dirs"]["journal"],
                desktop_dir=rel["dirs"]["desktop"],
                dest=dest,
                installer_file=rel["installer_file"],
                expect_latest_absent=True,
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust_p,
                pq_offer_path=offer_p,
                pq_policy_path=pol_p,
                pq_advisory_path=rel["advisory_path"],
                pq_advisory_sig_path=rel["advisory_sig_path"],
                pq_root_pub_path=self.pq_root_pub,
                pq_now_unix=1700000100,
            )
        self.assertEqual(ctx.exception.name, SAME_VERSION_DIFFERENT_BYTES)
        self.assertEqual([e for e in dest.ledger if e.method == "compare_and_swap"], [])

    def test_post_capture_mutation_of_pq_files_does_not_leak(self):
        rel = self._build_release_bundle("toctou")
        trust_p, pol_p, _ = _make_fake_trust(rel["dir"], self.pq_root_kid, 1, ["leaf-1"])
        offer_p = _make_fake_offer(rel["dir"] / "offer.cose", rel["handoff"], sequence=10, advisory_sequence=1)
        orig_offer = offer_p.read_bytes()

        def mutate():
            offer_p.write_bytes(b"tampered after capture")

        rel["dest"]._post_capture_hook = mutate
        publish_release(
            manifest_path=rel["manifest_path"],
            signature_path=rel["signature_path"],
            journal_dir=rel["dirs"]["journal"],
            desktop_dir=rel["dirs"]["desktop"],
            dest=rel["dest"],
            installer_file=rel["installer_file"],
            expect_latest_absent=True,
            pq_verifier_bin=self.verifier,
            pq_trust_path=trust_p,
            pq_offer_path=offer_p,
            pq_policy_path=pol_p,
            pq_advisory_path=rel["advisory_path"],
            pq_advisory_sig_path=rel["advisory_sig_path"],
            pq_root_pub_path=self.pq_root_pub,
            pq_now_unix=1700000100,
        )
        self.assertEqual(rel["dest"].objects[offer_pointer_key(PQ_PRODUCT_LINUX_TREE, "release")].body, orig_offer)

    def test_stopped_promotion_retries_and_genesis_retry(self):
        offer_ptr = offer_pointer_key(PQ_PRODUCT_LINUX_TREE, "release")
        # Genesis crash simulated after each pointer write while caller still passes expect_*_absent=True.
        for stop_after in (ADVISORY_DOC_KEY, ADVISORY_SIG_KEY, TRUST_KEY, offer_ptr):
            with self.subTest(stop_after=stop_after):
                rel = self._build_release_bundle(f"stop-{stop_after.replace('/', '_')}")
                trust_p, pol_p, _ = _make_fake_trust(rel["dir"], self.pq_root_kid, 1, ["leaf-1"])
                offer_p = _make_fake_offer(rel["dir"] / "offer.cose", rel["handoff"], sequence=10, advisory_sequence=1)
                dest = rel["dest"]

                orig_cas = dest.compare_and_swap

                def crashing_cas(key, body, expected_etag, content_type, cache_control):
                    res = orig_cas(key, body, expected_etag, content_type, cache_control)
                    if key == stop_after:
                        raise RuntimeError(f"simulated crash after {key}")
                    return res

                dest.compare_and_swap = crashing_cas
                with self.assertRaises(RuntimeError):
                    publish_release(
                        manifest_path=rel["manifest_path"],
                        signature_path=rel["signature_path"],
                        journal_dir=rel["dirs"]["journal"],
                        desktop_dir=rel["dirs"]["desktop"],
                        dest=dest,
                        installer_file=rel["installer_file"],
                        expect_latest_absent=True,
                        pq_verifier_bin=self.verifier,
                        pq_trust_path=trust_p,
                        pq_offer_path=offer_p,
                        pq_policy_path=pol_p,
                        pq_advisory_path=rel["advisory_path"],
                        pq_advisory_sig_path=rel["advisory_sig_path"],
                        pq_root_pub_path=self.pq_root_pub,
                        pq_expect_offer_absent=True,
                        pq_expect_trust_absent=True,
                        pq_expect_advisory_absent=True,
                        pq_now_unix=1700000100,
                    )
                self.assertNotIn("solstone/release/latest", dest.objects)

                dest.compare_and_swap = orig_cas
                rep = publish_release(
                    manifest_path=rel["manifest_path"],
                    signature_path=rel["signature_path"],
                    journal_dir=rel["dirs"]["journal"],
                    desktop_dir=rel["dirs"]["desktop"],
                    dest=dest,
                    installer_file=rel["installer_file"],
                    expect_latest_absent=True,
                    pq_verifier_bin=self.verifier,
                    pq_trust_path=trust_p,
                    pq_offer_path=offer_p,
                    pq_policy_path=pol_p,
                    pq_advisory_path=rel["advisory_path"],
                    pq_advisory_sig_path=rel["advisory_sig_path"],
                    pq_root_pub_path=self.pq_root_pub,
                    pq_expect_offer_absent=True,
                    pq_expect_trust_absent=True,
                    pq_expect_advisory_absent=True,
                    pq_now_unix=1700000100,
                )
                self.assertTrue(rep.latest_promoted)
                self.assertEqual(dest.objects[offer_ptr].body, offer_p.read_bytes())
                self.assertEqual(dest.objects[ADVISORY_SIG_KEY].body, rel["advisory_sig_bytes"])

    def test_idempotent_retry_when_latest_already_matches_checks_pq_state(self):
        rel1 = self._build_release_bundle("idem-r1", catalogue_revision=1, desktop_version="2.0.37", advisory_seq=1)
        dest = rel1["dest"]
        trust1, pol1, _ = _make_fake_trust(rel1["dir"], self.pq_root_kid, 1, ["leaf-1"])
        offer1 = _make_fake_offer(rel1["dir"] / "offer1.cose", rel1["handoff"], sequence=10, advisory_sequence=1)
        publish_release(
            manifest_path=rel1["manifest_path"],
            signature_path=rel1["signature_path"],
            journal_dir=rel1["dirs"]["journal"],
            desktop_dir=rel1["dirs"]["desktop"],
            dest=dest,
            installer_file=rel1["installer_file"],
            expect_latest_absent=True,
            pq_verifier_bin=self.verifier,
            pq_trust_path=trust1,
            pq_offer_path=offer1,
            pq_policy_path=pol1,
            pq_advisory_path=rel1["advisory_path"],
            pq_advisory_sig_path=rel1["advisory_sig_path"],
            pq_root_pub_path=self.pq_root_pub,
            pq_now_unix=1700000100,
        )
        base_etag = dest.objects["solstone/release/latest"].etag

        rel2 = self._build_release_bundle(
            "idem-r2",
            catalogue_revision=2,
            desktop_version="2.0.38",
            advisory_seq=2,
            dest=dest,
        )
        # Keep the same journal pinset by overriding dest pinset to match rel2 for the receipt check.
        dest.pinset = rel2["pinset"]
        trust2, pol2, _ = _make_fake_trust(rel2["dir"], self.pq_root_kid, 2, ["leaf-1"])
        offer2 = _make_fake_offer(rel2["dir"] / "offer2.cose", rel2["handoff"], sequence=20, advisory_sequence=2)

        # Build matching recut receipt for rel1 -> rel2 desktop replacement
        snap_like = type("Snap", (), {
            "manifest_path": rel2["manifest_path"],
            "journal_dir": rel2["dirs"]["journal"],
            "desktop_dir": rel2["dirs"]["desktop"],
            "tmux_dir": None,
            "bootstrap_file": None,
            "installer_file": rel2["installer_file"],
        })()
        prepared = _snapshot_prepared_inventory(snap_like)
        sources = []
        for item in prepared:
            p = item["path"]
            if p == "platform.json":
                continue
            if p == "installer/install.sh":
                url = "https://solstone.app/install.sh"
            elif p.startswith("desktop/"):
                url = f"https://updates.solstone.app/solstone-linux/release/2.0.38/{Path(p).name}"
            else:
                url = f"https://updates.solstone.app/solstone/release/2.0.6-r1/{Path(p).name}"
            sources.append({**item, "url": url})
        # Align journal object in base manifest so _validate_recut_receipt sees unchanged journal.
        base_m = json.loads(rel1["manifest_bytes"].decode("utf-8"))
        cand_m = json.loads(rel2["manifest_bytes"].decode("utf-8"))
        base_m["components"]["journal"] = cand_m["components"]["journal"]
        base_m_bytes = json.dumps(base_m, sort_keys=True, separators=(",", ":")).encode("utf-8")
        base_m_sig = sign_manifest(
            manifest_bytes=base_m_bytes,
            secret_key_path=self.sec_path,
            selected_pin=self.platform_pin,
            passphrase_callback=lambda: "",
            repo_root=REPO_ROOT,
        )
        dest.objects["solstone/release/2.0.6-r1/platform.json"] = StoredObject(
            body=base_m_bytes, etag='"b1"', content_type="application/json", cache_control=IMMUTABLE_CACHE_CONTROL
        )
        dest.objects["solstone/release/2.0.6-r1/platform.json.minisig"] = StoredObject(
            body=base_m_sig, etag='"b2"', content_type="application/octet-stream", cache_control=IMMUTABLE_CACHE_CONTROL
        )
        receipt_path = rel2["dir"] / "receipt.json"
        receipt_path.write_text(json.dumps({
            "schema_version": 1,
            "lane": "release",
            "base": {"version": "2.0.6-r1", "body": "2.0.6-r1\n", "etag": base_etag},
            "candidate": {"version": "2.0.6-r2", "sha256": sha256_hex(rel2["manifest_bytes"])},
            "replacements": {"desktop": "2.0.38"},
            "prepared_files": prepared,
            "sources": sources,
        }), encoding="utf-8")

        rep = publish_release(
            manifest_path=rel2["manifest_path"],
            signature_path=rel2["signature_path"],
            journal_dir=rel2["dirs"]["journal"],
            desktop_dir=rel2["dirs"]["desktop"],
            dest=dest,
            installer_file=rel2["installer_file"],
            expected_latest_receipt=receipt_path,
            pq_verifier_bin=self.verifier,
            pq_trust_path=trust2,
            pq_offer_path=offer2,
            pq_policy_path=pol2,
            pq_advisory_path=rel2["advisory_path"],
            pq_advisory_sig_path=rel2["advisory_sig_path"],
            pq_root_pub_path=self.pq_root_pub,
            pq_expected_prev_offer_sha256=sha256_hex(offer1.read_bytes()),
            pq_expected_prev_trust_sha256=sha256_hex(trust1.read_bytes()),
            pq_expected_prev_advisory_sha256=sha256_hex(rel1["advisory_bytes"]),
            pq_expected_prev_advisory_sig_sha256=sha256_hex(rel1["advisory_sig_bytes"]),
            pq_now_unix=1700000200,
        )
        self.assertTrue(rep.latest_promoted)

        # Idempotent retry when latest already matches: passes with 0 writes.
        dest.ledger.clear()
        rep_retry = publish_release(
            manifest_path=rel2["manifest_path"],
            signature_path=rel2["signature_path"],
            journal_dir=rel2["dirs"]["journal"],
            desktop_dir=rel2["dirs"]["desktop"],
            dest=dest,
            installer_file=rel2["installer_file"],
            expected_latest_receipt=receipt_path,
            pq_verifier_bin=self.verifier,
            pq_trust_path=trust2,
            pq_offer_path=offer2,
            pq_policy_path=pol2,
            pq_advisory_path=rel2["advisory_path"],
            pq_advisory_sig_path=rel2["advisory_sig_path"],
            pq_root_pub_path=self.pq_root_pub,
            pq_now_unix=1700000200,
        )
        self.assertFalse(rep_retry.latest_promoted)
        self.assertEqual([e for e in dest.ledger if e.method != "get"], [])

        # If offer.cose is missing when latest already matches, retry MUST refuse!
        offer_ptr = offer_pointer_key(PQ_PRODUCT_LINUX_TREE, "release")
        del dest.objects[offer_ptr]
        with self.assertRaises(Refusal) as ctx:
            publish_release(
                manifest_path=rel2["manifest_path"],
                signature_path=rel2["signature_path"],
                journal_dir=rel2["dirs"]["journal"],
                desktop_dir=rel2["dirs"]["desktop"],
                dest=dest,
                installer_file=rel2["installer_file"],
                expected_latest_receipt=receipt_path,
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust2,
                pq_offer_path=offer2,
                pq_policy_path=pol2,
                pq_advisory_path=rel2["advisory_path"],
                pq_advisory_sig_path=rel2["advisory_sig_path"],
                pq_root_pub_path=self.pq_root_pub,
                pq_now_unix=1700000200,
            )
        self.assertEqual(ctx.exception.name, PUBLISH_INDETERMINATE)

    def test_sequence_conflict_and_rollback_and_renewal(self):
        rel = self._build_release_bundle("renew", catalogue_revision=1, advisory_seq=1)
        dest = rel["dest"]
        trust1, pol1, _ = _make_fake_trust(rel["dir"], self.pq_root_kid, 2, ["leaf-1", "leaf-2"])
        offer1 = _make_fake_offer(rel["dir"] / "offer1.cose", rel["handoff"], sequence=50, advisory_sequence=1)
        publish_release(
            manifest_path=rel["manifest_path"],
            signature_path=rel["signature_path"],
            journal_dir=rel["dirs"]["journal"],
            desktop_dir=rel["dirs"]["desktop"],
            dest=dest,
            installer_file=rel["installer_file"],
            expect_latest_absent=True,
            pq_verifier_bin=self.verifier,
            pq_trust_path=trust1,
            pq_offer_path=offer1,
            pq_policy_path=pol1,
            pq_advisory_path=rel["advisory_path"],
            pq_advisory_sig_path=rel["advisory_sig_path"],
            pq_root_pub_path=self.pq_root_pub,
            pq_now_unix=1700000100,
        )

        # Same sequence with different bytes -> RELEASE_COHERENCE (0 PUTs)
        adv2_p, adv2_sig_p, adv2_b, adv2_sig_b = _sign_advisory(rel["dir"], self.sec_path, 2)
        h2 = dict(rel["handoff"])
        adv2_sha = sha256_hex(adv2_b)
        h2["advisory"] = {"path": advisory_immutable_doc_key(adv2_sha), "length": len(adv2_b), "sha256": adv2_sha}

        conflict_offer = _make_fake_offer(rel["dir"] / "offer-conflict.cose", h2, sequence=50, advisory_sequence=2)
        dest.ledger.clear()
        with self.assertRaises(Refusal) as ctx:
            publish_pq_renewal(
                dest=dest,
                lane="release",
                staged_dir=rel["staged_dir"],
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust1,
                pq_offer_path=conflict_offer,
                advisory_path=adv2_p,
                advisory_sig_path=adv2_sig_p,
                pq_root_pub_path=self.pq_root_pub,
                now_unix=1700000200,
            )
        self.assertEqual(ctx.exception.name, RELEASE_COHERENCE)
        self.assertEqual([e for e in dest.ledger if e.method != "get"], [])

        # Lower sequence -> ROLLBACK_REFUSED (0 PUTs)
        lower_offer = _make_fake_offer(rel["dir"] / "offer-lower.cose", h2, sequence=49, advisory_sequence=2)
        dest.ledger.clear()
        with self.assertRaises(Refusal) as ctx:
            publish_pq_renewal(
                dest=dest,
                lane="release",
                staged_dir=rel["staged_dir"],
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust1,
                pq_offer_path=lower_offer,
                advisory_path=adv2_p,
                advisory_sig_path=adv2_sig_p,
                pq_root_pub_path=self.pq_root_pub,
                now_unix=1700000200,
            )
        self.assertEqual(ctx.exception.name, ROLLBACK_REFUSED)
        self.assertEqual([e for e in dest.ledger if e.method != "get"], [])

        # Lower policy_generation -> ROLLBACK_REFUSED (0 PUTs)
        trust_low, pol_low, _ = _make_fake_trust(rel["dir"], self.pq_root_kid, 1, ["leaf-1"])
        offer2 = _make_fake_offer(rel["dir"] / "offer2.cose", h2, sequence=60, advisory_sequence=2)
        dest.ledger.clear()
        with self.assertRaises(Refusal) as ctx:
            publish_pq_renewal(
                dest=dest,
                lane="release",
                staged_dir=rel["staged_dir"],
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust_low,
                pq_offer_path=offer2,
                pq_policy_path=pol_low,
                advisory_path=adv2_p,
                advisory_sig_path=adv2_sig_p,
                pq_root_pub_path=self.pq_root_pub,
                now_unix=1700000200,
            )
        self.assertEqual(ctx.exception.name, ROLLBACK_REFUSED)
        self.assertEqual([e for e in dest.ledger if e.method != "get"], [])

        # Changing trust.cbor without pq_policy_path -> SCHEMA_INVALID
        trust3, pol3, _ = _make_fake_trust(rel["dir"], self.pq_root_kid, 3, ["leaf-2"])
        offer3 = _make_fake_offer(rel["dir"] / "offer3.cose", h2, sequence=60, signer="leaf-2", advisory_sequence=2)
        with self.assertRaises(Refusal) as ctx:
            publish_pq_renewal(
                dest=dest,
                lane="release",
                staged_dir=rel["staged_dir"],
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust3,
                pq_offer_path=offer3,
                advisory_path=adv2_p,
                advisory_sig_path=adv2_sig_p,
                pq_root_pub_path=self.pq_root_pub,
                now_unix=1700000200,
            )
        self.assertEqual(ctx.exception.name, SCHEMA_INVALID)

        # Latest mismatch -> RELEASE_COHERENCE
        saved_latest = dest.objects["solstone/release/latest"]
        dest.objects["solstone/release/latest"] = StoredObject(
            body=b"2.0.99-r1\n", etag='"other"', content_type="text/plain; charset=utf-8", cache_control=POINTER_CACHE_CONTROL
        )
        with self.assertRaises(Refusal) as ctx:
            publish_pq_renewal(
                dest=dest,
                lane="release",
                staged_dir=rel["staged_dir"],
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust3,
                pq_offer_path=offer3,
                pq_policy_path=pol3,
                advisory_path=adv2_p,
                advisory_sig_path=adv2_sig_p,
                pq_root_pub_path=self.pq_root_pub,
                now_unix=1700000200,
            )
        self.assertEqual(ctx.exception.name, RELEASE_COHERENCE)
        dest.objects["solstone/release/latest"] = saved_latest

        # Immutable target drift on destination -> SAME_VERSION_DIFFERENT_BYTES
        plat_key = "solstone/release/2.0.6-r1/platform.json"
        saved_plat = dest.objects[plat_key]
        dest.objects[plat_key] = StoredObject(
            body=b"drifted", etag='"drift"', content_type="application/json", cache_control=IMMUTABLE_CACHE_CONTROL
        )
        with self.assertRaises(Refusal) as ctx:
            publish_pq_renewal(
                dest=dest,
                lane="release",
                staged_dir=rel["staged_dir"],
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust3,
                pq_offer_path=offer3,
                pq_policy_path=pol3,
                advisory_path=adv2_p,
                advisory_sig_path=adv2_sig_p,
                pq_root_pub_path=self.pq_root_pub,
                now_unix=1700000200,
            )
        self.assertEqual(ctx.exception.name, SAME_VERSION_DIFFERENT_BYTES)
        dest.objects[plat_key] = saved_plat

        # Stopped-promotion retry between every pointer write in renewal, with ZERO PUTs to latest.
        prev_offer_sha = sha256_hex(offer1.read_bytes())
        prev_trust_sha = sha256_hex(trust1.read_bytes())
        prev_adv_sha = sha256_hex(rel["advisory_bytes"])
        prev_adv_sig_sha = sha256_hex(rel["advisory_sig_bytes"])
        base_snapshot = dict(dest.objects)

        for stop_after in (ADVISORY_DOC_KEY, ADVISORY_SIG_KEY, TRUST_KEY):
            with self.subTest(renewal_stop_after=stop_after):
                dest.objects = dict(base_snapshot)
                dest.ledger.clear()
                orig_cas = dest.compare_and_swap

                def crash_once(key, body, expected_etag, content_type, cache_control):
                    res = orig_cas(key, body, expected_etag, content_type, cache_control)
                    if key == stop_after:
                        raise RuntimeError(f"crash after {key}")
                    return res

                dest.compare_and_swap = crash_once
                with self.assertRaises(RuntimeError):
                    publish_pq_renewal(
                        dest=dest,
                        lane="release",
                        staged_dir=rel["staged_dir"],
                        pq_verifier_bin=self.verifier,
                        pq_trust_path=trust3,
                        pq_offer_path=offer3,
                        pq_policy_path=pol3,
                        advisory_path=adv2_p,
                        advisory_sig_path=adv2_sig_p,
                        pq_root_pub_path=self.pq_root_pub,
                        expected_prev_offer_sha256=prev_offer_sha,
                        expected_prev_trust_sha256=prev_trust_sha,
                        expected_prev_advisory_sha256=prev_adv_sha,
                        expected_prev_advisory_sig_sha256=prev_adv_sig_sha,
                        now_unix=1700000200,
                    )
                dest.compare_and_swap = orig_cas
                r_rep = publish_pq_renewal(
                    dest=dest,
                    lane="release",
                    staged_dir=rel["staged_dir"],
                    pq_verifier_bin=self.verifier,
                    pq_trust_path=trust3,
                    pq_offer_path=offer3,
                    pq_policy_path=pol3,
                    advisory_path=adv2_p,
                    advisory_sig_path=adv2_sig_p,
                    pq_root_pub_path=self.pq_root_pub,
                    expected_prev_offer_sha256=prev_offer_sha,
                    expected_prev_trust_sha256=prev_trust_sha,
                    expected_prev_advisory_sha256=prev_adv_sha,
                    expected_prev_advisory_sig_sha256=prev_adv_sig_sha,
                    now_unix=1700000200,
                )
                self.assertTrue(r_rep.offer_promoted)
                self.assertEqual(r_rep.offer_sequence, 60)
                latest_writes = [
                    e for e in dest.ledger
                    if e.key == "solstone/release/latest" and e.method != "get"
                ]
                self.assertEqual(latest_writes, [])
                self.assertEqual(dest.objects[offer_pointer_key(PQ_PRODUCT_LINUX_TREE, "release")].body, offer3.read_bytes())

        # ETag mismatch / concurrent pointer swap refused cleanly
        offer4 = _make_fake_offer(rel["dir"] / "offer4.cose", h2, sequence=70, signer="leaf-2", advisory_sequence=2)
        offer_racer = _make_fake_offer(rel["dir"] / "offer-racer.cose", h2, sequence=80, signer="leaf-2", advisory_sequence=2)
        offer_ptr = offer_pointer_key(PQ_PRODUCT_LINUX_TREE, "release")

        def race_swap():
            dest.objects[offer_ptr] = StoredObject(
                body=offer_racer.read_bytes(),
                etag='"racer-etag"',
                content_type=CT_COSE,
                cache_control=POINTER_CACHE_CONTROL,
            )

        dest.cas_pre_hook = race_swap
        with self.assertRaises(Refusal) as ctx:
            publish_pq_renewal(
                dest=dest,
                lane="release",
                staged_dir=rel["staged_dir"],
                pq_verifier_bin=self.verifier,
                pq_trust_path=trust3,
                pq_offer_path=offer4,
                advisory_path=adv2_p,
                advisory_sig_path=adv2_sig_p,
                pq_root_pub_path=self.pq_root_pub,
                expected_prev_offer_sha256=sha256_hex(offer3.read_bytes()),
                now_unix=1700000300,
            )
        self.assertEqual(ctx.exception.name, ROLLBACK_REFUSED)

    def test_real_signer_end_to_end_when_available(self):
        signer_env = os.environ.get("SOLSTONE_TEST_PQ_SIGNER_BIN")
        signer_path = Path(signer_env) if signer_env else None
        if signer_path is None:
            found = shutil.which("solpbc-update-sign")
            signer_path = Path(found) if found else None
        if signer_path is None or not signer_path.is_file() or not os.access(signer_path, os.X_OK):
            self.skipTest("SOLSTONE_TEST_PQ_SIGNER_BIN not set")

        now = 1796500000
        work = self.root / "real-e2e"
        keys = work / "keys"
        ledger = work / "ledger"
        keys.mkdir(parents=True)
        ledger.mkdir(parents=True)

        def run_s(*args: str) -> dict:
            proc = subprocess.run([str(signer_path), *args], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"{args}\nstderr={proc.stderr}\nstdout={proc.stdout}")
            return json.loads(proc.stdout)

        r1 = run_s("keygen", "--authority", "test", "--dir", str(keys), "--name", "root-1")
        l1 = run_s("keygen", "--authority", "test", "--dir", str(keys), "--name", "leaf-1")
        spec = work / "policy-g1.json"
        spec.write_text(json.dumps({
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
        }), encoding="utf-8")
        pol1 = work / "policy-g1.cose"
        run_s("policy", "--root", str(keys / "root-1.seed"), "--spec", str(spec), "--out", str(pol1), "--now", str(now))
        trust1 = work / "trust-g1.cbor"
        run_s("bundle", "--policy", str(pol1), "--out", str(trust1), "--root-pub", str(keys / "root-1.pub"), "--now", str(now))

        cfg = work / "signer-config.json"
        cfg.write_text(json.dumps({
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
                    "native_keys": {"platform": str(self.pub_path)},
                    "required_receipts": {"catalogue": "platform"},
                    "required_targets": [
                        {"path": "solstone/{lane}/{coordinate}/platform.json", "kind": "catalogue", "receipt": "platform"},
                        {"path": "solstone/{lane}/{coordinate}/install.sh", "kind": "installer"},
                    ],
                    "advisory": {"prefix": "security/advisories/", "key": "platform"},
                }
            },
        }), encoding="utf-8")
        self.assertTrue(l1["kid"])

        rel = self._build_release_bundle("real-r1", catalogue_revision=1, advisory_seq=1)
        offer1 = work / "offer-1.cose"
        run_s(
            "offer",
            "--config", str(cfg),
            "--handoff", str(rel["handoff_path"]),
            "--staged", str(rel["staged_dir"]),
            "--bundle", str(trust1),
            "--published-head", "none",
            "--out", str(offer1),
            "--now", str(now),
        )

        # Simulate crash between offer.cose and latest, then recover idempotently.
        dest = rel["dest"]
        offer_ptr = offer_pointer_key(PQ_PRODUCT_LINUX_TREE, "release")
        orig_cas = dest.compare_and_swap

        def stop_after_offer(key, body, expected_etag, content_type, cache_control):
            res = orig_cas(key, body, expected_etag, content_type, cache_control)
            if key == offer_ptr:
                raise RuntimeError("stop before latest")
            return res

        dest.compare_and_swap = stop_after_offer
        with self.assertRaises(RuntimeError):
            publish_release(
                manifest_path=rel["manifest_path"],
                signature_path=rel["signature_path"],
                journal_dir=rel["dirs"]["journal"],
                desktop_dir=rel["dirs"]["desktop"],
                dest=dest,
                installer_file=rel["installer_file"],
                expect_latest_absent=True,
                pq_verifier_bin=signer_path,
                pq_trust_path=trust1,
                pq_offer_path=offer1,
                pq_policy_path=pol1,
                pq_advisory_path=rel["advisory_path"],
                pq_advisory_sig_path=rel["advisory_sig_path"],
                pq_root_pub_path=keys / "root-1.pub",
                pq_expect_offer_absent=True,
                pq_expect_trust_absent=True,
                pq_expect_advisory_absent=True,
                pq_now_unix=now,
            )
        dest.compare_and_swap = orig_cas
        rep = publish_release(
            manifest_path=rel["manifest_path"],
            signature_path=rel["signature_path"],
            journal_dir=rel["dirs"]["journal"],
            desktop_dir=rel["dirs"]["desktop"],
            dest=dest,
            installer_file=rel["installer_file"],
            expect_latest_absent=True,
            pq_verifier_bin=signer_path,
            pq_trust_path=trust1,
            pq_offer_path=offer1,
            pq_policy_path=pol1,
            pq_advisory_path=rel["advisory_path"],
            pq_advisory_sig_path=rel["advisory_sig_path"],
            pq_root_pub_path=keys / "root-1.pub",
            pq_expect_offer_absent=True,
            pq_expect_trust_absent=True,
            pq_expect_advisory_absent=True,
            pq_now_unix=now,
        )
        self.assertTrue(rep.latest_promoted)

        # Now renew advisory seq=2 with `offer --renew` and publish via publish_pq_renewal.
        adv2_p, adv2_sig_p, _, _ = _sign_advisory(work, self.sec_path, 2, expires_unix=now + 30 * 86400)
        h2_path = work / "handoff-2.json"
        staged2 = work / "staged-2"
        build_pq_handoff(
            manifest_path=rel["manifest_path"],
            signature_path=rel["signature_path"],
            journal_dir=rel["dirs"]["journal"],
            desktop_dir=rel["dirs"]["desktop"],
            installer_file=rel["installer_file"],
            advisory_path=adv2_p,
            advisory_sig_path=adv2_sig_p,
            platform_pin=self.platform_pin,
            handoff_out=h2_path,
            staged_out=staged2,
            now_unix=now + 60,
        )
        offer2 = work / "offer-2.cose"
        run_s(
            "offer",
            "--config", str(cfg),
            "--handoff", str(h2_path),
            "--staged", str(staged2),
            "--bundle", str(trust1),
            "--published-head", str(offer1),
            "--renew",
            "--out", str(offer2),
            "--now", str(now + 60),
        )
        dest.ledger.clear()
        r_rep = publish_pq_renewal(
            dest=dest,
            lane="release",
            staged_dir=staged2,
            pq_verifier_bin=signer_path,
            pq_trust_path=trust1,
            pq_offer_path=offer2,
            advisory_path=adv2_p,
            advisory_sig_path=adv2_sig_p,
            pq_root_pub_path=keys / "root-1.pub",
            expected_prev_offer_sha256=sha256_hex(offer1.read_bytes()),
            expected_prev_advisory_sha256=sha256_hex(rel["advisory_bytes"]),
            expected_prev_advisory_sig_sha256=sha256_hex(rel["advisory_sig_bytes"]),
            now_unix=now + 60,
        )
        self.assertTrue(r_rep.offer_promoted)
        self.assertEqual(r_rep.advisory_sequence, 2)
        self.assertEqual(
            [e for e in dest.ledger if e.key == "solstone/release/latest" and e.method != "get"],
            [],
        )

        # Verify readback directly from destination bytes using real solpbc-update-sign verify.
        rb_dir = work / "readback"
        for k, obj in dest.objects.items():
            target = rb_dir / k
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(obj.body)
        v_rep = run_s(
            "verify",
            "--root-pub", str(keys / "root-1.pub"),
            "--bundle", str(rb_dir / TRUST_KEY),
            "--offer", str(rb_dir / offer_ptr),
            "--product", PQ_PRODUCT_LINUX_TREE,
            "--lane", "release",
            "--staged", str(rb_dir),
            "--now", str(now + 60),
        )
        self.assertEqual(v_rep["result"], "accepted")
        self.assertEqual(v_rep["bytes"], "all targets match")
        self.assertEqual(v_rep["offer"]["advisory_sequence"], 2)

        # Finding 1: expired advisory MUST be refused on normal wall-clock (now_unix=None) before any mutation.
        (work / "expired-adv").mkdir(parents=True, exist_ok=True)
        past_adv_p, past_adv_sig_p, _, _ = _sign_advisory(
            work / "expired-adv", self.sec_path, 3, expires_unix=1_700_100_000
        )
        with self.assertRaises(Refusal) as exp_ctx:
            build_pq_handoff(
                manifest_path=rel["manifest_path"],
                signature_path=rel["signature_path"],
                journal_dir=rel["dirs"]["journal"],
                desktop_dir=rel["dirs"]["desktop"],
                installer_file=rel["installer_file"],
                advisory_path=past_adv_p,
                advisory_sig_path=past_adv_sig_p,
                platform_pin=self.platform_pin,
                handoff_out=work / "handoff-exp.json",
                staged_out=work / "staged-exp",
            )
        self.assertEqual(exp_ctx.exception.name, RELEASE_COHERENCE)
        self.assertIn("expired", str(exp_ctx.exception))
        dest.ledger.clear()
        with self.assertRaises(Refusal) as exp_ren_ctx:
            publish_pq_renewal(
                dest=dest,
                lane="release",
                staged_dir=staged2,
                pq_verifier_bin=signer_path,
                pq_trust_path=trust1,
                pq_offer_path=offer2,
                advisory_path=past_adv_p,
                advisory_sig_path=past_adv_sig_p,
                pq_root_pub_path=keys / "root-1.pub",
            )
        self.assertEqual(exp_ren_ctx.exception.name, RELEASE_COHERENCE)
        self.assertEqual([e for e in dest.ledger if e.method != "get"], [])

        # Finding 2: omitting all PQ args on release lane refuses once bridge is active (rev 24 manifest OR active dest pointers).
        dest.ledger.clear()
        with self.assertRaises(Refusal) as no_pq_ctx:
            publish_release(
                manifest_path=rel["manifest_path"],
                signature_path=rel["signature_path"],
                journal_dir=rel["dirs"]["journal"],
                desktop_dir=rel["dirs"]["desktop"],
                dest=dest,
                installer_file=rel["installer_file"],
            )
        self.assertEqual(no_pq_ctx.exception.name, SCHEMA_INVALID)
        self.assertEqual([e for e in dest.ledger if e.method != "get"], [])

        # Pre-bridge manifest (installer rev 23) ALSO refuses omitting PQ once dest already has live PQ pointers,
        # while the exact same manifest succeeds on staging (unbridged scope).
        m23_bytes = generate_platform_manifest(
            version=None,
            catalogue_revision=3,
            lane="release",
            created_unix=1700000010,
            minimum_installer_revision=20,
            source_commit="3075c36b12fad469d4c9c0ab4555908fe8ecca1b",
            platform_key_id=self.platform_pin.key_id,
            repo_root=REPO_ROOT,
            journal_dir=rel["dirs"]["journal"],
            desktop_dir=rel["dirs"]["desktop"],
            journal_origin="https://updates.solstone.app",
            pins=rel["pinset"],
            installer={
                "filename": "install.sh",
                "revision": 23,
                "sha256": sha256_hex(rel["installer_file"].read_bytes()),
            },
        )
        m23_p = work / "m23.json"
        m23_s = work / "m23.json.minisig"
        m23_p.write_bytes(m23_bytes)
        m23_s.write_bytes(sign_manifest(m23_bytes, self.sec_path, self.platform_pin, lambda: "", repo_root=REPO_ROOT))
        dest.ledger.clear()
        with self.assertRaises(Refusal) as active_dest_ctx:
            publish_release(
                manifest_path=m23_p,
                signature_path=m23_s,
                journal_dir=rel["dirs"]["journal"],
                desktop_dir=rel["dirs"]["desktop"],
                dest=dest,
                installer_file=rel["installer_file"],
            )
        self.assertEqual(active_dest_ctx.exception.name, SCHEMA_INVALID)
        self.assertIn("active", str(active_dest_ctx.exception))
        self.assertEqual([e for e in dest.ledger if e.method != "get"], [])

        # Confirm unbridged staging lane still allows omitting all PQ inputs on a rev-24 manifest.
        ms_bytes = generate_platform_manifest(
            version=None,
            catalogue_revision=3,
            lane="staging",
            created_unix=1700000010,
            minimum_installer_revision=20,
            source_commit="3075c36b12fad469d4c9c0ab4555908fe8ecca1b",
            platform_key_id=self.platform_pin.key_id,
            repo_root=REPO_ROOT,
            journal_dir=rel["dirs"]["journal"],
            desktop_dir=rel["dirs"]["desktop"],
            journal_origin="https://updates.solstone.app",
            pins=rel["pinset"],
            installer={
                "filename": "install.sh",
                "revision": 24,
                "sha256": sha256_hex(rel["installer_file"].read_bytes()),
            },
        )
        ms_p = work / "ms.json"
        ms_s = work / "ms.json.minisig"
        ms_p.write_bytes(ms_bytes)
        ms_s.write_bytes(sign_manifest(ms_bytes, self.sec_path, self.platform_pin, lambda: "", repo_root=REPO_ROOT))
        staging_dest = FixtureDestination(pinset=rel["pinset"], platform_pin=self.platform_pin)
        staging_rep = publish_release(
            manifest_path=ms_p,
            signature_path=ms_s,
            journal_dir=rel["dirs"]["journal"],
            desktop_dir=rel["dirs"]["desktop"],
            dest=staging_dest,
            installer_file=rel["installer_file"],
            expect_latest_absent=True,
        )
        self.assertTrue(staging_rep.latest_promoted)

        # F18: Derive min_bootstrap_revision from validated native .release across both arches.
        # A mixed cut (rev-23 platform installer + bridge journal min_bootstrap_revision=5) MUST
        # refuse omitting PQ inputs on release lane with zero destination writes, while an ordinary
        # rev-23 installer + pre-bridge journal (min_bootstrap_revision=4) succeeds without PQ!
        from tools.fixture_builder import build_tiny_natives  # noqa: E402

        for label, boot_rev, min_boot_rev, expect_ok in (
            ("rev23_boot4_prebridge", 4, 4, True),
            ("rev23_boot5_mixed_bridge", 5, 5, False),
        ):
            ndir = work / f"nat-{label}"
            b_script = (
                f"#!/bin/sh\nBOOTSTRAP_REVISION={boot_rev}\nBOOTSTRAP_CONTRACT_VERSION=2\n"
                "BOOTSTRAP_PLATFORM_TAKEOVER=1\nexit 0\n"
            ).encode("utf-8")
            b_pins, b_dirs = build_tiny_natives(
                ndir,
                bootstrap_script=b_script,
                min_bootstrap_revision=min_boot_rev,
                desktop_version="2.0.50",
                desktop_arches=("x86_64", "aarch64"),
            )
            inst_d = work / f"inst-{label}"
            inst_d.mkdir(parents=True, exist_ok=True)
            inst_f = inst_d / "install.sh"
            inst_f.write_bytes(b"#!/bin/sh\nINSTALLER_REVISION=23\n")
            mb = generate_platform_manifest(
                version=None,
                catalogue_revision=1,
                lane="release",
                created_unix=1700000012,
                minimum_installer_revision=20,
                source_commit="3075c36b12fad469d4c9c0ab4555908fe8ecca1b",
                platform_key_id=self.platform_pin.key_id,
                repo_root=REPO_ROOT,
                journal_dir=b_dirs["journal"],
                desktop_dir=b_dirs["desktop"],
                journal_origin="https://updates.solstone.app",
                pins=b_pins,
                installer={"filename": "install.sh", "revision": 23, "sha256": sha256_hex(inst_f.read_bytes())},
            )
            # Confirm schema strictly omits provenance.bootstrap.minimum_revision
            self.assertNotIn("minimum_revision", json.loads(mb)["components"]["journal"]["provenance"]["bootstrap"])
            mp = work / f"m-{label}.json"
            ms = work / f"m-{label}.json.minisig"
            mp.write_bytes(mb)
            ms.write_bytes(sign_manifest(mb, self.sec_path, self.platform_pin, lambda: "", repo_root=REPO_ROOT))
            fresh_dest = FixtureDestination(pinset=b_pins, platform_pin=self.platform_pin)
            if expect_ok:
                rep = publish_release(
                    manifest_path=mp,
                    signature_path=ms,
                    journal_dir=b_dirs["journal"],
                    desktop_dir=b_dirs["desktop"],
                    dest=fresh_dest,
                    installer_file=inst_f,
                    expect_latest_absent=True,
                )
                self.assertTrue(rep.latest_promoted)
            else:
                with self.assertRaises(Refusal) as mix_ctx:
                    publish_release(
                        manifest_path=mp,
                        signature_path=ms,
                        journal_dir=b_dirs["journal"],
                        desktop_dir=b_dirs["desktop"],
                        dest=fresh_dest,
                        installer_file=inst_f,
                        expect_latest_absent=True,
                    )
                self.assertEqual(mix_ctx.exception.name, SCHEMA_INVALID)
                self.assertIn("min_bootstrap_revision=5", str(mix_ctx.exception))
                self.assertEqual(fresh_dest.ledger, [])

        # Asymmetric arch check: x86_64 has min_bootstrap_revision=4, aarch64 has min_bootstrap_revision=5.
        from unittest.mock import patch as _patch  # noqa: E402
        from solstone_platform.sign import ephemeral_keypair as _eph  # noqa: E402

        with _eph("asym-journal") as (aj_sec, aj_pub, aj_pin):
            asym_dir = work / "nat-asym"
            b5_script = b"#!/bin/sh\nBOOTSTRAP_REVISION=5\nBOOTSTRAP_CONTRACT_VERSION=2\nBOOTSTRAP_PLATFORM_TAKEOVER=1\nexit 0\n"
            with _patch("tools.fixture_builder.ephemeral_keypair") as m_eph:
                from contextlib import contextmanager as _cm  # noqa: E402

                @_cm
                def _yield_same(*_a, **_kw):
                    yield aj_sec, aj_pub, aj_pin

                m_eph.side_effect = _yield_same
                a_pins, a_dirs = build_tiny_natives(
                    asym_dir,
                    bootstrap_script=b5_script,
                    min_bootstrap_revision=4,
                    desktop_version="2.0.50",
                    desktop_arches=("x86_64", "aarch64"),
                )
            # Re-sign only linux-aarch64 .release with min_bootstrap_revision=5
            aa_dir = a_dirs["journal"] / "linux-aarch64"
            rel_p = next(aa_dir.glob("solstone-journal-*-linux-aarch64.release"))
            rel_p.write_text(rel_p.read_text().replace("min_bootstrap_revision=4", "min_bootstrap_revision=5"), encoding="utf-8")
            sha_p = next(aa_dir.glob("solstone-journal-*-linux-aarch64.sha256"))
            new_sha_lines = []
            for ln in sha_p.read_text().splitlines():
                _, fn = ln.split(None, 1)
                new_sha_lines.append(f"{sha256_hex((aa_dir / fn).read_bytes())}  {fn}\n")
            sha_p.write_text("".join(new_sha_lines), encoding="utf-8")
            man_p = next(aa_dir.glob("solstone-journal-*-linux-aarch64.manifest.json"))
            mobj = json.loads(man_p.read_text())
            for fn in list(mobj["files"]):
                mobj["files"][fn] = sha256_hex((aa_dir / fn).read_bytes())
            man_p.write_bytes(json.dumps(mobj, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            subprocess.run(
                ["minisign", "-S", "-W", "-s", str(aj_sec), "-m", str(man_p), "-x", str(man_p) + ".minisig"],
                check=True, capture_output=True,
            )
            inst_ad = work / "inst-asym"
            inst_ad.mkdir(parents=True, exist_ok=True)
            inst_a = inst_ad / "install.sh"
            inst_a.write_bytes(b"#!/bin/sh\nINSTALLER_REVISION=23\n")
            ma_b = generate_platform_manifest(
                version=None,
                catalogue_revision=1,
                lane="release",
                created_unix=1700000013,
                minimum_installer_revision=20,
                source_commit="3075c36b12fad469d4c9c0ab4555908fe8ecca1b",
                platform_key_id=self.platform_pin.key_id,
                repo_root=REPO_ROOT,
                journal_dir=a_dirs["journal"],
                desktop_dir=a_dirs["desktop"],
                journal_origin="https://updates.solstone.app",
                pins=a_pins,
                installer={"filename": "install.sh", "revision": 23, "sha256": sha256_hex(inst_a.read_bytes())},
            )
            ma_p, ma_s = work / "m-asym.json", work / "m-asym.json.minisig"
            ma_p.write_bytes(ma_b)
            ma_s.write_bytes(sign_manifest(ma_b, self.sec_path, self.platform_pin, lambda: "", repo_root=REPO_ROOT))
            asym_dest = FixtureDestination(pinset=a_pins, platform_pin=self.platform_pin)
            with self.assertRaises(Refusal) as asym_ctx:
                publish_release(
                    manifest_path=ma_p,
                    signature_path=ma_s,
                    journal_dir=a_dirs["journal"],
                    desktop_dir=a_dirs["desktop"],
                    dest=asym_dest,
                    installer_file=inst_a,
                    expect_latest_absent=True,
                )
            self.assertEqual(asym_ctx.exception.name, SCHEMA_INVALID)
            self.assertIn("min_bootstrap_revision=5", str(asym_ctx.exception))
            self.assertEqual(asym_dest.ledger, [])

        # Finding 3: legitimate renewal past policy expiry preserves authenticated generation ordering,
        # while rollback over an expired bundle and corrupt/unverifiable previous trust both refuse before CAS.
        later_now = now + 95 * 86400  # trust1 (90d validity) is now expired!
        pol2_spec = work / "pol2.json"
        pol2_spec.write_text(json.dumps({
            "root_generation": 1,
            "generation": 2,
            "issued": later_now - 60,
            "validity_days": 90,
            "signers": [{
                "public_key": str(keys / "leaf-1.pub"),
                "role": "release",
                "scopes": [{"product": PQ_PRODUCT_LINUX_TREE, "lanes": ["release"], "arches": ["aarch64", "x86_64"]}],
            }],
            "revoked": [],
        }), encoding="utf-8")
        pol2 = work / "policy-g2.cose"
        trust2 = work / "trust-g2.cbor"
        run_s("policy", "--root", str(keys / "root-1.seed"), "--spec", str(pol2_spec), "--out", str(pol2))
        run_s("bundle", "--policy", str(pol2), "--out", str(trust2), "--root-pub", str(keys / "root-1.pub"), "--now", str(later_now))

        (work / "adv3").mkdir(parents=True, exist_ok=True)
        adv3_p, adv3_sig_p, adv3_b, adv3_sb = _sign_advisory(
            work / "adv3", self.sec_path, 3, expires_unix=later_now + 25 * 86400
        )
        h3_path = work / "handoff-3.json"
        staged3 = work / "staged-3"
        build_pq_handoff(
            manifest_path=rel["manifest_path"],
            signature_path=rel["signature_path"],
            journal_dir=rel["dirs"]["journal"],
            desktop_dir=rel["dirs"]["desktop"],
            installer_file=rel["installer_file"],
            advisory_path=adv3_p,
            advisory_sig_path=adv3_sig_p,
            platform_pin=self.platform_pin,
            handoff_out=h3_path,
            staged_out=staged3,
            now_unix=later_now,
        )
        offer3 = work / "offer-3.cose"
        run_s(
            "offer",
            "--config", str(cfg),
            "--handoff", str(h3_path),
            "--staged", str(staged3),
            "--bundle", str(trust2),
            "--published-head", str(offer2),
            "--renew",
            "--out", str(offer3),
            "--now", str(later_now),
        )
        # First corrupt destination trust.cbor -> MUST refuse before any PUT/CAS!
        saved_trust_obj = dest.objects[TRUST_KEY]
        dest.objects[TRUST_KEY] = StoredObject(
            body=b"not-valid-cbor-trust-bundle",
            etag='"corrupt-1"',
            content_type=CT_CBOR,
            cache_control=POINTER_CACHE_CONTROL,
        )
        dest.ledger.clear()
        with self.assertRaises(Refusal) as bad_hist_ctx:
            publish_pq_renewal(
                dest=dest,
                lane="release",
                staged_dir=staged3,
                pq_verifier_bin=signer_path,
                pq_trust_path=trust2,
                pq_offer_path=offer3,
                pq_policy_path=pol2,
                advisory_path=adv3_p,
                advisory_sig_path=adv3_sig_p,
                pq_root_pub_path=keys / "root-1.pub",
                now_unix=later_now,
            )
        self.assertEqual(bad_hist_ctx.exception.name, RELEASE_COHERENCE)
        self.assertEqual([e for e in dest.ledger if e.method != "get"], [])

        # Restore genuine expired trust1 -> legitimate gen-2 renewal PAST EXPIRY succeeds!
        dest.objects[TRUST_KEY] = saved_trust_obj
        r3_rep = publish_pq_renewal(
            dest=dest,
            lane="release",
            staged_dir=staged3,
            pq_verifier_bin=signer_path,
            pq_trust_path=trust2,
            pq_offer_path=offer3,
            pq_policy_path=pol2,
            advisory_path=adv3_p,
            advisory_sig_path=adv3_sig_p,
            pq_root_pub_path=keys / "root-1.pub",
            expected_prev_offer_sha256=sha256_hex(offer2.read_bytes()),
            expected_prev_trust_sha256=sha256_hex(trust1.read_bytes()),
            expected_prev_advisory_sha256=sha256_hex(adv2_p.read_bytes()),
            expected_prev_advisory_sig_sha256=sha256_hex(adv2_sig_p.read_bytes()),
            now_unix=later_now,
        )
        self.assertTrue(r3_rep.trust_promoted)
        self.assertTrue(r3_rep.offer_promoted)
        self.assertEqual(r3_rep.policy_generation, 2)

        # Even once trust2 expires later, rolling back to a freshly signed gen-1 policy MUST refuse ROLLBACK_REFUSED!
        much_later = later_now + 95 * 86400
        pol1_re_spec = work / "pol1-re.json"
        pol1_re_spec.write_text(json.dumps({
            "root_generation": 1,
            "generation": 1,
            "issued": much_later - 60,
            "validity_days": 90,
            "signers": [{
                "public_key": str(keys / "leaf-1.pub"),
                "role": "release",
                "scopes": [{"product": PQ_PRODUCT_LINUX_TREE, "lanes": ["release"], "arches": ["aarch64", "x86_64"]}],
            }],
            "revoked": [],
        }), encoding="utf-8")
        pol1_re = work / "policy-g1-re.cose"
        trust1_re = work / "trust-g1-re.cbor"
        run_s("policy", "--root", str(keys / "root-1.seed"), "--spec", str(pol1_re_spec), "--out", str(pol1_re))
        run_s("bundle", "--policy", str(pol1_re), "--out", str(trust1_re), "--root-pub", str(keys / "root-1.pub"), "--now", str(much_later))
        (work / "adv4").mkdir(parents=True, exist_ok=True)
        adv4_p, adv4_sig_p, _, _ = _sign_advisory(
            work / "adv4", self.sec_path, 4, expires_unix=much_later + 25 * 86400
        )
        h4_path = work / "handoff-4.json"
        staged4 = work / "staged-4"
        build_pq_handoff(
            manifest_path=rel["manifest_path"],
            signature_path=rel["signature_path"],
            journal_dir=rel["dirs"]["journal"],
            desktop_dir=rel["dirs"]["desktop"],
            installer_file=rel["installer_file"],
            advisory_path=adv4_p,
            advisory_sig_path=adv4_sig_p,
            platform_pin=self.platform_pin,
            handoff_out=h4_path,
            staged_out=staged4,
            now_unix=much_later,
        )
        offer4 = work / "offer-4.cose"
        run_s(
            "offer",
            "--config", str(cfg),
            "--handoff", str(h4_path),
            "--staged", str(staged4),
            "--bundle", str(trust1_re),
            "--published-head", str(offer3),
            "--renew",
            "--out", str(offer4),
            "--now", str(much_later),
        )
        dest.ledger.clear()
        with self.assertRaises(Refusal) as rb_ctx:
            publish_pq_renewal(
                dest=dest,
                lane="release",
                staged_dir=staged4,
                pq_verifier_bin=signer_path,
                pq_trust_path=trust1_re,
                pq_offer_path=offer4,
                pq_policy_path=pol1_re,
                advisory_path=adv4_p,
                advisory_sig_path=adv4_sig_p,
                pq_root_pub_path=keys / "root-1.pub",
                now_unix=much_later,
            )
        self.assertEqual(rb_ctx.exception.name, ROLLBACK_REFUSED)
        self.assertEqual([e for e in dest.ledger if e.method != "get"], [])


if __name__ == "__main__":
    unittest.main()
