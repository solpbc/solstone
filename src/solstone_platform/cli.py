# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Command-line interface for platform release manifest generation, signing, and publication."""

import argparse
import json
import os
from pathlib import Path
import stat
import sys

from solstone_platform.generate import generate_platform_manifest
from solstone_platform.pins import (
    embedded_pins,
    load_pin_file,
    require_production_openpgp_pin,
    require_production_platform_pin,
)
from solstone_platform.pq_auth import (
    PQ_PRODUCT_LINUX_TREE,
    build_pq_handoff,
    publish_pq_renewal,
)
from solstone_platform.publish import publish_release
from solstone_platform.recut import prepare_recut
from solstone_platform.repo_publish import build_repos, publish_repos
from solstone_platform.r2 import R2Config, R2Destination
from solstone_platform.redact import redact_sensitive_text
from solstone_platform.refusals import (
    FIXTURE_KEY_REFUSED,
    PASSPHRASE_SOURCE_INVALID,
    PRODUCTION_UNAVAILABLE,
    SCHEMA_INVALID,
    Refusal,
)
from solstone_platform.schema import parse_catalogue_revision
from solstone_platform.sign import sign_manifest


def get_repo_root() -> Path:
    # Walk up to locate compat/minimum_installer_revision or Makefile
    curr = Path.cwd()
    while curr != curr.parent:
        if (curr / "compat" / "minimum_installer_revision").is_file():
            return curr
        curr = curr.parent
    return Path.cwd()


def read_passphrase_file(path: Path) -> str:
    """Read one private, caller-owned passphrase line without exposing it in argv."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError as err:
        raise Refusal(PASSPHRASE_SOURCE_INVALID, "passphrase file must be a readable non-symlink file") from err
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise Refusal(PASSPHRASE_SOURCE_INVALID, "passphrase file must be a regular file")
        if file_stat.st_uid != os.geteuid():
            raise Refusal(PASSPHRASE_SOURCE_INVALID, "passphrase file must be owned by the caller")
        if file_stat.st_mode & 0o077:
            raise Refusal(PASSPHRASE_SOURCE_INVALID, "passphrase file must not be accessible by group or other")
        raw = os.read(fd, 4097)
        if len(raw) > 4096:
            raise Refusal(PASSPHRASE_SOURCE_INVALID, "passphrase file exceeds 4096 bytes")
        text = raw.decode("utf-8")
    except UnicodeDecodeError as err:
        raise Refusal(PASSPHRASE_SOURCE_INVALID, "passphrase file could not be read as UTF-8") from err
    finally:
        os.close(fd)
    if text.endswith("\n"):
        text = text[:-1]
    if not text or "\n" in text or "\r" in text or "\x00" in text:
        raise Refusal(PASSPHRASE_SOURCE_INVALID, "passphrase file must contain exactly one non-empty line")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="solstone_platform",
        description="Solstone Platform Release Generator & Publisher",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # generate subcommand
    p_gen = subparsers.add_parser("generate", help="Generate canonical platform.json manifest")
    p_gen.add_argument("--catalogue-revision", default="1", help="catalogue revision (positive integer; catalogue version is derived from the journal version)")
    p_gen.add_argument("--lane", required=True, choices=["release", "staging", "dev"], help="Release lane")
    p_gen.add_argument("--created-unix", type=int, required=True, help="Unix timestamp in seconds")
    p_gen.add_argument("--source-commit", required=True, help="40-character lowercase commit hash")
    p_gen.add_argument("--platform-key-id", help="16-character uppercase hex platform key ID")
    p_gen.add_argument("--platform-pub", type=Path, help="Path to platform.pub key file")
    p_gen.add_argument("--journal-dir", type=Path, required=True, help="Path to solstone-journal release dir")
    p_gen.add_argument("--desktop-dir", type=Path, required=True, help="Path to solstone-linux release dir")
    p_gen.add_argument("--journal-origin", required=True, help="Journal origin URL (https:// or loopback)")
    p_gen.add_argument("--bootstrap-file", type=Path, help="Explicit path to bootstrap install.sh")
    p_gen.add_argument("--out", type=Path, help="Output file path (default stdout)")

    # sign subcommand
    p_sign = subparsers.add_parser("sign", help="Sign platform.json manifest with Minisign")
    p_sign.add_argument("--manifest", type=Path, required=True, help="Path to platform.json")
    p_sign.add_argument("--secret-key", type=Path, required=True, help="Path to minisign secret key")
    p_sign.add_argument("--passphrase-file", type=Path, help="Private file containing the encrypted-key passphrase")
    p_sign.add_argument("--platform-pub", type=Path, help="Path to platform public key file")
    p_sign.add_argument("--out", type=Path, help="Output signature file (default platform.json.minisig)")
    p_sign.add_argument("--acknowledge-production", action="store_true", help="Acknowledge production signing")

    # publish subcommand
    p_pub = subparsers.add_parser("publish", help="Publish release manifest and promote latest pointer")
    p_pub.add_argument("--manifest", type=Path, required=True, help="Path to platform.json")
    p_pub.add_argument("--signature", type=Path, required=True, help="Path to platform.json.minisig")
    p_pub.add_argument("--journal-dir", type=Path, required=True, help="Path to solstone-journal release dir")
    p_pub.add_argument("--desktop-dir", type=Path, required=True, help="Path to solstone-linux release dir")
    p_pub.add_argument("--bootstrap-file", type=Path, help="Explicit path to bootstrap install.sh")
    p_pub.add_argument("--installer-file", type=Path, help="The installer copy the catalogue names (prepared installer/install.sh)")
    p_pub.add_argument("--acknowledge-production", action="store_true", help="Acknowledge production publishing")
    expectations = p_pub.add_mutually_exclusive_group()
    expectations.add_argument("--expected-latest-receipt", type=Path, help="prepare-recut receipt binding the expected base")
    expectations.add_argument("--expect-latest-absent", action="store_true", help="Explicitly authorize the first platform publication")
    p_pub.add_argument("--require-pq", action="store_true", help="Require ML-DSA-65 second-signature inputs during publish")
    p_pub.add_argument("--pq-verifier-bin", type=Path, help="External ML-DSA-65 verifier binary")
    p_pub.add_argument("--pq-trust", type=Path, help="Path to signed trust.cbor bundle")
    p_pub.add_argument("--pq-offer", type=Path, help="Path to signed offer.cose")
    p_pub.add_argument("--pq-policy", type=Path, help="Path to immutable signed policy .cose matching trust.cbor")
    p_pub.add_argument("--pq-transition", type=Path, action="append", default=[], help="Path to immutable root transition .cbor (repeatable)")
    p_pub.add_argument("--pq-advisory", type=Path, help="Path to signed security advisory JSON")
    p_pub.add_argument("--pq-advisory-sig", type=Path, help="Path to detached minisign signature for advisory JSON")
    p_pub.add_argument("--pq-product", default=PQ_PRODUCT_LINUX_TREE, help="Update-auth product scope")
    offer_exp = p_pub.add_mutually_exclusive_group()
    offer_exp.add_argument("--pq-expected-prev-offer-sha256", help="Expected SHA-256 of currently published offer.cose")
    offer_exp.add_argument("--pq-expect-offer-absent", action="store_true", help="Expect offer.cose pointer to be absent")
    trust_exp = p_pub.add_mutually_exclusive_group()
    trust_exp.add_argument("--pq-expected-prev-trust-sha256", help="Expected SHA-256 of currently published trust.cbor")
    trust_exp.add_argument("--pq-expect-trust-absent", action="store_true", help="Expect trust.cbor pointer to be absent")
    p_pub.add_argument("--pq-expected-prev-advisory-sha256", help="Expected SHA-256 of currently published advisory.json")
    p_pub.add_argument("--pq-expected-prev-advisory-sig-sha256", help="Expected SHA-256 of currently published advisory.json.minisig")
    p_pub.add_argument("--pq-expect-advisory-absent", action="store_true", help="Expect security advisory pointers to be absent")

    # build-pq-handoff subcommand
    p_handoff = subparsers.add_parser(
        "build-pq-handoff",
        help="Build solpbc-update-handoff/1 JSON and local staged origin tree offline",
    )
    p_handoff.add_argument("--manifest", type=Path, required=True, help="Path to platform.json")
    p_handoff.add_argument("--signature", type=Path, required=True, help="Path to platform.json.minisig")
    p_handoff.add_argument("--journal-dir", type=Path, required=True, help="Path to solstone-journal release dir")
    p_handoff.add_argument("--desktop-dir", type=Path, required=True, help="Path to solstone-linux release dir")
    p_handoff.add_argument("--installer-file", type=Path, required=True, help="Path to the named install.sh copy")
    p_handoff.add_argument("--bootstrap-file", type=Path, help="Explicit path to bootstrap install.sh")
    p_handoff.add_argument("--advisory", type=Path, help="Path to signed security advisory JSON")
    p_handoff.add_argument("--advisory-sig", type=Path, help="Path to detached minisign signature for advisory JSON")
    p_handoff.add_argument("--product", default=PQ_PRODUCT_LINUX_TREE, help="Update-auth product scope")
    p_handoff.add_argument("--platform-pub", type=Path, help="Optional platform public key override for non-production fixtures")
    p_handoff.add_argument("--out", type=Path, required=True, help="Output handoff JSON path")
    p_handoff.add_argument("--staged-out", type=Path, required=True, help="Empty output directory for origin-relative staged bytes")

    # publish-pq-renewal subcommand
    p_renew = subparsers.add_parser(
        "publish-pq-renewal",
        help="Publish a renewed ML-DSA-65 offer and advisory on an unchanged lane without modifying latest",
    )
    p_renew.add_argument("--lane", required=True, choices=["release", "staging", "dev"], help="Release lane")
    p_renew.add_argument("--product", default=PQ_PRODUCT_LINUX_TREE, help="Update-auth product scope")
    p_renew.add_argument("--staged", type=Path, required=True, help="Local staged origin-relative release targets directory")
    p_renew.add_argument("--pq-verifier-bin", type=Path, required=True, help="External ML-DSA-65 verifier binary")
    p_renew.add_argument("--pq-trust", type=Path, required=True, help="Path to signed trust.cbor bundle")
    p_renew.add_argument("--pq-offer", type=Path, required=True, help="Path to renewed offer.cose")
    p_renew.add_argument("--pq-policy", type=Path, help="Path to immutable signed policy .cose (required when trust.cbor changes)")
    p_renew.add_argument("--pq-transition", type=Path, action="append", default=[], help="Path to immutable root transition .cbor (repeatable)")
    p_renew.add_argument("--advisory", type=Path, help="Path to signed security advisory JSON")
    p_renew.add_argument("--advisory-sig", type=Path, help="Path to detached minisign signature for advisory JSON")
    r_offer_exp = p_renew.add_mutually_exclusive_group()
    r_offer_exp.add_argument("--expected-prev-offer-sha256", help="Expected SHA-256 of currently published offer.cose")
    r_offer_exp.add_argument("--expect-offer-absent", action="store_true", help="Expect offer.cose pointer to be absent")
    r_trust_exp = p_renew.add_mutually_exclusive_group()
    r_trust_exp.add_argument("--expected-prev-trust-sha256", help="Expected SHA-256 of currently published trust.cbor")
    r_trust_exp.add_argument("--expect-trust-absent", action="store_true", help="Expect trust.cbor pointer to be absent")
    p_renew.add_argument("--expected-prev-advisory-sha256", help="Expected SHA-256 of currently published advisory.json")
    p_renew.add_argument("--expected-prev-advisory-sig-sha256", help="Expected SHA-256 of currently published advisory.json.minisig")
    p_renew.add_argument("--expect-advisory-absent", action="store_true", help="Expect security advisory pointers to be absent")
    p_renew.add_argument("--acknowledge-production", action="store_true", help="Acknowledge production publishing")

    # prepare-recut subcommand
    p_recut = subparsers.add_parser("prepare-recut", help="Prepare a platform release from published components")
    p_recut.add_argument("--version", required=True, help="New catalogue coordinate X.Y.Z-rN, where X.Y.Z is the selected journal version")
    p_recut.add_argument(
        "--replace",
        action="append",
        default=[],
        metavar="COMPONENT=VERSION",
        help="Replace journal or desktop with an exact published version. Repeat once to replace both.",
    )
    p_recut.add_argument("--out", type=Path, required=True, help="Final prepared release directory")
    p_recut.add_argument("--created-unix", type=int, help="Fixed creation epoch for deterministic preparation")

    # build-repos subcommand
    p_brepos = subparsers.add_parser("build-repos", help="Build and sign APT and RPM package repositories")
    p_brepos.add_argument("--manifest", type=Path, required=True, help="Path to platform.json")
    p_brepos.add_argument("--signature", type=Path, required=True, help="Path to platform.json.minisig")
    p_brepos.add_argument("--journal-dir", type=Path, required=True, help="Path to solstone-journal release dir")
    p_brepos.add_argument("--desktop-dir", type=Path, required=True, help="Path to solstone-linux release dir")
    p_brepos.add_argument("--gpg-secret-key", type=Path, required=True, help="Path to OpenPGP secret key file")
    p_brepos.add_argument("--passphrase-file", type=Path, help="Private file containing the encrypted-key passphrase")
    p_brepos.add_argument("--platform-pub", type=Path, help="Path to platform public key file")
    p_brepos.add_argument("--out", type=Path, required=True, help="Output directory for staged repositories")
    p_brepos.add_argument("--acknowledge-production", action="store_true", help="Acknowledge production signing")
    p_brepos.add_argument("--require-pq", action="store_true", help="Require ML-DSA-65 verification of staged package inputs")
    p_brepos.add_argument("--pq-verifier-bin", type=Path, help="Path to solpbc-update-sign executable")
    p_brepos.add_argument("--pq-verifier-sha256", type=str, help="Expected SHA-256 hex digest of solpbc-update-sign executable")
    p_brepos.add_argument("--pq-trust", type=Path, help="Path to ML-DSA-65 trust.cbor bundle")
    p_brepos.add_argument("--pq-offer", type=Path, help="Path to ML-DSA-65 offer.cose")
    p_brepos.add_argument("--pq-staged", type=Path, help="Path to staged origin-relative directory verified by offer.cose")
    p_brepos.add_argument("--pq-root-pub", type=Path, help="Non-production ML-DSA-65 root public key (rejected in production)")

    # publish-repos subcommand
    p_prepos = subparsers.add_parser("publish-repos", help="Atomically publish staged APT and RPM package repositories")
    p_prepos.add_argument("--repo-dir", type=Path, required=True, help="Path to staged repository directory containing repo-manifest.json")
    p_prepos.add_argument("--acknowledge-production", action="store_true", help="Acknowledge production publishing")
    p_prepos.add_argument("--require-pq", action="store_true", help="Require ML-DSA-65 verification of staged package inputs")
    p_prepos.add_argument("--pq-verifier-bin", type=Path, help="Path to solpbc-update-sign executable")
    p_prepos.add_argument("--pq-verifier-sha256", type=str, help="Expected SHA-256 hex digest of solpbc-update-sign executable")
    p_prepos.add_argument("--pq-trust", type=Path, help="Path to ML-DSA-65 trust.cbor bundle")
    p_prepos.add_argument("--pq-offer", type=Path, help="Path to ML-DSA-65 offer.cose")
    p_prepos.add_argument("--pq-staged", type=Path, help="Path to staged origin-relative directory verified by offer.cose")
    p_prepos.add_argument("--pq-root-pub", type=Path, help="Non-production ML-DSA-65 root public key (rejected in production)")

    args = parser.parse_args(argv)
    repo_root = get_repo_root()

    try:
        if args.subcommand == "generate":
            cat_rev = parse_catalogue_revision(args.catalogue_revision)

            key_id = args.platform_key_id
            if not key_id and args.platform_pub:
                pin = load_pin_file(args.platform_pub)
                key_id = pin.key_id
            if not key_id:
                # In production mode, require platform pin
                if os.environ.get("SOLSTONE_PLATFORM_PRODUCTION") == "ack":
                    prod_pin = require_production_platform_pin(repo_root)
                    key_id = prod_pin.key_id
                else:
                    raise Refusal(PRODUCTION_UNAVAILABLE, "--platform-key-id or --platform-pub required")

            manifest_bytes = generate_platform_manifest(
                version=None,
                lane=args.lane,
                created_unix=args.created_unix,
                source_commit=args.source_commit,
                platform_key_id=key_id,
                repo_root=repo_root,
                journal_dir=args.journal_dir,
                desktop_dir=args.desktop_dir,
                journal_origin=args.journal_origin,
                bootstrap_file=args.bootstrap_file,
                pins=embedded_pins(),  # CLI always uses embedded native pins
                catalogue_revision=cat_rev,
            )
            if args.out:
                args.out.write_bytes(manifest_bytes)
            else:
                sys.stdout.buffer.write(manifest_bytes)

        elif args.subcommand == "sign":
            manifest_bytes = args.manifest.read_bytes()
            production_pin = require_production_platform_pin(repo_root)
            if args.platform_pub:
                selected_pin = load_pin_file(args.platform_pub)
            else:
                selected_pin = production_pin
            is_production = selected_pin == production_pin
            if is_production and not args.acknowledge_production:
                raise Refusal(PRODUCTION_UNAVAILABLE, "--acknowledge-production required for production signing")
            if is_production and os.environ.get("SOLSTONE_PLATFORM_PRODUCTION") != "ack":
                raise Refusal(PRODUCTION_UNAVAILABLE, "SOLSTONE_PLATFORM_PRODUCTION=ack environment variable required")

            sig_bytes = sign_manifest(
                manifest_bytes=manifest_bytes,
                secret_key_path=args.secret_key,
                selected_pin=selected_pin,
                passphrase_callback=(
                    (lambda: read_passphrase_file(args.passphrase_file))
                    if args.passphrase_file
                    else None
                ),
                is_production=is_production,
                acknowledge_production=args.acknowledge_production,
                repo_root=repo_root,
            )
            out_path = args.out or args.manifest.with_name(args.manifest.name + ".minisig")
            out_path.write_bytes(sig_bytes)

        elif args.subcommand == "publish":
            if not args.acknowledge_production:
                raise Refusal(PRODUCTION_UNAVAILABLE, "--acknowledge-production required for production publishing")
            if os.environ.get("SOLSTONE_PLATFORM_PRODUCTION") != "ack":
                raise Refusal(PRODUCTION_UNAVAILABLE, "SOLSTONE_PLATFORM_PRODUCTION=ack environment variable required")
            if (args.expected_latest_receipt is None) == (not args.expect_latest_absent):
                raise Refusal(
                    PRODUCTION_UNAVAILABLE,
                    "exactly one of --expected-latest-receipt or --expect-latest-absent is required",
                )

            config = R2Config.from_env()
            if not config.endpoint or not config.bucket:
                raise Refusal(PRODUCTION_UNAVAILABLE, "R2 destination configuration missing in environment")

            dest = R2Destination(config)
            pq_any = any((
                args.require_pq,
                args.pq_verifier_bin is not None,
                args.pq_trust is not None,
                args.pq_offer is not None,
                args.pq_policy is not None,
                bool(args.pq_transition),
                args.pq_advisory is not None,
                args.pq_advisory_sig is not None,
                args.pq_expected_prev_offer_sha256 is not None,
                args.pq_expect_offer_absent,
                args.pq_expected_prev_trust_sha256 is not None,
                args.pq_expect_trust_absent,
                args.pq_expected_prev_advisory_sha256 is not None,
                args.pq_expected_prev_advisory_sig_sha256 is not None,
                args.pq_expect_advisory_absent,
            ))
            pub_kwargs: dict[str, object] = {
                "manifest_path": args.manifest,
                "signature_path": args.signature,
                "journal_dir": args.journal_dir,
                "desktop_dir": args.desktop_dir,
                "dest": dest,
                "bootstrap_file": args.bootstrap_file,
                "installer_file": args.installer_file,
                "expected_latest_receipt": args.expected_latest_receipt,
                "expect_latest_absent": args.expect_latest_absent,
            }
            if pq_any:
                if not args.pq_verifier_bin or not args.pq_trust or not args.pq_offer:
                    raise Refusal(
                        SCHEMA_INVALID,
                        "ML-DSA-65 publish requires --pq-verifier-bin, --pq-trust, and --pq-offer",
                    )
                pub_kwargs.update({
                    "pq_verifier_bin": args.pq_verifier_bin,
                    "pq_trust_path": args.pq_trust,
                    "pq_offer_path": args.pq_offer,
                    "pq_policy_path": args.pq_policy,
                    "pq_transition_paths": args.pq_transition,
                    "pq_advisory_path": args.pq_advisory,
                    "pq_advisory_sig_path": args.pq_advisory_sig,
                    "pq_product": args.pq_product,
                    "pq_expected_prev_offer_sha256": args.pq_expected_prev_offer_sha256,
                    "pq_expect_offer_absent": args.pq_expect_offer_absent,
                    "pq_expected_prev_trust_sha256": args.pq_expected_prev_trust_sha256,
                    "pq_expect_trust_absent": args.pq_expect_trust_absent,
                    "pq_expected_prev_advisory_sha256": args.pq_expected_prev_advisory_sha256,
                    "pq_expected_prev_advisory_sig_sha256": args.pq_expected_prev_advisory_sig_sha256,
                    "pq_expect_advisory_absent": args.pq_expect_advisory_absent,
                })
            report = publish_release(**pub_kwargs)
            print(f"Published {report.version} on lane '{report.lane}' (latest promoted: {report.latest_promoted})")

        elif args.subcommand == "build-pq-handoff":
            selected_pin = load_pin_file(args.platform_pub) if args.platform_pub else require_production_platform_pin(repo_root)
            handoff = build_pq_handoff(
                manifest_path=args.manifest,
                signature_path=args.signature,
                journal_dir=args.journal_dir,
                desktop_dir=args.desktop_dir,
                installer_file=args.installer_file,
                bootstrap_file=args.bootstrap_file,
                advisory_path=args.advisory,
                advisory_sig_path=args.advisory_sig,
                product=args.product,
                platform_pin=selected_pin,
                handoff_out=args.out,
                staged_out=args.staged_out,
            )
            print(json.dumps({
                "schema": handoff["schema"],
                "product": handoff["product"],
                "lane": handoff["lane"],
                "coordinate": handoff["release"]["coordinate"],
                "targets": len(handoff["targets"]),
                "advisory_sha256": handoff["advisory"]["sha256"] if "advisory" in handoff else None,
                "out": str(args.out),
                "staged_out": str(args.staged_out),
            }, sort_keys=True))

        elif args.subcommand == "publish-pq-renewal":
            if not args.acknowledge_production:
                raise Refusal(PRODUCTION_UNAVAILABLE, "--acknowledge-production required for production publishing")
            if os.environ.get("SOLSTONE_PLATFORM_PRODUCTION") != "ack":
                raise Refusal(PRODUCTION_UNAVAILABLE, "SOLSTONE_PLATFORM_PRODUCTION=ack environment variable required")

            config = R2Config.from_env()
            if not config.endpoint or not config.bucket:
                raise Refusal(PRODUCTION_UNAVAILABLE, "R2 destination configuration missing in environment")

            dest = R2Destination(config)
            report = publish_pq_renewal(
                dest=dest,
                lane=args.lane,
                product=args.product,
                staged_dir=args.staged,
                pq_verifier_bin=args.pq_verifier_bin,
                pq_trust_path=args.pq_trust,
                pq_offer_path=args.pq_offer,
                pq_policy_path=args.pq_policy,
                pq_transition_paths=args.pq_transition,
                advisory_path=args.advisory,
                advisory_sig_path=args.advisory_sig,
                expected_prev_offer_sha256=args.expected_prev_offer_sha256,
                expect_offer_absent=args.expect_offer_absent,
                expected_prev_trust_sha256=args.expected_prev_trust_sha256,
                expect_trust_absent=args.expect_trust_absent,
                expected_prev_advisory_sha256=args.expected_prev_advisory_sha256,
                expected_prev_advisory_sig_sha256=args.expected_prev_advisory_sig_sha256,
                expect_advisory_absent=args.expect_advisory_absent,
            )
            print(json.dumps({
                "product": report.product,
                "lane": report.lane,
                "coordinate": report.coordinate,
                "offer_sequence": report.offer_sequence,
                "offer_sha256": report.offer_sha256,
                "trust_sha256": report.trust_sha256,
                "policy_generation": report.policy_generation,
                "advisory_sequence": report.advisory_sequence,
                "advisory_sha256": report.advisory_sha256,
                "advisory_promoted": report.advisory_promoted,
                "trust_promoted": report.trust_promoted,
                "offer_promoted": report.offer_promoted,
            }, sort_keys=True))

        elif args.subcommand == "prepare-recut":
            replacements: dict[str, str] = {}
            for item in args.replace:
                if item.count("=") != 1:
                    raise Refusal(SCHEMA_INVALID, f"invalid --replace value: {item}")
                component, replacement_version = item.split("=", 1)
                if component in replacements:
                    raise Refusal(SCHEMA_INVALID, f"duplicate --replace component: {component}")
                replacements[component] = replacement_version

            config = R2Config.from_env()
            if not config.endpoint or not config.bucket:
                raise Refusal(PRODUCTION_UNAVAILABLE, "R2 destination configuration missing in environment")
            receipt = prepare_recut(
                version=args.version,
                replacements=replacements,
                output_dir=args.out,
                repo_root=repo_root,
                dest=R2Destination(config),
                created_unix=args.created_unix,
            )
            print(json.dumps(receipt, sort_keys=True))

        elif args.subcommand == "build-repos":
            production_platform_pin = require_production_platform_pin(repo_root)
            production_openpgp_pin = require_production_openpgp_pin(repo_root)
            selected_platform_pin = (
                load_pin_file(args.platform_pub)
                if args.platform_pub
                else production_platform_pin
            )
            is_production = selected_platform_pin == production_platform_pin
            if is_production and not args.acknowledge_production:
                raise Refusal(PRODUCTION_UNAVAILABLE, "--acknowledge-production required for production repository build")
            if is_production and os.environ.get("SOLSTONE_PLATFORM_PRODUCTION") != "ack":
                raise Refusal(PRODUCTION_UNAVAILABLE, "SOLSTONE_PLATFORM_PRODUCTION=ack environment variable required")
            if is_production and args.pq_root_pub is not None:
                raise Refusal(FIXTURE_KEY_REFUSED, "--pq-root-pub is forbidden for production repository builds")

            repo_manifest = build_repos(
                manifest_path=args.manifest,
                signature_path=args.signature,
                journal_dir=args.journal_dir,
                desktop_dir=args.desktop_dir,
                output_dir=args.out,
                gpg_secret_key_path=args.gpg_secret_key,
                passphrase_callback=(
                    (lambda: read_passphrase_file(args.passphrase_file))
                    if args.passphrase_file
                    else None
                ),
                repo_root=repo_root,
                selected_platform_pin=selected_platform_pin,
                selected_openpgp_pin=production_openpgp_pin,
                is_production=is_production,
                acknowledge_production=args.acknowledge_production,
                pq_verifier_bin=args.pq_verifier_bin,
                pq_verifier_sha256=args.pq_verifier_sha256,
                pq_trust_path=args.pq_trust,
                pq_offer_path=args.pq_offer,
                pq_staged_dir=args.pq_staged,
                pq_root_pub_path=args.pq_root_pub,
                require_pq=args.require_pq,
            )
            print(
                f"Built repositories for {repo_manifest['version']} on lane '{repo_manifest['lane']}' "
                f"({len(repo_manifest['immutable_objects'])} immutable, {len(repo_manifest['pointer_objects'])} pointers)"
            )

        elif args.subcommand == "publish-repos":
            if not args.acknowledge_production:
                raise Refusal(PRODUCTION_UNAVAILABLE, "--acknowledge-production required for production publishing")
            if os.environ.get("SOLSTONE_PLATFORM_PRODUCTION") != "ack":
                raise Refusal(PRODUCTION_UNAVAILABLE, "SOLSTONE_PLATFORM_PRODUCTION=ack environment variable required")
            if args.pq_root_pub is not None:
                raise Refusal(FIXTURE_KEY_REFUSED, "--pq-root-pub is forbidden for production repository publishing")

            config = R2Config.from_env()
            if not config.endpoint or not config.bucket:
                raise Refusal(PRODUCTION_UNAVAILABLE, "R2 destination configuration missing in environment")

            dest = R2Destination(config)
            report = publish_repos(
                repo_dir=args.repo_dir,
                dest=dest,
                repo_root=repo_root,
                pq_verifier_bin=args.pq_verifier_bin,
                pq_verifier_sha256=args.pq_verifier_sha256,
                pq_trust_path=args.pq_trust,
                pq_offer_path=args.pq_offer,
                pq_staged_dir=args.pq_staged,
                pq_root_pub_path=args.pq_root_pub,
                require_pq=args.require_pq,
            )
            print(
                f"Published repositories for {report.version} on lane '{report.lane}' "
                f"({report.immutable_count} immutable, {report.pointers_promoted}/{report.pointer_count} pointers promoted)"
            )

        return 0

    except Refusal as err:
        sys.stderr.write(f"Refusal: {redact_sensitive_text(str(err))}\n")
        return 1
    except Exception as err:
        sys.stderr.write(f"Error: {redact_sensitive_text(str(err))}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
