# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Build, sign, verify, and atomically publish APT and RPM package repositories."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable

from solstone_platform.archive import scan_deb_file, scan_rpm_file
from solstone_platform.canonical import canonical_json_bytes, parse_json_strict
from solstone_platform.destination import Destination
from solstone_platform.gpg_sign import (
    isolated_gnupghome,
    rpm_header_payload_continuity,
    verify_openpgp_signature,
    verify_signed_rpm,
)
from solstone_platform.ingest import verify_minisign_signature
from solstone_platform.metapkg import build_metapackage_for_arch
from solstone_platform.pins import (
    MinisignPin,
    OpenPGPPin,
    require_production_openpgp_pin,
    require_production_platform_pin,
)
from solstone_platform import pq_auth
from solstone_platform.publish import (
    _claim_immutable_object,
    _verify_immutable_object,
)
from solstone_platform.r2 import classify_destination_key
from solstone_platform.refusals import (
    CAPTURE_SYMLINK_TRAVERSAL,
    FIXTURE_KEY_REFUSED,
    PRODUCTION_UNAVAILABLE,
    PUBLISH_INDETERMINATE,
    RELEASE_COHERENCE,
    ROLLBACK_REFUSED,
    SAME_VERSION_DIFFERENT_BYTES,
    SCHEMA_INVALID,
    SIGNATURE_PIN_MISMATCH,
    UNSAFE_FILENAME,
    Refusal,
)
from solstone_platform.repo_apt import build_apt_repository
from solstone_platform.repo_rpm import build_rpm_repository
from solstone_platform.schema import (
    catalogue_coordinate,
    compare_catalogue_coordinates,
    load_platform_manifest_bytes,
)
from solstone_platform.targets import get_target_mapping

IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable"
POINTER_CACHE_CONTROL = "no-store, max-age=0"
_ADVISORY_REL_RE = re.compile(r"^security/advisories/([0-9a-f]{64})\.json(\.minisig)?$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SHARED_KEYRING_KEYS = frozenset(
    {
        "linux/keys/solstone-archive-keyring.gpg",
        "linux/keys/solstone-archive-keyring.asc",
        "linux/keys/solstone-archive-keyring.asc.minisig",
    }
)


def _classify_linux_repo_key(key: str, lane: str) -> str:
    """Classify a destination key restricted to generated Linux repo namespaces for `lane` plus shared keyring."""
    if lane not in ("release", "staging", "dev"):
        raise Refusal(SCHEMA_INVALID, f"invalid repository lane '{lane}'")
    kind = classify_destination_key(key)
    if key in _SHARED_KEYRING_KEYS:
        if kind != "pointer":
            raise Refusal(UNSAFE_FILENAME, f"keyring key '{key}' is not a pointer key")
        return kind
    allowed_prefixes = (
        f"linux/apt/pool/{lane}/",
        f"linux/apt/dists/{lane}/",
        f"linux/rpm/{lane}/",
    )
    if not key.startswith(allowed_prefixes):
        raise Refusal(
            UNSAFE_FILENAME,
            f"key '{key}' is outside generated Linux repository scope for lane '{lane}'",
        )
    return kind


@dataclass(frozen=True)
class RepoPublishReport:
    version: str
    lane: str
    immutable_count: int
    pointer_count: int
    pointers_promoted: int


def _content_type_for_repo_key(key: str) -> str:
    if key == "linux/keys/solstone-archive-keyring.asc":
        return "application/pgp-keys"
    if key.endswith("/Release") or key.endswith("/InRelease") or key.endswith("/Packages"):
        return "text/plain; charset=utf-8"
    if key.endswith("/Release.gpg") or key.endswith(".asc"):
        return "application/pgp-signature"
    if key.endswith("/repomd.xml"):
        return "application/xml"
    return "application/octet-stream"


def _locate_component_artifact(base_dir: Path, arch: str, filename: str) -> Path:
    arch_candidate = base_dir / f"linux-{arch}" / filename
    if arch_candidate.is_file():
        return arch_candidate
    flat_candidate = base_dir / filename
    if flat_candidate.is_file():
        return flat_candidate
    raise Refusal(
        RELEASE_COHERENCE,
        f"missing component package artifact '{filename}' for arch '{arch}' under {base_dir}",
    )


def _verify_component_package(
    path: Path,
    arch: str,
    variant_kind: str,
    manifest_entry: dict[str, Any],
) -> None:
    if not isinstance(manifest_entry, dict):
        raise Refusal(SCHEMA_INVALID, f"invalid manifest entry for {arch}/{variant_kind}")
    expected_filename = manifest_entry.get("filename")
    if path.name != expected_filename:
        raise Refusal(
            RELEASE_COHERENCE,
            f"filename mismatch for {arch}/{variant_kind}: {path.name} vs {expected_filename}",
        )
    data = path.read_bytes()
    actual_sha256 = hashlib.sha256(data).hexdigest()
    if actual_sha256 != manifest_entry.get("sha256") or len(data) != manifest_entry.get("bytes"):
        raise Refusal(
            SAME_VERSION_DIFFERENT_BYTES,
            f"digest or size mismatch on {path.name} against platform.json",
        )
    scanned = scan_deb_file(path) if variant_kind == "deb" else scan_rpm_file(path)
    actual_pkg_id = scanned.package_identity.to_dict() if scanned.package_identity else None
    if actual_pkg_id != manifest_entry.get("package_identity"):
        raise Refusal(
            RELEASE_COHERENCE,
            f"package_identity mismatch on {path.name}: {actual_pkg_id} vs {manifest_entry.get('package_identity')}",
        )
    if scanned.payload_build_id != manifest_entry.get("payload_build_id"):
        raise Refusal(
            RELEASE_COHERENCE,
            f"payload_build_id mismatch on {path.name}",
        )
    if scanned.inventory != manifest_entry.get("archive_inventory"):
        raise Refusal(
            RELEASE_COHERENCE,
            f"archive_inventory mismatch on {path.name}",
        )
    exe_info = manifest_entry.get("executable", {})
    exe_name = exe_info.get("name")
    if not exe_name or scanned.executable_sha256.get(exe_name) != exe_info.get("sha256"):
        raise Refusal(
            RELEASE_COHERENCE,
            f"executable digest mismatch on {path.name}",
        )


MAX_PQ_VERIFIER_BYTES = 256 * 1024 * 1024


def _parse_release_min_bootstrap_revision(path: Path) -> int:
    raw = path.read_text(encoding="utf-8", errors="strict")
    vals: dict[str, str] = {}
    for line in raw.splitlines():
        if "=" not in line:
            raise Refusal(SCHEMA_INVALID, f"malformed native release file {path}: missing '='")
        k, v = line.split("=", 1)
        if k in vals:
            raise Refusal(SCHEMA_INVALID, f"duplicate key '{k}' in native release file {path}")
        vals[k] = v
    raw_v = vals.get("min_bootstrap_revision", "")
    if not raw_v.isdigit() or raw_v.startswith("0") or int(raw_v) < 1:
        raise Refusal(SCHEMA_INVALID, f"invalid min_bootstrap_revision '{raw_v}' in {path}")
    return int(raw_v)


def _manifest_requires_pq_reason(
    manifest_obj: dict[str, Any],
    *,
    journal_dir: Path | None = None,
) -> str | None:
    if manifest_obj.get("lane") != "release":
        return None
    installer_block = manifest_obj.get("installer")
    inst_rev = installer_block.get("revision") if isinstance(installer_block, dict) else None
    if type(inst_rev) is int and inst_rev >= 24:
        return f"installer_revision={inst_rev}"
    if journal_dir is not None:
        j_comp = (manifest_obj.get("components") or {}).get("journal") or {}
        j_ver = j_comp.get("version")
        j_arches = sorted((j_comp.get("arches") or {}).keys())
        if isinstance(j_ver, str) and j_ver:
            for arch in j_arches:
                rel_name = f"solstone-journal-{j_ver}-linux-{arch}.release"
                for cand in (journal_dir / f"linux-{arch}" / rel_name, journal_dir / rel_name):
                    if cand.is_file():
                        min_boot = _parse_release_min_bootstrap_revision(cand)
                        if min_boot >= 5:
                            return f"min_bootstrap_revision={min_boot}"
                        break
    return None


def _check_pq_repo_args(
    *,
    pq_verifier_bin: Path | None,
    pq_verifier_sha256: str | None,
    pq_trust_path: Path | None,
    pq_offer_path: Path | None,
    pq_staged_dir: Path | None,
    pq_root_pub_path: Path | None,
    require_pq: bool,
    pq_now_unix: int | None,
    allow_non_production: bool,
) -> bool:
    if not isinstance(require_pq, bool):
        raise Refusal(SCHEMA_INVALID, "require_pq must be a boolean")
    if pq_now_unix is not None and (isinstance(pq_now_unix, bool) or not isinstance(pq_now_unix, int)):
        raise Refusal(SCHEMA_INVALID, "pq_now_unix must be an integer")
    if pq_now_unix is not None and not allow_non_production:
        raise Refusal(FIXTURE_KEY_REFUSED, "pq_now_unix is permitted only on authorized test fixtures")
    if pq_verifier_sha256 is not None and (
        not isinstance(pq_verifier_sha256, str) or not _HEX64_RE.fullmatch(pq_verifier_sha256)
    ):
        raise Refusal(SCHEMA_INVALID, "pq_verifier_sha256 must be a 64-character lowercase hex digest")
    any_set = require_pq or any(
        val is not None
        for val in (
            pq_verifier_bin,
            pq_verifier_sha256,
            pq_trust_path,
            pq_offer_path,
            pq_staged_dir,
            pq_root_pub_path,
            pq_now_unix,
        )
    )
    if not any_set:
        return False
    missing = [
        name
        for name, val in (
            ("pq_verifier_bin", pq_verifier_bin),
            ("pq_trust_path", pq_trust_path),
            ("pq_offer_path", pq_offer_path),
            ("pq_staged_dir", pq_staged_dir),
        )
        if val is None
    ]
    if not allow_non_production and pq_verifier_sha256 is None:
        missing.append("pq_verifier_sha256")
    if missing:
        raise Refusal(
            SCHEMA_INVALID,
            f"incomplete PQ repository verification arguments; missing: {', '.join(missing)}",
        )
    return True


def _capture_and_verify_pq_staged_offer(
    *,
    verifier_bin: Path,
    verifier_sha256: str | None,
    trust_path: Path,
    offer_path: Path,
    staged_dir: Path,
    lane: str,
    coordinate: str,
    root_bytes: bytes,
    tmp_root: Path,
    now_unix: int | None,
) -> tuple[dict[str, Any], str, str, Path, dict[str, tuple[Path, str, int]]]:
    """Capture verifier binary, staged_dir, trust.cbor, and offer.cose into private 0700 storage before running PQ verify."""
    captured_verifier = tmp_root / "pq-verifier"
    cap_verifier_sha, _ = pq_auth.capture_regular_file_stream(
        verifier_bin,
        captured_verifier,
        MAX_PQ_VERIFIER_BYTES,
        "pq verifier binary",
        allow_hardlinks=True,
    )
    if verifier_sha256 is not None and cap_verifier_sha != verifier_sha256:
        raise Refusal(
            SIGNATURE_PIN_MISMATCH,
            f"PQ verifier binary digest {cap_verifier_sha} does not match expected {verifier_sha256}",
        )
    os.chmod(captured_verifier, 0o700)

    root_file = tmp_root / "root.pub"
    root_fd = os.open(root_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0), 0o600)
    try:
        os.write(root_fd, root_bytes)
    finally:
        os.close(root_fd)

    trust_file = tmp_root / "trust.cbor"
    trust_bytes = pq_auth.capture_regular_file(
        trust_path,
        trust_file,
        pq_auth.MAX_TRUST_BUNDLE_BYTES,
        "pq trust bundle",
        allow_hardlinks=True,
    )
    trust_sha256 = hashlib.sha256(trust_bytes).hexdigest()

    offer_file = tmp_root / "offer.cose"
    offer_bytes = pq_auth.capture_regular_file(
        offer_path,
        offer_file,
        pq_auth.MAX_OFFER_BYTES,
        "pq offer",
        allow_hardlinks=True,
    )
    offer_sha256 = hashlib.sha256(offer_bytes).hexdigest()

    if staged_dir.is_symlink() or not staged_dir.is_dir():
        raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"pq_staged_dir must be a real directory: {staged_dir}")

    captured_staged_dir = tmp_root / "pq-staged"
    captured_staged_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    non_advisory: dict[str, tuple[Path, str, int]] = {}

    for root, dirs, files in os.walk(staged_dir, followlinks=False):
        root_path = Path(root)
        dirs.sort()
        for dname in dirs:
            dpath = root_path / dname
            if dpath.is_symlink():
                raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"symlink directory refused in pq_staged_dir: {dpath}")
        for fname in sorted(files):
            fpath = root_path / fname
            rel = fpath.relative_to(staged_dir).as_posix()
            classify_destination_key(rel)
            dst_path = captured_staged_dir / rel
            if rel.startswith("security/advisories/"):
                match = _ADVISORY_REL_RE.match(rel)
                if not match:
                    raise Refusal(RELEASE_COHERENCE, f"unexpected advisory file in pq_staged_dir: {rel}")
                max_len = pq_auth.MAX_ADVISORY_SIG_BYTES if match.group(2) else pq_auth.MAX_ADVISORY_BYTES
                pq_auth.capture_regular_file_stream(
                    fpath,
                    dst_path,
                    max_len,
                    f"staged advisory {rel}",
                    allow_hardlinks=True,
                )
                continue
            fsha, flen = pq_auth.capture_regular_file_stream(
                fpath,
                dst_path,
                pq_auth.MAX_STAGED_TARGET_BYTES,
                f"staged target {rel}",
                allow_hardlinks=True,
            )
            non_advisory[rel] = (dst_path, fsha, flen)

    if not non_advisory:
        raise Refusal(RELEASE_COHERENCE, "pq_staged_dir contains no release targets")

    report = pq_auth.run_verify(
        verifier_bin=captured_verifier,
        root_pub_path=root_file,
        bundle_path=trust_file,
        offer_path=offer_file,
        product=pq_auth.PQ_PRODUCT_LINUX_TREE,
        lane=lane,
        staged_dir=captured_staged_dir,
        now_unix=now_unix,
    )

    if report.get("bytes") != "all targets match":
        raise Refusal(
            RELEASE_COHERENCE,
            f"PQ verifier did not confirm staged bytes match (got {report.get('bytes')!r})",
        )
    offer_info = report.get("offer")
    if not isinstance(offer_info, dict):
        raise Refusal(RELEASE_COHERENCE, "PQ verify report missing offer metadata")
    if offer_info.get("coordinate") != coordinate:
        raise Refusal(
            RELEASE_COHERENCE,
            f"PQ offer coordinate {offer_info.get('coordinate')!r} does not match expected {coordinate!r}",
        )
    targets_count = offer_info.get("targets")
    if type(targets_count) is not int or targets_count != len(non_advisory):
        raise Refusal(
            RELEASE_COHERENCE,
            f"pq_staged_dir target count ({len(non_advisory)}) does not match PQ offer target count ({targets_count!r})",
        )
    offer_seq = offer_info.get("sequence")
    if type(offer_seq) is not int or offer_seq < 1:
        raise Refusal(RELEASE_COHERENCE, f"invalid PQ offer sequence in verify report: {offer_seq!r}")
    adv_seq = offer_info.get("advisory_sequence")
    if lane == "release":
        if type(adv_seq) is not int or adv_seq < 1:
            raise Refusal(
                RELEASE_COHERENCE,
                f"release-lane PQ offer requires positive integer advisory_sequence, got {adv_seq!r}",
            )
    elif adv_seq is not None and (type(adv_seq) is not int or adv_seq < 1):
        raise Refusal(RELEASE_COHERENCE, f"invalid PQ advisory_sequence in verify report: {adv_seq!r}")
    root_kid = report.get("root_kid")
    root_gen = report.get("root_generation")
    policy_gen = report.get("policy_generation")
    if (
        not isinstance(root_kid, str)
        or not _HEX64_RE.fullmatch(root_kid)
        or type(root_gen) is not int
        or root_gen < 1
        or type(policy_gen) is not int
        or policy_gen < 1
    ):
        raise Refusal(RELEASE_COHERENCE, "PQ verify report missing valid root/policy identifiers")

    return report, trust_sha256, offer_sha256, captured_staged_dir, non_advisory


def _expected_repo_components_from_manifest(
    manifest_obj: dict[str, Any],
    *,
    lane: str,
    coordinate: str,
    non_advisory: dict[str, tuple[Path, str, int]],
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], set[str], str]:
    """Return expected component descriptors keyed by (role, arch, fmt), arch set, and metapackage version."""
    components = manifest_obj.get("components", {})
    j_comp = components.get("journal")
    d_comp = components.get("desktop")
    if not isinstance(j_comp, dict) or not isinstance(d_comp, dict):
        raise Refusal(RELEASE_COHERENCE, "platform.json missing journal or desktop component")
    journal_version = str(j_comp["version"])
    catalogue_revision = int(manifest_obj.get("catalogue_revision", 1))
    if catalogue_revision < 1:
        raise Refusal(SCHEMA_INVALID, f"invalid catalogue_revision: {catalogue_revision}")
    expected_meta_version = f"{journal_version}-{catalogue_revision}"

    j_arches = j_comp.get("arches", {})
    d_arches = d_comp.get("arches", {})
    if not isinstance(j_arches, dict) or not isinstance(d_arches, dict) or not j_arches:
        raise Refusal(RELEASE_COHERENCE, "platform.json components must declare non-empty arches")
    if set(j_arches.keys()) != set(d_arches.keys()):
        raise Refusal(
            RELEASE_COHERENCE,
            f"journal and desktop arches do not match: {sorted(j_arches.keys())} vs {sorted(d_arches.keys())}",
        )

    expected: dict[tuple[str, str, str], dict[str, Any]] = {}
    role_map = (("journal", "solstone-journal", j_arches), ("desktop", "solstone-linux", d_arches))
    for role, pkg_name, arch_table in role_map:
        for arch in sorted(arch_table.keys()):
            variants = arch_table[arch]
            if not isinstance(variants, dict):
                raise Refusal(RELEASE_COHERENCE, f"{role} arch '{arch}' invalid in platform.json")
            for fmt in ("deb", "rpm"):
                entry = variants.get(fmt)
                if not isinstance(entry, dict):
                    raise Refusal(RELEASE_COHERENCE, f"{role} arch '{arch}' missing {fmt} variant")
                filename = entry.get("filename")
                exp_sha = entry.get("sha256")
                exp_bytes = entry.get("bytes")
                if (
                    not isinstance(filename, str)
                    or not filename
                    or not isinstance(exp_sha, str)
                    or not _HEX64_RE.fullmatch(exp_sha)
                    or type(exp_bytes) is not int
                    or exp_bytes < 1
                ):
                    raise Refusal(SCHEMA_INVALID, f"invalid manifest entry for {role}/{arch}/{fmt}")
                target_path = f"solstone/{lane}/{coordinate}/{filename}"
                captured = non_advisory.get(target_path)
                if captured is None:
                    raise Refusal(
                        RELEASE_COHERENCE,
                        f"PQ-authenticated staged_dir missing component target: {target_path}",
                    )
                cap_path, cap_sha, cap_len = captured
                if cap_sha != exp_sha or cap_len != exp_bytes:
                    raise Refusal(
                        SAME_VERSION_DIFFERENT_BYTES,
                        f"PQ-authenticated target {target_path} does not match platform.json digest/size",
                    )
                expected[(role, arch, fmt)] = {
                    "role": role,
                    "pkg_name": pkg_name,
                    "arch": arch,
                    "format": fmt,
                    "filename": filename,
                    "offer_target_path": target_path,
                    "captured_path": cap_path,
                    "input_sha256": cap_sha,
                    "input_bytes": cap_len,
                }
    return expected, set(j_arches.keys()), expected_meta_version


def _build_pq_input_verification(
    *,
    repo_root_dir: Path,
    immutable_map: dict[str, tuple[str, int]],
    manifest_obj: dict[str, Any],
    manifest_sha256: str,
    manifest_bytes_len: int,
    lane: str,
    coordinate: str,
    openpgp_pin: OpenPGPPin,
    report: dict[str, Any],
    trust_sha256: str,
    offer_sha256: str,
    non_advisory: dict[str, tuple[Path, str, int]],
    verify_rpm_signatures: bool,
) -> dict[str, Any]:
    """Verify every staged .deb and .rpm against the captured PQ-authenticated inputs and build the record."""
    expected, arches, expected_meta_version = _expected_repo_components_from_manifest(
        manifest_obj,
        lane=lane,
        coordinate=coordinate,
        non_advisory=non_advisory,
    )
    deb_meta_keys: dict[str, tuple[str, str]] = {}
    rpm_meta_prefixes: dict[str, tuple[str, str]] = {}
    by_expected_deb_key: dict[str, tuple[str, str, str]] = {}
    by_expected_rpm_identity: dict[tuple[str, str], tuple[str, str, str]] = {}

    for arch in sorted(arches):
        mapping = get_target_mapping(arch)
        deb_meta_key = (
            f"linux/apt/pool/{lane}/main/s/solstone/"
            f"solstone_{expected_meta_version}_{mapping.deb_arch}.deb"
        )
        deb_meta_keys[deb_meta_key] = (arch, mapping.deb_arch)
        rpm_meta_prefixes[f"linux/rpm/{lane}/{mapping.rpm_arch}/Packages/"] = (arch, mapping.rpm_arch)

    for key_tuple, desc in expected.items():
        arch = desc["arch"]
        mapping = get_target_mapping(arch)
        if desc["format"] == "deb":
            pool_key = f"linux/apt/pool/{lane}/main/s/{desc['pkg_name']}/{desc['filename']}"
            by_expected_deb_key[pool_key] = key_tuple
        else:
            by_expected_rpm_identity[(mapping.rpm_arch, desc["filename"])] = key_tuple

    seen_deb_meta: set[str] = set()
    seen_rpm_meta: set[str] = set()
    matched_components: dict[tuple[str, str, str], dict[str, Any]] = {}

    for repo_key in sorted(immutable_map.keys()):
        if not repo_key.endswith((".deb", ".rpm")):
            continue
        final_sha, final_len = immutable_map[repo_key]
        fpath = repo_root_dir / repo_key
        if fpath.is_symlink() or not fpath.is_file():
            raise Refusal(RELEASE_COHERENCE, f"staged package missing or symlink: {repo_key}")

        if repo_key.endswith(".deb"):
            if repo_key in deb_meta_keys:
                arch, deb_arch = deb_meta_keys[repo_key]
                scanned = scan_deb_file(fpath)
                pid = scanned.package_identity
                if (
                    pid is None
                    or pid.name != "solstone"
                    or pid.version != expected_meta_version
                    or pid.arch != deb_arch
                ):
                    raise Refusal(
                        RELEASE_COHERENCE,
                        f"metapackage identity mismatch on {repo_key}: {pid}",
                    )
                if arch in seen_deb_meta:
                    raise Refusal(RELEASE_COHERENCE, f"duplicate deb metapackage for arch {arch}")
                seen_deb_meta.add(arch)
                continue

            comp_key = by_expected_deb_key.get(repo_key)
            if comp_key is None or comp_key in matched_components:
                raise Refusal(RELEASE_COHERENCE, f"unexpected or duplicate staged deb package: {repo_key}")
            desc = expected[comp_key]
            actual_sha, actual_len = pq_auth.stream_sha256_and_length(fpath)
            if actual_sha != final_sha or actual_len != final_len:
                raise Refusal(SAME_VERSION_DIFFERENT_BYTES, f"staged deb changed during verification: {repo_key}")
            if actual_sha != desc["input_sha256"] or actual_len != desc["input_bytes"]:
                raise Refusal(
                    SAME_VERSION_DIFFERENT_BYTES,
                    f"staged deb {repo_key} differs from PQ-authenticated input {desc['offer_target_path']}",
                )
            matched_components[comp_key] = {
                "role": desc["role"],
                "arch": desc["arch"],
                "format": "deb",
                "offer_target_path": desc["offer_target_path"],
                "input_sha256": desc["input_sha256"],
                "input_bytes": desc["input_bytes"],
                "final_repo_key": repo_key,
                "final_sha256": actual_sha,
                "final_bytes": actual_len,
                "byte_identical": True,
            }
        else:
            rpm_arch_match: tuple[str, str] | None = None
            for prefix, pair in rpm_meta_prefixes.items():
                if repo_key.startswith(prefix):
                    rpm_arch_match = pair
                    break
            if rpm_arch_match is None:
                raise Refusal(RELEASE_COHERENCE, f"unexpected staged rpm repository path: {repo_key}")
            arch, rpm_arch = rpm_arch_match
            scanned = scan_rpm_file(fpath)
            pid = scanned.package_identity
            if (
                pid is not None
                and pid.name == "solstone"
                and pid.version == expected_meta_version
                and pid.arch == rpm_arch
            ):
                if arch in seen_rpm_meta:
                    raise Refusal(RELEASE_COHERENCE, f"duplicate rpm metapackage for arch {arch}")
                seen_rpm_meta.add(arch)
                continue

            comp_key = by_expected_rpm_identity.get((rpm_arch, fpath.name))
            if comp_key is None or comp_key in matched_components:
                raise Refusal(RELEASE_COHERENCE, f"unexpected or duplicate staged rpm package: {repo_key}")
            desc = expected[comp_key]
            if verify_rpm_signatures:
                verify_signed_rpm(fpath, openpgp_pin.asc_bytes)
            input_cont_sha, input_cont_len = rpm_header_payload_continuity(desc["captured_path"])
            final_cont_sha, final_cont_len = rpm_header_payload_continuity(fpath)
            if final_cont_sha != input_cont_sha or final_cont_len != input_cont_len:
                raise Refusal(
                    RELEASE_COHERENCE,
                    f"staged rpm {repo_key} header/payload diverges from PQ-authenticated input {desc['offer_target_path']}",
                )
            actual_sha, actual_len = pq_auth.stream_sha256_and_length(fpath)
            if actual_sha != final_sha or actual_len != final_len:
                raise Refusal(SAME_VERSION_DIFFERENT_BYTES, f"staged rpm changed during verification: {repo_key}")
            matched_components[comp_key] = {
                "role": desc["role"],
                "arch": desc["arch"],
                "format": "rpm",
                "offer_target_path": desc["offer_target_path"],
                "input_sha256": desc["input_sha256"],
                "input_bytes": desc["input_bytes"],
                "final_repo_key": repo_key,
                "final_sha256": actual_sha,
                "final_bytes": actual_len,
                "byte_identical": actual_sha == desc["input_sha256"] and actual_len == desc["input_bytes"],
                "rpm_payload_continuity_sha256": final_cont_sha,
                "rpm_payload_continuity_bytes": final_cont_len,
                "openpgp_fingerprint": openpgp_pin.fingerprint,
            }

    if set(matched_components.keys()) != set(expected.keys()):
        missing = sorted(set(expected.keys()) - set(matched_components.keys()))
        raise Refusal(
            RELEASE_COHERENCE,
            f"staged repository missing expected PQ-authenticated component packages: {missing}",
        )
    if seen_deb_meta != arches or seen_rpm_meta != arches:
        raise Refusal(
            RELEASE_COHERENCE,
            f"staged repository missing expected solstone metapackages (deb={sorted(seen_deb_meta)}, rpm={sorted(seen_rpm_meta)}, expected={sorted(arches)})",
        )

    offer_info = report["offer"]
    packages_list = [
        matched_components[k]
        for k in sorted(matched_components.keys(), key=lambda item: (item[0], item[1], item[2]))
    ]
    return {
        "product": pq_auth.PQ_PRODUCT_LINUX_TREE,
        "lane": lane,
        "coordinate": coordinate,
        "root_kid": report["root_kid"],
        "root_generation": report["root_generation"],
        "policy_generation": report["policy_generation"],
        "trust_sha256": trust_sha256,
        "offer_sha256": offer_sha256,
        "offer_sequence": offer_info["sequence"],
        "advisory_sequence": offer_info.get("advisory_sequence"),
        "offer_target_count": offer_info["targets"],
        "platform_manifest_target_path": f"solstone/{lane}/{coordinate}/platform.json",
        "platform_manifest_sha256": manifest_sha256,
        "platform_manifest_bytes": manifest_bytes_len,
        "metapackages_and_metadata_trust": "openpgp+minisign",
        "packages": packages_list,
    }


def build_repos(
    *,
    manifest_path: Path,
    signature_path: Path,
    journal_dir: Path,
    desktop_dir: Path,
    output_dir: Path,
    gpg_secret_key_path: Path,
    passphrase_callback: Callable[[], str] | None = None,
    repo_root: Path | None = None,
    selected_platform_pin: MinisignPin | None = None,
    selected_openpgp_pin: OpenPGPPin | None = None,
    is_production: bool = False,
    acknowledge_production: bool = False,
    pq_verifier_bin: Path | None = None,
    pq_verifier_sha256: str | None = None,
    pq_trust_path: Path | None = None,
    pq_offer_path: Path | None = None,
    pq_staged_dir: Path | None = None,
    pq_root_pub_path: Path | None = None,
    require_pq: bool = False,
    pq_now_unix: int | None = None,
) -> dict[str, Any]:
    """Build signed APT and RPM repository trees and repo-manifest.json from a signed platform release."""
    pq_enabled = _check_pq_repo_args(
        pq_verifier_bin=pq_verifier_bin,
        pq_verifier_sha256=pq_verifier_sha256,
        pq_trust_path=pq_trust_path,
        pq_offer_path=pq_offer_path,
        pq_staged_dir=pq_staged_dir,
        pq_root_pub_path=pq_root_pub_path,
        require_pq=require_pq,
        pq_now_unix=pq_now_unix,
        allow_non_production=not is_production,
    )
    resolved_repo_root = repo_root or Path(__file__).resolve().parents[2]
    prod_platform_pin = require_production_platform_pin(resolved_repo_root)
    prod_openpgp_pin = require_production_openpgp_pin(resolved_repo_root)

    platform_pin = selected_platform_pin or prod_platform_pin
    openpgp_pin = selected_openpgp_pin or prod_openpgp_pin

    if is_production:
        if not acknowledge_production:
            raise Refusal(
                PRODUCTION_UNAVAILABLE,
                "--acknowledge-production required for production repository build",
            )
        if os.environ.get("SOLSTONE_PLATFORM_PRODUCTION") != "ack":
            raise Refusal(
                PRODUCTION_UNAVAILABLE,
                "SOLSTONE_PLATFORM_PRODUCTION=ack environment variable required",
            )
        if platform_pin != prod_platform_pin or openpgp_pin != prod_openpgp_pin:
            raise Refusal(
                SIGNATURE_PIN_MISMATCH,
                "production build_repos requires production platform and OpenPGP pins",
            )

    if not manifest_path.is_file() or not signature_path.is_file():
        raise Refusal(SCHEMA_INVALID, "manifest_path and signature_path must be existing files")

    verify_minisign_signature(platform_pin, manifest_path, signature_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    manifest_obj = load_platform_manifest_bytes(
        manifest_bytes,
        canonical_refusal=RELEASE_COHERENCE,
    )

    if manifest_obj.get("platform_key_id") != platform_pin.key_id:
        raise Refusal(
            SIGNATURE_PIN_MISMATCH,
            f"manifest platform_key_id '{manifest_obj.get('platform_key_id')}' does not match pin '{platform_pin.key_id}'",
        )

    version = catalogue_coordinate(manifest_obj)
    lane = manifest_obj["lane"]
    created_unix = int(manifest_obj["created_unix"])
    catalogue_revision = int(manifest_obj.get("catalogue_revision", 1))

    if not pq_enabled:
        pq_reason = _manifest_requires_pq_reason(manifest_obj, journal_dir=journal_dir)
        if pq_reason is not None:
            raise Refusal(
                SCHEMA_INVALID,
                f"ML-DSA-65 authorization inputs are required for protected release-lane repository build ({pq_reason})",
            )

    components = manifest_obj.get("components", {})
    j_comp = components.get("journal")
    d_comp = components.get("desktop")
    if not isinstance(j_comp, dict) or not isinstance(d_comp, dict):
        raise Refusal(RELEASE_COHERENCE, "platform.json missing journal or desktop component")

    journal_version = str(j_comp["version"])
    j_arches = j_comp.get("arches", {})
    d_arches = d_comp.get("arches", {})
    if not isinstance(j_arches, dict) or not isinstance(d_arches, dict) or not j_arches:
        raise Refusal(RELEASE_COHERENCE, "platform.json components must declare non-empty arches")
    if set(j_arches.keys()) != set(d_arches.keys()):
        raise Refusal(
            RELEASE_COHERENCE,
            f"journal and desktop arches do not match: {sorted(j_arches.keys())} vs {sorted(d_arches.keys())}",
        )

    pq_work_dir: Path | None = None
    try:
        pq_report: dict[str, Any] | None = None
        pq_trust_sha256 = ""
        pq_offer_sha256 = ""
        pq_non_advisory: dict[str, tuple[Path, str, int]] = {}
        if pq_enabled:
            assert (
                pq_verifier_bin is not None
                and pq_trust_path is not None
                and pq_offer_path is not None
                and pq_staged_dir is not None
            )
            root_bytes = pq_auth.resolve_pq_root_bytes(
                pq_root_pub_path,
                allow_non_production=not is_production,
            )
            pq_work_dir = pq_auth._private_temp_dir("solstone-repo-pq-")
            (
                pq_report,
                pq_trust_sha256,
                pq_offer_sha256,
                _,
                pq_non_advisory,
            ) = _capture_and_verify_pq_staged_offer(
                verifier_bin=pq_verifier_bin,
                verifier_sha256=pq_verifier_sha256,
                trust_path=pq_trust_path,
                offer_path=pq_offer_path,
                staged_dir=pq_staged_dir,
                lane=lane,
                coordinate=version,
                root_bytes=root_bytes,
                tmp_root=pq_work_dir,
                now_unix=pq_now_unix,
            )
            manifest_target_rel = f"solstone/{lane}/{version}/platform.json"
            cap_manifest = pq_non_advisory.get(manifest_target_rel)
            if cap_manifest is None:
                raise Refusal(
                    RELEASE_COHERENCE,
                    f"PQ-authenticated staged_dir missing {manifest_target_rel}",
                )
            _, cap_m_sha, cap_m_len = cap_manifest
            if cap_m_sha != manifest_sha256 or cap_m_len != len(manifest_bytes):
                raise Refusal(
                    SAME_VERSION_DIFFERENT_BYTES,
                    f"manifest_path bytes differ from PQ-authenticated {manifest_target_rel}",
                )

        verified_debs: dict[str, list[tuple[str, Path]]] = {}
        verified_rpms: dict[str, list[tuple[str, Path]]] = {}

        for arch in sorted(j_arches.keys()):
            j_arch_vars = j_arches[arch]
            d_arch_vars = d_arches[arch]
            if "deb" not in j_arch_vars or "rpm" not in j_arch_vars:
                raise Refusal(RELEASE_COHERENCE, f"journal arch '{arch}' missing deb or rpm variant")
            if "deb" not in d_arch_vars or "rpm" not in d_arch_vars:
                raise Refusal(RELEASE_COHERENCE, f"desktop arch '{arch}' missing deb or rpm variant")

            j_deb_path = _locate_component_artifact(journal_dir, arch, j_arch_vars["deb"]["filename"])
            j_rpm_path = _locate_component_artifact(journal_dir, arch, j_arch_vars["rpm"]["filename"])
            d_deb_path = _locate_component_artifact(desktop_dir, arch, d_arch_vars["deb"]["filename"])
            d_rpm_path = _locate_component_artifact(desktop_dir, arch, d_arch_vars["rpm"]["filename"])

            if pq_enabled:
                def _pin_to_captured(caller_path: Path, filename: str) -> Path:
                    rel = f"solstone/{lane}/{version}/{filename}"
                    cap = pq_non_advisory.get(rel)
                    if cap is None:
                        raise Refusal(RELEASE_COHERENCE, f"PQ-authenticated staged_dir missing {rel}")
                    cap_path, cap_sha, cap_len = cap
                    caller_sha, caller_len = pq_auth.stream_sha256_and_length(caller_path)
                    if caller_sha != cap_sha or caller_len != cap_len:
                        raise Refusal(
                            SAME_VERSION_DIFFERENT_BYTES,
                            f"component input {caller_path.name} differs from PQ-authenticated {rel}",
                        )
                    return cap_path

                j_deb_path = _pin_to_captured(j_deb_path, j_arch_vars["deb"]["filename"])
                j_rpm_path = _pin_to_captured(j_rpm_path, j_arch_vars["rpm"]["filename"])
                d_deb_path = _pin_to_captured(d_deb_path, d_arch_vars["deb"]["filename"])
                d_rpm_path = _pin_to_captured(d_rpm_path, d_arch_vars["rpm"]["filename"])

            _verify_component_package(j_deb_path, arch, "deb", j_arch_vars["deb"])
            _verify_component_package(j_rpm_path, arch, "rpm", j_arch_vars["rpm"])
            _verify_component_package(d_deb_path, arch, "deb", d_arch_vars["deb"])
            _verify_component_package(d_rpm_path, arch, "rpm", d_arch_vars["rpm"])

            verified_debs[arch] = [("solstone-journal", j_deb_path), ("solstone-linux", d_deb_path)]
            verified_rpms[arch] = [("solstone-journal", j_rpm_path), ("solstone-linux", d_rpm_path)]

        passphrase = passphrase_callback() if passphrase_callback is not None else ""

        with tempfile.TemporaryDirectory(prefix="solstone-repo-stage-") as tmp_str:
            tmp_root = Path(tmp_str)
            meta_dir = tmp_root / "metapkg"
            stage_dir = tmp_root / "stage"
            stage_dir.mkdir(parents=True, exist_ok=True)

            for arch in sorted(j_arches.keys()):
                j_arch_vars = j_arches[arch]
                d_arch_vars = d_arches[arch]
                meta_pkg = build_metapackage_for_arch(
                    output_dir=meta_dir / arch,
                    arch=arch,
                    journal_version=journal_version,
                    catalogue_revision=catalogue_revision,
                    journal_deb_version=str(j_arch_vars["deb"]["package_identity"]["version"]),
                    desktop_deb_version=str(d_arch_vars["deb"]["package_identity"]["version"]),
                    journal_rpm_version=str(j_arch_vars["rpm"]["package_identity"]["version"]),
                    desktop_rpm_version=str(d_arch_vars["rpm"]["package_identity"]["version"]),
                    repo_root=resolved_repo_root,
                    created_unix=created_unix,
                )
                verified_debs[arch].append(("solstone", meta_pkg.deb_path))
                verified_rpms[arch].append(("solstone", meta_pkg.rpm_path))

            with isolated_gnupghome(
                secret_key_path=gpg_secret_key_path,
                passphrase=passphrase,
                selected_pin=openpgp_pin,
                is_production=is_production,
                acknowledge_production=acknowledge_production,
            ) as gnupghome:
                apt_imm_keys, apt_ptr_keys = build_apt_repository(
                    repo_root_dir=stage_dir,
                    lane=lane,
                    coordinate=version,
                    created_unix=created_unix,
                    arch_deb_packages=verified_debs,
                    gnupghome=gnupghome,
                    openpgp_pin=openpgp_pin,
                    passphrase=passphrase,
                )

                rpm_imm_keys, rpm_ptr_keys = build_rpm_repository(
                    repo_root_dir=stage_dir,
                    lane=lane,
                    created_unix=created_unix,
                    arch_rpm_packages=verified_rpms,
                    gnupghome=gnupghome,
                    openpgp_pin=openpgp_pin,
                    passphrase=passphrase,
                )

            keys_dir = stage_dir / "linux" / "keys"
            keys_dir.mkdir(parents=True, exist_ok=True)
            gpg_key_file = keys_dir / "solstone-archive-keyring.gpg"
            asc_key_file = keys_dir / "solstone-archive-keyring.asc"
            minisig_key_file = keys_dir / "solstone-archive-keyring.asc.minisig"

            gpg_key_file.write_bytes(openpgp_pin.gpg_bytes)
            asc_key_file.write_bytes(openpgp_pin.asc_bytes)
            minisig_key_file.write_bytes(openpgp_pin.asc_minisig_bytes)

            verify_minisign_signature(platform_pin, asc_key_file, minisig_key_file)

            keyring_ptr_keys = [
                "linux/keys/solstone-archive-keyring.gpg",
                "linux/keys/solstone-archive-keyring.asc",
                "linux/keys/solstone-archive-keyring.asc.minisig",
            ]

            all_imm_keys = sorted([*apt_imm_keys, *rpm_imm_keys])
            all_ptr_keys = sorted([*keyring_ptr_keys, *apt_ptr_keys, *rpm_ptr_keys])

            seen_keys: set[str] = set()
            immutable_entries: list[dict[str, Any]] = []
            immutable_map: dict[str, tuple[str, int]] = {}
            pointer_entries: list[dict[str, Any]] = []

            for key in all_imm_keys:
                if key in seen_keys:
                    raise Refusal(RELEASE_COHERENCE, f"duplicate repository object key: {key}")
                seen_keys.add(key)
                if _classify_linux_repo_key(key, lane) != "immutable":
                    raise Refusal(UNSAFE_FILENAME, f"expected immutable Linux repo key classification for {key}")
                fpath = stage_dir / key
                fsha, flen = pq_auth.stream_sha256_and_length(fpath)
                immutable_map[key] = (fsha, flen)
                immutable_entries.append({
                    "key": key,
                    "sha256": fsha,
                    "bytes": flen,
                    "content_type": _content_type_for_repo_key(key),
                    "cache_control": IMMUTABLE_CACHE_CONTROL,
                })

            for key in all_ptr_keys:
                if key in seen_keys:
                    raise Refusal(RELEASE_COHERENCE, f"duplicate repository object key: {key}")
                seen_keys.add(key)
                if _classify_linux_repo_key(key, lane) != "pointer":
                    raise Refusal(UNSAFE_FILENAME, f"expected pointer Linux repo key classification for {key}")
                fpath = stage_dir / key
                fsha, flen = pq_auth.stream_sha256_and_length(fpath)
                pointer_entries.append({
                    "key": key,
                    "sha256": fsha,
                    "bytes": flen,
                    "content_type": _content_type_for_repo_key(key),
                    "cache_control": POINTER_CACHE_CONTROL,
                })

            repo_manifest: dict[str, Any] = {
                "schema_version": 1,
                "version": version,
                "lane": lane,
                "created_unix": created_unix,
                "platform_manifest_sha256": manifest_sha256,
                "platform_key_id": platform_pin.key_id,
                "openpgp_fingerprint": openpgp_pin.fingerprint,
                "immutable_objects": immutable_entries,
                "pointer_objects": pointer_entries,
            }
            if pq_enabled:
                assert pq_report is not None
                repo_manifest["pq_input_verification"] = _build_pq_input_verification(
                    repo_root_dir=stage_dir,
                    immutable_map=immutable_map,
                    manifest_obj=manifest_obj,
                    manifest_sha256=manifest_sha256,
                    manifest_bytes_len=len(manifest_bytes),
                    lane=lane,
                    coordinate=version,
                    openpgp_pin=openpgp_pin,
                    report=pq_report,
                    trust_sha256=pq_trust_sha256,
                    offer_sha256=pq_offer_sha256,
                    non_advisory=pq_non_advisory,
                    verify_rpm_signatures=True,
                )
            (stage_dir / "repo-manifest.json").write_bytes(canonical_json_bytes(repo_manifest))

            if output_dir.exists():
                shutil.rmtree(output_dir)
            output_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(stage_dir, output_dir)

        return repo_manifest
    finally:
        if pq_work_dir is not None:
            shutil.rmtree(pq_work_dir, ignore_errors=True)


def _extract_inrelease_version(inrelease_bytes: bytes) -> str | None:
    text = inrelease_bytes.decode("utf-8", errors="replace")
    for line in text.splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return None


def _pointer_promotion_sort_key(entry: dict[str, Any]) -> tuple[int, str]:
    key = str(entry["key"])
    if key.startswith("linux/keys/"):
        return (0, key)
    if "/main/binary-" in key:
        return (1, key)
    if key.endswith("/Release"):
        return (2, key)
    if key.endswith("/Release.gpg"):
        return (3, key)
    if key.endswith("/InRelease"):
        return (4, key)
    if key.endswith(("/repomd.xml", "/repomd.xml.asc")):
        return (5, key)
    return (6, key)


def _validate_and_verify_staged_repos(
    repo_dir: Path,
    platform_pin: MinisignPin,
    openpgp_pin: OpenPGPPin,
    *,
    pq_verifier_bin: Path | None = None,
    pq_verifier_sha256: str | None = None,
    pq_trust_path: Path | None = None,
    pq_offer_path: Path | None = None,
    pq_staged_dir: Path | None = None,
    pq_root_pub_path: Path | None = None,
    require_pq: bool = False,
    pq_now_unix: int | None = None,
    allow_non_production_pq_root: bool = False,
) -> tuple[dict[str, Any], list[tuple[str, bytes, str, str]], list[tuple[str, bytes, str, str]]]:
    pq_enabled = _check_pq_repo_args(
        pq_verifier_bin=pq_verifier_bin,
        pq_verifier_sha256=pq_verifier_sha256,
        pq_trust_path=pq_trust_path,
        pq_offer_path=pq_offer_path,
        pq_staged_dir=pq_staged_dir,
        pq_root_pub_path=pq_root_pub_path,
        require_pq=require_pq,
        pq_now_unix=pq_now_unix,
        allow_non_production=allow_non_production_pq_root,
    )
    if repo_dir.is_symlink() or not repo_dir.is_dir():
        raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"staged repo_dir must be a real directory: {repo_dir}")
    manifest_file = repo_dir / "repo-manifest.json"
    if manifest_file.is_symlink():
        raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"symlink refused for repo-manifest.json in {repo_dir}")
    if not manifest_file.is_file():
        raise Refusal(SCHEMA_INVALID, f"repo-manifest.json not found in {repo_dir}")

    # Capture repo-manifest.json and every staged repository file ONCE into a private 0700
    # temp directory so every signature check, metadata parse, PQ continuity check, and
    # final uploaded payload reads the exact same captured bytes without reopening repo_dir.
    captured_repo_dir = pq_auth._private_temp_dir("solstone-repo-stage-cap-")
    try:
        manifest_bytes = pq_auth.capture_regular_file(
            manifest_file,
            captured_repo_dir / "repo-manifest.json",
            16 * 1024 * 1024,
            "repo-manifest.json",
            allow_hardlinks=True,
        )
        repo_manifest = parse_json_strict(manifest_bytes)
        if not isinstance(repo_manifest, dict) or repo_manifest.get("schema_version") != 1:
            raise Refusal(SCHEMA_INVALID, "invalid repo-manifest.json schema_version")

        version = repo_manifest.get("version")
        lane = repo_manifest.get("lane")
        platform_sha = repo_manifest.get("platform_manifest_sha256")
        if (
            not isinstance(version, str)
            or lane not in ("release", "staging", "dev")
            or not isinstance(platform_sha, str)
            or not re.fullmatch(r"[0-9a-f]{64}", platform_sha)
        ):
            raise Refusal(SCHEMA_INVALID, "invalid version, lane, or platform_manifest_sha256 in repo-manifest.json")

        if repo_manifest.get("platform_key_id") != platform_pin.key_id:
            raise Refusal(
                SIGNATURE_PIN_MISMATCH,
                f"repo-manifest platform_key_id '{repo_manifest.get('platform_key_id')}' does not match pin '{platform_pin.key_id}'",
            )
        if repo_manifest.get("openpgp_fingerprint") != openpgp_pin.fingerprint:
            raise Refusal(
                SIGNATURE_PIN_MISMATCH,
                f"repo-manifest openpgp_fingerprint '{repo_manifest.get('openpgp_fingerprint')}' does not match pin '{openpgp_pin.fingerprint}'",
            )

        imm_entries = repo_manifest.get("immutable_objects")
        ptr_entries = repo_manifest.get("pointer_objects")
        if (
            not isinstance(imm_entries, list)
            or not imm_entries
            or not isinstance(ptr_entries, list)
            or not ptr_entries
        ):
            raise Refusal(SCHEMA_INVALID, "repo-manifest.json must contain non-empty immutable_objects and pointer_objects")

        expected_keys: set[str] = set()
        captured_imm: list[tuple[str, Path, str, int, str, str]] = []
        captured_ptr: list[tuple[str, Path, str, int, str, str]] = []

        def _capture_staged_object(
            entry: Any,
            expected_kind: str,
            expected_cc: str,
            label_kind: str,
        ) -> tuple[str, Path, str, int, str, str]:
            if not isinstance(entry, dict):
                raise Refusal(SCHEMA_INVALID, f"invalid entry in {label_kind}_objects")
            key = str(entry.get("key", ""))
            if _classify_linux_repo_key(key, lane) != expected_kind:
                raise Refusal(
                    UNSAFE_FILENAME,
                    f"key '{key}' in {label_kind}_objects is not a {expected_kind} Linux repository key for lane '{lane}'",
                )
            if key in expected_keys:
                raise Refusal(RELEASE_COHERENCE, f"duplicate key '{key}' in repo-manifest.json")
            expected_keys.add(key)

            src_path = repo_dir / key
            if src_path.is_symlink():
                raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"symlink refused in staged repo_dir: {key}")
            if not src_path.is_file():
                raise Refusal(RELEASE_COHERENCE, f"staged {label_kind} file missing: {key}")
            dst_path = captured_repo_dir / key
            cap_sha, cap_len = pq_auth.capture_regular_file_stream(
                src_path,
                dst_path,
                pq_auth.MAX_STAGED_TARGET_BYTES,
                f"staged {label_kind} {key}",
                allow_hardlinks=True,
            )
            exp_bytes = entry.get("bytes")
            exp_sha = entry.get("sha256")
            if type(exp_bytes) is not int or cap_len != exp_bytes or cap_sha != exp_sha:
                raise Refusal(SAME_VERSION_DIFFERENT_BYTES, f"staged file digest or size mismatch: {key}")
            ct = str(entry.get("content_type", ""))
            cc = str(entry.get("cache_control", ""))
            if cc != expected_cc or not ct:
                raise Refusal(SCHEMA_INVALID, f"invalid metadata on {label_kind} object {key}")
            return (key, dst_path, cap_sha, cap_len, ct, cc)

        for entry in imm_entries:
            captured_imm.append(_capture_staged_object(entry, "immutable", IMMUTABLE_CACHE_CONTROL, "immutable"))

        sorted_ptr_entries = sorted(ptr_entries, key=_pointer_promotion_sort_key)
        for entry in sorted_ptr_entries:
            captured_ptr.append(_capture_staged_object(entry, "pointer", POINTER_CACHE_CONTROL, "pointer"))

        # Ensure no symlinks or uninventoried files exist in staged repo_dir (last touch of repo_dir).
        for top_entry in sorted(repo_dir.iterdir(), key=lambda p: p.name):
            if top_entry.is_symlink():
                raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"symlink refused in staged repo_dir: {top_entry}")
            if top_entry.name not in ("repo-manifest.json", "linux"):
                raise Refusal(RELEASE_COHERENCE, f"unexpected top-level entry in staged repo_dir: {top_entry.name}")
        linux_root = repo_dir / "linux"
        if linux_root.is_symlink() or not linux_root.is_dir():
            raise Refusal(RELEASE_COHERENCE, "staged repo_dir is missing linux/ directory")
        for walk_root, walk_dirs, walk_files in os.walk(linux_root, followlinks=False):
            wr = Path(walk_root)
            walk_dirs.sort()
            for dname in walk_dirs:
                dpath = wr / dname
                if dpath.is_symlink():
                    raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"symlink refused in staged repo_dir: {dpath}")
            for fname in sorted(walk_files):
                fpath = wr / fname
                if fpath.is_symlink():
                    raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"symlink refused in staged repo_dir: {fpath}")
                if fpath.is_file():
                    rel_key = fpath.relative_to(repo_dir).as_posix()
                    if rel_key not in expected_keys:
                        raise Refusal(RELEASE_COHERENCE, f"uninventoried file in staged repo_dir: {rel_key}")

        # From this point onward, verify and read upload bytes strictly from captured_repo_dir.
        gpg_key = "linux/keys/solstone-archive-keyring.gpg"
        asc_key = "linux/keys/solstone-archive-keyring.asc"
        minisig_key = "linux/keys/solstone-archive-keyring.asc.minisig"
        gpg_path = captured_repo_dir / gpg_key
        asc_path = captured_repo_dir / asc_key
        minisig_path = captured_repo_dir / minisig_key
        if not ({gpg_key, asc_key, minisig_key} <= expected_keys) or not gpg_path.is_file() or not asc_path.is_file() or not minisig_path.is_file():
            raise Refusal(RELEASE_COHERENCE, "staged repo_dir is missing linux/keys/solstone-archive-keyring files")
        if gpg_path.read_bytes() != openpgp_pin.gpg_bytes or asc_path.read_bytes() != openpgp_pin.asc_bytes:
            raise Refusal(SIGNATURE_PIN_MISMATCH, "staged archive keyring bytes do not match OpenPGP pin")
        verify_minisign_signature(platform_pin, asc_path, minisig_path)

        # Verify APT Release / InRelease / Release.gpg signatures and Version header on private capture
        release_key = f"linux/apt/dists/{lane}/Release"
        inrelease_key = f"linux/apt/dists/{lane}/InRelease"
        release_gpg_key = f"linux/apt/dists/{lane}/Release.gpg"
        release_path = captured_repo_dir / release_key
        inrelease_path = captured_repo_dir / inrelease_key
        release_gpg_path = captured_repo_dir / release_gpg_key
        if not ({release_key, inrelease_key, release_gpg_key} <= expected_keys) or not release_path.is_file() or not inrelease_path.is_file() or not release_gpg_path.is_file():
            raise Refusal(RELEASE_COHERENCE, f"staged APT dists/{lane} metadata files missing")
        verify_openpgp_signature(
            gpg_bytes=openpgp_pin.gpg_bytes,
            expected_fingerprint=openpgp_pin.fingerprint,
            sig_or_inline_path=inrelease_path,
        )
        verify_openpgp_signature(
            gpg_bytes=openpgp_pin.gpg_bytes,
            expected_fingerprint=openpgp_pin.fingerprint,
            sig_or_inline_path=release_gpg_path,
            signed_data_path=release_path,
        )
        inrelease_ver = _extract_inrelease_version(inrelease_path.read_bytes())
        if inrelease_ver != version:
            raise Refusal(
                RELEASE_COHERENCE,
                f"staged InRelease Version '{inrelease_ver}' does not match repo-manifest version '{version}'",
            )

        # Verify RPM repomd.xml.asc and every RPM signature on private capture
        for key, dst_path, _, _, _, _ in captured_ptr:
            if key.endswith("/repomd.xml"):
                if f"{key}.asc" not in expected_keys:
                    raise Refusal(RELEASE_COHERENCE, f"staged RPM metadata missing signature: {key}.asc")
            elif key.endswith("/repomd.xml.asc"):
                xml_key = key.removesuffix(".asc")
                repomd_xml = captured_repo_dir / xml_key
                if xml_key not in expected_keys or not repomd_xml.is_file():
                    raise Refusal(RELEASE_COHERENCE, f"staged RPM metadata missing for signature: {xml_key}")
                verify_openpgp_signature(
                    gpg_bytes=openpgp_pin.gpg_bytes,
                    expected_fingerprint=openpgp_pin.fingerprint,
                    sig_or_inline_path=dst_path,
                    signed_data_path=repomd_xml,
                )

        for key, dst_path, _, _, _, _ in captured_imm:
            if key.endswith(".rpm"):
                verify_signed_rpm(dst_path, openpgp_pin.asc_bytes)

        if not pq_enabled and "pq_input_verification" in repo_manifest:
            raise Refusal(
                SCHEMA_INVALID,
                "ML-DSA-65 authorization inputs are required to publish a repository carrying pq_input_verification",
            )

        immutable_map = {
            key: (cap_sha, cap_len)
            for key, _, cap_sha, cap_len, _, _ in captured_imm
        }

        if pq_enabled:
            assert (
                pq_verifier_bin is not None
                and pq_trust_path is not None
                and pq_offer_path is not None
                and pq_staged_dir is not None
            )
            recorded_pq = repo_manifest.get("pq_input_verification")
            if not isinstance(recorded_pq, dict):
                raise Refusal(
                    RELEASE_COHERENCE,
                    "repo-manifest.json missing required pq_input_verification record",
                )
            root_bytes = pq_auth.resolve_pq_root_bytes(
                pq_root_pub_path,
                allow_non_production=allow_non_production_pq_root,
            )
            pq_work_dir = pq_auth._private_temp_dir("solstone-repo-pub-pq-")
            try:
                report, trust_sha256, offer_sha256, _, non_advisory = _capture_and_verify_pq_staged_offer(
                    verifier_bin=pq_verifier_bin,
                    verifier_sha256=pq_verifier_sha256,
                    trust_path=pq_trust_path,
                    offer_path=pq_offer_path,
                    staged_dir=pq_staged_dir,
                    lane=lane,
                    coordinate=version,
                    root_bytes=root_bytes,
                    tmp_root=pq_work_dir,
                    now_unix=pq_now_unix,
                )
                manifest_target_rel = f"solstone/{lane}/{version}/platform.json"
                cap_manifest = non_advisory.get(manifest_target_rel)
                if cap_manifest is None:
                    raise Refusal(
                        RELEASE_COHERENCE,
                        f"PQ-authenticated staged_dir missing {manifest_target_rel}",
                    )
                cap_m_path, cap_m_sha, cap_m_len = cap_manifest
                if cap_m_sha != platform_sha:
                    raise Refusal(
                        SAME_VERSION_DIFFERENT_BYTES,
                        f"repo-manifest platform_manifest_sha256 differs from PQ-authenticated {manifest_target_rel}",
                    )
                auth_manifest = load_platform_manifest_bytes(
                    cap_m_path.read_bytes(),
                    canonical_refusal=RELEASE_COHERENCE,
                )
                if catalogue_coordinate(auth_manifest) != version or auth_manifest.get("lane") != lane:
                    raise Refusal(
                        RELEASE_COHERENCE,
                        f"PQ-authenticated {manifest_target_rel} coordinate/lane does not match repo-manifest",
                    )
                expected_pq = _build_pq_input_verification(
                    repo_root_dir=captured_repo_dir,
                    immutable_map=immutable_map,
                    manifest_obj=auth_manifest,
                    manifest_sha256=cap_m_sha,
                    manifest_bytes_len=cap_m_len,
                    lane=lane,
                    coordinate=version,
                    openpgp_pin=openpgp_pin,
                    report=report,
                    trust_sha256=trust_sha256,
                    offer_sha256=offer_sha256,
                    non_advisory=non_advisory,
                    verify_rpm_signatures=False,
                )
                if canonical_json_bytes(recorded_pq) != canonical_json_bytes(expected_pq):
                    raise Refusal(
                        RELEASE_COHERENCE,
                        "repo-manifest pq_input_verification does not match PQ-authenticated staged inputs",
                    )
            finally:
                shutil.rmtree(pq_work_dir, ignore_errors=True)

        # Load upload bodies strictly from the verified private capture and re-check exact digest/size.
        immutable_claims: list[tuple[str, bytes, str, str]] = []
        pointer_claims: list[tuple[str, bytes, str, str]] = []
        for key, dst_path, cap_sha, cap_len, ct, cc in captured_imm:
            body = dst_path.read_bytes()
            if len(body) != cap_len or hashlib.sha256(body).hexdigest() != cap_sha:
                raise Refusal(SAME_VERSION_DIFFERENT_BYTES, f"captured immutable changed before upload: {key}")
            immutable_claims.append((key, body, ct, cc))
        for key, dst_path, cap_sha, cap_len, ct, cc in captured_ptr:
            body = dst_path.read_bytes()
            if len(body) != cap_len or hashlib.sha256(body).hexdigest() != cap_sha:
                raise Refusal(SAME_VERSION_DIFFERENT_BYTES, f"captured pointer changed before upload: {key}")
            pointer_claims.append((key, body, ct, cc))

        return repo_manifest, immutable_claims, pointer_claims
    finally:
        shutil.rmtree(captured_repo_dir, ignore_errors=True)


def publish_repos(
    *,
    repo_dir: Path,
    dest: Destination,
    repo_root: Path | None = None,
    selected_platform_pin: MinisignPin | None = None,
    selected_openpgp_pin: OpenPGPPin | None = None,
    pq_verifier_bin: Path | None = None,
    pq_verifier_sha256: str | None = None,
    pq_trust_path: Path | None = None,
    pq_offer_path: Path | None = None,
    pq_staged_dir: Path | None = None,
    pq_root_pub_path: Path | None = None,
    require_pq: bool = False,
    pq_now_unix: int | None = None,
) -> RepoPublishReport:
    """Verify staged APT/RPM repositories and publish them atomically to Destination."""
    is_fixture = pq_auth._is_authorized_fixture_dest(dest)
    pq_enabled = _check_pq_repo_args(
        pq_verifier_bin=pq_verifier_bin,
        pq_verifier_sha256=pq_verifier_sha256,
        pq_trust_path=pq_trust_path,
        pq_offer_path=pq_offer_path,
        pq_staged_dir=pq_staged_dir,
        pq_root_pub_path=pq_root_pub_path,
        require_pq=require_pq,
        pq_now_unix=pq_now_unix,
        allow_non_production=is_fixture,
    )
    platform_pin = (
        selected_platform_pin
        or getattr(dest, "platform_pin", None)
        or require_production_platform_pin(repo_root)
    )
    openpgp_pin = (
        selected_openpgp_pin
        or getattr(dest, "openpgp_pin", None)
        or require_production_openpgp_pin(repo_root)
    )

    repo_manifest, immutable_claims, pointer_claims = _validate_and_verify_staged_repos(
        repo_dir=repo_dir,
        platform_pin=platform_pin,
        openpgp_pin=openpgp_pin,
        pq_verifier_bin=pq_verifier_bin,
        pq_verifier_sha256=pq_verifier_sha256,
        pq_trust_path=pq_trust_path,
        pq_offer_path=pq_offer_path,
        pq_staged_dir=pq_staged_dir,
        pq_root_pub_path=pq_root_pub_path,
        require_pq=require_pq,
        pq_now_unix=pq_now_unix,
        allow_non_production_pq_root=is_fixture,
    )

    version = str(repo_manifest["version"])
    lane = str(repo_manifest["lane"])
    expected_platform_sha = str(repo_manifest["platform_manifest_sha256"])

    # 1. Verify destination already holds the promoted platform release for this coordinate
    latest_key = f"solstone/{lane}/latest"
    latest_res = dest.get(latest_key)
    if not latest_res.is_ok() or latest_res.body is None:
        raise Refusal(
            RELEASE_COHERENCE,
            f"cannot publish repositories before {latest_key} is published (status: {latest_res.status})",
        )
    observed_latest = latest_res.body.decode("utf-8", errors="replace").strip()
    if observed_latest != version:
        try:
            cmp = compare_catalogue_coordinates(version, observed_latest)
        except Refusal:
            cmp = 0
        if cmp < 0:
            raise Refusal(
                ROLLBACK_REFUSED,
                f"repo-manifest version {version} is older than destination {latest_key} ({observed_latest})",
            )
        raise Refusal(
            RELEASE_COHERENCE,
            f"repo-manifest version {version} does not match destination {latest_key} ({observed_latest})",
        )

    platform_key = f"solstone/{lane}/{version}/platform.json"
    platform_res = dest.get(platform_key)
    if not platform_res.is_ok() or platform_res.body is None:
        raise Refusal(
            RELEASE_COHERENCE,
            f"destination missing {platform_key} required by repo-manifest.json",
        )
    if hashlib.sha256(platform_res.body).hexdigest() != expected_platform_sha:
        raise Refusal(
            SAME_VERSION_DIFFERENT_BYTES,
            f"destination {platform_key} digest does not match repo-manifest platform_manifest_sha256",
        )

    if not pq_enabled and lane == "release":
        remote_manifest = load_platform_manifest_bytes(
            platform_res.body,
            canonical_refusal=RELEASE_COHERENCE,
        )
        pq_reason = _manifest_requires_pq_reason(remote_manifest)
        if pq_reason is not None:
            raise Refusal(
                SCHEMA_INVALID,
                f"ML-DSA-65 authorization inputs are required for protected release-lane repository publication ({pq_reason})",
            )
        cur_offer_probe = dest.get(pq_auth.offer_pointer_key(pq_auth.PQ_PRODUCT_LINUX_TREE, "release"))
        if cur_offer_probe.is_ok():
            raise Refusal(
                SCHEMA_INVALID,
                "ML-DSA-65 authorization inputs are required: release lane offer.cose is already active",
            )
        if not cur_offer_probe.is_absent():
            raise Refusal(
                PUBLISH_INDETERMINATE,
                f"failed checking active release offer.cose before repository publish: {cur_offer_probe.status}",
            )
        cur_trust_probe = dest.get(pq_auth.TRUST_KEY)
        if cur_trust_probe.is_ok():
            raise Refusal(
                SCHEMA_INVALID,
                "ML-DSA-65 authorization inputs are required: update-auth trust.cbor is already active",
            )
        if not cur_trust_probe.is_absent():
            raise Refusal(
                PUBLISH_INDETERMINATE,
                f"failed checking active trust.cbor before repository publish: {cur_trust_probe.status}",
            )

    # 2. Check existing remote InRelease for monotonic version progression
    inrelease_key = f"linux/apt/dists/{lane}/InRelease"
    remote_inrelease = dest.get(inrelease_key)
    if remote_inrelease.is_ok() and remote_inrelease.body is not None:
        remote_ver = _extract_inrelease_version(remote_inrelease.body)
        if not remote_ver:
            raise Refusal(
                RELEASE_COHERENCE,
                f"existing {inrelease_key} is missing Version header",
            )
        if compare_catalogue_coordinates(version, remote_ver) < 0:
            raise Refusal(
                ROLLBACK_REFUSED,
                f"incoming repository version {version} is older than published InRelease version {remote_ver}",
            )
    elif not remote_inrelease.is_absent():
        raise Refusal(
            PUBLISH_INDETERMINATE,
            f"failed to read {inrelease_key}: {remote_inrelease.status}",
        )

    # 3. Phase 1: Re-assert lane-scoped Linux repository claim confinement, then claim immutable objects
    for key, _, _, _ in immutable_claims:
        if _classify_linux_repo_key(key, lane) != "immutable":
            raise Refusal(UNSAFE_FILENAME, f"immutable claim '{key}' outside Linux repository scope for lane '{lane}'")
    for key, _, _, _ in pointer_claims:
        if _classify_linux_repo_key(key, lane) != "pointer":
            raise Refusal(UNSAFE_FILENAME, f"pointer claim '{key}' outside Linux repository scope for lane '{lane}'")
    for key, body, ct, cc in immutable_claims:
        _claim_immutable_object(dest, key, body, ct, cc)

    # 4. Phase 2: Authoritatively re-read and verify all immutable objects before touching any pointer
    for key, body, ct, cc in immutable_claims:
        _verify_immutable_object(dest, key, body, ct, cc)

    # 5. Phase 3: Promote pointer objects via compare-and-swap in deterministic order
    promoted_count = 0
    for key, body, ct, cc in pointer_claims:
        curr = dest.get(key)
        if curr.is_ok():
            if curr.body == body and curr.content_type == ct and curr.cache_control == cc:
                _verify_immutable_object(dest, key, body, ct, cc)
                continue
            expected_etag = curr.etag or ""
        elif curr.is_absent():
            expected_etag = ""
        else:
            raise Refusal(
                PUBLISH_INDETERMINATE,
                f"failed to read pointer {key} prior to CAS: {curr.status}",
            )

        cas_res = dest.compare_and_swap(
            key=key,
            body=body,
            expected_etag=expected_etag,
            content_type=ct,
            cache_control=cc,
        )
        if not cas_res.is_ok():
            reread = dest.get(key)
            if reread.is_ok() and reread.body == body and reread.content_type == ct and reread.cache_control == cc:
                _verify_immutable_object(dest, key, body, ct, cc)
                continue
            raise Refusal(
                PUBLISH_INDETERMINATE,
                f"CAS failed for pointer {key}: {cas_res.status} ({cas_res.detail})",
            )
        _verify_immutable_object(dest, key, body, ct, cc)
        promoted_count += 1

    return RepoPublishReport(
        version=version,
        lane=lane,
        immutable_count=len(immutable_claims),
        pointer_count=len(pointer_claims),
        pointers_promoted=promoted_count,
    )
