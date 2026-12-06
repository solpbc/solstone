# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""Atomic platform publication rail with closed signature and complete dependency claim."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Optional, Union

from solstone_platform.capture import capture_release_sources
from solstone_platform.canonical import parse_json_strict
from solstone_platform.destination import Destination, ResultStatus
from solstone_platform.ingest import (
    IngestedComponent,
    ingest_desktop,
    ingest_journal,
    ingest_tmux,
    verify_minisign_signature,
)
from solstone_platform.pins import embedded_pins, require_production_platform_pin
from solstone_platform.pq_auth import (
    ADVISORY_DOC_KEY,
    PQ_PRODUCT_LINUX_TREE,
    TRUST_KEY,
    capture_pq_inputs,
    enforce_trust_bundle_advance,
    offer_pointer_key,
    promote_advisory_pointers,
    promote_offer_pointer,
    promote_trust_bundle_pointer,
    run_promote_check,
    stream_sha256_and_length,
    verify_captured_pq_release,
    verify_existing_immutable_digest,
    verify_pq_published_state,
)
from solstone_platform.refusals import (
    PUBLISH_INDETERMINATE,
    RELEASE_COHERENCE,
    ROLLBACK_REFUSED,
    SAME_VERSION_DIFFERENT_BYTES,
    SCHEMA_INVALID,
    SIGNATURE_PIN_MISMATCH,
    UNSAFE_FILENAME,
    Refusal,
)
from solstone_platform.schema import (
    INSTALLER_COPY_FILENAME,
    SERVED_INSTALLER_URL,
    TMUX_RETIREMENT_FLOOR,
    catalogue_coordinate,
    compare_catalogue_coordinates,
    load_platform_manifest_bytes,
    validate_arch_retention,
    validate_catalogue_transition,
)
from solstone_platform.targets import get_target_mapping
from solstone_platform.testdest import FIXTURE_BUILD_TOKEN, FixtureDestination
from solstone_platform.witness import get_witness


@dataclass(frozen=True)
class PublishReport:
    version: str
    lane: str
    manifest_key: str
    signature_key: str
    latest_key: str
    latest_promoted: bool
    pq_offer_sha256: Optional[str] = None
    pq_offer_sequence: Optional[int] = None
    pq_trust_sha256: Optional[str] = None
    pq_policy_generation: Optional[int] = None
    pq_advisory_sha256: Optional[str] = None
    pq_advisory_sequence: Optional[int] = None
    pq_offer_promoted: bool = False


def compare_semver(a: str, b: str) -> int:
    """Compare two valid SemVer strings. Return -1 if a < b, 0 if a == b, 1 if a > b."""
    match_a = re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", a)
    match_b = re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", b)
    if not match_a or not match_b:
        raise Refusal(RELEASE_COHERENCE, f"invalid semver comparison: '{a}' vs '{b}'")
    ta = tuple(int(x) for x in match_a.groups())
    tb = tuple(int(x) for x in match_b.groups())
    if ta < tb:
        return -1
    if ta > tb:
        return 1
    return 0


def validate_produced_catalogue(
    manifest: dict[str, Any],
    *,
    desktop_minimum_path: Path | None = None,
) -> None:
    """Validate that produced catalogues meeting or exceeding retirement floor carry desktop >= minimum."""
    rf = TMUX_RETIREMENT_FLOOR
    min_rev = manifest.get("minimum_installer_revision")
    if isinstance(min_rev, int) and min_rev >= rf:
        if desktop_minimum_path is None:
            desktop_minimum_path = (
                Path(__file__).resolve().parents[2]
                / "compat"
                / "terminal_capture_desktop_minimum"
            )
        if not desktop_minimum_path.is_file():
            raise Refusal(SCHEMA_INVALID, "compat/terminal_capture_desktop_minimum file not found")
        min_desktop_ver = desktop_minimum_path.read_text(encoding="utf-8").strip()
        desktop_comp = manifest.get("components", {}).get("desktop", {})
        cand_desktop_ver = desktop_comp.get("version", "")
        if compare_semver(cand_desktop_ver, min_desktop_ver) < 0:
            raise Refusal(
                RELEASE_COHERENCE,
                f"desktop version {cand_desktop_ver} is older than terminal capture desktop minimum {min_desktop_ver}",
            )


def _source_digest_and_len(source: Union[bytes, Path]) -> tuple[str, int]:
    if isinstance(source, Path):
        return stream_sha256_and_length(source)
    return hashlib.sha256(source).hexdigest(), len(source)


def _existing_matches_source(
    dest: Destination,
    key: str,
    source: Union[bytes, Path],
    expected_sha: str,
    expected_len: int,
    content_type: str,
    cache_control: str,
    *,
    strict_metadata: bool,
    err_prefix: str,
) -> Optional[ResultStatus]:
    """Compare remote object against `source`, streaming when the destination supports it.

    Returns `ResultStatus.OK` when matched, `ResultStatus.ABSENT` when absent,
    or another non-OK status when unreadable; raises Refusal on byte/metadata conflict.
    """
    stream_fn = getattr(dest, "get_immutable_digest", None)
    if callable(stream_fn):
        status, actual_sha, actual_len, _etag, actual_ct, actual_cc = stream_fn(key)
        if status == ResultStatus.OK:
            if actual_sha is None or actual_len is None:
                raise Refusal(PUBLISH_INDETERMINATE, f"{err_prefix} has no readable body on {key}")
            if actual_len != expected_len or actual_sha != expected_sha:
                raise Refusal(
                    SAME_VERSION_DIFFERENT_BYTES,
                    f"destination already contains different bytes for immutable key {key}"
                    if not strict_metadata
                    else f"re-read bytes mismatch on {key}",
                )
        else:
            return status
    else:
        existing = dest.get(key)
        if existing.is_ok():
            if existing.body is None:
                raise Refusal(PUBLISH_INDETERMINATE, f"{err_prefix} has no readable body on {key}")
            if isinstance(source, bytes):
                same = existing.body == source
            else:
                same = len(existing.body) == expected_len and hashlib.sha256(existing.body).hexdigest() == expected_sha
            if not same:
                raise Refusal(
                    SAME_VERSION_DIFFERENT_BYTES,
                    f"destination already contains different bytes for immutable key {key}"
                    if not strict_metadata
                    else f"re-read bytes mismatch on {key}",
                )
            actual_ct = existing.content_type
            actual_cc = existing.cache_control
        else:
            return existing.status

    if strict_metadata:
        if actual_ct != content_type:
            raise Refusal(RELEASE_COHERENCE, f"re-read content-type mismatch on {key}: {actual_ct} vs {content_type}")
        if actual_cc != cache_control:
            raise Refusal(RELEASE_COHERENCE, f"re-read cache-control mismatch on {key}: {actual_cc} vs {cache_control}")
    else:
        if (actual_ct and actual_ct != content_type) or (actual_cc and actual_cc != cache_control):
            raise Refusal(
                RELEASE_COHERENCE,
                f"metadata mismatch on existing object {key}: "
                f"content-type ({actual_ct} vs {content_type}), "
                f"cache-control ({actual_cc} vs {cache_control})",
            )
    return ResultStatus.OK


def _claim_immutable_object(
    dest: Destination,
    key: str,
    body: Union[bytes, Path],
    content_type: str,
    cache_control: str,
) -> None:
    """Reuse an exact immutable object or claim its absent key conditionally (streaming file sources)."""
    get_witness().record("dest_key_select", key)
    expected_sha, expected_len = _source_digest_and_len(body)
    st = _existing_matches_source(
        dest,
        key,
        body,
        expected_sha,
        expected_len,
        content_type,
        cache_control,
        strict_metadata=False,
        err_prefix="existing object",
    )
    if st == ResultStatus.OK:
        return
    if st != ResultStatus.ABSENT:
        raise Refusal(PUBLISH_INDETERMINATE, f"preflight read failed on immutable object {key}: {st}")

    put_file_fn = getattr(dest, "put_if_absent_file", None)
    if isinstance(body, Path) and callable(put_file_fn):
        put_res = put_file_fn(
            key=key,
            path=body,
            sha256_digest=expected_sha,
            size_bytes=expected_len,
            content_type=content_type,
            cache_control=cache_control,
        )
    else:
        raw = body.read_bytes() if isinstance(body, Path) else body
        put_res = dest.put_if_absent(
            key=key,
            body=raw,
            content_type=content_type,
            cache_control=cache_control,
        )
    if put_res.status == ResultStatus.OK:
        return
    if put_res.is_precondition_failed():
        re_st = _existing_matches_source(
            dest,
            key,
            body,
            expected_sha,
            expected_len,
            content_type,
            cache_control,
            strict_metadata=False,
            err_prefix="re-read object",
        )
        if re_st == ResultStatus.OK:
            return
        raise Refusal(PUBLISH_INDETERMINATE, f"re-read failed after 412 on {key}")

    raise Refusal(PUBLISH_INDETERMINATE, f"failed to claim immutable object {key}: {put_res.status}")


def _verify_immutable_object(
    dest: Destination,
    key: str,
    expected_body: Union[bytes, Path],
    expected_content_type: str,
    expected_cache_control: str,
) -> None:
    """Authoritative re-read and byte/metadata assertion (streaming when supported)."""
    get_witness().record("dest_key_verify", key)
    expected_sha, expected_len = _source_digest_and_len(expected_body)
    st = _existing_matches_source(
        dest,
        key,
        expected_body,
        expected_sha,
        expected_len,
        expected_content_type,
        expected_cache_control,
        strict_metadata=True,
        err_prefix="re-read object",
    )
    if st != ResultStatus.OK:
        raise Refusal(PUBLISH_INDETERMINATE, f"authoritative re-read failed for {key}")


def _add_claim(
    claims: dict[str, tuple[Union[bytes, Path], str, str]],
    key: str,
    claim: tuple[Union[bytes, Path], str, str],
) -> None:
    if key in claims:
        raise Refusal(RELEASE_COHERENCE, f"duplicate destination claim for {key}")
    claims[key] = claim


def _snapshot_prepared_inventory(snapshot) -> list[dict[str, object]]:
    """Return the receipt-defined prepared file set from captured bytes."""
    roots = [
        (snapshot.manifest_path, "platform.json"),
        (snapshot.journal_dir, "journal"),
        (snapshot.desktop_dir, "desktop"),
    ]
    tmux_dir = getattr(snapshot, "tmux_dir", None)
    if tmux_dir and tmux_dir.exists():
        roots.append((tmux_dir, "tmux"))
    files: list[tuple[Path, str]] = []
    for path, rel in roots:
        if path.is_file():
            files.append((path, rel))
        else:
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    files.append((child, f"{rel}/{child.relative_to(path)}"))
    if snapshot.bootstrap_file:
        files.append((snapshot.bootstrap_file, f"bootstrap/{snapshot.bootstrap_file.name}"))
    installer_file = getattr(snapshot, "installer_file", None)
    if installer_file:
        files.append((installer_file, f"installer/{installer_file.name}"))
    result: list[dict[str, object]] = []
    for path, rel in sorted(files, key=lambda item: item[1]):
        fsha, flen = stream_sha256_and_length(path)
        result.append({"path": rel, "sha256": fsha, "bytes": flen})
    return result


def _validate_recut_receipt(
    receipt: dict,
    snapshot,
    manifest_obj: dict,
    manifest_bytes: bytes,
    base_obj: dict,
) -> None:
    if receipt.get("lane") != manifest_obj.get("lane"):
        raise Refusal(RELEASE_COHERENCE, "recut receipt lane does not match manifest")
    candidate = receipt.get("candidate")
    base = receipt.get("base")
    if not isinstance(candidate, dict) or not isinstance(base, dict):
        raise Refusal(SCHEMA_INVALID, "recut receipt requires base and candidate objects")
    candidate_coord = catalogue_coordinate(manifest_obj)
    if candidate.get("version") != candidate_coord:
        raise Refusal(RELEASE_COHERENCE, "recut receipt candidate version does not match manifest")
    if candidate.get("sha256") != hashlib.sha256(manifest_bytes).hexdigest():
        raise Refusal(RELEASE_COHERENCE, "recut receipt candidate digest does not match manifest")
    if not isinstance(base.get("body"), str) or not isinstance(base.get("etag"), str):
        raise Refusal(SCHEMA_INVALID, "recut receipt base pointer is incomplete")
    if compare_catalogue_coordinates(candidate_coord, str(base.get("version"))) <= 0:
        raise Refusal(RELEASE_COHERENCE, "recut receipt base is not older than candidate")
    prepared_files = receipt.get("prepared_files")
    if not isinstance(prepared_files, list) or any(not isinstance(item, dict) for item in prepared_files):
        raise Refusal(SCHEMA_INVALID, "recut receipt prepared_files must be an object list")
    if prepared_files != _snapshot_prepared_inventory(snapshot):
        raise Refusal(RELEASE_COHERENCE, "captured prepared file inventory differs from recut receipt")
    prepared_by_path = {item.get("path"): item for item in prepared_files}
    if None in prepared_by_path or len(prepared_by_path) != len(prepared_files):
        raise Refusal(SCHEMA_INVALID, "recut receipt prepared file paths must be unique strings")
    sources = receipt.get("sources")
    if not isinstance(sources, list):
        raise Refusal(SCHEMA_INVALID, "recut receipt sources must be a list")
    source_by_path: dict[str, dict] = {}
    for source in sources:
        if not isinstance(source, dict) or source.get("path") not in prepared_by_path:
            raise Refusal(RELEASE_COHERENCE, "recut receipt source path is not inventoried")
        source_path = source["path"]
        if source_path in source_by_path:
            raise Refusal(RELEASE_COHERENCE, "recut receipt maps a prepared path more than once")
        source_by_path[source_path] = source
        prepared = prepared_by_path[source["path"]]
        if source.get("sha256") != prepared.get("sha256") or source.get("bytes") != prepared.get("bytes"):
            raise Refusal(RELEASE_COHERENCE, "recut receipt source fact differs from captured file")

    replacements = receipt.get("replacements")
    if not isinstance(replacements, dict) or not replacements or not set(replacements).issubset({"journal", "desktop", "tmux"}):
        raise Refusal(SCHEMA_INVALID, "recut receipt replacements are invalid")
    origin = "https://updates.solstone.app"
    base_version = catalogue_coordinate(base_obj)
    validate_catalogue_transition(base_obj, manifest_obj)
    validate_arch_retention(base_obj, manifest_obj)
    validate_produced_catalogue(manifest_obj)

    retired = receipt.get("retired_components", [])
    if not isinstance(retired, list) or not set(retired).issubset({"tmux"}):
        raise Refusal(SCHEMA_INVALID, "recut receipt retired_components are invalid")

    base_has_tmux = "tmux" in base_obj["components"]
    cand_has_tmux = "tmux" in manifest_obj["components"]
    if base_has_tmux and not cand_has_tmux:
        if retired != ["tmux"]:
            raise Refusal(RELEASE_COHERENCE, "recut retiring tmux requires retired_components: ['tmux']")
    else:
        if "retired_components" in receipt:
            raise Refusal(RELEASE_COHERENCE, "retired_components only permitted on retirement transition")

    expected_source_paths = set(prepared_by_path) - {"platform.json"}
    if set(source_by_path) != expected_source_paths:
        raise Refusal(RELEASE_COHERENCE, "recut receipt source mapping is incomplete or has extras")

    for component in ("journal", "desktop", "tmux"):
        if component in retired:
            if component in manifest_obj["components"]:
                raise Refusal(RELEASE_COHERENCE, f"recut retired component {component} still present in manifest")
            continue
        if component not in manifest_obj["components"]:
            continue
        if component not in base_obj["components"]:
            continue
        base_component = base_obj["components"][component]
        candidate_component = manifest_obj["components"][component]
        if component not in replacements:
            if candidate_component != base_component:
                raise Refusal(RELEASE_COHERENCE, f"recut changed unselected component {component}")
        else:
            if replacements[component] != candidate_component["version"]:
                raise Refusal(RELEASE_COHERENCE, f"recut replacement version mismatch for {component}")
            if compare_semver(candidate_component["version"], base_component["version"]) <= 0:
                raise Refusal(RELEASE_COHERENCE, f"recut replacement is not newer for {component}")
            for field in candidate_component:
                if field not in {"version", "arches", "provenance"} and candidate_component[field] != base_component.get(field):
                    raise Refusal(RELEASE_COHERENCE, f"recut changed protected {component} field {field}")

    component_prefixes = {
        "journal": "solstone-journal" if "journal" in replacements else "solstone",
        "desktop": "solstone-linux" if "desktop" in replacements else "solstone",
        "tmux": "solstone-tmux" if "tmux" in replacements else "solstone",
    }
    for path, source in source_by_path.items():
        if path.startswith("bootstrap/"):
            journal_version = manifest_obj["components"]["journal"]["version"]
            expected_url = f"{origin}/solstone-journal/release/{journal_version}/{Path(path).name}"
        elif path == f"installer/{INSTALLER_COPY_FILENAME}":
            expected_url = SERVED_INSTALLER_URL
        else:
            component = path.split("/", 1)[0]
            version = manifest_obj["components"][component]["version"] if component in replacements else base_version
            expected_url = f"{origin}/{component_prefixes[component]}/release/{version}/{Path(path).name}"
        if source.get("url") != expected_url:
            raise Refusal(RELEASE_COHERENCE, f"recut receipt source coordinate mismatch for {path}")


def _verify_base_release(dest: Destination, receipt: dict, platform_pin, snapshot_root: Path) -> dict:
    base = receipt["base"]
    base_version = base["version"]
    manifest_res = dest.get(f"solstone/release/{base_version}/platform.json")
    signature_res = dest.get(f"solstone/release/{base_version}/platform.json.minisig")
    if not manifest_res.is_ok() or manifest_res.body is None or not signature_res.is_ok() or signature_res.body is None:
        raise Refusal(PUBLISH_INDETERMINATE, "could not independently read signed recut base")
    manifest_path = snapshot_root / "verified-base-platform.json"
    signature_path = snapshot_root / "verified-base-platform.json.minisig"
    manifest_path.write_bytes(manifest_res.body)
    signature_path.write_bytes(signature_res.body)
    verify_minisign_signature(platform_pin, manifest_path, signature_path)
    base_obj = load_platform_manifest_bytes(manifest_res.body, canonical_refusal=RELEASE_COHERENCE)
    if (
        catalogue_coordinate(base_obj) != base_version
        or base_obj.get("lane") != receipt.get("lane")
        or base_obj.get("platform_key_id") != platform_pin.key_id
    ):
        raise Refusal(RELEASE_COHERENCE, "signed recut base does not match receipt coordinate")
    return base_obj


def _preflight_pq_pointers(dest: Destination, verified_pq, lane: str, work_dir: Path) -> None:
    """Validate trust/offer/advisory ordering against current destination before issuing any PUT."""
    cap = verified_pq.inputs
    if verified_pq.advisory_sequence is not None and cap.advisory_bytes is not None:
        cur_adv = dest.get(ADVISORY_DOC_KEY)
        if cur_adv.is_ok() and cur_adv.body is not None and cur_adv.body != cap.advisory_bytes:
            try:
                cur_adv_doc = parse_json_strict(cur_adv.body)
            except Refusal:
                cur_adv_doc = None
            if isinstance(cur_adv_doc, dict) and type(cur_adv_doc.get("sequence")) is int:
                cur_seq = cur_adv_doc["sequence"]
                if verified_pq.advisory_sequence < cur_seq:
                    raise Refusal(
                        ROLLBACK_REFUSED,
                        f"candidate advisory sequence {verified_pq.advisory_sequence} is lower than current {cur_seq}",
                    )
                if verified_pq.advisory_sequence == cur_seq:
                    raise Refusal(
                        RELEASE_COHERENCE,
                        f"conflicting advisory bytes at sequence {verified_pq.advisory_sequence}",
                    )
            if cap.expect_advisory_absent:
                raise Refusal(RELEASE_COHERENCE, "advisory document expected absent, but different bytes exist")
            if (
                cap.expected_prev_advisory_sha256 is not None
                and hashlib.sha256(cur_adv.body).hexdigest() != cap.expected_prev_advisory_sha256
            ):
                raise Refusal(RELEASE_COHERENCE, "advisory document digest mismatch against expected previous")
        elif cur_adv.is_absent() and cap.expected_prev_advisory_sha256 is not None:
            raise Refusal(RELEASE_COHERENCE, "advisory document expected previous digest, but object is absent")
        elif not cur_adv.is_ok() and not cur_adv.is_absent():
            raise Refusal(PUBLISH_INDETERMINATE, f"failed reading {ADVISORY_DOC_KEY}: {cur_adv.status}")

    cur_trust = dest.get(TRUST_KEY)
    trust_changing = not (cur_trust.is_ok() and cur_trust.body == cap.trust_bytes)
    if trust_changing and cur_trust.is_ok() and cur_trust.body is not None:
        if cap.expect_trust_absent:
            raise Refusal(RELEASE_COHERENCE, "trust bundle expected absent, but different bytes exist")
        if cap.expected_prev_trust_sha256 is not None and hashlib.sha256(cur_trust.body).hexdigest() != cap.expected_prev_trust_sha256:
            raise Refusal(RELEASE_COHERENCE, "trust bundle digest mismatch against expected previous")
        enforce_trust_bundle_advance(
            cap.verifier_bin,
            cap.root_pub_path,
            cur_trust.body,
            verified_pq.root_generation,
            verified_pq.policy_generation,
            work_dir,
            now_unix=cap.now_unix,
            label="preflight trust bundle",
        )
    elif trust_changing and cur_trust.is_absent():
        if cap.expected_prev_trust_sha256 is not None:
            raise Refusal(RELEASE_COHERENCE, "trust bundle expected previous digest, but object is absent")
    elif not cur_trust.is_ok() and not cur_trust.is_absent():
        raise Refusal(PUBLISH_INDETERMINATE, f"failed reading {TRUST_KEY}: {cur_trust.status}")

    if trust_changing and cap.policy_path is None:
        raise Refusal(
            SCHEMA_INVALID,
            "pq_policy_path is required whenever solstone/update-auth/v1/trust.cbor is created or updated",
        )

    ptr_key = offer_pointer_key(cap.product, lane)
    cur_offer = dest.get(ptr_key)
    if cur_offer.is_ok() and cur_offer.body is not None:
        cur_offer_file = work_dir / "preflight-cur-offer.cose"
        cur_offer_file.write_bytes(cur_offer.body)
        pc = run_promote_check(
            cap.verifier_bin,
            cap.root_pub_path,
            cap.trust_path,
            cap.product,
            lane,
            cap.offer_path,
            cur_offer_file,
            candidate_sha256=cap.offer_sha256,
            now_unix=cap.now_unix,
        )
        if pc["result"] == "promote":
            cur_sha = hashlib.sha256(cur_offer.body).hexdigest()
            if cap.expect_offer_absent:
                raise Refusal(RELEASE_COHERENCE, f"offer pointer expected absent at {ptr_key}, found {cur_sha}")
            if cap.expected_prev_offer_sha256 is not None and cur_sha != cap.expected_prev_offer_sha256:
                raise Refusal(
                    RELEASE_COHERENCE,
                    f"offer pointer moved: expected previous {cap.expected_prev_offer_sha256}, read {cur_sha}",
                )
    elif cur_offer.is_absent():
        if cap.expected_prev_offer_sha256 is not None:
            raise Refusal(RELEASE_COHERENCE, f"offer pointer expected previous at {ptr_key}, but object is absent")
        run_promote_check(
            cap.verifier_bin,
            cap.root_pub_path,
            cap.trust_path,
            cap.product,
            lane,
            cap.offer_path,
            None,
            candidate_sha256=cap.offer_sha256,
            now_unix=cap.now_unix,
        )
    else:
        raise Refusal(PUBLISH_INDETERMINATE, f"failed reading {ptr_key}: {cur_offer.status}")


def _make_publish_report(
    version: str,
    lane: str,
    manifest_key: str,
    sig_key: str,
    latest_key: str,
    latest_promoted: bool,
    verified_pq=None,
    pq_offer_promoted: bool = False,
) -> PublishReport:
    if verified_pq is None:
        return PublishReport(version, lane, manifest_key, sig_key, latest_key, latest_promoted)
    return PublishReport(
        version=version,
        lane=lane,
        manifest_key=manifest_key,
        signature_key=sig_key,
        latest_key=latest_key,
        latest_promoted=latest_promoted,
        pq_offer_sha256=verified_pq.inputs.offer_sha256,
        pq_offer_sequence=verified_pq.offer_sequence,
        pq_trust_sha256=verified_pq.inputs.trust_sha256,
        pq_policy_generation=verified_pq.policy_generation,
        pq_advisory_sha256=verified_pq.advisory_sha256,
        pq_advisory_sequence=verified_pq.advisory_sequence,
        pq_offer_promoted=pq_offer_promoted,
    )


def publish_release(*args, **kwargs) -> PublishReport:
    """Closed production publication entrypoint."""
    # Strict argument allowlist check BEFORE capture
    pq_kw = {
        "pq_verifier_bin",
        "pq_trust_path",
        "pq_offer_path",
        "pq_policy_path",
        "pq_transition_paths",
        "pq_advisory_path",
        "pq_advisory_sig_path",
        "pq_product",
        "pq_root_pub_path",
        "pq_expected_prev_offer_sha256",
        "pq_expect_offer_absent",
        "pq_expected_prev_trust_sha256",
        "pq_expect_trust_absent",
        "pq_expected_prev_advisory_sha256",
        "pq_expected_prev_advisory_sig_sha256",
        "pq_expect_advisory_absent",
        "pq_now_unix",
    }
    allowed_kw = {
        "manifest_path", "signature_path", "journal_dir", "desktop_dir",
        "dest", "bootstrap_file", "expected_latest_receipt", "expect_latest_absent",
        "installer_file",
    } | pq_kw
    if "tmux_dir" in kwargs:
        raise Refusal(UNSAFE_FILENAME, "publish_release received unexpected arguments outside closed allowlist")
    if len(args) > 6 or any(k not in allowed_kw for k in kwargs):
        raise Refusal(UNSAFE_FILENAME, "publish_release received unexpected arguments outside closed allowlist")

    # Map parameters
    pos_names = ["manifest_path", "signature_path", "journal_dir", "desktop_dir", "dest", "bootstrap_file"]
    bound = {}
    for idx, arg in enumerate(args):
        bound[pos_names[idx]] = arg
    for k, v in kwargs.items():
        if k in bound:
            raise Refusal(SCHEMA_INVALID, f"duplicate argument: {k}")
        bound[k] = v

    for req in ["manifest_path", "signature_path", "journal_dir", "desktop_dir", "dest"]:
        if req not in bound:
            raise Refusal(SCHEMA_INVALID, f"missing required argument: {req}")

    manifest_path: Path = Path(bound["manifest_path"])
    signature_path: Path = Path(bound["signature_path"])
    journal_dir: Path = Path(bound["journal_dir"])
    desktop_dir: Path = Path(bound["desktop_dir"])
    dest: Destination = bound["dest"]
    bootstrap_file: Optional[Path] = Path(bound["bootstrap_file"]) if bound.get("bootstrap_file") else None
    receipt_path: Optional[Path] = Path(bound["expected_latest_receipt"]) if bound.get("expected_latest_receipt") else None
    expect_latest_absent = bool(bound.get("expect_latest_absent", False))
    installer_file: Optional[Path] = Path(bound["installer_file"]) if bound.get("installer_file") else None

    pq_enabled = any(
        bound.get(k) not in (None, False, (), [])
        for k in pq_kw
    )
    if pq_enabled:
        if not bound.get("pq_verifier_bin") or not bound.get("pq_trust_path") or not bound.get("pq_offer_path"):
            raise Refusal(
                SCHEMA_INVALID,
                "PQ publication requires pq_verifier_bin, pq_trust_path, and pq_offer_path",
            )

    is_fixture_dest = (
        type(dest) is FixtureDestination
        and getattr(dest, "_build_token", None) is FIXTURE_BUILD_TOKEN
    )
    if not is_fixture_dest and (receipt_path is None) == (not expect_latest_absent):
        raise Refusal(SCHEMA_INVALID, "production publish requires exactly one latest expectation")

    # Check manifest before capture
    manifest_pre = parse_json_strict(manifest_path.read_text(encoding="utf-8"))
    manifest_has_tmux = "tmux" in manifest_pre.get("components", {})
    if manifest_has_tmux:
        if not is_fixture_dest:
            raise Refusal(RELEASE_COHERENCE, "production publish does not accept manifests containing tmux")
        sibling_tmux = desktop_dir.parent / "tmux"
        tmux_dir = sibling_tmux if sibling_tmux.exists() else None
    else:
        tmux_dir = None

    # 1. Capture release sources into private 0700 directory
    with capture_release_sources(
        manifest_path=manifest_path,
        signature_path=signature_path,
        journal_dir=journal_dir,
        desktop_dir=desktop_dir,
        tmux_dir=tmux_dir,
        bootstrap_file=bootstrap_file,
        receipt_path=receipt_path,
        installer_file=installer_file,
    ) as snapshot:

        captured_pq = None
        if pq_enabled:
            raw_transitions = bound.get("pq_transition_paths") or ()
            captured_pq = capture_pq_inputs(
                snapshot.snapshot_root / "pq",
                verifier_bin=Path(bound["pq_verifier_bin"]),
                trust_path=Path(bound["pq_trust_path"]),
                offer_path=Path(bound["pq_offer_path"]),
                product=str(bound.get("pq_product") or PQ_PRODUCT_LINUX_TREE),
                policy_path=Path(bound["pq_policy_path"]) if bound.get("pq_policy_path") else None,
                transition_paths=[Path(p) for p in raw_transitions],
                advisory_path=Path(bound["pq_advisory_path"]) if bound.get("pq_advisory_path") else None,
                advisory_sig_path=Path(bound["pq_advisory_sig_path"]) if bound.get("pq_advisory_sig_path") else None,
                root_pub_path=Path(bound["pq_root_pub_path"]) if bound.get("pq_root_pub_path") else None,
                expected_prev_offer_sha256=bound.get("pq_expected_prev_offer_sha256"),
                expect_offer_absent=bool(bound.get("pq_expect_offer_absent", False)),
                expected_prev_trust_sha256=bound.get("pq_expected_prev_trust_sha256"),
                expect_trust_absent=bool(bound.get("pq_expect_trust_absent", False)),
                expected_prev_advisory_sha256=bound.get("pq_expected_prev_advisory_sha256"),
                expected_prev_advisory_sig_sha256=bound.get("pq_expected_prev_advisory_sig_sha256"),
                expect_advisory_absent=bool(bound.get("pq_expect_advisory_absent", False)),
                now_unix=bound.get("pq_now_unix"),
                allow_non_production=is_fixture_dest,
            )

        # 2. Fire post-capture hook only for authorized FixtureDestination
        if is_fixture_dest and dest._post_capture_hook is not None:
            dest._post_capture_hook()

        # 3. Semantic operations from SNAPSHOT paths only
        manifest_bytes = snapshot.manifest_path.read_bytes()
        signature_bytes = snapshot.signature_path.read_bytes()

        manifest_obj = load_platform_manifest_bytes(
            manifest_bytes,
            canonical_refusal=RELEASE_COHERENCE,
        )
        canonical_manifest = manifest_bytes

        receipt_obj = None
        if snapshot.receipt_path:
            receipt_obj = parse_json_strict(snapshot.receipt_path.read_bytes())
            if not isinstance(receipt_obj, dict) or receipt_obj.get("schema_version") != 1:
                raise Refusal(SCHEMA_INVALID, "invalid recut receipt")

        version = catalogue_coordinate(manifest_obj)
        lane = manifest_obj["lane"]
        platform_key_id = manifest_obj["platform_key_id"]

        # Resolve platform pin
        if is_fixture_dest and dest.platform_pin is not None:
            platform_pin = dest.platform_pin
        else:
            platform_pin = require_production_platform_pin()

        if platform_key_id != platform_pin.key_id:
            raise Refusal(
                SIGNATURE_PIN_MISMATCH,
                f"manifest platform_key_id '{platform_key_id}' does not match verification pin '{platform_pin.key_id}'",
            )

        verify_minisign_signature(platform_pin, snapshot.manifest_path, snapshot.signature_path)

        if receipt_obj is not None:
            base_obj = _verify_base_release(dest, receipt_obj, platform_pin, snapshot.snapshot_root)
            _validate_recut_receipt(receipt_obj, snapshot, manifest_obj, manifest_bytes, base_obj)

        # Resolve native pins
        if is_fixture_dest and dest.pinset is not None:
            pins = dest.pinset
        else:
            pins = embedded_pins()

        # Ingest components from snapshot trees
        # Expected updates origin for journal
        expected_origin = "https://updates.solstone.app"
        ingested_j = ingest_journal(
            native_dir=snapshot.journal_dir,
            lane=lane,
            origin=expected_origin,
            bootstrap_file=snapshot.bootstrap_file,
            pin=pins.journal,
        )
        ingested_d = ingest_desktop(
            native_dir=snapshot.desktop_dir,
            pin=pins.desktop,
        )
        if manifest_has_tmux:
            ingested_t = ingest_tmux(
                native_dir=snapshot.tmux_dir,
                pin=pins.tmux,
            )

        # Require provenance bootstrap URL to match exact production format
        j_manifest_comp = manifest_obj["components"].get("journal", {})
        j_provenance = j_manifest_comp.get("provenance", {})
        j_boot_url = j_provenance.get("bootstrap", {}).get("url", "")
        expected_boot_filename = f"solstone-journal-{ingested_j.version}-install.sh"
        expected_boot_url = f"https://updates.solstone.app/solstone-journal/{lane}/{ingested_j.version}/{expected_boot_filename}"
        if j_boot_url != expected_boot_url:
            raise Refusal(
                RELEASE_COHERENCE,
                f"platform manifest journal bootstrap url mismatch: expected '{expected_boot_url}', got '{j_boot_url}'",
            )

        # Compare snapshot payload facts to platform.json components
        scanned_components = {
            "journal": ingested_j,
            "desktop": ingested_d,
        }
        if manifest_has_tmux:
            scanned_components["tmux"] = ingested_t

        for comp_name, scanned_comp in scanned_components.items():
            if comp_name not in manifest_obj["components"]:
                raise Refusal(RELEASE_COHERENCE, f"platform manifest missing component '{comp_name}'")
            comp_obj = manifest_obj["components"][comp_name]
            if comp_obj.get("version") != scanned_comp.version:
                raise Refusal(RELEASE_COHERENCE, f"component '{comp_name}' version mismatch: manifest {comp_obj.get('version')} vs scanned {scanned_comp.version}")
            if set(comp_obj.get("arches", {})) != set(scanned_comp.arches):
                raise Refusal(RELEASE_COHERENCE, f"component '{comp_name}' arches differ: manifest {sorted(comp_obj.get('arches', {}))} vs scanned {sorted(scanned_comp.arches)}")

            for arch_name, scanned_variants in scanned_comp.arches.items():
                if arch_name not in comp_obj.get("arches", {}):
                    raise Refusal(RELEASE_COHERENCE, f"component '{comp_name}' missing arch '{arch_name}' in manifest")
                manifest_variants = comp_obj["arches"][arch_name]
                for var_type, scanned_var in scanned_variants.items():
                    if var_type not in manifest_variants:
                        raise Refusal(RELEASE_COHERENCE, f"component '{comp_name}' arch '{arch_name}' missing variant '{var_type}'")
                    mvar = manifest_variants[var_type]
                    # Verify fields
                    for field in ["filename", "sha256", "bytes", "native_target", "package_identity", "executable", "payload_build_id", "archive_inventory", "authority"]:
                        if mvar.get(field) != scanned_var.get(field):
                            raise Refusal(RELEASE_COHERENCE, f"component '{comp_name}' {arch_name}/{var_type} mismatch in {field}")

        # Prepare list of all immutable objects to claim and verify
        # Dictionary of key -> (bytes, content_type, cache_control)
        claims_to_make: dict[str, tuple[bytes, str, str]] = {}

        # 1. Native objects (claim ONLY ingest-identified native authority, sidecars, and variant artifacts)
        # Journal objects
        for target_arch in ["x86_64", "aarch64"]:
            arch_dir = snapshot.journal_dir / f"linux-{target_arch}"
            if not arch_dir.is_dir():
                arch_dir = snapshot.journal_dir

            j_ver = ingested_j.version
            j_files = {
                f"solstone-journal-{j_ver}-linux-{target_arch}.manifest.json",
                f"solstone-journal-{j_ver}-linux-{target_arch}.manifest.json.minisig",
                f"solstone-journal-{j_ver}-linux-{target_arch}.release",
                f"solstone-journal-{j_ver}-linux-{target_arch}.sha256",
            }
            if target_arch in ingested_j.arches:
                for var_data in ingested_j.arches[target_arch].values():
                    j_files.add(var_data["filename"])

            for fname in sorted(j_files):
                fpath = arch_dir / fname
                if fpath.is_file():
                    k = f"solstone/{lane}/{version}/{fname}"
                    if fname.endswith(".json"):
                        ct = "application/json"
                    elif fname.endswith(".minisig") or fname.endswith(".tar.gz") or fname.endswith(".deb") or fname.endswith(".rpm"):
                        ct = "application/octet-stream"
                    else:
                        ct = "text/plain; charset=utf-8"
                    _add_claim(claims_to_make, k, (fpath, ct, "public, max-age=31536000, immutable"))

        # Desktop objects
        d_ver = ingested_d.version
        d_files: set[str] = set()
        for target_arch, d_variants in ingested_d.arches.items():
            d_manifest = f"solstone-linux-{d_ver}-{get_target_mapping(target_arch).native_target}.rust-release-manifest.json"
            d_files.update({d_manifest, f"{d_manifest}.minisig"})
            for var_data in d_variants.values():
                d_files.add(var_data["filename"])

        for fname in sorted(d_files):
            fpath = snapshot.desktop_dir / fname
            if fpath.is_file():
                k = f"solstone/{lane}/{version}/{fname}"
                if fname.endswith(".json"):
                    ct = "application/json"
                elif fname.endswith(".minisig") or fname.endswith(".tar.gz") or fname.endswith(".deb") or fname.endswith(".rpm"):
                    ct = "application/octet-stream"
                else:
                    ct = "text/plain; charset=utf-8"
                _add_claim(claims_to_make, k, (fpath, ct, "public, max-age=31536000, immutable"))

        # Tmux objects
        if manifest_has_tmux:
            t_ver = ingested_t.version
            t_files = {
                "SHA256SUMS",
                "SHA256SUMS.minisig",
            }
            for target_arch in ["x86_64", "aarch64"]:
                mapping = get_target_mapping(target_arch)
                t_files.add(f"solstone-tmux-{t_ver}-{mapping.musl_target}.target.json")
                if target_arch in ingested_t.arches:
                    for var_data in ingested_t.arches[target_arch].values():
                        t_files.add(var_data["filename"])

            for fname in sorted(t_files):
                fpath = snapshot.tmux_dir / fname
                if fpath.is_file():
                    k = f"solstone/{lane}/{version}/{fname}"
                    if fname.endswith(".json"):
                        ct = "application/json"
                    elif fname.endswith(".minisig") or fname.endswith(".tar.gz") or fname.endswith(".deb") or fname.endswith(".rpm"):
                        ct = "application/octet-stream"
                    else:
                        ct = "text/plain; charset=utf-8"
                    _add_claim(claims_to_make, k, (fpath, ct, "public, max-age=31536000, immutable"))

        # 2. Journal bootstrap object
        if snapshot.bootstrap_file and snapshot.bootstrap_file.is_file():
            boot_bytes = snapshot.bootstrap_file.read_bytes()
        else:
            boot_bytes = (snapshot.journal_dir / expected_boot_filename).read_bytes() if (snapshot.journal_dir / expected_boot_filename).is_file() else (snapshot.journal_dir / "linux-x86_64" / expected_boot_filename).read_bytes()

        boot_key = f"solstone-journal/{lane}/{ingested_j.version}/{expected_boot_filename}"
        bootstrap_claim = (boot_bytes, "application/octet-stream", "public, max-age=31536000, immutable")

        # The installer copy the catalogue names is claimed with the natives,
        # before the platform pair, and only with the exact bytes it names.
        installer_block = manifest_obj.get("installer")
        if (installer_block is None) != (snapshot.installer_file is None):
            raise Refusal(
                RELEASE_COHERENCE,
                "the catalogue names an installer copy exactly when one is published with it",
            )
        if installer_block is not None:
            installer_bytes = snapshot.installer_file.read_bytes()
            if (
                snapshot.installer_file.name != installer_block["filename"]
                or hashlib.sha256(installer_bytes).hexdigest() != installer_block["sha256"]
            ):
                raise Refusal(RELEASE_COHERENCE, "the installer copy is not the one the catalogue names")
            _add_claim(
                claims_to_make,
                f"solstone/{lane}/{version}/{installer_block['filename']}",
                (installer_bytes, "text/plain; charset=utf-8", "public, max-age=31536000, immutable"),
            )

        # 3. Platform pair
        manifest_key = f"solstone/{lane}/{version}/platform.json"
        sig_key = f"solstone/{lane}/{version}/platform.json.minisig"
        platform_manifest_claim = (canonical_manifest, "application/json", "public, max-age=31536000, immutable")
        platform_sig_claim = (signature_bytes, "application/octet-stream", "public, max-age=31536000, immutable")

        latest_key = f"solstone/{lane}/latest"
        latest_body = f"{version}\n".encode("utf-8")
        latest_ct = "text/plain; charset=utf-8"
        latest_cc = "no-store, max-age=0"

        verified_pq = None
        pq_work_dir = snapshot.snapshot_root / "pq-work"
        if captured_pq is not None:
            pq_work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            verified_pq = verify_captured_pq_release(
                captured_pq,
                manifest_obj=manifest_obj,
                manifest_bytes=canonical_manifest,
                signature_bytes=signature_bytes,
                journal_dir=snapshot.journal_dir,
                desktop_dir=snapshot.desktop_dir,
                bootstrap_file=snapshot.bootstrap_file,
                installer_file=snapshot.installer_file,
                platform_pin=platform_pin,
                work_dir=pq_work_dir,
            )
        elif lane == "release":
            # Once the Linux ML-DSA-65 bridge is active (manifest carries rev >= 24
            # installer, or any arch's validated native .release carries
            # min_bootstrap_revision >= 5), refuse immediately before any destination access.
            inst_rev = installer_block.get("revision") if isinstance(installer_block, dict) else None
            j_arches = sorted((manifest_obj.get("components") or {}).get("journal", {}).get("arches", {}).keys())
            min_boot_map = ingested_j.min_bootstrap_revisions or {}
            if not j_arches or any(a not in min_boot_map for a in j_arches):
                raise Refusal(
                    RELEASE_COHERENCE,
                    "missing validated native min_bootstrap_revision across journal architectures",
                )
            j_min_boot = max(min_boot_map[a] for a in j_arches)
            if (type(inst_rev) is int and inst_rev >= 24) or j_min_boot >= 5:
                raise Refusal(
                    SCHEMA_INVALID,
                    f"ML-DSA-65 authorization inputs are required for bridge release-lane publication (installer_revision={inst_rev}, min_bootstrap_revision={j_min_boot})",
                )

        # Fence the release against the exact pointer observed during preparation.
        current_latest = dest.get(latest_key)
        expected_etag: str
        legacy_equal = False
        if receipt_obj is not None:
            expected_base_body = receipt_obj["base"]["body"].encode("utf-8")
            expected_base_etag = receipt_obj["base"]["etag"]
            if current_latest.is_ok() and current_latest.body == latest_body:
                for k, (b, ct, cc) in sorted(claims_to_make.items()):
                    _verify_immutable_object(dest, k, b, ct, cc)
                _verify_immutable_object(dest, boot_key, bootstrap_claim[0], bootstrap_claim[1], bootstrap_claim[2])
                _verify_immutable_object(dest, manifest_key, platform_manifest_claim[0], platform_manifest_claim[1], platform_manifest_claim[2])
                _verify_immutable_object(dest, sig_key, platform_sig_claim[0], platform_sig_claim[1], platform_sig_claim[2])
                if verified_pq is not None:
                    verify_pq_published_state(dest, verified_pq, lane)
                _verify_immutable_object(dest, latest_key, latest_body, latest_ct, latest_cc)
                return _make_publish_report(version, lane, manifest_key, sig_key, latest_key, False, verified_pq)
            if (
                not current_latest.is_ok()
                or current_latest.body != expected_base_body
                or current_latest.etag != expected_base_etag
            ):
                raise Refusal(RELEASE_COHERENCE, "latest moved since recut preparation; prepare again")
            expected_etag = expected_base_etag
        elif expect_latest_absent:
            if not current_latest.is_absent():
                raise Refusal(RELEASE_COHERENCE, "initial publication expected latest to be absent")
            expected_etag = ""
        else:
            # Compatibility for the sealed in-memory fixture only. Production callers
            # are required to provide an explicit expectation above.
            if current_latest.is_ok():
                curr_ver = (current_latest.body or b"").decode("utf-8", errors="strict").strip()
                try:
                    cmp = compare_catalogue_coordinates(version, curr_ver)
                except Refusal as err:
                    raise Refusal(RELEASE_COHERENCE, f"existing latest pointer is not a valid coordinate: '{curr_ver}'") from err
                if cmp < 0:
                    raise Refusal(ROLLBACK_REFUSED, f"incoming version {version} is older than current latest {curr_ver}")
                if cmp == 0:
                    legacy_equal = True
                expected_etag = current_latest.etag or ""
            elif current_latest.is_absent():
                expected_etag = ""
            else:
                raise Refusal(PUBLISH_INDETERMINATE, f"failed to read {latest_key}: {current_latest.status}")

        if verified_pq is not None:
            _preflight_pq_pointers(dest, verified_pq, lane, pq_work_dir)
        elif lane == "release":
            # After bridge activation on the destination (live offer.cose or trust.cbor),
            # omitting all PQ arguments must refuse before any immutable claim or latest write.
            cur_offer_probe = dest.get(offer_pointer_key(PQ_PRODUCT_LINUX_TREE, "release"))
            if cur_offer_probe.is_ok():
                raise Refusal(
                    SCHEMA_INVALID,
                    "ML-DSA-65 authorization inputs are required: release lane offer.cose is already active",
                )
            if not cur_offer_probe.is_absent():
                raise Refusal(
                    PUBLISH_INDETERMINATE,
                    f"failed checking active release offer.cose before legacy publish: {cur_offer_probe.status}",
                )
            cur_trust_probe = dest.get(TRUST_KEY)
            if cur_trust_probe.is_ok():
                raise Refusal(
                    SCHEMA_INVALID,
                    "ML-DSA-65 authorization inputs are required: update-auth trust.cbor is already active",
                )
            if not cur_trust_probe.is_absent():
                raise Refusal(
                    PUBLISH_INDETERMINATE,
                    f"failed checking active trust.cbor before legacy publish: {cur_trust_probe.status}",
                )

        # Execute Phase 1: Claim natives
        for k, (b, ct, cc) in sorted(claims_to_make.items()):
            _claim_immutable_object(dest, k, b, ct, cc)

        # Execute Phase 2: Claim bootstrap
        _claim_immutable_object(dest, boot_key, bootstrap_claim[0], bootstrap_claim[1], bootstrap_claim[2])

        # Execute Phase 3: Claim platform pair
        _claim_immutable_object(dest, manifest_key, platform_manifest_claim[0], platform_manifest_claim[1], platform_manifest_claim[2])
        _claim_immutable_object(dest, sig_key, platform_sig_claim[0], platform_sig_claim[1], platform_sig_claim[2])

        # Execute Phase 3b: Claim immutable advisory, policy, transition, and offer objects
        if verified_pq is not None:
            for k, (b, ct, cc) in sorted(verified_pq.immutable_claims.items()):
                _claim_immutable_object(dest, k, b, ct, cc)

        # Execute Phase 4: Authoritative re-read and verify complete dependency set
        for k, (b, ct, cc) in sorted(claims_to_make.items()):
            _verify_immutable_object(dest, k, b, ct, cc)
        _verify_immutable_object(dest, boot_key, bootstrap_claim[0], bootstrap_claim[1], bootstrap_claim[2])
        _verify_immutable_object(dest, manifest_key, platform_manifest_claim[0], platform_manifest_claim[1], platform_manifest_claim[2])
        _verify_immutable_object(dest, sig_key, platform_sig_claim[0], platform_sig_claim[1], platform_sig_claim[2])
        if verified_pq is not None:
            for k, (b, ct, cc) in sorted(verified_pq.immutable_claims.items()):
                _verify_immutable_object(dest, k, b, ct, cc)
            for k, (_p, fsha, flen) in sorted(verified_pq.journal_native_readback.items()):
                verify_existing_immutable_digest(dest, k, fsha, flen)

        # Execute Phase 4b: CAS-promote advisory, trust bundle, and offer strictly before latest
        pq_offer_promoted = False
        if verified_pq is not None:
            cap = verified_pq.inputs
            if (
                verified_pq.advisory_sequence is not None
                and cap.advisory_bytes is not None
                and cap.advisory_sig_bytes is not None
            ):
                promote_advisory_pointers(
                    dest,
                    cap.advisory_bytes,
                    cap.advisory_sig_bytes,
                    verified_pq.advisory_sequence,
                    expected_prev_doc_sha256=cap.expected_prev_advisory_sha256,
                    expected_prev_sig_sha256=cap.expected_prev_advisory_sig_sha256,
                    expect_absent=cap.expect_advisory_absent,
                )
            promote_trust_bundle_pointer(
                dest,
                cap.verifier_bin,
                cap.root_pub_path,
                cap.trust_bytes,
                verified_pq.policy_generation,
                pq_work_dir,
                candidate_root_generation=verified_pq.root_generation,
                expected_prev_trust_sha256=cap.expected_prev_trust_sha256,
                expect_absent=cap.expect_trust_absent,
                now_unix=cap.now_unix,
            )
            pq_offer_promoted = promote_offer_pointer(
                dest,
                cap.verifier_bin,
                cap.root_pub_path,
                cap.trust_path,
                cap.product,
                lane,
                cap.offer_path,
                cap.offer_bytes,
                pq_work_dir,
                expected_prev_offer_sha256=cap.expected_prev_offer_sha256,
                expect_absent=cap.expect_offer_absent,
                now_unix=cap.now_unix,
            )

        if legacy_equal:
            _verify_immutable_object(dest, latest_key, latest_body, latest_ct, latest_cc)
            return _make_publish_report(
                version, lane, manifest_key, sig_key, latest_key, False, verified_pq, pq_offer_promoted
            )

        # Execute Phase 5 exactly once. Never adopt a newer pointer generation.
        cas_res = dest.compare_and_swap(
            key=latest_key,
            body=latest_body,
            expected_etag=expected_etag,
            content_type=latest_ct,
            cache_control=latest_cc,
        )
        if cas_res.is_ok():
            _verify_immutable_object(dest, latest_key, latest_body, latest_ct, latest_cc)
            return _make_publish_report(
                version, lane, manifest_key, sig_key, latest_key, True, verified_pq, pq_offer_promoted
            )

        reread = dest.get(latest_key)
        if reread.is_ok() and reread.body == latest_body:
            _verify_immutable_object(dest, latest_key, latest_body, latest_ct, latest_cc)
            return _make_publish_report(
                version, lane, manifest_key, sig_key, latest_key, False, verified_pq, pq_offer_promoted
            )
        if reread.is_ok() and reread.body is not None:
            observed = reread.body.decode("utf-8", errors="replace").strip()
            if compare_catalogue_coordinates(version, observed) < 0:
                raise Refusal(ROLLBACK_REFUSED, f"incoming version {version} is older than current latest {observed}")
            raise Refusal(RELEASE_COHERENCE, f"candidate is not current; latest moved to {observed}")
        raise Refusal(PUBLISH_INDETERMINATE, f"CAS outcome indeterminate for {latest_key}: {cas_res.status}")
