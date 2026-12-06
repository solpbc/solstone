# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""ML-DSA-65 second-signature handoff, verification, and promotion helpers.

Cryptographic verification, bundle assembly, and offer promotion ordering are
delegated to an external verifier binary (`--pq-verifier-bin`) rather than
duplicating CBOR parsing in Python.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time
from typing import Any, Optional, Sequence, Union

from solstone_platform.canonical import parse_json_strict
from solstone_platform.destination import Destination, ResultStatus
from solstone_platform.ingest import verify_minisign_signature
from solstone_platform.pins import (
    UPDATE_PQ_ROOT_BYTES,
    MinisignPin,
    require_production_platform_pin,
    require_production_pq_root_pin,
)
from solstone_platform.r2 import classify_destination_key
from solstone_platform.refusals import (
    CAPTURE_FILE_DISAPPEARED,
    CAPTURE_HARDLINK_ALIAS,
    CAPTURE_PATH_ESCAPE,
    CAPTURE_SIZE_LIMIT_EXCEEDED,
    CAPTURE_SPECIAL_FILE,
    CAPTURE_SYMLINK_TRAVERSAL,
    FIXTURE_KEY_REFUSED,
    LANE_INVALID,
    PIN_MISMATCH,
    PRODUCTION_UNAVAILABLE,
    PUBLISH_INDETERMINATE,
    RELEASE_COHERENCE,
    ROLLBACK_REFUSED,
    SAME_VERSION_DIFFERENT_BYTES,
    SCHEMA_INVALID,
    SIGNATURE_PIN_MISMATCH,
    SOURCE_CHANGED_DURING_CAPTURE,
    UNSAFE_FILENAME,
    Refusal,
)
from solstone_platform.schema import (
    VALID_LANES,
    catalogue_coordinate,
    load_platform_manifest_bytes,
    parse_catalogue_coordinate,
)
from solstone_platform.targets import get_target_mapping
from solstone_platform.testdest import FIXTURE_BUILD_TOKEN, FixtureDestination
from solstone_platform.witness import get_witness

PQ_PRODUCT_LINUX_TREE = "solstone-linux-tree"
ALLOWED_PQ_PRODUCTS = (PQ_PRODUCT_LINUX_TREE,)
HANDOFF_SCHEMA = "solpbc-update-handoff/1"

TRUST_KEY = "solstone/update-auth/v1/trust.cbor"
ADVISORY_DOC_KEY = "security/advisory.json"
ADVISORY_SIG_KEY = "security/advisory.json.minisig"

IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable"
POINTER_CACHE_CONTROL = "no-store, max-age=0"

CT_COSE = "application/cose"
CT_CBOR = "application/cbor"
CT_JSON = "application/json"
CT_ADVISORY_SIG = "text/plain"

MAX_POLICY_BYTES = 64 * 1024
MAX_TRANSITION_BYTES = 16 * 1024
MAX_OFFER_BYTES = 128 * 1024
MAX_TRUST_BUNDLE_BYTES = 1024 * 1024
MAX_ADVISORY_BYTES = 64 * 1024
MAX_ADVISORY_SIG_BYTES = 16 * 1024
MAX_STAGED_TARGET_BYTES = 16 * 1024 * 1024 * 1024
STREAM_CHUNK_BYTES = 4 * 1024 * 1024

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_REFUSED_RE = re.compile(r"^refused:\s*([a-z0-9-]+):\s*(.*)$")
_SEQ_BACKWARD_RE = re.compile(r"candidate sequence (\d+) is not above current (\d+)")
_COHERENCE_VERIFY_CODES = frozenset({
    "staged-mismatch",
    "target-missing",
    "target-mismatch",
    "target-path",
    "target-arch",
    "advisory-path",
    "advisory-missing",
    "io",
    "release-coordinate",
    "too-large",
    "usage",
})


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require_valid_pq_product(product: str) -> str:
    if product not in ALLOWED_PQ_PRODUCTS:
        raise Refusal(SCHEMA_INVALID, f"unsupported update-auth product: {product!r}")
    return product


def require_valid_hex64(value: str, label: str) -> str:
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise Refusal(SCHEMA_INVALID, f"{label} must be 64 lowercase hex characters")
    return value


def policy_key(digest: str) -> str:
    require_valid_hex64(digest, "policy sha256")
    return f"solstone/update-auth/v1/policies/{digest}.cose"


def transition_key(digest: str) -> str:
    require_valid_hex64(digest, "transition sha256")
    return f"solstone/update-auth/v1/transitions/{digest}.cbor"


def offer_immutable_key(product: str, lane: str, digest: str) -> str:
    require_valid_pq_product(product)
    if lane not in VALID_LANES:
        raise Refusal(LANE_INVALID, f"invalid lane: {lane!r}")
    require_valid_hex64(digest, "offer sha256")
    return f"solstone/update-auth/v1/{product}/{lane}/offers/{digest}.cose"


def offer_pointer_key(product: str, lane: str) -> str:
    require_valid_pq_product(product)
    if lane not in VALID_LANES:
        raise Refusal(LANE_INVALID, f"invalid lane: {lane!r}")
    return f"solstone/update-auth/v1/{product}/{lane}/offer.cose"


def advisory_immutable_doc_key(digest: str) -> str:
    require_valid_hex64(digest, "advisory sha256")
    return f"security/advisories/{digest}.json"


def advisory_immutable_sig_key(digest: str) -> str:
    require_valid_hex64(digest, "advisory sha256")
    return f"security/advisories/{digest}.json.minisig"


def _is_authorized_fixture_dest(dest: Destination) -> bool:
    return (
        type(dest) is FixtureDestination
        and getattr(dest, "_build_token", None) is FIXTURE_BUILD_TOKEN
    )


def _release_tmp_parent() -> Path:
    parent = Path(os.environ.get("SOLSTONE_RELEASE_TMPDIR", "/var/tmp/solstone-release")).resolve()
    if parent == Path("/tmp") or Path("/tmp") in parent.parents:
        raise Refusal(CAPTURE_PATH_ESCAPE, "release temp storage must be disk-backed outside /tmp")
    parent.mkdir(parents=True, exist_ok=True)
    return parent


def _private_temp_dir(prefix: str) -> Path:
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=_release_tmp_parent()))
    os.chmod(path, 0o700)
    return path


def stream_sha256_and_length(path: Path) -> tuple[str, int]:
    """Compute (sha256_hex, byte_length) of a file without retaining its full bytes in memory."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def capture_regular_file_stream(
    src: Path,
    dst: Path,
    max_bytes: int,
    label: str,
    *,
    allow_hardlinks: bool = False,
) -> tuple[str, int]:
    """Stream-copy a single non-symlink regular file into private 0600 storage with double-read stability check."""
    parent = src.parent
    try:
        parent_fd = os.open(
            str(parent),
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
        )
    except FileNotFoundError as err:
        raise Refusal(CAPTURE_FILE_DISAPPEARED, f"{label} directory not found: {parent}") from err
    except OSError as err:
        raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"cannot open {label} directory {parent}: {err}") from err

    dst_created = False
    try:
        name = src.name
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            raise Refusal(CAPTURE_PATH_ESCAPE, f"illegal {label} filename: {name!r}")
        try:
            st_before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError as err:
            raise Refusal(CAPTURE_FILE_DISAPPEARED, f"{label} file not found: {src}") from err
        if stat.S_ISLNK(st_before.st_mode):
            raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"symlink refused for {label}: {src}")
        if not stat.S_ISREG(st_before.st_mode):
            raise Refusal(CAPTURE_SPECIAL_FILE, f"non-regular file refused for {label}: {src}")
        try:
            fd = os.open(
                name,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
                dir_fd=parent_fd,
            )
        except OSError as err:
            raise Refusal(CAPTURE_SPECIAL_FILE, f"cannot open {label} file {src}: {err}") from err
        try:
            st_open = os.fstat(fd)
            if not stat.S_ISREG(st_open.st_mode):
                raise Refusal(CAPTURE_SPECIAL_FILE, f"non-regular file refused for {label}: {src}")
            if not allow_hardlinks and st_open.st_nlink != 1:
                raise Refusal(CAPTURE_HARDLINK_ALIAS, f"hard-linked file refused for {label}: {src}")
            if st_open.st_ino != st_before.st_ino or st_open.st_dev != st_before.st_dev:
                raise Refusal(SOURCE_CHANGED_DURING_CAPTURE, f"{label} replaced during capture: {src}")
            if st_open.st_size > max_bytes:
                raise Refusal(
                    CAPTURE_SIZE_LIMIT_EXCEEDED,
                    f"{label} exceeds maximum size ({st_open.st_size} > {max_bytes})",
                )
            dst.parent.mkdir(parents=True, exist_ok=True)
            out_fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0), 0o600)
            dst_created = True
            h1 = hashlib.sha256()
            total = 0
            try:
                while True:
                    chunk = os.read(fd, STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes or total > st_open.st_size:
                        raise Refusal(SOURCE_CHANGED_DURING_CAPTURE, f"{label} grew during capture: {src}")
                    h1.update(chunk)
                    view = memoryview(chunk)
                    written = 0
                    while written < len(chunk):
                        n = os.write(out_fd, view[written:])
                        if n <= 0:
                            raise OSError("short write during capture")
                        written += n
            finally:
                os.close(out_fd)
            if total != st_open.st_size:
                raise Refusal(SOURCE_CHANGED_DURING_CAPTURE, f"{label} size changed during capture: {src}")
            os.lseek(fd, 0, os.SEEK_SET)
            h2 = hashlib.sha256()
            total2 = 0
            while True:
                chunk = os.read(fd, STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                total2 += len(chunk)
                if total2 > st_open.st_size:
                    raise Refusal(SOURCE_CHANGED_DURING_CAPTURE, f"{label} grew during capture re-read: {src}")
                h2.update(chunk)
            st_after = os.fstat(fd)
            if (
                st_after.st_dev != st_open.st_dev
                or st_after.st_ino != st_open.st_ino
                or st_after.st_size != st_open.st_size
                or total2 != st_open.st_size
                or h1.digest() != h2.digest()
            ):
                raise Refusal(SOURCE_CHANGED_DURING_CAPTURE, f"{label} rewritten during capture: {src}")
            return h1.hexdigest(), total
        except Exception:
            if dst_created:
                try:
                    dst.unlink()
                except OSError:
                    pass
            raise
        finally:
            os.close(fd)
    finally:
        os.close(parent_fd)


def capture_regular_file(src: Path, dst: Path, max_bytes: int, label: str, *, allow_hardlinks: bool = False) -> bytes:
    """Copy a single non-symlink regular file into private 0600 storage with double-read stability check."""
    parent = src.parent
    try:
        parent_fd = os.open(
            str(parent),
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
        )
    except FileNotFoundError as err:
        raise Refusal(CAPTURE_FILE_DISAPPEARED, f"{label} directory not found: {parent}") from err
    except OSError as err:
        raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"cannot open {label} directory {parent}: {err}") from err

    try:
        name = src.name
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            raise Refusal(CAPTURE_PATH_ESCAPE, f"illegal {label} filename: {name!r}")
        try:
            st_before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError as err:
            raise Refusal(CAPTURE_FILE_DISAPPEARED, f"{label} file not found: {src}") from err
        if stat.S_ISLNK(st_before.st_mode):
            raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"symlink refused for {label}: {src}")
        if not stat.S_ISREG(st_before.st_mode):
            raise Refusal(CAPTURE_SPECIAL_FILE, f"non-regular file refused for {label}: {src}")
        try:
            fd = os.open(
                name,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
                dir_fd=parent_fd,
            )
        except OSError as err:
            raise Refusal(CAPTURE_SPECIAL_FILE, f"cannot open {label} file {src}: {err}") from err
        try:
            st_open = os.fstat(fd)
            if not stat.S_ISREG(st_open.st_mode):
                raise Refusal(CAPTURE_SPECIAL_FILE, f"non-regular file refused for {label}: {src}")
            if not allow_hardlinks and st_open.st_nlink != 1:
                raise Refusal(CAPTURE_HARDLINK_ALIAS, f"hard-linked file refused for {label}: {src}")
            if st_open.st_ino != st_before.st_ino or st_open.st_dev != st_before.st_dev:
                raise Refusal(SOURCE_CHANGED_DURING_CAPTURE, f"{label} replaced during capture: {src}")
            if st_open.st_size > max_bytes:
                raise Refusal(
                    CAPTURE_SIZE_LIMIT_EXCEEDED,
                    f"{label} exceeds maximum size ({st_open.st_size} > {max_bytes})",
                )
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes or total > st_open.st_size:
                    raise Refusal(SOURCE_CHANGED_DURING_CAPTURE, f"{label} grew during capture: {src}")
                chunks.append(chunk)
            data = b"".join(chunks)
            if len(data) != st_open.st_size:
                raise Refusal(SOURCE_CHANGED_DURING_CAPTURE, f"{label} size changed during capture: {src}")
            h1 = hashlib.sha256(data).digest()
            os.lseek(fd, 0, os.SEEK_SET)
            h2 = hashlib.sha256()
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                h2.update(chunk)
            st_after = os.fstat(fd)
            if (
                st_after.st_dev != st_open.st_dev
                or st_after.st_ino != st_open.st_ino
                or st_after.st_size != st_open.st_size
                or h1 != h2.digest()
            ):
                raise Refusal(SOURCE_CHANGED_DURING_CAPTURE, f"{label} rewritten during capture: {src}")
        finally:
            os.close(fd)
    finally:
        os.close(parent_fd)

    dst.parent.mkdir(parents=True, exist_ok=True)
    out_fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0), 0o600)
    try:
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            written = os.write(out_fd, view[offset:])
            if written <= 0:
                raise Refusal(SOURCE_CHANGED_DURING_CAPTURE, f"interrupted snapshot write for {label}")
            offset += written
        os.fsync(out_fd)
    finally:
        os.close(out_fd)
    return data


def _write_private_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_CLOEXEC", 0), 0o600)
    try:
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            written = os.write(fd, view[offset:])
            if written <= 0:
                raise Refusal(PUBLISH_INDETERMINATE, f"failed writing temp file {path}")
            offset += written
    finally:
        os.close(fd)


def resolve_pq_root_bytes(
    pq_root_pub_path: Optional[Path],
    *,
    allow_non_production: bool,
) -> bytes:
    """Return raw 1,952-byte ML-DSA-65 root key, refusing non-production pins outside fixtures."""
    prod_bytes = require_production_pq_root_pin()
    if pq_root_pub_path is None:
        return prod_bytes
    with tempfile.TemporaryDirectory(prefix="solstone-pq-root-", dir=str(_release_tmp_parent())) as td:
        raw = capture_regular_file(
            pq_root_pub_path,
            Path(td) / "root.pub",
            UPDATE_PQ_ROOT_BYTES,
            "pq root public key",
            allow_hardlinks=True,
        )
    if len(raw) != UPDATE_PQ_ROOT_BYTES:
        raise Refusal(
            PIN_MISMATCH,
            f"pq root public key must be exactly {UPDATE_PQ_ROOT_BYTES} bytes, got {len(raw)}",
        )
    if not allow_non_production and raw != prod_bytes:
        raise Refusal(FIXTURE_KEY_REFUSED, "non-production PQ root public key refused on production destination")
    return raw


def _parse_refusal_stderr(stderr: str) -> tuple[str, str]:
    for line in stderr.splitlines():
        m = _REFUSED_RE.match(line.strip())
        if m:
            return m.group(1), m.group(2)
    return "unknown", stderr.strip()


def _run_verifier(verifier_bin: Path, args: list[str], *, label: str) -> subprocess.CompletedProcess[str]:
    if not verifier_bin.is_file() or not os.access(verifier_bin, os.X_OK):
        raise Refusal(PRODUCTION_UNAVAILABLE, f"PQ verifier binary is not executable: {verifier_bin}")
    try:
        return subprocess.run(
            [str(verifier_bin), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except OSError as err:
        raise Refusal(PRODUCTION_UNAVAILABLE, f"failed executing PQ verifier for {label}: {err}") from err
    except subprocess.TimeoutExpired as err:
        raise Refusal(PUBLISH_INDETERMINATE, f"PQ verifier timed out during {label}") from err


def run_verify(
    verifier_bin: Path,
    root_pub_path: Path,
    bundle_path: Path,
    *,
    offer_path: Optional[Path] = None,
    product: Optional[str] = None,
    lane: Optional[str] = None,
    staged_dir: Optional[Path] = None,
    now_unix: Optional[int] = None,
) -> dict[str, Any]:
    """Run `<verifier> verify` and parse its JSON stdout report."""
    cmd = ["verify", "--root-pub", str(root_pub_path), "--bundle", str(bundle_path)]
    if offer_path is not None:
        if not product or not lane:
            raise Refusal(SCHEMA_INVALID, "run_verify requires product and lane with offer_path")
        cmd.extend(["--offer", str(offer_path), "--product", product, "--lane", lane])
        if staged_dir is not None:
            cmd.extend(["--staged", str(staged_dir)])
    if now_unix is not None:
        cmd.extend(["--now", str(now_unix)])

    proc = _run_verifier(verifier_bin, cmd, label="verify")
    if proc.returncode != 0:
        code, detail = _parse_refusal_stderr(proc.stderr)
        refusal_name = RELEASE_COHERENCE if code in _COHERENCE_VERIFY_CODES else SIGNATURE_PIN_MISMATCH
        raise Refusal(refusal_name, f"PQ verify refused ({code}): {detail}")

    try:
        report = parse_json_strict(proc.stdout)
    except Refusal as err:
        raise Refusal(RELEASE_COHERENCE, f"PQ verify emitted invalid JSON: {err}") from err
    if not isinstance(report, dict) or report.get("result") != "accepted":
        raise Refusal(SIGNATURE_PIN_MISMATCH, "PQ verify did not report accepted")
    return report


def verify_bundle_components(
    verifier_bin: Path,
    root_pub_path: Path,
    trust_bytes: bytes,
    policy_path: Path,
    transition_paths: Sequence[Path],
    work_dir: Path,
    *,
    now_unix: Optional[int] = None,
) -> None:
    """Confirm policy and transitions deterministically assemble to the exact trust bundle bytes."""
    rebuilt = work_dir / "rebuilt-trust.cbor"
    if rebuilt.exists():
        rebuilt.unlink()
    cmd = ["bundle", "--policy", str(policy_path)]
    for t_path in transition_paths:
        cmd.extend(["--transition", str(t_path)])
    cmd.extend(["--out", str(rebuilt), "--root-pub", str(root_pub_path)])
    if now_unix is not None:
        cmd.extend(["--now", str(now_unix)])

    proc = _run_verifier(verifier_bin, cmd, label="bundle")
    if proc.returncode != 0:
        code, detail = _parse_refusal_stderr(proc.stderr)
        refusal_name = RELEASE_COHERENCE if code in _COHERENCE_VERIFY_CODES else SIGNATURE_PIN_MISMATCH
        raise Refusal(refusal_name, f"PQ bundle check refused ({code}): {detail}")
    if not rebuilt.is_file() or rebuilt.read_bytes() != trust_bytes:
        raise Refusal(
            RELEASE_COHERENCE,
            "trust bundle bytes do not match provided immutable policy and transitions",
        )


def run_promote_check(
    verifier_bin: Path,
    root_pub_path: Path,
    bundle_path: Path,
    product: str,
    lane: str,
    candidate_path: Path,
    current_path: Optional[Path],
    *,
    candidate_sha256: str,
    now_unix: Optional[int] = None,
) -> dict[str, Any]:
    """Run `<verifier> promote-check` and map ordering refusals to canonical refusal codes."""
    cmd = [
        "promote-check",
        "--root-pub",
        str(root_pub_path),
        "--bundle",
        str(bundle_path),
        "--product",
        product,
        "--lane",
        lane,
        "--candidate",
        str(candidate_path),
        "--current",
        str(current_path) if current_path is not None else "none",
    ]
    if now_unix is not None:
        cmd.extend(["--now", str(now_unix)])

    proc = _run_verifier(verifier_bin, cmd, label="promote-check")
    if proc.returncode != 0:
        code, detail = _parse_refusal_stderr(proc.stderr)
        if code == "promotion-backward":
            m = _SEQ_BACKWARD_RE.search(detail)
            if m and int(m.group(1)) == int(m.group(2)):
                raise Refusal(
                    RELEASE_COHERENCE,
                    f"conflicting offer bytes at sequence {m.group(1)}: {detail}",
                )
            raise Refusal(ROLLBACK_REFUSED, f"PQ offer promotion refused ({code}): {detail}")
        if code in ("head-scope", "offer-conflict", "issuance-conflict") or code in _COHERENCE_VERIFY_CODES:
            raise Refusal(RELEASE_COHERENCE, f"PQ promote-check refused ({code}): {detail}")
        raise Refusal(SIGNATURE_PIN_MISMATCH, f"PQ promote-check refused ({code}): {detail}")

    try:
        report = parse_json_strict(proc.stdout)
    except Refusal as err:
        raise Refusal(RELEASE_COHERENCE, f"PQ promote-check emitted invalid JSON: {err}") from err
    if not isinstance(report, dict) or report.get("result") not in ("promote", "noop"):
        raise Refusal(RELEASE_COHERENCE, "PQ promote-check returned unexpected result")
    if report.get("candidate_sha256") != candidate_sha256:
        raise Refusal(RELEASE_COHERENCE, "PQ promote-check candidate_sha256 mismatch")
    exp_prev = report.get("expected_previous")
    if current_path is None:
        if exp_prev is not None:
            raise Refusal(RELEASE_COHERENCE, "PQ promote-check expected null expected_previous for absent head")
    else:
        require_valid_hex64(exp_prev, "promote-check expected_previous")
    return report


def verify_advisory_pair(
    doc_bytes: bytes,
    sig_bytes: bytes,
    platform_pin: MinisignPin,
    work_dir: Path,
    *,
    now_unix: Optional[int] = None,
) -> tuple[int, str]:
    """Verify security advisory JSON and detached minisign signature with sequence trusted comment."""
    if len(doc_bytes) > MAX_ADVISORY_BYTES:
        raise Refusal(SCHEMA_INVALID, f"advisory document exceeds {MAX_ADVISORY_BYTES} bytes")
    if len(sig_bytes) > MAX_ADVISORY_SIG_BYTES:
        raise Refusal(SCHEMA_INVALID, f"advisory signature exceeds {MAX_ADVISORY_SIG_BYTES} bytes")

    doc_path = work_dir / "advisory-check.json"
    sig_path = work_dir / "advisory-check.json.minisig"
    _write_private_file(doc_path, doc_bytes)
    _write_private_file(sig_path, sig_bytes)
    verify_minisign_signature(platform_pin, doc_path, sig_path)

    doc = parse_json_strict(doc_bytes)
    if not isinstance(doc, dict) or doc.get("schema_version") != 1:
        raise Refusal(SCHEMA_INVALID, "advisory must be a schema_version 1 JSON object")
    seq = doc.get("sequence")
    if type(seq) is not int or seq < 1:
        raise Refusal(SCHEMA_INVALID, "advisory sequence must be a positive integer")
    issued_unix = doc.get("issued_unix")
    if issued_unix is not None and type(issued_unix) is not int:
        raise Refusal(SCHEMA_INVALID, "advisory issued_unix must be an integer")
    expires_unix = doc.get("expires_unix")
    if type(expires_unix) is not int:
        raise Refusal(SCHEMA_INVALID, "advisory expires_unix must be an integer")
    if issued_unix is not None and expires_unix <= issued_unix:
        raise Refusal(SCHEMA_INVALID, "advisory expires_unix must be greater than issued_unix")
    effective_now = int(time.time()) if now_unix is None else now_unix
    if effective_now >= expires_unix:
        raise Refusal(
            RELEASE_COHERENCE,
            f"advisory sequence {seq} is expired at {effective_now} (expires {expires_unix})",
        )

    try:
        sig_text = sig_bytes.decode("utf-8")
    except UnicodeDecodeError as err:
        raise Refusal(SIGNATURE_PIN_MISMATCH, "advisory signature is not UTF-8") from err
    trusted = next(
        (line[len("trusted comment: "):] for line in sig_text.splitlines() if line.startswith("trusted comment: ")),
        None,
    )
    expected_comment = f"solstone security advisory {seq}"
    if trusted != expected_comment:
        raise Refusal(
            SIGNATURE_PIN_MISMATCH,
            f"advisory trusted comment {trusted!r} does not match expected {expected_comment!r}",
        )
    return seq, sha256_hex(doc_bytes)


def _locate_journal_file(journal_dir: Path, arch: str, filename: str) -> Path:
    arch_dir = journal_dir / f"linux-{arch}"
    candidate = arch_dir / filename if arch_dir.is_dir() else journal_dir / filename
    if not candidate.is_file():
        raise Refusal(RELEASE_COHERENCE, f"missing journal target file: {filename} ({arch})")
    return candidate


def _locate_bootstrap_file(journal_dir: Path, bootstrap_file: Optional[Path], expected_name: str) -> Path:
    if bootstrap_file is not None:
        if bootstrap_file.name != expected_name:
            raise Refusal(
                RELEASE_COHERENCE,
                f"bootstrap filename mismatch: expected {expected_name}, got {bootstrap_file.name}",
            )
        if not bootstrap_file.is_file():
            raise Refusal(RELEASE_COHERENCE, f"bootstrap file not found: {bootstrap_file}")
        return bootstrap_file
    for candidate in (journal_dir / expected_name, journal_dir / "linux-x86_64" / expected_name):
        if candidate.is_file():
            return candidate
    raise Refusal(RELEASE_COHERENCE, f"bootstrap file not found: {expected_name}")


def collect_linux_tree_targets(
    manifest_obj: dict[str, Any],
    manifest_bytes: bytes,
    signature_bytes: bytes,
    journal_dir: Path,
    desktop_dir: Path,
    *,
    bootstrap_file: Optional[Path],
    installer_file: Optional[Path],
) -> tuple[list[dict[str, Any]], dict[str, Union[Path, bytes]], dict[str, tuple[Path, str, int]]]:
    """Build exact sorted target inventory, file-backed staged map, and journal native readback metadata."""
    components = manifest_obj.get("components", {})
    if "tmux" in components:
        raise Refusal(RELEASE_COHERENCE, "ML-DSA-65 offers do not accept manifests containing retired component tmux")
    if "journal" not in components or "desktop" not in components:
        raise Refusal(RELEASE_COHERENCE, "manifest must contain journal and desktop components")

    lane = manifest_obj["lane"]
    coord = catalogue_coordinate(manifest_obj)

    installer_block = manifest_obj.get("installer")
    if installer_block is None or installer_file is None:
        raise Refusal(RELEASE_COHERENCE, "ML-DSA-65 handoff and publish require the named installer copy")
    installer_sha, installer_len = stream_sha256_and_length(installer_file)
    if installer_file.name != installer_block["filename"] or installer_sha != installer_block["sha256"]:
        raise Refusal(RELEASE_COHERENCE, "installer copy bytes do not match manifest installer block")

    j_comp = components["journal"]
    j_ver = j_comp["version"]
    expected_boot_name = f"solstone-journal-{j_ver}-install.sh"
    boot_path = _locate_bootstrap_file(journal_dir, bootstrap_file, expected_boot_name)
    boot_sha, boot_len = stream_sha256_and_length(boot_path)
    boot_prov = j_comp.get("provenance", {}).get("bootstrap", {})
    expected_boot_url = f"https://updates.solstone.app/solstone-journal/{lane}/{j_ver}/{expected_boot_name}"
    if boot_prov.get("url") != expected_boot_url:
        raise Refusal(RELEASE_COHERENCE, f"bootstrap url mismatch: {boot_prov.get('url')} vs {expected_boot_url}")
    if boot_prov.get("sha256") and boot_sha != boot_prov["sha256"]:
        raise Refusal(RELEASE_COHERENCE, "bootstrap bytes do not match manifest provenance sha256")

    staged: dict[str, Union[Path, bytes]] = {}
    journal_native_readback: dict[str, tuple[Path, str, int]] = {}
    entries: list[dict[str, Any]] = []

    def add_target(
        rel_path: str,
        kind: str,
        arch: str,
        source: Union[Path, bytes],
        *,
        digest: Optional[str] = None,
        length: Optional[int] = None,
        native_receipt: Optional[dict[str, str]] = None,
    ) -> tuple[str, int]:
        classify_destination_key(rel_path)
        if rel_path in staged:
            raise Refusal(RELEASE_COHERENCE, f"duplicate offer target path: {rel_path}")
        if digest is None or length is None:
            if isinstance(source, Path):
                digest, length = stream_sha256_and_length(source)
            else:
                digest, length = sha256_hex(source), len(source)
        staged[rel_path] = source
        item: dict[str, Any] = {
            "path": rel_path,
            "kind": kind,
            "arch": arch,
            "length": length,
            "sha256": digest,
        }
        if native_receipt is not None:
            item["native"] = native_receipt
        entries.append(item)
        return digest, length

    plat_path = f"solstone/{lane}/{coord}/platform.json"
    plat_sig_path = f"solstone/{lane}/{coord}/platform.json.minisig"
    add_target(
        plat_path,
        "catalogue",
        "any",
        manifest_bytes,
        native_receipt={"scheme": "minisign", "signature": plat_sig_path, "key": "platform"},
    )
    add_target(plat_sig_path, "signature", "any", signature_bytes)
    add_target(
        f"solstone/{lane}/{coord}/{installer_block['filename']}",
        "installer",
        "any",
        installer_file,
        digest=installer_sha,
        length=installer_len,
    )
    add_target(
        f"solstone-journal/{lane}/{j_ver}/{expected_boot_name}",
        "bootstrap",
        "any",
        boot_path,
        digest=boot_sha,
        length=boot_len,
    )

    for arch in sorted(j_comp["arches"].keys()):
        variants = j_comp["arches"][arch]
        sidecars = (
            (f"solstone-journal-{j_ver}-linux-{arch}.manifest.json", "manifest"),
            (f"solstone-journal-{j_ver}-linux-{arch}.manifest.json.minisig", "signature"),
            (f"solstone-journal-{j_ver}-linux-{arch}.release", "release"),
            (f"solstone-journal-{j_ver}-linux-{arch}.sha256", "checksum"),
        )
        for fname, kind in sidecars:
            fpath = _locate_journal_file(journal_dir, arch, fname)
            fsha, flen = stream_sha256_and_length(fpath)
            add_target(f"solstone/{lane}/{coord}/{fname}", kind, arch, fpath, digest=fsha, length=flen)
            native_key = f"solstone-journal/{lane}/{j_ver}/{fname}"
            add_target(native_key, kind, arch, fpath, digest=fsha, length=flen)
            journal_native_readback[native_key] = (fpath, fsha, flen)

        for var_name in sorted(variants.keys()):
            vdata = variants[var_name]
            fname = vdata["filename"]
            fpath = _locate_journal_file(journal_dir, arch, fname)
            fsha, flen = stream_sha256_and_length(fpath)
            if fsha != vdata["sha256"] or flen != vdata["bytes"]:
                raise Refusal(RELEASE_COHERENCE, f"journal {arch}/{var_name} bytes differ from manifest")
            kind = "archive" if var_name == "tree" else "package"
            add_target(f"solstone/{lane}/{coord}/{fname}", kind, arch, fpath, digest=fsha, length=flen)
            if var_name == "tree":
                native_key = f"solstone-journal/{lane}/{j_ver}/{fname}"
                add_target(native_key, "archive", arch, fpath, digest=fsha, length=flen)
                journal_native_readback[native_key] = (fpath, fsha, flen)

    d_comp = components["desktop"]
    d_ver = d_comp["version"]
    for arch in sorted(d_comp["arches"].keys()):
        variants = d_comp["arches"][arch]
        d_manifest = f"solstone-linux-{d_ver}-{get_target_mapping(arch).native_target}.rust-release-manifest.json"
        for fname, kind in ((d_manifest, "manifest"), (f"{d_manifest}.minisig", "signature")):
            fpath = desktop_dir / fname
            if not fpath.is_file():
                raise Refusal(RELEASE_COHERENCE, f"missing desktop target file: {fname}")
            add_target(f"solstone/{lane}/{coord}/{fname}", kind, arch, fpath)
        for var_name in sorted(variants.keys()):
            vdata = variants[var_name]
            fname = vdata["filename"]
            fpath = desktop_dir / fname
            if not fpath.is_file():
                raise Refusal(RELEASE_COHERENCE, f"missing desktop target file: {fname}")
            fsha, flen = stream_sha256_and_length(fpath)
            if fsha != vdata["sha256"] or flen != vdata["bytes"]:
                raise Refusal(RELEASE_COHERENCE, f"desktop {arch}/{var_name} bytes differ from manifest")
            kind = "archive" if var_name == "tree" else "package"
            add_target(f"solstone/{lane}/{coord}/{fname}", kind, arch, fpath, digest=fsha, length=flen)

    entries.sort(key=lambda item: item["path"])
    return entries, staged, journal_native_readback


def populate_staged_tree(staged_root: Path, files: dict[str, Union[Path, bytes]]) -> None:
    """Materialize origin-relative files under staged_root without following symlinks or buffering large assets."""
    staged_root.mkdir(parents=True, exist_ok=True)
    os.chmod(staged_root, 0o700)
    for rel_path, source in sorted(files.items()):
        classify_destination_key(rel_path)
        target = staged_root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, Path):
            capture_regular_file_stream(
                source,
                target,
                MAX_STAGED_TARGET_BYTES,
                f"staged target {rel_path}",
                allow_hardlinks=True,
            )
        else:
            _write_private_file(target, source)


def build_pq_handoff(
    *,
    manifest_path: Path,
    signature_path: Path,
    journal_dir: Path,
    desktop_dir: Path,
    installer_file: Path,
    handoff_out: Path,
    staged_out: Path,
    bootstrap_file: Optional[Path] = None,
    advisory_path: Optional[Path] = None,
    advisory_sig_path: Optional[Path] = None,
    product: str = PQ_PRODUCT_LINUX_TREE,
    platform_pin: Optional[MinisignPin] = None,
    now_unix: Optional[int] = None,
) -> dict[str, Any]:
    """Generate a solpbc-update-handoff/1 document and local staged directory with zero network calls."""
    require_valid_pq_product(product)
    if (advisory_path is None) != (advisory_sig_path is None):
        raise Refusal(SCHEMA_INVALID, "advisory_path and advisory_sig_path must be supplied together")

    if staged_out.is_symlink():
        raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"staged_out must not be a symlink: {staged_out}")
    if staged_out.exists() and any(staged_out.iterdir()):
        raise Refusal(RELEASE_COHERENCE, f"staged_out directory must be empty: {staged_out}")

    work_dir = _private_temp_dir("solstone-handoff-")
    try:
        cap_manifest = work_dir / "platform.json"
        cap_sig = work_dir / "platform.json.minisig"
        manifest_bytes = capture_regular_file(
            manifest_path, cap_manifest, 4 * 1024 * 1024, "platform manifest", allow_hardlinks=True
        )
        signature_bytes = capture_regular_file(
            signature_path, cap_sig, 64 * 1024, "platform signature", allow_hardlinks=True
        )
        manifest_obj = load_platform_manifest_bytes(manifest_bytes, canonical_refusal=RELEASE_COHERENCE)
        lane = manifest_obj["lane"]
        coord = catalogue_coordinate(manifest_obj)

        selected_pin = platform_pin if platform_pin is not None else require_production_platform_pin()
        if manifest_obj["platform_key_id"] != selected_pin.key_id:
            raise Refusal(
                SIGNATURE_PIN_MISMATCH,
                f"manifest platform_key_id '{manifest_obj['platform_key_id']}' does not match pin '{selected_pin.key_id}'",
            )
        verify_minisign_signature(selected_pin, cap_manifest, cap_sig)

        if product == PQ_PRODUCT_LINUX_TREE and lane == "release" and advisory_path is None:
            raise Refusal(SCHEMA_INVALID, "release lane handoff requires signed security advisory")

        kind, triple, rev = parse_catalogue_coordinate(coord)
        revision = 0 if kind == "bare" else int(rev)

        entries, staged_files, _ = collect_linux_tree_targets(
            manifest_obj,
            manifest_bytes,
            signature_bytes,
            journal_dir,
            desktop_dir,
            bootstrap_file=bootstrap_file,
            installer_file=installer_file,
        )

        advisory_entry: Optional[dict[str, Any]] = None
        if advisory_path is not None and advisory_sig_path is not None:
            adv_bytes = capture_regular_file(
                advisory_path, work_dir / "advisory.json", MAX_ADVISORY_BYTES, "advisory", allow_hardlinks=True
            )
            adv_sig_bytes = capture_regular_file(
                advisory_sig_path,
                work_dir / "advisory.json.minisig",
                MAX_ADVISORY_SIG_BYTES,
                "advisory signature",
                allow_hardlinks=True,
            )
            _, adv_sha = verify_advisory_pair(adv_bytes, adv_sig_bytes, selected_pin, work_dir, now_unix=now_unix)
            adv_rel = advisory_immutable_doc_key(adv_sha)
            staged_files[adv_rel] = adv_bytes
            staged_files[advisory_immutable_sig_key(adv_sha)] = adv_sig_bytes
            advisory_entry = {
                "path": adv_rel,
                "length": len(adv_bytes),
                "sha256": adv_sha,
            }

        handoff: dict[str, Any] = {
            "schema": HANDOFF_SCHEMA,
            "product": product,
            "lane": lane,
            "release": {
                "coordinate": coord,
                "version": [triple[0], triple[1], triple[2]],
                "revision": revision,
            },
            "targets": entries,
        }
        if advisory_entry is not None:
            handoff["advisory"] = advisory_entry

        populate_staged_tree(staged_out, staged_files)
        handoff_out.parent.mkdir(parents=True, exist_ok=True)
        handoff_text = json.dumps(handoff, indent=2, sort_keys=False) + "\n"
        tmp_out = handoff_out.with_name(f".{handoff_out.name}.tmp-{os.getpid()}")
        tmp_out.write_text(handoff_text, encoding="utf-8")
        os.replace(tmp_out, handoff_out)
        return handoff
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def verify_pointer_metadata(
    key: str,
    actual_ct: Optional[str],
    actual_cc: Optional[str],
    expected_ct: str,
    expected_cc: str,
) -> None:
    if actual_ct != expected_ct:
        raise Refusal(RELEASE_COHERENCE, f"content-type mismatch on {key}: {actual_ct} vs {expected_ct}")
    if actual_cc != expected_cc:
        raise Refusal(RELEASE_COHERENCE, f"cache-control mismatch on {key}: {actual_cc} vs {expected_cc}")


def verify_object_exact(
    dest: Destination,
    key: str,
    expected_body: bytes,
    expected_ct: str,
    expected_cc: str,
) -> None:
    get_witness().record("dest_key_verify", key)
    res = dest.get(key)
    if not res.is_ok() or res.body is None:
        raise Refusal(PUBLISH_INDETERMINATE, f"authoritative re-read failed for {key}")
    if res.body != expected_body:
        raise Refusal(SAME_VERSION_DIFFERENT_BYTES, f"re-read bytes mismatch on {key}")
    verify_pointer_metadata(key, res.content_type, res.cache_control, expected_ct, expected_cc)


def verify_existing_immutable_digest(
    dest: Destination,
    key: str,
    expected_sha256: str,
    expected_length: int,
) -> None:
    """Authoritatively read back an externally owned immutable object, streaming when supported."""
    get_witness().record("dest_key_verify", key)
    stream_fn = getattr(dest, "get_immutable_digest", None)
    if callable(stream_fn):
        status, actual_sha, actual_len, _etag, _ct, _cc = stream_fn(key)
        if status != ResultStatus.OK or actual_sha is None or actual_len is None:
            raise Refusal(PUBLISH_INDETERMINATE, f"authoritative re-read failed for immutable target {key}")
        if actual_len != expected_length or actual_sha != expected_sha256:
            raise Refusal(SAME_VERSION_DIFFERENT_BYTES, f"destination bytes mismatch for immutable target {key}")
        return
    res = dest.get(key)
    if not res.is_ok() or res.body is None:
        raise Refusal(PUBLISH_INDETERMINATE, f"authoritative re-read failed for immutable target {key}")
    if len(res.body) != expected_length or sha256_hex(res.body) != expected_sha256:
        raise Refusal(SAME_VERSION_DIFFERENT_BYTES, f"destination bytes mismatch for immutable target {key}")


def verify_existing_immutable_bytes(dest: Destination, key: str, expected_body: bytes) -> None:
    """Authoritatively read back an externally owned immutable object and assert exact bytes."""
    verify_existing_immutable_digest(dest, key, sha256_hex(expected_body), len(expected_body))


def claim_immutable_object(
    dest: Destination,
    key: str,
    body: bytes,
    content_type: str,
    cache_control: str,
) -> None:
    """Reuse an identical immutable object or claim an absent key via If-None-Match: *."""
    get_witness().record("dest_key_select", key)
    existing = dest.get(key)
    if existing.is_ok():
        if existing.body is None:
            raise Refusal(PUBLISH_INDETERMINATE, f"existing object has no readable body on {key}")
        if existing.body != body:
            raise Refusal(
                SAME_VERSION_DIFFERENT_BYTES,
                f"destination already contains different bytes for immutable key {key}",
            )
        if (existing.content_type and existing.content_type != content_type) or (
            existing.cache_control and existing.cache_control != cache_control
        ):
            raise Refusal(
                RELEASE_COHERENCE,
                f"metadata mismatch on existing object {key}: "
                f"content-type ({existing.content_type} vs {content_type}), "
                f"cache-control ({existing.cache_control} vs {cache_control})",
            )
        return
    if not existing.is_absent():
        raise Refusal(PUBLISH_INDETERMINATE, f"preflight read failed on immutable object {key}: {existing.status}")

    put_res = dest.put_if_absent(
        key=key,
        body=body,
        content_type=content_type,
        cache_control=cache_control,
    )
    if put_res.status == ResultStatus.OK:
        return
    if put_res.is_precondition_failed():
        get_res = dest.get(key)
        if not get_res.is_ok() or get_res.body is None:
            raise Refusal(PUBLISH_INDETERMINATE, f"re-read failed after 412 on {key}")
        if get_res.body != body:
            raise Refusal(
                SAME_VERSION_DIFFERENT_BYTES,
                f"destination already contains different bytes for immutable key {key}",
            )
        if (get_res.content_type and get_res.content_type != content_type) or (
            get_res.cache_control and get_res.cache_control != cache_control
        ):
            raise Refusal(
                RELEASE_COHERENCE,
                f"metadata mismatch on existing object {key}: "
                f"content-type ({get_res.content_type} vs {content_type}), "
                f"cache-control ({get_res.cache_control} vs {cache_control})",
            )
        return
    raise Refusal(PUBLISH_INDETERMINATE, f"failed to claim immutable object {key}: {put_res.status}")


def _cas_promote_pointer(
    dest: Destination,
    key: str,
    candidate_bytes: bytes,
    content_type: str,
    cache_control: str,
    *,
    expected_previous_sha256: Optional[str],
    expect_absent: bool,
    label: str,
    order_check=None,
) -> bool:
    """Read current pointer, match body digest to expected_previous, and CAS using that exact read's ETag."""
    cur = dest.get(key)
    if cur.is_ok():
        if cur.body is None:
            raise Refusal(PUBLISH_INDETERMINATE, f"{label} readable body missing at {key}")
        if cur.body == candidate_bytes:
            verify_pointer_metadata(key, cur.content_type, cur.cache_control, content_type, cache_control)
            return False
        cur_sha = sha256_hex(cur.body)
        if order_check is not None:
            order_check(cur.body)
        if expect_absent:
            raise Refusal(RELEASE_COHERENCE, f"{label} expected absent at {key}, found {cur_sha}")
        if expected_previous_sha256 is not None and cur_sha != expected_previous_sha256:
            raise Refusal(
                RELEASE_COHERENCE,
                f"{label} digest mismatch at {key}: expected previous {expected_previous_sha256}, read {cur_sha}",
            )
        if not cur.etag:
            raise Refusal(PUBLISH_INDETERMINATE, f"{label} missing ETag on {key}")
        cas_etag = cur.etag
    elif cur.is_absent():
        if expected_previous_sha256 is not None:
            raise Refusal(
                RELEASE_COHERENCE,
                f"{label} expected previous {expected_previous_sha256} at {key}, but object is absent",
            )
        cas_etag = ""
    else:
        raise Refusal(PUBLISH_INDETERMINATE, f"failed reading {key}: {cur.status}")

    res = dest.compare_and_swap(
        key=key,
        body=candidate_bytes,
        expected_etag=cas_etag,
        content_type=content_type,
        cache_control=cache_control,
    )
    if res.is_ok():
        verify_object_exact(dest, key, candidate_bytes, content_type, cache_control)
        return True

    after = dest.get(key)
    if after.is_ok() and after.body == candidate_bytes:
        verify_pointer_metadata(key, after.content_type, after.cache_control, content_type, cache_control)
        return False
    if res.is_precondition_failed():
        if after.is_ok() and after.body is not None and order_check is not None:
            order_check(after.body)
        raise Refusal(RELEASE_COHERENCE, f"CAS precondition failed promoting {label} at {key}")
    raise Refusal(PUBLISH_INDETERMINATE, f"CAS outcome indeterminate promoting {label} at {key}: {res.status}")


def promote_advisory_pointers(
    dest: Destination,
    doc_bytes: bytes,
    sig_bytes: bytes,
    candidate_sequence: int,
    *,
    expected_prev_doc_sha256: Optional[str] = None,
    expected_prev_sig_sha256: Optional[str] = None,
    expect_absent: bool = False,
) -> bool:
    """CAS-promote security/advisory.json strictly before security/advisory.json.minisig."""
    def check_adv_order(existing_body: bytes) -> None:
        try:
            existing_doc = parse_json_strict(existing_body)
        except Refusal:
            return
        if isinstance(existing_doc, dict) and type(existing_doc.get("sequence")) is int:
            existing_seq = existing_doc["sequence"]
            if candidate_sequence < existing_seq:
                raise Refusal(
                    ROLLBACK_REFUSED,
                    f"candidate advisory sequence {candidate_sequence} is lower than current {existing_seq}",
                )
            if candidate_sequence == existing_seq:
                raise Refusal(
                    RELEASE_COHERENCE,
                    f"conflicting advisory bytes at sequence {candidate_sequence}",
                )

    doc_promoted = _cas_promote_pointer(
        dest,
        ADVISORY_DOC_KEY,
        doc_bytes,
        CT_JSON,
        POINTER_CACHE_CONTROL,
        expected_previous_sha256=expected_prev_doc_sha256,
        expect_absent=expect_absent,
        label="advisory document",
        order_check=check_adv_order,
    )
    sig_promoted = _cas_promote_pointer(
        dest,
        ADVISORY_SIG_KEY,
        sig_bytes,
        CT_ADVISORY_SIG,
        POINTER_CACHE_CONTROL,
        expected_previous_sha256=expected_prev_sig_sha256,
        expect_absent=expect_absent,
        label="advisory signature",
    )
    return doc_promoted or sig_promoted


def _cbor_read_head(buf: bytes, pos: int) -> tuple[int, int, int]:
    """Read one definite-length CBOR head (major, arg, next_pos) for untrusted timestamp hint only."""
    if pos >= len(buf):
        raise ValueError("eof")
    ib = buf[pos]
    major = ib >> 5
    ai = ib & 0x1F
    pos += 1
    if ai < 24:
        return major, ai, pos
    widths = {24: 1, 25: 2, 26: 4, 27: 8}
    w = widths.get(ai)
    if w is None or pos + w > len(buf):
        raise ValueError("unsupported ai")
    return major, int.from_bytes(buf[pos : pos + w], "big"), pos + w


def _cbor_skip(buf: bytes, pos: int, depth: int = 0) -> int:
    """Skip one definite-length CBOR item up to depth 8 (untrusted hint helper)."""
    if depth > 8:
        raise ValueError("depth")
    major, arg, pos = _cbor_read_head(buf, pos)
    if major in (0, 1, 7):
        return pos
    if major in (2, 3):
        if pos + arg > len(buf):
            raise ValueError("eof")
        return pos + arg
    if major == 4:
        for _ in range(min(arg, 4096)):
            pos = _cbor_skip(buf, pos, depth + 1)
        if arg > 4096:
            raise ValueError("items")
        return pos
    if major == 5:
        for _ in range(min(arg, 4096)):
            pos = _cbor_skip(buf, pos, depth + 1)
            pos = _cbor_skip(buf, pos, depth + 1)
        if arg > 4096:
            raise ValueError("items")
        return pos
    if major == 6:
        return _cbor_skip(buf, pos, depth + 1)
    raise ValueError("major")


def _extract_untrusted_policy_issued_hint(bundle_bytes: bytes) -> Optional[int]:
    """Extract an untrusted `issued` Unix-seconds hint from an expired trust bundle.

    This value grants ZERO authority: the caller passes it only as `--now` to the
    external verifier binary, which cryptographically verifies every transition,
    COSE signature, deterministic CBOR encoding, and validity cap against the pinned root.
    """
    if len(bundle_bytes) > MAX_TRUST_BUNDLE_BYTES:
        return None
    if bundle_bytes.startswith(b"{"):
        try:
            obj = json.loads(bundle_bytes.decode("utf-8"))
            pol_raw = obj.get("policy") if isinstance(obj, dict) else None
            pol = json.loads(pol_raw) if isinstance(pol_raw, str) else pol_raw
            if isinstance(pol, dict):
                issued = pol.get("issued")
                if type(issued) is int and issued >= 0:
                    return issued
                expires = pol.get("expires")
                if type(expires) is int and expires >= 1:
                    return expires - 1
        except Exception:
            return None
        return None
    try:
        major, count, pos = _cbor_read_head(bundle_bytes, 0)
        if major != 5 or count > 16:
            return None
        policy_cose: Optional[bytes] = None
        for _ in range(count):
            km, kl, pos = _cbor_read_head(bundle_bytes, pos)
            if km != 3 or pos + kl > len(bundle_bytes):
                return None
            key = bundle_bytes[pos : pos + kl].decode("utf-8")
            pos += kl
            if key == "policy":
                vm, vl, pos = _cbor_read_head(bundle_bytes, pos)
                if vm != 2 or pos + vl > len(bundle_bytes):
                    return None
                policy_cose = bundle_bytes[pos : pos + vl]
                break
            pos = _cbor_skip(bundle_bytes, pos)
        if policy_cose is None:
            return None
        tm, tag, ppos = _cbor_read_head(policy_cose, 0)
        if tm != 6 or tag != 18:
            return None
        am, alen, ppos = _cbor_read_head(policy_cose, ppos)
        if am != 4 or alen != 4:
            return None
        ppos = _cbor_skip(policy_cose, ppos)  # protected bstr
        ppos = _cbor_skip(policy_cose, ppos)  # unprotected map
        pm, plen, ppos = _cbor_read_head(policy_cose, ppos)
        if pm != 2 or ppos + plen > len(policy_cose):
            return None
        payload = policy_cose[ppos : ppos + plen]
        mm, mlen, mpos = _cbor_read_head(payload, 0)
        if mm != 5 or mlen > 32:
            return None
        for _ in range(mlen):
            km, kl, mpos = _cbor_read_head(payload, mpos)
            if km != 3 or mpos + kl > len(payload):
                return None
            key = payload[mpos : mpos + kl].decode("utf-8")
            mpos += kl
            if key == "issued":
                im, iv, _ = _cbor_read_head(payload, mpos)
                if im == 0:
                    return iv
                return None
            mpos = _cbor_skip(payload, mpos)
    except Exception:
        return None
    return None


def authenticate_existing_trust_bundle(
    verifier_bin: Path,
    root_pub_path: Path,
    existing_body: bytes,
    work_dir: Path,
    *,
    now_unix: Optional[int] = None,
    label: str = "existing trust bundle",
) -> tuple[int, int]:
    """Authenticate an existing published trust.cbor and return (root_generation, policy_generation).

    Allows legitimately expired historical bundles so renewal past expiry succeeds,
    by re-authenticating cryptographically at the bundle's `issued` timestamp after
    confirming `policy-expired` and verifying `policy_expires <= effective_now`.
    Refuses malformed, unsigned, wrong-root, or otherwise unverifiable bundles.
    """
    if not existing_body or len(existing_body) > MAX_TRUST_BUNDLE_BYTES:
        raise Refusal(RELEASE_COHERENCE, f"{label} size out of bounds ({len(existing_body)} bytes)")
    effective_now = int(time.time()) if now_unix is None else now_unix
    cur_bundle = work_dir / f"existing-trust-{sha256_hex(existing_body)[:12]}.cbor"
    if cur_bundle.exists():
        cur_bundle.unlink()
    _write_private_file(cur_bundle, existing_body)
    cmd = ["verify", "--root-pub", str(root_pub_path), "--bundle", str(cur_bundle), "--now", str(effective_now)]
    proc = _run_verifier(verifier_bin, cmd, label=f"verify {label}")
    was_expired = False
    if proc.returncode != 0:
        code, detail = _parse_refusal_stderr(proc.stderr)
        if code != "policy-expired":
            raise Refusal(
                RELEASE_COHERENCE,
                f"{label} could not be authenticated ({code or 'verify-error'}): {detail}",
            )
        hint = _extract_untrusted_policy_issued_hint(existing_body)
        if hint is None or hint > effective_now:
            raise Refusal(
                RELEASE_COHERENCE,
                f"{label} expired and historical issued timestamp could not be determined",
            )
        hist_cmd = ["verify", "--root-pub", str(root_pub_path), "--bundle", str(cur_bundle), "--now", str(hint)]
        proc = _run_verifier(verifier_bin, hist_cmd, label=f"verify expired {label}")
        if proc.returncode != 0:
            hcode, hdetail = _parse_refusal_stderr(proc.stderr)
            raise Refusal(
                RELEASE_COHERENCE,
                f"{label} failed historical authentication ({hcode or 'verify-error'}): {hdetail}",
            )
        was_expired = True

    try:
        cur_report = parse_json_strict(proc.stdout)
    except Refusal as err:
        raise Refusal(RELEASE_COHERENCE, f"{label} verifier emitted invalid JSON: {err}") from err
    if not isinstance(cur_report, dict) or cur_report.get("result") != "accepted":
        raise Refusal(RELEASE_COHERENCE, f"{label} verifier report invalid")
    cur_root_gen = cur_report.get("root_generation")
    cur_pol_gen = cur_report.get("policy_generation")
    cur_pol_exp = cur_report.get("policy_expires")
    if type(cur_root_gen) is not int or cur_root_gen < 1 or type(cur_pol_gen) is not int or cur_pol_gen < 1:
        raise Refusal(RELEASE_COHERENCE, f"{label} verifier report missing valid root/policy generation")
    if was_expired and (type(cur_pol_exp) is not int or cur_pol_exp > effective_now):
        raise Refusal(RELEASE_COHERENCE, f"{label} historical expiry check inconsistent with current time")
    return cur_root_gen, cur_pol_gen


def enforce_trust_bundle_advance(
    verifier_bin: Path,
    root_pub_path: Path,
    existing_body: bytes,
    candidate_root_generation: int,
    candidate_policy_generation: int,
    work_dir: Path,
    *,
    now_unix: Optional[int] = None,
    label: str = "existing trust bundle",
) -> None:
    """Verify existing published trust.cbor and enforce non-decreasing root and strictly advancing policy generation."""
    cur_root_gen, cur_pol_gen = authenticate_existing_trust_bundle(
        verifier_bin,
        root_pub_path,
        existing_body,
        work_dir,
        now_unix=now_unix,
        label=label,
    )
    if candidate_root_generation < cur_root_gen:
        raise Refusal(
            ROLLBACK_REFUSED,
            f"candidate root_generation {candidate_root_generation} is lower than current {cur_root_gen}",
        )
    if candidate_policy_generation < cur_pol_gen:
        raise Refusal(
            ROLLBACK_REFUSED,
            f"candidate policy_generation {candidate_policy_generation} is lower than current {cur_pol_gen}",
        )
    if candidate_policy_generation == cur_pol_gen:
        raise Refusal(
            RELEASE_COHERENCE,
            f"conflicting trust bundle bytes at policy_generation {candidate_policy_generation}",
        )


def promote_trust_bundle_pointer(
    dest: Destination,
    verifier_bin: Path,
    root_pub_path: Path,
    trust_bytes: bytes,
    candidate_policy_generation: int,
    work_dir: Path,
    *,
    candidate_root_generation: int = 1,
    expected_prev_trust_sha256: Optional[str] = None,
    expect_absent: bool = False,
    now_unix: Optional[int] = None,
) -> bool:
    """CAS-promote solstone/update-auth/v1/trust.cbor when changed, enforcing authenticated generation advance."""
    def check_trust_order(existing_body: bytes) -> None:
        enforce_trust_bundle_advance(
            verifier_bin,
            root_pub_path,
            existing_body,
            candidate_root_generation,
            candidate_policy_generation,
            work_dir,
            now_unix=now_unix,
            label="existing trust bundle",
        )

    return _cas_promote_pointer(
        dest,
        TRUST_KEY,
        trust_bytes,
        CT_CBOR,
        POINTER_CACHE_CONTROL,
        expected_previous_sha256=expected_prev_trust_sha256,
        expect_absent=expect_absent,
        label="trust bundle",
        order_check=check_trust_order,
    )


def promote_offer_pointer(
    dest: Destination,
    verifier_bin: Path,
    root_pub_path: Path,
    bundle_path: Path,
    product: str,
    lane: str,
    offer_path: Path,
    offer_bytes: bytes,
    work_dir: Path,
    *,
    expected_prev_offer_sha256: Optional[str] = None,
    expect_absent: bool = False,
    now_unix: Optional[int] = None,
) -> bool:
    """CAS-promote active offer.cose via promote-check digest match and exact-read ETag If-Match."""
    key = offer_pointer_key(product, lane)
    cand_sha = sha256_hex(offer_bytes)
    cur = dest.get(key)
    if cur.is_ok():
        if cur.body is None:
            raise Refusal(PUBLISH_INDETERMINATE, f"offer pointer readable body missing at {key}")
        cur_file = work_dir / "current-offer.cose"
        _write_private_file(cur_file, cur.body)
        cur_sha = sha256_hex(cur.body)
        pc = run_promote_check(
            verifier_bin,
            root_pub_path,
            bundle_path,
            product,
            lane,
            offer_path,
            cur_file,
            candidate_sha256=cand_sha,
            now_unix=now_unix,
        )
        if pc["expected_previous"] != cur_sha:
            raise Refusal(
                RELEASE_COHERENCE,
                f"promote-check expected_previous {pc['expected_previous']} disagrees with read digest {cur_sha}",
            )
        if pc["result"] == "noop":
            if cur.body != offer_bytes:
                raise Refusal(RELEASE_COHERENCE, "promote-check reported noop on differing offer bytes")
            verify_pointer_metadata(key, cur.content_type, cur.cache_control, CT_COSE, POINTER_CACHE_CONTROL)
            return False
        if expect_absent:
            raise Refusal(RELEASE_COHERENCE, f"offer pointer expected absent at {key}, found {cur_sha}")
        if expected_prev_offer_sha256 is not None and cur_sha != expected_prev_offer_sha256:
            raise Refusal(
                RELEASE_COHERENCE,
                f"offer pointer moved: expected previous {expected_prev_offer_sha256}, read {cur_sha}",
            )
        if not cur.etag:
            raise Refusal(PUBLISH_INDETERMINATE, f"offer pointer missing ETag at {key}")
        cas_etag = cur.etag
    elif cur.is_absent():
        if expected_prev_offer_sha256 is not None:
            raise Refusal(
                RELEASE_COHERENCE,
                f"offer pointer expected previous {expected_prev_offer_sha256} at {key}, but object is absent",
            )
        pc = run_promote_check(
            verifier_bin,
            root_pub_path,
            bundle_path,
            product,
            lane,
            offer_path,
            None,
            candidate_sha256=cand_sha,
            now_unix=now_unix,
        )
        if pc["result"] != "promote" or pc["expected_previous"] is not None:
            raise Refusal(RELEASE_COHERENCE, "unexpected promote-check result for absent offer pointer")
        cas_etag = ""
    else:
        raise Refusal(PUBLISH_INDETERMINATE, f"failed reading {key}: {cur.status}")

    cas_res = dest.compare_and_swap(
        key=key,
        body=offer_bytes,
        expected_etag=cas_etag,
        content_type=CT_COSE,
        cache_control=POINTER_CACHE_CONTROL,
    )
    if cas_res.is_ok():
        verify_object_exact(dest, key, offer_bytes, CT_COSE, POINTER_CACHE_CONTROL)
        return True

    after = dest.get(key)
    if after.is_ok() and after.body == offer_bytes:
        verify_pointer_metadata(key, after.content_type, after.cache_control, CT_COSE, POINTER_CACHE_CONTROL)
        return False
    if cas_res.is_precondition_failed():
        if after.is_ok() and after.body is not None:
            after_file = work_dir / "after-offer.cose"
            _write_private_file(after_file, after.body)
            run_promote_check(
                verifier_bin,
                root_pub_path,
                bundle_path,
                product,
                lane,
                offer_path,
                after_file,
                candidate_sha256=cand_sha,
                now_unix=now_unix,
            )
        raise Refusal(RELEASE_COHERENCE, f"CAS precondition failed promoting offer pointer at {key}")
    raise Refusal(PUBLISH_INDETERMINATE, f"CAS outcome indeterminate promoting offer pointer at {key}: {cas_res.status}")


@dataclass(frozen=True)
class CapturedPQInputs:
    product: str
    verifier_bin: Path
    root_pub_path: Path
    trust_path: Path
    trust_bytes: bytes
    trust_sha256: str
    offer_path: Path
    offer_bytes: bytes
    offer_sha256: str
    policy_path: Optional[Path]
    policy_bytes: Optional[bytes]
    policy_sha256: Optional[str]
    transitions: tuple[tuple[Path, bytes, str], ...]
    advisory_bytes: Optional[bytes]
    advisory_sig_bytes: Optional[bytes]
    expected_prev_offer_sha256: Optional[str]
    expect_offer_absent: bool
    expected_prev_trust_sha256: Optional[str]
    expect_trust_absent: bool
    expected_prev_advisory_sha256: Optional[str]
    expected_prev_advisory_sig_sha256: Optional[str]
    expect_advisory_absent: bool
    now_unix: Optional[int]


@dataclass(frozen=True)
class VerifiedPQRelease:
    inputs: CapturedPQInputs
    root_generation: int
    policy_generation: int
    offer_sequence: int
    offer_coordinate: str
    advisory_sequence: Optional[int]
    advisory_sha256: Optional[str]
    immutable_claims: dict[str, tuple[bytes, str, str]]
    journal_native_readback: dict[str, tuple[Path, str, int]]


def capture_pq_inputs(
    pq_dir: Path,
    *,
    verifier_bin: Path,
    trust_path: Path,
    offer_path: Path,
    product: str = PQ_PRODUCT_LINUX_TREE,
    policy_path: Optional[Path] = None,
    transition_paths: Optional[Sequence[Path]] = None,
    advisory_path: Optional[Path] = None,
    advisory_sig_path: Optional[Path] = None,
    root_pub_path: Optional[Path] = None,
    expected_prev_offer_sha256: Optional[str] = None,
    expect_offer_absent: bool = False,
    expected_prev_trust_sha256: Optional[str] = None,
    expect_trust_absent: bool = False,
    expected_prev_advisory_sha256: Optional[str] = None,
    expected_prev_advisory_sig_sha256: Optional[str] = None,
    expect_advisory_absent: bool = False,
    now_unix: Optional[int] = None,
    allow_non_production: bool = False,
) -> CapturedPQInputs:
    """Capture PQ metadata inputs into a private 0700 snapshot subdirectory."""
    require_valid_pq_product(product)
    if (advisory_path is None) != (advisory_sig_path is None):
        raise Refusal(SCHEMA_INVALID, "pq_advisory_path and pq_advisory_sig_path must be supplied together")
    if expected_prev_offer_sha256 is not None and expect_offer_absent:
        raise Refusal(SCHEMA_INVALID, "cannot combine pq_expected_prev_offer_sha256 with pq_expect_offer_absent")
    if expected_prev_trust_sha256 is not None and expect_trust_absent:
        raise Refusal(SCHEMA_INVALID, "cannot combine pq_expected_prev_trust_sha256 with pq_expect_trust_absent")
    if (
        expected_prev_advisory_sha256 is not None or expected_prev_advisory_sig_sha256 is not None
    ) and expect_advisory_absent:
        raise Refusal(SCHEMA_INVALID, "cannot combine expected previous advisory digests with pq_expect_advisory_absent")
    if now_unix is not None and not allow_non_production:
        raise Refusal(FIXTURE_KEY_REFUSED, "pq_now_unix is permitted only on authorized test fixtures")

    for val, lbl in (
        (expected_prev_offer_sha256, "pq_expected_prev_offer_sha256"),
        (expected_prev_trust_sha256, "pq_expected_prev_trust_sha256"),
        (expected_prev_advisory_sha256, "pq_expected_prev_advisory_sha256"),
        (expected_prev_advisory_sig_sha256, "pq_expected_prev_advisory_sig_sha256"),
    ):
        if val is not None:
            require_valid_hex64(val, lbl)

    pq_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(pq_dir, 0o700)

    root_bytes = resolve_pq_root_bytes(root_pub_path, allow_non_production=allow_non_production)
    cap_root = pq_dir / "root.pub"
    _write_private_file(cap_root, root_bytes)

    cap_trust = pq_dir / "trust.cbor"
    trust_bytes = capture_regular_file(trust_path, cap_trust, MAX_TRUST_BUNDLE_BYTES, "PQ trust bundle")
    cap_offer = pq_dir / "offer.cose"
    offer_bytes = capture_regular_file(offer_path, cap_offer, MAX_OFFER_BYTES, "PQ offer")

    cap_policy: Optional[Path] = None
    policy_bytes: Optional[bytes] = None
    policy_sha: Optional[str] = None
    if policy_path is not None:
        cap_policy = pq_dir / "policy.cose"
        policy_bytes = capture_regular_file(policy_path, cap_policy, MAX_POLICY_BYTES, "PQ policy")
        policy_sha = sha256_hex(policy_bytes)

    cap_transitions: list[tuple[Path, bytes, str]] = []
    if transition_paths:
        if policy_path is None:
            raise Refusal(SCHEMA_INVALID, "pq_transition_paths requires pq_policy_path")
        for idx, t_src in enumerate(transition_paths):
            t_dst = pq_dir / f"transition-{idx:03d}.cbor"
            t_bytes = capture_regular_file(Path(t_src), t_dst, MAX_TRANSITION_BYTES, f"PQ transition {idx}")
            cap_transitions.append((t_dst, t_bytes, sha256_hex(t_bytes)))

    adv_bytes: Optional[bytes] = None
    adv_sig_bytes: Optional[bytes] = None
    if advisory_path is not None and advisory_sig_path is not None:
        adv_bytes = capture_regular_file(
            advisory_path, pq_dir / "advisory.json", MAX_ADVISORY_BYTES, "security advisory"
        )
        adv_sig_bytes = capture_regular_file(
            advisory_sig_path, pq_dir / "advisory.json.minisig", MAX_ADVISORY_SIG_BYTES, "security advisory signature"
        )

    return CapturedPQInputs(
        product=product,
        verifier_bin=verifier_bin,
        root_pub_path=cap_root,
        trust_path=cap_trust,
        trust_bytes=trust_bytes,
        trust_sha256=sha256_hex(trust_bytes),
        offer_path=cap_offer,
        offer_bytes=offer_bytes,
        offer_sha256=sha256_hex(offer_bytes),
        policy_path=cap_policy,
        policy_bytes=policy_bytes,
        policy_sha256=policy_sha,
        transitions=tuple(cap_transitions),
        advisory_bytes=adv_bytes,
        advisory_sig_bytes=adv_sig_bytes,
        expected_prev_offer_sha256=expected_prev_offer_sha256,
        expect_offer_absent=expect_offer_absent,
        expected_prev_trust_sha256=expected_prev_trust_sha256,
        expect_trust_absent=expect_trust_absent,
        expected_prev_advisory_sha256=expected_prev_advisory_sha256,
        expected_prev_advisory_sig_sha256=expected_prev_advisory_sig_sha256,
        expect_advisory_absent=expect_advisory_absent,
        now_unix=now_unix,
    )


def verify_captured_pq_release(
    captured: CapturedPQInputs,
    *,
    manifest_obj: dict[str, Any],
    manifest_bytes: bytes,
    signature_bytes: bytes,
    journal_dir: Path,
    desktop_dir: Path,
    bootstrap_file: Optional[Path],
    installer_file: Optional[Path],
    platform_pin: MinisignPin,
    work_dir: Path,
) -> VerifiedPQRelease:
    """Verify captured trust bundle, policy/transitions, advisory, and offer targets against snapshot bytes."""
    lane = manifest_obj["lane"]
    coord = catalogue_coordinate(manifest_obj)
    if captured.product == PQ_PRODUCT_LINUX_TREE and lane == "release" and captured.advisory_bytes is None:
        raise Refusal(SCHEMA_INVALID, "release lane PQ publish requires signed security advisory")

    entries, staged_files, journal_native_readback = collect_linux_tree_targets(
        manifest_obj,
        manifest_bytes,
        signature_bytes,
        journal_dir,
        desktop_dir,
        bootstrap_file=bootstrap_file,
        installer_file=installer_file,
    )
    expected_target_count = len(entries)

    adv_seq: Optional[int] = None
    adv_sha: Optional[str] = None
    verify_files = dict(staged_files)
    if captured.advisory_bytes is not None and captured.advisory_sig_bytes is not None:
        adv_seq, adv_sha = verify_advisory_pair(
            captured.advisory_bytes,
            captured.advisory_sig_bytes,
            platform_pin,
            work_dir,
            now_unix=captured.now_unix,
        )
        verify_files[advisory_immutable_doc_key(adv_sha)] = captured.advisory_bytes

    if captured.policy_path is not None:
        verify_bundle_components(
            captured.verifier_bin,
            captured.root_pub_path,
            captured.trust_bytes,
            captured.policy_path,
            [t_path for t_path, _, _ in captured.transitions],
            work_dir,
            now_unix=captured.now_unix,
        )

    staged_dir = work_dir / "pq-staged"
    populate_staged_tree(staged_dir, verify_files)

    report = run_verify(
        captured.verifier_bin,
        captured.root_pub_path,
        captured.trust_path,
        offer_path=captured.offer_path,
        product=captured.product,
        lane=lane,
        staged_dir=staged_dir,
        now_unix=captured.now_unix,
    )
    root_gen = report.get("root_generation")
    policy_gen = report.get("policy_generation")
    offer_info = report.get("offer")
    if (
        type(root_gen) is not int
        or root_gen < 1
        or type(policy_gen) is not int
        or policy_gen < 1
        or not isinstance(offer_info, dict)
    ):
        raise Refusal(RELEASE_COHERENCE, "PQ verify report missing root_generation, policy_generation, or offer summary")
    if report.get("bytes") != "all targets match":
        raise Refusal(RELEASE_COHERENCE, "PQ verify did not confirm staged target bytes")
    if offer_info.get("coordinate") != coord:
        raise Refusal(
            RELEASE_COHERENCE,
            f"PQ offer coordinate {offer_info.get('coordinate')!r} differs from manifest {coord!r}",
        )
    offer_targets_count = offer_info.get("targets")
    if type(offer_targets_count) is not int or offer_targets_count != expected_target_count:
        raise Refusal(
            RELEASE_COHERENCE,
            f"PQ offer target count {offer_targets_count} does not match expected target set size {expected_target_count}",
        )
    offer_adv_seq = offer_info.get("advisory_sequence")
    if adv_seq is not None:
        if offer_adv_seq != adv_seq:
            raise Refusal(
                RELEASE_COHERENCE,
                f"PQ offer advisory_sequence {offer_adv_seq!r} does not match staged advisory sequence {adv_seq}",
            )
    elif offer_adv_seq is not None:
        raise Refusal(RELEASE_COHERENCE, "PQ offer binds an advisory, but none was supplied to publish")

    offer_seq = offer_info.get("sequence")
    if type(offer_seq) is not int or offer_seq < 1:
        raise Refusal(RELEASE_COHERENCE, "PQ verify report missing valid offer sequence")

    immutable_claims: dict[str, tuple[bytes, str, str]] = {}
    if adv_sha is not None and captured.advisory_bytes is not None and captured.advisory_sig_bytes is not None:
        immutable_claims[advisory_immutable_doc_key(adv_sha)] = (
            captured.advisory_bytes,
            CT_JSON,
            IMMUTABLE_CACHE_CONTROL,
        )
        immutable_claims[advisory_immutable_sig_key(adv_sha)] = (
            captured.advisory_sig_bytes,
            CT_ADVISORY_SIG,
            IMMUTABLE_CACHE_CONTROL,
        )
    if captured.policy_bytes is not None and captured.policy_sha256 is not None:
        immutable_claims[policy_key(captured.policy_sha256)] = (
            captured.policy_bytes,
            CT_COSE,
            IMMUTABLE_CACHE_CONTROL,
        )
    for _, t_bytes, t_sha in captured.transitions:
        immutable_claims[transition_key(t_sha)] = (
            t_bytes,
            CT_CBOR,
            IMMUTABLE_CACHE_CONTROL,
        )
    immutable_claims[offer_immutable_key(captured.product, lane, captured.offer_sha256)] = (
        captured.offer_bytes,
        CT_COSE,
        IMMUTABLE_CACHE_CONTROL,
    )

    return VerifiedPQRelease(
        inputs=captured,
        root_generation=root_gen,
        policy_generation=policy_gen,
        offer_sequence=offer_seq,
        offer_coordinate=coord,
        advisory_sequence=adv_seq,
        advisory_sha256=adv_sha,
        immutable_claims=immutable_claims,
        journal_native_readback=journal_native_readback,
    )


def verify_pq_published_state(dest: Destination, verified: VerifiedPQRelease, lane: str) -> None:
    """Authoritatively verify all PQ/advisory immutables, journal natives, and pointers on destination."""
    for key, (body, ct, cc) in sorted(verified.immutable_claims.items()):
        verify_object_exact(dest, key, body, ct, cc)
    for key, (_path, fsha, flen) in sorted(verified.journal_native_readback.items()):
        verify_existing_immutable_digest(dest, key, fsha, flen)
    cap = verified.inputs
    if cap.advisory_bytes is not None and cap.advisory_sig_bytes is not None:
        verify_object_exact(dest, ADVISORY_DOC_KEY, cap.advisory_bytes, CT_JSON, POINTER_CACHE_CONTROL)
        verify_object_exact(dest, ADVISORY_SIG_KEY, cap.advisory_sig_bytes, CT_ADVISORY_SIG, POINTER_CACHE_CONTROL)
    verify_object_exact(dest, TRUST_KEY, cap.trust_bytes, CT_CBOR, POINTER_CACHE_CONTROL)
    verify_object_exact(
        dest,
        offer_pointer_key(cap.product, lane),
        cap.offer_bytes,
        CT_COSE,
        POINTER_CACHE_CONTROL,
    )


def _capture_staged_directory(src_dir: Path, dst_dir: Path) -> dict[str, tuple[Path, str, int]]:
    """Stream-capture regular files under src_dir keyed by origin-relative POSIX path, rejecting symlinks."""
    if src_dir.is_symlink() or not src_dir.is_dir():
        raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"staged_dir must be a real directory: {src_dir}")
    captured: dict[str, tuple[Path, str, int]] = {}
    for root, dirs, files in os.walk(src_dir, followlinks=False):
        root_path = Path(root)
        dirs.sort()
        for dname in dirs:
            dpath = root_path / dname
            if dpath.is_symlink():
                raise Refusal(CAPTURE_SYMLINK_TRAVERSAL, f"symlink directory refused in staged_dir: {dpath}")
        for fname in sorted(files):
            fpath = root_path / fname
            rel = fpath.relative_to(src_dir).as_posix()
            classify_destination_key(rel)
            if rel.startswith("security/advisories/"):
                continue
            dst_path = dst_dir / rel
            fsha, flen = capture_regular_file_stream(
                fpath,
                dst_path,
                MAX_STAGED_TARGET_BYTES,
                f"staged target {rel}",
                allow_hardlinks=True,
            )
            captured[rel] = (dst_path, fsha, flen)
    if not captured:
        raise Refusal(RELEASE_COHERENCE, "staged_dir contains no release targets")
    return captured


@dataclass(frozen=True)
class RenewalReport:
    product: str
    lane: str
    coordinate: str
    offer_sequence: int
    offer_sha256: str
    trust_sha256: str
    policy_generation: int
    advisory_sequence: Optional[int]
    advisory_sha256: Optional[str]
    advisory_promoted: bool
    trust_promoted: bool
    offer_promoted: bool


def publish_pq_renewal(
    *,
    dest: Destination,
    lane: str,
    staged_dir: Path,
    pq_verifier_bin: Path,
    pq_trust_path: Path,
    pq_offer_path: Path,
    advisory_path: Optional[Path] = None,
    advisory_sig_path: Optional[Path] = None,
    product: str = PQ_PRODUCT_LINUX_TREE,
    pq_policy_path: Optional[Path] = None,
    pq_transition_paths: Optional[Sequence[Path]] = None,
    pq_root_pub_path: Optional[Path] = None,
    expected_prev_offer_sha256: Optional[str] = None,
    expect_offer_absent: bool = False,
    expected_prev_trust_sha256: Optional[str] = None,
    expect_trust_absent: bool = False,
    expected_prev_advisory_sha256: Optional[str] = None,
    expected_prev_advisory_sig_sha256: Optional[str] = None,
    expect_advisory_absent: bool = False,
    now_unix: Optional[int] = None,
) -> RenewalReport:
    """Publish a renewed ML-DSA-65 offer and optional advisory/trust bundle without touching latest."""
    require_valid_pq_product(product)
    if lane not in VALID_LANES:
        raise Refusal(LANE_INVALID, f"invalid lane: {lane!r}")
    if product == PQ_PRODUCT_LINUX_TREE and lane == "release" and advisory_path is None:
        raise Refusal(SCHEMA_INVALID, "release lane renewal requires signed security advisory")

    is_fixture = _is_authorized_fixture_dest(dest)
    platform_pin = (
        dest.platform_pin
        if is_fixture and dest.platform_pin is not None
        else require_production_platform_pin()
    )

    work_dir = _private_temp_dir("solstone-pq-renew-")
    try:
        captured = capture_pq_inputs(
            work_dir / "pq",
            verifier_bin=pq_verifier_bin,
            trust_path=pq_trust_path,
            offer_path=pq_offer_path,
            product=product,
            policy_path=pq_policy_path,
            transition_paths=pq_transition_paths,
            advisory_path=advisory_path,
            advisory_sig_path=advisory_sig_path,
            root_pub_path=pq_root_pub_path,
            expected_prev_offer_sha256=expected_prev_offer_sha256,
            expect_offer_absent=expect_offer_absent,
            expected_prev_trust_sha256=expected_prev_trust_sha256,
            expect_trust_absent=expect_trust_absent,
            expected_prev_advisory_sha256=expected_prev_advisory_sha256,
            expected_prev_advisory_sig_sha256=expected_prev_advisory_sig_sha256,
            expect_advisory_absent=expect_advisory_absent,
            now_unix=now_unix,
            allow_non_production=is_fixture,
        )

        verify_root = work_dir / "staged"
        target_files = _capture_staged_directory(staged_dir, verify_root)

        adv_seq: Optional[int] = None
        adv_sha: Optional[str] = None
        if captured.advisory_bytes is not None and captured.advisory_sig_bytes is not None:
            adv_seq, adv_sha = verify_advisory_pair(
                captured.advisory_bytes,
                captured.advisory_sig_bytes,
                platform_pin,
                work_dir,
                now_unix=captured.now_unix,
            )
            _write_private_file(verify_root / advisory_immutable_doc_key(adv_sha), captured.advisory_bytes)

        if captured.policy_path is not None:
            verify_bundle_components(
                captured.verifier_bin,
                captured.root_pub_path,
                captured.trust_bytes,
                captured.policy_path,
                [t_path for t_path, _, _ in captured.transitions],
                work_dir,
                now_unix=captured.now_unix,
            )

        report = run_verify(
            captured.verifier_bin,
            captured.root_pub_path,
            captured.trust_path,
            offer_path=captured.offer_path,
            product=product,
            lane=lane,
            staged_dir=verify_root,
            now_unix=captured.now_unix,
        )
        root_gen = report.get("root_generation")
        policy_gen = report.get("policy_generation")
        offer_info = report.get("offer")
        if (
            type(root_gen) is not int
            or root_gen < 1
            or type(policy_gen) is not int
            or policy_gen < 1
            or not isinstance(offer_info, dict)
        ):
            raise Refusal(RELEASE_COHERENCE, "PQ verify report missing root_generation, policy_generation, or offer summary")
        if report.get("bytes") != "all targets match":
            raise Refusal(RELEASE_COHERENCE, "PQ verify did not confirm staged target bytes")
        if offer_info.get("targets") != len(target_files):
            raise Refusal(
                RELEASE_COHERENCE,
                f"PQ offer target count {offer_info.get('targets')} differs from staged target count {len(target_files)}",
            )
        offer_adv_seq = offer_info.get("advisory_sequence")
        if adv_seq is not None and offer_adv_seq != adv_seq:
            raise Refusal(
                RELEASE_COHERENCE,
                f"PQ offer advisory_sequence {offer_adv_seq!r} differs from staged advisory sequence {adv_seq}",
            )
        if adv_seq is None and offer_adv_seq is not None:
            raise Refusal(RELEASE_COHERENCE, "PQ offer binds an advisory, but none was supplied")

        coord = str(offer_info.get("coordinate", ""))
        offer_seq = offer_info.get("sequence")
        if not coord or type(offer_seq) is not int or offer_seq < 1:
            raise Refusal(RELEASE_COHERENCE, "PQ verify report missing valid offer coordinate or sequence")

        # Require destination latest to match offer coordinate before issuing any PUT.
        latest_key = f"solstone/{lane}/latest"
        latest_res = dest.get(latest_key)
        if not latest_res.is_ok() or latest_res.body is None:
            raise Refusal(RELEASE_COHERENCE, f"cannot renew lane '{lane}': destination {latest_key} is unavailable")
        try:
            served_coord = latest_res.body.decode("utf-8", errors="strict").strip()
        except UnicodeDecodeError as err:
            raise Refusal(RELEASE_COHERENCE, f"destination {latest_key} is not valid UTF-8") from err
        if served_coord != coord:
            raise Refusal(
                RELEASE_COHERENCE,
                f"destination {latest_key} is {served_coord!r}, expected offer coordinate {coord!r}",
            )

        # Preflight advisory monotonicity before claiming any immutable objects.
        if adv_seq is not None and captured.advisory_bytes is not None:
            cur_adv = dest.get(ADVISORY_DOC_KEY)
            if cur_adv.is_ok() and cur_adv.body is not None and cur_adv.body != captured.advisory_bytes:
                try:
                    cur_adv_doc = parse_json_strict(cur_adv.body)
                except Refusal:
                    cur_adv_doc = None
                if isinstance(cur_adv_doc, dict) and type(cur_adv_doc.get("sequence")) is int:
                    cur_seq = cur_adv_doc["sequence"]
                    if adv_seq < cur_seq:
                        raise Refusal(
                            ROLLBACK_REFUSED,
                            f"candidate advisory sequence {adv_seq} is lower than current {cur_seq}",
                        )
                    if adv_seq == cur_seq:
                        raise Refusal(
                            RELEASE_COHERENCE,
                            f"conflicting advisory bytes at sequence {adv_seq}",
                        )
                if captured.expect_advisory_absent:
                    raise Refusal(RELEASE_COHERENCE, "advisory document expected absent, but different bytes exist")
                if (
                    captured.expected_prev_advisory_sha256 is not None
                    and sha256_hex(cur_adv.body) != captured.expected_prev_advisory_sha256
                ):
                    raise Refusal(RELEASE_COHERENCE, "advisory document digest mismatch against expected previous")
            elif cur_adv.is_absent() and captured.expected_prev_advisory_sha256 is not None:
                raise Refusal(RELEASE_COHERENCE, "advisory document expected previous digest, but object is absent")
            elif not cur_adv.is_ok() and not cur_adv.is_absent():
                raise Refusal(PUBLISH_INDETERMINATE, f"failed reading {ADVISORY_DOC_KEY}: {cur_adv.status}")

        # Preflight trust bundle change: authenticate existing bundle (including expired
        # historical bundles) and refuse malformed/unverifiable history before any PUT.
        cur_trust = dest.get(TRUST_KEY)
        trust_changing = not (cur_trust.is_ok() and cur_trust.body == captured.trust_bytes)
        if trust_changing and cur_trust.is_ok() and cur_trust.body is not None:
            if captured.expect_trust_absent:
                raise Refusal(RELEASE_COHERENCE, "trust bundle expected absent, but different bytes exist")
            if (
                captured.expected_prev_trust_sha256 is not None
                and sha256_hex(cur_trust.body) != captured.expected_prev_trust_sha256
            ):
                raise Refusal(RELEASE_COHERENCE, "trust bundle digest mismatch against expected previous")
            enforce_trust_bundle_advance(
                captured.verifier_bin,
                captured.root_pub_path,
                cur_trust.body,
                root_gen,
                policy_gen,
                work_dir,
                now_unix=captured.now_unix,
                label="preflight trust bundle",
            )
        elif trust_changing and cur_trust.is_absent():
            if captured.expected_prev_trust_sha256 is not None:
                raise Refusal(RELEASE_COHERENCE, "trust bundle expected previous digest, but object is absent")
        elif not cur_trust.is_ok() and not cur_trust.is_absent():
            raise Refusal(PUBLISH_INDETERMINATE, f"failed reading {TRUST_KEY}: {cur_trust.status}")
        if trust_changing and captured.policy_path is None:
            raise Refusal(
                SCHEMA_INVALID,
                "changing trust.cbor during renewal requires pq_policy_path for immutable policy claim",
            )

        # Preflight offer ordering before issuing any PUT.
        ptr_key = offer_pointer_key(product, lane)
        cur_offer = dest.get(ptr_key)
        if cur_offer.is_ok() and cur_offer.body is not None:
            cur_offer_file = work_dir / "preflight-offer.cose"
            _write_private_file(cur_offer_file, cur_offer.body)
            run_promote_check(
                captured.verifier_bin,
                captured.root_pub_path,
                captured.trust_path,
                product,
                lane,
                captured.offer_path,
                cur_offer_file,
                candidate_sha256=captured.offer_sha256,
                now_unix=captured.now_unix,
            )
        elif cur_offer.is_absent():
            run_promote_check(
                captured.verifier_bin,
                captured.root_pub_path,
                captured.trust_path,
                product,
                lane,
                captured.offer_path,
                None,
                candidate_sha256=captured.offer_sha256,
                now_unix=captured.now_unix,
            )
        else:
            raise Refusal(PUBLISH_INDETERMINATE, f"failed reading {ptr_key}: {cur_offer.status}")

        # Verify all immutable release targets match on destination before writing anything (streamed).
        for rel_path, (_path, fsha, flen) in sorted(target_files.items()):
            verify_existing_immutable_digest(dest, rel_path, fsha, flen)

        # Claim immutable advisory, policy/transitions (when supplied), and immutable offer.
        immutable_claims: dict[str, tuple[bytes, str, str]] = {}
        if adv_sha is not None and captured.advisory_bytes is not None and captured.advisory_sig_bytes is not None:
            immutable_claims[advisory_immutable_doc_key(adv_sha)] = (
                captured.advisory_bytes,
                CT_JSON,
                IMMUTABLE_CACHE_CONTROL,
            )
            immutable_claims[advisory_immutable_sig_key(adv_sha)] = (
                captured.advisory_sig_bytes,
                CT_ADVISORY_SIG,
                IMMUTABLE_CACHE_CONTROL,
            )
        if captured.policy_bytes is not None and captured.policy_sha256 is not None:
            immutable_claims[policy_key(captured.policy_sha256)] = (
                captured.policy_bytes,
                CT_COSE,
                IMMUTABLE_CACHE_CONTROL,
            )
        for _, t_bytes, t_sha in captured.transitions:
            immutable_claims[transition_key(t_sha)] = (
                t_bytes,
                CT_CBOR,
                IMMUTABLE_CACHE_CONTROL,
            )
        immutable_claims[offer_immutable_key(product, lane, captured.offer_sha256)] = (
            captured.offer_bytes,
            CT_COSE,
            IMMUTABLE_CACHE_CONTROL,
        )

        for key, (body, ct, cc) in sorted(immutable_claims.items()):
            claim_immutable_object(dest, key, body, ct, cc)
        for key, (body, ct, cc) in sorted(immutable_claims.items()):
            verify_object_exact(dest, key, body, ct, cc)

        # CAS-promote pointers in strict order: advisory.json -> advisory.json.minisig -> trust.cbor -> offer.cose.
        advisory_promoted = False
        if adv_seq is not None and captured.advisory_bytes is not None and captured.advisory_sig_bytes is not None:
            advisory_promoted = promote_advisory_pointers(
                dest,
                captured.advisory_bytes,
                captured.advisory_sig_bytes,
                adv_seq,
                expected_prev_doc_sha256=captured.expected_prev_advisory_sha256,
                expected_prev_sig_sha256=captured.expected_prev_advisory_sig_sha256,
                expect_absent=captured.expect_advisory_absent,
            )

        trust_promoted = promote_trust_bundle_pointer(
            dest,
            captured.verifier_bin,
            captured.root_pub_path,
            captured.trust_bytes,
            policy_gen,
            work_dir,
            candidate_root_generation=root_gen,
            expected_prev_trust_sha256=captured.expected_prev_trust_sha256,
            expect_absent=captured.expect_trust_absent,
            now_unix=captured.now_unix,
        )

        offer_promoted = promote_offer_pointer(
            dest,
            captured.verifier_bin,
            captured.root_pub_path,
            captured.trust_path,
            product,
            lane,
            captured.offer_path,
            captured.offer_bytes,
            work_dir,
            expected_prev_offer_sha256=captured.expected_prev_offer_sha256,
            expect_absent=captured.expect_offer_absent,
            now_unix=captured.now_unix,
        )

        return RenewalReport(
            product=product,
            lane=lane,
            coordinate=coord,
            offer_sequence=offer_seq,
            offer_sha256=captured.offer_sha256,
            trust_sha256=captured.trust_sha256,
            policy_generation=policy_gen,
            advisory_sequence=adv_seq,
            advisory_sha256=adv_sha,
            advisory_promoted=advisory_promoted,
            trust_promoted=trust_promoted,
            offer_promoted=offer_promoted,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
