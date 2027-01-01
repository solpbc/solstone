# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""AWS SigV4 S3/R2 destination adapter with strict key confinement and credential isolation."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
import io
import logging
import xml.etree.ElementTree as ET
import datetime
import hashlib
import hmac
import os
import re
from typing import Any, BinaryIO, Optional
import urllib.error
import urllib.parse
import urllib.request

from solstone_platform.destination import (
    CasResult,
    GetResult,
    PutResult,
    ResultStatus,
)
from solstone_platform.redact import redact_sensitive_text
from solstone_platform.refusals import (
    HTTP_3XX,
    HTTP_403,
    HTTP_404,
    HTTP_412,
    HTTP_429,
    HTTP_5XX,
    HTTP_ETAG_MALFORMED,
    HTTP_TIMEOUT,
    HTTP_TRUNCATED_2XX,
    LANE_INVALID,
    Refusal,
    SCHEMA_INVALID,
    UNSAFE_FILENAME,
)

R2_REQUEST_TIMEOUT_SECONDS = 900
R2_READ_CHUNK_BYTES = 32 * 1024 * 1024
MULTIPART_THRESHOLD = 300 * 1024 * 1024
PART_SIZE = 32 * 1024 * 1024
WORKERS = 4

_ALLOWED_LANES = ("release", "staging", "dev")
_ALLOWED_PQ_PRODUCTS = ("solstone-linux-tree",)
_JOURNAL_NATIVE_ARCHES = ("x86_64", "aarch64")
_JOURNAL_NATIVE_SUFFIXES = (
    "manifest.json",
    "manifest.json.minisig",
    "release",
    "sha256",
    "tar.gz",
)
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_REPODATA_IMMUTABLE_RE = re.compile(
    r"^[0-9a-f]{64}-(primary|filelists|other)\.xml\.gz$"
)
_KEYRING_POINTER_FILES = (
    "solstone-archive-keyring.gpg",
    "solstone-archive-keyring.asc",
    "solstone-archive-keyring.asc.minisig",
)
_APT_RELEASE_POINTER_FILES = ("Release", "InRelease", "Release.gpg")
_APT_PACKAGES_POINTER_FILES = ("Packages", "Packages.gz", "Packages.xz")
_APT_POOL_PACKAGES = ("solstone", "solstone-journal", "solstone-linux")


def _require_valid_lane(lane: str) -> None:
    if lane not in _ALLOWED_LANES:
        raise Refusal(LANE_INVALID, f"invalid lane in key: {lane}")


def _require_safe_segment(segment: str, key: str) -> None:
    if not segment or not _SAFE_SEGMENT_RE.fullmatch(segment):
        raise Refusal(UNSAFE_FILENAME, f"invalid path segment '{segment}' in key '{key}'")


def _is_hex64_suffixed(filename: str, suffix: str) -> bool:
    return filename.endswith(suffix) and bool(_HEX64_RE.fullmatch(filename[: -len(suffix)]))


def classify_destination_key(key: str) -> str:
    """Validate destination key confinement and return 'immutable' or 'pointer'."""
    if (
        not key
        or key.startswith("/")
        or key.endswith("/")
        or ".." in key
        or "//" in key
        or "\\" in key
        or "\x00" in key
    ):
        raise Refusal(UNSAFE_FILENAME, f"key '{key}' contains illegal path sequence")

    parts = key.split("/")

    if len(parts) >= 2 and parts[:2] == ["solstone", "update-auth"]:
        if len(parts) == 4 and parts[2] == "v1" and parts[3] == "trust.cbor":
            return "pointer"
        if len(parts) == 5 and parts[2] == "v1" and parts[3] == "policies":
            if _is_hex64_suffixed(parts[4], ".cose"):
                return "immutable"
            raise Refusal(UNSAFE_FILENAME, f"invalid update-auth policy filename in key: {key}")
        if len(parts) == 5 and parts[2] == "v1" and parts[3] == "transitions":
            if _is_hex64_suffixed(parts[4], ".cbor"):
                return "immutable"
            raise Refusal(UNSAFE_FILENAME, f"invalid update-auth transition filename in key: {key}")
        if len(parts) == 6 and parts[2] == "v1" and parts[5] == "offer.cose":
            if parts[3] not in _ALLOWED_PQ_PRODUCTS:
                raise Refusal(UNSAFE_FILENAME, f"invalid update-auth product in key: {key}")
            _require_valid_lane(parts[4])
            return "pointer"
        if len(parts) == 7 and parts[2] == "v1" and parts[5] == "offers":
            if parts[3] not in _ALLOWED_PQ_PRODUCTS:
                raise Refusal(UNSAFE_FILENAME, f"invalid update-auth product in key: {key}")
            _require_valid_lane(parts[4])
            if _is_hex64_suffixed(parts[6], ".cose"):
                return "immutable"
            raise Refusal(UNSAFE_FILENAME, f"invalid update-auth offer filename in key: {key}")
        raise Refusal(UNSAFE_FILENAME, f"key '{key}' does not match allowed update-auth pattern")

    if parts[0] == "security":
        if len(parts) == 2 and parts[1] in ("advisory.json", "advisory.json.minisig"):
            return "pointer"
        if len(parts) == 3 and parts[1] == "advisories":
            if _is_hex64_suffixed(parts[2], ".json") or _is_hex64_suffixed(parts[2], ".json.minisig"):
                return "immutable"
            raise Refusal(UNSAFE_FILENAME, f"invalid security advisory filename in key: {key}")
        raise Refusal(UNSAFE_FILENAME, f"key '{key}' does not match allowed security advisory pattern")

    if len(parts) == 3 and parts[0] == "solstone" and parts[2] == "latest":
        _require_valid_lane(parts[1])
        return "pointer"

    if len(parts) == 4 and parts[0] == "solstone":
        _require_valid_lane(parts[1])
        _require_safe_segment(parts[2], key)
        _require_safe_segment(parts[3], key)
        return "immutable"

    if len(parts) == 4 and parts[0] == "solstone-journal":
        _require_valid_lane(parts[1])
        version_seg = parts[2]
        _require_safe_segment(version_seg, key)
        if version_seg in (".", ".."):
            raise Refusal(UNSAFE_FILENAME, f"invalid solstone-journal version segment in key: {key}")
        filename = parts[3]
        _require_safe_segment(filename, key)
        if filename.startswith("solstone-journal-") and filename.endswith("-install.sh"):
            return "immutable"
        for arch in _JOURNAL_NATIVE_ARCHES:
            prefix = f"solstone-journal-{version_seg}-linux-{arch}."
            if filename.startswith(prefix) and filename[len(prefix):] in _JOURNAL_NATIVE_SUFFIXES:
                return "immutable"
        raise Refusal(UNSAFE_FILENAME, f"invalid solstone-journal filename: {filename}")

    if len(parts) == 3 and parts[:2] == ["linux", "keys"]:
        if parts[2] not in _KEYRING_POINTER_FILES:
            raise Refusal(UNSAFE_FILENAME, f"invalid linux keyring filename in key: {key}")
        return "pointer"

    if len(parts) == 8 and parts[:3] == ["linux", "apt", "pool"] and parts[4:6] == ["main", "s"]:
        _require_valid_lane(parts[3])
        pkg = parts[6]
        filename = parts[7]
        if pkg not in _APT_POOL_PACKAGES:
            raise Refusal(UNSAFE_FILENAME, f"invalid apt pool package directory in key: {key}")
        _require_safe_segment(filename, key)
        if not (
            filename.startswith((f"{pkg}_", f"{pkg}-"))
            and filename.endswith(".deb")
        ):
            raise Refusal(UNSAFE_FILENAME, f"invalid apt pool .deb filename in key: {key}")
        return "immutable"

    if len(parts) == 5 and parts[:3] == ["linux", "apt", "dists"]:
        _require_valid_lane(parts[3])
        if parts[4] not in _APT_RELEASE_POINTER_FILES:
            raise Refusal(UNSAFE_FILENAME, f"invalid apt dists release filename in key: {key}")
        return "pointer"

    if len(parts) == 7 and parts[:3] == ["linux", "apt", "dists"] and parts[4] == "main":
        _require_valid_lane(parts[3])
        if parts[5] not in ("binary-amd64", "binary-arm64"):
            raise Refusal(UNSAFE_FILENAME, f"invalid apt binary arch directory in key: {key}")
        if parts[6] not in _APT_PACKAGES_POINTER_FILES:
            raise Refusal(UNSAFE_FILENAME, f"invalid apt Packages index filename in key: {key}")
        return "pointer"

    if (
        len(parts) == 9
        and parts[:3] == ["linux", "apt", "dists"]
        and parts[4] == "main"
        and parts[6:8] == ["by-hash", "SHA256"]
    ):
        _require_valid_lane(parts[3])
        if parts[5] not in ("binary-amd64", "binary-arm64"):
            raise Refusal(UNSAFE_FILENAME, f"invalid apt binary arch directory in key: {key}")
        if not _HEX64_RE.fullmatch(parts[8]):
            raise Refusal(UNSAFE_FILENAME, f"invalid apt by-hash SHA256 digest in key: {key}")
        return "immutable"

    if len(parts) == 7 and parts[:2] == ["linux", "rpm"] and parts[4] == "Packages":
        _require_valid_lane(parts[2])
        if parts[3] not in ("x86_64", "aarch64"):
            raise Refusal(UNSAFE_FILENAME, f"invalid rpm arch directory in key: {key}")
        if not _HEX16_RE.fullmatch(parts[5]):
            raise Refusal(UNSAFE_FILENAME, f"invalid rpm package hash prefix in key: {key}")
        filename = parts[6]
        _require_safe_segment(filename, key)
        if not (
            filename.endswith(".rpm")
            and filename.startswith(("solstone-", "solstone-journal-", "solstone-linux-"))
        ):
            raise Refusal(UNSAFE_FILENAME, f"invalid rpm package filename in key: {key}")
        return "immutable"

    if len(parts) == 6 and parts[:2] == ["linux", "rpm"] and parts[4] == "repodata":
        _require_valid_lane(parts[2])
        if parts[3] not in ("x86_64", "aarch64"):
            raise Refusal(UNSAFE_FILENAME, f"invalid rpm arch directory in key: {key}")
        filename = parts[5]
        if filename in ("repomd.xml", "repomd.xml.asc"):
            return "pointer"
        if _REPODATA_IMMUTABLE_RE.fullmatch(filename):
            return "immutable"
        raise Refusal(UNSAFE_FILENAME, f"invalid rpm repodata filename in key: {key}")

    raise Refusal(UNSAFE_FILENAME, f"key '{key}' does not match allowed platform release pattern")


def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def get_signature_key(key: str, date_stamp: str, region_name: str, service_name: str) -> bytes:
    """Derive AWS SigV4 signing key."""
    k_date = _sign(("AWS4" + key).encode("utf-8"), date_stamp)
    k_region = hmac.new(k_date, region_name.encode("utf-8"), hashlib.sha256).digest()
    k_service = hmac.new(k_region, service_name.encode("utf-8"), hashlib.sha256).digest()
    return hmac.new(k_service, b"aws4_request", hashlib.sha256).digest()


def compute_sigv4_headers(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes,
    region: str,
    service: str,
    access_key: str,
    secret_key: str,
    session_token: Optional[str] = None,
    amz_datetime: Optional[str] = None,
) -> dict[str, str]:
    """Compute AWS SigV4 canonical request, string to sign, and Authorization header."""
    parsed = urllib.parse.urlparse(url)
    uri = urllib.parse.quote(parsed.path) if parsed.path else "/"

    # Query string canonicalization
    query_parts = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query_parts.sort(key=lambda x: x[0])
    canonical_querystring = "&".join(f"{urllib.parse.quote(k, safe='')}={urllib.parse.quote(v, safe='')}" for k, v in query_parts)

    dt = amz_datetime or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    date_stamp = dt[:8]

    # Lowercase headers dictionary
    req_headers: dict[str, str] = {}
    for k, v in headers.items():
        req_headers[k.lower()] = " ".join(v.split())

    if "host" not in req_headers:
        req_headers["host"] = parsed.netloc
    if "x-amz-date" not in req_headers:
        req_headers["x-amz-date"] = dt

    if session_token:
        req_headers["x-amz-security-token"] = session_token

    payload_hash = req_headers.get("x-amz-content-sha256") or hashlib.sha256(body).hexdigest()
    if service == "s3" or "x-amz-content-sha256" in req_headers:
        req_headers["x-amz-content-sha256"] = payload_hash

    # Canonical headers
    sorted_header_names = sorted(req_headers.keys())
    canonical_headers = "".join(f"{name}:{req_headers[name]}\n" for name in sorted_header_names)
    signed_headers = ";".join(sorted_header_names)

    canonical_request = f"{method}\n{uri}\n{canonical_querystring}\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    canonical_request_hash = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()

    credential_scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = f"AWS4-HMAC-SHA256\n{dt}\n{credential_scope}\n{canonical_request_hash}"

    signing_key = get_signature_key(secret_key, date_stamp, region, service)
    signature = hmac.new(signing_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    auth_header = f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, SignedHeaders={signed_headers}, Signature={signature}"
    req_headers["authorization"] = auth_header
    return req_headers


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Refuse 3xx redirect to prevent leaking Authorization credentials
        raise Refusal(HTTP_3XX, f"HTTP redirect {code} refused to prevent credential leakage")


@dataclass
class R2Config:
    endpoint: str
    bucket: str
    region: str = "auto"
    key_prefix: str = ""
    access_key_id: Optional[str] = None
    secret_access_key: Optional[str] = None
    session_token: Optional[str] = None

    @classmethod
    def from_env(cls) -> "R2Config":
        return cls(
            endpoint=os.environ.get("SOLSTONE_R2_ENDPOINT", ""),
            bucket=os.environ.get("SOLSTONE_R2_BUCKET", ""),
            region=os.environ.get("SOLSTONE_R2_REGION", "auto"),
            key_prefix=os.environ.get("SOLSTONE_R2_KEY_PREFIX", ""),
            access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
            secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
            session_token=os.environ.get("AWS_SESSION_TOKEN"),
        )


class R2Destination:
    """R2 / S3 Destination adapter implementing atomic publish semantics."""

    def __init__(self, config: R2Config) -> None:
        if config.key_prefix and config.key_prefix.strip("/"):
            raise Refusal(UNSAFE_FILENAME, f"non-empty key_prefix '{config.key_prefix}' rejected on canonical R2Destination")
        self.config = config
        self.opener = urllib.request.build_opener(NoRedirectHandler)
        self.network_sentinel: list[tuple[str, str, dict[str, str]]] = []

    def _validate_key_confinement(self, key: str) -> str:
        """Enforce strict canonical key confinement and return key class."""
        return classify_destination_key(key)

    def _admit_request(self, method: str, key: str, headers: dict[str, str],
                       query: Optional[dict[str, str]] = None) -> None:
        """Lowest transport seam admission filter."""
        self.network_sentinel.append((method, key, dict(headers)))
        key_class = self._validate_key_confinement(key)

        if query is not None:
            if key_class != "immutable":
                raise Refusal(UNSAFE_FILENAME, "multipart requires an immutable key")
            if method == "POST" and query == {"uploads": ""}:
                return
            if query.get("uploadId", "").strip():
                if method == "PUT" and set(query) == {"uploadId", "partNumber"}:
                    if re.fullmatch(r"[1-9][0-9]{0,3}|10000", query["partNumber"]):
                        return
                if set(query) == {"uploadId"}:
                    if method == "DELETE":
                        return
                    if method == "POST" and headers.get("If-None-Match") == "*" and not any(
                        k.lower() == "if-match" for k in headers
                    ):
                        return
            raise Refusal(UNSAFE_FILENAME, "invalid multipart operation")

        if method == "GET":
            pass
        elif method == "PUT":
            if_none_match = headers.get("If-None-Match") or headers.get("if-none-match")
            if_match = headers.get("If-Match") or headers.get("if-match")

            if key_class == "immutable":
                # Immutable keys: strictly require If-None-Match: * and no If-Match
                if if_none_match != "*" or if_match is not None:
                    raise Refusal(UNSAFE_FILENAME, f"immutable key '{key}' requires exactly If-None-Match: * and no If-Match")
            else:
                # Pointer keys: require exactly If-Match XOR If-None-Match: *
                has_inm = (if_none_match == "*")
                has_im = bool(if_match and if_match.strip())
                if not (has_inm ^ has_im):
                    raise Refusal(UNSAFE_FILENAME, f"pointer key '{key}' requires exactly If-Match XOR If-None-Match: *")
        else:
            # Reject DELETE, POST, HEAD, LIST, and any other method
            raise Refusal(UNSAFE_FILENAME, f"HTTP method '{method}' is not admitted on R2Destination")


    def _make_url(self, key: str) -> str:
        base = self.config.endpoint.rstrip("/")
        bucket = self.config.bucket
        return f"{base}/{bucket}/{key.lstrip('/')}"

    def _send_request(
        self,
        method: str,
        key: str,
        body: bytes = b"",
        headers: Optional[dict[str, str]] = None,
        query: Optional[dict[str, str]] = None,
    ) -> tuple[int, dict[str, str], bytes]:
        req_headers = dict(headers or {})
        self._admit_request(method, key, req_headers, query)
        url = self._make_url(key)
        if query:
            url += "?" + urllib.parse.urlencode(query, quote_via=urllib.parse.quote)

        signed_headers = compute_sigv4_headers(
            method=method,
            url=url,
            headers=req_headers,
            body=body,
            region=self.config.region,
            service="s3",
            access_key=self.config.access_key_id or "",
            secret_key=self.config.secret_access_key or "",
            session_token=self.config.session_token,
        )

        req = urllib.request.Request(url, data=body if method in ("PUT", "POST") else None, headers=signed_headers, method=method)
        try:
            with self.opener.open(req, timeout=R2_REQUEST_TIMEOUT_SECONDS) as resp:
                status = resp.status
                if 300 <= status < 400:
                    raise Refusal(HTTP_3XX, f"HTTP redirect {status} refused")
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                resp_body = resp.read()
                # Check for truncated body if content-length header given
                if "content-length" in resp_headers:
                    try:
                        expected_len = int(resp_headers["content-length"])
                        if len(resp_body) < expected_len:
                            raise Refusal(HTTP_TRUNCATED_2XX, f"truncated response: received {len(resp_body)} of {expected_len} bytes")
                    except ValueError:
                        pass
                return status, resp_headers, resp_body
        except urllib.error.HTTPError as err:
            if 300 <= err.code < 400:
                raise Refusal(HTTP_3XX, f"HTTP redirect {err.code} refused to prevent credential leakage")
            resp_headers = {k.lower(): v for k, v in err.headers.items()}
            err_body = err.read()
            return err.code, resp_headers, err_body
        except urllib.error.URLError as err:
            raise Refusal(HTTP_TIMEOUT, f"network error connecting to destination: {redact_sensitive_text(str(err))}") from err

    def get(self, key: str) -> GetResult:
        request_headers: dict[str, str] = {}
        if classify_destination_key(key) == "immutable":
            request_headers["Range"] = f"bytes=0-{R2_READ_CHUNK_BYTES - 1}"
        status, headers, body = self._send_request("GET", key, headers=request_headers)
        ct = headers.get("content-type")
        cc = headers.get("cache-control")
        if status == 206:
            etag = headers.get("etag")
            if not etag or not etag.strip():
                return GetResult(status=ResultStatus.MALFORMED_ETAG, detail="missing or empty ETag in 206 response")
            content_range = headers.get("content-range", "")
            try:
                unit_and_interval, total_text = content_range.split("/", 1)
                unit, interval = unit_and_interval.split(" ", 1)
                start_text, end_text = interval.split("-", 1)
                start = int(start_text)
                end = int(end_text)
                total = int(total_text)
            except (ValueError, TypeError):
                raise Refusal(HTTP_TRUNCATED_2XX, "malformed Content-Range in ranged GET")
            if unit != "bytes" or start != 0 or end < start or end >= total or len(body) != end - start + 1:
                raise Refusal(HTTP_TRUNCATED_2XX, "incoherent Content-Range in ranged GET")

            assembled = bytearray(body)
            while len(assembled) < total:
                range_start = len(assembled)
                range_end = min(range_start + R2_READ_CHUNK_BYTES - 1, total - 1)
                part_status, part_headers, part_body = self._send_request(
                    "GET",
                    key,
                    headers={
                        "Range": f"bytes={range_start}-{range_end}",
                        "If-Match": etag,
                    },
                )
                if part_status != 206:
                    return GetResult(status=ResultStatus.INDETERMINATE, detail=f"HTTP {part_status} during ranged GET")
                if part_headers.get("etag") != etag:
                    return GetResult(status=ResultStatus.INDETERMINATE, detail="ETag changed during ranged GET")
                part_range = part_headers.get("content-range", "")
                expected_range = f"bytes {range_start}-{range_end}/{total}"
                if part_range != expected_range or len(part_body) != range_end - range_start + 1:
                    raise Refusal(HTTP_TRUNCATED_2XX, "incoherent continuation in ranged GET")
                if part_headers.get("content-type") != ct or part_headers.get("cache-control") != cc:
                    return GetResult(status=ResultStatus.INDETERMINATE, detail="metadata changed during ranged GET")
                assembled.extend(part_body)

            return GetResult(
                status=ResultStatus.OK,
                body=bytes(assembled),
                etag=etag,
                content_type=ct,
                cache_control=cc,
            )
        if status == 200:
            etag = headers.get("etag")
            if not etag or not etag.strip():
                return GetResult(status=ResultStatus.MALFORMED_ETAG, detail="missing or empty ETag in 200 response")
            return GetResult(
                status=ResultStatus.OK,
                body=body,
                etag=etag,
                content_type=ct,
                cache_control=cc,
            )
        if status == 404:
            return GetResult(status=ResultStatus.ABSENT, detail="404 Not Found")
        if status == 403:
            return GetResult(status=ResultStatus.FORBIDDEN, detail="403 Forbidden")
        if status == 429:
            return GetResult(status=ResultStatus.RATE_LIMITED, detail="429 Rate Limited")
        if 300 <= status < 400:
            return GetResult(status=ResultStatus.REDIRECT_REFUSED, detail=f"HTTP {status} redirect")
        if 500 <= status < 600:
            return GetResult(status=ResultStatus.SERVER_ERROR, detail=f"HTTP {status}")
        return GetResult(status=ResultStatus.INDETERMINATE, detail=f"HTTP {status}")

    def _send_get_into_hasher(
        self,
        key: str,
        hasher: "hashlib._Hash",
        *,
        headers: Optional[dict[str, str]] = None,
        chunk_bytes: int = 4 * 1024 * 1024,
    ) -> tuple[int, dict[str, str], int]:
        """Stream a GET response directly into `hasher` in bounded chunks."""
        req_headers = dict(headers or {})
        self._admit_request("GET", key, req_headers)
        url = self._make_url(key)
        signed_headers = compute_sigv4_headers(
            method="GET",
            url=url,
            headers=req_headers,
            body=b"",
            region=self.config.region,
            service="s3",
            access_key=self.config.access_key_id or "",
            secret_key=self.config.secret_access_key or "",
            session_token=self.config.session_token,
        )
        req = urllib.request.Request(url, headers=signed_headers, method="GET")
        try:
            with self.opener.open(req, timeout=R2_REQUEST_TIMEOUT_SECONDS) as resp:
                status = resp.status
                if 300 <= status < 400:
                    raise Refusal(HTTP_3XX, f"HTTP redirect {status} refused")
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                received = 0
                while True:
                    chunk = resp.read(chunk_bytes)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    received += len(chunk)
                if "content-length" in resp_headers:
                    try:
                        expected_len = int(resp_headers["content-length"])
                        if received < expected_len:
                            raise Refusal(
                                HTTP_TRUNCATED_2XX,
                                f"truncated response: received {received} of {expected_len} bytes",
                            )
                    except ValueError:
                        pass
                return status, resp_headers, received
        except urllib.error.HTTPError as err:
            if 300 <= err.code < 400:
                raise Refusal(HTTP_3XX, f"HTTP redirect {err.code} refused to prevent credential leakage")
            resp_headers = {k.lower(): v for k, v in err.headers.items()}
            err.read(65536)
            return err.code, resp_headers, 0
        except urllib.error.URLError as err:
            raise Refusal(HTTP_TIMEOUT, f"network error connecting to destination: {redact_sensitive_text(str(err))}") from err

    def get_immutable_digest(
        self,
        key: str,
    ) -> tuple[ResultStatus, Optional[str], Optional[int], Optional[str], Optional[str], Optional[str]]:
        """Stream an immutable object from R2 into SHA-256 without retaining full bytes in memory."""
        request_headers: dict[str, str] = {}
        if classify_destination_key(key) == "immutable":
            request_headers["Range"] = f"bytes=0-{R2_READ_CHUNK_BYTES - 1}"
        hasher = hashlib.sha256()
        status, headers, received = self._send_get_into_hasher(key, hasher, headers=request_headers)
        ct = headers.get("content-type")
        cc = headers.get("cache-control")
        if status == 206:
            etag = headers.get("etag")
            if not etag or not etag.strip():
                return ResultStatus.MALFORMED_ETAG, None, None, None, ct, cc
            content_range = headers.get("content-range", "")
            try:
                unit_and_interval, total_text = content_range.split("/", 1)
                unit, interval = unit_and_interval.split(" ", 1)
                start_text, end_text = interval.split("-", 1)
                start = int(start_text)
                end = int(end_text)
                total = int(total_text)
            except (ValueError, TypeError):
                raise Refusal(HTTP_TRUNCATED_2XX, "malformed Content-Range in ranged GET")
            if unit != "bytes" or start != 0 or end < start or end >= total or received != end - start + 1:
                raise Refusal(HTTP_TRUNCATED_2XX, "incoherent Content-Range in ranged GET")
            offset = received
            while offset < total:
                range_end = min(offset + R2_READ_CHUNK_BYTES - 1, total - 1)
                part_status, part_headers, part_len = self._send_get_into_hasher(
                    key,
                    hasher,
                    headers={"Range": f"bytes={offset}-{range_end}", "If-Match": etag},
                )
                if part_status != 206:
                    return ResultStatus.INDETERMINATE, None, None, None, ct, cc
                if part_headers.get("etag") != etag:
                    return ResultStatus.INDETERMINATE, None, None, None, ct, cc
                expected_range = f"bytes {offset}-{range_end}/{total}"
                if part_headers.get("content-range", "") != expected_range or part_len != range_end - offset + 1:
                    raise Refusal(HTTP_TRUNCATED_2XX, "incoherent continuation in ranged GET")
                if part_headers.get("content-type") != ct or part_headers.get("cache-control") != cc:
                    return ResultStatus.INDETERMINATE, None, None, None, ct, cc
                offset += part_len
            return ResultStatus.OK, hasher.hexdigest(), total, etag, ct, cc
        if status == 416 and headers.get("content-range", "").strip() == "bytes */0":
            hasher = hashlib.sha256()
            status, headers, received = self._send_get_into_hasher(key, hasher, headers={})
            ct = headers.get("content-type")
            cc = headers.get("cache-control")
        if status == 200:
            etag = headers.get("etag")
            if not etag or not etag.strip():
                return ResultStatus.MALFORMED_ETAG, None, None, None, ct, cc
            return ResultStatus.OK, hasher.hexdigest(), received, etag, ct, cc
        if status == 404:
            return ResultStatus.ABSENT, None, None, None, ct, cc
        if status == 403:
            return ResultStatus.FORBIDDEN, None, None, None, ct, cc
        if status == 429:
            return ResultStatus.RATE_LIMITED, None, None, None, ct, cc
        if 300 <= status < 400:
            return ResultStatus.REDIRECT_REFUSED, None, None, None, ct, cc
        if 500 <= status < 600:
            return ResultStatus.SERVER_ERROR, None, None, None, ct, cc
        return ResultStatus.INDETERMINATE, None, None, None, ct, cc

    def _multipart(self, key: str, stream: BinaryIO, size: int, sha256: str,
                   content_type: str, cache: str) -> PutResult:
        """Upload to a private ID. R2 expires incomplete uploads after seven days."""
        metadata = {"Content-Type": content_type, "Cache-Control": cache}
        upload_id = None
        complete = False
        try:
            status, _, body = self._send_request("POST", key, headers=metadata, query={"uploads": ""})
            if status != 200:
                raise ValueError(f"initiation HTTP {status}")
            created = ET.fromstring(body)
            if created.tag.split("}")[-1] != "InitiateMultipartUploadResult":
                raise ValueError("invalid initiation response")
            ident = created.findtext("{*}UploadId")
            if not ident or not ident.strip():
                raise ValueError("missing upload ID")
            upload_id = {"uploadId": ident}

            def send(number: int, data: bytes) -> str:
                status, headers, _ = self._send_request(
                    "PUT", key, body=data, query={**upload_id, "partNumber": str(number)}
                )
                tag = headers.get("etag", "")
                if status != 200 or not tag.strip():
                    raise ValueError(f"part {number} HTTP {status} or missing ETag")
                return tag

            digest = hashlib.sha256()
            pending = deque()
            tags = []
            with ThreadPoolExecutor(WORKERS) as pool:
                for number, offset in enumerate(range(0, size, PART_SIZE), 1):
                    length = min(PART_SIZE, size - offset)
                    data = stream.read(length)
                    if len(data) != length:
                        raise ValueError("short source")
                    digest.update(data)
                    pending.append(pool.submit(send, number, data))
                    if len(pending) == WORKERS:
                        tags.append(pending.popleft().result())
                tags.extend(f.result() for f in pending)
            if stream.read(1) or digest.hexdigest() != sha256:
                raise ValueError("source changed during upload")

            manifest = ET.Element("CompleteMultipartUpload")
            for number, tag in enumerate(tags, 1):
                part = ET.SubElement(manifest, "Part")
                ET.SubElement(part, "PartNumber").text = str(number)
                ET.SubElement(part, "ETag").text = tag
            status, _, body = self._send_request(
                "POST", key, body=ET.tostring(manifest), query=upload_id,
                headers={"Content-Type": "application/xml", "If-None-Match": "*"},
            )
            if status == 412:
                return PutResult(status=ResultStatus.PRECONDITION_FAILED)
            if status != 200:
                raise ValueError(f"completion HTTP {status}")
            # A 200 may carry an Error document instead of a receipt.
            receipt = ET.fromstring(body)
            tag = receipt.findtext("{*}ETag")
            if receipt.tag.split("}")[-1] != "CompleteMultipartUploadResult" or not tag or not tag.strip():
                raise ValueError("unconfirmed completion")
            complete = True
            return PutResult(status=ResultStatus.OK, etag=tag)
        except Refusal as error:
            if error.name != HTTP_TIMEOUT:
                raise
            return PutResult(status=ResultStatus.INDETERMINATE, detail=str(error))
        except (OSError, HTTPException, ET.ParseError, ValueError) as error:
            return PutResult(status=ResultStatus.INDETERMINATE, detail=redact_sensitive_text(str(error)))
        finally:
            if upload_id and not complete:
                try:
                    status, _, _ = self._send_request("DELETE", key, query=upload_id)
                    if status not in (200, 204, 404):
                        logging.warning("Multipart abort for %s returned HTTP %d", key, status)
                except (OSError, HTTPException, Refusal, ValueError):
                    logging.warning("Multipart abort unconfirmed for %s", key)

    def put_if_absent_file(
        self,
        key: str,
        path: "os.PathLike[str] | str",
        sha256_digest: str,
        size_bytes: int,
        content_type: str,
        cache_control: str,
    ) -> PutResult:
        """Stream an immutable local file via conditional PUT (If-None-Match: *) without full buffering."""
        if size_bytes > MULTIPART_THRESHOLD:
            with open(path, "rb") as stream:
                return self._multipart(key, stream, size_bytes, sha256_digest, content_type, cache_control)
        req_headers = {
            "Content-Type": content_type,
            "Cache-Control": cache_control,
            "If-None-Match": "*",
            "Content-Length": str(size_bytes),
            "x-amz-content-sha256": sha256_digest,
        }
        self._admit_request("PUT", key, req_headers)
        url = self._make_url(key)
        signed_headers = compute_sigv4_headers(
            method="PUT",
            url=url,
            headers=req_headers,
            body=b"",
            region=self.config.region,
            service="s3",
            access_key=self.config.access_key_id or "",
            secret_key=self.config.secret_access_key or "",
            session_token=self.config.session_token,
        )
        try:
            with open(path, "rb") as stream:
                if os.fstat(stream.fileno()).st_size != size_bytes:
                    return PutResult(
                        status=ResultStatus.INDETERMINATE,
                        detail=f"upload file size changed before PUT: {path}",
                    )
                req = urllib.request.Request(url, data=stream, headers=signed_headers, method="PUT")
                try:
                    with self.opener.open(req, timeout=R2_REQUEST_TIMEOUT_SECONDS) as resp:
                        status = resp.status
                        if 300 <= status < 400:
                            raise Refusal(HTTP_3XX, f"HTTP redirect {status} refused")
                        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                        resp.read()
                except urllib.error.HTTPError as err:
                    if 300 <= err.code < 400:
                        raise Refusal(HTTP_3XX, f"HTTP redirect {err.code} refused to prevent credential leakage")
                    status = err.code
                    resp_headers = {k.lower(): v for k, v in err.headers.items()}
                    err.read()
                except urllib.error.URLError as err:
                    return PutResult(
                        status=ResultStatus.INDETERMINATE,
                        detail=f"network error connecting to destination: {redact_sensitive_text(str(err))}",
                    )
        except OSError as err:
            return PutResult(status=ResultStatus.INDETERMINATE, detail=f"failed reading upload file: {err}")
        if status in (200, 201, 204):
            etag = resp_headers.get("etag")
            if not etag or not etag.strip():
                return PutResult(status=ResultStatus.MALFORMED_ETAG, detail="missing or empty ETag in PUT response")
            return PutResult(status=ResultStatus.OK, etag=etag)
        if status == 412:
            return PutResult(status=ResultStatus.PRECONDITION_FAILED, detail="412 object already exists")
        if status == 403:
            return PutResult(status=ResultStatus.FORBIDDEN, detail="403 Forbidden")
        if status == 429:
            return PutResult(status=ResultStatus.RATE_LIMITED, detail="429 Rate Limited")
        if 300 <= status < 400:
            return PutResult(status=ResultStatus.REDIRECT_REFUSED, detail=f"HTTP {status} redirect")
        if 500 <= status < 600:
            return PutResult(status=ResultStatus.SERVER_ERROR, detail=f"HTTP {status}")
        return PutResult(status=ResultStatus.INDETERMINATE, detail=f"HTTP {status}")

    def put_if_absent(
        self,
        key: str,
        body: bytes,
        content_type: str,
        cache_control: str,
    ) -> PutResult:
        if len(body) > MULTIPART_THRESHOLD:
            return self._multipart(key, io.BytesIO(body), len(body), hashlib.sha256(body).hexdigest(),
                                   content_type, cache_control)
        headers = {
            "Content-Type": content_type,
            "Cache-Control": cache_control,
            "If-None-Match": "*",
        }
        try:
            status, resp_headers, _ = self._send_request("PUT", key, body=body, headers=headers)
        except Refusal as err:
            if err.name == HTTP_TIMEOUT:
                # A transport failure during PUT may have occurred after R2 committed.
                # Preserve ambiguity for the publisher's authoritative re-read.
                return PutResult(status=ResultStatus.INDETERMINATE, detail=str(err))
            raise
        if status in (200, 201, 204):
            etag = resp_headers.get("etag")
            if not etag or not etag.strip():
                return PutResult(status=ResultStatus.MALFORMED_ETAG, detail="missing or empty ETag in PUT response")
            return PutResult(status=ResultStatus.OK, etag=etag)
        if status == 412:
            return PutResult(status=ResultStatus.PRECONDITION_FAILED, detail="412 object already exists")
        if status == 403:
            return PutResult(status=ResultStatus.FORBIDDEN, detail="403 Forbidden")
        if status == 429:
            return PutResult(status=ResultStatus.RATE_LIMITED, detail="429 Rate Limited")
        if 300 <= status < 400:
            return PutResult(status=ResultStatus.REDIRECT_REFUSED, detail=f"HTTP {status} redirect")
        if 500 <= status < 600:
            return PutResult(status=ResultStatus.SERVER_ERROR, detail=f"HTTP {status}")
        return PutResult(status=ResultStatus.INDETERMINATE, detail=f"HTTP {status}")

    def compare_and_swap(
        self,
        key: str,
        body: bytes,
        expected_etag: str,
        content_type: str,
        cache_control: str,
    ) -> CasResult:
        headers = {
            "Content-Type": content_type,
            "Cache-Control": cache_control,
        }
        if expected_etag in ("", "*", None):
            headers["If-None-Match"] = "*"
        else:
            headers["If-Match"] = expected_etag

        try:
            status, resp_headers, _ = self._send_request("PUT", key, body=body, headers=headers)
        except Refusal as err:
            if err.name == HTTP_TIMEOUT:
                return CasResult(status=ResultStatus.INDETERMINATE, detail=str(err))
            raise
        if status in (200, 201, 204):
            etag = resp_headers.get("etag")
            if not etag or not entertain_etag(etag):
                return CasResult(status=ResultStatus.MALFORMED_ETAG, detail="missing or empty ETag in CAS response")
            return CasResult(status=ResultStatus.OK, etag=etag)
        if status == 412:
            return CasResult(status=ResultStatus.PRECONDITION_FAILED, detail="412 CAS precondition failed")
        if status == 403:
            return CasResult(status=ResultStatus.FORBIDDEN, detail="403 Forbidden")
        if status == 429:
            return CasResult(status=ResultStatus.RATE_LIMITED, detail="429 Rate Limited")
        if 300 <= status < 400:
            return CasResult(status=ResultStatus.REDIRECT_REFUSED, detail=f"HTTP {status} redirect")
        if 500 <= status < 600:
            return CasResult(status=ResultStatus.SERVER_ERROR, detail=f"HTTP {status}")
        return CasResult(status=ResultStatus.INDETERMINATE, detail=f"HTTP {status}")


def entertain_etag(etag: Optional[str]) -> bool:
    return bool(etag and etag.strip())
