# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

import hashlib
import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
import xml.etree.ElementTree as ET

from solstone_platform import r2
from solstone_platform.destination import ResultStatus
from solstone_platform.publish import _claim_immutable_object
from solstone_platform.refusals import Refusal


class Response(io.BytesIO):
    status = 200

    def __init__(self, body=b"", **headers):
        super().__init__(body)
        self.headers = headers


class Multipart(unittest.TestCase):
    key = "solstone/staging/2.0.3/archive.tar.gz"
    data = b"aaaabbbbcc"

    def setUp(self):
        self.dest = r2.R2Destination(r2.R2Config("https://example.invalid", "bucket"))
        self.dest.opener = self
        self.parts = {}
        self.completed = self.aborted = 0
        self.error = None
        self.barrier = threading.Barrier(3, timeout=5)
        self.enterContext(patch.multiple(r2, MULTIPART_THRESHOLD=8, PART_SIZE=4))

    def open(self, req, timeout):
        url = urlsplit(req.full_url)
        self.assertEqual(url.path, "/bucket/" + self.key)
        query = parse_qs(url.query, keep_blank_values=True)
        if query == {"uploads": [""]}:
            self.assertEqual(req.method, "POST")
            self.assertEqual(req.get_header("Content-type"), "application/gzip")
            self.assertEqual(req.get_header("Cache-control"), "immutable")
            return Response(b'<InitiateMultipartUploadResult xmlns="urn:test">'
                            b'<UploadId>id+/=</UploadId></InitiateMultipartUploadResult>')
        self.assertEqual(query.pop("uploadId"), ["id+/="])
        if req.method == "PUT":
            number = query.pop("partNumber")[0]
            self.assertFalse(query)
            self.barrier.wait()
            if self.error == "part" and number == "2":
                raise OSError("part refused")
            self.parts[number] = req.data
            return Response(etag='"part-' + number + '"')
        self.assertFalse(query)
        if req.method == "DELETE":
            self.aborted += 1
            if self.error == "lost":
                raise OSError("no such upload")
            return Response()
        self.assertEqual(req.method, "POST")
        self.assertEqual(req.get_header("If-none-match"), "*")
        self.assertIn("if-none-match", req.get_header("Authorization"))
        self.completed += 1
        parts = ET.fromstring(req.data)
        self.assertEqual([p.findtext("PartNumber") for p in parts], ["1", "2", "3"])
        self.assertEqual([p.findtext("ETag") for p in parts], ['"part-1"', '"part-2"', '"part-3"'])
        self.assertEqual(b"".join(self.parts[p.findtext("PartNumber")] for p in parts), self.data)
        if self.error == "lost":
            raise URLError("response lost")
        if self.error == "embedded":
            return Response(b"<Error><Code>InvalidPart</Code></Error>")
        if self.error == "race":
            response = Response()
            response.status = 412
            return response
        return Response(b'<CompleteMultipartUploadResult xmlns="urn:test">'
                        b'<ETag>"final"</ETag></CompleteMultipartUploadResult>')

    def put(self):
        return self.dest.put_if_absent(self.key, self.data, "application/gzip", "immutable")

    def test_parallel_parts_for_bytes_and_files(self):
        self.assertEqual(self.put().etag, '"final"')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive"
            path.write_bytes(self.data)
            def put():
                return self.dest.put_if_absent_file(self.key, path, hashlib.sha256(self.data).hexdigest(),
                                                    len(self.data), "application/gzip", "immutable")
            self.assertTrue(put().is_ok())
            path.write_bytes(self.data[::-1])
            self.assertEqual(put().status, ResultStatus.INDETERMINATE)
        self.assertEqual((self.completed, self.aborted), (2, 1))

    def test_failures_abort_only_this_upload(self):
        for failure in ("part", "lost", "embedded", "race"):
            self.error = failure
            expected = ResultStatus.PRECONDITION_FAILED if failure == "race" else ResultStatus.INDETERMINATE
            self.assertEqual(self.put().status, expected)
        self.assertEqual((self.completed, self.aborted), (3, 4))

    def test_existing_and_racing_objects_are_checked(self):
        self.error = "race"
        def claim():
            _claim_immutable_object(self.dest, self.key, self.data, "application/gzip", "immutable")
        ok = (ResultStatus.OK, hashlib.sha256(self.data).hexdigest(), len(self.data), '"t"', None, None)
        missing = (ResultStatus.ABSENT,) + (None,) * 5
        with patch.object(self.dest, "get_immutable_digest", side_effect=[missing, ok, ok]):
            claim()
            claim()
        self.assertEqual(self.completed, 1)
        with patch.object(self.dest, "get_immutable_digest", side_effect=[missing, (ResultStatus.OK, "bad", *ok[2:])]):
            with self.assertRaises(Refusal):
                claim()

    def test_no_unconditional_write_or_pointer(self):
        for method, key, query in [
            ("PUT", self.key, None), ("DELETE", self.key, None),
            ("DELETE", self.key, {"uploadId": ""}),
            ("POST", self.key, {"uploadId": "id"}),
            ("POST", "solstone/staging/latest", {"uploads": ""}),
            ("PUT", self.key, {"uploadId": "id", "partNumber": "0"}),
        ]:
            with self.assertRaises(Refusal):
                self.dest._send_request(method, key, query=query)
