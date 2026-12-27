# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

from solstone_platform.cli import main, read_passphrase_file
from solstone_platform.refusals import PASSPHRASE_SOURCE_INVALID, Refusal


class TestPassphraseFile(unittest.TestCase):
    def test_reads_one_private_line(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "key.pass"
            path.write_text("correct horse battery staple\n", encoding="utf-8")
            os.chmod(path, 0o600)
            self.assertEqual(read_passphrase_file(path), "correct horse battery staple")

    def test_refuses_group_readable_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "key.pass"
            path.write_text("secret\n", encoding="utf-8")
            os.chmod(path, 0o640)
            with self.assertRaises(Refusal) as ctx:
                read_passphrase_file(path)
            self.assertEqual(ctx.exception.name, PASSPHRASE_SOURCE_INVALID)

    def test_refuses_multiple_lines(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "key.pass"
            path.write_text("first\nsecond\n", encoding="utf-8")
            os.chmod(path, 0o600)
            with self.assertRaises(Refusal) as ctx:
                read_passphrase_file(path)
            self.assertEqual(ctx.exception.name, PASSPHRASE_SOURCE_INVALID)

    def test_refuses_symlink(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            real_path = Path(tmp_dir) / "real.pass"
            link_path = Path(tmp_dir) / "link.pass"
            real_path.write_text("secret\n", encoding="utf-8")
            os.chmod(real_path, 0o600)
            link_path.symlink_to(real_path)
            with self.assertRaises(Refusal) as ctx:
                read_passphrase_file(link_path)
            self.assertEqual(ctx.exception.name, PASSPHRASE_SOURCE_INVALID)

    def test_refuses_oversized_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "key.pass"
            path.write_bytes(b"x" * 4097)
            os.chmod(path, 0o600)
            with self.assertRaises(Refusal) as ctx:
                read_passphrase_file(path)
            self.assertEqual(ctx.exception.name, PASSPHRASE_SOURCE_INVALID)


class TestPackageLauncher(unittest.TestCase):
    def test_refusal_reaches_the_process_exit(self):
        argv = ["solstone_platform", "prepare-recut", "--version", "2.0.6-r2",
                "--replace", "desktop=2.0.38", "--replace", "desktop=2.0.39", "--out", "unused"]
        with patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
            runpy.run_module("solstone_platform", run_name="__main__")
        self.assertEqual(result.exception.code, 1)


class TestProductionCliGate(unittest.TestCase):
    def test_explicit_production_pin_still_requires_ack(self):
        repo_root = Path(__file__).parent.parent
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            result = main([
                "sign",
                "--manifest", str(repo_root / "examples" / "platform.json"),
                "--secret-key", str(repo_root / "missing.key"),
                "--platform-pub", str(repo_root / "pins" / "platform.pub"),
            ])
        self.assertEqual(result, 1)
        self.assertIn("--acknowledge-production required", stderr.getvalue())

    def test_publish_rejects_platform_pub_flag(self):
        repo_root = Path(__file__).parent.parent
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            with self.assertRaises(SystemExit):
                main([
                    "publish",
                    "--manifest", str(repo_root / "examples" / "platform.json"),
                    "--signature", str(repo_root / "examples" / "platform.json"),
                    "--journal-dir", str(repo_root / "testdata" / "native" / "journal-v2"),
                    "--desktop-dir", str(repo_root / "testdata" / "native" / "desktop" / "2.0.3"),
                    "--platform-pub", str(repo_root / "pins" / "platform.pub"),
                ])
        self.assertIn("unrecognized arguments: --platform-pub", stderr.getvalue())

    def test_publish_rejects_skip_signature_flag(self):
        repo_root = Path(__file__).parent.parent
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            with self.assertRaises(SystemExit):
                main([
                    "publish",
                    "--manifest", str(repo_root / "examples" / "platform.json"),
                    "--signature", str(repo_root / "examples" / "platform.json"),
                    "--journal-dir", str(repo_root / "testdata" / "native" / "journal-v2"),
                    "--desktop-dir", str(repo_root / "testdata" / "native" / "desktop" / "2.0.3"),
                    "--skip-signature",
                ])
        self.assertIn("unrecognized arguments: --skip-signature", stderr.getvalue())

    def test_publish_help_has_no_skip_signature(self):
        stdout = io.StringIO()
        from contextlib import redirect_stdout
        with redirect_stdout(stdout):
            with self.assertRaises(SystemExit):
                main(["publish", "--help"])

    def test_publish_requires_ack_and_env(self):
        repo_root = Path(__file__).parent.parent
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            result = main([
                "publish",
                "--manifest", str(repo_root / "examples" / "platform.json"),
                "--signature", str(repo_root / "examples" / "platform.json"),
                "--journal-dir", str(repo_root / "testdata" / "native" / "journal-v2"),
                "--desktop-dir", str(repo_root / "testdata" / "native" / "desktop" / "2.0.3"),
            ])
        self.assertEqual(result, 1)
        self.assertIn("--acknowledge-production required", stderr.getvalue())

    def test_cli_generate_desktop_minimum_enforcement(self):
        from unittest.mock import patch
        from tools.fixture_builder import build_tiny_natives
        repo_root = Path(__file__).parent.parent
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp_str:
            tmp = Path(tmp_str)
            pinset_old, dirs_old = build_tiny_natives(tmp / "natives_old", desktop_version="2.0.36")
            out_old = tmp / "out_old.json"
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                with patch("solstone_platform.cli.embedded_pins", return_value=pinset_old):
                    res_old = main([
                        "generate",
                        "--lane", "release",
                        "--created-unix", "1700000000",
                        "--journal-origin", "https://updates.solstone.app",
                        "--journal-dir", str(dirs_old["journal"]),
                        "--desktop-dir", str(dirs_old["desktop"]),
                        "--platform-key-id", "0123456789ABCDEF",
                        "--source-commit", "3075c36b12fad469d4c9c0ab4555908fe8ecca1b",
                        "--out", str(out_old),
                    ])
            self.assertEqual(res_old, 1)
            self.assertIn("older than terminal capture desktop minimum 2.0.37", stderr.getvalue())

            pinset_new, dirs_new = build_tiny_natives(tmp / "natives_new", desktop_version="2.0.37")
            out_new = tmp / "out_new.json"
            with patch("solstone_platform.cli.embedded_pins", return_value=pinset_new):
                res_new = main([
                    "generate",
                    "--lane", "release",
                    "--created-unix", "1700000000",
                    "--journal-origin", "https://updates.solstone.app",
                    "--journal-dir", str(dirs_new["journal"]),
                    "--desktop-dir", str(dirs_new["desktop"]),
                    "--platform-key-id", "0123456789ABCDEF",
                    "--source-commit", "3075c36b12fad469d4c9c0ab4555908fe8ecca1b",
                    "--out", str(out_new),
                ])
            self.assertEqual(res_new, 0)
            self.assertTrue(out_new.exists())


if __name__ == "__main__":
    unittest.main()
