# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

"""The shortened form of one language's installer text."""

import os
from pathlib import Path
import subprocess
import sys
import unittest

from solstone_platform.installer_strings import QUALIFIED_LOCALES, pack_language, read_catalog, fresh_locale_messages, ENGLISH_CATALOG
from solstone_platform.packed_text import CAPACITY, CODES, GROUP, LEADS, RECORD, RESERVED, WORD, pack_text, unpack_text

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPackedText(unittest.TestCase):
    def test_text_reads_back(self):
        for text in (
            "",
            "short",
            RECORD.join(["", "one", "", "two"]),
            "aaaaaaaaaaaaaaaaaaaaaaa",
            RECORD.join(["the journal is ready"] * 40),
            RECORD.join(["సోల్‌స్టోన్ జర్నల్ సిద్ధంగా ఉంది\n"] * 40),
            "it's `x` $(x) * ? [a] \\ \" % # " * 9,
        ):
            with self.subTest(text=text[:20]):
                self.assertEqual(unpack_text(pack_text(text)), text)

    def test_repeated_text_gets_shorter_and_records_stay_apart(self):
        text = RECORD.join(["the journal is ready"] * 40)
        packed = pack_text(text)
        self.assertLess(len(packed), len(text) // 3)
        self.assertEqual(packed.count(RECORD), text.count(RECORD) + 1)

    def test_text_with_a_reserved_character_is_refused(self):
        for char in sorted(RESERVED):
            with self.assertRaises(ValueError):
                pack_text(f"a{char}b")

    def test_the_marks_are_distinct_and_safe_in_a_quoted_shell_string(self):
        marks = LEADS + CODES + RECORD + WORD + GROUP
        self.assertEqual(len(set(marks)), len(marks))
        self.assertTrue(marks.isascii())
        self.assertTrue(set("'\\*?[]\n\x00\x01\x7f").isdisjoint(marks))

    def test_every_language_stays_within_the_piece_list_and_well_under_half(self):
        english = read_catalog(REPO_ROOT / ENGLISH_CATALOG)
        plain = packed = 0
        for locale in QUALIFIED_LOCALES:
            text = pack_language(sorted(english), fresh_locale_messages(REPO_ROOT, locale, english), english)
            short = pack_text(text)
            listed = short.partition(RECORD)[0]
            self.assertLessEqual(listed.count(WORD) + listed.count(GROUP) + 1, CAPACITY, locale)
            plain += len(text.encode("utf-8"))
            packed += len(short.encode("utf-8"))
        self.assertLess(packed * 2, plain)

    def test_every_builder_writes_the_same_bytes(self):
        code = (
            "import hashlib;from solstone_platform.packed_text import pack_text;"
            "print(hashlib.sha256(pack_text('\\x1c'.join(f'the journal {n % 7} is ready, {n % 3} left' for n in range(90))).encode()).hexdigest())"
        )
        seen = {
            subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, check=True,
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONHASHSEED": seed},
            ).stdout
            for seed in ("0", "1", "4242")
        }
        self.assertEqual(len(seen), 1)


if __name__ == "__main__":
    unittest.main()
