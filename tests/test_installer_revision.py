# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

import unittest

from check_installer_revision import check_revision


class InstallerRevisionTests(unittest.TestCase):
    def test_revision_covers_template(self):
        check_revision(1, 2, 2, False)
        check_revision(1, 2, 3, True)
        with self.assertRaisesRegex(ValueError, "changed"):
            check_revision(1, 2, 2, True)

    def test_reject_rollback_or_reused_revision(self):
        for previous, baseline, current in [(2, 1, 1), (2, 1, 2), (1, 2, 1), (2, 2, 2), (1, 2, 0)]:
            with self.subTest(previous=previous, baseline=baseline, current=current):
                with self.assertRaisesRegex(ValueError, "increase"):
                    check_revision(previous, baseline, current, False)
