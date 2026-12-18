"""Regresi pembacaan path manifest lintas platform; tanpa training."""
from pathlib import PurePosixPath, PureWindowsPath
import unittest

from verify_weight_sensitivity import manifest_path


class ManifestPathTests(unittest.TestCase):
    def test_legacy_and_portable_separators_on_both_platforms(self):
        for name in (
            r"artifacts\reviewer_checks_cpu_20261215\test_sequence_ids.csv",
            "artifacts/reviewer_checks_cpu_20261215/test_sequence_ids.csv",
            r"artifacts\reviewer_checks_cpu_20261215/test_sequence_ids.csv",
        ):
            for root in (PurePosixPath("/review/bundle"), PureWindowsPath(r"C:\review\bundle")):
                with self.subTest(name=name, root=root):
                    expected = root / "artifacts" / "reviewer_checks_cpu_20261215" / "test_sequence_ids.csv"
                    self.assertEqual(manifest_path(root, name), expected)

    def test_root_level_file_and_spaces(self):
        root = PurePosixPath("/review/my bundle")
        self.assertEqual(manifest_path(root, "weight_sensitivity.py"), root / "weight_sensitivity.py")
        self.assertEqual(manifest_path(root, r"input data\split file.csv"),
                         root / "input data" / "split file.csv")


if __name__ == "__main__":
    unittest.main()
