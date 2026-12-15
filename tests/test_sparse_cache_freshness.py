import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data_loader.load_data import CustomDataset


class SparseCacheFreshnessTests(unittest.TestCase):
    def test_source_mtime_change_invalidates_cached_sparse_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            image_dir.mkdir()
            source = image_dir / "sample.npy"
            np.save(source, np.ones((8, 8), dtype=np.float32))
            records = root / "records.txt"
            records.write_text("sample.npy\n", encoding="utf-8")
            dataset = CustomDataset(str(records), str(image_dir))

            first = dataset.get_dataset(max_zero_frac=0.5, verbose=False)
            self.assertEqual(first.image_paths, [str(source)])

            np.save(source, np.zeros((8, 8), dtype=np.float32))
            stat = source.stat()
            os.utime(
                source,
                ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000),
            )

            second = dataset.get_dataset(max_zero_frac=0.5, verbose=False)

            self.assertEqual(second.image_paths, [])

    def test_cache_fingerprint_changes_with_record_contents_not_mtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            image_dir.mkdir()
            np.save(image_dir / "sample.npy", np.ones((8, 8), dtype=np.float32))
            records = root / "records.txt"
            records.write_text("sample.npy\n", encoding="utf-8")
            dataset = CustomDataset(str(records), str(image_dir))
            original_stat = records.stat()
            first = dataset._sparse_cache_signature([str(image_dir / "sample.npy")])

            records.write_text(" sample.npy\n", encoding="utf-8")
            os.utime(
                records,
                ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
            )

            second = dataset._sparse_cache_signature([str(image_dir / "sample.npy")])

            self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
