"""Standard-library checks; no NumPy, torch or Fortran import is required."""
from pathlib import Path
import errno
import os
import tempfile
import unittest
from unittest.mock import patch
import storage_safe as subject


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.dest = self.root / "dest"
        self.source.write_bytes(b"immutable physics resource")

    def test_source_missing_does_not_create_destination(self):
        with self.assertRaises(FileNotFoundError):
            subject.resource_symlink(self.root / "missing", self.dest)
        self.assertFalse(self.dest.exists())

    def test_source_directory_rejected(self):
        with self.assertRaises(FileNotFoundError):
            subject.resource_symlink(self.root, self.dest)

    def test_partial_existing_destination_retained_and_rejected(self):
        self.dest.write_bytes(b"partial")
        with self.assertRaises(FileExistsError):
            subject.resource_symlink(self.source, self.dest)
        self.assertEqual(self.dest.read_bytes(), b"partial")
        self.assertEqual(self.source.read_bytes(), b"immutable physics resource")

    def test_symlink_failure_never_creates_copy(self):
        with patch.object(Path, "symlink_to", side_effect=OSError(errno.ENOSPC, "full")):
            with self.assertRaisesRegex(OSError, "copying is DISABLED"):
                subject.resource_symlink(self.source, self.dest)
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.source.stat().st_nlink, 1)

    def test_no_hardlink_or_copy_fallback(self):
        with patch.object(Path, "symlink_to") as create, patch.object(os, "link") as link:
            subject.resource_symlink(self.source, self.dest)
        create.assert_called_once_with(self.source.resolve())
        link.assert_not_called()

    def test_existing_hardlink_is_safe_without_new_link(self):
        try:
            os.link(self.source, self.dest)
        except PermissionError:
            if os.name == "nt":
                self.skipTest("Windows sandbox denies hardlinks; Linux tests cover this check")
            raise
        count = self.source.stat().st_nlink
        subject.resource_symlink(self.source, self.dest)
        self.assertEqual(self.source.stat().st_nlink, count)

    def test_existing_shared_file_branch(self):
        self.dest.write_bytes(b"stand-in for shared inode")
        with patch.object(os.path, "samefile", return_value=True), patch.object(Path, "symlink_to") as create:
            subject.resource_symlink(self.source, self.dest)
        create.assert_not_called()

    def test_source_guard_rejects_changes(self):
        expected = {"source": subject.digest(self.source)}
        with patch.object(subject, "EXPECTED", expected):
            subject.verify_sources(self.root)
            self.source.write_bytes(b"changed source")
            with self.assertRaisesRegex(RuntimeError, "Source differs"):
                subject.verify_sources(self.root)

    def test_quarantine_only_invalid_lock_preserves_results(self):
        collections = self.root / "runs/production_120s_no_search_v5/collections"
        case = collections / "000/train/case120_031700"
        case.mkdir(parents=True)
        broken = case / "collection.lock"
        broken.write_bytes(b"")
        checkpoint = case / "checkpoint.json"
        checkpoint.write_bytes(b'{"retained":"unchanged"}')
        valid_dir = collections / "000/test/case120_000001"
        valid_dir.mkdir(parents=True)
        valid = valid_dir / "collection.lock"
        valid_bytes = b'{"pid":123,"host":"original","token":"abc"}'
        valid.write_bytes(valid_bytes)
        rows = subject.quarantine_invalid_locks(self.root)
        self.assertEqual(len(rows), 1)
        self.assertFalse(broken.exists())
        self.assertEqual(Path(rows[0]["backup"]).read_bytes(), b"")
        self.assertEqual(valid.read_bytes(), valid_bytes)
        self.assertEqual(checkpoint.read_bytes(), b'{"retained":"unchanged"}')
        self.assertEqual(subject.quarantine_invalid_locks(self.root), [])

    def test_truncated_lock_backed_up_byte_for_byte(self):
        case = self.root / "runs/production_120s_no_search_v5/collections/000/validation/case120_031701"
        case.mkdir(parents=True)
        original = b'{"pid":'
        (case / "collection.lock").write_bytes(original)
        rows = subject.quarantine_invalid_locks(self.root)
        self.assertEqual(Path(rows[0]["backup"]).read_bytes(), original)

    def test_real_symlink_readback(self):
        try:
            self.dest.symlink_to(self.source)
        except OSError as error:
            if os.name == "nt" and getattr(error, "winerror", None) == 1314:
                self.skipTest("Windows privilege missing; Linux --check performs real symlink probe")
            raise
        subject.resource_symlink(self.source, self.dest)
        self.assertTrue(self.dest.is_symlink())
        self.assertEqual(self.dest.read_bytes(), self.source.read_bytes())
        self.assertEqual(self.source.stat().st_nlink, 1)


if __name__ == "__main__":
    unittest.main()
