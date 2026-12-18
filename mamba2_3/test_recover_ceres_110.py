import errno
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import recover_ceres_110 as recovery


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        # Linux 110 has a full root filesystem; keep tiny test fixtures in RAM.
        temp_base = Path("/dev/shm") if os.name == "posix" else Path(__file__).parent
        self.temp = tempfile.TemporaryDirectory(dir=temp_base)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / recovery.NAME
        self.source.write_bytes(b"original CERES test bytes")
        self.collections = self.root / "collections"
        self.work = self.collections / "000/train/case/native_dtm/session"
        self.work.mkdir(parents=True)
        self.path = self.work / recovery.NAME

    def test_check_only_preserves_duplicate_and_episode(self):
        self.path.write_bytes(self.source.read_bytes())
        episode = self.work.parents[1] / "episode.npz"
        episode.write_bytes(b"completed episode")
        result = recovery.recover(self.source, self.collections)
        self.assertEqual(result["matched"], 1)
        self.assertEqual(result["replaced"], 0)
        self.assertEqual(episode.read_bytes(), b"completed episode")
        self.assertEqual(self.path.read_bytes(), self.source.read_bytes())

    def test_incomplete_and_same_size_mismatch_retained(self):
        for value in (b"partial", b"x" * self.source.stat().st_size):
            self.path.write_bytes(value)
            result = recovery.recover(self.source, self.collections, apply=True)
            self.assertEqual(result["mismatch"], 1)
            self.assertEqual(self.path.read_bytes(), value)

    def test_hardlink_retained(self):
        try:
            os.link(self.source, self.path)
        except OSError as error:
            if os.name == "nt":
                self.skipTest(f"Host does not permit real hardlinks: {error}")
            raise
        result = recovery.recover(self.source, self.collections, apply=True)
        self.assertEqual(result["shared"], 1)
        self.assertTrue(os.path.samefile(self.source, self.path))

    def test_other_directories_excluded(self):
        unrelated = self.collections / recovery.NAME
        unrelated.write_bytes(self.source.read_bytes())
        self.assertEqual(list(recovery.candidates(self.collections)), [])

    def duplicate_info(self):
        self.path.write_bytes(self.source.read_bytes())
        return self.path.lstat(), self.source.stat()

    def test_permission_error_preserves_copy(self):
        info, source_info = self.duplicate_info()
        with patch.object(recovery, "create_link", side_effect=OSError(errno.EACCES, "denied")):
            with self.assertRaises(OSError):
                recovery.replace_duplicate(self.source, self.path, info, source_info)
        self.assertEqual(self.path.read_bytes(), self.source.read_bytes())

    def test_changed_candidate_preserved(self):
        info, source_info = self.duplicate_info()
        self.path.write_bytes(b"new contents")
        with self.assertRaises(RuntimeError):
            recovery.replace_duplicate(self.source, self.path, info, source_info)
        self.assertEqual(self.path.read_bytes(), b"new contents")

    def test_enospc_fallback_control_flow(self):
        info, source_info = self.duplicate_info()
        calls = []

        def fake_link(target, destination):
            calls.append(destination)
            if len(calls) == 1:
                raise OSError(errno.ENOSPC, "full disk")
            self.assertFalse(destination.exists())
            destination.write_text(target)  # Test control flow; not a symlink test.

        with patch.object(recovery, "create_link", side_effect=fake_link):
            recovery.replace_duplicate(self.source, self.path, info, source_info)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1], self.path)
        self.assertEqual(self.source.read_bytes(), b"original CERES test bytes")

    def test_enospc_then_failure_preserves_original(self):
        info, source_info = self.duplicate_info()
        with patch.object(recovery, "create_link", side_effect=[
                OSError(errno.ENOSPC, "full disk"), OSError(errno.EACCES, "denied")]):
            with self.assertRaisesRegex(RuntimeError, "original is intact"):
                recovery.replace_duplicate(self.source, self.path, info, source_info)
        self.assertEqual(self.source.read_bytes(), b"original CERES test bytes")

    def test_real_symlink_replacement_and_repeat(self):
        probe = self.root / "link_probe"
        try:
            probe.symlink_to(self.source)
        except OSError as error:
            if os.name == "nt":
                self.skipTest(f"Host does not permit real symlinks: {error}")
            raise
        self.path.write_bytes(self.source.read_bytes())
        result = recovery.recover(self.source, self.collections, apply=True)
        self.assertEqual(result["replaced"], 1)
        self.assertTrue(self.path.is_symlink())
        self.assertEqual(self.path.read_bytes(), self.source.read_bytes())
        repeated = recovery.recover(self.source, self.collections, apply=True)
        self.assertEqual(repeated["symlink"], 1)
        self.assertEqual(repeated["replaced"], 0)


if __name__ == "__main__":
    unittest.main()
