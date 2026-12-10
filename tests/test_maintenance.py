"""Regression tests for the source CLI and standalone maintenance companion."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from oryvia_science import maintenance
from oryvia_science._core import runscope


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.state = self.root / "state"
        self.store = self.state / "cache" / ("a" * 32)
        self.store.mkdir(parents=True)
        (self.store / "meta.json").write_text(json.dumps({"schema":"oryvia.genotype_store.v2"}))
        (self.store / "genotypes.bin").write_bytes(b"synthetic cached data")

    def clean(self, apply):
        with contextlib.redirect_stdout(io.StringIO()):
            return maintenance.maintain("clean", self.state, None, apply)

    def test_preview_removal_and_repeat_preserve_other_files(self):
        study = self.state / "cache" / "notes.tsv"
        study.write_bytes(b"keep")
        self.clean(False)
        self.assertTrue(self.store.exists())
        self.clean(True)
        self.assertFalse(self.store.exists())
        self.clean(True)
        self.assertEqual(study.read_bytes(), b"keep")

    def test_active_analysis_blocks_shared_cache_removal(self):
        active = self.state / "tmp" / f"run-{os.getpid()}-01234567"
        active.mkdir(parents=True)
        (active / "owner.json").write_text(json.dumps({"pid":os.getpid(),"command":"effects"}))
        with self.assertRaisesRegex(ValueError, "running"):
            self.clean(True)
        self.assertTrue(self.store.is_dir())

    def test_malformed_owner_preserved_on_normal_start(self):
        foreign = self.state / "tmp" / "run-2147483647-01234567"
        foreign.mkdir(parents=True)
        sentinel = foreign / "study.tsv"
        sentinel.write_bytes(b"keep")
        (foreign / "owner.json").write_text('{"pid":0}')
        self.assertEqual(runscope.sweep(self.state), [])
        self.assertTrue(sentinel.exists())

    @unittest.skipUnless(sys.platform == "linux", "Linux symlinks and flock")
    def test_symlink_and_active_directory_lock(self):
        study = self.root / "study.tsv"
        study.write_text("keep")
        binary = self.store / "genotypes.bin"
        binary.unlink()
        binary.symlink_to(study)
        with self.assertRaisesRegex(ValueError, "Linked"):
            self.clean(True)
        with maintenance.directory_lock(self.state, exclusive=False):
            with self.assertRaisesRegex(ValueError, "using"):
                self.clean(True)
        self.assertEqual(study.read_text(), "keep")
