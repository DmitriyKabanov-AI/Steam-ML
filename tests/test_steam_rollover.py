"""Filesystem-only tests of advancing a Steam cutoff without losing work."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import steam_client, sync_steam_reviews as sync, run_steam_refresh as refresh


class SteamRollover(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.base = root / "steam_update"
        self.work = self.base / "2026-12-16"
        self.work.mkdir(parents=True)
        self.state = root / "state"
        for module, name, value in (
            (sync, "BASE", self.base),
            (steam_client, "STATE", self.state),
            (steam_client, "guard", lambda *_: 10**12),
        ):
            mock = patch.object(module, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_closed_windows_survive_incomplete_workspace(self):
        (self.work / "manifest.json").write_text(json.dumps({
            "full_rescan": True, "queue_games": 4,
        }))
        (self.work / "probe.json").write_text(json.dumps({"verified": [{}, {}]}))
        with sqlite3.connect(self.work / "counts.sqlite") as db:
            db.execute("""CREATE TABLE queue(app_id INTEGER PRIMARY KEY,
                start_ts INTEGER, end_ts INTEGER, n_reviews INTEGER,
                n_positive INTEGER, observed_at TEXT, error TEXT)""")
            full = steam_client.HORIZON_SECONDS
            db.executemany("INSERT INTO queue VALUES(?,?,?,?,?,?,?)", [
                (1, 0, full, 10, 8, "observed", None),
                (2, 0, full - 1, 4, 3, "observed", None),
                (3, 0, full, None, None, "observed", "unavailable"),
                (4, 0, full, None, None, None, None),
            ])
        sync.archive(self.work, "ARCHIVE STEAM RESEARCH")
        dest = self.base / "_archive" / self.work.name
        self.assertTrue((dest / "counts.sqlite").is_file())
        self.assertFalse(self.work.exists())
        self.assertEqual(refresh.pending_workspaces(), [])
        self.assertFalse((self.state / "last_collection.json").exists())
        with sqlite3.connect(self.state / "closed_windows.sqlite") as db:
            self.assertEqual(db.execute("SELECT app_id,n_reviews FROM closed_windows").fetchall(), [(1, 10)])
        # Only the matching complete window is restored at the newer cutoff.
        next_work = self.base / "2026-12-31"
        next_work.mkdir()
        with sqlite3.connect(next_work / "counts.sqlite") as db:
            db.execute("""CREATE TABLE queue(app_id INTEGER PRIMARY KEY,
                start_ts INTEGER, end_ts INTEGER, n_reviews INTEGER,
                n_positive INTEGER, observed_at TEXT, error TEXT)""")
            db.executemany("INSERT INTO queue VALUES(?,?,?,?,?,?,?)", [
                (app, 0, full, None, None, None, None) for app in range(1, 5)
            ])
        self.assertEqual(steam_client.reuse_counts(next_work), 1)
        with sqlite3.connect(next_work / "counts.sqlite") as db:
            self.assertEqual(db.execute("SELECT app_id FROM queue WHERE observed_at IS NOT NULL").fetchall(), [(1,)])

    def test_failed_preflight_can_be_archived_without_deletion(self):
        (self.work / "metadata_revision.json").write_text("{}")
        sync.archive(self.work, "ARCHIVE STEAM RESEARCH")
        self.assertTrue((self.base / "_archive" / self.work.name / "metadata_revision.json").is_file())

    def test_archive_rejects_missing_confirmation_or_staging(self):
        with self.assertRaises(ValueError):
            sync.archive(self.work, "")
        for marker in ("promotion.json", "staged.json"):
            (self.work / marker).touch()
            with self.assertRaises(RuntimeError):
                sync.archive(self.work, "ARCHIVE STEAM RESEARCH")
            (self.work / marker).unlink()
        (self.base / "stage_owner.json").touch()
        with self.assertRaises(RuntimeError):
            sync.archive(self.work, "ARCHIVE STEAM RESEARCH")
        self.assertTrue(self.work.is_dir())


if __name__ == "__main__":
    unittest.main()
