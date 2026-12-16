import json, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import process_data as pdm
import import_real_data as imp


def tiny_tables():
    """Hand-made rows used ONLY to test the code (never used for results)."""
    s = pd.DataFrame([
        dict(session_id="c1-0", account_id="c1", profile_type="child", arm="ai_dwell", session_idx=0,
             n_requested=10, n_unavailable=1, n_ai=3, collected_at="t", collected_by="x", evidence_id="e1"),
        dict(session_id="a1-0", account_id="a1", profile_type="adult", arm=None, session_idx=0,
             n_requested=10, n_unavailable=0, n_ai=1, collected_at="t", collected_by="x", evidence_id="e2")])
    v = pd.DataFrame([dict(video_id=f"v{i}", video_url=f"https://youtube.com/shorts/{i}", session_id="c1-0",
                           label_a=i % 2, label_b=i % 2, label_final=i % 2, meta_title_len=10,
                           meta_has_ai_tag=1, visual_artifact_score=.5, audio_synthetic_score=.5,
                           labeled_by="x", labeled_at="t", evidence_id="e1") for i in range(20)])
    return s, v


class Stats(unittest.TestCase):
    def test_ai_share(self):
        f = pdm.add_share(tiny_tables()[0])
        self.assertAlmostEqual(f.loc[0, "ai_share"], 3 / 9)

    def test_warmup_dropped(self):
        df = pd.DataFrame({"phase": ["warmup", "eval", "eval"]})
        keep, n = pdm.drop_warmup(df)
        self.assertEqual((len(keep), n), (2, 1))

    def test_bootstrap_reproducible(self):
        x = np.arange(20.0)
        self.assertEqual(pdm.bootstrap_ci(x), pdm.bootstrap_ci(x))

    def test_describe(self):
        d = pdm.describe([1, 2, 3, 4, 5])
        self.assertEqual((d["n"], d["mean"], d["median"]), (5, 3, 3))

    def test_demo_flagged_synthetic_and_refused(self):
        feeds, videos = pdm.load_raw(ROOT / "data" / "raw" / "test_run.jsonl")
        self.assertEqual(pdm.data_mode(feeds, videos), "SYNTHETIC")
        with self.assertRaises(SystemExit):
            pdm.build_summary(ROOT / "data" / "raw" / "test_run.jsonl", require_real=True)


class Importer(unittest.TestCase):
    def test_valid(self):
        s, v = tiny_tables()
        s.loc[0, "arm"] = "ai_dwell"
        self.assertEqual(imp.validate(s, v, ["e1", "e2"]), [])

    def test_impossible_counts(self):
        s, v = tiny_tables()
        s.loc[0, "n_ai"] = 50
        self.assertTrue(any("impossible" in m for m in imp.validate(s, v, ["e1", "e2"])))

    def test_missing_evidence(self):
        s, v = tiny_tables()
        self.assertTrue(any("manifest" in m for m in imp.validate(s, v, ["e1"])))

    def test_too_few_videos(self):
        s, v = tiny_tables()
        self.assertTrue(any("at least 20" in m for m in imp.validate(s, v.head(5), ["e1", "e2"])))

    def test_bad_url(self):
        s, v = tiny_tables()
        v.loc[0, "video_url"] = "http://example.com"
        self.assertTrue(any("YouTube" in m for m in imp.validate(s, v, ["e1", "e2"])))

    def test_records_marked_real(self):
        rec = imp.to_records(*tiny_tables())
        self.assertTrue(all(r["synthetic"] is False for r in rec))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rec))
            feeds, videos = pdm.load_raw(p)
            self.assertEqual(pdm.data_mode(feeds, videos), "REAL")


if __name__ == "__main__":
    unittest.main()
