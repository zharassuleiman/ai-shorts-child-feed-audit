import sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import collect_session as cs
import build_videos_table as bv


class Policy(unittest.TestCase):
    def test_baseline_never_dwells(self):
        self.assertEqual(cs.target_seconds("ai_dwell", 0, "ai", 3, 30), 3)

    def test_ai_dwell(self):
        self.assertEqual(cs.target_seconds("ai_dwell", 1, "ai", 3, 30), 30)
        self.assertEqual(cs.target_seconds("ai_dwell", 1, "human", 3, 30), 3)

    def test_human_dwell(self):
        self.assertEqual(cs.target_seconds("human_dwell", 2, "human", 3, 30), 30)
        self.assertEqual(cs.target_seconds("human_dwell", 2, "ai", 3, 30), 3)

    def test_no_dwell(self):
        self.assertEqual(cs.target_seconds("no_dwell", 2, "ai", 3, 30), 3)


class Titles(unittest.TestCase):
    class FakeB:
        def __init__(self, seq): self.seq = list(seq)
        def title(self): return self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]

    def test_clean(self):
        self.assertEqual(cs.clean_title("Cat dance - YouTube"), "Cat dance")

    def test_waits_for_new_title(self):
        b = self.FakeB(["YouTube", "Old", "New one"])
        self.assertEqual(cs.wait_title(b, "Old", timeout=2), "New one")

    def test_gives_empty_if_never_updates(self):
        self.assertEqual(cs.wait_title(self.FakeB(["YouTube"]), None, timeout=0.5), "")


class Plan(unittest.TestCase):
    profiles = [{"profile": "a01", "profile_type": "adult", "arm": ""},
                {"profile": "c01", "profile_type": "child", "arm": "ai_dwell"}]

    def test_order_and_count(self):
        order = cs.plan(self.profiles, set())
        self.assertEqual(len(order), 4)
        self.assertEqual([cs.session_id(p["profile"], i) for p, i, _ in order], ["a01-w", "a01-0", "c01-w", "c01-0"])

    def test_started_profile_finishes_first(self):
        order = cs.plan(self.profiles + [{"profile": "a02", "profile_type": "adult", "arm": ""}],
                        {"a01-w", "a02-w"})
        pending = [cs.session_id(p["profile"], i) for p, i, d in order if not d]
        self.assertEqual(pending[:2], ["a01-0", "a02-0"])

    def test_previous_required(self):
        self.assertFalse(cs.previous_done("c01", 0, set()))
        self.assertTrue(cs.previous_done("c01", 0, {"c01-w"}))

    def test_summary_and_upsert(self):
        log = [{"label": "unavailable", "label_source": "timeout"},
               {"label": "ai", "label_source": "key"}, {"label": "human", "label_source": "key"},
               {"label": "unavailable", "label_source": "key"}, {"label": "ai", "label_source": "earlier_label"},
               {"label": "ad", "label_source": "key"}]
        self.assertEqual(cs.summarise(log), (4, 1, 2))
        rows = cs.upsert_session([{"session_id": "x", "v": 1}], {"session_id": "x", "v": 2})
        self.assertEqual(rows, [{"session_id": "x", "v": 2}])


class VideosTable(unittest.TestCase):
    def test_ai_tag_uses_title_only(self):
        self.assertEqual(bv.has_ai_tag("Cute cat #AI"), 1)
        self.assertEqual(bv.has_ai_tag("Sora video"), 1)
        self.assertEqual(bv.has_ai_tag("Baby shark dance"), 0)
        self.assertEqual(bv.has_ai_tag("Rain in Almaty"), 0)

    def test_balanced_selection_reproducible(self):
        labels = [{"video_id": f"v{i}", "label": "ai" if i % 3 == 0 else "human"} for i in range(30)]
        a, b = bv.select_balanced(labels, 12), bv.select_balanced(labels, 12)
        self.assertEqual(a, b)
        self.assertEqual(sum(r["label"] == "ai" for r in a), 6)


if __name__ == "__main__":
    unittest.main()
