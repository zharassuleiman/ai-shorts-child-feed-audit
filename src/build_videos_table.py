"""Build data/collected/videos.csv (the RQ3 table) from the labels collected in the sessions.

Steps (run in this order, after all sessions are recorded):

    python src/build_videos_table.py --select          # pick a balanced set of labelled videos
    python src/build_videos_table.py --rate            # rate visual / audio cues, video by video
    python src/build_videos_table.py --b-sheet         # sheet for the 2nd annotator (no labels in it)
    python src/build_videos_table.py --merge-b data/collected/annotator_b_sheet.csv
    python src/build_videos_table.py --status          # what is still missing

Metadata features are computed from the title only (no label is used):
    meta_title_len   = number of characters in the title
    meta_has_ai_tag  = 1 if the title mentions AI / a video generator, else 0
Rated features (checklist answered by a person while watching the video):
    visual_artifact_score = share of 4 visual cues seen (hands/faces, morphing background,
                            broken text, unnatural motion) -> 0, .25, .5, .75, 1
    audio_synthetic_score = voice: 0 natural, 0.5 unsure, 1 synthetic
"""
from __future__ import annotations

import argparse
import random
import re
import time
from pathlib import Path

from collect_session import (BROWSER_PROFILES, COLLECTED, LABELS_CSV, ROOT, clean_title,
                             evidence_id, now, read_csv, who, write_csv)

VIDEOS_CSV = COLLECTED / "videos.csv"
B_SHEET = COLLECTED / "annotator_b_sheet.csv"
VIDEO_COLS = ["video_id", "video_url", "session_id", "label_a", "label_b", "label_final",
              "meta_title_len", "meta_has_ai_tag", "visual_artifact_score",
              "audio_synthetic_score", "labeled_by", "labeled_at", "evidence_id"]
AI_TAG = re.compile(r"(\bai\b|\ba\.i\.|#ai|artificial intelligence|\bsora\b|\bveo\b|\bkling\b|"
                    r"\brunway\b|midjourney|\bgenerated\b|\bии\b|нейросет)", re.IGNORECASE)
VISUAL_QUESTIONS = ["Strange hands, fingers or faces?",
                    "Background morphs / objects change shape?",
                    "Text in the frame is broken or unreadable?",
                    "Motion looks unnatural (floating, sliding, jumping)?"]
SEED = 42


def has_ai_tag(title: str) -> int:
    return int(bool(AI_TAG.search(title or "")))


def select_balanced(labels: list[dict], n: int, seed: int = SEED) -> list[dict]:
    """Up to n/2 AI and n/2 human videos, random but reproducible."""
    rng = random.Random(seed)
    ai = sorted((r for r in labels if r["label"] == "ai"), key=lambda r: r["video_id"])
    hu = sorted((r for r in labels if r["label"] == "human"), key=lambda r: r["video_id"])
    k = min(n // 2, len(ai), len(hu))
    return rng.sample(ai, k) + rng.sample(hu, k)


def to_video_row(r: dict) -> dict:
    lab = 1 if r["label"] == "ai" else 0
    return {"video_id": r["video_id"], "video_url": r["video_url"],
            "session_id": r["first_session_id"], "label_a": lab, "label_b": "",
            "label_final": lab, "meta_title_len": len(r.get("title") or ""),
            "meta_has_ai_tag": has_ai_tag(r.get("title", "")),
            "visual_artifact_score": "", "audio_synthetic_score": "",
            "labeled_by": r["labeled_by"], "labeled_at": r["labeled_at"],
            "evidence_id": evidence_id(r["first_session_id"])}


def ask_yes_no(q: str) -> int:
    while True:
        a = input(f"  {q} [y/n] ").strip().lower()
        if a in ("y", "n"):
            return int(a == "y")


def ask_voice() -> float:
    while True:
        a = input("  Voice: n = natural, u = unsure, s = synthetic, x = no voice [n/u/s/x] ").strip().lower()
        if a in ("n", "u", "s", "x"):
            return {"n": 0.0, "u": 0.5, "s": 1.0, "x": 0.0}[a]


def cmd_select(n: int):
    labels = read_csv(LABELS_CSV)
    if VIDEOS_CSV.exists() and read_csv(VIDEOS_CSV):
        raise SystemExit(f"{VIDEOS_CSV.name} already has rows; delete it first to select again")
    chosen = select_balanced(labels, n)
    if len(chosen) < 40:
        print(f"WARNING: only {len(chosen)} balanced videos available (aim for >= 60).")
    write_csv(VIDEOS_CSV, [to_video_row(r) for r in chosen], VIDEO_COLS)
    print(f"{len(chosen)} videos -> {VIDEOS_CSV.relative_to(ROOT)}  "
          f"({sum(r['label'] == 'ai' for r in chosen)} AI / {sum(r['label'] == 'human' for r in chosen)} human)")


def cmd_rate():
    from playwright.sync_api import sync_playwright
    rows = read_csv(VIDEOS_CSV)
    todo = [r for r in rows if r["visual_artifact_score"] == "" or r["audio_synthetic_score"] == ""]
    print(f"{len(todo)} videos to rate. Watch each one in the browser, answer here. Ctrl+C stops "
          f"(answers so far are saved).")
    with sync_playwright() as pw:
        kw = dict(user_data_dir=str(BROWSER_PROFILES / "rater"), headless=False,
                  viewport={"width": 1100, "height": 800})
        try:
            ctx = pw.chromium.launch_persistent_context(channel="chrome", **kw)
        except Exception:
            ctx = pw.chromium.launch_persistent_context(**kw)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        try:
            for i, r in enumerate(todo, 1):
                page.goto(r["video_url"], wait_until="domcontentloaded")
                title = ""
                for _ in range(20):                  # the title arrives a moment later
                    time.sleep(0.25)
                    title = clean_title(page.title())
                    if title and title.lower() != "youtube":
                        break
                if title and title.lower() != "youtube":   # refresh title-based features
                    r["meta_title_len"] = len(title)
                    r["meta_has_ai_tag"] = has_ai_tag(title)
                print(f"\n[{i}/{len(todo)}] {r['video_url']}  {title[:60]}")
                seen = sum(ask_yes_no(q) for q in VISUAL_QUESTIONS)
                r["visual_artifact_score"] = seen / len(VISUAL_QUESTIONS)
                r["audio_synthetic_score"] = ask_voice()
                write_csv(VIDEOS_CSV, rows, VIDEO_COLS)
        finally:
            ctx.close()
    print("rating saved.")


def cmd_b_sheet(n: int):
    rows = read_csv(VIDEOS_CSV)
    rng = random.Random(SEED + 1)
    pick = rng.sample(rows, min(n, len(rows)))
    sheet = [{"video_id": r["video_id"], "video_url": r["video_url"], "label_b": ""} for r in pick]
    write_csv(B_SHEET, sheet, ["video_id", "video_url", "label_b"])
    print(f"{len(sheet)} links -> {B_SHEET.relative_to(ROOT)}\n"
          "Give this file and docs/labeling_codebook.md to the 2nd annotator. They write 1 (AI) or "
          "0 (human) in label_b, WITHOUT seeing your labels.")


def cmd_merge_b(path: Path, annotator: str):
    rows = read_csv(VIDEOS_CSV)
    b = {r["video_id"]: r["label_b"].strip() for r in read_csv(path)}
    bad = [k for k, v in b.items() if v not in ("0", "1", "")]
    if bad:
        raise SystemExit(f"label_b must be 0 or 1 (bad rows: {bad[:5]})")
    n = 0
    for r in rows:
        if b.get(r["video_id"], "") != "":
            r["label_b"] = b[r["video_id"]]
            n += 1
    write_csv(VIDEOS_CSV, rows, VIDEO_COLS)
    log = COLLECTED / "annotator_b_log.txt"
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{now()} merged {n} labels from {path.name}; annotator: {annotator}; merged by {who()}\n")
    print(f"{n} second-annotator labels merged (logged in {log.relative_to(ROOT)})")


def cmd_status():
    rows = read_csv(VIDEOS_CSV)
    if not rows:
        print("videos.csv is empty -> run --select")
        return
    unrated = sum(r["visual_artifact_score"] == "" for r in rows)
    double = sum(r["label_b"] != "" for r in rows)
    print(f"{len(rows)} videos; unrated {unrated}; double-coded {double} (need >= 10, better 20)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--rate", action="store_true")
    ap.add_argument("--b-sheet", action="store_true")
    ap.add_argument("--b-n", type=int, default=20)
    ap.add_argument("--merge-b", type=Path)
    ap.add_argument("--annotator", default="second annotator")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.select:
        cmd_select(a.n)
    elif a.rate:
        cmd_rate()
    elif a.b_sheet:
        cmd_b_sheet(a.b_n)
    elif a.merge_b:
        cmd_merge_b(a.merge_b, a.annotator)
    else:
        cmd_status()


if __name__ == "__main__":
    main()
