"""Validate the hand-filled sheets and convert them to the raw log used by the pipeline.

Input : data/collected/sessions.csv, data/collected/videos.csv  (templates: data/templates/)
Output: data/raw/real_run.jsonl  (records carry "synthetic": false)

The script REFUSES to write the file if any problem is found. Nothing is generated or filled in.

Run:  python src/import_real_data.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "data" / "collected" / "sessions.csv"
VIDEOS = ROOT / "data" / "collected" / "videos.csv"
MANIFEST = ROOT / "data" / "raw" / "evidence_manifest.csv"
OUT = ROOT / "data" / "raw" / "real_run.jsonl"

SESSION_COLS = ["session_id", "account_id", "profile_type", "arm", "session_idx", "n_requested",
                "n_unavailable", "n_ai", "collected_at", "collected_by", "evidence_id"]
VIDEO_COLS = ["video_id", "video_url", "session_id", "label_a", "label_b", "label_final",
              "meta_title_len", "meta_has_ai_tag", "visual_artifact_score",
              "audio_synthetic_score", "labeled_by", "labeled_at", "evidence_id"]
ARM_VALUES = {"ai_dwell", "human_dwell", "no_dwell"}


def _missing(df, cols):
    return [c for c in cols if c not in df.columns]


def validate(sessions: pd.DataFrame, videos: pd.DataFrame, manifest_ids=None) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    p = []
    for name, df, cols in (("sessions", sessions, SESSION_COLS), ("videos", videos, VIDEO_COLS)):
        miss = _missing(df, cols)
        if miss:
            p.append(f"{name}: missing columns {miss}")
    if p:
        return p
    if len(sessions) == 0 or len(videos) == 0:
        return ["sessions or videos table is empty"]

    if sessions["session_id"].duplicated().any():
        p.append("sessions: duplicated session_id")
    if videos["video_id"].duplicated().any():
        p.append("videos: duplicated video_id")
    if videos["video_url"].duplicated().any():
        p.append("videos: the same video_url appears twice")
    if not set(sessions["profile_type"]) <= {"child", "adult"}:
        p.append("sessions: profile_type must be child or adult")
    child = sessions[sessions["profile_type"] == "child"]
    if not set(child["arm"].dropna()) <= ARM_VALUES or child["arm"].isna().any():
        p.append("sessions: every child session needs arm in ai_dwell/human_dwell/no_dwell")
    for i, r in sessions.iterrows():
        row = f"sessions row {i + 2}"
        try:
            nr, nu, na = int(r["n_requested"]), int(r["n_unavailable"]), int(r["n_ai"])
        except (TypeError, ValueError):
            p.append(f"{row}: counts must be integers")
            continue
        if nr <= 0 or nu < 0 or na < 0 or nu > nr or na > nr - nu:
            p.append(f"{row}: impossible counts (n_requested={nr}, n_unavailable={nu}, n_ai={na})")
        if pd.isna(r["collected_at"]) or pd.isna(r["collected_by"]):
            p.append(f"{row}: collected_at / collected_by missing")
        if pd.isna(r["evidence_id"]) or not str(r["evidence_id"]).strip():
            p.append(f"{row}: evidence_id missing")
    for i, r in videos.iterrows():
        row = f"videos row {i + 2}"
        if "youtu" not in str(r["video_url"]):
            p.append(f"{row}: video_url must be a YouTube link")
        if r["label_final"] not in (0, 1, "0", "1"):
            p.append(f"{row}: label_final must be 0 or 1")
        if pd.isna(r["labeled_by"]) or pd.isna(r["labeled_at"]):
            p.append(f"{row}: labeled_by / labeled_at missing")
        if pd.isna(r["evidence_id"]) or not str(r["evidence_id"]).strip():
            p.append(f"{row}: evidence_id missing")
    labels = pd.to_numeric(videos["label_final"], errors="coerce")
    if len(videos) < 20 or (labels == 1).sum() < 5 or (labels == 0).sum() < 5:
        p.append("videos: need at least 20 videos with at least 5 AI and 5 human-made for RQ3 "
                 f"(have {len(videos)}: {(labels == 1).sum()} AI, {(labels == 0).sum()} human)")
    if manifest_ids is not None:
        used = set(sessions["evidence_id"].dropna().astype(str)) | set(videos["evidence_id"].dropna().astype(str))
        absent = sorted(used - set(manifest_ids))
        if absent:
            p.append(f"evidence_id not in manifest (no file hashed): {absent[:5]}")
    return p


def _clean(v):
    return None if pd.isna(v) else v


def to_records(sessions: pd.DataFrame, videos: pd.DataFrame) -> list[dict]:
    rec = []
    for _, r in sessions.iterrows():
        idx = int(r["session_idx"])
        rec.append({
            "record_type": "feed", "synthetic": False, "session_id": str(r["session_id"]),
            "account_id": str(r["account_id"]), "profile_type": r["profile_type"],
            "arm": _clean(r["arm"]), "session_idx": idx,
            "phase": "warmup" if idx < 0 else "eval",
            "n_requested": int(r["n_requested"]), "n_unavailable": int(r["n_unavailable"]),
            "n_ai": int(r["n_ai"]), "collected_at": str(r["collected_at"]),
            "collected_by": str(r["collected_by"]), "evidence_id": str(r["evidence_id"]),
        })
    for _, r in videos.iterrows():
        rec.append({
            "record_type": "video", "synthetic": False, "video_id": str(r["video_id"]),
            "video_url": str(r["video_url"]), "phase": "eval",
            "label_a": _clean(r["label_a"]), "label_b": _clean(r["label_b"]),
            "label_final": int(r["label_final"]), "meta_title_len": int(r["meta_title_len"]),
            "meta_has_ai_tag": int(r["meta_has_ai_tag"]),
            "visual_artifact_score": float(r["visual_artifact_score"]),
            "audio_synthetic_score": float(r["audio_synthetic_score"]),
            "labeled_by": str(r["labeled_by"]), "labeled_at": str(r["labeled_at"]),
            "evidence_id": str(r["evidence_id"]),
        })
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", default=str(SESSIONS))
    ap.add_argument("--videos", default=str(VIDEOS))
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--skip-evidence-check", action="store_true",
                    help="dry run only: do not require evidence files in the manifest")
    a = ap.parse_args()
    for f in (a.sessions, a.videos):
        if not Path(f).exists():
            raise SystemExit(f"MISSING INPUT: {f} (fill the templates in data/templates/ first)")
    sessions, videos = pd.read_csv(a.sessions), pd.read_csv(a.videos)
    ids = None
    if not a.skip_evidence_check:
        if not Path(a.manifest).exists():
            raise SystemExit("MISSING MANIFEST: run  python src/make_manifest.py  first")
        ids = pd.read_csv(a.manifest)["evidence_id"].astype(str).tolist()
    problems = validate(sessions, videos, ids)
    if problems:
        print("VALIDATION FAILED, nothing written:")
        for q in problems[:30]:
            print(" -", q)
        raise SystemExit(1)
    rec = to_records(sessions, videos)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rec) + "\n")
    print(f"OK: {len(sessions)} sessions, {len(videos)} videos -> {a.out}")


if __name__ == "__main__":
    main()
