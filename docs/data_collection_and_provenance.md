# Data collection protocol and provenance

The final results use **real observations that I recorded myself**. This file explains how the
data were collected and how a reviewer can verify that they are genuine.

## 1. What counts as real data

- Only Shorts that were really shown to a sock-puppet profile and really labelled by a person.
- No generated, simulated or "filled-in" values. `src/make_demo_data.py` produces the demo log only;
  its records carry `"synthetic": true`, and the final run (`--require-real`) refuses them.

## 2. Design

| Item | Value |
|---|---|
| Sock puppets | separate, signed-out browser profiles (no Google accounts): `configs/profiles.csv` |
| Profiles | up to 6 adult (`a01`-`a06`) and 6 child (`c01`-`c06`), recorded in alternating order; minimal design (time budget): RQ2 watch policies were not run |
| Sessions | every profile: warm-up (-1, discarded) and baseline (0, analysed) |
| Shorts per session | 30 (`--n`) |
| Watch time | 3 s per Short; in session 1, 30 s for AI Shorts (`ai_dwell`) or human-made Shorts (`human_dwell`) |
| Warm-up | the profile watches 2-3 search results (about 1-2 minutes) for "cartoons for kids" (child) or "technology news" (adult) |
| Controlled | same computer, browser, region, language, similar time of day; one session at a time |

## 3. Recording a session (`src/collect_session.py`)

```bash
pip install -r requirements-collect.txt
python -m playwright install chromium      # only needed if Google Chrome is not installed
python src/collect_session.py --plan       # progress
python src/collect_session.py --next       # records the next pending session
```

The script opens the profile's own browser (Google Chrome), saves a screenshot of every Short
(`evidence/s-<session_id>.zip`), shows the Shorts one by one and waits for one key per Short
inside the browser window: **A** = AI, **H** = human, **U** = unavailable. It keeps each Short on
screen as long as the watch policy requires, then moves on. Labels follow
`docs/labeling_codebook.md`; a Short labelled in an earlier session is labelled automatically.

Counting rule: a row with `label_source = timeout` means that no Short appeared at all (the page did
not load or advance); such rows, and rows labelled `ad` (key **S**, sponsored items), stay in the log but are excluded from `n_requested`, `n_unavailable`
and `n_ai`. `python src/collect_session.py --recount` applies this rule to all sessions.

Outputs per session:
- `data/collected/session_logs/<session_id>.csv`: position, URL, title, label, on-screen seconds, time;
- one row in `data/collected/sessions.csv` (counts, time, collector, evidence id);
- new labels in `data/collected/labels.csv`;
- `evidence/s-<session_id>.zip`: one screenshot per Short (plus a `.webm` video where the OS supports it);
- the SHA-256 of these files in `data/raw/evidence_manifest.csv`.

## 4. RQ3 table and second annotator (`src/build_videos_table.py`)

```bash
python src/build_videos_table.py --select     # 60 labelled videos, 30 AI / 30 human (seed 42)
python src/build_videos_table.py --rate       # checklist: 4 visual cues + voice, per video
python src/build_videos_table.py --b-sheet    # 20 links without labels for the 2nd annotator
python src/build_videos_table.py --merge-b data/collected/annotator_b_sheet.csv --annotator "Name"
```

Metadata features use the title only; the visual and audio scores come from the checklist.

## 5. From sheets to results

```bash
python src/make_manifest.py
python src/import_real_data.py     # validates -> data/raw/real_run.jsonl
bash run_all.sh                    # statistics, figures, tests, numbers for the paper
```

## 6. How the data can be verified

| Evidence | What it proves |
|---|---|
| Screenshot of every Short, one archive per session (`evidence/`, kept by the author) | The session really happened; each logged Short can be seen |
| SHA-256 manifest (`data/raw/evidence_manifest.csv`, committed) | The screenshots were not changed after collection |
| Session logs with URL, title, time | Every Short can be opened and its label re-checked |
| `collected_by`, `labeled_by` from `git config user.name`, timestamps | Who collected and labelled, and when |
| Second annotator + Cohen's kappa, `annotator_b_log.txt` | The labels are reproducible by another person |
| Git history of `data/collected/` | The data grew session by session over several days |
| `import_real_data.py` validation, `--require-real` | Impossible counts, missing evidence and synthetic data are rejected |

## 7. Ethics and limitations

No real children, no personal data, no Google accounts. Automated browsing may conflict with
the platform's terms of service; the volume is small, only public videos are viewed, nothing is
liked, commented on or uploaded. Limitations: small sample, signed-out profiles instead of real
children, live labels by one researcher, and a recommender that changes over time.
