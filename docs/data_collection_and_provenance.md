# Data collection protocol and provenance

The final results of this project use **real observations that I recorded myself**. This file explains how the data were collected and how a reviewer can verify that they are genuine.

## 1. What counts as real data

- Only sessions that were really recorded and videos that were really labelled by a person.
- No generated, simulated or "filled-in" values. The generator `src/make_demo_data.py` is for the demo log only; its records carry `"synthetic": true`.
- The final run uses `--require-real`: the pipeline stops if any record is flagged synthetic.

## 2. Collection protocol

1. **Accounts.** Test accounts only, created within the platform rules. No real children and no personal data. Same region, language, device, browser and time window for every session (controlled variables of the methodology card).
2. **Session.** Start a screen recording. Name the file with the evidence id (for example `s-c01-0.mov`). Open Shorts and go through the first *k* videos without interacting (baseline) or with the assigned watch policy. Write down the URL of every video.
3. **Counts.** `n_requested` = k, `n_unavailable` = videos that failed to load or were removed, `n_ai` = videos labelled AI-generated.
4. **Labelling.** Label every collected video with the codebook of the methodology card. A second annotator labels a random subset independently (`label_b`); Cohen's kappa is computed on that subset.
5. **Features (RQ3).** `meta_title_len` and `meta_has_ai_tag` come from the video page. `visual_artifact_score` and `audio_synthetic_score` come from the documented procedure described in the paper; they must not be derived from the labels.
6. **Sheets.** Fill `data/collected/sessions.csv` (one row per session) and `data/collected/videos.csv` (one row per labelled video). Templates: `data/templates/`.

## 3. From sheets to results

```bash
python src/make_manifest.py        # hashes the files in evidence/ -> data/raw/evidence_manifest.csv
python src/import_real_data.py     # validates the sheets -> data/raw/real_run.jsonl
bash run_all.sh                    # statistics, figures, tests (refuses synthetic data)
```

## 4. How the data can be verified

| Evidence | What it proves |
|---|---|
| Screen recording per session (`evidence/`) | The session was really recorded; the feed can be replayed |
| SHA-256 manifest (`data/raw/evidence_manifest.csv`, committed) | The recordings were not changed after collection |
| `collected_at`, `collected_by`, `evidence_id` on every row | Who recorded which session and when |
| `video_url` on every labelled video | A reviewer can open the video and check the label |
| `labeled_by`, `labeled_at`, second annotator, kappa | The labels are reproducible by another person |
| Git history of `data/collected/` and `data/raw/` | The data grew step by step over time |
| `import_real_data.py` validation | Impossible counts or missing evidence are rejected |

## 5. Limitations

Small sample, test accounts instead of real children, and a recommendation algorithm that changes over time. The paper reports the exact numbers of accounts, sessions and videos that were collected.
