"""Hash every evidence file (screen recordings, screenshots) with SHA-256.

Run:  python src/make_manifest.py
Output: data/raw/evidence_manifest.csv  (commit this file; it proves the recordings were not changed later)
"""
import csv
import hashlib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
OUT = ROOT / "data" / "raw" / "evidence_manifest.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = sorted(p for p in EVIDENCE.iterdir() if p.is_file() and not p.name.startswith("."))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["evidence_id", "file", "sha256", "bytes", "modified_at"])
        for p in files:
            st = p.stat()
            w.writerow([p.stem, p.name, sha256(p), st.st_size,
                        datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")])
    print(f"{len(files)} evidence files hashed -> {OUT}")


if __name__ == "__main__":
    main()
