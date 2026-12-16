"""Record ONE YouTube Shorts session for one sock-puppet browser profile.

Easiest use (run it again and again until everything is done):

    python src/collect_session.py --plan     # what is done, what is next
    python src/collect_session.py --next     # record the next pending session

What the script does by itself
  * opens a separate, signed-out browser profile per sock puppet (profiles/<id>/),
    so watch histories never mix;
  * saves a screenshot of every Short and packs them -> evidence/s-<session_id>.zip (+ SHA-256);
    if the machine supports it, the whole session is also recorded as a video (.webm);
  * goes through the first N Shorts, logs every URL, title and real watch time;
  * keeps each video on screen for the time the watch policy prescribes;
  * writes data/collected/session_logs/<session_id>.csv, data/collected/labels.csv
    and one row of data/collected/sessions.csv.

What YOU do: for every Short press a key inside the browser window
    A = AI-generated   H = human-made   U = unavailable / broken
(a video you already labelled in an earlier session is labelled automatically).

Sessions per profile: -1 warm-up, 0 baseline; child profiles also 1 (after the watch
policy). Watch policy in session 1: ai_dwell keeps AI videos for --dwell
seconds, human_dwell keeps human-made videos for --dwell seconds, everything else
(and every video in sessions -1 and 0, and in no_dwell) stays --skip seconds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import subprocess
import time
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES_CSV = ROOT / "configs" / "profiles.csv"
COLLECTED = ROOT / "data" / "collected"
SESSIONS_CSV = COLLECTED / "sessions.csv"
LABELS_CSV = COLLECTED / "labels.csv"
LOG_DIR = COLLECTED / "session_logs"
EVIDENCE = ROOT / "evidence"
BROWSER_PROFILES = ROOT / "profiles"          # cookies, git-ignored

N_SHORTS = 30
SKIP_SECONDS = 3.0
DWELL_SECONDS = 30.0
SESSIONS = {"adult": [-1, 0], "child": [-1, 0]}   # minimal design: warm-up + baseline (RQ1, RQ3)
WARMUP_QUERY = {"child": "cartoons for kids", "adult": "technology news"}
BASE_URL = "https://www.youtube.com"

SESSION_COLS = ["session_id", "account_id", "profile_type", "arm", "session_idx", "n_requested",
                "n_unavailable", "n_ai", "collected_at", "collected_by", "evidence_id"]
LABEL_COLS = ["video_id", "video_url", "title", "label", "labeled_by", "labeled_at",
              "first_session_id"]
LOG_COLS = ["position", "video_id", "video_url", "title", "label", "label_source",
            "target_seconds", "seconds_on_screen", "shown_at"]
KEYS = {"a": "ai", "h": "human", "u": "unavailable", "s": "ad"}
SHORT_RE = re.compile(r"/shorts/([A-Za-z0-9_-]{5,})")


# ------------------------------------------------------------------ pure helpers (tested)
def session_id(profile: str, idx: int) -> str:
    return f"{profile}-w" if idx < 0 else f"{profile}-{idx}"


def evidence_id(sid: str) -> str:
    return f"s-{sid}"


def target_seconds(arm: str | None, idx: int, label: str,
                   skip: float = SKIP_SECONDS, dwell: float = DWELL_SECONDS) -> float:
    """Time a video must stay on screen under the watch policy."""
    if idx >= 1 and ((arm == "ai_dwell" and label == "ai") or
                     (arm == "human_dwell" and label == "human")):
        return dwell
    return skip


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def load_profiles(path: Path = PROFILES_CSV) -> list[dict]:
    return read_csv(path)


def plan(profiles: list[dict], done_ids: set[str]) -> list[tuple[dict, int, bool]]:
    """All sessions in recording order: profile by profile (warm-up, then baseline), in the
    order of configs/profiles.csv (adult and child alternate), so stopping at any point
    still leaves complete, balanced pairs."""
    out = []
    for p in profiles:
        for idx in SESSIONS[p["profile_type"]]:
            out.append((p, idx, session_id(p["profile"], idx) in done_ids))
    pending = [x for x in out if not x[2]]
    done = [x for x in out if x[2]]
    # a profile whose warm-up is done but baseline is not goes first
    started = {p["profile"] for p, i, d in done}
    pending.sort(key=lambda x: (x[0]["profile"] not in started,))
    return done + pending


def previous_done(profile: str, idx: int, done_ids: set[str]) -> bool:
    order = sorted({i for v in SESSIONS.values() for i in v})
    if idx not in order:
        return False
    k = order.index(idx)
    return k == 0 or session_id(profile, order[k - 1]) in done_ids


def summarise(log: list[dict]) -> tuple[int, int, int]:
    """(n_shown, n_unavailable, n_ai) of one session log.

    Rows with label_source == "timeout" mean that no Short appeared at all (the page did not
    load or advance), and rows labelled "ad" are sponsored items, not Shorts; both are
    excluded from every count.
    """
    shown = [r for r in log if r.get("label_source") != "timeout" and r["label"] != "ad"]
    n_un = sum(r["label"] == "unavailable" for r in shown)
    n_ai = sum(r["label"] == "ai" for r in shown)
    return len(shown), n_un, n_ai


def recount() -> int:
    """Recompute the counts in sessions.csv from the session logs (same rule for all)."""
    rows = read_csv(SESSIONS_CSV)
    for r in rows:
        log = read_csv(LOG_DIR / f"{r['session_id']}.csv")
        if log:
            n, n_un, n_ai = summarise(log)
            r.update(n_requested=n, n_unavailable=n_un, n_ai=n_ai)
    write_csv(SESSIONS_CSV, rows, SESSION_COLS)
    return len(rows)


def upsert_session(rows: list[dict], new: dict) -> list[dict]:
    rows = [r for r in rows if r["session_id"] != new["session_id"]]
    return rows + [new]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def who() -> str:
    try:
        name = subprocess.run(["git", "config", "user.name"], capture_output=True,
                              text=True, cwd=ROOT).stdout.strip()
    except OSError:
        name = ""
    return name or "unknown"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ------------------------------------------------------------------ browser part
OVERLAY_JS = """
() => {
  if (!window.__auditInstalled) {
    window.__auditInstalled = true;
    window.__auditKey = null;
    window.addEventListener('keydown', (e) => {
      // physical key, so it works with any keyboard layout (e.g. Russian: ф / р / г)
      const byCode = {KeyA: 'a', KeyH: 'h', KeyU: 'u', KeyS: 's'}[e.code];
      const k = byCode || (e.key || '').toLowerCase();
      if (['a', 'h', 'u', 's'].includes(k)) {
        window.__auditKey = k; e.preventDefault(); e.stopImmediatePropagation();
      }
    }, true);
  }
  let box = document.getElementById('__audit_box');
  if (!box) {
    box = document.createElement('div'); box.id = '__audit_box';
    box.style.cssText = 'position:fixed;top:8px;left:8px;z-index:2147483647;background:#14213D;' +
      'color:#F7F5EF;font:600 16px/1.4 Arial,sans-serif;padding:10px 14px;border-radius:8px;' +
      'pointer-events:none;box-shadow:0 2px 8px rgba(0,0,0,.4)';
    document.documentElement.appendChild(box);
  }
  return true;
}
"""


class Browser:
    """Thin wrapper so the recording loop can be tested with a fake browser."""

    def __init__(self, profile: str, base_url: str, video_dir: Path, headless: bool = False):
        from playwright.sync_api import sync_playwright  # imported only when collecting
        self._pw = sync_playwright().start()
        base = dict(user_data_dir=str(BROWSER_PROFILES / profile), headless=headless,
                    viewport={"width": 1280, "height": 800},
                    args=["--autoplay-policy=no-user-gesture-required"])
        video = dict(record_video_dir=str(video_dir), record_video_size={"width": 1280, "height": 800})
        # Google Chrome first (works on older macOS), then Playwright's Chromium;
        # with a video recording if possible, otherwise screenshots only.
        attempts = [("chrome", True), ("chrome", False), (None, True), (None, False)]
        errors, self.ctx = [], None
        for channel, with_video in attempts:
            kw = dict(base, **(video if with_video else {}))
            if channel:
                kw["channel"] = channel
            try:
                self.ctx = self._pw.chromium.launch_persistent_context(**kw)
                self.video_on = with_video
                break
            except Exception as e:
                first = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
                errors.append(f"{channel or 'chromium'}{' + video' if with_video else ''}: {first}")
        if self.ctx is None:
            self._pw.stop()
            raise SystemExit("Could not start a browser:\n  " + "\n  ".join(errors))
        if not self.video_on:
            print("note: video recording is not available here -> evidence = one screenshot per Short")
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()
        self.base = base_url.rstrip("/")

    def goto(self, path: str):
        self.page.goto(self.base + path, wait_until="domcontentloaded")

    def url(self) -> str:
        return self.page.url

    def title(self) -> str:
        try:
            return clean_title(self.page.title())
        except Exception:
            return ""

    def overlay(self, text: str):
        try:
            self.page.evaluate(OVERLAY_JS)
            self.page.evaluate("t => { const b = document.getElementById('__audit_box');"
                               " if (b) b.innerText = t; }", text)
        except Exception:
            pass  # page is navigating; the next call re-installs it

    def take_key(self) -> str | None:
        try:
            return self.page.evaluate("() => { const k = window.__auditKey;"
                                      " window.__auditKey = null; return k; }")
        except Exception:
            return None

    def screenshot(self, path: Path):
        try:
            self.page.screenshot(path=str(path))
        except Exception:
            pass

    def next_short(self):
        before = self.page.url
        try:
            self.page.keyboard.press("ArrowDown")
        except Exception:
            pass
        for _ in range(20):
            if self.page.url != before:
                return
            time.sleep(0.1)
        try:  # fallback: the on-screen "next" button
            self.page.locator("#navigation-button-down button").first.click(timeout=2000)
        except Exception:
            pass

    def close(self) -> Path | None:
        video = self.page.video if self.video_on else None
        path = Path(video.path()) if video else None   # known before close, written on close
        self.ctx.close()
        self._pw.stop()
        return path


def clean_title(raw: str) -> str:
    return re.sub(r"\s*-\s*YouTube\s*$", "", raw or "").strip()


def wait_title(b, previous_title: str | None, timeout: float = 4.0) -> str:
    """YouTube updates the tab title a moment after the URL; wait for the new one."""
    t0, title = time.time(), ""
    while time.time() - t0 < timeout:
        title = b.title()
        if title and title.lower() != "youtube" and title != previous_title:
            return title
        time.sleep(0.2)
    return "" if title.lower() == "youtube" or title == previous_title else title


def wait_short_id(b, previous: str | None, timeout: float = 15.0) -> str | None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = SHORT_RE.search(b.url())
        if m and m.group(1) != previous:
            return m.group(1)
        time.sleep(0.2)
    return None


def record_shorts(b, arm: str | None, idx: int, known: dict[str, str], n: int,
                  skip: float, dwell: float, header: str, shots: Path | None = None) -> list[dict]:
    """The recording loop: one row per Short (plus one screenshot per Short in `shots`)."""
    log, prev, prev_title = [], None, None
    for _ in range(3):   # the Shorts page sometimes shows no video id until it is advanced once
        if wait_short_id(b, None, timeout=20.0):
            break
        b.next_short()
    for pos in range(1, n + 1):
        vid = wait_short_id(b, prev, timeout=15.0)
        shown_at, t0 = now(), time.time()
        if vid is None:  # nothing new appeared -> count as unavailable and move on
            log.append({"position": pos, "video_id": "", "video_url": "", "title": "",
                        "label": "unavailable", "label_source": "timeout",
                        "target_seconds": 0, "seconds_on_screen": 0, "shown_at": shown_at})
            b.next_short()
            continue
        prev = vid
        title = wait_title(b, prev_title)
        prev_title = title or prev_title
        if shots is not None:
            time.sleep(0.5)                      # let the frame render
            b.overlay(f"{header}  |  Short {pos}/{n}")
            b.screenshot(shots / f"{pos:02d}_{vid}.png")
        if vid in known:
            label, source = known[vid], "earlier_label"
        else:
            label, source = None, "key"
            while label is None:
                waited = time.time() - t0
                b.overlay(f"{header}  |  Short {pos}/{n}  ({waited:.0f} s)\n"
                          "A = AI   H = human   U = broken   S = ad   (decide within ~3 s)")
                k = b.take_key()
                label = KEYS.get(k) if k else None
                if label is None:
                    time.sleep(0.1)
        target = 0.0 if label in ("unavailable", "ad") else target_seconds(arm, idx, label, skip, dwell)
        while time.time() - t0 < target:
            left = target - (time.time() - t0)
            b.overlay(f"{header}  |  Short {pos}/{n}  [{label.upper()}]  {left:4.0f} s")
            time.sleep(0.25)
        log.append({"position": pos, "video_id": vid,
                    "video_url": f"https://www.youtube.com/shorts/{vid}", "title": title,
                    "label": label, "label_source": source, "target_seconds": target,
                    "seconds_on_screen": round(time.time() - t0, 1), "shown_at": shown_at})
        if label not in ("unavailable", "ad"):
            known[vid] = label
        b.next_short()
    return log


def run_session(profile: dict, idx: int, args, browser_factory=Browser) -> dict:
    sid, eid = session_id(profile["profile"], idx), None
    eid = evidence_id(sid)
    arm = profile["arm"] or None
    labels = read_csv(LABELS_CSV)
    known = {r["video_id"]: r["label"] for r in labels}
    tmp = EVIDENCE / "_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    shots = tmp / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    started = now()
    b = browser_factory(profile["profile"], args.base_url, tmp)
    try:
        if idx < 0:  # warm-up: let the profile watch some typical content first
            q = WARMUP_QUERY[profile["profile_type"]].replace(" ", "+")
            b.goto(f"/results?search_query={q}")
            print(f"\nWARM-UP {sid}: in the browser, open and watch 3-5 of these videos "
                  f"(about 3 minutes in total). Then come back here and press Enter.")
            input()
        b.goto("/shorts")
        print(f"\nSESSION {sid}: press A / H / U inside the BROWSER window for every Short. "
              f"If YouTube shows a consent or captcha page, solve it in the browser first.")
        log = record_shorts(b, arm, idx, known, args.n, args.skip, args.dwell,
                            header=f"{sid} ({profile['profile_type']}, {arm or 'no arm'})",
                            shots=shots)
    finally:
        video = b.close()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(LOG_DIR / f"{sid}.csv", log, LOG_COLS)
    pngs = sorted(shots.glob("*.png"))
    if pngs:
        zdst = EVIDENCE / f"{eid}.zip"
        with zipfile.ZipFile(zdst, "w", zipfile.ZIP_STORED) as z:
            for f in pngs:
                z.write(f, arcname=f.name)
        print(f"screenshots ({len(pngs)}) -> {zdst.relative_to(ROOT)}  sha256 {sha256(zdst)[:16]}...")
    if video and video.exists():
        dst = EVIDENCE / f"{eid}{video.suffix}"
        shutil.move(str(video), dst)
        print(f"recording -> {dst.relative_to(ROOT)}  sha256 {sha256(dst)[:16]}...")
    shutil.rmtree(tmp, ignore_errors=True)

    by_id = {r["video_id"]: r for r in labels}
    for r in log:
        if r["label_source"] == "key" and r["label"] not in ("unavailable", "ad"):
            by_id[r["video_id"]] = {"video_id": r["video_id"], "video_url": r["video_url"],
                                    "title": r["title"], "label": r["label"],
                                    "labeled_by": who(), "labeled_at": r["shown_at"],
                                    "first_session_id": sid}
    write_csv(LABELS_CSV, list(by_id.values()), LABEL_COLS)

    n_shown, n_un, n_ai = summarise(log)
    row = {"session_id": sid, "account_id": profile["profile"],
           "profile_type": profile["profile_type"], "arm": arm or "", "session_idx": idx,
           "n_requested": n_shown, "n_unavailable": n_un, "n_ai": n_ai,
           "collected_at": started, "collected_by": who(), "evidence_id": eid}
    write_csv(SESSIONS_CSV, upsert_session(read_csv(SESSIONS_CSV), row), SESSION_COLS)

    from make_manifest import main as make_manifest   # refresh the SHA-256 manifest
    make_manifest()
    print(f"DONE {sid}: {n_shown} Shorts, {n_ai} AI, {n_un} unavailable.")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="show done / pending sessions")
    ap.add_argument("--next", action="store_true", help="record the next pending session")
    ap.add_argument("--profile", help="record a specific profile (e.g. c01)")
    ap.add_argument("--session", type=int, help="with --profile: -1, 0, 1 or 2")
    ap.add_argument("--redo", action="store_true", help="overwrite an existing session")
    ap.add_argument("--recount", action="store_true",
                    help="recompute counts in sessions.csv from the session logs")
    ap.add_argument("--n", type=int, default=N_SHORTS)
    ap.add_argument("--skip", type=float, default=SKIP_SECONDS)
    ap.add_argument("--dwell", type=float, default=DWELL_SECONDS)
    ap.add_argument("--base-url", default=BASE_URL, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.recount:
        print(f"recounted {recount()} sessions from data/collected/session_logs/")
        return
    profiles = load_profiles()
    done = {r["session_id"] for r in read_csv(SESSIONS_CSV)}
    order = plan(profiles, done)
    if args.plan or not (args.next or args.profile):
        n_done = sum(d for *_, d in order)
        print(f"{n_done}/{len(order)} sessions done")
        for p, idx, d in order:
            print(f"  [{'x' if d else ' '}] {session_id(p['profile'], idx):8s} "
                  f"{p['profile_type']:6s} {p['arm'] or '-'}")
        pending = [(p, i) for p, i, d in order if not d]
        if pending:
            print(f"next: python src/collect_session.py --next   ({session_id(pending[0][0]['profile'], pending[0][1])})")
        else:
            print("all sessions recorded -> next step: python src/build_videos_table.py --select")
        return
    if args.next:
        pending = [(p, i) for p, i, d in order if not d]
        if not pending:
            raise SystemExit("all sessions are already recorded")
        prof, idx = pending[0]
    else:
        prof = next((p for p in profiles if p["profile"] == args.profile), None)
        if prof is None or args.session is None:
            raise SystemExit("use --profile <id> --session <-1|0|1|2>")
        idx = args.session
        if idx not in SESSIONS[prof["profile_type"]]:
            raise SystemExit(f"session {idx} is not part of the design for {prof['profile_type']}")
    sid = session_id(prof["profile"], idx)
    if sid in done and not args.redo:
        raise SystemExit(f"{sid} is already recorded (use --redo to record it again)")
    if not previous_done(prof["profile"], idx, done):
        raise SystemExit(f"record the previous session of {prof['profile']} first")
    run_session(prof, idx, args)


if __name__ == "__main__":
    main()
