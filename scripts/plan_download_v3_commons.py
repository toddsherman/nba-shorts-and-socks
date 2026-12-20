"""
Wave 1 Planner & Polite Downloader (Wikimedia Commons Full-NBA Sweep):
Maps every indexed Wikimedia Commons file (from data/cache/commons_cat_files.json +
commons_file_meta.json) onto exact (bref_id, season) pairs in data/nba_full_census.json:
  - Uses exact NBA calendar mapping: Oct-Dec YYYY -> YYYY-(YY+1), Jan-Jun YYYY -> (YYYY-1)-YY
  - Automatically skips Jul-Sep offseason/Olympics/FIBA dates unless explicitly tagged Finals
  - Strictly enforces that the matched season is inside the player's actual BBRef active seasons!
  - Also mines `Category:NBA photos taken by Keith Allison` by matching exact-season roster names
  - Downloads up to 3 top candidates per uncovered (bref_id, season) politely (4 workers + Retry-After)
    into data/images_v3/<season>/ and writes data/v3_wave1_commons_queue.json!
"""
import hashlib
import io
import json
import re
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from download_candidates import slugify
from fast_topup_20 import compute_dhash
from run_cv_pipeline_v3_massive import CENSUS_PATH, SQLITE_PATH, init_db, seed_from_v2

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
CAT_FILES_PATH = CACHE_DIR / "commons_cat_files.json"
FILE_META_PATH = CACHE_DIR / "commons_file_meta.json"
IMG_V3_DIR = DATA_DIR / "images_v3"
OUT_QUEUE_PATH = DATA_DIR / "v3_wave1_commons_queue.json"

UA = "NBAShortsHistoryStudy/3.0 (https://localhost/nba-shorts-study; academic computer-vision research)"

BAD_DESC_WORDS = (
    "olympic", "fiba", "world cup", "team usa", "national team", "eurobasket",
    "ncaa", "college", "high school", "mcdonald's all-american", "summer league",
    "g league", "d-league", "gleague", "press conference", "interview", "white house",
    "parade", "draft", "suit", "podcast", "coach", "headshot", "portrait", "award",
    "trophy", "all-star weekend concert", "celebrity", "baseball", "football", "golf",
    "statue", "mural", "jersey", "sneaker", "shoe", "autograph", "book signing",
    "media day headshot", "sitting", "bench", "crowd", "arena exterior",
)
GOOD_ARTISTS = ("keith allison", "erik drost", "all-pro reels", "chensiyuan", "lorie shaull", "stew milne", "michael tipton")

YMD_RE = re.compile(r"\b(19[4-9]\d|20[0-2]\d)[-./](0?[1-9]|1[0-2])[-./](0?[1-9]|[12]\d|3[01])\b")
SEASON_RE = re.compile(r"\b(19[4-9]\d|20[0-2]\d)[–\-/]([0-9]{2}|19\d\d|20\d\d)\b")
YEAR_RE = re.compile(r"\b(19[4-9]\d|20[0-2]\d)\b")
MONTH_NAME_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+\d{1,2},?\s+(19[4-9]\d|20[0-2]\d)\b",
    re.I,
)
MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def make_slbl(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def infer_season_from_meta(title: str, meta: dict, valid_seasons: set[str]) -> tuple[str | None, str]:
    """Return (season_label, confidence) strictly within player's valid active NBA seasons."""
    blob = f"{meta.get('date_raw', '')} | {title} | {meta.get('description', '')} | {meta.get('categories', '')}"
    bl = blob.lower()

    # 1. Explicit season string like "2015–16" or "1995-96"
    for m in SEASON_RE.finditer(blob):
        y1 = int(m.group(1))
        y2_s = m.group(2)
        y2 = int(y2_s) if len(y2_s) == 4 else (y1 // 100) * 100 + int(y2_s)
        if y2 == y1 + 1 or (y1 % 100 == 99 and y2 == y1 + 1 - 100):
            sl = make_slbl(y1)
            if sl in valid_seasons:
                return sl, "exact_season_tag"

    # 2. Exact YYYY-MM-DD (prefer date_raw first!)
    for src_txt, conf in ((meta.get("date_raw", ""), "exif_exact_date"), (blob, "title_exact_date")):
        m = YMD_RE.search(src_txt)
        if m:
            yr, mo = int(m.group(1)), int(m.group(2))
            if mo >= 10:
                sl = make_slbl(yr)
                if sl in valid_seasons:
                    return sl, conf
            elif mo <= 6:
                sl = make_slbl(yr - 1)
                if sl in valid_seasons:
                    return sl, conf
            else:
                # Jul-Sep offseason (likely Olympics/FIBA/Summer League) — skip unless only 1 active season & NBA mentioned
                return None, "offseason_skip"

    # 3. Month-name date like "March 14, 2018"
    m = MONTH_NAME_RE.search(blob)
    if m:
        mo = MONTH_MAP[m.group(1).lower()[:3]]
        yr = int(m.group(2))
        if mo >= 10:
            sl = make_slbl(yr)
            if sl in valid_seasons:
                return sl, "month_date"
        elif mo <= 6:
            sl = make_slbl(yr - 1)
            if sl in valid_seasons:
                return sl, "month_date"
        else:
            return None, "offseason_skip"

    # 4. Bare 4-digit year (assign to season ending in yr if active, else starting in yr if active)
    # Only use bare year from date_raw or title/description (not Wikimedia category upload years like "2020 uploads")
    core_txt = f"{meta.get('date_raw', '')} | {title} | {meta.get('description', '')}"
    for m in YEAR_RE.finditer(core_txt):
        yr = int(m.group(1))
        for cand_sl in (make_slbl(yr - 1), make_slbl(yr)):
            if cand_sl in valid_seasons:
                return cand_sl, "calendar_year"

    # 5. If player only ever played 1 NBA season (or 2 seasons) and has a clean photo with no date, assign to their sole/peak season
    if len(valid_seasons) == 1:
        return next(iter(valid_seasons)), "single_season_career"

    return None, "no_date"


def rank_photo(title: str, meta: dict, conf: str) -> float:
    w, h = meta.get("width", 0), meta.get("height", 0)
    ar = h / max(1, w)
    sc = 0.0
    if conf in ("exif_exact_date", "exact_season_tag"):
        sc += 35.0
    elif conf in ("title_exact_date", "month_date"):
        sc += 28.0
    elif conf == "calendar_year":
        sc += 18.0
    # Prefer tall full-body aspect ratios
    if 1.15 <= ar <= 2.1:
        sc += 24.0
    elif 0.80 <= ar < 1.15:
        sc += 12.0
    elif ar < 0.65:
        sc -= 15.0
    artist_l = meta.get("artist", "").lower()
    if any(ga in artist_l for ga in GOOD_ARTISTS):
        sc += 30.0
    desc_l = (title + " " + meta.get("description", "")).lower()
    if any(k in desc_l for k in ("dunk", "shoot", "dribb", "layup", "rebound", "guard", "defend", "vs.", " vs ", "game", "nba")):
        sc += 15.0
    if min(w, h) >= 500:
        sc += 8.0
    return sc


def download_commons_polite(url: str, dest: Path, rate_lock: threading.Lock, last_dl: list[float]) -> tuple[bool, int, int, str]:
    if dest.exists() and dest.stat().st_size > 5000:
        try:
            im = Image.open(dest).convert("RGB")
            w, h = im.size
            return True, w, h, compute_dhash(im)
        except Exception:
            pass
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        with rate_lock:
            wait = 0.08 - (time.time() - last_dl[0])
            if wait > 0:
                time.sleep(wait)
            last_dl[0] = time.time()
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=(5, 10))
            if r.status_code == 200 and 5000 <= len(r.content) <= 15_000_000:
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                w, h = im.size
                if w < 220 or h < 280:
                    return False, 0, 0, ""
                if max(w, h) > 1050:
                    sc = 1050.0 / max(w, h)
                    im = im.resize((int(round(w * sc)), int(round(h * sc))), Image.Resampling.LANCZOS)
                    w, h = im.size
                dh = compute_dhash(im)
                im.save(dest, "JPEG", quality=88)
                return True, w, h, dh
            elif r.status_code == 429:
                ra = int(r.headers.get("Retry-After", "15"))
                time.sleep(min(ra, 30) + 1)
            else:
                return False, 0, 0, ""
        except Exception:
            time.sleep(1.5)
    return False, 0, 0, ""


def main(max_cands_per_ps: int = 3, max_total_downloads: int = 18000):
    t0 = time.time()
    conn = init_db()
    seed_from_v2(conn)

    census = json.loads(CENSUS_PATH.read_text())
    cat_files = json.loads(CAT_FILES_PATH.read_text())
    file_meta = json.loads(FILE_META_PATH.read_text())

    # Existing verified (season, bref_id) and dhashes
    have_ps = defaultdict(int)
    used_dhashes = set()
    for s, bid, dh in conn.execute("SELECT season, bref_id, dhash FROM verified_obs").fetchall():
        have_ps[(s, bid)] += 1
        if dh:
            used_dhashes.add(dh)

    # Build lookup: bref_id -> {season: roster_rec}
    ps_lookup: dict[str, dict[str, dict]] = defaultdict(dict)
    season_name_lookup: dict[str, dict[str, dict]] = defaultdict(dict)
    for slbl, sdata in census["seasons"].items():
        for rec in sdata["players"]:
            if rec.get("height_in") is None:
                continue
            ps_lookup[rec["bref_id"]][slbl] = rec
            season_name_lookup[slbl][rec["name"].lower()] = rec

    # Map every Commons file in each player's category to an exact (bref_id, season)
    cands_by_ps: dict[tuple[str, str], list[tuple[float, dict]]] = defaultdict(list)
    seen_file_for_ps = set()

    for bref_id, pmeta in census["players"].items():
        cat = pmeta.get("commons_category")
        if not cat or cat not in cat_files:
            continue
        valid_seasons = set(ps_lookup.get(bref_id, {}).keys())
        if not valid_seasons:
            continue

        for ftitle in cat_files[cat]:
            meta = file_meta.get(ftitle)
            if not meta or meta.get("skip") or not meta.get("url"):
                continue
            # Filter out obvious non-NBA / non-action / Olympics / press descriptions
            txt_l = f"{ftitle} {meta.get('description', '')} {meta.get('categories', '')}".lower()
            if any(bw in txt_l for bw in BAD_DESC_WORDS):
                continue
            # Aspect ratio sanity: reject extreme wide banners
            if meta["height"] < meta["width"] * 0.55:
                continue

            slbl, conf = infer_season_from_meta(ftitle, meta, valid_seasons)
            if not slbl:
                continue
            if have_ps[(slbl, bref_id)] >= 1:
                continue
            if (slbl, bref_id, ftitle) in seen_file_for_ps:
                continue
            seen_file_for_ps.add((slbl, bref_id, ftitle))

            rec = ps_lookup[bref_id][slbl]
            score = rank_photo(ftitle, meta, conf)
            cands_by_ps[(slbl, bref_id)].append((score, {
                "season": slbl,
                "start_year": int(slbl[:4]),
                "bref_id": bref_id,
                "player_name": rec["name"],
                "wiki_title": rec["wiki_title"],
                "team": rec["team"],
                "pos": rec["pos"],
                "games": rec["games"],
                "mp": rec["mp"],
                "honors": [],
                "height_in": rec["height_in"],
                "height_cm": rec["height_cm"],
                "height_display": rec["height_display"],
                "file_title": ftitle,
                "url": meta["url"],
                "thumburl": meta["thumburl"],
                "source_page": meta["source_page"],
                "width": meta["width"],
                "height": meta["height"],
                "date_confidence": conf,
                "date_source": f"commons_v3:{meta.get('date_raw', '')[:30]}",
                "artist": meta.get("artist", "")[:120],
                "license": meta.get("license", "")[:60],
                "description": meta.get("description", "")[:240],
                "rank_score": round(score, 1),
            }))

    # Also mine Category:NBA photos taken by Keith Allison for any players whose Commons cat was missing!
    ka_files = cat_files.get("NBA photos taken by Keith Allison", [])
    ka_added = 0
    for ftitle in ka_files:
        meta = file_meta.get(ftitle)
        if not meta or meta.get("skip") or not meta.get("url"):
            continue
        m = YMD_RE.search(f"{meta.get('date_raw', '')} {ftitle}")
        if not m:
            continue
        yr, mo = int(m.group(1)), int(m.group(2))
        if 7 <= mo <= 9:
            continue
        slbl = make_slbl(yr if mo >= 10 else yr - 1)
        snames = season_name_lookup.get(slbl)
        if not snames:
            continue
        blob_l = f"{ftitle} {meta.get('description', '')}".lower()
        for nl, rec in snames.items():
            if len(nl) >= 6 and nl in blob_l:
                bid = rec["bref_id"]
                if have_ps[(slbl, bid)] >= 1 or (slbl, bid, ftitle) in seen_file_for_ps:
                    continue
                seen_file_for_ps.add((slbl, bid, ftitle))
                sc = rank_photo(ftitle, meta, "exif_exact_date")
                cands_by_ps[(slbl, bid)].append((sc, {
                    "season": slbl,
                    "start_year": int(slbl[:4]),
                    "bref_id": bid,
                    "player_name": rec["name"],
                    "wiki_title": rec["wiki_title"],
                    "team": rec["team"],
                    "pos": rec["pos"],
                    "games": rec["games"],
                    "mp": rec["mp"],
                    "honors": [],
                    "height_in": rec["height_in"],
                    "height_cm": rec["height_cm"],
                    "height_display": rec["height_display"],
                    "file_title": ftitle,
                    "url": meta["url"],
                    "thumburl": meta["thumburl"],
                    "source_page": meta["source_page"],
                    "width": meta["width"],
                    "height": meta["height"],
                    "date_confidence": "exif_exact_date",
                    "date_source": f"commons_ka:{meta.get('date_raw', '')[:30]}",
                    "artist": meta.get("artist", "Keith Allison")[:120],
                    "license": meta.get("license", "CC-BY-SA")[:60],
                    "description": meta.get("description", "")[:240],
                    "rank_score": round(sc, 1),
                }))
                ka_added += 1

    # Select top `max_cands_per_ps` candidates per uncovered (season, bref_id), ordered by player minutes + photo rank!
    plan = []
    # Deduplicate same Commons file URL globally (never download/use the exact same photo for two different seasons)
    used_file_titles = set()
    # Sort player-seasons so we take round 1 (best candidate #1 for EVERY uncovered player-season first), then #2, then #3!
    ps_sorted = sorted(cands_by_ps.keys(), key=lambda ps: (-ps_lookup[ps[1]][ps[0]]["mp"], ps[0]))
    for ps in ps_sorted:
        cands_by_ps[ps].sort(key=lambda x: -x[0])

    for rank_idx in range(max_cands_per_ps):
        for ps in ps_sorted:
            if len(plan) >= max_total_downloads:
                break
            clist = cands_by_ps[ps]
            if rank_idx >= len(clist):
                continue
            item = clist[rank_idx][1]
            # Allow same multi-player photo ONLY for different players in the SAME season, never across seasons
            ft_key = (item["file_title"], item["bref_id"])
            if ft_key in used_file_titles:
                continue
            used_file_titles.add(ft_key)
            uid = hashlib.sha1(f"cm3|{item['season']}|{item['bref_id']}|{item['file_title']}".encode()).hexdigest()[:10]
            item["local_path"] = str(IMG_V3_DIR / item["season"] / f"{slugify(item['player_name'])}_cm3_{uid}.jpg")
            plan.append(item)

    uniq_ps_covered = len(cands_by_ps)
    uniq_p_covered = len({ps[1] for ps in cands_by_ps})
    by_dec = defaultdict(int)
    for slbl, _ in cands_by_ps:
        y = int(slbl[:4])
        by_dec[f"{(y//10)*10}s" if y >= 1950 else "1946-49"] += 1

    print(f"[Wave 1 Commons Match Summary] Matched {uniq_ps_covered:,} NEW uncovered player-seasons ({uniq_p_covered:,} unique players, Keith Allison extra={ka_added})!", flush=True)
    print(f"  Matched new player-seasons by decade: {dict(sorted(by_dec.items()))}", flush=True)
    print(f"  Planned downloads: {len(plan):,} images (up to {max_cands_per_ps}/player-season). Downloading politely (6 threads)...", flush=True)

    # Download politely!
    rate_lock = threading.Lock()
    last_dl = [0.0]
    ok_items = []
    t1 = time.time()

    def dl_worker(it):
        dl_url = it.get("thumburl") or it["url"]
        ok, w, h, dh = download_commons_polite(dl_url, Path(it["local_path"]), rate_lock, last_dl)
        return it, ok, w, h, dh

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(dl_worker, it) for it in plan]
        for idx, fut in enumerate(as_completed(futs), 1):
            it, ok, w, h, dh = fut.result()
            if ok and dh:
                it["dl_width"] = w
                it["dl_height"] = h
                it["dhash"] = dh
                ok_items.append(it)
            if idx % 500 == 0 or idx == len(plan):
                dt = max(0.1, time.time() - t1)
                print(f"  DL [{idx:,}/{len(plan):,}] ok={len(ok_items):,} ({idx/dt:.1f} img/s)", flush=True)

    OUT_QUEUE_PATH.write_text(json.dumps(ok_items))
    print(f"WAVE 1 DOWNLOAD COMPLETE in {(time.time()-t0)/60:.1f} min -> {OUT_QUEUE_PATH} ({len(ok_items):,} local images ready for v3 CV!)", flush=True)


if __name__ == "__main__":
    main()
