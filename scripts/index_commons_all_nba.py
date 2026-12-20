"""
Phase 1B (Polite Sequential Wikimedia Commons All-NBA Photo Index):
Strictly follows Wikimedia API etiquette (single persistent session, sequential requests,
polite pacing, automatic Retry-After backoff — zero HTTP 429 storms!).

Indexes ALL 2,432 NBA player Commons categories from data/nba_full_census.json
plus Category:NBA photos taken by Keith Allison:
  Stage 1: `list=categorymembers&cmtype=file&cmlimit=500` (~2,433 calls, ~9 min)
  Stage 2: Batched `prop=imageinfo` at 50 unique File: titles per POST (~3-4 min)

Saves incrementally to:
  - data/cache/commons_cat_files.json
  - data/cache/commons_file_meta.json
"""
import html as html_lib
import json
import re
import time
from pathlib import Path

import requests

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
CENSUS_PATH = DATA_DIR / "nba_full_census.json"
CAT_FILES_PATH = CACHE_DIR / "commons_cat_files.json"
FILE_META_PATH = CACHE_DIR / "commons_file_meta.json"

UA = "NBAShortsHistoryStudy/3.0 (https://localhost/nba-shorts-study; academic computer-vision research)"
TAG_RE = re.compile(r"<[^>]+>")
BAD_EXT = (".svg", ".ogv", ".webm", ".ogg", ".pdf", ".tif", ".tiff", ".gif", ".wav", ".mp3", ".flac", ".stl", ".xcf")
BAD_NAME_WORDS = (
    "logo", "signature", "autograph", "jersey_number", "retired", "banner",
    "trophy", "medal", "ring", "statue", "mural", "graffiti", "shoe", "sneaker",
    "book", "cover", "headshot", "mugshot", "cropped_face", "flag_of", "map_of",
    "parade", "white_house", "obama", "trump", "biden", "press_conference",
    "interview", "draft", "suit", "podcast", "coach", "coaching", "gm_", "mayor",
)


def clean_html(s: str) -> str:
    if not s:
        return ""
    return html_lib.unescape(TAG_RE.sub(" ", str(s))).strip()


def is_candidate_filename(title: str) -> bool:
    tl = title.lower()
    if any(tl.endswith(ext) for ext in BAD_EXT):
        return False
    if any(w in tl for w in BAD_NAME_WORDS):
        return False
    return True


def polite_request(sess: requests.Session, method: str, params: dict, min_gap: float, last_ts: list[float]) -> dict | None:
    for attempt in range(5):
        wait = min_gap - (time.time() - last_ts[0])
        if wait > 0:
            time.sleep(wait)
        last_ts[0] = time.time()
        try:
            if method == "POST":
                r = sess.post("https://commons.wikimedia.org/w/api.php", data=params, timeout=25)
            else:
                r = sess.get("https://commons.wikimedia.org/w/api.php", params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            elif r.status_code == 429:
                ra = int(r.headers.get("Retry-After", "25"))
                print(f"  [Commons 429] honoring Retry-After={ra}s...", flush=True)
                time.sleep(ra + 2)
            else:
                time.sleep(2 * (attempt + 1))
        except Exception as e:
            print(f"  [Commons ERR] {e}", flush=True)
            time.sleep(2 * (attempt + 1))
    return None


def list_category_filenames(sess: requests.Session, cat: str, last_ts: list[float], max_files: int = 250) -> list[str]:
    out = []
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{cat}" if not cat.startswith("Category:") else cat,
        "cmtype": "file",
        "cmlimit": "500",
        "format": "json",
    }
    cont = {}
    while len(out) < max_files:
        data = polite_request(sess, "GET", {**params, **cont}, 0.22, last_ts)
        if not data:
            break
        for m in data.get("query", {}).get("categorymembers", []):
            t = m.get("title", "")
            if t and is_candidate_filename(t):
                out.append(t)
        if "continue" in data and len(out) < max_files:
            cont = data["continue"]
        else:
            break
    return out[:max_files]


def fetch_imageinfo_batch(sess: requests.Session, titles: list[str], last_ts: list[float]) -> dict[str, dict]:
    params = {
        "action": "query",
        "titles": "|".join(titles),
        "prop": "imageinfo",
        "iiprop": "url|size|extmetadata",
        "iiurlwidth": "900",
        "format": "json",
    }
    data = polite_request(sess, "POST", params, 0.30, last_ts)
    out = {}
    if not data:
        return out
    for pg in data.get("query", {}).get("pages", {}).values():
        title = pg.get("title", "")
        ii_list = pg.get("imageinfo") or []
        if not title or not ii_list:
            continue
        ii = ii_list[0]
        w = int(ii.get("width") or 0)
        h = int(ii.get("height") or 0)
        if w < 220 or h < 280:
            out[title] = {"skip": True}
            continue
        ext = ii.get("extmetadata") or {}
        dt = clean_html((ext.get("DateTimeOriginal") or ext.get("DateTime") or {}).get("value", ""))[:60]
        desc = clean_html((ext.get("ImageDescription") or {}).get("value", ""))[:240]
        artist = clean_html((ext.get("Artist") or {}).get("value", ""))[:110]
        lic = clean_html((ext.get("LicenseShortName") or {}).get("value", ""))[:50]
        cats = clean_html((ext.get("Categories") or {}).get("value", ""))[:280]
        out[title] = {
            "url": ii.get("url", ""),
            "thumburl": ii.get("thumburl") or ii.get("url", ""),
            "source_page": ii.get("descriptionurl", ""),
            "width": w,
            "height": h,
            "date_raw": dt,
            "description": desc,
            "artist": artist,
            "license": lic,
            "categories": cats,
        }
    return out


def main():
    t0 = time.time()
    census = json.loads(CENSUS_PATH.read_text())
    cats = sorted({p["commons_category"] for p in census["players"].values() if p.get("commons_category")})
    if "NBA photos taken by Keith Allison" not in cats:
        cats.append("NBA photos taken by Keith Allison")

    cat_files = json.loads(CAT_FILES_PATH.read_text()) if CAT_FILES_PATH.exists() else {}
    todo_cats = [c for c in cats if c not in cat_files]
    print(f"[Stage 1: Polite Sequential Commons Index] total={len(cats)}, cached={len(cat_files)}, todo={len(todo_cats)}", flush=True)

    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    last_ts = [0.0]

    for idx, c in enumerate(todo_cats, 1):
        lim = 2500 if c == "NBA photos taken by Keith Allison" else 220
        cat_files[c] = list_category_filenames(sess, c, last_ts, max_files=lim)
        if idx % 150 == 0 or idx == len(todo_cats):
            CAT_FILES_PATH.write_text(json.dumps(cat_files))
            tot_f = sum(len(v) for v in cat_files.values())
            print(f"  Stage 1 [{idx:4d}/{len(todo_cats)}] total_file_refs={tot_f:,} [{time.time()-t0:.0f}s]", flush=True)

    all_titles = sorted({t for fl in cat_files.values() for t in fl})
    file_meta = json.loads(FILE_META_PATH.read_text()) if FILE_META_PATH.exists() else {}
    todo_titles = [t for t in all_titles if t not in file_meta]
    print(f"[Stage 2: Batched ImageInfo (50/call)] unique_files={len(all_titles):,}, cached={len(file_meta):,}, todo={len(todo_titles):,}", flush=True)

    batches = [todo_titles[i : i + 50] for i in range(0, len(todo_titles), 50)]
    t1 = time.time()
    for b_idx, batch in enumerate(batches, 1):
        res = fetch_imageinfo_batch(sess, batch, last_ts)
        file_meta.update(res)
        if b_idx % 50 == 0 or b_idx == len(batches):
            FILE_META_PATH.write_text(json.dumps(file_meta))
            print(f"  Stage 2 [{b_idx:4d}/{len(batches)} batches] meta_count={len(file_meta):,} [{time.time()-t1:.0f}s]", flush=True)

    valid_cnt = sum(1 for v in file_meta.values() if not v.get("skip") and v.get("url"))
    print(f"\nCOMMONS INDEX COMPLETE in {(time.time()-t0)/60:.1f} min! {valid_cnt:,} valid photos indexed across {len(cat_files):,} categories!", flush=True)


if __name__ == "__main__":
    main()
