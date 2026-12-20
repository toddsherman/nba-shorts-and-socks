"""
Wave 2 Harvester (All-81-Season Non-Commons & Uncovered Player-Seasons):
Targets player-seasons across ALL 81 NBA seasons (1946–47 through 2026–27) that
do NOT have a verified observation yet (default: players with commons_category=None
first, OR --include-commons to also fill uncovered players whose Commons cat had no
season-dated full-body photo!).

Uses balanced round-robin selection across all 81 seasons (highest minutes played first)
so every decade from 1946 to 2027 expands evenly, querying Flickr (for 2005-2027) and
clean unwatermarked DDGS editorial/card searches (for 1946-2027), downloading with a
strict 4s timeout across 32 threads into data/images_v3/<season>/.
"""
import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ddgs import DDGS

sys.path.insert(0, str(Path(__file__).parent))
from download_candidates import slugify
from fast_topup_20 import download_fast
from fill_photo_gaps import BAD_TITLE_WORDS, domain_bonus, flickr_search, is_clean_url
from run_cv_pipeline_v3_massive import CENSUS_PATH, init_db, seed_from_v2

DATA_DIR = Path("data")
IMG_V3_DIR = DATA_DIR / "images_v3"
SEEN_URLS_PATH = DATA_DIR / "cache" / "v3_seen_urls.json"


def search_one_player_season(rec: dict, slbl: str, y1: int, y2: int, max_urls: int = 3) -> list[dict]:
    pname = rec["name"]
    bref_id = rec["bref_id"]
    team = rec.get("team", "")
    team_short = team.split()[-1] if team else ""
    yr_tok = str(y2) if y1 < 2026 else "2026"

    hits = []
    # 1. Flickr for modern 2005-2027 seasons (fast, crisp, exact-date)
    if y1 >= 2005:
        for fq in (f"{pname} {yr_tok} NBA",):
            for fr in flickr_search(fq, max_results=12):
                txt = f"{fr['title']} {fr['description']}".lower()
                if any(bw in txt for bw in BAD_TITLE_WORDS):
                    continue
                if fr["height"] < 280 or fr["width"] < 220 or fr["height"] < fr["width"] * 0.65:
                    continue
                fr["date_confidence"] = "calendar_year" if (str(y1) in txt or str(y2) in txt) else "search_season"
                fr["date_source"] = f"flickr_v3:{fq}"
                hits.append(fr)

    # 2. Targeted DDGS editorial / vintage-card search
    ddgs = DDGS()
    if y1 <= 1958:
        q = f'"{pname}" {team_short} basketball player'.strip()
    elif y1 <= 1984:
        q = f'"{pname}" {y1} OR {y2} NBA basketball'.strip()
    elif y1 <= 2004:
        q = f'"{pname}" {yr_tok} {team_short} NBA'.strip()
    else:
        q = f'"{pname}" {yr_tok} {team_short} NBA game'.strip()

    queries = [q]
    if team_short:
        queries.append(f'"{pname}" {team_short} basketball')
    else:
        queries.append(f'"{pname}" NBA basketball')

    for q_idx, q_str in enumerate(queries):
        if q_idx > 0 and len(hits) >= 2:
            break
        try:
            raw = list(ddgs.images(q_str, max_results=10))
        except Exception:
            time.sleep(0.8)
            raw = []

        for r in raw:
            u = r.get("image") or ""
            t = r.get("title") or ""
            w = int(r.get("width") or 0)
            h = int(r.get("height") or 0)
            if w < 220 or h < 280 or h < w * 0.65:
                continue
            if not is_clean_url(u, t, allow_getty=False):
                continue
            hits.append({
                "source": "web_editorial",
                "title": t[:140],
                "description": t[:220],
                "url": u,
                "source_page": r.get("url") or u,
                "width": w,
                "height": h,
                "artist": urllib.parse.urlparse(r.get("url") or u).netloc,
                "license": "Editorial / Web Archive",
                "date_confidence": "calendar_year" if (str(y1) in t or str(y2) in t) else ("team_stint" if q_idx > 0 else "search_season"),
                "date_source": f"ddgs_v3:{q_str}",
            })

    hits.sort(key=lambda x: -(domain_bonus(x["url"]) + (20 if x["source"] == "flickr" else 0) + (14 if x["height"] > x["width"] * 1.1 else 0)))
    out = []
    seen_u = set()
    for h in hits:
        if h["url"] in seen_u:
            continue
        seen_u.add(h["url"])
        uid = hashlib.sha1(f"nc3|{slbl}|{bref_id}|{h['url']}".encode()).hexdigest()[:10]
        out.append({
            "season": slbl,
            "start_year": y1,
            "bref_id": bref_id,
            "player_name": pname,
            "wiki_title": rec["wiki_title"],
            "team": team,
            "pos": rec["pos"],
            "games": rec["games"],
            "mp": rec["mp"],
            "honors": [],
            "height_in": rec["height_in"],
            "height_cm": rec["height_cm"],
            "height_display": rec["height_display"],
            "file_title": f"{h['source']}:{h['title'][:60]}",
            "url": h["url"],
            "thumburl": h["url"],
            "source_page": h["source_page"],
            "width": h["width"],
            "height": h["height"],
            "date_confidence": h["date_confidence"],
            "date_source": h["date_source"],
            "artist": h["artist"][:120],
            "license": h["license"][:60],
            "description": h["description"][:240],
            "rank_score": 52.0,
            "local_path": str(IMG_V3_DIR / slbl / f"{slugify(pname)}_nc3_{uid}.jpg"),
        })
        if len(out) >= max_urls:
            break
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/v3_wave2a_noncommons_queue.json")
    parser.add_argument("--limit-ps", type=int, default=2800, help="Max player-seasons to search in this wave")
    parser.add_argument("--max-urls-per-ps", type=int, default=3)
    parser.add_argument("--only-no-commons", action="store_true", help="Only target players without a Wikimedia Commons category")
    parser.add_argument("--min-mp", type=int, default=0, help="Optional minimum minutes played filter")
    parser.add_argument("--year-min", type=int, default=1946)
    parser.add_argument("--year-max", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-from", nargs="*", default=[], help="Skip (season, bref_id) already queued in these files")
    args = parser.parse_args()

    t0 = time.time()
    conn = init_db()
    seed_from_v2(conn)
    census = json.loads(CENSUS_PATH.read_text())

    have_ps = {(s, bid) for s, bid in conn.execute("SELECT season, bref_id FROM verified_obs").fetchall()}
    for sf in args.skip_from:
        sp = Path(sf)
        if sp.exists():
            for x in json.loads(sp.read_text()):
                have_ps.add((x["season"], x["bref_id"]))
    used_dhashes = {r[0] for r in conn.execute("SELECT dhash FROM verified_obs WHERE dhash != ''").fetchall()}
    seen_urls = set(json.loads(SEEN_URLS_PATH.read_text())) if SEEN_URLS_PATH.exists() else set()

    # Build round-robin queue across all 81 seasons so every era fills evenly from top-minutes down!
    per_season_lists = {}
    for slbl in sorted(census["seasons"].keys()):
        y1 = int(slbl[:4])
        if not (args.year_min <= y1 <= args.year_max):
            continue
        lst = []
        for rec in census["seasons"][slbl]["players"]:
            if rec.get("height_in") is None:
                continue
            if (slbl, rec["bref_id"]) in have_ps:
                continue
            if args.only_no_commons and rec.get("commons_category"):
                continue
            if rec.get("mp", 0) < args.min_mp:
                continue
            lst.append((slbl, y1, y1 + 1, rec))
        if lst:
            per_season_lists[slbl] = lst

    targets = []
    idx = 0
    while len(targets) < args.limit_ps:
        added_round = 0
        for slbl in sorted(per_season_lists.keys()):
            lst = per_season_lists[slbl]
            if idx < len(lst):
                targets.append(lst[idx])
                added_round += 1
                if len(targets) >= args.limit_ps:
                    break
        if added_round == 0:
            break
        idx += 1

    print(f"[Wave 2 Harvest] Searching {len(targets):,} uncovered player-seasons across {len(per_season_lists)} seasons (only_no_commons={args.only_no_commons})...", flush=True)
    if not targets:
        return

    url_lock = threading.Lock()
    to_download = []

    def s_worker(tup):
        slbl, y1, y2, rec = tup
        cands = search_one_player_season(rec, slbl, y1, y2, max_urls=args.max_urls_per_ps)
        kept = []
        with url_lock:
            for c in cands:
                if c["url"] not in seen_urls:
                    seen_urls.add(c["url"])
                    kept.append(c)
        return kept

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(s_worker, t) for t in targets]
        for i, fut in enumerate(as_completed(futs), 1):
            to_download.extend(fut.result())
            if i % 250 == 0 or i == len(targets):
                print(f"  Search [{i:4d}/{len(targets):,}] fresh_urls={len(to_download):,} [{time.time()-t0:.0f}s]", flush=True)

    SEEN_URLS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEEN_URLS_PATH.write_text(json.dumps(sorted(seen_urls)))

    print(f"Downloading {len(to_download):,} fresh URLs (32 threads, 4s timeout)...", flush=True)
    t1 = time.time()
    ok_items = []
    dh_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=32) as ex:
        futs = {ex.submit(download_fast, it["url"], Path(it["local_path"])): it for it in to_download}
        for i, fut in enumerate(as_completed(futs), 1):
            it = futs[fut]
            ok, w, h, dh = fut.result()
            if ok and dh:
                with dh_lock:
                    if dh not in used_dhashes:
                        used_dhashes.add(dh)
                        it["dl_width"] = w
                        it["dl_height"] = h
                        it["dhash"] = dh
                        ok_items.append(it)
            if i % 500 == 0 or i == len(to_download):
                dt = max(0.1, time.time() - t1)
                print(f"  DL [{i:,}/{len(to_download):,}] ok={len(ok_items):,} ({i/dt:.1f} img/s)", flush=True)

    Path(args.out).write_text(json.dumps(ok_items))
    print(f"HARVEST COMPLETE in {(time.time()-t0)/60:.1f} min -> {args.out} ({len(ok_items):,} local images across {len({(x['season'], x['bref_id']) for x in ok_items}):,} player-seasons!)", flush=True)


if __name__ == "__main__":
    main()
