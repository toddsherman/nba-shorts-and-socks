"""
Stage 4B (Fast Parallel Refill to 20/season):
Harvests & downloads fresh full-body distinct candidates for every season below 20
verified samples using 4 parallel search workers + 20 parallel download threads.
"""
import hashlib
import json
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ddgs import DDGS

sys.path.insert(0, str(Path(__file__).parent))
from download_candidates import IMG_DIR, download_one, slugify
from fill_photo_gaps import BAD_TITLE_WORDS, domain_bonus, flickr_search, is_clean_url

DATA_DIR = Path("data")
RESULTS_V2_PATH = DATA_DIR / "season_results_v2.json"
ROSTER_V2_PATH = DATA_DIR / "seasons_roster_expanded.json"
CANDS_V2_PATH = DATA_DIR / "photo_candidates_v2.json"
QUEUE_V2_PATH = DATA_DIR / "download_queue_v2.json"
REFILL20_QUEUE_PATH = DATA_DIR / "refill20_queue.json"


def main(target: int = 20):
    sr = json.loads(RESULTS_V2_PATH.read_text())
    roster = json.loads(ROSTER_V2_PATH.read_text())
    cands = json.loads(CANDS_V2_PATH.read_text())
    existing_queue = json.loads(QUEUE_V2_PATH.read_text())

    used_urls = {it["url"] for it in existing_queue}
    used_dhashes = {it.get("dhash", "") for it in existing_queue if it.get("dhash")}
    url_lock = threading.Lock()

    thin = [(s, len(sr.get(s, []))) for s in sorted(roster.keys()) if len(sr.get(s, [])) < target]
    print(f"Refilling {len(thin)}/81 seasons below {target} samples (current total={sum(len(v) for v in sr.values())})...")
    if not thin:
        return

    def plan_season(s_info_tuple):
        slbl, have_n = s_info_tuple
        need = target - have_n
        # ~4.8x fresh candidates per needed verified photo (cap 72 for very thin early BAA/50s seasons)
        plan_cnt = max(12, min(72, int(need * 4.8)))

        sinfo = roster[slbl]
        y1, y2 = sinfo["start_year"], sinfo["end_year"]
        have_by_p = {}
        for r in sr.get(slbl, []):
            have_by_p[r["wiki_title"]] = have_by_p.get(r["wiki_title"], 0) + 1

        season_new = []

        # 1. Grab unused candidates already discovered in photo_candidates_v2.json!
        for c in cands.get(slbl, []):
            if len(season_new) >= plan_cnt:
                break
            with url_lock:
                if c["url"] in used_urls:
                    continue
                used_urls.add(c["url"])
            season_new.append(c)

        # 2. Fresh full-body action searches across players with fewest samples first
        if len(season_new) < plan_cnt:
            ddgs = DDGS()
            p_ordered = sorted(sinfo["candidates"], key=lambda p: (have_by_p.get(p["wiki_title"], 0), -p["priority"]))
            max_add_per_p = 10 if y1 <= 1956 else (7 if y1 <= 1967 else 5)
            for p in p_ordered:
                if len(season_new) >= plan_cnt:
                    break
                pname = p["name"]
                wt = p["wiki_title"]
                team = p.get("team", "")
                team_short = team.split()[-1] if team else ""

                hits = []
                if y1 >= 2002:
                    for fq in [f"{pname} {y2 if y1 < 2026 else 2026}", f"{pname} {y1} {team_short}".strip()]:
                        for fr in flickr_search(fq, max_results=14):
                            txt = f"{fr['title']} {fr['description']}".lower()
                            if any(bw in txt for bw in BAD_TITLE_WORDS):
                                continue
                            if fr["height"] < 300 or fr["width"] < 220 or fr["height"] < fr["width"] * 0.68:
                                continue
                            fr["date_confidence"] = "calendar_year" if (str(y1) in txt or str(y2) in txt) else "search_season"
                            fr["date_source"] = f"flickr_rf20c:{fq}"
                            hits.append(fr)
                        time.sleep(0.10)

                yr_tok = str(y2) if y1 < 2026 else "2026"
                queries = [
                    f'"{pname}" {yr_tok} NBA game photo'.strip(),
                    f'"{pname}" {team_short} NBA full body'.strip(),
                    f'"{pname}" {y1} {team_short} basketball'.strip(),
                ]
                if y1 <= 1967:
                    queries.append(f'"{pname}" basketball uniform photo'.strip())
                    queries.append(f'"{pname}" NBA player action'.strip())
                for q in queries:
                    if len(hits) >= 10:
                        break
                    try:
                        raw = list(ddgs.images(q, max_results=12))
                    except Exception:
                        time.sleep(1.2)
                        raw = []
                    for r in raw:
                        u = r.get("image") or ""
                        t = r.get("title") or ""
                        w = int(r.get("width") or 0)
                        h = int(r.get("height") or 0)
                        if w < 220 or h < 300 or h < w * 0.70:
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
                            "date_confidence": "calendar_year" if (str(y1) in t or str(y2) in t) else "search_season",
                            "date_source": f"rf20:{q}",
                        })
                    time.sleep(0.20)

                hits.sort(key=lambda x: -(domain_bonus(x["url"]) + (18 if x["source"] == "flickr" else 0) + (14 if x["height"] > x["width"] * 1.1 else 0)))
                added_p = 0
                for h in hits:
                    with url_lock:
                        if h["url"] in used_urls:
                            continue
                        used_urls.add(h["url"])
                    season_new.append({
                        "season": slbl,
                        "start_year": y1,
                        "player_name": pname,
                        "wiki_title": wt,
                        "team": team,
                        "honors": p.get("honors", []),
                        "height_in": p["height_in"],
                        "height_cm": p["height_cm"],
                        "height_display": p["height_display"],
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
                    })
                    added_p += 1
                    if added_p >= max_add_per_p or len(season_new) >= plan_cnt:
                        break

        for c in season_new:
            uid = hashlib.sha1(f"rf20|{slbl}|{c['wiki_title']}|{c['url']}".encode()).hexdigest()[:10]
            c["local_path"] = str(IMG_DIR / slbl / f"{slugify(c['player_name'])}_r20_{uid}.jpg")
        return slbl, have_n, season_new

    to_download = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(plan_season, tup) for tup in thin]
        for idx, fut in enumerate(as_completed(futs), 1):
            slbl, have_n, snew = fut.result()
            to_download.extend(snew)
            if idx % 10 == 0 or idx == len(thin):
                print(f"  Planned [{idx:2d}/{len(thin)}] {slbl} (have {have_n:2d}) -> total queued={len(to_download)} [{time.time()-t0:.0f}s]")

    print(f"\nDownloading {len(to_download)} fresh candidates across {len(thin)} seasons (24 threads)...")
    ok_items = []

    def dl_worker(it):
        ok, w, h, dhash = download_one(it, Path(it["local_path"]))
        return it, ok, w, h, dhash

    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(dl_worker, it) for it in to_download]
        for idx, fut in enumerate(as_completed(futs), 1):
            it, ok, w, h, dhash = fut.result()
            if ok and dhash not in used_dhashes:
                used_dhashes.add(dhash)
                it["dl_width"] = w
                it["dl_height"] = h
                it["dhash"] = dhash
                ok_items.append(it)
            if idx % 250 == 0 or idx == len(to_download):
                print(f"  Download progress: {idx}/{len(to_download)} (ok={len(ok_items)})")

    combined = existing_queue + ok_items
    QUEUE_V2_PATH.write_text(json.dumps(combined, indent=2))
    # Write ONLY the fresh items into refill20_queue.json so our fast CV pipeline appends cleanly to existing season_results_v2!
    REFILL20_QUEUE_PATH.write_text(json.dumps(ok_items, indent=2))
    print(f"DONE in {(time.time()-t0)/60:.1f} min! Added {len(ok_items)} fresh verified images -> {REFILL20_QUEUE_PATH}")


if __name__ == "__main__":
    main()
