"""
Stage 4B: Targeted Full-Body Photo Refill for any NBA season currently below
4 clean SAM3-verified players.

1) Harvests remaining undownloaded candidates from data/photo_candidates.json
2) Runs fresh full-body-focused Flickr & DDGS queries ("full body", "free throw",
   "dribble", "game") for star players not yet measured in that season
3) Downloads up to 12 fresh unique candidate images per thin season (deduped by URL + dhash)
   and writes data/refill_queue.json for fast targeted CV processing.
"""
import hashlib
import json
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ddgs import DDGS

from download_candidates import IMG_DIR, download_one, slugify
from fill_photo_gaps import BAD_TITLE_WORDS, domain_bonus, flickr_search, is_clean_url

DATA_DIR = Path("data")
RESULTS_PATH = DATA_DIR / "season_results.json"
ROSTER_PATH = DATA_DIR / "seasons_roster.json"
CANDS_PATH = DATA_DIR / "photo_candidates.json"
QUEUE_PATH = DATA_DIR / "download_queue.json"
REFILL_QUEUE_PATH = DATA_DIR / "refill_queue.json"


def main(target_min: int = 3, fresh_per_season: int = 14):
    sr = json.loads(RESULTS_PATH.read_text())
    roster = json.loads(ROSTER_PATH.read_text())
    cands = json.loads(CANDS_PATH.read_text())
    existing_queue = json.loads(QUEUE_PATH.read_text())

    used_urls = {it["url"] for it in existing_queue}
    used_dhashes = {it.get("dhash", "") for it in existing_queue if it.get("dhash")}

    thin_seasons = [s for s in sorted(roster.keys()) if len(sr.get(s, [])) < target_min]
    print(f"Refilling {len(thin_seasons)} seasons below {target_min} clean verified players...")

    ddgs = DDGS()
    to_download = []

    for s_idx, slbl in enumerate(thin_seasons, 1):
        have_recs = sr.get(slbl, [])
        have_players = {r["wiki_title"] for r in have_recs}
        sinfo = roster[slbl]
        y1, y2 = sinfo["start_year"], sinfo["end_year"]

        season_new = []
        per_player = {}

        # 1. First mine any UNUSED candidates already in photo_candidates.json for missing players!
        for c in cands.get(slbl, []):
            if c["wiki_title"] in have_players:
                continue
            if c["url"] in used_urls:
                continue
            if per_player.get(c["wiki_title"], 0) >= 2:
                continue
            per_player[c["wiki_title"]] = per_player.get(c["wiki_title"], 0) + 1
            used_urls.add(c["url"])
            season_new.append(c)
            if len(season_new) >= fresh_per_season:
                break

        # 2. If still < fresh_per_season, run full-body targeted Flickr + DDGS searches for unmeasured stars!
        if len(season_new) < fresh_per_season:
            missing_stars = [p for p in sinfo["candidates"] if p["wiki_title"] not in have_players][:8]
            for p in missing_stars:
                if len(season_new) >= fresh_per_season:
                    break
                pname = p["name"]
                team = p.get("team", "")
                team_short = team.split()[-1] if team else ""

                hits = []
                # Flickr for 2003-2027 (awesome crisp full-body court action!)
                if y1 >= 2003:
                    fl_q = f"{pname} {y2 if y1 < 2026 else 2026} {team_short}".strip()
                    for fr in flickr_search(fl_q, max_results=8):
                        txt = f"{fr['title']} {fr['description']}".lower()
                        if any(bw in txt for bw in BAD_TITLE_WORDS):
                            continue
                        if fr["url"] in used_urls:
                            continue
                        # Prefer vertical full-body framing
                        if fr["height"] >= fr["width"] * 0.85:
                            fr["date_confidence"] = "calendar_year" if (str(y1) in txt or str(y2) in txt) else "search_season"
                            fr["date_source"] = f"flickr_refill:{fl_q}"
                            hits.append(fr)
                    time.sleep(0.25)

                # DDGS targeted full-body queries
                yr_tok = f"{y1}-{str(y2)[-2:]}" if (1985 <= y1 <= 2025) else (str(y2) if y1 < 2026 else "2026")
                queries = [
                    f'"{pname}" {yr_tok} {team_short} NBA full body'.strip(),
                    f'"{pname}" {y2 if y1 < 2026 else 2026} NBA court shorts'.strip(),
                ]
                for q in queries:
                    if len(hits) >= 4:
                        break
                    try:
                        raw = list(ddgs.images(q, max_results=10))
                    except Exception:
                        time.sleep(1.5)
                        raw = []
                    for r in raw:
                        u = r.get("image") or ""
                        t = r.get("title") or ""
                        w = int(r.get("width") or 0)
                        h = int(r.get("height") or 0)
                        if u in used_urls or w < 250 or h < 330:
                            continue
                        if not is_clean_url(u, t, allow_getty=False):
                            continue
                        # Strongly prefer tall/full-body aspect ratios so head-to-feet fits!
                        if h < w * 0.80:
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
                            "date_confidence": "explicit_season" if yr_tok in t else ("calendar_year" if (str(y1) in t or str(y2) in t) else "search_season"),
                            "date_source": f"refill:{q}",
                        })
                    time.sleep(0.35)

                # Sort hits by tall aspect + domain quality
                hits.sort(key=lambda x: -(domain_bonus(x["url"]) + (16 if x["source"] == "flickr" else 0) + (15 if x["height"] > x["width"] * 1.15 else 0)))
                added_p = 0
                for h in hits:
                    if h["url"] in used_urls:
                        continue
                    used_urls.add(h["url"])
                    season_new.append({
                        "season": slbl,
                        "start_year": y1,
                        "player_name": pname,
                        "wiki_title": p["wiki_title"],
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
                        "rank_score": 50.0,
                    })
                    added_p += 1
                    if added_p >= 2 or len(season_new) >= fresh_per_season:
                        break

        for c in season_new:
            uid = hashlib.sha1(f"refill|{slbl}|{c['wiki_title']}|{c['url']}".encode()).hexdigest()[:10]
            c["local_path"] = str(IMG_DIR / slbl / f"{slugify(c['player_name'])}_rf_{uid}.jpg")
            to_download.append(c)

        if s_idx % 8 == 0 or s_idx == len(thin_seasons):
            print(f"  Planned refill [{s_idx}/{len(thin_seasons)}] {slbl} (queued so far: {len(to_download)})")

    print(f"\nDownloading {len(to_download)} fresh full-body refill candidates...")
    ok_items = []

    def worker(item):
        ok, w, h, dhash = download_one(item, Path(item["local_path"]))
        return item, ok, w, h, dhash

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(worker, it) for it in to_download]
        for idx, fut in enumerate(as_completed(futs), 1):
            item, ok, w, h, dhash = fut.result()
            if ok and dhash not in used_dhashes:
                used_dhashes.add(dhash)
                item["dl_width"] = w
                item["dl_height"] = h
                item["dhash"] = dhash
                ok_items.append(item)
            if idx % 100 == 0 or idx == len(to_download):
                print(f"  Download progress: {idx}/{len(to_download)} (ok={len(ok_items)})")

    # Append fresh items to main download_queue.json AND write refill_queue.json (including existing items for those thin seasons)
    combined_queue = existing_queue + ok_items
    QUEUE_PATH.write_text(json.dumps(combined_queue, indent=2))

    thin_set = set(thin_seasons)
    refill_queue = [it for it in combined_queue if it["season"] in thin_set]
    REFILL_QUEUE_PATH.write_text(json.dumps(refill_queue, indent=2))
    print(f"\nDONE! Added {len(ok_items)} fresh unique photos across {len(thin_seasons)} thin seasons.")
    print(f"Wrote {REFILL_QUEUE_PATH} with {len(refill_queue)} total items for thin seasons.")


if __name__ == "__main__":
    main()
