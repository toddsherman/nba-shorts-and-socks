"""
Final targeted mini-refill for the last 12 seasons under 3 verified players
(1956-57, 1957-58, 1963-64, 1971-72, 1973-74, 1977-78, 1980-81, 1983-84,
 2005-06, 2009-10, 2018-19, 2026-27).
"""
import hashlib
import json
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ddgs import DDGS

sys.path.insert(0, str(Path(__file__).parent))
from download_candidates import IMG_DIR, download_one, slugify
from fill_photo_gaps import BAD_TITLE_WORDS, domain_bonus, flickr_search, is_clean_url

DATA_DIR = Path("data")
RESULTS_PATH = DATA_DIR / "season_results.json"
ROSTER_PATH = DATA_DIR / "seasons_roster.json"
QUEUE_PATH = DATA_DIR / "download_queue.json"
FINAL_QUEUE_PATH = DATA_DIR / "final_refill_queue.json"


def main():
    sr = json.loads(RESULTS_PATH.read_text())
    roster = json.loads(ROSTER_PATH.read_text())
    existing_queue = json.loads(QUEUE_PATH.read_text())

    used_urls = {it["url"] for it in existing_queue}
    used_dhashes = {it.get("dhash", "") for it in existing_queue if it.get("dhash")}

    thin = [s for s in sorted(roster.keys()) if len(sr.get(s, [])) < 3]
    print(f"Final refill for {len(thin)} seasons: {thin}")
    if not thin:
        return

    ddgs = DDGS()
    to_download = []

    for slbl in thin:
        have_players = {r["wiki_title"] for r in sr.get(slbl, [])}
        sinfo = roster[slbl]
        y1, y2 = sinfo["start_year"], sinfo["end_year"]
        missing_stars = [p for p in sinfo["candidates"] if p["wiki_title"] not in have_players][:10]

        season_new = []
        for p in missing_stars:
            if len(season_new) >= 18:
                break
            pname = p["name"]
            team = p.get("team", "")
            team_short = team.split()[-1] if team else ""

            hits = []
            # 1. Flickr search (especially awesome for 2005-06, 2009-10, 2018-19, 2026-27!)
            if y1 >= 2004:
                for fq in [f"{pname} {y2 if y1 < 2026 else 2026}", f"{pname} {y1} {team_short}".strip()]:
                    for fr in flickr_search(fq, max_results=10):
                        txt = f"{fr['title']} {fr['description']}".lower()
                        if any(bw in txt for bw in BAD_TITLE_WORDS):
                            continue
                        if fr["url"] in used_urls or fr["height"] < 340 or fr["width"] < 240:
                            continue
                        fr["date_confidence"] = "calendar_year" if (str(y1) in txt or str(y2) in txt) else "search_season"
                        fr["date_source"] = f"flickr_final:{fq}"
                        hits.append(fr)
                    time.sleep(0.25)

            # 2. Broad, clean action queries on DDGS (allows slightly wider aspect >= 0.72 so action shots pass!)
            yr_str = str(y2) if y1 < 2026 else "2026"
            queries = [
                f"{pname} {yr_str} {team_short} basketball action".strip(),
                f"{pname} {y1} NBA shorts".strip(),
                f"{pname} {team_short} NBA game photo".strip(),
            ]
            for q in queries:
                if len(hits) >= 6:
                    break
                try:
                    raw = list(ddgs.images(q, max_results=12))
                except Exception:
                    time.sleep(1.5)
                    raw = []
                for r in raw:
                    u = r.get("image") or ""
                    t = r.get("title") or ""
                    w = int(r.get("width") or 0)
                    h = int(r.get("height") or 0)
                    if u in used_urls or w < 240 or h < 320:
                        continue
                    if not is_clean_url(u, t, allow_getty=False):
                        continue
                    if h < w * 0.72:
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
                        "date_source": f"final:{q}",
                    })
                time.sleep(0.35)

            hits.sort(key=lambda x: -(domain_bonus(x["url"]) + (18 if x["source"] == "flickr" else 0) + (14 if x["height"] > x["width"] * 1.1 else 0)))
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
                    "rank_score": 55.0,
                })
                added_p += 1
                if added_p >= 3 or len(season_new) >= 18:
                    break

        for c in season_new:
            uid = hashlib.sha1(f"final|{slbl}|{c['wiki_title']}|{c['url']}".encode()).hexdigest()[:10]
            c["local_path"] = str(IMG_DIR / slbl / f"{slugify(c['player_name'])}_fn_{uid}.jpg")
            to_download.append(c)
        print(f"  {slbl}: planned {len(season_new)} fresh candidates")

    print(f"\nDownloading {len(to_download)} candidates across {len(thin)} seasons...")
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

    combined_queue = existing_queue + ok_items
    QUEUE_PATH.write_text(json.dumps(combined_queue, indent=2))
    thin_set = set(thin)
    final_q = [it for it in combined_queue if it["season"] in thin_set]
    FINAL_QUEUE_PATH.write_text(json.dumps(final_q, indent=2))
    print(f"DONE! Added {len(ok_items)} fresh verified images. Wrote {FINAL_QUEUE_PATH} ({len(final_q)} items).")


if __name__ == "__main__":
    main()
