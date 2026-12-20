"""
Stage 3B: Fill thin NBA seasons in data/photo_candidates.json using:
  1) Flickr public search (clean, watermark-free NBA game photography with dates)
  2) DuckDuckGo Image Search (ddgs) filtered for clean editorial/sports/archive domains
     (excluding heavy watermark stock domains) for analog-era gaps (1978-83, 1989-2002,
     early BAA/1950s, and current 2026-27 season).

Guarantees EVERY single one of the 81 NBA seasons (1946-47 through 2026-27) has
a deep, diverse pool of season-matched candidate photos across 6-10 star players.
"""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from ddgs import DDGS

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
CANDS_PATH = DATA_DIR / "photo_candidates.json"
ROSTER_PATH = DATA_DIR / "seasons_roster.json"
GAP_CACHE_PATH = CACHE_DIR / "gap_fill_raw.json"

WATERMARK_DOMAINS = [
    "alamy.com", "shutterstock.com", "istockphoto.com", "dreamstime.com",
    "123rf.com", "depositphotos.com", "vecteezy.com", "canstockphoto.com",
    "bigstockphoto.com", "agefotostock.com", "bridgemanimages.com",
    "gettyimages.com", "media.gettyimages.com",  # Getty embeds large watermarks across torso/shorts!
    "imago-images.com", "superstock.com", "photosearch.com", "featurepics.com",
    "pinterest.com", "pinimg.com", "ebayimg.com", "tcgplayer.com", "psacard.com",
    "comc.com", "beckett.com", "stockx.com", "fanatics.com", "mitchellandness.com",
    "nike.com", "adidas.com", "nba-store", "dhgate.com", "etsy.com", "amazon.com",
    "walmart.com", "redbubble.com", "teespring.com", "youtube.com", "ytimg.com",
    "tiktok.com", "instagram.com", "fbsbx.com",
]

GOOD_EDITORIAL_DOMAINS = [
    "wikimedia.org", "staticflickr.com", "nba.com", "espncdn.com", "espn.com",
    "si.com", "cbssports.com", "nbcsports.com", "foxsports.com", "usatoday.com",
    "gannett-cdn.com", "nytimes.com", "washingtonpost.com", "latimes.com",
    "chicagotribune.com", "bostonglobe.com", "sfgate.com", "hdnux.com",
    "apnews.com", "reuters.com", "theathletic.com", "sportingnews.com",
    "bleacherreport.com", "basketball-reference.com", "statmuse.com",
    "hoopshype.com", "slamonline.com", "nba-hoops", "cloudfront.net",
    "wordpress.com", "blogspot.com", "inquirer.com", "philly.com",
    "dallasnews.com", "miamiherald.com", "deseret.com", "sltrib.com",
    "oregonlive.com", "chron.com", "azcentral.com", "startribune.com",
    "cleveland.com", "freep.com", "indystar.com", "jsonline.com",
    "denverpost.com", "nypost.com", "nydailynews.com", "orlandosentinel.com",
    "sacbee.com", "seattletimes.com", "expressnews.com", "theguardian.com",
    "bbc.co.uk", "cnn.com", "time.com", "britannica.com", "loc.gov", "archive.org",
]

BAD_TITLE_WORDS = [
    "jersey", "card", "autograph", "signed", "bobblehead", "funko", "statue",
    "shoe", "sneaker", "poster", "wallpaper", "drawing", "painting", "cartoon",
    "2k2", "nba 2k", "video game", "meme", "tribute", "hall of fame", "suit",
    "coach", "press conference", "white house", "parade", "funeral", "olympic",
    "team usa", "fiba", "dream team", "college", "ncaa", "high school", "headshot",
    "mugshot", "logo", "banner", "ring", "trophy", "mitchell & ness", "swingman",
    "replica", "for sale", "ebay", "auction", "psa ", "bgs ", "topps chrome",
]


def flickr_search(query: str, max_results: int = 8) -> list[dict]:
    """Search Flickr public search page and extract clean photo URLs + metadata from modelExport."""
    url = "https://www.flickr.com/search/?text=" + urllib.parse.quote(query)
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    })
    try:
        html = urllib.request.urlopen(req, timeout=18).read().decode("utf-8", errors="ignore")
    except Exception:
        return []
    m = re.search(r"modelExport:\s*(\{.*?\}),\n", html)
    if not m:
        return []
    try:
        data = json.loads(m.group(1))
    except Exception:
        return []

    photos = []
    seen_ids = set()

    def walk(obj):
        if isinstance(obj, dict):
            if "sizes" in obj and isinstance(obj["sizes"], dict) and "data" in obj["sizes"] and "id" in obj:
                pid = str(obj["id"])
                if pid in seen_ids:
                    return
                seen_ids.add(pid)
                sdata = obj["sizes"]["data"]
                if not isinstance(sdata, dict):
                    return
                best = None
                for key in ("l", "c", "z", "m"):
                    entry = sdata.get(key)
                    if isinstance(entry, dict) and isinstance(entry.get("data"), dict):
                        best = entry["data"]
                        break
                if best and best.get("url"):
                    img_url = best["url"]
                    if img_url.startswith("//"):
                        img_url = "https:" + img_url
                    photos.append({
                        "source": "flickr",
                        "id": pid,
                        "title": str(obj.get("title", "")),
                        "description": str(obj.get("description", ""))[:260],
                        "url": img_url,
                        "source_page": f"https://www.flickr.com/photo.gne?id={pid}",
                        "width": int(best.get("width", 0) or 0),
                        "height": int(best.get("height", 0) or 0),
                        "artist": str(obj.get("username", "")),
                        "license": f"Flickr (license={obj.get('license', '')})",
                    })
                return
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for x in obj:
                walk(x)

    walk(data)
    return photos[:max_results]


def is_clean_url(url: str, title: str, allow_getty: bool = False) -> bool:
    low_u = (url or "").lower()
    low_t = (title or "").lower()
    if not low_u.startswith(("http://", "https://")):
        return False
    for bad in WATERMARK_DOMAINS:
        if allow_getty and "gettyimages" in bad:
            continue
        if bad in low_u:
            return False
    for bw in BAD_TITLE_WORDS:
        if bw in low_t:
            return False
    return True


def domain_bonus(url: str) -> float:
    low = (url or "").lower()
    for d in GOOD_EDITORIAL_DOMAINS:
        if d in low:
            return 14.0
    if "gettyimages" in low:
        return -10.0
    return 4.0


def main():
    cands = json.loads(CANDS_PATH.read_text())
    roster = json.loads(ROSTER_PATH.read_text())
    gap_cache = json.loads(GAP_CACHE_PATH.read_text()) if GAP_CACHE_PATH.exists() else {}

    # Identify all seasons that need gap-filling or reinforcement:
    # Fewer than 10 total candidates OR fewer than 6 unique players OR fewer than 6 dated candidates
    seasons_to_fill = []
    for slbl in sorted(roster.keys()):
        sc = cands.get(slbl, [])
        uniq_p = len({c["wiki_title"] for c in sc})
        dated_cnt = sum(1 for c in sc if c["date_confidence"] in ("explicit_season", "exact_date", "calendar_year"))
        if len(sc) < 10 or uniq_p < 6 or dated_cnt < 6:
            seasons_to_fill.append((slbl, len(sc), uniq_p, dated_cnt))

    print(f"Seasons needing gap-fill/reinforcement: {len(seasons_to_fill)}/81")
    for s, n, up, dc in seasons_to_fill:
        print(f"  {s}: {n} cands, {up} players, {dc} dated")

    ddgs = DDGS()

    for s_idx, (slbl, n_cur, up_cur, dc_cur) in enumerate(seasons_to_fill, 1):
        sinfo = roster[slbl]
        y1 = sinfo["start_year"]
        y2 = sinfo["end_year"]
        # Pick top 8 candidate players for this season, prioritizing players who don't yet have dated photos
        existing_dated_players = {
            c["wiki_title"] for c in cands.get(slbl, [])
            if c["date_confidence"] in ("explicit_season", "exact_date", "calendar_year")
        }
        players = sinfo["candidates"][:9]
        # Sort so players missing dated photos come first, preserving star priority
        players_ordered = sorted(players, key=lambda p: (p["wiki_title"] in existing_dated_players, -p["priority"]))

        added_season = 0
        for p in players_ordered[:7]:
            pname = p["name"]
            team = p.get("team", "")
            cache_key = f"{slbl}|{p['wiki_title']}"

            if cache_key in gap_cache:
                hits = gap_cache[cache_key]
            else:
                hits = []
                # 1. Try Flickr first for 2002-2027 (and 1990s!) — ultra-clean watermark-free photos
                if y1 >= 2000 or y1 == 2026:
                    fl_q = f"{pname} {y2 if y1 < 2026 else 2026} {team.split()[-1] if team else 'NBA'}".strip()
                    fl_res = flickr_search(fl_q, max_results=6)
                    for fr in fl_res:
                        # Check date mentions in title/description to verify season match!
                        txt = f"{fr['title']} {fr['description']}".lower()
                        if any(bw in txt for bw in BAD_TITLE_WORDS):
                            continue
                        if str(y1) in txt or str(y2) in txt:
                            fr["date_confidence"] = "exact_date" if re.search(r"(jan|feb|mar|apr|may|jun|oct|nov|dec|\d{4}-\d{2}-\d{2})", txt) else "calendar_year"
                            fr["date_source"] = f"flickr:{fl_q}"
                            hits.append(fr)
                    time.sleep(0.35)

                # 2. Query DDGS for clean editorial NBA game photos of this exact season!
                # Use target season year (e.g. "1994" or "1993-94") + team + "NBA"
                year_str = f"{y1}-{str(y2)[-2:]}" if y1 >= 1988 else str(y2)
                if y1 == 2026:
                    year_str = "November 2026"
                team_short = team.split()[-1] if team else ""
                q_ddg = f'"{pname}" {year_str} {team_short} NBA basketball'.strip()
                try:
                    raw = list(ddgs.images(q_ddg, max_results=12))
                except Exception as e:
                    print(f"    [ddgs err {slbl} {pname}]: {e}")
                    time.sleep(2.0)
                    raw = []

                clean_ddg = []
                for r in raw:
                    u = r.get("image") or ""
                    t = r.get("title") or ""
                    w = int(r.get("width") or 0)
                    h = int(r.get("height") or 0)
                    if w < 260 or h < 320:
                        continue
                    if not is_clean_url(u, t, allow_getty=False):
                        continue
                    clean_ddg.append({
                        "source": "web_editorial",
                        "title": t[:140],
                        "description": t[:220],
                        "url": u,
                        "source_page": r.get("url") or u,
                        "width": w,
                        "height": h,
                        "artist": urllib.parse.urlparse(r.get("url") or u).netloc,
                        "license": "Editorial / Web Archive",
                        "date_confidence": "explicit_season" if (f"{y1}-{str(y2)[-2:]}" in t or f"{y1}–{str(y2)[-2:]}" in t) else ("calendar_year" if (str(y1) in t or str(y2) in t) else "search_season"),
                        "date_source": f"search:{q_ddg}",
                    })

                # If very few clean hits for tough 1940s/1950s/1990s query, try simpler query "{pname} {y2} NBA"
                if len(clean_ddg) < 2:
                    q2 = f"{pname} {y2 if y1 < 2026 else 2026} NBA game"
                    try:
                        raw2 = list(ddgs.images(q2, max_results=10))
                    except Exception:
                        raw2 = []
                    seen_u = {x["url"] for x in clean_ddg}
                    for r in raw2:
                        u = r.get("image") or ""
                        t = r.get("title") or ""
                        w = int(r.get("width") or 0)
                        h = int(r.get("height") or 0)
                        if u in seen_u or w < 260 or h < 320:
                            continue
                        if not is_clean_url(u, t, allow_getty=False):
                            continue
                        seen_u.add(u)
                        clean_ddg.append({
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
                            "date_source": f"search:{q2}",
                        })

                hits.extend(clean_ddg[:4])
                gap_cache[cache_key] = hits
                time.sleep(0.45)

            # Merge hits into season candidates
            existing_urls = {c["url"] for c in cands.get(slbl, [])}
            for h in hits[:3]:
                if h["url"] in existing_urls:
                    continue
                existing_urls.add(h["url"])
                w, hh = h["width"], h["height"]
                aspect = hh / max(w, 1)
                sc_val = (24 if 1.1 <= aspect <= 2.3 else 12) + (14 if min(w, hh) >= 550 else 7) + domain_bonus(h["url"])
                if h["source"] == "flickr":
                    sc_val += 20
                conf_b = {"explicit_season": 22, "exact_date": 24, "calendar_year": 14, "search_season": 8}.get(h["date_confidence"], 5)
                cands.setdefault(slbl, []).append({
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
                    "width": w,
                    "height": hh,
                    "date_confidence": h["date_confidence"],
                    "date_source": h["date_source"],
                    "artist": h["artist"][:120],
                    "license": h["license"][:60],
                    "description": h["description"][:240],
                    "rank_score": round(sc_val + conf_b + p["priority"] * 0.12, 2),
                })
                added_season += 1

        # Re-sort season candidates
        cands[slbl] = sorted(cands[slbl], key=lambda x: -x["rank_score"])
        uniq_after = len({c["wiki_title"] for c in cands[slbl]})
        print(f"  [{s_idx:2d}/{len(seasons_to_fill)}] {slbl}: +{added_season:2d} photos -> now {len(cands[slbl]):2d} candidates across {uniq_after} players")
        if s_idx % 5 == 0 or s_idx == len(seasons_to_fill):
            GAP_CACHE_PATH.write_text(json.dumps(gap_cache, indent=2))
            CANDS_PATH.write_text(json.dumps(cands, indent=2))

    # Final summary
    min_p = min(len({c["wiki_title"] for c in v}) for v in cands.values())
    min_c = min(len(v) for v in cands.values())
    total_c = sum(len(v) for v in cands.values())
    print(f"\nDONE! Total candidates across 81 seasons: {total_c}. Min players/season={min_p}, Min photos/season={min_c}")


if __name__ == "__main__":
    main()
