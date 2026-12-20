"""
Stage 3A: Discover season-dated NBA player photographs from Wikimedia Commons
and Wikipedia for all 81 NBA seasons (1946-47 through 2026-27).

Outputs:
  data/photo_candidates.json   - Ranked, date-matched candidate images per season
  data/coverage_report.txt     - Per-season coverage summary showing any thin years
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

USER_AGENT = "NBAShortsHistoryProject/1.0 (https://github.com/local/nba-shorts; academic research)"
DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def api_get(base_url: str, params: dict) -> dict:
    params = {**params, "format": "json"}
    url = base_url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < 5:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {}
        except Exception:
            if attempt == 5:
                return {}
            time.sleep(1.5 * (attempt + 1))
    return {}


COMMONS_API = "https://commons.wikimedia.org/w/api.php"
ENWIKI_API = "https://en.wikipedia.org/w/api.php"

EXCLUDE_TERMS = [
    "signature", "autograph", "statue", "mural", "jersey", "sneaker", "shoe", "logo",
    "trophy", "ring", "banner", "plaque", "grave", "bust", "caricature", "cartoon",
    "stamp", "coin", "medal", "ticket", "program", "book", "poster", "billboard",
    "white house", "obama", "trump", "biden", "clinton", "bush", "reagan",
    "press conference", "interview", "podcast", "red carpet", "suit", "parade",
    "hall of fame", "retirement", "coach", "coaching", "broadcaster", "commentator",
    "fiba", "olympic", "olympics", "team usa", "usa basketball", "world cup",
    "eurobasket", "national team", "pan american", "freundschaftsspiel", "länderspiel",
    "asvel", "metropolitans", "mets 92", "real madrid", "barcelona", "euroleague",
    "ncaa", "college", "high school", "draft", "combine", "summer league",
    "headshot", "mugshot", "close-up", "closeup", "face", "portrait",
    "baseball", "golf", "football", "boxing", "tennis", "softball",
    "arena", "stadium", "court", "museum", "display", "wax", "bobblehead",
    "video", ".ogg", ".ogv", ".webm", ".wav", ".mp3", ".svg", ".pdf", ".tif", ".djvu",
]

# Soft penalties (not hard exclusions — sometimes the only photo for a 1947 star is a cropped photo or card)
SOFT_PENALTY_TERMS = ["cropped", "crop", "card", "bowman", "topps", "fleer", "sitting", "bench", "celebrating"]


def strip_html(s: str) -> str:
    return re.sub(r"<[^>]+>", " ", s or "").strip()


def infer_nba_season_from_date(year: int, month: int | None = None) -> list[tuple[str, str]]:
    """
    Map a photo date to candidate NBA season(s) + confidence tag.
    NBA season YYYY-(YY+1) runs Oct YYYY -> Jun (YYYY+1).
    """
    if year < 1946 or year > 2027:
        return []
    if month is not None:
        if month >= 10:
            sy = year
        elif month <= 6:
            sy = year - 1
        else:
            # Jul-Sep offseason/media day/preseason — could belong to either adjacent season
            out = []
            if 1946 <= year <= 2026:
                out.append((f"{year}-{str(year+1)[-2:]}", "offseason_year"))
            if 1946 <= year - 1 <= 2026:
                out.append((f"{year-1}-{str(year)[-2:]}", "offseason_year"))
            return out
        if 1946 <= sy <= 2026:
            return [(f"{sy}-{str(sy+1)[-2:]}", "exact_date")]
        return []
    else:
        # Calendar year only: e.g. 1968 could be 1967-68 (Jan-Jun) or 1968-69 (Oct-Dec)
        out = []
        if 1946 <= year - 1 <= 2026:
            out.append((f"{year-1}-{str(year)[-2:]}", "calendar_year"))
        if 1946 <= year <= 2026:
            out.append((f"{year}-{str(year+1)[-2:]}", "calendar_year"))
        return out


def extract_date_candidates(filename: str, meta: dict, categories: list[str]) -> list[tuple[str, str, str]]:
    """
    Return list of (season_label, confidence, date_source_str) from:
    1) explicit NBA season in categories/title/desc (e.g. '2015–16 NBA season')
    2) exact YYYY-MM-DD in DateTimeOriginal / filename / desc
    3) calendar year YYYY in DateTimeOriginal / filename / categories / desc
    """
    results = []
    seen = set()

    def add(season: str, conf: str, src: str):
        if season not in seen:
            seen.add(season)
            results.append((season, conf, src))

    cat_text = " | ".join(categories)
    desc = strip_html(meta.get("ImageDescription", {}).get("value", ""))
    dt_orig = strip_html(meta.get("DateTimeOriginal", {}).get("value", ""))
    combined = f"{filename} || {dt_orig} || {cat_text} || {desc[:400]}"

    # 1. Explicit season string like "2015–16 NBA season" or "1986-87"
    for m in re.finditer(r"\b(19[4-9]\d|20[0-2]\d)[–-](\d{2})\b", combined):
        y1 = int(m.group(1))
        y2_short = int(m.group(2))
        if (y1 + 1) % 100 == y2_short and 1946 <= y1 <= 2026:
            add(f"{y1}-{m.group(2)}", "explicit_season", m.group(0))

    # 2. Exact YYYY-MM-DD or MM-DD-YYYY or Month DD, YYYY
    for field_name, text in [("DateTimeOriginal", dt_orig), ("filename", filename), ("desc", desc[:400])]:
        # YYYY-MM-DD
        for m in re.finditer(r"\b(19[4-9]\d|20[0-2]\d)[-/.](0?[1-9]|1[0-2])[-/.](0?[1-9]|[12]\d|3[01])\b", text):
            y, mo = int(m.group(1)), int(m.group(2))
            for s, c in infer_nba_season_from_date(y, mo):
                add(s, c, f"{field_name}:{m.group(0)}")
        # MM-DD-YYYY
        for m in re.finditer(r"\b(0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])[-/](19[4-9]\d|20[0-2]\d)\b", text):
            mo, y = int(m.group(1)), int(m.group(3))
            for s, c in infer_nba_season_from_date(y, mo):
                add(s, c, f"{field_name}:{m.group(0)}")
        # Month YYYY (e.g., "November 2026", "March 1987", "Jan 1974")
        months = {
            "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
            "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
        }
        for m in re.finditer(r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(?:\d{1,2},?\s+)?(19[4-9]\d|20[0-2]\d)\b", text, re.I):
            mo = months[m.group(1)[:3].lower()]
            y = int(m.group(2))
            for s, c in infer_nba_season_from_date(y, mo):
                add(s, c, f"{field_name}:{m.group(0)}")

    # 3. Standalone calendar year (from DateTimeOriginal, filename, categories, desc)
    if not results:
        for field_name, text in [("DateTimeOriginal", dt_orig), ("filename", filename), ("categories", cat_text), ("desc", desc[:300])]:
            # Ignore Flickr/upload/copyright years like "uploaded in 2024" or "CC-BY 2020" by checking plausible years
            cleaned = re.sub(r"(?:copyright|uploaded|scanned|museum|display|flickr|taken in \d{4} at|20\d\d\s*museum)[^.;,]*", "", text, flags=re.I)
            for m in re.finditer(r"\b(19[4-9]\d|20[0-2]\d)\b", cleaned):
                y = int(m.group(1))
                for s, c in infer_nba_season_from_date(y, None):
                    add(s, c, f"{field_name}:{y}")
            if results:
                break

    return results


def fetch_commons_category_files(cat_name: str, max_files: int = 80) -> list[str]:
    """Get image filenames in a Commons category + 1 level of year/basketball subcategories."""
    cat_title = cat_name if cat_name.startswith("Category:") else f"Category:{cat_name}"
    files = []
    subcats = []

    d = api_get(COMMONS_API, {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": cat_title,
        "cmtype": "file|subcat",
        "cmlimit": "100",
    })
    for m in d.get("query", {}).get("categorymembers", []):
        if m["ns"] == 6:
            files.append(m["title"])
        elif m["ns"] == 14:
            subcats.append(m["title"])

    # Explore promising subcats (e.g. "Category:LeBron James in 2024", "Category:Michael Jordan playing basketball")
    good_subcats = []
    for sc in subcats:
        low = sc.lower()
        if any(bad in low for bad in ["olympic", "fiba", "usa", "canada", "france", "serbia", "greece", "slovenia", "college", "ncaa", "high school", "white house", "parade", "draft", "coach", "statue", "jersey", "shoe", "autograph", "signature", "press", "speech", "all-star weekend"]):
            continue
        good_subcats.append(sc)

    for sc in good_subcats[:12]:
        if len(files) >= max_files:
            break
        d2 = api_get(COMMONS_API, {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": sc,
            "cmtype": "file",
            "cmlimit": "40",
        })
        for m in d2.get("query", {}).get("categorymembers", []):
            files.append(m["title"])

    return list(dict.fromkeys(files))[:max_files]


def fetch_enwiki_player_images(wiki_titles: list[str]) -> dict[str, list[str]]:
    """Batch fetch File: images embedded on each player's English Wikipedia article."""
    out: dict[str, list[str]] = {t: [] for t in wiki_titles}
    for i in range(0, len(wiki_titles), 25):
        batch = wiki_titles[i:i + 25]
        d = api_get(ENWIKI_API, {
            "action": "query",
            "titles": "|".join(batch),
            "prop": "images",
            "imlimit": "500",
        })
        for p in d.get("query", {}).get("pages", {}).values():
            title = p.get("title", "")
            imgs = [im["title"] for im in p.get("images", [])]
            out[title] = imgs
        time.sleep(0.3)
    return out


def fetch_commons_file_metadata(file_titles: list[str]) -> dict[str, dict]:
    """Batch fetch imageinfo + categories for Wikimedia Commons files (50 per request)."""
    meta_db = {}
    unique = list(dict.fromkeys(file_titles))
    for i in range(0, len(unique), 50):
        batch = unique[i:i + 50]
        d = api_get(COMMONS_API, {
            "action": "query",
            "titles": "|".join(batch),
            "prop": "imageinfo|categories",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": "1024",
            "cllimit": "500",
        })
        for p in d.get("query", {}).get("pages", {}).values():
            if "missing" in p or "imageinfo" not in p:
                continue
            ii = p["imageinfo"][0]
            cats = [c["title"].replace("Category:", "") for c in p.get("categories", [])]
            meta_db[p["title"]] = {
                "title": p["title"],
                "url": ii.get("url", ""),
                "thumburl": ii.get("thumburl") or ii.get("url", ""),
                "descriptionurl": ii.get("descriptionurl", ""),
                "width": ii.get("width", 0),
                "height": ii.get("height", 0),
                "mime": ii.get("mime", ""),
                "extmetadata": ii.get("extmetadata", {}),
                "categories": cats,
            }
        if (i // 50) % 10 == 0:
            print(f"  Fetched Commons imageinfo for {min(i+50, len(unique))}/{len(unique)} files...")
        time.sleep(0.25)
    return meta_db


def is_excluded_filename(fname: str) -> bool:
    low = fname.lower()
    if not low.endswith((".jpg", ".jpeg", ".png", ".webp")):
        return True
    if any(t in low for t in EXCLUDE_TERMS):
        return True
    if low.startswith(("file:flag ", "file:commons-", "file:wiki", "file:edit-", "file:nuvola", "file:ambox", "file:symbol ", "file:lock-", "file:medal", "file:gold medal", "file:silver medal", "file:bronze medal", "file:basketball ", "file:nba ", "file:question ", "file:increase", "file:decrease")):
        return True
    return False


def main():
    roster = json.loads((DATA_DIR / "seasons_roster.json").read_text())
    players_db = json.loads((DATA_DIR / "players_heights.json").read_text())

    # Collect unique players and which seasons each player belongs to
    player_seasons: dict[str, list[dict]] = {}
    for slbl, sdata in roster.items():
        for c in sdata["candidates"]:
            wt = c["wiki_title"]
            player_seasons.setdefault(wt, []).append({
                "season": slbl,
                "start_year": sdata["start_year"],
                "team": c.get("team", ""),
                "priority": c.get("priority", 0),
                "name": c["name"],
                "height_in": c["height_in"],
                "height_cm": c["height_cm"],
                "height_display": c["height_display"],
                "honors": c.get("honors", []),
            })

    unique_players = sorted(player_seasons.keys())
    print(f"Unique players across all 81 seasons: {len(unique_players)}")

    # 1. Fetch Wikipedia article images for all players (fast batched)
    enwiki_cache = CACHE_DIR / "player_enwiki_images.json"
    if enwiki_cache.exists():
        player_wiki_imgs = json.loads(enwiki_cache.read_text())
        print(f"Loaded cached enwiki images for {len(player_wiki_imgs)} players")
    else:
        print("Fetching en.wikipedia article images for all players...")
        player_wiki_imgs = fetch_enwiki_player_images(unique_players)
        enwiki_cache.write_text(json.dumps(player_wiki_imgs))

    # 2. Fetch Wikimedia Commons category files for all players (cached, polite concurrency=4)
    commons_cat_cache = CACHE_DIR / "player_commons_files.json"
    if commons_cat_cache.exists():
        player_commons_files = json.loads(commons_cat_cache.read_text())
        print(f"Loaded cached Commons category files for {len(player_commons_files)} players")
    else:
        player_commons_files = {}

    missing_players = [p for p in unique_players if p not in player_commons_files]
    if missing_players:
        print(f"Querying Wikimedia Commons categories for {len(missing_players)} players...")
        def query_one(wt):
            cat = players_db.get(wt, {}).get("commons_category") or wt
            # Remove "(basketball)" disambiguator if category doesn't exist
            files = fetch_commons_category_files(cat, max_files=70)
            if not files and "(" in wt:
                clean = re.sub(r"\s*\([^)]+\)", "", wt).strip()
                files = fetch_commons_category_files(clean, max_files=70)
            return wt, files

        done = 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(query_one, wt) for wt in missing_players]
            for f in as_completed(futs):
                wt, files = f.result()
                player_commons_files[wt] = files
                done += 1
                if done % 40 == 0 or done == len(missing_players):
                    print(f"  Commons categories queried: {done}/{len(missing_players)}")
                    commons_cat_cache.write_text(json.dumps(player_commons_files))

    # 3. Also query Wikimedia Commons NBA season categories for tough early/recent years (1946-1975 & 2022-2027)
    season_cat_cache = CACHE_DIR / "season_commons_files.json"
    if season_cat_cache.exists():
        season_commons_files = json.loads(season_cat_cache.read_text())
    else:
        season_commons_files = {}
        print("Querying Wikimedia Commons NBA season categories (1946-2027)...")
        for y in range(1946, 2027):
            end_s = str(y + 1)[-2:]
            league = "BAA" if y <= 1948 else "NBA"
            cat = f"Category:{y}–{end_s} {league} season"
            files = fetch_commons_category_files(cat, max_files=50)
            if files:
                season_commons_files[f"{y}-{end_s}"] = files
        season_cat_cache.write_text(json.dumps(season_commons_files))
        print(f"  Found direct season category files for {len(season_commons_files)} seasons")

    # 4. Collect all candidate filenames (filtered) and batch-fetch their Commons imageinfo metadata
    player_files_clean: dict[str, list[str]] = {}
    all_files = set()
    for wt in unique_players:
        combined = list(dict.fromkeys(player_wiki_imgs.get(wt, []) + player_commons_files.get(wt, [])))
        kept = [f for f in combined if not is_excluded_filename(f)]
        player_files_clean[wt] = kept
        all_files.update(kept)

    # Also add season category files that mention one of that season's candidate players' last name
    for slbl, files in season_commons_files.items():
        if slbl not in roster:
            continue
        cands = roster[slbl]["candidates"]
        for f in files:
            if is_excluded_filename(f):
                continue
            flow = f.lower()
            for c in cands:
                last = c["name"].split()[-1].lower()
                if len(last) >= 4 and last in flow:
                    player_files_clean.setdefault(c["wiki_title"], []).append(f)
                    all_files.add(f)

    print(f"Total filtered candidate image files across all players: {len(all_files)}")

    meta_cache = CACHE_DIR / "commons_file_metadata.json"
    if meta_cache.exists():
        meta_db = json.loads(meta_cache.read_text())
        print(f"Loaded cached imageinfo for {len(meta_db)} files")
    else:
        meta_db = {}

    missing_meta = [f for f in sorted(all_files) if f not in meta_db]
    if missing_meta:
        print(f"Fetching imageinfo metadata for {len(missing_meta)} files...")
        fetched = fetch_commons_file_metadata(missing_meta)
        meta_db.update(fetched)
        meta_cache.write_text(json.dumps(meta_db))

    # 5. Match candidate images to each (season, player)
    season_candidates: dict[str, list[dict]] = {s: [] for s in roster.keys()}

    for wt, entries in player_seasons.items():
        entry_by_season = {e["season"]: e for e in entries}
        player_years = sorted(e["start_year"] for e in entries)
        min_py, max_py = player_years[0], player_years[-1]

        for fname in dict.fromkeys(player_files_clean.get(wt, [])):
            info = meta_db.get(fname)
            if not info:
                continue
            w, h = info["width"], info["height"]
            if w < 220 or h < 280:
                continue
            ext = info["extmetadata"]
            cats = info["categories"]
            desc = strip_html(ext.get("ImageDescription", {}).get("value", ""))
            text_all = f"{fname} {' '.join(cats)} {desc}".lower()

            # Check hard exclusions in description/categories too
            if any(t in text_all for t in [
                "fiba", "olympic", "team usa", "usa basketball", "world cup", "eurobasket",
                "national team", "white house", "press conference", "headshot", "mugshot",
                "basketball hall of fame", "statue", "parade", "celebrity", "ncaa", "college basketball",
                "asvel", "metropolitans", "real madrid", "euroleague", "summer league", "draft combine",
                "coach of the", "as coach", "head coach",
            ]):
                continue

            # Extract dated seasons
            dated = extract_date_candidates(fname, ext, cats)

            # Filter dated seasons to seasons this player is in our roster (or ±1 year if player played then)
            matched_seasons = []
            for slbl, conf, dsrc in dated:
                if slbl in entry_by_season:
                    matched_seasons.append((slbl, conf, dsrc, 0))

            # If exact season didn't hit a roster year, check ±1 year inside player's active roster seasons
            if not matched_seasons and dated:
                for slbl, conf, dsrc in dated:
                    sy = int(slbl[:4])
                    for delta in (-1, 1):
                        adj = f"{sy+delta}-{str(sy+delta+1)[-2:]}"
                        if adj in entry_by_season:
                            matched_seasons.append((adj, "adjacent_season", dsrc, abs(delta)))
                            break

            # If STILL undated, ONLY consider for pre-1980 vintage players with narrow career spans
            if not matched_seasons and max_py <= 1982:
                # Assign low-priority undated candidate to player's peak season(s)
                best_e = max(entries, key=lambda x: x["priority"])
                matched_seasons.append((best_e["season"], "undated_career", "undated", 2))

            if not matched_seasons:
                continue

            # Score image suitability for full-body shorts measurement
            aspect = h / max(w, 1)
            score = 0.0
            # Vertical / portrait or full-body action framing strongly preferred
            if 1.15 <= aspect <= 2.3:
                score += 25
            elif 0.75 <= aspect < 1.15:
                score += 12
            else:
                score += 4

            # Prefer higher resolution
            if min(w, h) >= 600:
                score += 15
            elif min(w, h) >= 400:
                score += 8

            # Bonus for known prolific full-body NBA game photographers
            artist = strip_html(ext.get("Artist", {}).get("value", ""))
            credit = strip_html(ext.get("Credit", {}).get("value", ""))
            lic = strip_html(ext.get("LicenseShortName", {}).get("value", ""))
            author_all = f"{artist} {credit} {fname}".lower()
            if any(p in author_all for p in ["lipofsky", "erik drost", "all-pro reels", "keith allison", "jamie smed", "michael t", "wally gobetz"]):
                score += 18

            # Soft penalties
            if any(p in fname.lower() for p in SOFT_PENALTY_TERMS):
                score -= 10
            if "cropped" in fname.lower():
                score -= 15

            for slbl, conf, dsrc, delta in matched_seasons:
                e = entry_by_season[slbl]
                conf_bonus = {"explicit_season": 30, "exact_date": 28, "calendar_year": 16, "offseason_year": 10, "adjacent_season": 4, "undated_career": -8}.get(conf, 0)
                total_score = round(score + conf_bonus + e["priority"] * 0.15, 2)
                season_candidates[slbl].append({
                    "season": slbl,
                    "start_year": e["start_year"],
                    "player_name": e["name"],
                    "wiki_title": wt,
                    "team": e["team"],
                    "honors": e["honors"],
                    "height_in": e["height_in"],
                    "height_cm": e["height_cm"],
                    "height_display": e["height_display"],
                    "file_title": fname,
                    "url": info["url"],
                    "thumburl": info["thumburl"],
                    "source_page": info["descriptionurl"],
                    "width": w,
                    "height": h,
                    "date_confidence": conf,
                    "date_source": dsrc,
                    "artist": artist[:120],
                    "license": lic[:60],
                    "description": desc[:240],
                    "rank_score": total_score,
                })

    # Sort each season's candidates and keep top diverse candidates (max 3 per player per season)
    report_lines = []
    thin_seasons = []
    for slbl in sorted(season_candidates.keys()):
        cands = sorted(season_candidates[slbl], key=lambda x: -x["rank_score"])
        kept = []
        per_player = {}
        seen_files = set()
        for c in cands:
            if c["file_title"] in seen_files:
                continue
            cnt = per_player.get(c["wiki_title"], 0)
            if cnt >= 3:
                continue
            per_player[c["wiki_title"]] = cnt + 1
            seen_files.add(c["file_title"])
            kept.append(c)
            if len(kept) >= 18:
                break
        season_candidates[slbl] = kept
        uniq_players = len(per_player)
        exact_cnt = sum(1 for c in kept if c["date_confidence"] in ("explicit_season", "exact_date", "calendar_year"))
        line = f"{slbl}: {len(kept):2d} candidates across {uniq_players:2d} unique players ({exact_cnt:2d} dated)"
        report_lines.append(line)
        if uniq_players < 4:
            thin_seasons.append((slbl, uniq_players, len(kept)))

    (DATA_DIR / "photo_candidates.json").write_text(json.dumps(season_candidates, indent=2))
    (DATA_DIR / "coverage_report.txt").write_text("\n".join(report_lines))
    print("\n=== COVERAGE SUMMARY ===")
    print(f"Total seasons: {len(season_candidates)}")
    print(f"Seasons with >= 4 unique players having Commons candidates: {len(season_candidates) - len(thin_seasons)}/81")
    print(f"Thin seasons (< 4 unique players): {len(thin_seasons)}")
    for s, up, cnt in thin_seasons:
        print(f"  THIN {s}: {up} players, {cnt} photos")


if __name__ == "__main__":
    main()
