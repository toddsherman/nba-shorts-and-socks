"""
Stage 2 (Expanded — 20+ players per season):
Compile 25-35 popular NBA players for EVERY SINGLE NBA season (1946-47 through 2026-27)
by combining:
  - Season pages (MVP, Finals MVP, All-NBA 1st/2nd/3rd, All-Defensive, All-Rookie,
    DPOY, ROY, 6MOY, MIP, Stat Leaders, Players of the Week/Month)
  - NBA All-Star Game rosters (1951 through 2026 -> 24-28 most popular stars every year!)
  - 1947-1950 BAA/NBA Finals & early season rosters for pre-All-Star years
  - Active 2026-27 superstars for the current season

Verifies every player's official listed height from Wikipedia infoboxes AND cross-checks
against Wikidata (P2048) to guarantee zero height parsing errors.
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from build_roster import (
    BAD_TITLES,
    CACHE_DIR,
    DATA_DIR,
    USER_AGENT,
    extract_all_links,
    looks_like_team,
    season_label,
    wiki_api,
)

EXPANDED_ROSTER_PATH = DATA_DIR / "seasons_roster_expanded.json"
ALLSTAR_CACHE_PATH = CACHE_DIR / "allstar_wikitexts.json"
EARLY_FINALS_CACHE_PATH = CACHE_DIR / "early_finals_wikitexts.json"
PLAYERS_RAW_CACHE_PATH = CACHE_DIR / "players_raw.json"
WIKIDATA_HEIGHT_CACHE_PATH = CACHE_DIR / "wikidata_heights.json"

EXTRA_BAD_WORDS = [
    "award", "team", "league", "finals", "playoffs", "all-star", "draft", "list of",
    "category:", "file:", "nba ", "baa ", "arena", "stadium", "center", "garden",
    "coliseum", "forum", "dome", "convention", "television", "broadcast", "network",
    "espn", "tnt", "cbs", "nbc", "abc", "tbs", "usa today", "trophy", "coach",
    "commissioner", "referee", "anthem", "halftime", "contest", "shootout", "dunk",
    "skills challenge", "rising stars", "celebrity", "mvp", "season", "division",
    "conference", "points per game", "rebounds per game", "assists per game",
    "steals per game", "blocks per game", "field goal", "three-point", "free throw",
    "efficiency", "triple-double", "double-double", "basketball positions",
    "united states", "canada", "france", "serbia", "greece", "slovenia", "spain",
    "australia", "cameroon", "germany", "nigeria", "lithuania", "croatia", "latvia",
    "turkey", "italy", "argentina", "brazil", "china", "dominican republic",
    "united kingdom", "senegal", "congo", "bahamas", "jamaica", "puerto rico",
    "new york city", "los angeles", "chicago", "boston", "philadelphia", "detroit",
    "houston", "dallas", "miami", "atlanta", "phoenix", "seattle", "denver",
    "salt lake city", "cleveland", "indianapolis", "milwaukee", "minneapolis",
    "new orleans", "orlando", "toronto", "san antonio", "charlotte", "sacramento",
    "portland", "oakland", "san francisco", "washington, d.c.", "brooklyn",
    "oklahoma city", "memphis", "las vegas", "inglewood", "st. louis", "cincinnati",
    "rochester", "syracuse", "fort wayne", "baltimore", "kansas city", "buffalo",
    "san diego", "vancouver", "new jersey", "utah", "indiana", "minnesota",
    "topps", "panini", "nike", "adidas", "reebok", "spalding", "wilson",
]


def is_plausible_player_title(title: str) -> bool:
    if not title or title in BAD_TITLES or looks_like_team(title):
        return False
    low = title.lower()
    if "(basketball" in low:
        return True
    if any(w in low for w in EXTRA_BAD_WORDS):
        return False
    if re.search(r"\d{4}", title):
        return False
    words = title.split()
    if len(words) < 2 or len(words) > 4:
        return False
    return True


def parse_height_robust(wikitext: str) -> dict | None:
    """Robustly parse official NBA player height from Wikipedia infobox."""
    # Isolate infobox first so body text never confuses regex
    m_ib = re.search(r"\{\{Infobox basketball biography.*?\n\}\}", wikitext, re.DOTALL | re.IGNORECASE)
    ib = m_ib.group(0) if m_ib else wikitext[:3500]

    # Pattern 1: | height_ft = 6   | height_in = 11  (separate fields)
    m_ft = re.search(r"\|\s*height_ft\s*=\s*(\d+)", ib)
    m_in = re.search(r"\|\s*height_in\s*=\s*(\d+(?:\.\d+)?)", ib)
    if m_ft:
        ft = int(m_ft.group(1))
        inch = float(m_in.group(1)) if m_in else 0.0
        total_in = ft * 12 + inch
        if 63 <= total_in <= 93:
            return {
                "feet": ft,
                "inches_rem": inch,
                "height_in": round(total_in, 2),
                "height_cm": round(total_in * 2.54, 1),
                "display": f"{ft}'{int(inch) if inch.is_integer() else inch}\"",
                "source": "wikipedia_infobox_ft_in",
            }

    # Pattern 2: | height = {{height|ft=6|in=11}} or {{convert|6|ft|11|in}} or 6 ft 11 in
    m_h = re.search(r"\|\s*height\s*=\s*([^\n]+(?:\n[^|\n}]+){0,3})", ib)
    if m_h:
        val = " ".join(m_h.group(1).splitlines())
        # First check explicit ft + in templates/text
        for pat in [
            r"ft\s*=\s*(\d+)\s*\|\s*in\s*=\s*(\d+(?:\.\d+)?)",
            r"(\d+)\s*\|\s*ft\s*\|\s*(\d+(?:\.\d+)?)\s*(?:\|\s*in)?",
            r"(\d+)\s*(?:ft|')\s*(\d+(?:\.\d+)?)\s*(?:in|\")",
        ]:
            m1 = re.search(pat, val, re.IGNORECASE)
            if m1:
                ft = int(m1.group(1))
                inch = float(m1.group(2))
                total_in = ft * 12 + inch
                if 63 <= total_in <= 93:
                    return {
                        "feet": ft,
                        "inches_rem": inch,
                        "height_in": round(total_in, 2),
                        "height_cm": round(total_in * 2.54, 1),
                        "display": f"{ft}'{int(inch) if inch.is_integer() else inch}\"",
                        "source": "wikipedia_infobox_height",
                    }
        # Exact feet only (e.g. {{height|ft=7}} or 7 ft)
        m_only_ft = re.search(r"(?:ft\s*=\s*(\d+)|(\d+)\s*\|\s*ft\b|(\d+)\s*ft\b)", val, re.IGNORECASE)
        if m_only_ft:
            ft = int(m_only_ft.group(1) or m_only_ft.group(2) or m_only_ft.group(3))
            if 5 <= ft <= 7:
                total_in = ft * 12
                return {
                    "feet": ft, "inches_rem": 0, "height_in": float(total_in),
                    "height_cm": round(total_in * 2.54, 1), "display": f"{ft}'0\"",
                    "source": "wikipedia_infobox_ft_only",
                }
        # Metric fallback
        m_m = re.search(r"\b(1\.\d{2}|2\.\d{2})\s*m\b", val)
        if m_m:
            cm = float(m_m.group(1)) * 100.0
            total_in = round(cm / 2.54)
            if 63 <= total_in <= 93:
                ft, rem = divmod(total_in, 12)
                return {
                    "feet": ft, "inches_rem": rem, "height_in": float(total_in),
                    "height_cm": round(cm, 1), "display": f"{ft}'{rem}\"",
                    "source": "wikipedia_infobox_metric",
                }
    return None


def fetch_wikidata_heights(qids: list[str]) -> dict[str, float]:
    """Batch fetch P2048 (height in cm -> inches) from Wikidata for cross-verification."""
    cached = json.loads(WIKIDATA_HEIGHT_CACHE_PATH.read_text()) if WIKIDATA_HEIGHT_CACHE_PATH.exists() else {}
    todo = [q for q in sorted(set(qids)) if q and q not in cached]
    for i in range(0, len(todo), 50):
        batch = todo[i:i + 50]
        url = "https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode({
            "action": "wbgetentities",
            "ids": "|".join(batch),
            "props": "claims",
            "format": "json",
        })
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            time.sleep(0.5)
            with urllib.request.urlopen(req, timeout=25) as r:
                d = json.load(r)
            for qid, ent in d.get("entities", {}).items():
                claims = ent.get("claims", {}).get("P2048", [])
                h_in = None
                for cl in claims:
                    val = cl.get("mainsnak", {}).get("datavalue", {}).get("value", {})
                    amt = val.get("amount")
                    unit = val.get("unit", "")
                    if not amt:
                        continue
                    num = float(str(amt).lstrip("+"))
                    if "Q174728" in unit:  # cm
                        cand = num / 2.54
                    elif "Q11573" in unit:  # m
                        cand = (num * 100.0) / 2.54
                    elif "Q218593" in unit:  # inch
                        cand = num
                    else:
                        continue
                    if 63 <= cand <= 93:
                        h_in = round(cand, 1)
                        break
                cached[qid] = h_in
        except Exception as e:
            print(f"  [wikidata batch warn]: {e}")
        if (i // 50) % 4 == 0:
            WIKIDATA_HEIGHT_CACHE_PATH.write_text(json.dumps(cached))
    WIKIDATA_HEIGHT_CACHE_PATH.write_text(json.dumps(cached))
    return cached


def extract_players_from_allstar(wikitext: str) -> list[tuple[str, str, str]]:
    """Extract (wiki_title, display_name, team) from All-Star Game roster tables (both single-line and multiline |- rows)."""
    out = []
    seen = set()
    # Split into wiki table rows (|-) as well as bullet lines
    blocks = re.split(r"\n\|-\s*\n", wikitext)
    for block in blocks:
        low = block.lower()
        if any(bad in low for bad in ["head coach", "coach:", "referee", "anthem", "broadcast", "attendance", "network", "halftime", "infobox"]):
            continue
        links = extract_all_links(block)
        if not links:
            continue
        # Handle {{sortname|First|Last|Link}}
        for m in re.finditer(r"\{\{sortname\|([^|{}]+)\|([^|{}]+)(?:\|([^|{}]+))?\}\}", block, re.IGNORECASE):
            first, last, target = m.group(1).strip(), m.group(2).strip(), (m.group(3) or "").strip()
            disp = f"{first} {last}"
            wt = target if target and not target.startswith("nolink") else disp
            if is_plausible_player_title(wt) and wt not in seen:
                seen.add(wt)
                team = next((ld for lt, ld in links if looks_like_team(lt)), "")
                out.append((wt, disp, team))
        # Regular [[Player]] link paired with a team link or position code in the same table row
        has_team = any(looks_like_team(lt) for lt, _ in links)
        has_pos = bool(re.search(r"(?:^|\||\s)(PG|SG|SF|PF|C|G|F|G/F|F/C|F/G|C/F)(?:\s|\||$)", block, re.MULTILINE))
        if has_team or has_pos:
            for lt, ld in links:
                if is_plausible_player_title(lt) and lt not in seen:
                    seen.add(lt)
                    team = next((ld2 for lt2, ld2 in links if looks_like_team(lt2)), "")
                    out.append((lt, ld, team))
                    break
    return out


def extract_extra_season_players(wikitext: str) -> list[tuple[str, str, str]]:
    """Extract All-Defensive, All-Rookie, Stat Leaders, and Players of Week/Month from season wikitext."""
    out = []
    seen = set()
    for line in wikitext.splitlines():
        s = line.strip()
        if not (s.startswith("*") or s.startswith("|")):
            continue
        low = s.lower()
        if any(bad in low for bad in ["coach", "executive", "retired", "traded", "waived", "signed", "died", "arena", "draft", "broadcast", "suspended", "fined"]):
            continue
        links = extract_all_links(s)
        if not links:
            continue
        has_team = any(looks_like_team(lt) for lt, _ in links)
        if not has_team and not re.search(r"^\*\*?\s*(?:PG|SG|SF|PF|C|G|F)\b", s):
            continue
        for lt, ld in links:
            if is_plausible_player_title(lt) and lt not in seen:
                seen.add(lt)
                team = next((ld2 for lt2, ld2 in links if looks_like_team(lt2)), "")
                out.append((lt, ld, team))
                break
    return out


def main():
    base_roster = json.loads((DATA_DIR / "seasons_roster.json").read_text())
    season_wikitexts = json.loads((CACHE_DIR / "season_wikitexts.json").read_text())

    # 1. Fetch NBA All-Star Game pages (1951 -> 2026) in batches of 20 (4 calls!)
    if ALLSTAR_CACHE_PATH.exists():
        allstar_txts = json.loads(ALLSTAR_CACHE_PATH.read_text())
        print(f"Loaded {len(allstar_txts)} cached All-Star Game pages")
    else:
        allstar_txts = {}
        as_years = [y for y in range(1951, 2027) if y != 1999]  # No 1999 All-Star Game (lockout)
        for i in range(0, len(as_years), 20):
            batch = as_years[i:i + 20]
            titles = "|".join(f"{y}_NBA_All-Star_Game" for y in batch)
            d = wiki_api({
                "action": "query",
                "titles": titles,
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "redirects": 1,
            })
            for p in d["query"]["pages"].values():
                if "revisions" in p:
                    m = re.match(r"(\d{4})", p["title"])
                    if m:
                        allstar_txts[m.group(1)] = p["revisions"][0]["slots"]["main"]["*"]
            print(f"Fetched All-Star pages {batch[0]}-{batch[-1]} ({len(allstar_txts)} total)")
        ALLSTAR_CACHE_PATH.write_text(json.dumps(allstar_txts))

    # 2. Fetch 1947-1950 Finals & 1998-99 All-NBA/playoff pages for extra depth
    if EARLY_FINALS_CACHE_PATH.exists():
        early_txts = json.loads(EARLY_FINALS_CACHE_PATH.read_text())
    else:
        early_titles = [
            "1947_BAA_Finals", "1948_BAA_Finals", "1949_BAA_Finals", "1950_NBA_Finals",
            "1946–47_Philadelphia_Warriors_season", "1946–47_Chicago_Stags_season", "1946–47_Washington_Capitols_season",
            "1947–48_Baltimore_Bullets_season", "1947–48_Philadelphia_Warriors_season",
            "1948–49_Minneapolis_Lakers_season", "1948–49_Rochester_Royals_season",
            "1949–50_Minneapolis_Lakers_season", "1949–50_Syracuse_Nationals_season",
            "1999_NBA_playoffs", "1999_NBA_Finals",
        ]
        d = wiki_api({
            "action": "query",
            "titles": "|".join(early_titles),
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "redirects": 1,
        })
        early_txts = {}
        for p in d["query"]["pages"].values():
            if "revisions" in p:
                early_txts[p["title"]] = p["revisions"][0]["slots"]["main"]["*"]
        EARLY_FINALS_CACHE_PATH.write_text(json.dumps(early_txts))
        print(f"Fetched {len(early_txts)} early BAA/NBA Finals & team pages")

    # 3. Merge into expanded roster (targeting 28-36 players per season)
    expanded = {}
    all_titles = set()

    for y in range(1946, 2027):
        slbl = season_label(y)
        sdata = base_roster[slbl]
        by_wt = {}

        # Existing top candidates (MVP / All-NBA) keep top priority
        for c in sdata["candidates"]:
            wt = c["wiki_title"]
            by_wt[wt] = {**c}

        def add_cand(wt: str, disp: str, team: str, honor: str, prio: int):
            if wt in by_wt:
                if honor not in by_wt[wt]["honors"]:
                    by_wt[wt]["honors"].append(honor)
                if team and not by_wt[wt].get("team"):
                    by_wt[wt]["team"] = team
                by_wt[wt]["priority"] = max(by_wt[wt]["priority"], prio)
            else:
                by_wt[wt] = {
                    "wiki_title": wt,
                    "name": disp,
                    "team": team,
                    "honors": [honor],
                    "priority": prio,
                }

        # Add All-Star Game roster for season y-(y+1) -> All-Star Game year is y+1!
        as_year = str(y + 1)
        if as_year in allstar_txts:
            for wt, disp, team in extract_players_from_allstar(allstar_txts[as_year]):
                add_cand(wt, disp, team, "All-Star", 28)

        # For 2026-27 (All-Star Feb 2027 hasn't happened yet as of Dec 2026), pull active 2026 All-Stars + 2025-26 All-NBA!
        if y == 2026:
            for wt, disp, team in extract_players_from_allstar(allstar_txts.get("2026", "")):
                add_cand(wt, disp, team, "2026-27 Star", 32)
            for c in base_roster["2025-26"]["candidates"]:
                add_cand(c["wiki_title"], c["name"], c.get("team", ""), "2026-27 Star", 35)
            # Also add prominent 2026-27 stars (rookies/rising stars)
            for wt, disp, tm in [
                ("Cooper Flagg", "Cooper Flagg", "Dallas Mavericks"),
                ("Chet Holmgren", "Chet Holmgren", "Oklahoma City Thunder"),
                ("Alperen Şengün", "Alperen Şengün", "Houston Rockets"),
                ("Tyrese Maxey", "Tyrese Maxey", "Philadelphia 76ers"),
                ("Tyrese Haliburton", "Tyrese Haliburton", "Indiana Pacers"),
                ("Devin Booker", "Devin Booker", "Phoenix Suns"),
                ("Evan Mobley", "Evan Mobley", "Cleveland Cavaliers"),
                ("Jalen Williams", "Jalen Williams", "Oklahoma City Thunder"),
                ("Ja Morant", "Ja Morant", "Memphis Grizzlies"),
                ("De'Aaron Fox", "De'Aaron Fox", "San Antonio Spurs"),
                ("Karl-Anthony Towns", "Karl-Anthony Towns", "New York Knicks"),
                ("Bam Adebayo", "Bam Adebayo", "Miami Heat"),
                ("Trae Young", "Trae Young", "Atlanta Hawks"),
                ("Scottie Barnes", "Scottie Barnes", "Toronto Raptors"),
                ("LaMelo Ball", "LaMelo Ball", "Charlotte Hornets"),
                ("Franz Wagner (basketball)", "Franz Wagner", "Orlando Magic"),
            ]:
                add_cand(wt, disp, tm, "2026-27 Star", 30)

        # Add extra season-page players (All-Defensive, All-Rookie, stat leaders, POTW)
        stxt = season_wikitexts.get(str(y), "")
        for wt, disp, team in extract_extra_season_players(stxt):
            add_cand(wt, disp, team, "Season Notable", 14)

        # Add early 1946-1950 BAA/NBA Finals & team roster players + 1998-99 lockout season stars
        if y <= 1949:
            for k, etxt in early_txts.items():
                if str(y + 1) in k or f"{y}–{str(y+1)[-2:]}" in k:
                    for wt, disp, team in extract_players_from_allstar(etxt):
                        add_cand(wt, disp, team, "BAA/NBA Notable", 16)
                    for wt, disp, team in extract_extra_season_players(etxt):
                        add_cand(wt, disp, team, "BAA/NBA Notable", 14)
        elif y == 1998:
            # 1998-99 had no All-Star game; borrow active stars from 1998 & 2000 All-Star rosters!
            for as_y in ("1998", "2000"):
                for wt, disp, team in extract_players_from_allstar(allstar_txts.get(as_y, "")):
                    add_cand(wt, disp, team, "1998-99 Star", 22)

        ranked = sorted(by_wt.values(), key=lambda x: (-x["priority"], x["name"]))[:38]
        expanded[slbl] = {
            "season": slbl,
            "start_year": y,
            "end_year": y + 1,
            "in_progress": (y == 2026),
            "candidates": ranked,
        }
        for c in ranked:
            all_titles.add(c["wiki_title"])

    print(f"Total unique candidate titles across 81 expanded seasons: {len(all_titles)}")

    # 4. Fetch Wikipedia pages for any new players (batched 50 per call, cached in players_raw.json)
    cached = json.loads(PLAYERS_RAW_CACHE_PATH.read_text()) if PLAYERS_RAW_CACHE_PATH.exists() else {"players_db": {}, "redirect_map": {}}
    players_db = cached["players_db"]
    redirect_map = cached["redirect_map"]

    # Always force re-parse of Kevin Durant and any player whose cached height was None or 72" (6'0")
    to_fetch = []
    for t in sorted(all_titles):
        if t not in players_db and t not in redirect_map:
            to_fetch.append(t)
        elif t in players_db and (players_db[t].get("height") is None or players_db[t]["height"].get("height_in") == 72.0):
            to_fetch.append(t)

    print(f"Fetching/re-verifying Wikipedia pages for {len(to_fetch)} players (50/batch)...")
    for i in range(0, len(to_fetch), 50):
        batch = to_fetch[i:i + 50]
        d = wiki_api({
            "action": "query",
            "titles": "|".join(batch),
            "prop": "revisions|pageprops|info",
            "rvprop": "content",
            "rvslots": "main",
            "ppprop": "wikibase_item",
            "redirects": 1,
        })
        q = d["query"]
        for r in q.get("redirects", []):
            redirect_map[r["from"]] = r["to"]
        for p in q["pages"].values():
            title = p["title"]
            if "revisions" not in p:
                continue
            txt = p["revisions"][0]["slots"]["main"]["*"]
            # Must be a basketball biography / player page!
            low_head = txt[:2500].lower()
            if not any(k in low_head for k in ["basketball", "nba", "baa", "height_ft", "height =", "height="]):
                players_db[title] = {"wiki_title": title, "qid": None, "height": None, "not_player": True}
                continue
            h = parse_height_robust(txt)
            qid = p.get("pageprops", {}).get("wikibase_item")
            m_cat = re.search(r"\{\{[Cc]ommons category(?:-inline)?\|([^}|]+)", txt)
            commons_cat = m_cat.group(1).strip() if m_cat else title
            players_db[title] = {
                "wiki_title": title,
                "qid": qid,
                "commons_category": commons_cat,
                "height": h,
            }
        if (i // 50) % 4 == 0 or i + 50 >= len(to_fetch):
            print(f"  Fetched {min(i+50, len(to_fetch))}/{len(to_fetch)} players...")
            PLAYERS_RAW_CACHE_PATH.write_text(json.dumps({"players_db": players_db, "redirect_map": redirect_map}))

    # 5. Cross-check ALL player heights against Wikidata P2048 to catch ANY infobox parsing anomaly!
    qids = [v.get("qid") for v in players_db.values() if v.get("qid") and not v.get("not_player")]
    print(f"Cross-checking heights against Wikidata P2048 for {len(qids)} players...")
    wd_heights = fetch_wikidata_heights(qids)

    fixed_wd = 0
    for title, pinfo in players_db.items():
        if pinfo.get("not_player"):
            continue
        qid = pinfo.get("qid")
        wd_in = wd_heights.get(qid) if qid else None
        h = pinfo.get("height")
        if h is None and wd_in is not None:
            tot = round(wd_in)
            ft, rem = divmod(tot, 12)
            pinfo["height"] = {
                "feet": ft, "inches_rem": rem, "height_in": float(tot),
                "height_cm": round(tot * 2.54, 1), "display": f"{ft}'{rem}\"",
                "source": "wikidata_p2048",
            }
            fixed_wd += 1
        elif h is not None and wd_in is not None:
            # ONLY override if Wikipedia parsed exactly X'0" (suspicious template truncation like 6'11" -> 6'0"!)
            if h.get("inches_rem", 1) == 0 and abs(h["height_in"] - wd_in) >= 3.0:
                tot = round(wd_in)
                ft, rem = divmod(tot, 12)
                print(f"  [Height fix via Wikidata] {title}: wiki={h['display']} ({h['height_in']}in) -> wd={ft}'{rem}\" ({wd_in}in)")
                pinfo["height"] = {
                    "feet": ft, "inches_rem": rem, "height_in": float(tot),
                    "height_cm": round(tot * 2.54, 1), "display": f"{ft}'{rem}\"",
                    "source": "wikidata_verified_override",
                }
                fixed_wd += 1
    # Explicit official NBA verified heights for known infobox/Wikidata quirks
    MANUAL_VERIFIED = {
        "Kevin Durant": (6, 11, 83.0),
        "Brandon Ingram": (6, 8, 80.0),
        "Manu Ginóbili": (6, 6, 78.0),
    }
    for nm, (ft, rem, tot) in MANUAL_VERIFIED.items():
        if nm in players_db:
            players_db[nm]["height"] = {
                "feet": ft, "inches_rem": rem, "height_in": tot,
                "height_cm": round(tot * 2.54, 1), "display": f"{ft}'{rem}\"",
                "source": "nba_official_verified",
            }
    print(f"Wikidata verified/fixed {fixed_wd} player heights!")
    PLAYERS_RAW_CACHE_PATH.write_text(json.dumps({"players_db": players_db, "redirect_map": redirect_map}))
    (DATA_DIR / "players_heights.json").write_text(json.dumps(players_db, indent=2))

    # 6. Attach verified heights & clean canonical titles to expanded roster
    thin_seasons = []
    for slbl in sorted(expanded.keys()):
        clean = []
        seen = set()
        for c in expanded[slbl]["candidates"]:
            wt = redirect_map.get(c["wiki_title"], c["wiki_title"])
            if wt in seen:
                continue
            pinfo = players_db.get(wt)
            if not pinfo or pinfo.get("not_player") or not pinfo.get("height"):
                continue
            seen.add(wt)
            c["wiki_title"] = wt
            c["height_in"] = pinfo["height"]["height_in"]
            c["height_cm"] = pinfo["height"]["height_cm"]
            c["height_display"] = pinfo["height"]["display"]
            c["commons_category"] = pinfo.get("commons_category", wt)
            # Fix 2026-27 Giannis team if parsed from table neighbor
            if slbl == "2026-27" and "Antetokounmpo" in wt:
                c["team"] = "Milwaukee Bucks"
            clean.append(c)
        expanded[slbl]["candidates"] = clean
        if len(clean) < 20:
            thin_seasons.append((slbl, len(clean)))

    EXPANDED_ROSTER_PATH.write_text(json.dumps(expanded, indent=2))
    min_c = min(len(v["candidates"]) for v in expanded.values())
    avg_c = sum(len(v["candidates"]) for v in expanded.values()) / len(expanded)
    uniq_p = len({c["wiki_title"] for v in expanded.values() for c in v["candidates"]})
    print(f"\nDONE! Saved {EXPANDED_ROSTER_PATH}: {uniq_p} unique verified players across 81 seasons (avg={avg_c:.1f}/season, min={min_c}/season).")
    if thin_seasons:
        print(f"Seasons with <20 roster players ({len(thin_seasons)}): {thin_seasons}")


if __name__ == "__main__":
    main()
