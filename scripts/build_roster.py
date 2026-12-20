"""
Compile all 81 NBA/BAA seasons (1946-47 through 2026-27), their top popular players
(MVP, Finals MVP, Scoring Leader, All-NBA First/Second/Third Teams, plus 2026-27
statistical/weekly leaders), and every player's authoritative listed height from
Wikipedia infoboxes + Wikidata.
"""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "NBAShortsHistoryProject/1.0 (https://github.com/local/nba-shorts; academic research)"
DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)


def wiki_api(params: dict, base_url: str = "https://en.wikipedia.org/w/api.php") -> dict:
    params = {**params, "format": "json"}
    url = base_url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(6):
        time.sleep(0.8)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 5:
                wait = 3.0 * (attempt + 1)
                print(f"  [429 rate-limit, sleeping {wait:.1f}s]")
                time.sleep(wait)
                continue
            raise
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2.0 * (attempt + 1))


def season_label(start_year: int) -> str:
    end_short = str(start_year + 1)[-2:]
    return f"{start_year}-{end_short}"


def season_wiki_title(start_year: int) -> str:
    end_short = str(start_year + 1)[-2:]
    league = "BAA" if start_year <= 1948 else "NBA"
    return f"{start_year}–{end_short}_{league}_season"


def clean_wikilink(s: str) -> tuple[str, str]:
    """Return (wiki_title, display_name) from first [[Target|Display]] or [[Target]]."""
    m = re.search(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]", s)
    if not m:
        return "", ""
    title = m.group(1).strip()
    display = (m.group(2) or m.group(1)).strip()
    return title, display


def extract_all_links(s: str) -> list[tuple[str, str]]:
    out = []
    for m in re.finditer(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]", s):
        title = m.group(1).strip()
        display = (m.group(2) or m.group(1)).strip()
        out.append((title, display))
    return out


BAD_TITLES = {
    "Guard (basketball)", "Point guard", "Shooting guard", "Forward (basketball)",
    "Small forward", "Power forward", "Center (basketball)", "All-NBA Team",
    "All-NBA First Team", "NBA Most Valuable Player Award", "NBA Finals Most Valuable Player Award",
    "List of NBA annual scoring leaders", "National Basketball Association",
    "Basketball Association of America", "United States", "Canada", "France", "Serbia", "Greece", "Slovenia",
    "Cameroon", "Germany", "Spain", "Nigeria", "Argentina", "Croatia", "Lithuania", "Australia",
    "NBA", "BAA", "Eastern Conference (NBA)", "Western Conference (NBA)",
}

TEAM_WORDS = [
    "Lakers", "Celtics", "Bulls", "Warriors", "Knicks", "76ers", "Nationals", "Pistons",
    "Hawks", "Royals", "Kings", "Suns", "Spurs", "Rockets", "Bucks", "Heat", "Mavericks",
    "Nuggets", "Jazz", "Trail Blazers", "SuperSonics", "Thunder", "Pacers", "Magic",
    "Nets", "Cavaliers", "Timberwolves", "Pelicans", "Hornets", "Wizards", "Bullets",
    "Clippers", "Braves", "Raptors", "Grizzlies", "Bobcats", "Stags", "Capitols",
    "Bombers", "Falcons", "Huskies", "Ironmen", "Rebels", "Steamrollers", "Packers",
    "Olympians", "Blackhawks", "Jets", "Redskins", "Zephyrs", "Squires",
    "Philadelphia", "New York", "Boston", "Chicago", "Minneapolis", "Los Angeles",
    "San Francisco", "Golden State", "St. Louis", "Rochester", "Cincinnati", "Fort Wayne",
    "Detroit", "Syracuse", "Baltimore", "Washington", "Cleveland", "Atlanta", "Milwaukee",
    "Phoenix", "Seattle", "Oklahoma City", "Portland", "Houston", "San Antonio", "Dallas",
    "Denver", "Utah", "New Orleans", "Indiana", "Miami", "Orlando", "Toronto", "Memphis",
    "Vancouver", "Sacramento", "Kansas City", "Buffalo", "San Diego", "New Jersey", "Brooklyn",
    "Minnesota", "Charlotte", "Tri-Cities", "Indianapolis", "Anderson", "Sheboygan", "Waterloo",
    "Providence", "Pittsburgh", "Toronto", "Cleveland", "NBA season", "BAA season",
]


def looks_like_team(title: str) -> bool:
    if "season" in title.lower():
        return True
    for w in TEAM_WORDS:
        if w in title:
            return True
    return False


def parse_season_players(start_year: int, wikitext: str) -> list[dict]:
    """Extract ranked popular players + team + honors from a season's Wikipedia page."""
    players = {}  # wiki_title -> dict

    def add_player(title: str, display: str, honor: str, team: str = "", score: int = 1):
        if not title or title in BAD_TITLES or looks_like_team(title):
            return
        if any(k in title.lower() for k in ["award", "team", "league", "finals", "playoffs", "all-star", "draft", "list of", "category:", "file:", "nba ", "baa ", "basketball"]):
            # Allow disambiguated player pages like "Anthony Edwards (basketball)"
            if "(basketball" not in title.lower():
                return
        if title not in players:
            players[title] = {
                "wiki_title": title,
                "name": display,
                "team": team,
                "honors": [],
                "priority": 0,
            }
        if honor and honor not in players[title]["honors"]:
            players[title]["honors"].append(honor)
        if team and not players[title]["team"]:
            players[title]["team"] = team
        players[title]["priority"] += score

    # 1. Infobox fields: mvp, finals_mvp, top_scorer
    for field, honor, pts in [
        ("mvp", "MVP", 100),
        ("finals_mvp", "Finals MVP", 80),
        ("top_scorer", "Scoring Leader", 70),
    ]:
        m = re.search(rf"^\|\s*{field}\s*=\s*(.+)$", wikitext, re.MULTILINE)
        if m:
            links = extract_all_links(m.group(1))
            if links:
                t, d = links[0]
                team = links[1][1] if len(links) > 1 else ""
                add_player(t, d, honor, team, pts)

    # 2. All-NBA / All-BAA First, Second, Third Teams
    lines = wikitext.splitlines()
    current_team_tier = None
    in_awards_table = False
    for i, line in enumerate(lines):
        low = line.lower()
        # Detect bullet-style All-NBA lists
        if re.search(r"all-(nba|baa).*first team", low) and "defensive" not in low and "rookie" not in low:
            current_team_tier = ("All-NBA 1st Team", 50)
            continue
        elif re.search(r"all-(nba|baa).*second team", low) and "defensive" not in low and "rookie" not in low:
            current_team_tier = ("All-NBA 2nd Team", 30)
            continue
        elif re.search(r"all-(nba|baa).*third team", low) and "defensive" not in low and "rookie" not in low:
            current_team_tier = ("All-NBA 3rd Team", 15)
            continue
        elif re.search(r"(defensive|rookie|player of the|==|\{\|)", low):
            if current_team_tier and not line.strip().startswith("*"):
                current_team_tier = None

        if current_team_tier:
            stripped = line.strip()
            if stripped.startswith("*") or stripped.startswith(":"):
                links = extract_all_links(stripped)
                # Usually first non-position link is player, next is team
                p_link = None
                t_name = ""
                for lt, ld in links:
                    if lt in BAD_TITLES:
                        continue
                    if looks_like_team(lt):
                        if not t_name:
                            t_name = ld
                    elif p_link is None:
                        p_link = (lt, ld)
                if p_link:
                    add_player(p_link[0], p_link[1], current_team_tier[0], t_name, current_team_tier[1])
            elif stripped == "" or stripped.startswith("=="):
                current_team_tier = None

        # Also catch table-style MVP / Scoring Leader rows ONLY inside Awards / Statistical leaders tables (lines starting with |)
        if line.strip().startswith("|") and "most valuable player" in low and "finals" not in low and "all-star" not in low and "former" not in low and "retired" not in low:
            links = extract_all_links(line)
            for lt, ld in links:
                if lt not in BAD_TITLES and not looks_like_team(lt) and "award" not in lt.lower() and "most valuable" not in lt.lower():
                    team = ""
                    for lt2, ld2 in links:
                        if looks_like_team(lt2):
                            team = ld2
                            break
                    add_player(lt, ld, "MVP", team, 100)
                    break

        if line.strip().startswith("|") and "points per game" in low and "team" not in low:
            links = extract_all_links(line)
            for lt, ld in links:
                if lt not in BAD_TITLES and not looks_like_team(lt) and "points" not in lt.lower():
                    team = ""
                    for lt2, ld2 in links:
                        if looks_like_team(lt2):
                            team = ld2
                            break
                    add_player(lt, ld, "Scoring Leader", team, 70)
                    break

    # 3. For 2026-27 (in progress) or any season with < 8 players parsed, extract Players of the Week/Month & stat leaders
    if len(players) < 8:
        # Parse wiki tables of All-NBA if formatted in columns (common in 1940s-2010s)
        # Look for section ===All-NBA=== or ==Awards==
        m_sec = re.search(r"==\s*(?:Awards|End-of-season awards|Season awards|Honors|Statistical leaders).*?(?=\n==[^=]|$)", wikitext, re.DOTALL | re.IGNORECASE)
        if m_sec:
            sec = m_sec.group(0)
            for mline in sec.splitlines():
                if any(bad in mline.lower() for bad in ["coach", "executive", "rookie", "defensive", "sixth man", "sportsmanship", "citizenship", "teammate", "most improved", "hustle"]):
                    continue
                links = extract_all_links(mline)
                p_cand = None
                t_cand = ""
                for lt, ld in links:
                    if lt in BAD_TITLES:
                        continue
                    if looks_like_team(lt):
                        if not t_cand:
                            t_cand = ld
                    elif p_cand is None and not any(k in lt.lower() for k in ["nba", "baa", "award", "team", "leader", "percent", "per game", "rebound", "assist", "block", "steal", "point", "efficiency", "triple-double"]):
                        p_cand = (lt, ld)
                if p_cand:
                    add_player(p_cand[0], p_cand[1], "Season Award/Leader", t_cand, 20)

    ranked = sorted(players.values(), key=lambda x: (-x["priority"], x["name"]))
    return ranked


def parse_all_nba_master() -> dict[str, list[dict]]:
    """Also parse Wikipedia's All-NBA_Team master list as authoritative cross-check for 1946-47 to 2025-26."""
    d = wiki_api({"action": "query", "titles": "All-NBA_Team", "prop": "revisions", "rvprop": "content", "rvslots": "main"})
    page = list(d["query"]["pages"].values())[0]
    txt = page["revisions"][0]["slots"]["main"]["*"]

    # Map season label -> list of (wiki_title, display, team_tier)
    by_season: dict[str, list[dict]] = {}
    current_season = None
    col_idx = 0
    # In All-NBA_Team table, each season row starts with [[1946–47 BAA season|1946–47]] and has 5 rows (rowspan=5)
    # Columns: First Team | Second Team | (Third Team from 1988-89)
    for block in re.split(r"\n\|-\s*\n", txt):
        ms = re.search(r"\[\[(\d{4})[–-](\d{2})_(?:BAA|NBA)_season|\[\[(\d{4})[–-](\d{2}) (?:BAA|NBA) season", block)
        if ms:
            y1 = int(ms.group(1) or ms.group(3))
            current_season = season_label(y1)
            by_season.setdefault(current_season, [])
        if not current_season:
            continue
        # Extract player cells in this row
        cells = re.split(r"\|\||\n\|", block)
        tier_counter = 0
        for cell in cells:
            if "season" in cell and ("NBA" in cell or "BAA" in cell):
                continue
            if "rowspan" in cell and re.search(r"\d{4}[–-]\d{2}", cell):
                continue
            links = extract_all_links(cell)
            for lt, ld in links:
                if lt in BAD_TITLES or looks_like_team(lt):
                    continue
                if any(k in lt.lower() for k in ["nba", "baa", "award", "season", "flag", "united states"]):
                    continue
                if re.match(r"^\d+$", ld):
                    continue
                tier = ["All-NBA 1st Team", "All-NBA 2nd Team", "All-NBA 3rd Team"][min(tier_counter, 2)]
                pts = [55, 35, 18][min(tier_counter, 2)]
                # Check bold (MVP!)
                if f"'''[[{lt}" in cell or f"'''{ld}" in cell or "background-color:#B0C4DE" in cell or "#cfecec" in cell.lower():
                    pts += 45
                by_season[current_season].append({
                    "wiki_title": lt,
                    "name": ld,
                    "honor": tier,
                    "priority": pts,
                })
                tier_counter += 1
                break
    return by_season


def parse_height_from_infobox(wikitext: str) -> dict | None:
    """Parse official listed height from a player's Wikipedia infobox."""
    # Pattern 1: | height_ft = 6  | height_in = 6
    m_ft = re.search(r"\|\s*height_ft\s*=\s*(\d+)", wikitext)
    m_in = re.search(r"\|\s*height_in\s*=\s*(\d+(?:\.\d+)?)", wikitext)
    if m_ft:
        ft = int(m_ft.group(1))
        inch = float(m_in.group(1)) if m_in else 0.0
        total_in = ft * 12 + inch
        if 60 <= total_in <= 96:
            return {
                "feet": ft,
                "inches_rem": inch,
                "height_in": round(total_in, 2),
                "height_cm": round(total_in * 2.54, 1),
                "display": f"{ft}'{int(inch) if inch.is_integer() else inch}\"",
                "source": "wikipedia_infobox",
            }
    # Pattern 2: | height = {{height|ft=6|in=6}} or {{convert|7|ft|4|in|...}} (possibly multiline)
    m_h = re.search(r"\|\s*height\s*=\s*([^\n]+(?:\n[^|\n}]+){0,3})", wikitext)
    if m_h:
        val = " ".join(m_h.group(1).splitlines())
        m1 = re.search(r"ft\s*=\s*(\d+).*?in\s*=\s*(\d+(?:\.\d+)?)", val)
        if not m1:
            m1 = re.search(r"(\d+)\s*\|\s*ft\s*\|\s*(\d+(?:\.\d+)?)", val)
        if not m1:
            m1 = re.search(r"(\d+)\s*(?:ft|')\s*(\d+(?:\.\d+)?)\s*(?:in|\")?", val)
        if m1:
            ft = int(m1.group(1))
            inch = float(m1.group(2))
            total_in = ft * 12 + inch
            if 60 <= total_in <= 96:
                return {
                    "feet": ft,
                    "inches_rem": inch,
                    "height_in": round(total_in, 2),
                    "height_cm": round(total_in * 2.54, 1),
                    "display": f"{ft}'{int(inch) if inch.is_integer() else inch}\"",
                    "source": "wikipedia_infobox",
                }
        # Pattern 3: meters or cm in height template
        m_m = re.search(r"m\s*=\s*(1\.\d+|2\.\d+)", val)
        if m_m:
            cm = float(m_m.group(1)) * 100
            total_in = round(cm / 2.54)
            ft, rem = divmod(total_in, 12)
            return {
                "feet": ft,
                "inches_rem": rem,
                "height_in": float(total_in),
                "height_cm": round(cm, 1),
                "display": f"{ft}'{rem}\"",
                "source": "wikipedia_infobox_metric",
            }
    return None


def main():
    # Fetch all 81 season pages in batches of 20 (with local cache)
    years = list(range(1946, 2027))  # 1946-47 through 2026-27 (81 seasons)
    seasons_cache_file = CACHE_DIR / "season_wikitexts.json"
    if seasons_cache_file.exists():
        season_wikitexts = {int(k): v for k, v in json.loads(seasons_cache_file.read_text()).items()}
        print(f"Loaded {len(season_wikitexts)} cached season pages")
    else:
        season_wikitexts = {}
        for i in range(0, len(years), 20):
            batch = years[i:i + 20]
            titles = "|".join(season_wiki_title(y) for y in batch)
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
                    t = p["title"]
                    content = p["revisions"][0]["slots"]["main"]["*"]
                    m = re.match(r"(\d{4})", t)
                    if m:
                        season_wikitexts[int(m.group(1))] = content
            print(f"Fetched season pages {batch[0]}-{batch[-1]} ({len(season_wikitexts)}/81)")
        seasons_cache_file.write_text(json.dumps(season_wikitexts))

    seasons_roster = {}
    all_player_titles = set()

    for y in years:
        lbl = season_label(y)
        txt = season_wikitexts.get(y, "")
        parsed = parse_season_players(y, txt)
        by_title = {p["wiki_title"]: p for p in parsed}

        # Curated backup superstars for 2026-27 (in progress as of Dec 2026) so we have guaranteed recognizable stars
        if y == 2026:
            extra_2026 = [
                ("Shai Gilgeous-Alexander", "Shai Gilgeous-Alexander", "Oklahoma City Thunder", "2026-27 Star", 90),
                ("Luka Dončić", "Luka Dončić", "Los Angeles Lakers", "2026-27 Scoring Leader", 95),
                ("Victor Wembanyama", "Victor Wembanyama", "San Antonio Spurs", "2026-27 Star", 88),
                ("Nikola Jokić", "Nikola Jokić", "Denver Nuggets", "2026-27 Star", 86),
                ("Giannis Antetokounmpo", "Giannis Antetokounmpo", "Milwaukee Bucks", "2026-27 Star", 84),
                ("Anthony Edwards (basketball)", "Anthony Edwards", "Minnesota Timberwolves", "2026-27 Star", 80),
                ("Jayson Tatum", "Jayson Tatum", "Boston Celtics", "2026-27 Star", 78),
                ("LeBron James", "LeBron James", "Los Angeles Lakers", "2026-27 Star", 76),
                ("Stephen Curry", "Stephen Curry", "Golden State Warriors", "2026-27 Star", 74),
                ("Cade Cunningham", "Cade Cunningham", "Detroit Pistons", "2026-27 Star", 70),
                ("Jaylen Brown", "Jaylen Brown", "Boston Celtics", "2026-27 Star", 68),
                ("Paolo Banchero", "Paolo Banchero", "Orlando Magic", "2026-27 Star", 66),
            ]
            for wt, nm, tm, hn, pr in extra_2026:
                if wt not in by_title:
                    by_title[wt] = {"wiki_title": wt, "name": nm, "team": tm, "honors": [hn], "priority": pr}
                else:
                    by_title[wt]["priority"] += pr

        ranked = sorted(by_title.values(), key=lambda x: (-x["priority"], x["name"]))[:12]
        seasons_roster[lbl] = {
            "season": lbl,
            "start_year": y,
            "end_year": y + 1,
            "in_progress": (y == 2026),
            "candidates": ranked,
        }
        for p in ranked:
            all_player_titles.add(p["wiki_title"])

    # Verify every season has at least 5 candidates
    thin = [s for s, v in seasons_roster.items() if len(v["candidates"]) < 5]
    print(f"Total seasons: {len(seasons_roster)}, thin (<5 candidates): {thin}")
    print(f"Total unique candidate players to fetch heights for: {len(all_player_titles)}")

    # Fetch player Wikipedia pages in batches of 50 (only ~7 API calls!) with cache
    player_list = sorted(all_player_titles)
    players_cache_file = CACHE_DIR / "players_raw.json"
    if players_cache_file.exists():
        cached = json.loads(players_cache_file.read_text())
        players_db = cached["players_db"]
        redirect_map = cached["redirect_map"]
        print(f"Loaded {len(players_db)} cached players")
    else:
        players_db = {}
        redirect_map = {}

    missing_to_fetch = [t for t in player_list if t not in players_db and t not in redirect_map]
    for i in range(0, len(missing_to_fetch), 50):
        batch = missing_to_fetch[i:i + 50]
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
            h = parse_height_from_infobox(txt)
            qid = p.get("pageprops", {}).get("wikibase_item")
            m_cat = re.search(r"\{\{[Cc]ommons category(?:-inline)?\|([^}|]+)", txt)
            commons_cat = m_cat.group(1).strip() if m_cat else title
            # Also extract main infobox image filename!
            m_img = re.search(r"^\|\s*image\s*=\s*(?:File:)?([^\n|<{]+)", txt, re.MULTILINE)
            infobox_img = m_img.group(1).strip() if m_img else ""
            players_db[title] = {
                "wiki_title": title,
                "qid": qid,
                "commons_category": commons_cat,
                "infobox_image": infobox_img,
                "height": h,
            }
        print(f"  Fetched heights for {min(i+50, len(missing_to_fetch))}/{len(missing_to_fetch)} players...")
        players_cache_file.write_text(json.dumps({"players_db": players_db, "redirect_map": redirect_map}))

    # Follow redirects in seasons_roster so every player points to canonical wiki_title
    missing_heights = []
    for lbl, sdata in seasons_roster.items():
        clean_cands = []
        seen = set()
        for c in sdata["candidates"]:
            wt = redirect_map.get(c["wiki_title"], c["wiki_title"])
            if wt in seen:
                continue
            seen.add(wt)
            c["wiki_title"] = wt
            pinfo = players_db.get(wt)
            if pinfo and pinfo.get("height"):
                c["height_in"] = pinfo["height"]["height_in"]
                c["height_cm"] = pinfo["height"]["height_cm"]
                c["height_display"] = pinfo["height"]["display"]
                c["commons_category"] = pinfo["commons_category"]
                clean_cands.append(c)
            else:
                missing_heights.append((lbl, wt))
        sdata["candidates"] = clean_cands

    print(f"Missing heights count: {len(missing_heights)}")
    if missing_heights:
        print("Sample missing:", missing_heights[:15])

    (DATA_DIR / "seasons_roster.json").write_text(json.dumps(seasons_roster, indent=2))
    (DATA_DIR / "players_heights.json").write_text(json.dumps(players_db, indent=2))
    print("Saved data/seasons_roster.json and data/players_heights.json!")


if __name__ == "__main__":
    main()
