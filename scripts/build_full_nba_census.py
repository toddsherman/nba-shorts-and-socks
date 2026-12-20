"""
Phase 1A (Full NBA History Census — 1946-47 through 2026-27):
Collects EVERY player who played in EVERY NBA/BAA season (81 seasons, ~5,350 players,
~28,000 player-seasons) with official listed height, position, team(s), games, minutes,
Basketball-Reference ID, NBA.com ID, Wikipedia title, and Wikimedia Commons category.

Polite 3.2s pacing on Basketball-Reference with full HTML caching in data/cache/bbref/
so re-runs take <2 seconds.
"""
import html as html_lib
import json
import re
import string
import time
from collections import defaultdict
from pathlib import Path

import requests

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache" / "bbref"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_CENSUS_PATH = DATA_DIR / "nba_full_census.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

# Canonical NBA/BAA team abbreviation -> full display name (covers historical + modern)
TEAM_MAP = {
    "ATL": "Atlanta Hawks", "BAL": "Baltimore Bullets", "BLB": "Baltimore Bullets",
    "BOS": "Boston Celtics", "BRK": "Brooklyn Nets", "BUF": "Buffalo Braves",
    "CAP": "Capital Bullets", "CHA": "Charlotte Hornets", "CHH": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CHO": "Charlotte Hornets", "CHP": "Chicago Packers",
    "CHS": "Chicago Stags", "CHZ": "Chicago Zephyrs", "CIN": "Cincinnati Royals",
    "CLE": "Cleveland Cavaliers", "CLR": "Cleveland Rebels", "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets", "DET": "Detroit Pistons", "DNN": "Denver Nuggets",
    "DTF": "Detroit Falcons", "FTW": "Fort Wayne Pistons", "GSW": "Golden State Warriors",
    "HOU": "Houston Rockets", "IND": "Indiana Pacers", "INJ": "Indianapolis Jets",
    "INO": "Indianapolis Olympians", "KCK": "Kansas City Kings", "KCO": "Kansas City-Omaha Kings",
    "LAC": "Los Angeles Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "MLH": "Milwaukee Hawks", "MNL": "Minneapolis Lakers", "NJN": "New Jersey Nets",
    "NOH": "New Orleans Hornets", "NOJ": "New Orleans Jazz", "NOK": "New Orleans/Oklahoma City Hornets",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "NYN": "New York Nets",
    "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers",
    "PHO": "Phoenix Suns", "PHW": "Philadelphia Warriors", "PIT": "Pittsburgh Ironmen",
    "POR": "Portland Trail Blazers", "PRO": "Providence Steamrollers", "ROC": "Rochester Royals",
    "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs", "SDC": "San Diego Clippers",
    "SDR": "San Diego Rockets", "SEA": "Seattle SuperSonics", "SFW": "San Francisco Warriors",
    "SHE": "Sheboygan Red Skins", "STB": "St. Louis Bombers", "STL": "St. Louis Hawks",
    "SYR": "Syracuse Nationals", "TOR": "Toronto Raptors", "TRH": "Toronto Huskies",
    "TRI": "Tri-Cities Blackhawks", "UTA": "Utah Jazz", "VAN": "Vancouver Grizzlies",
    "WAS": "Washington Wizards", "WAT": "Waterloo Hawks", "WSB": "Washington Bullets",
    "WSC": "Washington Capitols", "AND": "Anderson Packers",
}


def parse_height_str(s: str) -> dict | None:
    m = re.match(r"^\s*(\d)-(\d{1,2})\s*$", s.strip())
    if not m:
        return None
    ft, inch = int(m.group(1)), int(m.group(2))
    if not (5 <= ft <= 8 and 0 <= inch <= 11):
        return None
    h_in = ft * 12 + inch
    return {
        "feet": ft,
        "inches_rem": inch,
        "height_in": float(h_in),
        "height_cm": round(h_in * 2.54, 1),
        "display": f"{ft}'{inch}\"",
        "source": "basketball_reference",
    }


def fetch_bbref_cached(sess: requests.Session, url: str, cache_name: str, last_fetch: list[float]) -> str:
    cpath = CACHE_DIR / cache_name
    if cpath.exists() and cpath.stat().st_size > 2000:
        return cpath.read_text(encoding="utf-8", errors="replace")

    for attempt in range(4):
        wait = 3.2 - (time.time() - last_fetch[0])
        if wait > 0:
            time.sleep(wait)
        last_fetch[0] = time.time()
        try:
            r = sess.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                r.encoding = "utf-8"
                txt = r.text
                cpath.write_text(txt, encoding="utf-8")
                return txt
            elif r.status_code == 404:
                cpath.write_text("", encoding="utf-8")
                return ""
            elif r.status_code == 429:
                ra = int(r.headers.get("Retry-After", "45"))
                print(f"  [429] {cache_name} -> sleeping {ra}s...")
                time.sleep(ra + 2)
            else:
                print(f"  [HTTP {r.status_code}] {cache_name}, retry {attempt+1}")
                time.sleep(5)
        except Exception as e:
            print(f"  [ERR] {cache_name}: {e}")
            time.sleep(5)
    return ""


def fetch_wikidata_nba_catalog() -> dict[str, dict]:
    """Single SPARQL pull mapping Basketball-Reference ID -> Commons category, primary image, Wikipedia title, NBA ID."""
    cpath = DATA_DIR / "cache" / "wikidata_nba_full.json"
    if cpath.exists() and cpath.stat().st_size > 10000:
        return json.loads(cpath.read_text())

    print("[Wikidata] Fetching complete NBA player -> Commons Category & Wikipedia mapping...")
    q = """
    SELECT ?bref ?p ?cat ?img ?nbaId ?article WHERE {
      ?p wdt:P2685 ?bref .
      OPTIONAL { ?p wdt:P373 ?cat . }
      OPTIONAL { ?p wdt:P18 ?img . }
      OPTIONAL { ?p wdt:P3647 ?nbaId . }
      OPTIONAL {
        ?article schema:about ?p ;
                 schema:isPartOf <https://en.wikipedia.org/> .
      }
    }
    """
    r = requests.get(
        "https://query.wikidata.org/sparql",
        params={"query": q, "format": "json"},
        headers={"User-Agent": "NBAShortsHistoryStudy/3.0 (academic research)"},
        timeout=45,
    )
    r.raise_for_status()
    rows = r.json()["results"]["bindings"]
    mapping = {}
    for row in rows:
        raw_bref = row["bref"]["value"]  # e.g. 'j/jordami01'
        bref_id = raw_bref.split("/")[-1].strip().lower()
        entry = mapping.setdefault(bref_id, {
            "qid": row["p"]["value"].split("/")[-1],
            "commons_category": None,
            "primary_image": None,
            "nba_id": None,
            "wiki_title": None,
        })
        if "cat" in row and not entry["commons_category"]:
            entry["commons_category"] = row["cat"]["value"]
        if "img" in row and not entry["primary_image"]:
            entry["primary_image"] = row["img"]["value"]
        if "nbaId" in row and not entry["nba_id"]:
            entry["nba_id"] = row["nbaId"]["value"]
        if "article" in row and not entry["wiki_title"]:
            art = row["article"]["value"].split("/wiki/")[-1]
            entry["wiki_title"] = requests.utils.unquote(art).replace("_", " ")

    cpath.write_text(json.dumps(mapping, indent=2))
    print(f"  Wikidata mapped {len(mapping)} BBRef IDs ({sum(1 for v in mapping.values() if v['commons_category'])} with Commons category, {sum(1 for v in mapping.values() if v['wiki_title'])} with Wikipedia article)")
    return mapping


def main():
    t0 = time.time()
    sess = requests.Session()
    last_fetch = [0.0]

    # 1. Wikidata mapping (1 fast request)
    wd_map = fetch_wikidata_nba_catalog()

    # 2. All 26 letter player index pages -> ALL NBA/BAA players & official heights!
    print("[BBRef] Fetching 26 player index pages (a..z) for official heights...")
    players: dict[str, dict] = {}
    row_re = re.compile(
        r'<tr[^>]*>\s*<th[^>]*data-append-csv="([^"]+)"[^>]*>.*?<a href="([^"]+)">([^<]+)</a>.*?'
        r'data-stat="year_min"[^>]*>(\d+)<.*?'
        r'data-stat="year_max"[^>]*>(\d+)<.*?'
        r'data-stat="pos"[^>]*>([^<]*)<.*?'
        r'data-stat="height"[^>]*>([^<]*)<',
        re.S,
    )
    for letter in string.ascii_lowercase:
        txt = fetch_bbref_cached(sess, f"https://www.basketball-reference.com/players/{letter}/", f"players_{letter}.html", last_fetch)
        if not txt:
            continue
        cnt = 0
        for bref_id, href, name_raw, ymin, ymax, pos, ht_raw in row_re.findall(txt):
            bref_id = bref_id.strip().lower()
            name = html_lib.unescape(name_raw).strip()
            h_obj = parse_height_str(ht_raw)
            wd = wd_map.get(bref_id, {})
            players[bref_id] = {
                "bref_id": bref_id,
                "name": name,
                "year_min": int(ymin),
                "year_max": int(ymax),
                "pos": pos.strip(),
                "height": h_obj,
                "bbref_url": f"https://www.basketball-reference.com{href}",
                "qid": wd.get("qid"),
                "nba_id": wd.get("nba_id"),
                "wiki_title": wd.get("wiki_title") or name,
                "commons_category": wd.get("commons_category"),
                "primary_image": wd.get("primary_image"),
            }
            cnt += 1
        if letter in ("e", "j", "o", "t", "z"):
            print(f"  Index letter '{letter}': cumulative players={len(players)} [{time.time()-t0:.0f}s]")

    print(f"  Total players indexed from BBRef: {len(players)} ({sum(1 for p in players.values() if p['height'])} with official height)")

    # 3. All 81 season totals pages (BAA 1947-1949 + NBA 1950-2027)!
    print("[BBRef] Fetching all 81 NBA/BAA season totals rosters (1946-47 .. 2026-27)...")
    seasons_out: dict[str, dict] = {}
    tot_ps = 0

    # Parse every row inside totals_stats table
    tr_re = re.compile(r'<tr[^>]*>.*?</tr>', re.S)
    stat_re = re.compile(r'data-stat="([^"]+)"[^>]*>(.*?)</t[dh]>', re.S)
    bref_re = re.compile(r'data-append-csv="([^"]+)"')
    tag_re = re.compile(r'<[^>]+>')

    for end_year in range(1947, 2028):
        start_year = end_year - 1
        slbl = f"{start_year}-{str(end_year)[-2:]}"
        league = "BAA" if end_year <= 1949 else "NBA"
        url = f"https://www.basketball-reference.com/leagues/{league}_{end_year}_totals.html"
        txt = fetch_bbref_cached(sess, url, f"{league}_{end_year}_totals.html", last_fetch)

        # Restrict to totals_stats table body if present
        tbl_idx = txt.find('id="totals_stats"')
        tbl_html = txt[tbl_idx:] if tbl_idx > 0 else txt
        end_tbl = tbl_html.find("</table>")
        if end_tbl > 0:
            tbl_html = tbl_html[:end_tbl]

        by_player: dict[str, dict] = {}
        for tr in tr_re.findall(tbl_html):
            mb = bref_re.search(tr)
            if not mb:
                continue
            bref_id = mb.group(1).strip().lower()
            cells = {}
            for k, v in stat_re.findall(tr):
                cells[k] = html_lib.unescape(tag_re.sub("", v)).strip()
            pname = cells.get("name_display") or cells.get("player") or ""
            pname = pname.rstrip("*").strip()
            team_abbr = (cells.get("team_name_abbr") or cells.get("team_id") or "").strip().upper()
            pos = (cells.get("pos") or "").strip()
            try:
                games = int(cells.get("games") or cells.get("g") or 0)
            except Exception:
                games = 0
            try:
                mp = int(cells.get("mp") or 0)
            except Exception:
                mp = 0
            try:
                pts = int(cells.get("pts") or 0)
            except Exception:
                pts = 0
            try:
                age = int(cells.get("age") or 0)
            except Exception:
                age = 0

            is_multi = bool(re.match(r"^\d+TM$|^TOT$", team_abbr))
            rec = by_player.get(bref_id)
            if rec is None:
                pmeta = players.get(bref_id)
                if pmeta is None:
                    # Edge case: brand-new 2026-27 rookie not yet in letter index? Create stub
                    wd = wd_map.get(bref_id, {})
                    pmeta = {
                        "bref_id": bref_id,
                        "name": pname,
                        "year_min": end_year,
                        "year_max": end_year,
                        "pos": pos,
                        "height": None,
                        "qid": wd.get("qid"),
                        "nba_id": wd.get("nba_id"),
                        "wiki_title": wd.get("wiki_title") or pname,
                        "commons_category": wd.get("commons_category"),
                        "primary_image": wd.get("primary_image"),
                    }
                    players[bref_id] = pmeta
                rec = {
                    "bref_id": bref_id,
                    "name": pmeta["name"] or pname,
                    "pos": pos or pmeta.get("pos", ""),
                    "age": age,
                    "games": games,
                    "mp": mp,
                    "pts": pts,
                    "teams": [] if is_multi else ([team_abbr] if team_abbr else []),
                    "primary_team_abbr": "" if is_multi else team_abbr,
                    "primary_team_mp": -1 if is_multi else mp,
                }
                by_player[bref_id] = rec
            else:
                if is_multi:
                    # TOT / 2TM row has the season total games/mp/pts!
                    rec["games"] = max(rec["games"], games)
                    rec["mp"] = max(rec["mp"], mp)
                    rec["pts"] = max(rec["pts"], pts)
                    if pos and not rec["pos"]:
                        rec["pos"] = pos
                else:
                    if team_abbr and team_abbr not in rec["teams"]:
                        rec["teams"].append(team_abbr)
                    if mp > rec["primary_team_mp"]:
                        rec["primary_team_abbr"] = team_abbr
                        rec["primary_team_mp"] = mp
                    rec["games"] = max(rec["games"], games)
                    rec["mp"] = max(rec["mp"], mp)
                    rec["pts"] = max(rec["pts"], pts)

        # Build clean ordered season roster (sorted by minutes played descending, then points, then games)
        roster_list = []
        for bref_id, rec in by_player.items():
            pmeta = players[bref_id]
            h_obj = pmeta.get("height")
            abbr = rec["primary_team_abbr"] or (rec["teams"][0] if rec["teams"] else "")
            roster_list.append({
                "bref_id": bref_id,
                "name": rec["name"],
                "pos": rec["pos"].split("-")[0] if rec["pos"] else "",
                "pos_full": rec["pos"],
                "age": rec["age"],
                "team_abbr": abbr,
                "team": TEAM_MAP.get(abbr, abbr),
                "teams": rec["teams"],
                "games": rec["games"],
                "mp": rec["mp"],
                "pts": rec["pts"],
                "height_in": h_obj["height_in"] if h_obj else None,
                "height_cm": h_obj["height_cm"] if h_obj else None,
                "height_display": h_obj["display"] if h_obj else None,
                "wiki_title": pmeta.get("wiki_title") or rec["name"],
                "commons_category": pmeta.get("commons_category"),
            })
        roster_list.sort(key=lambda x: (-x["mp"], -x["pts"], -x["games"], x["name"]))
        with_h = sum(1 for x in roster_list if x["height_in"] is not None)
        with_cat = sum(1 for x in roster_list if x["commons_category"])
        seasons_out[slbl] = {
            "season": slbl,
            "start_year": start_year,
            "end_year": end_year,
            "league": league,
            "total_players": len(roster_list),
            "with_height": with_h,
            "with_commons_cat": with_cat,
            "players": roster_list,
        }
        tot_ps += len(roster_list)
        if end_year % 10 == 0 or end_year in (1947, 2026, 2027):
            print(f"  Season {slbl}: {len(roster_list):3d} players (height={with_h:3d}, commons_cat={with_cat:3d}) | cum_ps={tot_ps} [{time.time()-t0:.0f}s]")

    # Fill any missing heights from our existing players_heights.json (e.g. 2026-27 rookies!)
    old_ph_path = DATA_DIR / "players_heights.json"
    if old_ph_path.exists():
        old_ph = json.loads(old_ph_path.read_text())
        filled = 0
        for p in players.values():
            if not p.get("height"):
                oe = old_ph.get(p["wiki_title"]) or old_ph.get(p["name"])
                if oe and oe.get("height"):
                    p["height"] = oe["height"]
                    filled += 1
        if filled:
            print(f"  Backfilled {filled} missing heights from existing players_heights.json")
            for sdata in seasons_out.values():
                for rec in sdata["players"]:
                    if rec["height_in"] is None and players[rec["bref_id"]].get("height"):
                        h_obj = players[rec["bref_id"]]["height"]
                        rec["height_in"] = h_obj["height_in"]
                        rec["height_cm"] = h_obj["height_cm"]
                        rec["height_display"] = h_obj["display"]
                sdata["with_height"] = sum(1 for x in sdata["players"] if x["height_in"] is not None)

    out_payload = {
        "total_seasons": len(seasons_out),
        "total_unique_players": len(players),
        "total_player_seasons": tot_ps,
        "total_player_seasons_with_height": sum(s["with_height"] for s in seasons_out.values()),
        "total_player_seasons_with_commons_cat": sum(s["with_commons_cat"] for s in seasons_out.values()),
        "players": players,
        "seasons": seasons_out,
    }
    OUT_CENSUS_PATH.write_text(json.dumps(out_payload, indent=2))
    print(f"\nCENSUS DONE in {(time.time()-t0)/60:.1f} min -> {OUT_CENSUS_PATH}")
    print(f"  81 seasons | {len(players)} unique players | {tot_ps} player-seasons")
    print(f"  With official height: {out_payload['total_player_seasons_with_height']}/{tot_ps} ({100*out_payload['total_player_seasons_with_height']/max(1,tot_ps):.1f}%)")
    print(f"  With Wikimedia Commons category: {out_payload['total_player_seasons_with_commons_cat']}/{tot_ps} ({100*out_payload['total_player_seasons_with_commons_cat']/max(1,tot_ps):.1f}%)")


if __name__ == "__main__":
    main()
