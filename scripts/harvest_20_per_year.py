"""
Stage 3 (20-per-year Expansion):
Harvest & download ~42-50 unique, full-body-favored candidate photos for EVERY SINGLE
NBA season (1946-47 through 2026-27) -> ~3,600+ local images so that after strict
3D-Pose + SAM3 + Qwen4 QA filtering, every season achieves >= 20 verified measurements!

Strategy:
  1) Mine ALL Wikimedia Commons category files for all 815 expanded roster players
     (reusing cached categories & imageinfo for the original 307 players, querying the ~508 new players).
  2) Supplement EVERY season below 55 candidates using Flickr (2002-2027) and clean
     editorial DDGS image search (prioritizing distinct players first, up to 3 distinct
     photos per player per season).
  3) Download ~45-52 unique candidates per season with 20 concurrent threads, deduplicating
     globally by URL and 64-bit perceptual dhash so no photo ever repeats across seasons.

Outputs:
  data/photo_candidates_v2.json
  data/download_queue_v2.json
"""
import hashlib
import json
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ddgs import DDGS

sys.path.insert(0, str(Path(__file__).parent))
from discover_photos import (
    CACHE_DIR,
    DATA_DIR,
    SOFT_PENALTY_TERMS,
    extract_date_candidates,
    fetch_commons_category_files,
    fetch_commons_file_metadata,
    is_excluded_filename,
    strip_html,
)
from download_candidates import IMG_DIR, download_one, slugify
from fill_photo_gaps import BAD_TITLE_WORDS, domain_bonus, flickr_search, is_clean_url

ROSTER_V2_PATH = DATA_DIR / "seasons_roster_expanded.json"
PLAYERS_PATH = DATA_DIR / "players_heights.json"
CANDS_V2_PATH = DATA_DIR / "photo_candidates_v2.json"
QUEUE_V2_PATH = DATA_DIR / "download_queue_v2.json"
OLD_QUEUE_PATH = DATA_DIR / "download_queue.json"
WEB_SEARCH_V2_CACHE = CACHE_DIR / "web_search_v2.json"


def harvest_commons_expanded(roster: dict, players_db: dict) -> dict[str, list[dict]]:
    """Query Commons categories for all 815 expanded players (reusing existing cache!)."""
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
    commons_cat_cache = CACHE_DIR / "player_commons_files.json"
    player_commons_files = json.loads(commons_cat_cache.read_text()) if commons_cat_cache.exists() else {}

    missing = [p for p in unique_players if p not in player_commons_files]
    print(f"[Commons] Total unique expanded players={len(unique_players)}, cached={len(unique_players)-len(missing)}, querying={len(missing)}")

    if missing:
        def q_one(wt):
            cat = players_db.get(wt, {}).get("commons_category") or wt
            files = fetch_commons_category_files(cat, max_files=60)
            if not files and "(" in wt:
                clean = re.sub(r"\s*\([^)]+\)", "", wt).strip()
                files = fetch_commons_category_files(clean, max_files=60)
            return wt, files

        done = 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(q_one, wt) for wt in missing]
            for f in as_completed(futs):
                wt, files = f.result()
                player_commons_files[wt] = files
                done += 1
                if done % 60 == 0 or done == len(missing):
                    print(f"  Commons categories: {done}/{len(missing)}")
                    commons_cat_cache.write_text(json.dumps(player_commons_files))

    # Collect filtered image filenames across all 815 players
    enwiki_cache = CACHE_DIR / "player_enwiki_images.json"
    player_wiki_imgs = json.loads(enwiki_cache.read_text()) if enwiki_cache.exists() else {}

    player_files_clean = {}
    all_files = set()
    for wt in unique_players:
        combined = list(dict.fromkeys(player_wiki_imgs.get(wt, []) + player_commons_files.get(wt, [])))
        kept = [f for f in combined if not is_excluded_filename(f)]
        player_files_clean[wt] = kept
        all_files.update(kept)

    meta_cache = CACHE_DIR / "commons_file_metadata.json"
    meta_db = json.loads(meta_cache.read_text()) if meta_cache.exists() else {}
    missing_meta = [f for f in sorted(all_files) if f not in meta_db]
    print(f"[Commons] Total filtered files={len(all_files)}, cached metadata={len(all_files)-len(missing_meta)}, fetching={len(missing_meta)}")
    if missing_meta:
        # Fetch in chunks of 1000 and checkpoint
        for i in range(0, len(missing_meta), 1000):
            chunk = missing_meta[i:i + 1000]
            fetched = fetch_commons_file_metadata(chunk)
            meta_db.update(fetched)
            meta_cache.write_text(json.dumps(meta_db))

    # Match files to (season, player)
    season_cands: dict[str, list[dict]] = {s: [] for s in roster.keys()}
    for wt, entries in player_seasons.items():
        entry_by_season = {e["season"]: e for e in entries}
        player_years = sorted(e["start_year"] for e in entries)
        max_py = player_years[-1]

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
            if any(t in text_all for t in [
                "fiba", "olympic", "team usa", "usa basketball", "world cup", "eurobasket",
                "national team", "white house", "press conference", "headshot", "mugshot",
                "basketball hall of fame", "statue", "parade", "celebrity", "ncaa", "college basketball",
                "asvel", "metropolitans", "real madrid", "euroleague", "summer league", "draft combine",
                "coach of the", "as coach", "head coach",
            ]):
                continue

            dated = extract_date_candidates(fname, ext, cats)
            matched = []
            for slbl, conf, dsrc in dated:
                if slbl in entry_by_season:
                    matched.append((slbl, conf, dsrc))
            if not matched and dated:
                for slbl, conf, dsrc in dated:
                    sy = int(slbl[:4])
                    for delta in (-1, 1):
                        adj = f"{sy+delta}-{str(sy+delta+1)[-2:]}"
                        if adj in entry_by_season:
                            matched.append((adj, "adjacent_season", dsrc))
                            break
            if not matched and max_py <= 1982:
                best_e = max(entries, key=lambda x: x["priority"])
                matched.append((best_e["season"], "undated_career", "undated"))
            if not matched:
                continue

            aspect = h / max(w, 1)
            score = (26 if 1.1 <= aspect <= 2.3 else (12 if 0.75 <= aspect < 1.1 else 4)) + (14 if min(w, h) >= 550 else 7)
            artist = strip_html(ext.get("Artist", {}).get("value", ""))
            credit = strip_html(ext.get("Credit", {}).get("value", ""))
            lic = strip_html(ext.get("LicenseShortName", {}).get("value", ""))
            if any(p in f"{artist} {credit} {fname}".lower() for p in ["lipofsky", "erik drost", "all-pro reels", "keith allison", "jamie smed", "wally gobetz"]):
                score += 18
            if any(p in fname.lower() for p in SOFT_PENALTY_TERMS):
                score -= 10
            if "cropped" in fname.lower():
                score -= 15

            for slbl, conf, dsrc in matched:
                e = entry_by_season[slbl]
                conf_b = {"explicit_season": 30, "exact_date": 28, "calendar_year": 16, "offseason_year": 10, "adjacent_season": 4, "undated_career": -8}.get(conf, 0)
                season_cands[slbl].append({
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
                    "rank_score": round(score + conf_b + e["priority"] * 0.12, 2),
                })

    return season_cands


def main():
    roster = json.loads(ROSTER_V2_PATH.read_text())
    players_db = json.loads(PLAYERS_PATH.read_text())

    # 1. Start from fresh expanded Wikimedia Commons harvest
    season_cands = harvest_commons_expanded(roster, players_db)

    # Also merge all already-downloaded items from Round 1 (preserving all 301 verified photos + already-audited cache!)
    old_queue = json.loads(OLD_QUEUE_PATH.read_text()) if OLD_QUEUE_PATH.exists() else []
    old_by_url = {}
    for it in old_queue:
        old_by_url[it["url"]] = it
        slbl = it["season"]
        if slbl in season_cands:
            if not any(c["url"] == it["url"] for c in season_cands[slbl]):
                season_cands[slbl].append({**it, "rank_score": it.get("rank_score", 60.0) + 12.0})

    # 2. For EVERY season with fewer than 55 candidates (or < 22 unique players), run targeted Flickr + DDGS search!
    web_cache = json.loads(WEB_SEARCH_V2_CACHE.read_text()) if WEB_SEARCH_V2_CACHE.exists() else {}
    target_pool = 58
    seasons_to_web = []
    for slbl in sorted(roster.keys()):
        sc = season_cands[slbl]
        uniq_p = len({c["wiki_title"] for c in sc})
        if len(sc) < target_pool or uniq_p < 20:
            seasons_to_web.append((slbl, len(sc), uniq_p))

    print(f"\n[Web/Flickr Fill] {len(seasons_to_web)}/81 seasons need extra candidates to reach ~{target_pool}/season pool")
    ddgs = DDGS()

    for s_idx, (slbl, cur_n, cur_up) in enumerate(seasons_to_web, 1):
        sinfo = roster[slbl]
        y1, y2 = sinfo["start_year"], sinfo["end_year"]
        existing_urls = {c["url"] for c in season_cands[slbl]}
        per_p_cnt = {}
        for c in season_cands[slbl]:
            per_p_cnt[c["wiki_title"]] = per_p_cnt.get(c["wiki_title"], 0) + 1

        # Prioritize players with fewest photos in this season (gets us maximum distinct players!)
        cands_ordered = sorted(sinfo["candidates"], key=lambda p: (per_p_cnt.get(p["wiki_title"], 0) >= 2, per_p_cnt.get(p["wiki_title"], 0), -p["priority"]))

        added = 0
        for p in cands_ordered:
            if len(season_cands[slbl]) >= target_pool and len(per_p_cnt) >= 22:
                break
            wt = p["wiki_title"]
            if per_p_cnt.get(wt, 0) >= 4:
                continue
            pname = p["name"]
            team = p.get("team", "")
            team_short = team.split()[-1] if team else ""
            ckey = f"{slbl}|{wt}"

            if ckey in web_cache:
                hits = web_cache[ckey]
            else:
                hits = []
                # Flickr for 2003-2027 (fast, clean, watermark-free!)
                if y1 >= 2003:
                    fq = f"{pname} {y2 if y1 < 2026 else 2026} {team_short}".strip()
                    for fr in flickr_search(fq, max_results=8):
                        txt = f"{fr['title']} {fr['description']}".lower()
                        if any(bw in txt for bw in BAD_TITLE_WORDS):
                            continue
                        if fr["height"] >= fr["width"] * 0.80 and fr["height"] >= 340:
                            fr["date_confidence"] = "calendar_year" if (str(y1) in txt or str(y2) in txt) else "search_season"
                            fr["date_source"] = f"flickr_v2:{fq}"
                            hits.append(fr)
                    time.sleep(0.18)

                # DDGS editorial action photo search
                if len(hits) < 4:
                    yr_tok = f"{y1}-{str(y2)[-2:]}" if (1985 <= y1 <= 2025) else (str(y2) if y1 < 2026 else "2026")
                    q = f'"{pname}" {yr_tok} {team_short} NBA basketball'.strip()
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
                        if w < 240 or h < 320 or h < w * 0.72:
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
                            "date_confidence": "explicit_season" if yr_tok in t else ("calendar_year" if (str(y1) in t or str(y2) in t) else "search_season"),
                            "date_source": f"v2:{q}",
                        })
                    time.sleep(0.28)
                hits.sort(key=lambda x: -(domain_bonus(x["url"]) + (18 if x["source"] == "flickr" else 0) + (14 if x["height"] > x["width"] * 1.1 else 0)))
                web_cache[ckey] = hits[:5]

            p_added = 0
            for h in hits[:4]:
                if h["url"] in existing_urls:
                    continue
                existing_urls.add(h["url"])
                w, hh = h["width"], h["height"]
                aspect = hh / max(w, 1)
                sc_val = (24 if 1.1 <= aspect <= 2.3 else 12) + (14 if min(w, hh) >= 500 else 7) + domain_bonus(h["url"]) + (18 if h["source"] == "flickr" else 0)
                conf_b = {"explicit_season": 22, "exact_date": 24, "calendar_year": 14, "search_season": 8}.get(h["date_confidence"], 5)
                season_cands[slbl].append({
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
                    "width": w,
                    "height": hh,
                    "date_confidence": h["date_confidence"],
                    "date_source": h["date_source"],
                    "artist": h["artist"][:120],
                    "license": h["license"][:60],
                    "description": h["description"][:240],
                    "rank_score": round(sc_val + conf_b + p["priority"] * 0.10, 2),
                })
                per_p_cnt[wt] = per_p_cnt.get(wt, 0) + 1
                added += 1
                p_added += 1
                if p_added >= 3:
                    break

        season_cands[slbl] = sorted(season_cands[slbl], key=lambda x: -x["rank_score"])
        if s_idx % 5 == 0 or s_idx == len(seasons_to_web):
            print(f"  [{s_idx:2d}/{len(seasons_to_web)}] {slbl}: +{added:2d} -> {len(season_cands[slbl]):3d} cands across {len(per_p_cnt):2d} players")
            WEB_SEARCH_V2_CACHE.write_text(json.dumps(web_cache))
            CANDS_V2_PATH.write_text(json.dumps(season_cands))

    WEB_SEARCH_V2_CACHE.write_text(json.dumps(web_cache))
    CANDS_V2_PATH.write_text(json.dumps(season_cands))

    # 3. Select up to 50 diverse unique-URL candidates per season (max 4 per player, prioritizing distinct players first!)
    used_urls = set()
    used_files = set()
    selected = []
    # Scarcest seasons pick first so shared calendar-year photos go where needed most
    seasons_by_scarcity = sorted(season_cands.keys(), key=lambda s: len(season_cands[s]))
    picked_by_season = {}

    for slbl in seasons_by_scarcity:
        pool = season_cands[slbl]
        # Round-robin by player so we ALWAYS pick 1-2 photos from every unique player BEFORE taking 3rd/4th photos!
        by_p = {}
        for c in pool:
            by_p.setdefault(c["wiki_title"], []).append(c)
        # Sort players by best photo rank_score
        p_order = sorted(by_p.keys(), key=lambda wt: -by_p[wt][0]["rank_score"])

        picked = []
        for round_idx in range(4):
            for wt in p_order:
                if len(picked) >= 52:
                    break
                plist = by_p[wt]
                if round_idx >= len(plist):
                    continue
                c = plist[round_idx]
                u = c["url"]
                ft = c.get("file_title", "")
                if u in used_urls:
                    continue
                if ft.startswith("File:") and ft in used_files:
                    continue
                used_urls.add(u)
                if ft.startswith("File:"):
                    used_files.add(ft)
                # Reuse existing local_path if already downloaded in Round 1!
                if u in old_by_url and old_by_url[u].get("local_path") and Path(old_by_url[u]["local_path"]).exists():
                    out_path = Path(old_by_url[u]["local_path"])
                else:
                    uid = hashlib.sha1(f"v2|{slbl}|{wt}|{u}".encode()).hexdigest()[:10]
                    out_path = IMG_DIR / slbl / f"{slugify(c['player_name'])}_v2_{uid}.jpg"
                picked.append({**c, "local_path": str(out_path)})
            if len(picked) >= 52:
                break
        picked_by_season[slbl] = picked
        selected.extend(picked)

    print(f"\n[Download] Downloading/verifying {len(selected)} candidate images across 81 seasons (20 threads)...")
    ok_map = {}
    ok_cnt = 0
    fail_cnt = 0

    def dl_worker(it):
        ok, w, h, dhash = download_one(it, Path(it["local_path"]))
        return it, ok, w, h, dhash

    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(dl_worker, it) for it in selected]
        for idx, fut in enumerate(as_completed(futs), 1):
            it, ok, w, h, dhash = fut.result()
            if ok:
                ok_cnt += 1
                it["dl_width"] = w
                it["dl_height"] = h
                it["dhash"] = dhash
                ok_map[it["local_path"]] = it
            else:
                fail_cnt += 1
            if idx % 250 == 0 or idx == len(selected):
                print(f"  Download progress: {idx}/{len(selected)} (ok={ok_cnt}, fail={fail_cnt})")

    # Build final deduplicated queue (no duplicate perceptual hash across seasons!)
    final_queue = []
    seen_dh = set()
    thin_dl = []
    for slbl in sorted(picked_by_season.keys()):
        s_ok = []
        for it in picked_by_season[slbl]:
            res = ok_map.get(it["local_path"])
            if not res:
                continue
            if res["dhash"] in seen_dh:
                continue
            seen_dh.add(res["dhash"])
            s_ok.append(res)
            final_queue.append(res)
        if len(s_ok) < 28:
            thin_dl.append((slbl, len(s_ok)))

    QUEUE_V2_PATH.write_text(json.dumps(final_queue, indent=2))
    print(f"\nDONE! Ready queue {QUEUE_V2_PATH}: {len(final_queue)} unique local images across 81 seasons (avg={len(final_queue)/81:.1f}/season).")
    if thin_dl:
        print(f"Seasons with <28 downloaded candidates ({len(thin_dl)}): {thin_dl[:20]}")


if __name__ == "__main__":
    main()
