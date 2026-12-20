"""
Fast Fresh-Only Top-Up to 20/season:
Skips stale/broken URLs in photo_candidates_v2.json, queries ONLY fresh high-yield
sources (Flickr for 2002-2027; fresh game/action/vintage-card DDGS queries for 1946-2001),
and downloads with a strict 4s timeout across 32 threads so it completes in ~3 min!
"""
import hashlib
import io
import json
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from ddgs import DDGS
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from download_candidates import IMG_DIR, slugify
from fill_photo_gaps import BAD_TITLE_WORDS, domain_bonus, flickr_search, is_clean_url


def compute_dhash(im: Image.Image) -> str:
    small = im.resize((9, 8), Image.Resampling.BILINEAR).convert("L")
    px = list(small.getdata())
    bits = "".join("1" if px[r * 9 + c] > px[r * 9 + c + 1] else "0" for r in range(8) for c in range(8))
    return f"{int(bits, 2):016x}"

DATA_DIR = Path("data")
RESULTS_V2_PATH = DATA_DIR / "season_results_v2.json"
ROSTER_V2_PATH = DATA_DIR / "seasons_roster_expanded.json"
QUEUE_V2_PATH = DATA_DIR / "download_queue_v2.json"
TOPUP_QUEUE_PATH = DATA_DIR / "topup20_queue.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}


def download_fast(url: str, dest: Path) -> tuple[bool, int, int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(url, headers=HEADERS, timeout=(3, 4), stream=False)
        if r.status_code != 200 or len(r.content) < 6000 or len(r.content) > 12_000_000:
            return False, 0, 0, ""
        im = Image.open(io.BytesIO(r.content))
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        elif im.mode == "L":
            im = im.convert("RGB")
        w, h = im.size
        if w < 220 or h < 280:
            return False, 0, 0, ""
        if max(w, h) > 1100:
            scale = 1100.0 / max(w, h)
            im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
            w, h = im.size
        dh = compute_dhash(im)
        im.save(dest, "JPEG", quality=88)
        return True, w, h, dh
    except Exception:
        return False, 0, 0, ""


def main(target: int = 20):
    t0 = time.time()
    sr = json.loads(RESULTS_V2_PATH.read_text())
    roster = json.loads(ROSTER_V2_PATH.read_text())
    existing_queue = json.loads(QUEUE_V2_PATH.read_text())
    ph = json.loads((DATA_DIR / "players_heights.json").read_text())

    used_urls = {it["url"] for it in existing_queue}
    used_dhashes = {it.get("dhash", "") for it in existing_queue if it.get("dhash")}
    url_lock = threading.Lock()

    thin = [(s, len(sr.get(s, []))) for s in sorted(roster.keys()) if len(sr.get(s, [])) < target]
    print(f"[Fast Fresh Top-Up] {len(thin)}/81 seasons below {target} (missing {sum(target-n for _,n in thin)} total)...")
    if not thin:
        return

    def plan_season(tup):
        slbl, have_n = tup
        need = target - have_n
        plan_cnt = max(14, min(65, int(need * 5.5)))

        sinfo = roster[slbl]
        y1, y2 = sinfo["start_year"], sinfo["end_year"]
        have_by_p = {}
        for r in sr.get(slbl, []):
            have_by_p[r["wiki_title"]] = have_by_p.get(r["wiki_title"], 0) + 1

        p_ordered = sorted(sinfo["candidates"], key=lambda p: (have_by_p.get(p["wiki_title"], 0), -p["priority"]))
        ddgs = DDGS()
        season_new = []
        max_add_per_p = 8 if y1 <= 1958 else 5

        for p in p_ordered:
            if len(season_new) >= plan_cnt:
                break
            pname = p["name"]
            wt = p["wiki_title"]
            team = p.get("team", "")
            team_short = team.split()[-1] if team else ""

            # Ensure height matches pinned players_heights.json
            pe = ph.get(wt)
            h_in = pe["height"]["height_in"] if (pe and pe.get("height")) else p["height_in"]
            h_cm = pe["height"]["height_cm"] if (pe and pe.get("height")) else p["height_cm"]
            h_disp = pe["height"]["display"] if (pe and pe.get("height")) else p["height_display"]

            hits = []
            # Flickr is blazing fast and very high quality for 2002-2027!
            if y1 >= 2002:
                fqs = [f"{pname} {y2 if y1 < 2026 else 2026} NBA", f"{pname} {team_short} {y1}"]
                for fq in fqs:
                    for fr in flickr_search(fq, max_results=16):
                        txt = f"{fr['title']} {fr['description']}".lower()
                        if any(bw in txt for bw in BAD_TITLE_WORDS):
                            continue
                        if fr["height"] < 300 or fr["width"] < 220 or fr["height"] < fr["width"] * 0.65:
                            continue
                        fr["date_confidence"] = "calendar_year" if (str(y1) in txt or str(y2) in txt) else "search_season"
                        fr["date_source"] = f"flickr_top20:{fq}"
                        hits.append(fr)
                    time.sleep(0.08)

            # Fresh DDGS queries tailored to era (Round 2 diverse action terms)
            yr_tok = str(y2) if y1 < 2026 else "2026"
            if y1 <= 1956:
                queries = [
                    f'"{pname}" NBA player photo',
                    f'"{pname}" basketball jump shot OR dribble',
                    f'"{pname}" {team_short} basketball player',
                ]
            elif y1 <= 1982:
                queries = [
                    f'"{pname}" NBA game {yr_tok}',
                    f'"{pname}" {team_short} basketball action shot',
                    f'"{pname}" vintage NBA photo',
                ]
            elif y1 <= 2001:
                queries = [
                    f'"{pname}" {y1} NBA game action',
                    f'"{pname}" {team_short} {yr_tok} dribble OR dunk OR shot',
                ]
            else:
                queries = [
                    f'"{pname}" {yr_tok} NBA game dunk OR dribble',
                    f'"{pname}" {team_short} {y2 if y1 < 2026 else 2026} full body',
                ]

            for q in queries:
                if len(hits) >= 10:
                    break
                try:
                    raw = list(ddgs.images(q, max_results=12))
                except Exception:
                    time.sleep(1.0)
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
                        "date_confidence": "calendar_year" if (str(y1) in t or str(y2) in t) else "search_season",
                        "date_source": f"top20:{q}",
                    })
                time.sleep(0.18)

            hits.sort(key=lambda x: -(domain_bonus(x["url"]) + (20 if x["source"] == "flickr" else 0) + (14 if x["height"] > x["width"] * 1.1 else 0)))
            added_p = 0
            for h in hits:
                with url_lock:
                    if h["url"] in used_urls:
                        continue
                    used_urls.add(h["url"])
                uid = hashlib.sha1(f"top20|{slbl}|{wt}|{h['url']}".encode()).hexdigest()[:10]
                season_new.append({
                    "season": slbl,
                    "start_year": y1,
                    "player_name": pname,
                    "wiki_title": wt,
                    "team": team,
                    "honors": p.get("honors", []),
                    "height_in": h_in,
                    "height_cm": h_cm,
                    "height_display": h_disp,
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
                    "local_path": str(IMG_DIR / slbl / f"{slugify(pname)}_t20_{uid}.jpg"),
                })
                added_p += 1
                if added_p >= max_add_per_p or len(season_new) >= plan_cnt:
                    break
        return slbl, have_n, season_new

    to_download = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(plan_season, tup) for tup in thin]
        for idx, fut in enumerate(as_completed(futs), 1):
            slbl, have_n, snew = fut.result()
            to_download.extend(snew)
            if idx % 10 == 0 or idx == len(thin):
                print(f"  Search [{idx:2d}/{len(thin)}] {slbl} (have {have_n:2d}) -> queued={len(to_download)} [{time.time()-t0:.0f}s]")

    print(f"\nDownloading {len(to_download)} fresh URLs (32 threads, 4s timeout)...")
    t1 = time.time()
    ok_items = []
    with ThreadPoolExecutor(max_workers=32) as ex:
        futs = {ex.submit(download_fast, it["url"], Path(it["local_path"])): it for it in to_download}
        for idx, fut in enumerate(as_completed(futs), 1):
            it = futs[fut]
            ok, w, h, dh = fut.result()
            if ok and dh and dh not in used_dhashes:
                used_dhashes.add(dh)
                it["dl_width"] = w
                it["dl_height"] = h
                it["dhash"] = dh
                ok_items.append(it)
            if idx % 250 == 0 or idx == len(to_download):
                print(f"  DL [{idx}/{len(to_download)}] ok={len(ok_items)} [{time.time()-t1:.0f}s]")

    combined = existing_queue + ok_items
    QUEUE_V2_PATH.write_text(json.dumps(combined, indent=2))
    TOPUP_QUEUE_PATH.write_text(json.dumps(ok_items, indent=2))
    print(f"DONE in {(time.time()-t0)/60:.1f} min! Downloaded {len(ok_items)} fresh images -> {TOPUP_QUEUE_PATH}")


if __name__ == "__main__":
    main()
