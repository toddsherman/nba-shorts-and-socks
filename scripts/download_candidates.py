"""
Stage 3C: Download top diverse candidate images for every NBA season (1946-47..2026-27),
ensuring:
  - No duplicate URL or identical image content across different seasons
  - Clean RGB JPEG normalized to max 1100px long side (fast CV & crisp UI display)
  - Rejects broken/corrupt/tiny/HTML-error responses cleanly

Outputs:
  data/images/<season>/<slug>.jpg
  data/download_queue.json  (ordered candidates per season with local_path populated)
"""
import hashlib
import io
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

DATA_DIR = Path("data")
IMG_DIR = DATA_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)
CANDS_PATH = DATA_DIR / "photo_candidates.json"
QUEUE_PATH = DATA_DIR / "download_queue.json"

HEADERS_WIKI = {
    "User-Agent": "NBAShortsHistoryProject/1.0 (https://github.com/local/nba-shorts; academic research)"
}
HEADERS_WEB = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40]


def download_one(cand: dict, out_path: Path) -> tuple[bool, int, int, str]:
    """Download image, validate via PIL, resize if >1100px, save as clean JPEG, return (ok, w, h, dhash)."""
    if out_path.exists() and out_path.stat().st_size > 4000:
        try:
            im = Image.open(out_path).convert("RGB")
            w, h = im.size
            # Simple 8x8 perceptual hash to prevent cross-season duplicate photos
            small = im.resize((9, 8), Image.Resampling.BILINEAR).convert("L")
            px = list(small.getdata())
            bits = "".join("1" if px[r * 9 + c] > px[r * 9 + c + 1] else "0" for r in range(8) for c in range(8))
            dhash = f"{int(bits, 2):016x}"
            return True, w, h, dhash
        except Exception:
            pass

    urls_to_try = []
    if cand.get("thumburl"):
        urls_to_try.append(cand["thumburl"])
    if cand.get("url") and cand["url"] != cand.get("thumburl"):
        urls_to_try.append(cand["url"])

    for url in urls_to_try:
        headers = HEADERS_WIKI if "wikimedia.org" in url else HEADERS_WEB
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=18) as resp:
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if "text/html" in ctype:
                        break
                    raw = resp.read(15_000_000)
                im = Image.open(io.BytesIO(raw))
                # Reject animated GIFs or tiny thumbnails
                if im.width < 220 or im.height < 260:
                    break
                im = im.convert("RGB")
                # Resize smoothly to max 1100px long side
                max_side = max(im.width, im.height)
                if max_side > 1100:
                    scale = 1100.0 / max_side
                    im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.Resampling.LANCZOS)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                im.save(out_path, format="JPEG", quality=90)
                small = im.resize((9, 8), Image.Resampling.BILINEAR).convert("L")
                px = list(small.getdata())
                bits = "".join("1" if px[r * 9 + c] > px[r * 9 + c + 1] else "0" for r in range(8) for c in range(8))
                dhash = f"{int(bits, 2):016x}"
                return True, im.width, im.height, dhash
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception:
                time.sleep(0.5)
    return False, 0, 0, ""


def main(max_per_season: int = 12, max_per_player: int = 2):
    cands_by_season = json.loads(CANDS_PATH.read_text())

    # First pass: select up to max_per_season diverse candidates per season without reusing the same URL across seasons!
    selected_tasks = []
    used_urls_global = set()
    used_files_global = set()

    # Order seasons so seasons with fewer total candidates get first pick of shared calendar-year files!
    seasons_by_scarcity = sorted(cands_by_season.keys(), key=lambda s: len(cands_by_season[s]))

    picked_by_season: dict[str, list[dict]] = {}
    for slbl in seasons_by_scarcity:
        pool = cands_by_season[slbl]
        picked = []
        per_player = {}
        for c in pool:
            u = c.get("url", "")
            ft = c.get("file_title", "")
            if u in used_urls_global:
                continue
            if ft.startswith("File:") and ft in used_files_global:
                continue
            p_cnt = per_player.get(c["wiki_title"], 0)
            if p_cnt >= max_per_player:
                continue
            per_player[c["wiki_title"]] = p_cnt + 1
            used_urls_global.add(u)
            if ft.startswith("File:"):
                used_files_global.add(ft)
            uid = hashlib.sha1(f"{slbl}|{c['wiki_title']}|{u}".encode()).hexdigest()[:10]
            out_path = IMG_DIR / slbl / f"{slugify(c['player_name'])}_{uid}.jpg"
            item = {**c, "local_path": str(out_path)}
            picked.append(item)
            if len(picked) >= max_per_season:
                break
        picked_by_season[slbl] = picked
        selected_tasks.extend(picked)

    print(f"Downloading {len(selected_tasks)} unique candidate images across {len(picked_by_season)} seasons...")

    ok_count = 0
    fail_count = 0

    def worker(item):
        ok, w, h, dhash = download_one(item, Path(item["local_path"]))
        return item, ok, w, h, dhash

    results_map = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(worker, it) for it in selected_tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            item, ok, w, h, dhash = fut.result()
            if ok:
                ok_count += 1
                item["dl_width"] = w
                item["dl_height"] = h
                item["dhash"] = dhash
                results_map[item["local_path"]] = item
            else:
                fail_count += 1
            if idx % 100 == 0 or idx == len(selected_tasks):
                print(f"  Progress: {idx}/{len(selected_tasks)} (ok={ok_count}, fail={fail_count})")

    # Build final ordered queue across all 81 seasons, deduplicating exact perceptual hashes globally
    final_queue = []
    seen_dhashes = set()
    thin_dl = []
    for slbl in sorted(picked_by_season.keys()):
        season_ok = []
        for it in picked_by_season[slbl]:
            res = results_map.get(it["local_path"])
            if not res:
                continue
            dh = res["dhash"]
            if dh in seen_dhashes:
                continue
            seen_dhashes.add(dh)
            season_ok.append(res)
            final_queue.append(res)
        if len(season_ok) < 5:
            thin_dl.append((slbl, len(season_ok)))

    QUEUE_PATH.write_text(json.dumps(final_queue, indent=2))
    print(f"\nDONE! Downloaded & verified {len(final_queue)} unique images across 81 seasons.")
    print(f"Seasons with < 5 downloaded images: {len(thin_dl)} -> {thin_dl}")


if __name__ == "__main__":
    main()
