"""
Stage 5: Package verified NBA shorts CV measurements into the production dataset
for the interactive web app (`web/public/data/nba_shorts_dataset.json`), copy the
final accepted images to `web/public/images/`, and render visual QA contact sheets
for human/agent inspection across every decade.
"""
import datetime
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

DATA_DIR = Path("data")
RESULTS_PATH = DATA_DIR / "season_results.json"
WEB_PUBLIC = Path("web/public")
WEB_DATA_DIR = WEB_PUBLIC / "data"
WEB_IMG_DIR = WEB_PUBLIC / "images"
QA_DIR = DATA_DIR / "qa_sheets"

ERAS = [
    {
        "id": "satin_pioneers",
        "name": "Early BAA & Satin Era",
        "short_name": "1946–59 Pioneers",
        "start_year": 1946,
        "end_year": 1959,
        "color": "#60a5fa",
        "summary": "Short satin & belted trunks cut high above mid-thigh during the BAA founding and George Mikan / Bob Cousy era.",
    },
    {
        "id": "classic_short",
        "name": "Classic Short-Shorts Era",
        "short_name": "1960–79 Classic Short",
        "start_year": 1960,
        "end_year": 1979,
        "color": "#38bdf8",
        "summary": "Wilt, Russell, West, Kareem, and Dr. J defined two decades of tailored high-thigh cuts averaging ~12–14 inches.",
    },
    {
        "id": "showtime_transition",
        "name": "Showtime & MJ Transition",
        "short_name": "1980–89 Transition",
        "start_year": 1980,
        "end_year": 1989,
        "color": "#f59e0b",
        "summary": "Magic & Bird opened the decade in classic short shorts before Michael Jordan requested longer cuts in the late 1980s.",
    },
    {
        "id": "fab_five_shift",
        "name": "Elongation & Fab Five Ripple",
        "short_name": "1990–99 Elongation",
        "start_year": 1990,
        "end_year": 1999,
        "color": "#fb923c",
        "summary": "Inspired by MJ and Michigan's 1991 Fab Five, NBA hemlines dropped rapidly toward the kneecap throughout the 1990s.",
    },
    {
        "id": "peak_baggy",
        "name": "Peak Baggy Era",
        "short_name": "2000–13 Peak Baggy",
        "start_year": 2000,
        "end_year": 2013,
        "color": "#f43f5e",
        "summary": "Iverson, Kobe, Garnett, McGrady, and early LeBron pushed oversized hems to and below the knee (~21–23+ inches).",
    },
    {
        "id": "modern_athletic",
        "name": "Modern Athletic Revival",
        "short_name": "2014–26 Modern Cut",
        "start_year": 2014,
        "end_year": 2026,
        "color": "#34d399",
        "summary": "Tailored Nike cuts and a retro-athletic trend pulled hems back 1–3 inches above the knee across the Curry, Giannis, SGA & Wemby era.",
    },
]

MILESTONES = [
    {"year": 1946, "season": "1946-47", "label": "1946 BAA Inaugural", "detail": "First BAA/NBA season; satin high-thigh shorts"},
    {"year": 1988, "season": "1988-89", "label": "1988 MJ Longer Cut", "detail": "Michael Jordan adopts noticeably longer shorts to fit UNC practice shorts underneath"},
    {"year": 1992, "season": "1992-93", "label": "1992 Fab Five Ripple", "detail": "Michigan Fab Five trend accelerates knee-length cuts across the NBA"},
    {"year": 2005, "season": "2005-06", "label": "2005 Peak Baggy Era", "detail": "Hemlines reach their historical maximum at or below the knee"},
    {"year": 2017, "season": "2017-18", "label": "2017 Nike Tailored Cut", "detail": "Nike takes over NBA uniforms with slimmer, shorter athletic silhouettes"},
]


def era_for_year(y: int) -> str:
    for e in ERAS:
        if e["start_year"] <= y <= e["end_year"]:
            return e["id"]
    return ERAS[-1]["id"]


def clean_honors(honors: list[str]) -> list[str]:
    """Keep clean concise honors without duplicates (e.g. don't show both 1st and 3rd team)."""
    out = []
    has_all_nba = False
    for h in honors:
        if "MVP" in h or "Scoring" in h or "2026-27" in h:
            if h not in out:
                out.append(h)
        elif "All-NBA" in h and not has_all_nba:
            out.append(h)
            has_all_nba = True
    return out[:2]


def draw_annotated_thumbnail(img_path: Path, rec: dict, thumb_w: int = 300, thumb_h: int = 380) -> Image.Image:
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    ov = rec["measurement"]["overlay"]

    # Draw overlay on copy using OpenCV for crisp translucent polygon
    arr = np.array(im)
    poly = ov.get("shorts_polygon_1000") or []
    if len(poly) >= 3:
        pts = np.array([[int(x / 1000 * W), int(y / 1000 * H)] for x, y in poly], dtype=np.int32)
        overlay_arr = arr.copy()
        cv2.fillPoly(overlay_arr, [pts], (245, 158, 11))
        arr = cv2.addWeighted(overlay_arr, 0.32, arr, 0.68, 0)
        cv2.polylines(arr, [pts], True, (251, 191, 36), max(2, W // 220))

    # Waistband & hem lines
    sx1, _, sx2, _ = ov["shorts_box_1000"]
    x1 = max(0, int((sx1 - 30) / 1000 * W))
    x2 = min(W - 1, int((sx2 + 30) / 1000 * W))
    wy = int(ov["waist_y_1000"] / 1000 * H)
    hy = int(ov["hem_y_1000"] / 1000 * H)
    cv2.line(arr, (x1, wy), (x2, wy), (251, 191, 36), max(2, H // 240))
    cv2.line(arr, (x1, hy), (x2, hy), (251, 191, 36), max(2, H // 240))

    if ov.get("knee_y_1000") is not None:
        ky = int(ov["knee_y_1000"] / 1000 * H)
        cv2.line(arr, (x1, ky), (x2, ky), (244, 63, 94), max(2, H // 260))

    # Joints
    for jname, (jx, jy) in (ov.get("joints_1000") or {}).items():
        cv2.circle(arr, (int(jx / 1000 * W), int(jy / 1000 * H)), max(3, W // 140), (52, 211, 153), -1)

    ann = Image.fromarray(arr)
    ann.thumbnail((thumb_w, thumb_h - 46), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (thumb_w, thumb_h), (18, 23, 32))
    ox = (thumb_w - ann.width) // 2
    oy = (thumb_h - 46 - ann.height) // 2
    canvas.paste(ann, (ox, oy))

    draw = ImageDraw.Draw(canvas)
    m = rec["measurement"]
    line1 = f"{rec['season']} {rec['player_name'][:20]}"
    line2 = f"HT {rec['height_display']} -> {m['outseam_in']:.1f}\" ({m['confidence'][0].upper()})"
    draw.text((8, thumb_h - 40), line1, fill=(245, 240, 230))
    draw.text((8, thumb_h - 22), line2, fill=(251, 191, 36))
    return canvas


def main():
    raw_results = json.loads(RESULTS_PATH.read_text())
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if WEB_IMG_DIR.exists():
        shutil.rmtree(WEB_IMG_DIR)
    WEB_IMG_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    seasons_list = []
    all_obs_count = 0
    unique_players = set()
    high_med_count = 0

    for slbl in sorted(raw_results.keys()):
        records = raw_results[slbl]
        start_year = int(slbl[:4])
        end_year = start_year + 1

        # Keep up to 5 best verified players per season (prefer high/medium confidence first)
        conf_rank = {"high": 0, "medium": 1, "low": 2}
        records_sorted = sorted(
            records,
            key=lambda r: (conf_rank.get(r["measurement"]["confidence"], 2), -r["sam_scores"]["shorts"]),
        )[:5]

        players_out = []
        season_img_dir = WEB_IMG_DIR / slbl
        season_img_dir.mkdir(parents=True, exist_ok=True)

        for idx, r in enumerate(records_sorted):
            src = Path(r["local_path"])
            if not src.exists():
                continue
            dst_name = src.name
            dst = season_img_dir / dst_name
            shutil.copy2(src, dst)
            im = Image.open(dst)
            iw, ih = im.size
            m = r["measurement"]
            qv = r.get("qwen_verdict", {})
            sc = r.get("sam_scores", {})

            obs_id = f"{slbl}_{idx}_{src.stem}"
            players_out.append({
                "id": obs_id,
                "season": slbl,
                "start_year": start_year,
                "end_year": end_year,
                "player_name": r["player_name"],
                "team": r.get("team", ""),
                "honors": clean_honors(r.get("honors", [])),
                "height_in": r["height_in"],
                "height_cm": r["height_cm"],
                "height_display": r["height_display"],
                "image_url": f"/images/{slbl}/{dst_name}",
                "img_width": iw,
                "img_height": ih,
                "source_page": r.get("source_page", ""),
                "artist": r.get("artist", ""),
                "license": r.get("license", ""),
                "date_confidence": r.get("date_confidence", ""),
                "date_source": r.get("date_source", ""),
                "outseam_in": m["outseam_in"],
                "outseam_cm": m["outseam_cm"],
                "pct_height": m["pct_height"],
                "hem_to_knee_in": m.get("hem_to_knee_in"),
                "scale_method": m["scale_method"],
                "confidence": m["confidence"],
                "pose": qv.get("pose", "standing_upright"),
                "body_visibility": qv.get("body_visibility", "full_body"),
                "hem_vs_knee_vlm": m.get("hem_vs_knee_vlm"),
                "sam_shorts_score": sc.get("shorts", 0.0),
                "vision_joints": sc.get("vision_joints", 0),
                "overlay": m["overlay"],
            })
            all_obs_count += 1
            unique_players.add(r["player_name"])
            if m["confidence"] in ("high", "medium"):
                high_med_count += 1

        if players_out:
            outs = [p["outseam_in"] for p in players_out]
            pcts = [p["pct_height"] for p in players_out]
            htks = [p["hem_to_knee_in"] for p in players_out if p["hem_to_knee_in"] is not None]
            mean_in = float(np.mean(outs))
            median_in = float(np.median(outs))
            min_in = float(np.min(outs))
            max_in = float(np.max(outs))
            std_in = float(np.std(outs))
            mean_pct = float(np.mean(pcts))
            mean_htk = float(np.mean(htks)) if htks else None
        else:
            mean_in = median_in = min_in = max_in = std_in = mean_pct = 0.0
            mean_htk = None

        seasons_list.append({
            "season": slbl,
            "start_year": start_year,
            "end_year": end_year,
            "in_progress": (start_year == 2026),
            "era_id": era_for_year(start_year),
            "n_players": len(players_out),
            "mean_in": round(mean_in, 2),
            "median_in": round(median_in, 2),
            "min_in": round(min_in, 2),
            "max_in": round(max_in, 2),
            "std_in": round(std_in, 2),
            "trend_in": round(mean_in, 2),
            "mean_cm": round(mean_in * 2.54, 1),
            "trend_cm": round(mean_in * 2.54, 1),
            "mean_pct_height": round(mean_pct, 2),
            "trend_pct_height": round(mean_pct, 2),
            "mean_hem_to_knee_in": round(mean_htk, 2) if mean_htk is not None else None,
            "trend_hem_to_knee_in": round(mean_htk, 2) if mean_htk is not None else None,
            "players": players_out,
        })

    # Compute smooth historical trend curves using Gaussian kernel (sigma=2.2 years, reflect boundary)
    means = np.array([s["mean_in"] for s in seasons_list], dtype=float)
    pcts = np.array([s["mean_pct_height"] for s in seasons_list], dtype=float)
    htks_raw = np.array([s["mean_hem_to_knee_in"] if s["mean_hem_to_knee_in"] is not None else np.nan for s in seasons_list], dtype=float)
    # Fill any NaN in htk via linear interp for smooth curve
    valid_mask = ~np.isnan(htks_raw)
    if valid_mask.any():
        xs = np.arange(len(htks_raw))
        htks_interp = np.interp(xs, xs[valid_mask], htks_raw[valid_mask])
        trend_htks = gaussian_filter1d(htks_interp, sigma=2.2, mode="nearest")
    else:
        trend_htks = np.zeros_like(means)

    trend_in = gaussian_filter1d(means, sigma=2.2, mode="nearest")
    trend_pct = gaussian_filter1d(pcts, sigma=2.2, mode="nearest")

    for i, s in enumerate(seasons_list):
        s["trend_in"] = round(float(trend_in[i]), 2)
        s["trend_cm"] = round(float(trend_in[i] * 2.54), 1)
        s["trend_pct_height"] = round(float(trend_pct[i]), 2)
        s["trend_hem_to_knee_in"] = round(float(trend_htks[i]), 2)

    shortest = min(seasons_list, key=lambda s: s["trend_in"])
    longest = max(seasons_list, key=lambda s: s["trend_in"])
    latest = seasons_list[-1]

    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "summary": {
            "total_seasons": len(seasons_list),
            "total_observations": all_obs_count,
            "unique_players": len(unique_players),
            "shortest_season": {
                "season": shortest["season"],
                "mean_in": shortest["mean_in"],
                "trend_in": shortest["trend_in"],
            },
            "longest_season": {
                "season": longest["season"],
                "mean_in": longest["mean_in"],
                "trend_in": longest["trend_in"],
            },
            "latest_season": {
                "season": latest["season"],
                "mean_in": latest["mean_in"],
                "trend_in": latest["trend_in"],
            },
            "peak_gain_in": round(longest["trend_in"] - shortest["trend_in"], 2),
            "modern_pullback_in": round(longest["trend_in"] - latest["trend_in"], 2),
            "high_med_confidence_pct": round(100.0 * high_med_count / max(1, all_obs_count), 1),
        },
        "eras": ERAS,
        "milestones": MILESTONES,
        "seasons": seasons_list,
    }

    out_path = WEB_DATA_DIR / "nba_shorts_dataset.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Exported {out_path} ({all_obs_count} observations across {len(seasons_list)} seasons, {len(unique_players)} unique players)")
    print(f"  Shortest trend: {shortest['season']} ({shortest['trend_in']:.2f}\") | Longest trend: {longest['season']} ({longest['trend_in']:.2f}\") | Latest {latest['season']}: {latest['trend_in']:.2f}\"")

    # Render QA contact sheets (3 sheets covering all 9 decades, sampling 12 measurements each = 36 visual audits!)
    sample_years = [
        [1946, 1948, 1951, 1955, 1958, 1961, 1964, 1967, 1970, 1973, 1976, 1979],
        [1981, 1984, 1987, 1989, 1991, 1993, 1995, 1997, 1999, 2001, 2003, 2005],
        [2007, 2009, 2011, 2013, 2015, 2017, 2019, 2021, 2023, 2024, 2025, 2026],
    ]
    by_year = {int(s[:4]): recs for s, recs in raw_results.items()}
    for sheet_idx, yrs in enumerate(sample_years, 1):
        cols, rows = 4, 3
        tw, th = 300, 380
        sheet = Image.new("RGB", (cols * tw, rows * th), (12, 16, 22))
        for i, yr in enumerate(yrs):
            recs = by_year.get(yr, [])
            if not recs:
                continue
            r = recs[0]
            try:
                tile = draw_annotated_thumbnail(Path(r["local_path"]), r, tw, th)
                sheet.paste(tile, ((i % cols) * tw, (i // cols) * th))
            except Exception as e:
                print(f"  QA tile err {yr}: {e}")
        sheet_path = QA_DIR / f"qa_sheet_{sheet_idx}.jpg"
        sheet.save(sheet_path, quality=88)
        print(f"  Saved visual QA contact sheet: {sheet_path}")


if __name__ == "__main__":
    main()
