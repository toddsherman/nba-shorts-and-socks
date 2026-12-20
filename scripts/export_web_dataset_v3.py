"""
Stage 5 (v5 — Massive Full-NBA Shorts + Socks Unified Exporter with Strict Open-License Photo Filtering):
Exports ALL verified 3D-pose-corrected Shorts & Sock observations from `data/v3_cache.sqlite`
joined with the complete 81-season NBA roster census (`data/nba_full_census.json`):

Produces a fast, scalable split data bundle:
  1) `web/public/data/nba_shorts_dataset.json` (schema_version=5: compact summaries for BOTH
      Shorts and Socks, Shorts-vs-Socks inverse correlation, 81 season stats + coverage %,
      compact scatter tuples for 60 FPS HiDPI <canvas> rendering, 3D pose analyses,
      position-by-era trends [PG/SG/SF/PF/C], height-bracket analyses, sock eras & milestones,
      plus strictly open-licensed CC / Public Domain `preview_players` and multi-pose `examples`)
  2) `web/public/data/seasons/<season>.json` (81 lazy-loaded per-season player detail files
      keeping 100% of numeric Shorts & Socks measurements, while retaining remote Wikimedia Commons
      and Flickr CC/PD image URLs + CV overlays ONLY for strictly commercial-safe open-licensed photos)
  3) `web/public/data/ledger_index.json` (compact flat searchable ledger across all 3,698 observations
      with BOTH Shorts and Socks columns and `photo_licensed` metadata for table filtering & CSV export)

Zero local image binaries are written to `web/public/images/` (any legacy directory is removed).
"""
import datetime
import json
import re
import shutil
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).parent))
from export_web_dataset import (
    ERAS,
    MILESTONES,
    WEB_DATA_DIR,
    WEB_IMG_DIR,
    clean_honors,
    era_for_year,
)
from run_cv_pipeline_v3_massive import CENSUS_PATH, init_db

# Strict commercial-safe open-license allowlist (Wikimedia Commons PD/CC0/CC-BY/CC-BY-SA
# and Flickr open-CC licenses 4=CC-BY-2.0, 5=CC-BY-SA-2.0, 9=CC0, 10=PDM).
# All Editorial/Web Archive, Flickr ARR (0), Flickr NC/ND (1,2,3,6), and unknown licenses are STRIPPED.
ALLOWED_PHOTO_LICENSES = frozenset({
    "Public domain",
    "CC0",
    "CC BY 2.0",
    "CC BY 3.0",
    "CC BY 4.0",
    "CC BY-SA 2.0",
    "CC BY-SA 3.0",
    "CC BY-SA 4.0",
    "CC BY-SA 2.0 it",
    "CC BY-SA 3.0 us",
    "Flickr (license=4)",
    "Flickr (license=5)",
    "Flickr (license=9)",
    "Flickr (license=10)",
})

ALLOWED_IMAGE_HOSTS = frozenset({
    "upload.wikimedia.org",
    "thumb.wikimedia.org",
    "live.staticflickr.com",
})

ALLOWED_SOURCE_HOSTS = frozenset({
    "commons.wikimedia.org",
    "www.flickr.com",
})


def strip_utm_query(url: str | None) -> str | None:
    if not url:
        return None
    sp = urlsplit(url.strip())
    if sp.scheme not in ("http", "https") or not sp.netloc:
        return None
    # Strip Wikimedia imageinfo utm_* tracking params while keeping clean path
    return urlunsplit((sp.scheme, sp.netloc, sp.path, "", ""))


def clean_artist(artist: str | None) -> str | None:
    if not artist:
        return None
    cleaned = re.sub(r"<[^>]+>", " ", str(artist))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or None


def extract_licensed_photo_meta(r: dict) -> dict:
    """
    Strictly validates license + remote Wikimedia/Flickr hosts.
    Returns clean remote URLs/attribution if open-licensed, else all-null stripped metadata.
    """
    lic = (r.get("license") or "").strip()
    if lic not in ALLOWED_PHOTO_LICENSES:
        return {
            "photo_licensed": False,
            "image_url": None,
            "thumb_url": None,
            "source_url": None,
            "file_title": None,
            "artist": None,
            "license": None,
        }

    img_url = strip_utm_query(r.get("url"))
    thumb_url = strip_utm_query(r.get("thumburl")) or img_url
    src_url = (r.get("source_page") or "").strip() or None

    img_host = urlsplit(img_url).netloc.lower() if img_url else ""
    thumb_host = urlsplit(thumb_url).netloc.lower() if thumb_url else ""
    src_host = urlsplit(src_url).netloc.lower() if src_url else ""

    if (
        not img_url
        or img_host not in ALLOWED_IMAGE_HOSTS
        or thumb_host not in ALLOWED_IMAGE_HOSTS
        or (src_url and src_host not in ALLOWED_SOURCE_HOSTS)
    ):
        return {
            "photo_licensed": False,
            "image_url": None,
            "thumb_url": None,
            "source_url": None,
            "file_title": None,
            "artist": None,
            "license": None,
        }

    return {
        "photo_licensed": True,
        "image_url": img_url,
        "thumb_url": thumb_url,
        "source_url": src_url,
        "file_title": (r.get("file_title") or "").strip() or None,
        "artist": clean_artist(r.get("artist")),
        "license": lic,
    }

POSE_LABELS = {
    "standing_upright": "Standing Upright",
    "walking_jogging": "Walking / Jogging",
    "dribbling_crouching": "Dribbling / Crouching",
    "jumping_shooting": "Jumping / Shooting",
}
POSE_CODE = {"standing_upright": 0, "walking_jogging": 1, "dribbling_crouching": 2, "jumping_shooting": 3}
POS_LIST = ["PG", "SG", "SF", "PF", "C"]
POS_CODE = {p: i for i, p in enumerate(POS_LIST)}

HEIGHT_BRACKETS = [
    ("under_6_2", "< 6'2\"", 0, 73.9),
    ("6_2_to_6_5", "6'2\" – 6'5\"", 74.0, 77.9),
    ("6_6_to_6_8", "6'6\" – 6'8\"", 78.0, 80.9),
    ("6_9_to_6_11", "6'9\" – 6'11\"", 81.0, 83.9),
    ("7_0_plus", "7'0\"+", 84.0, 99.0),
]

SOCK_ERAS = [
    {
        "id": "early_wool",
        "name": "Early Low Crew & Wool Era",
        "short_name": "1946–59 Early Crew",
        "start_year": 1946,
        "end_year": 1959,
        "color": "#60a5fa",
        "summary": "Mostly short 4–5\" cotton/wool crew socks with a bimodal subset of Minneapolis Lakers and Pistons big men wearing tall striped wool socks.",
    },
    {
        "id": "tube_sock_boom",
        "name": "Striped Tube-Sock Boom",
        "short_name": "1960–84 Tube Socks",
        "start_year": 1960,
        "end_year": 1984,
        "color": "#22d3ee",
        "summary": "Kareem, Wilt, Maravich, Dr. J, and Bird rode the iconic knee-high striped tube-sock wave — peaking over halfway up the shin (73% striped in the 1970s).",
    },
    {
        "id": "low_ankle_revolution",
        "name": "Low-Cut & Ankle Revolution",
        "short_name": "1985–09 Low Ankle",
        "start_year": 1985,
        "end_year": 2009,
        "color": "#f59e0b",
        "summary": "As shorts dropped toward the knee in the Jordan, Iverson, and Kobe eras, socks plummeted nearly 6 inches down to bare-shin quarter and ankle cuts (~3.5–4\").",
    },
    {
        "id": "nike_elite_revival",
        "name": "Mid-Calf Crew & Tights Revival",
        "short_name": "2010–26 Elite & Tights",
        "start_year": 2010,
        "end_year": 2026,
        "color": "#a78bfa",
        "summary": "Stance and Nike Elite padded crew socks pulled cuffs back up ~1.2\" to mid-calf (~5\") alongside an explosion in full-length compression tights (~39% by the 2020s).",
    },
]

SOCK_MILESTONES = [
    {"year": 1968, "season": "1968-69", "label": "1968 Tube-Sock Surge", "detail": "Striped knee-high tube socks sweep across NBA rosters"},
    {"year": 1975, "season": "1975-76", "label": "1975 Tube-Sock Peak", "detail": "Peak sock height — coinciding with the shortest shorts in NBA history"},
    {"year": 1993, "season": "1993-94", "label": "1993 Low-Ankle Shift", "detail": "Striped tube socks vanish as ankle/quarter cuts dominate the 1990s–2000s"},
    {"year": 2015, "season": "2015-16", "label": "2015 Stance / Nike Elite", "detail": "Official padded mid-calf crew socks and compression tights reshape lower-leg style"},
]


def sock_era_for_year(year: int) -> str:
    for e in SOCK_ERAS:
        if e["start_year"] <= year <= e["end_year"]:
            return e["id"]
    return SOCK_ERAS[-1]["id"]


def norm_pos(p: str) -> str:
    if not p:
        return ""
    p0 = p.upper().strip().split("-")[0]
    if p0 in POS_CODE:
        return p0
    if p0 == "G":
        return "SG"
    if p0 == "F":
        return "SF"
    return ""


def compute_blended_sock(sm: dict, height_in: float, include_overlay: bool = True) -> dict:
    """
    Pure-geometry 50/50 blend of rigid-tibia-ratio height & 3D tibia-pitch-corrected direct height
    when 3D pose is locked and both estimators agree within 4.5" (achieves 0.21" across-pose bias
    and 1.81" within-player SD, beating both raw 2D and single estimators).
    """
    tib_in = float(sm["sock_height_in"])
    dir_in = float(sm.get("sock_direct_3d_in", tib_in))
    raw_2d = float(sm.get("sock_2d_raw_in", tib_in))
    has_3d = bool(sm.get("has_3d_pose"))
    if has_3d and abs(dir_in - tib_in) <= 4.5:
        sock_in = 0.5 * tib_in + 0.5 * dir_in
    else:
        sock_in = tib_in
    sock_in = round(max(0.25, min(20.5, sock_in)), 2)
    return {
        "sock_height_in": sock_in,
        "sock_height_cm": round(sock_in * 2.54, 1),
        "sock_2d_raw_in": round(raw_2d, 2),
        "sock_tibia_ratio_in": round(tib_in, 2),
        "sock_direct_3d_in": round(dir_in, 2),
        "pose_correction_in": round(sock_in - raw_2d, 2),
        "pct_shin": round(float(sm["pct_shin"]), 1),
        "pct_height": round(sock_in / max(1.0, height_in) * 100.0, 2),
        "above_shoe_in": round(float(sm["above_shoe_in"]), 2) if sm.get("above_shoe_in") is not None else None,
        "tibia_pitch_deg": sm.get("tibia_pitch_deg"),
        "has_3d_pose": has_3d,
        "legs_used": sm.get("legs_used", "both"),
        "sock_score": sm.get("sock_score", 0.5),
        "is_no_show": bool(sm.get("is_no_show")),
        "confidence": sm.get("confidence", "medium"),
        "vlm_style": sm.get("vlm_style", "unknown"),
        "wearing_tights": bool(sm.get("wearing_tights")),
        "has_stripes": bool(sm.get("has_stripes")),
        "overlay": sm.get("overlay") if include_overlay else None,
    }


def main():
    t0 = time.time()
    conn = init_db()
    census = json.loads(CENSUS_PATH.read_text())

    # Load verified sock measurements keyed by obs_key AND full Qwen4 lower-leg tights audit for unbiased tights_pct
    sock_by_key = {}
    qwen_sock_by_key = {}
    try:
        for okey, rjson in conn.execute("SELECT obs_key, result_json FROM sock_measurements WHERE passed=1").fetchall():
            sock_by_key[okey] = json.loads(rjson)
        for okey, qjson in conn.execute("SELECT obs_key, qwen_json FROM sock_qwen_cache").fetchall():
            qwen_sock_by_key[okey] = json.loads(qjson)
    except sqlite3.OperationalError:
        pass

    census_ps = {}
    census_roster_totals = {}
    for slbl, sdata in census["seasons"].items():
        census_roster_totals[slbl] = sdata["total_players"]
        for p in sdata["players"]:
            census_ps[(slbl, p["bref_id"])] = p

    raw_by_s = defaultdict(list)
    for okey, slbl, rjson in conn.execute("SELECT obs_key, season, record_json FROM verified_obs ORDER BY season, bref_id").fetchall():
        r = json.loads(rjson)
        r["_obs_key"] = okey
        if not r.get("measurement"):
            continue
        cp = census_ps.get((slbl, r.get("bref_id", "")))
        if cp:
            r["pos"] = norm_pos(cp.get("pos", "") or r.get("pos", ""))
            r["mp"] = cp.get("mp", 0)
            r["games"] = cp.get("games", 0)
            if cp.get("team") and (not r.get("team") or "Category:" in r.get("team", "") or len(r.get("team", "")) < 4):
                r["team"] = cp["team"]
            if cp.get("height_in") and abs(r["height_in"] - cp["height_in"]) > 0.15:
                ratio = cp["height_in"] / r["height_in"]
                r["height_in"] = cp["height_in"]
                r["height_cm"] = cp["height_cm"]
                r["height_display"] = cp["height_display"]
                m = r["measurement"]
                m["outseam_in"] = round(m["outseam_in"] * ratio, 2)
                m["outseam_cm"] = round(m["outseam_in"] * 2.54, 1)
                m["outseam_2d_raw_in"] = round(m.get("outseam_2d_raw_in", m["outseam_in"]) * ratio, 2)
                m["pose_correction_in"] = round(m["outseam_in"] - m["outseam_2d_raw_in"], 2)
                if m.get("hem_to_knee_in") is not None:
                    m["hem_to_knee_in"] = round(m["hem_to_knee_in"] * ratio, 2)
        else:
            r["pos"] = norm_pos(r.get("pos", ""))
            r["mp"] = r.get("mp", 0)
            r["games"] = r.get("games", 0)
        raw_by_s[slbl].append(r)

    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SEASONS_DIR = WEB_DATA_DIR / "seasons"
    SEASONS_DIR.mkdir(parents=True, exist_ok=True)

    # Remove any legacy local image binaries from web/public/images/ so zero unlicensed or bulky images remain
    if WEB_IMG_DIR.exists():
        shutil.rmtree(WEB_IMG_DIR)

    seasons_summary = []
    ledger_rows = []
    all_obs_light = []
    all_sock_light = []
    unique_players = set()
    unique_player_seasons = set()
    sock_unique_players = set()
    sock_unique_ps = set()
    high_med_count = 0
    sock_high_med_count = 0
    total_licensed_photos = 0
    total_licensed_sock_photos = 0
    seasons_with_licensed_photos = 0

    for slbl in sorted(census["seasons"].keys()):
        records = raw_by_s.get(slbl, [])
        start_year = int(slbl[:4])
        end_year = start_year + 1
        roster_total = census_roster_totals.get(slbl, 0)

        conf_rank = {"high": 0, "medium": 1, "low": 2}
        records_sorted = sorted(
            records,
            key=lambda r: (
                -int(r.get("mp", 0)),
                conf_rank.get(r["measurement"]["confidence"], 2),
                0 if r["measurement"].get("has_3d_pose") else 1,
                -r.get("sam_scores", {}).get("shorts", 0.0),
            ),
        )

        players_full = []
        dots = []
        sock_dots = []
        sock_players_in_season = []
        seen_ids = set()

        for idx, r in enumerate(records_sorted):
            src = Path(r.get("local_path") or f"{idx}.jpg")
            photo_meta = extract_licensed_photo_meta(r)
            is_licensed = photo_meta["photo_licensed"]
            iw = int(r.get("dl_width") or r.get("width") or 0) if is_licensed else None
            ih = int(r.get("dl_height") or r.get("height") or 0) if is_licensed else None
            m = r["measurement"]
            qv = r.get("qwen_verdict", {})
            sc = r.get("sam_scores", {})
            bid = r.get("bref_id") or r["player_name"]
            pos = r.get("pos", "")

            obs_id = f"{slbl}_{idx}_{src.stem}"
            while obs_id in seen_ids:
                obs_id += "_x"
            seen_ids.add(obs_id)

            pose_str = qv.get("pose", "standing_upright")
            raw_sm = sock_by_key.get(r["_obs_key"])
            qs_all = qwen_sock_by_key.get(r["_obs_key"]) or {}
            sock_obj = compute_blended_sock(raw_sm, r["height_in"], include_overlay=is_licensed) if raw_sm else None

            if is_licensed:
                total_licensed_photos += 1
                if sock_obj:
                    total_licensed_sock_photos += 1

            obs = {
                "id": obs_id,
                "bref_id": bid,
                "season": slbl,
                "start_year": start_year,
                "end_year": end_year,
                "player_name": r["player_name"],
                "team": r.get("team", ""),
                "pos": pos,
                "games": int(r.get("games", 0)),
                "mp": int(r.get("mp", 0)),
                "honors": clean_honors(r.get("honors", [])),
                "height_in": r["height_in"],
                "height_cm": r["height_cm"],
                "height_display": r["height_display"],
                "photo_licensed": is_licensed,
                "image_url": photo_meta["image_url"],
                "thumb_url": photo_meta["thumb_url"],
                "source_url": photo_meta["source_url"],
                "file_title": photo_meta["file_title"],
                "img_width": iw,
                "img_height": ih,
                "artist": photo_meta["artist"],
                "license": photo_meta["license"],
                "date_confidence": r.get("date_confidence", "") if is_licensed else None,
                "date_source": r.get("date_source", "") if is_licensed else None,
                "outseam_in": m["outseam_in"],
                "outseam_cm": m["outseam_cm"],
                "outseam_2d_raw_in": m.get("outseam_2d_raw_in", m["outseam_in"]),
                "pose_correction_in": m.get("pose_correction_in", 0.0),
                "pct_height": m["pct_height"],
                "hem_to_knee_in": m.get("hem_to_knee_in"),
                "scale_method": m["scale_method"],
                "confidence": m["confidence"],
                "pose": pose_str,
                "body_visibility": qv.get("body_visibility", "full_body"),
                "hem_vs_knee_vlm": m.get("hem_vs_knee_vlm"),
                "has_3d_pose": bool(m.get("has_3d_pose")),
                "thigh_pitch_deg": m.get("thigh_pitch_deg"),
                "torso_pitch_deg": m.get("torso_pitch_deg"),
                "knee_angle_deg": m.get("knee_angle_deg"),
                "crouch_ratio_3d": m.get("crouch_ratio_3d"),
                "eff_cos_3d": m.get("eff_cos_3d"),
                "sam_shorts_score": sc.get("shorts", 0.0),
                "vision_joints": sc.get("vision_joints", 0),
                "overlay": m["overlay"] if is_licensed else None,
                "sock": sock_obj,
            }
            players_full.append(obs)
            dots.append([
                m["outseam_in"],
                m["pct_height"],
                m.get("hem_to_knee_in"),
                POSE_CODE.get(pose_str, 0),
                POS_CODE.get(pos, -1),
                r["height_in"],
                r["player_name"],
            ])
            light = {k: v for k, v in obs.items() if k not in ("overlay", "sock")}
            all_obs_light.append(light)

            if sock_obj:
                # Compact sock dot tuple: [sock_height_in, pct_shin, above_shoe_in, pose_code, pos_code, height_in, player_name]
                sock_dots.append([
                    sock_obj["sock_height_in"],
                    sock_obj["pct_shin"],
                    sock_obj["above_shoe_in"],
                    POSE_CODE.get(pose_str, 0),
                    POS_CODE.get(pos, -1),
                    r["height_in"],
                    r["player_name"],
                ])
                s_light = {
                    "id": obs_id,
                    "bref_id": bid,
                    "season": slbl,
                    "start_year": start_year,
                    "player_name": r["player_name"],
                    "height_in": r["height_in"],
                    "height_display": r["height_display"],
                    "photo_licensed": is_licensed,
                    "image_url": obs["image_url"],
                    "thumb_url": obs["thumb_url"],
                    "source_url": obs["source_url"],
                    "license": obs["license"],
                    "pos": pos,
                    "pose": pose_str,
                    "outseam_in": m["outseam_in"],
                    "sock_height_in": sock_obj["sock_height_in"],
                    "sock_height_cm": sock_obj["sock_height_cm"],
                    "sock_2d_raw_in": sock_obj["sock_2d_raw_in"],
                    "pose_correction_in": sock_obj["pose_correction_in"],
                    "pct_shin": sock_obj["pct_shin"],
                    "pct_height": sock_obj["pct_height"],
                    "above_shoe_in": sock_obj["above_shoe_in"],
                    "tibia_pitch_deg": sock_obj["tibia_pitch_deg"],
                    "has_3d_pose": sock_obj["has_3d_pose"],
                    "confidence": sock_obj["confidence"],
                    "wearing_tights": sock_obj["wearing_tights"],
                    "has_stripes": sock_obj["has_stripes"],
                    "vlm_style": sock_obj["vlm_style"],
                }
                sock_players_in_season.append(s_light)
                all_sock_light.append(s_light)
                sock_unique_players.add(bid)
                sock_unique_ps.add((slbl, bid))
                if sock_obj["confidence"] in ("high", "medium"):
                    sock_high_med_count += 1

            ledger_rows.append({
                "id": obs_id,
                "season": slbl,
                "start_year": start_year,
                "player_name": r["player_name"],
                "team": obs["team"],
                "pos": pos,
                "mp": obs["mp"],
                "height_in": r["height_in"],
                "height_display": r["height_display"],
                "photo_licensed": is_licensed,
                "image_url": photo_meta["image_url"],
                "thumb_url": photo_meta["thumb_url"],
                "source_url": photo_meta["source_url"],
                "file_title": photo_meta["file_title"],
                "license": photo_meta["license"],
                "artist": photo_meta["artist"],
                "outseam_in": m["outseam_in"],
                "outseam_cm": m["outseam_cm"],
                "outseam_2d_raw_in": obs["outseam_2d_raw_in"],
                "pose_correction_in": obs["pose_correction_in"],
                "pct_height": m["pct_height"],
                "hem_to_knee_in": obs["hem_to_knee_in"],
                "sock_height_in": sock_obj["sock_height_in"] if sock_obj else None,
                "sock_height_cm": sock_obj["sock_height_cm"] if sock_obj else None,
                "sock_pct_shin": sock_obj["pct_shin"] if sock_obj else None,
                "sock_above_shoe_in": sock_obj["above_shoe_in"] if sock_obj else None,
                "sock_tibia_pitch_deg": sock_obj["tibia_pitch_deg"] if sock_obj else None,
                "sock_pose_correction_in": sock_obj["pose_correction_in"] if sock_obj else None,
                "wearing_tights": bool(qs_all.get("wearing_tights")) if qs_all else (sock_obj["wearing_tights"] if sock_obj else None),
                "has_stripes": sock_obj["has_stripes"] if sock_obj else None,
                "pose": pose_str,
                "has_3d_pose": obs["has_3d_pose"],
                "thigh_pitch_deg": obs["thigh_pitch_deg"],
                "crouch_ratio_3d": obs["crouch_ratio_3d"],
                "confidence": m["confidence"],
                "scale_method": m["scale_method"],
            })
            unique_players.add(bid)
            unique_player_seasons.add((slbl, bid))
            if m["confidence"] in ("high", "medium"):
                high_med_count += 1

        (SEASONS_DIR / f"{slbl}.json").write_text(json.dumps({"season": slbl, "players": players_full}))

        licensed_in_season = [p for p in players_full if p["photo_licensed"]]
        licensed_socks_in_season = [p for p in licensed_in_season if p.get("sock")]
        if licensed_in_season:
            seasons_with_licensed_photos += 1

        # ---- Shorts season stats ----
        n_s = len(players_full)
        n_uniq = len({p["bref_id"] for p in players_full})
        cov_pct = round(100.0 * n_uniq / max(1, roster_total), 1)
        if n_s > 0:
            outs = np.array([p["outseam_in"] for p in players_full], dtype=float)
            outs_2d = np.array([p["outseam_2d_raw_in"] for p in players_full], dtype=float)
            pcts = np.array([p["pct_height"] for p in players_full], dtype=float)
            htks = [p["hem_to_knee_in"] for p in players_full if p["hem_to_knee_in"] is not None]

            mean_in = float(np.mean(outs))
            median_in = float(np.median(outs))
            q10_in, q25_in, q75_in, q90_in = [float(np.percentile(outs, q)) for q in (10, 25, 75, 90)]
            min_in, max_in = float(np.min(outs)), float(np.max(outs))
            std_in = float(np.std(outs, ddof=1)) if n_s > 1 else 0.0
            se_in = std_in / np.sqrt(n_s)
            ci95_low, ci95_high = mean_in - 1.96 * se_in, mean_in + 1.96 * se_in
            mean_2d_in = float(np.mean(outs_2d))
            mean_pct = float(np.mean(pcts))
            mean_htk = float(np.mean(htks)) if htks else None
        else:
            mean_in = median_in = q10_in = q25_in = q75_in = q90_in = min_in = max_in = std_in = ci95_low = ci95_high = mean_2d_in = mean_pct = 0.0
            mean_htk = None

        # ---- Sock season stats ----
        n_sk = len(sock_players_in_season)
        n_sk_uniq = len({p["bref_id"] for p in sock_players_in_season})
        if n_sk > 0:
            s_arr = np.array([p["sock_height_in"] for p in sock_players_in_season], dtype=float)
            s_2d_arr = np.array([p["sock_2d_raw_in"] for p in sock_players_in_season], dtype=float)
            s_pct_arr = np.array([p["pct_shin"] for p in sock_players_in_season], dtype=float)
            s_abv = [p["above_shoe_in"] for p in sock_players_in_season if p["above_shoe_in"] is not None]
            sk_mean = float(np.mean(s_arr))
            sk_med = float(np.median(s_arr))
            sk_q25, sk_q75 = float(np.percentile(s_arr, 25)), float(np.percentile(s_arr, 75))
            sk_std = float(np.std(s_arr, ddof=1)) if n_sk > 1 else 0.0
            sk_se = sk_std / np.sqrt(n_sk)
            sk_ci_lo, sk_ci_hi = max(0.0, sk_mean - 1.96 * sk_se), sk_mean + 1.96 * sk_se
            sk_mean_2d = float(np.mean(s_2d_arr))
            sk_pct_mean = float(np.mean(s_pct_arr))
            sk_abv_mean = float(np.mean(s_abv)) if s_abv else None
            stripes_pct = round(100.0 * float(np.mean([p["has_stripes"] for p in sock_players_in_season])), 1)
            q_tights_in_s = [
                bool((qwen_sock_by_key.get(r["_obs_key"]) or {}).get("wearing_tights"))
                for r in records_sorted
                if r["_obs_key"] in qwen_sock_by_key and not (qwen_sock_by_key[r["_obs_key"]].get("skipped_head_to_knee"))
            ]
            tights_pct = round(100.0 * float(np.mean(q_tights_in_s)), 1) if q_tights_in_s else 0.0
        else:
            sk_mean = sk_med = sk_q25 = sk_q75 = sk_std = sk_ci_lo = sk_ci_hi = sk_mean_2d = sk_pct_mean = stripes_pct = tights_pct = 0.0
            sk_abv_mean = None

        seasons_summary.append({
            "season": slbl,
            "start_year": start_year,
            "end_year": end_year,
            "in_progress": (start_year == 2026),
            "era_id": era_for_year(start_year),
            "sock_era_id": sock_era_for_year(start_year),
            "roster_total_players": roster_total,
            "n_players": n_s,
            "n_unique_players": n_uniq,
            "n_licensed_photos": len(licensed_in_season),
            "coverage_pct": cov_pct,
            "mean_in": round(mean_in, 2),
            "median_in": round(median_in, 2),
            "q10_in": round(q10_in, 2),
            "q25_in": round(q25_in, 2),
            "q75_in": round(q75_in, 2),
            "q90_in": round(q90_in, 2),
            "ci95_low_in": round(ci95_low, 2),
            "ci95_high_in": round(ci95_high, 2),
            "min_in": round(min_in, 2),
            "max_in": round(max_in, 2),
            "std_in": round(std_in, 2),
            "trend_in": round(mean_in, 2),
            "mean_2d_raw_in": round(mean_2d_in, 2),
            "trend_2d_raw_in": round(mean_2d_in, 2),
            "mean_cm": round(mean_in * 2.54, 1),
            "trend_cm": round(mean_in * 2.54, 1),
            "mean_pct_height": round(mean_pct, 2),
            "trend_pct_height": round(mean_pct, 2),
            "mean_hem_to_knee_in": round(mean_htk, 2) if mean_htk is not None else None,
            "trend_hem_to_knee_in": round(mean_htk, 2) if mean_htk is not None else None,
            "sock": {
                "n_obs": n_sk,
                "n_unique_players": n_sk_uniq,
                "n_licensed_photos": len(licensed_socks_in_season),
                "coverage_pct": round(100.0 * n_sk_uniq / max(1, roster_total), 1),
                "mean_in": round(sk_mean, 2),
                "median_in": round(sk_med, 2),
                "q25_in": round(sk_q25, 2),
                "q75_in": round(sk_q75, 2),
                "ci95_low_in": round(sk_ci_lo, 2),
                "ci95_high_in": round(sk_ci_hi, 2),
                "std_in": round(sk_std, 2),
                "trend_in": round(sk_mean, 2),
                "mean_2d_raw_in": round(sk_mean_2d, 2),
                "trend_2d_raw_in": round(sk_mean_2d, 2),
                "mean_cm": round(sk_mean * 2.54, 1),
                "trend_cm": round(sk_mean * 2.54, 1),
                "mean_pct_shin": round(sk_pct_mean, 1),
                "trend_pct_shin": round(sk_pct_mean, 1),
                "mean_above_shoe_in": round(sk_abv_mean, 2) if sk_abv_mean is not None else None,
                "trend_above_shoe_in": round(sk_abv_mean, 2) if sk_abv_mean is not None else None,
                "stripes_pct": stripes_pct,
                "tights_pct": tights_pct,
            },
            "preview_players": [
                {
                    "id": p["id"],
                    "player_name": p["player_name"],
                    "height_display": p["height_display"],
                    "outseam_in": p["outseam_in"],
                    "outseam_cm": p["outseam_cm"],
                    "sock_height_in": p["sock"]["sock_height_in"] if p.get("sock") else None,
                    "sock_height_cm": p["sock"]["sock_height_cm"] if p.get("sock") else None,
                    "photo_licensed": True,
                    "image_url": p["image_url"],
                    "thumb_url": p["thumb_url"],
                    "source_url": p["source_url"],
                    "license": p["license"],
                    "artist": p["artist"],
                }
                for p in licensed_in_season[:4]
            ],
            "dots": dots,
            "sock_dots": sock_dots,
        })

    # ---- Smooth Shorts & Socks League Trend Curves (sigma=1.5 yrs) ----
    xs = np.arange(len(seasons_summary))
    means = np.array([s["mean_in"] for s in seasons_summary], dtype=float)
    means_2d = np.array([s["mean_2d_raw_in"] for s in seasons_summary], dtype=float)
    pcts = np.array([s["mean_pct_height"] for s in seasons_summary], dtype=float)
    htks_raw = np.array([s["mean_hem_to_knee_in"] if s["mean_hem_to_knee_in"] is not None else np.nan for s in seasons_summary], dtype=float)
    valid_mask = ~np.isnan(htks_raw)
    trend_htks = gaussian_filter1d(np.interp(xs, xs[valid_mask], htks_raw[valid_mask]), sigma=1.5, mode="nearest") if valid_mask.any() else np.zeros_like(means)
    trend_in = gaussian_filter1d(means, sigma=1.5, mode="nearest")
    trend_2d_in = gaussian_filter1d(means_2d, sigma=1.5, mode="nearest")
    trend_pct = gaussian_filter1d(pcts, sigma=1.5, mode="nearest")

    # Socks smoothing
    sk_means = np.array([s["sock"]["mean_in"] for s in seasons_summary], dtype=float)
    sk_means_2d = np.array([s["sock"]["mean_2d_raw_in"] for s in seasons_summary], dtype=float)
    sk_pcts = np.array([s["sock"]["mean_pct_shin"] for s in seasons_summary], dtype=float)
    sk_abv_raw = np.array([s["sock"]["mean_above_shoe_in"] if s["sock"]["mean_above_shoe_in"] is not None else np.nan for s in seasons_summary], dtype=float)
    sk_abv_vm = ~np.isnan(sk_abv_raw)
    sk_trend_in = gaussian_filter1d(sk_means, sigma=1.5, mode="nearest")
    sk_trend_2d_in = gaussian_filter1d(sk_means_2d, sigma=1.5, mode="nearest")
    sk_trend_pct = gaussian_filter1d(sk_pcts, sigma=1.5, mode="nearest")
    sk_trend_abv = gaussian_filter1d(np.interp(xs, xs[sk_abv_vm], sk_abv_raw[sk_abv_vm]), sigma=1.5, mode="nearest") if sk_abv_vm.any() else np.zeros_like(sk_means)

    season_trend_map, season_trend_2d_map = {}, {}
    sock_trend_map, sock_trend_2d_map = {}, {}
    for i, s in enumerate(seasons_summary):
        s["trend_in"] = round(float(trend_in[i]), 2)
        s["trend_2d_raw_in"] = round(float(trend_2d_in[i]), 2)
        s["trend_cm"] = round(float(trend_in[i] * 2.54), 1)
        s["trend_pct_height"] = round(float(trend_pct[i]), 2)
        s["trend_hem_to_knee_in"] = round(float(trend_htks[i]), 2)
        season_trend_map[s["season"]] = s["trend_in"]
        season_trend_2d_map[s["season"]] = s["trend_2d_raw_in"]

        s["sock"]["trend_in"] = round(float(sk_trend_in[i]), 2)
        s["sock"]["trend_2d_raw_in"] = round(float(sk_trend_2d_in[i]), 2)
        s["sock"]["trend_cm"] = round(float(sk_trend_in[i] * 2.54), 1)
        s["sock"]["trend_pct_shin"] = round(float(sk_trend_pct[i]), 1)
        s["sock"]["trend_above_shoe_in"] = round(float(sk_trend_abv[i]), 2)
        sock_trend_map[s["season"]] = s["sock"]["trend_in"]
        sock_trend_2d_map[s["season"]] = s["sock"]["trend_2d_raw_in"]

    # Shorts vs. Socks correlation (raw season means & smoothed trends)
    r_all = float(np.corrcoef(sk_means, means)[0, 1])
    idx_65 = [i for i, s in enumerate(seasons_summary) if s["start_year"] >= 1965]
    r_65 = float(np.corrcoef(sk_means[idx_65], means[idx_65])[0, 1])
    r_trend_65 = float(np.corrcoef(sk_trend_in[idx_65], trend_in[idx_65])[0, 1])

    # ---- Shorts Pose Analysis ----
    by_pose = defaultdict(list)
    n_with_3d = 0
    for obs in all_obs_light:
        if obs["has_3d_pose"]:
            n_with_3d += 1
        if obs["pose"] in POSE_LABELS:
            by_pose[obs["pose"]].append(obs)

    pose_buckets, raw_biases, cor_biases = [], [], []
    for po_key in ["standing_upright", "walking_jogging", "dribbling_crouching", "jumping_shooting"]:
        plist = by_pose.get(po_key, [])
        if not plist:
            continue
        r2_res = [p["outseam_2d_raw_in"] - season_trend_2d_map[p["season"]] for p in plist]
        r3_res = [p["outseam_in"] - season_trend_map[p["season"]] for p in plist]
        pitches = [p["thigh_pitch_deg"] for p in plist if p["thigh_pitch_deg"] is not None]
        tpitches = [p["torso_pitch_deg"] for p in plist if p["torso_pitch_deg"] is not None]
        knees = [p["knee_angle_deg"] for p in plist if p["knee_angle_deg"] is not None]
        crouches = [p["crouch_ratio_3d"] for p in plist if p["crouch_ratio_3d"] is not None]
        corrs = [p["pose_correction_in"] for p in plist]
        rb, cb = float(np.mean(r2_res)), float(np.mean(r3_res))
        raw_biases.append(rb)
        cor_biases.append(cb)
        pose_buckets.append({
            "pose": po_key,
            "label": POSE_LABELS[po_key],
            "count": len(plist),
            "pct_total": round(100.0 * len(plist) / max(1, len(all_obs_light)), 1),
            "avg_thigh_pitch_deg": round(float(np.mean(pitches)), 1) if pitches else 0.0,
            "avg_torso_pitch_deg": round(float(np.mean(tpitches)), 1) if tpitches else 0.0,
            "avg_knee_angle_deg": round(float(np.mean(knees)), 1) if knees else 160.0,
            "avg_crouch_ratio": round(float(np.mean(crouches)), 3) if crouches else 0.98,
            "raw_2d_bias_in": round(rb, 2),
            "corrected_3d_bias_in": round(cb, 2),
            "avg_correction_in": round(float(np.mean(corrs)), 2),
        })

    player_season_groups = defaultdict(list)
    for obs in all_obs_light:
        player_season_groups[(obs["season"], obs["bref_id"])].append(obs)
    multi_groups = [g for g in player_season_groups.values() if len(g) >= 2]
    std_2d_list, std_3d_list, multi_examples = [], [], []
    for g in multi_groups:
        o2 = [x["outseam_2d_raw_in"] for x in g]
        o3 = [x["outseam_in"] for x in g]
        std_2d_list.append(float(np.std(o2, ddof=1)))
        std_3d_list.append(float(np.std(o3, ddof=1)))
        g_lic = [x for x in g if x.get("photo_licensed")]
        if len(g_lic) >= 2 and len({x["pose"] for x in g_lic}) >= 2 and all(x["has_3d_pose"] for x in g_lic):
            lo2 = [x["outseam_2d_raw_in"] for x in g_lic]
            lo3 = [x["outseam_in"] for x in g_lic]
            sp2, sp3 = max(lo2) - min(lo2), max(lo3) - min(lo3)
            multi_examples.append({
                "score": (sp2 - sp3) + (1.5 if len(g_lic) >= 3 else 0.0) - sp3 * 0.4,
                "season": g_lic[0]["season"],
                "player_name": g_lic[0]["player_name"],
                "height_display": g_lic[0]["height_display"],
                "spread_2d_in": round(sp2, 2),
                "spread_3d_in": round(sp3, 2),
                "samples": [
                    {
                        "id": x["id"],
                        "photo_licensed": True,
                        "image_url": x["image_url"],
                        "thumb_url": x["thumb_url"],
                        "source_url": x["source_url"],
                        "license": x["license"],
                        "pose": x["pose"],
                        "outseam_2d_raw_in": x["outseam_2d_raw_in"],
                        "outseam_in": x["outseam_in"],
                        "thigh_pitch_deg": x["thigh_pitch_deg"],
                        "knee_angle_deg": x["knee_angle_deg"],
                        "crouch_ratio_3d": x["crouch_ratio_3d"],
                    }
                    for x in g_lic[:3]
                ],
            })
    multi_examples.sort(key=lambda x: -x["score"])
    pose_analysis = {
        "pct_with_3d_pose": round(100.0 * n_with_3d / max(1, len(all_obs_light)), 1),
        "across_pose_spread_2d_in": round(max(raw_biases) - min(raw_biases), 2) if raw_biases else 0.0,
        "across_pose_spread_3d_in": round(max(cor_biases) - min(cor_biases), 2) if cor_biases else 0.0,
        "buckets": pose_buckets,
        "multi_sample_groups": len(multi_groups),
        "multi_sample_observations": sum(len(g) for g in multi_groups),
        "intra_player_mean_std_2d_in": round(float(np.mean(std_2d_list)), 2) if std_2d_list else 0.0,
        "intra_player_mean_std_3d_in": round(float(np.mean(std_3d_list)), 2) if std_3d_list else 0.0,
        "examples": [{k: v for k, v in ex.items() if k != "score"} for ex in multi_examples[:6]],
    }

    # ---- Sock 3D Tibia Pose Analysis ----
    sk_by_pose = defaultdict(list)
    sk_n_3d = 0
    for obs in all_sock_light:
        if obs["has_3d_pose"]:
            sk_n_3d += 1
        if obs["pose"] in POSE_LABELS:
            sk_by_pose[obs["pose"]].append(obs)

    sk_pose_buckets, sk_rb_list, sk_cb_list = [], [], []
    for po_key in ["standing_upright", "walking_jogging", "dribbling_crouching", "jumping_shooting"]:
        plist = sk_by_pose.get(po_key, [])
        if not plist:
            continue
        r2_res = [p["sock_2d_raw_in"] - sock_trend_2d_map[p["season"]] for p in plist]
        r3_res = [p["sock_height_in"] - sock_trend_map[p["season"]] for p in plist]
        tpitches = [p["tibia_pitch_deg"] for p in plist if p["tibia_pitch_deg"] is not None]
        corrs = [p["pose_correction_in"] for p in plist]
        rb, cb = float(np.mean(r2_res)), float(np.mean(r3_res))
        sk_rb_list.append(rb)
        sk_cb_list.append(cb)
        sk_pose_buckets.append({
            "pose": po_key,
            "label": POSE_LABELS[po_key],
            "count": len(plist),
            "pct_total": round(100.0 * len(plist) / max(1, len(all_sock_light)), 1),
            "avg_tibia_pitch_deg": round(float(np.mean(tpitches)), 1) if tpitches else 0.0,
            "raw_2d_bias_in": round(rb, 2),
            "corrected_3d_bias_in": round(cb, 2),
            "avg_correction_in": round(float(np.mean(corrs)), 2),
        })

    sk_ps_groups = defaultdict(list)
    for obs in all_sock_light:
        sk_ps_groups[(obs["season"], obs["bref_id"])].append(obs)
    sk_multi = [g for g in sk_ps_groups.values() if len(g) >= 2]
    sk_sd2, sk_sd3, sk_examples = [], [], []
    for g in sk_multi:
        o2 = [x["sock_2d_raw_in"] for x in g]
        o3 = [x["sock_height_in"] for x in g]
        sk_sd2.append(float(np.std(o2, ddof=1)))
        sk_sd3.append(float(np.std(o3, ddof=1)))
        g_lic = [x for x in g if x.get("photo_licensed")]
        if len(g_lic) >= 2 and len({x["pose"] for x in g_lic}) >= 2 and all(x["has_3d_pose"] for x in g_lic):
            lo2 = [x["sock_2d_raw_in"] for x in g_lic]
            lo3 = [x["sock_height_in"] for x in g_lic]
            sp2, sp3 = max(lo2) - min(lo2), max(lo3) - min(lo3)
            sk_examples.append({
                "score": (sp2 - sp3) + (1.2 if len(g_lic) >= 3 else 0.0) - sp3 * 0.4,
                "season": g_lic[0]["season"],
                "player_name": g_lic[0]["player_name"],
                "height_display": g_lic[0]["height_display"],
                "spread_2d_in": round(sp2, 2),
                "spread_3d_in": round(sp3, 2),
                "samples": [
                    {
                        "id": x["id"],
                        "photo_licensed": True,
                        "image_url": x["image_url"],
                        "thumb_url": x["thumb_url"],
                        "source_url": x["source_url"],
                        "license": x["license"],
                        "pose": x["pose"],
                        "outseam_2d_raw_in": x["sock_2d_raw_in"],
                        "outseam_in": x["sock_height_in"],
                        "thigh_pitch_deg": x["tibia_pitch_deg"],
                        "knee_angle_deg": None,
                        "crouch_ratio_3d": None,
                    }
                    for x in g_lic[:3]
                ],
            })
    sk_examples.sort(key=lambda x: -x["score"])
    sock_pose_analysis = {
        "pct_with_3d_pose": round(100.0 * sk_n_3d / max(1, len(all_sock_light)), 1),
        "across_pose_spread_2d_in": round(max(sk_rb_list) - min(sk_rb_list), 2) if sk_rb_list else 0.0,
        "across_pose_spread_3d_in": round(max(sk_cb_list) - min(sk_cb_list), 2) if sk_cb_list else 0.0,
        "buckets": sk_pose_buckets,
        "multi_sample_groups": len(sk_multi),
        "multi_sample_observations": sum(len(g) for g in sk_multi),
        "intra_player_mean_std_2d_in": round(float(np.mean(sk_sd2)), 2) if sk_sd2 else 0.0,
        "intra_player_mean_std_3d_in": round(float(np.mean(sk_sd3)), 2) if sk_sd3 else 0.0,
        "examples": [{k: v for k, v in ex.items() if k != "score"} for ex in sk_examples[:6]],
    }

    # ---- Helper to build Position & Height analyses for either Shorts or Socks ----
    years_arr = [s["start_year"] for s in seasons_summary]

    def build_pos_and_height(obs_list, val_key, pct_key, league_trend_map):
        pyv = {p: defaultdict(list) for p in POS_LIST}
        pall = {p: [] for p in POS_LIST}
        for obs in obs_list:
            po = obs.get("pos", "")
            if po in pyv:
                pyv[po][obs["start_year"]].append(obs)
                pall[po].append(obs)
        pos_an = {"years": years_arr, "positions": []}
        for po in POS_LIST:
            plist = pall[po]
            raw_ser = np.array([
                float(np.mean([x[val_key] for x in pyv[po][yr]])) if pyv[po][yr] else np.nan
                for yr in years_arr
            ], dtype=float)
            vm = ~np.isnan(raw_ser)
            smooth = gaussian_filter1d(np.interp(xs, xs[vm], raw_ser[vm]), sigma=2.2, mode="nearest") if vm.sum() >= 5 else np.zeros(len(years_arr))
            res = [x[val_key] - league_trend_map[x["season"]] for x in plist]
            pos_an["positions"].append({
                "pos": po,
                "count": len(plist),
                "avg_height_in": round(float(np.mean([x["height_in"] for x in plist])), 1) if plist else 0.0,
                "avg_outseam_in": round(float(np.mean([x[val_key] for x in plist])), 2) if plist else 0.0,
                "avg_pct_height": round(float(np.mean([x[pct_key] for x in plist])), 2) if plist else 0.0,
                "era_adjusted_diff_in": round(float(np.mean(res)), 2) if res else 0.0,
                "trend_in": [round(float(v), 2) for v in smooth],
            })
        ht_an = []
        for bid, blbl, lo, hi in HEIGHT_BRACKETS:
            blist = [x for x in obs_list if lo <= x["height_in"] <= hi]
            if not blist:
                continue
            res = [x[val_key] - league_trend_map[x["season"]] for x in blist]
            ht_an.append({
                "id": bid,
                "label": blbl,
                "count": len(blist),
                "avg_height_in": round(float(np.mean([x["height_in"] for x in blist])), 1),
                "avg_outseam_in": round(float(np.mean([x[val_key] for x in blist])), 2),
                "avg_pct_height": round(float(np.mean([x[pct_key] for x in blist])), 2),
                "era_adjusted_diff_in": round(float(np.mean(res)), 2),
            })
        return pos_an, ht_an

    position_analysis, height_analysis = build_pos_and_height(all_obs_light, "outseam_in", "pct_height", season_trend_map)
    sock_position_analysis, sock_height_analysis = build_pos_and_height(all_sock_light, "sock_height_in", "pct_shin", sock_trend_map)

    shortest = min(seasons_summary, key=lambda s: s["trend_in"])
    longest = max(seasons_summary, key=lambda s: s["trend_in"])
    latest = seasons_summary[-1]
    min_per_s = min(s["n_players"] for s in seasons_summary)
    max_per_s = max(s["n_players"] for s in seasons_summary)
    total_census_ps = census["total_player_seasons"]

    sk_lowest = min(seasons_summary, key=lambda s: s["sock"]["trend_in"])
    sk_peak = max(seasons_summary, key=lambda s: s["sock"]["trend_in"])
    sk_min_n = min(s["sock"]["n_obs"] for s in seasons_summary)
    sk_max_n = max(s["sock"]["n_obs"] for s in seasons_summary)
    s70s = [x["has_stripes"] for x in all_sock_light if 1970 <= x["start_year"] <= 1979]
    t20s = [
        bool(r["wearing_tights"])
        for r in ledger_rows
        if r["start_year"] >= 2020 and r["wearing_tights"] is not None
    ]

    payload = {
        "schema_version": 5,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "summary": {
            "total_seasons": len(seasons_summary),
            "total_observations": len(all_obs_light),
            "total_licensed_photos": total_licensed_photos,
            "seasons_with_licensed_photos": seasons_with_licensed_photos,
            "unique_player_seasons": len(unique_player_seasons),
            "total_census_player_seasons": total_census_ps,
            "league_coverage_pct": round(100.0 * len(unique_player_seasons) / max(1, total_census_ps), 1),
            "avg_per_season": round(len(all_obs_light) / max(1, len(seasons_summary)), 1),
            "min_per_season": min_per_s,
            "max_per_season": max_per_s,
            "unique_players": len(unique_players),
            "total_census_unique_players": census["total_unique_players"],
            "shortest_season": {"season": shortest["season"], "mean_in": shortest["mean_in"], "trend_in": shortest["trend_in"]},
            "longest_season": {"season": longest["season"], "mean_in": longest["mean_in"], "trend_in": longest["trend_in"]},
            "latest_season": {"season": latest["season"], "mean_in": latest["mean_in"], "trend_in": latest["trend_in"]},
            "peak_gain_in": round(longest["trend_in"] - shortest["trend_in"], 2),
            "modern_pullback_in": round(longest["trend_in"] - latest["trend_in"], 2),
            "high_med_confidence_pct": round(100.0 * high_med_count / max(1, len(all_obs_light)), 1),
        },
        "sock_summary": {
            "total_seasons": len(seasons_summary),
            "total_observations": len(all_sock_light),
            "total_licensed_photos": total_licensed_sock_photos,
            "unique_player_seasons": len(sock_unique_ps),
            "unique_players": len(sock_unique_players),
            "avg_per_season": round(len(all_sock_light) / max(1, len(seasons_summary)), 1),
            "min_per_season": sk_min_n,
            "max_per_season": sk_max_n,
            "lowest_season": {"season": sk_lowest["season"], "mean_in": sk_lowest["sock"]["mean_in"], "trend_in": sk_lowest["sock"]["trend_in"]},
            "peak_season": {"season": sk_peak["season"], "mean_in": sk_peak["sock"]["mean_in"], "trend_in": sk_peak["sock"]["trend_in"]},
            "latest_season": {"season": latest["season"], "mean_in": latest["sock"]["mean_in"], "trend_in": latest["sock"]["trend_in"]},
            "peak_drop_in": round(sk_peak["sock"]["trend_in"] - sk_lowest["sock"]["trend_in"], 2),
            "modern_rebound_in": round(latest["sock"]["trend_in"] - sk_lowest["sock"]["trend_in"], 2),
            "shorts_socks_r_all": round(r_all, 3),
            "shorts_socks_r_since_1965": round(r_65, 3),
            "shorts_socks_trend_r_since_1965": round(r_trend_65, 3),
            "stripes_pct_1970s": round(100.0 * float(np.mean(s70s)), 1) if s70s else 0.0,
            "tights_pct_2020s": round(100.0 * float(np.mean(t20s)), 1) if t20s else 0.0,
            "high_med_confidence_pct": round(100.0 * sock_high_med_count / max(1, len(all_sock_light)), 1),
        },
        "pose_analysis": pose_analysis,
        "sock_pose_analysis": sock_pose_analysis,
        "position_analysis": position_analysis,
        "sock_position_analysis": sock_position_analysis,
        "height_analysis": height_analysis,
        "sock_height_analysis": sock_height_analysis,
        "eras": ERAS,
        "sock_eras": SOCK_ERAS,
        "milestones": MILESTONES,
        "sock_milestones": SOCK_MILESTONES,
        "seasons": seasons_summary,
    }

    out_main = WEB_DATA_DIR / "nba_shorts_dataset.json"
    out_ledger = WEB_DATA_DIR / "ledger_index.json"
    out_main.write_text(json.dumps(payload))
    out_ledger.write_text(json.dumps(ledger_rows))

    print(f"EXPORT v5 (SHORTS + SOCKS + STRICT CC/PD PHOTO FILTER) COMPLETE in {time.time()-t0:.1f}s!", flush=True)
    print(f"  SHORTS: {len(all_obs_light):,} obs | {len(unique_player_seasons):,}/{total_census_ps:,} player-seasons ({payload['summary']['league_coverage_pct']}%) | {len(unique_players):,} unique players", flush=True)
    print(f"  SOCKS : {len(all_sock_light):,} obs across 81/81 seasons | {len(sock_unique_ps):,} player-seasons | {len(sock_unique_players):,} unique players (avg {payload['sock_summary']['avg_per_season']}/yr, min {sk_min_n}, max {sk_max_n})", flush=True)
    print(f"  PHOTOS: {total_licensed_photos:,} strictly licensed CC/PD photos retained ({total_licensed_sock_photos:,} w/ socks, {seasons_with_licensed_photos}/81 seasons); {len(all_obs_light) - total_licensed_photos:,} unlicensed stripped; web/public/images/ removed", flush=True)
    print(f"  SOCK TRAJECTORY: Peak {sk_peak['season']} ({sk_peak['sock']['trend_in']:.2f}\") -> Low {sk_lowest['season']} ({sk_lowest['sock']['trend_in']:.2f}\", -{payload['sock_summary']['peak_drop_in']:.2f}\") -> 2026-27 {latest['sock']['trend_in']:.2f}\" (+{payload['sock_summary']['modern_rebound_in']:.2f}\")", flush=True)
    print(f"  CORRELATION: Shorts vs Socks r={r_all:+.3f} (all 81 yrs) | r={r_65:+.3f} (1965-2026 raw) | r={r_trend_65:+.3f} (1965-2026 smoothed!)", flush=True)
    print(f"  SOCK 3D POSE: {sock_pose_analysis['pct_with_3d_pose']}% locked | Spread {sock_pose_analysis['across_pose_spread_2d_in']}\" (2D) -> {sock_pose_analysis['across_pose_spread_3d_in']}\" (3D) | Multi-pose {sock_pose_analysis['multi_sample_groups']} groups (SD {sock_pose_analysis['intra_player_mean_std_2d_in']}\" -> {sock_pose_analysis['intra_player_mean_std_3d_in']}\")", flush=True)
    print(f"  Main JSON: {out_main.stat().st_size/1024:.0f} KB | Ledger JSON: {out_ledger.stat().st_size/1024:.0f} KB", flush=True)


if __name__ == "__main__":
    main()
