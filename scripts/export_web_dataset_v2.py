"""
Stage 5 (v2 — 20/year + 3D Pose Telemetry):
Package verified 3D-pose-corrected NBA shorts measurements into `web/public/data/nba_shorts_dataset.json`,
compute rich distribution statistics (IQR, 95% CI, raw 2D vs 3D smoothed trend curves,
per-pose bias breakdown, and same-player multi-pose consistency validation), copy accepted
images to `web/public/images/`, and render visual QA contact sheets.
"""
import datetime
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).parent))
from export_web_dataset import (
    DATA_DIR,
    ERAS,
    MILESTONES,
    QA_DIR,
    WEB_DATA_DIR,
    WEB_IMG_DIR,
    clean_honors,
    draw_annotated_thumbnail,
    era_for_year,
)

RESULTS_V2_PATH = DATA_DIR / "season_results_v2.json"

POSE_LABELS = {
    "standing_upright": "Standing Upright",
    "walking_jogging": "Walking / Jogging",
    "dribbling_crouching": "Dribbling / Crouching",
    "jumping_shooting": "Jumping / Shooting",
}


def main():
    raw_results = json.loads(RESULTS_V2_PATH.read_text())
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if WEB_IMG_DIR.exists():
        shutil.rmtree(WEB_IMG_DIR)
    WEB_IMG_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    seasons_list = []
    all_obs: list[dict] = []
    unique_players = set()
    high_med_count = 0

    for slbl in sorted(raw_results.keys()):
        records = raw_results[slbl]
        start_year = int(slbl[:4])
        end_year = start_year + 1

        # Sort by confidence (high -> medium -> low), then 3D pose presence, then SAM3 score
        conf_rank = {"high": 0, "medium": 1, "low": 2}
        records_sorted = sorted(
            records,
            key=lambda r: (
                conf_rank.get(r["measurement"]["confidence"], 2),
                0 if r["measurement"].get("has_3d_pose") else 1,
                -r.get("sam_scores", {}).get("shorts", 0.0),
            ),
        )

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
            obs = {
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
                "outseam_2d_raw_in": m.get("outseam_2d_raw_in", m["outseam_in"]),
                "pose_correction_in": m.get("pose_correction_in", 0.0),
                "pct_height": m["pct_height"],
                "hem_to_knee_in": m.get("hem_to_knee_in"),
                "scale_method": m["scale_method"],
                "confidence": m["confidence"],
                "pose": qv.get("pose", "standing_upright"),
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
                "overlay": m["overlay"],
            }
            players_out.append(obs)
            all_obs.append(obs)
            unique_players.add(r["player_name"])
            if m["confidence"] in ("high", "medium"):
                high_med_count += 1

        n_s = len(players_out)
        n_uniq = len({p["player_name"] for p in players_out})
        if n_s > 0:
            outs = np.array([p["outseam_in"] for p in players_out], dtype=float)
            outs_2d = np.array([p["outseam_2d_raw_in"] for p in players_out], dtype=float)
            pcts = np.array([p["pct_height"] for p in players_out], dtype=float)
            htks = [p["hem_to_knee_in"] for p in players_out if p["hem_to_knee_in"] is not None]

            mean_in = float(np.mean(outs))
            median_in = float(np.median(outs))
            q25_in = float(np.percentile(outs, 25))
            q75_in = float(np.percentile(outs, 75))
            min_in = float(np.min(outs))
            max_in = float(np.max(outs))
            std_in = float(np.std(outs, ddof=1)) if n_s > 1 else 0.0
            se_in = std_in / np.sqrt(n_s)
            ci95_low = mean_in - 1.96 * se_in
            ci95_high = mean_in + 1.96 * se_in

            mean_2d_in = float(np.mean(outs_2d))
            mean_pct = float(np.mean(pcts))
            mean_htk = float(np.mean(htks)) if htks else None
        else:
            mean_in = median_in = q25_in = q75_in = min_in = max_in = std_in = ci95_low = ci95_high = mean_2d_in = mean_pct = 0.0
            mean_htk = None

        seasons_list.append({
            "season": slbl,
            "start_year": start_year,
            "end_year": end_year,
            "in_progress": (start_year == 2026),
            "era_id": era_for_year(start_year),
            "n_players": n_s,
            "n_unique_players": n_uniq,
            "mean_in": round(mean_in, 2),
            "median_in": round(median_in, 2),
            "q25_in": round(q25_in, 2),
            "q75_in": round(q75_in, 2),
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
            "players": players_out,
        })

    # Smooth trend curves (sigma = 1.8 yrs — tighter sigma now that n=20/yr gives much lower annual noise!)
    means = np.array([s["mean_in"] for s in seasons_list], dtype=float)
    means_2d = np.array([s["mean_2d_raw_in"] for s in seasons_list], dtype=float)
    pcts = np.array([s["mean_pct_height"] for s in seasons_list], dtype=float)
    htks_raw = np.array([s["mean_hem_to_knee_in"] if s["mean_hem_to_knee_in"] is not None else np.nan for s in seasons_list], dtype=float)
    valid_mask = ~np.isnan(htks_raw)
    if valid_mask.any():
        xs = np.arange(len(htks_raw))
        trend_htks = gaussian_filter1d(np.interp(xs, xs[valid_mask], htks_raw[valid_mask]), sigma=1.8, mode="nearest")
    else:
        trend_htks = np.zeros_like(means)

    trend_in = gaussian_filter1d(means, sigma=1.8, mode="nearest")
    trend_2d_in = gaussian_filter1d(means_2d, sigma=1.8, mode="nearest")
    trend_pct = gaussian_filter1d(pcts, sigma=1.8, mode="nearest")

    season_trend_map = {}
    season_trend_2d_map = {}
    for i, s in enumerate(seasons_list):
        s["trend_in"] = round(float(trend_in[i]), 2)
        s["trend_2d_raw_in"] = round(float(trend_2d_in[i]), 2)
        s["trend_cm"] = round(float(trend_in[i] * 2.54), 1)
        s["trend_pct_height"] = round(float(trend_pct[i]), 2)
        s["trend_hem_to_knee_in"] = round(float(trend_htks[i]), 2)
        season_trend_map[s["season"]] = s["trend_in"]
        season_trend_2d_map[s["season"]] = s["trend_2d_raw_in"]

    # ---- Compute Pose-Normalization Validation Metrics ----
    by_pose = defaultdict(list)
    n_with_3d = 0
    for obs in all_obs:
        if obs["has_3d_pose"]:
            n_with_3d += 1
        po = obs["pose"]
        if po in POSE_LABELS:
            by_pose[po].append(obs)

    pose_buckets = []
    raw_biases, cor_biases = [], []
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

        rb = float(np.mean(r2_res))
        cb = float(np.mean(r3_res))
        raw_biases.append(rb)
        cor_biases.append(cb)
        pose_buckets.append({
            "pose": po_key,
            "label": POSE_LABELS[po_key],
            "count": len(plist),
            "pct_total": round(100.0 * len(plist) / max(1, len(all_obs)), 1),
            "avg_thigh_pitch_deg": round(float(np.mean(pitches)), 1) if pitches else 0.0,
            "avg_torso_pitch_deg": round(float(np.mean(tpitches)), 1) if tpitches else 0.0,
            "avg_knee_angle_deg": round(float(np.mean(knees)), 1) if knees else 160.0,
            "avg_crouch_ratio": round(float(np.mean(crouches)), 3) if crouches else 0.98,
            "raw_2d_bias_in": round(rb, 2),
            "corrected_3d_bias_in": round(cb, 2),
            "avg_correction_in": round(float(np.mean(corrs)), 2),
        })

    # Same-player, same-season multi-pose consistency validation
    player_season_groups = defaultdict(list)
    for obs in all_obs:
        player_season_groups[(obs["season"], obs["player_name"])].append(obs)

    multi_groups = [g for g in player_season_groups.values() if len(g) >= 2]
    std_2d_list, std_3d_list = [], []
    multi_examples = []
    for g in multi_groups:
        o2 = [x["outseam_2d_raw_in"] for x in g]
        o3 = [x["outseam_in"] for x in g]
        s2 = float(np.std(o2, ddof=1))
        s3 = float(np.std(o3, ddof=1))
        std_2d_list.append(s2)
        std_3d_list.append(s3)
        # Prefer diverse-pose, high-profile examples where 3D correction tightened spread!
        uniq_poses = len({x["pose"] for x in g})
        if uniq_poses >= 2 and all(x["has_3d_pose"] for x in g):
            sp2 = max(o2) - min(o2)
            sp3 = max(o3) - min(o3)
            multi_examples.append({
                "score": (sp2 - sp3) + (1.5 if len(g) >= 3 else 0.0) - sp3 * 0.4,
                "season": g[0]["season"],
                "player_name": g[0]["player_name"],
                "height_display": g[0]["height_display"],
                "spread_2d_in": round(sp2, 2),
                "spread_3d_in": round(sp3, 2),
                "samples": [
                    {
                        "id": x["id"],
                        "image_url": x["image_url"],
                        "pose": x["pose"],
                        "outseam_2d_raw_in": x["outseam_2d_raw_in"],
                        "outseam_in": x["outseam_in"],
                        "thigh_pitch_deg": x["thigh_pitch_deg"],
                        "knee_angle_deg": x["knee_angle_deg"],
                        "crouch_ratio_3d": x["crouch_ratio_3d"],
                    }
                    for x in g[:3]
                ],
            })

    multi_examples.sort(key=lambda x: -x["score"])
    clean_examples = [{k: v for k, v in ex.items() if k != "score"} for ex in multi_examples[:6]]

    pose_analysis = {
        "pct_with_3d_pose": round(100.0 * n_with_3d / max(1, len(all_obs)), 1),
        "across_pose_spread_2d_in": round(max(raw_biases) - min(raw_biases), 2) if raw_biases else 0.0,
        "across_pose_spread_3d_in": round(max(cor_biases) - min(cor_biases), 2) if cor_biases else 0.0,
        "buckets": pose_buckets,
        "multi_sample_groups": len(multi_groups),
        "multi_sample_observations": sum(len(g) for g in multi_groups),
        "intra_player_mean_std_2d_in": round(float(np.mean(std_2d_list)), 2) if std_2d_list else 0.0,
        "intra_player_mean_std_3d_in": round(float(np.mean(std_3d_list)), 2) if std_3d_list else 0.0,
        "examples": clean_examples,
    }

    shortest = min(seasons_list, key=lambda s: s["trend_in"])
    longest = max(seasons_list, key=lambda s: s["trend_in"])
    latest = seasons_list[-1]
    min_per_s = min(s["n_players"] for s in seasons_list)

    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "summary": {
            "total_seasons": len(seasons_list),
            "total_observations": len(all_obs),
            "avg_per_season": round(len(all_obs) / max(1, len(seasons_list)), 1),
            "min_per_season": min_per_s,
            "unique_players": len(unique_players),
            "shortest_season": {"season": shortest["season"], "mean_in": shortest["mean_in"], "trend_in": shortest["trend_in"]},
            "longest_season": {"season": longest["season"], "mean_in": longest["mean_in"], "trend_in": longest["trend_in"]},
            "latest_season": {"season": latest["season"], "mean_in": latest["mean_in"], "trend_in": latest["trend_in"]},
            "peak_gain_in": round(longest["trend_in"] - shortest["trend_in"], 2),
            "modern_pullback_in": round(longest["trend_in"] - latest["trend_in"], 2),
            "high_med_confidence_pct": round(100.0 * high_med_count / max(1, len(all_obs)), 1),
        },
        "pose_analysis": pose_analysis,
        "eras": ERAS,
        "milestones": MILESTONES,
        "seasons": seasons_list,
    }

    out_path = WEB_DATA_DIR / "nba_shorts_dataset.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Exported v2 dataset {out_path}: {len(all_obs)} observations across {len(seasons_list)} seasons ({len(unique_players)} unique players, avg={payload['summary']['avg_per_season']}/yr, min={min_per_s}/yr)")
    print(f"  Shortest trend: {shortest['season']} ({shortest['trend_in']:.2f}\") | Peak: {longest['season']} ({longest['trend_in']:.2f}\") | Latest {latest['season']}: {latest['trend_in']:.2f}\"")
    print(f"  3D Pose locked: {pose_analysis['pct_with_3d_pose']}% | Cross-pose spread: {pose_analysis['across_pose_spread_2d_in']}\" (2D) -> {pose_analysis['across_pose_spread_3d_in']}\" (3D)")
    print(f"  Same-player multi-pose groups: {pose_analysis['multi_sample_groups']} | Intra-player SD: {pose_analysis['intra_player_mean_std_2d_in']}\" (2D) -> {pose_analysis['intra_player_mean_std_3d_in']}\" (3D)")

    # Render QA contact sheets across decades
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
            except Exception:
                pass
        sheet_path = QA_DIR / f"qa_v2_sheet_{sheet_idx}.jpg"
        sheet.save(sheet_path, quality=88)
        print(f"  Saved {sheet_path}")


if __name__ == "__main__":
    main()
