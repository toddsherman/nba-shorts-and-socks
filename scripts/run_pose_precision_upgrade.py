"""
Full-Dataset Pixel-Exact Precision Upgrade Pipeline (v5 Pose Ensemble):
Upgrades BOTH Shorts (3,698 photos) and Sock Height (all non-cropped, non-blended-tights
photos + rescuing ~300 previously dropped Apple-Vision leg-joint photos) using:
  - Pixel-exact SAM3.1-Multiplex-BF16-MLX masks ("person" + "basketball shorts", "sock" + "shoe")
  - ViTPose+ Huge + RTMW3D-X 2D consensus skeleton (cached in rtmw_vitpose_cache)
  - Sign-aligned 50/50 3D ensemble (Apple Vision 3D + RTMW3D-X metric depth) for shorts
  - RTMW3D-X metric 3D tibia pitch (100% 3D lock) for socks
  - Strict zero-tolerance blended-tights exclusion preserved intact

Writes to non-destructive staging tables (`shorts_rtmw_upgrade`, `sock_rtmw_upgrade`)
so we can verify exact before/after metrics and visual QA sheets BEFORE promoting!
"""
import argparse
import json
import math
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sam3_fast import SAM3Fast
from measure_shorts_3d import measure_shorts_pose_aware
from measure_socks_3d import get_lower_crop_box, measure_socks_pose_aware
from pose_ensemble import build_shorts_pose_ensemble, extract_sock_leg_joints_and_3d_tibia

DB_PATH = Path("data/v3_cache.sqlite")
SAM3_PATH = "/Users/toddsherman/Local Models/SAM3.1-Multiplex-BF16-MLX"


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1])) + max(1.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(1.0, ua)


def init_staging_tables(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS shorts_rtmw_upgrade (
            obs_key TEXT PRIMARY KEY,
            passed INTEGER,
            pose_source TEXT,
            result_json TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sock_rtmw_upgrade (
            obs_key TEXT PRIMARY KEY,
            season TEXT,
            player_name TEXT,
            passed INTEGER,
            result_json TEXT
        )
    """)
    conn.commit()


def stage_shorts(conn: sqlite3.Connection, sam: SAM3Fast):
    done = {r[0] for r in conn.execute("SELECT obs_key FROM shorts_rtmw_upgrade").fetchall()}
    rows = conn.execute("""
        SELECT v.obs_key, v.local_path, v.record_json, p.pose_json, r.pose_json
        FROM verified_obs v
        LEFT JOIN sock_pose3d_cache p ON v.obs_key = p.obs_key
        JOIN rtmw_vitpose_cache r ON v.obs_key = r.obs_key
        ORDER BY v.obs_key
    """).fetchall()

    todo = [row for row in rows if row[0] not in done]
    print(f"\n[Stage 1: Shorts SAM3Fast + Pose Ensemble] Total={len(rows):,} | Done={len(done):,} | To run={len(todo):,}", flush=True)
    if not todo:
        return

    t0 = time.time()
    n_pass = 0
    n_3d = 0
    sources = Counter()
    fail_reasons = Counter()
    buf = []

    for idx, (okey, lp, rj, pj, rvj) in enumerate(todo, 1):
        rec = json.loads(rj)
        av_p3 = (json.loads(pj) if pj else {}).get("pose3d")
        rv = json.loads(rvj)
        m_orig = rec["measurement"]
        ov = m_orig["overlay"]
        q = rec.get("qwen_verdict", {})

        try:
            with Image.open(lp) as im:
                im = im.convert("RGB")
                W, H = im.size
                c1000 = ov["crop_box_1000"]
                cx0 = max(0, int(round(c1000[0] * W / 1000.0)))
                cy0 = max(0, int(round(c1000[1] * H / 1000.0)))
                cx1 = min(W, int(round(c1000[2] * W / 1000.0)))
                cy1 = min(H, int(round(c1000[3] * H / 1000.0)))
                crop_box = (cx0, cy0, cx1, cy1)
                cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
                crop = im.crop(crop_box)
        except Exception as e:
            fail_reasons["io_error"] += 1
            buf.append((okey, 0, "io_error", json.dumps({"rejected": f"io_error:{e}"})))
            continue

        # Target person box hint inside crop
        pbox1000 = q.get("target_person_box_1000")
        q_pbox_crop = None
        if pbox1000 and len(pbox1000) == 4:
            q_pbox_crop = [
                pbox1000[0] / 1000.0 * W - cx0,
                pbox1000[1] / 1000.0 * H - cy0,
                pbox1000[2] / 1000.0 * W - cx0,
                pbox1000[3] / 1000.0 * H - cy0,
            ]

        # Build consensus 2D joints first (needed for crisp hip anchor during shorts selection!)
        j2_pre, _, _ = build_shorts_pose_ensemble(rv, None, crop_box, None, rec["height_in"], rec["start_year"])
        mid_hip = None
        if "left_hip" in j2_pre and "right_hip" in j2_pre:
            mid_hip = (0.5 * (j2_pre["left_hip"][0] + j2_pre["right_hip"][0]), 0.5 * (j2_pre["left_hip"][1] + j2_pre["right_hip"][1]))
        elif "root" in j2_pre:
            mid_hip = (j2_pre["root"][0], j2_pre["root"][1])

        # Encode crop ONCE and decode BOTH "person" and "basketball shorts"/"shorts"
        enc = sam.encode_image(crop)

        person_mask = None
        person_score = 0.0
        try:
            p_boxes, p_scores, p_masks = sam.decode_prompt(enc, "person", score_threshold=0.25, return_masks=True)
            if len(p_boxes) > 0:
                best_i, best_val = 0, -1.0
                for i, b in enumerate(p_boxes):
                    sc = float(p_scores[i])
                    if q_pbox_crop is not None:
                        val = 0.7 * box_iou(b.tolist(), q_pbox_crop) + 0.3 * sc
                    else:
                        # Prefer person mask containing consensus mid_hip
                        in_h = 0.5 if (mid_hip and b[0] <= mid_hip[0] <= b[2] and b[1] <= mid_hip[1] <= b[3]) else 0.0
                        val = in_h + 0.5 * sc
                    if val > best_val:
                        best_val, best_i = val, i
                if best_val > 0.2:
                    person_mask = p_masks[best_i]
                    person_score = float(p_scores[best_i])
        except Exception:
            pass

        p_top, p_bot = 0.0, float(ch)
        if person_mask is not None and person_mask.sum() > 200:
            pys = np.where(person_mask)[0]
            p_top, p_bot = float(np.percentile(pys, 1)), float(np.percentile(pys, 99))
        p_span = max(1.0, p_bot - p_top)

        # Anchor shorts mask near consensus mid_hip AND previous verified shorts box
        sbox1000_prev = ov.get("shorts_box_1000")
        prev_sbox_crop = None
        if sbox1000_prev and len(sbox1000_prev) == 4:
            prev_sbox_crop = [
                sbox1000_prev[0] / 1000.0 * W - cx0,
                sbox1000_prev[1] / 1000.0 * H - cy0,
                sbox1000_prev[2] / 1000.0 * W - cx0,
                sbox1000_prev[3] / 1000.0 * H - cy0,
            ]

        shorts_mask = None
        shorts_score = 0.0
        for sprompt in ("basketball shorts", "shorts"):
            try:
                s_boxes, s_scores, s_masks = sam.decode_prompt(enc, sprompt, score_threshold=0.25, return_masks=True)
                if len(s_boxes) > 0:
                    best_i, best_rank = -1, -1.0
                    for i, b in enumerate(s_boxes):
                        sc = float(s_scores[i])
                        m = s_masks[i]
                        m_area = int(m.sum())
                        if m_area < 75:
                            continue
                        if person_mask is not None:
                            in_person = float((m & person_mask).sum()) / m_area
                            if in_person < 0.40:
                                continue
                        else:
                            in_person = 0.75
                        mys = np.where(m)[0]
                        rel_y = (float(mys.mean()) - p_top) / p_span
                        if not (0.24 <= rel_y <= 0.88):
                            continue
                        hip_bonus = 0.0
                        if mid_hip is not None:
                            hx, hy = mid_hip
                            bx1, by1, bx2, by2 = b.tolist()
                            dx = max(0.0, bx1 - hx, hx - bx2)
                            dy = max(0.0, by1 - hy, hy - by2)
                            hdist = math.hypot(dx, dy)
                            if hdist <= 0.25 * p_span:
                                hip_bonus = 0.65 - (hdist / (0.25 * p_span)) * 0.25
                            else:
                                continue
                        iou_bonus = 0.35 * box_iou(b.tolist(), prev_sbox_crop) if prev_sbox_crop is not None else 0.0
                        rank = sc + 0.4 * in_person + hip_bonus + iou_bonus
                        if rank > best_rank:
                            best_rank = rank
                            best_i = i
                    if best_i >= 0:
                        shorts_mask = s_masks[best_i]
                        shorts_score = float(s_scores[best_i])
                        break
            except Exception:
                pass

        if shorts_mask is None:
            fail_reasons["no_shorts_mask"] += 1
            buf.append((okey, 0, "no_mask", json.dumps({"rejected": "no_shorts_mask"})))
        else:
            ys, xs = np.where(shorts_mask > 0)
            if len(ys) < 60:
                fail_reasons["tiny_shorts_mask"] += 1
                buf.append((okey, 0, "tiny_mask", json.dumps({"rejected": "tiny_shorts_mask"})))
            else:
                sbox_crop = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
                j2_c, p3_ens, p_src = build_shorts_pose_ensemble(
                    rv, av_p3, crop_box, sbox_crop, rec["height_in"], rec["start_year"], w_av=0.50
                )
                meas = measure_shorts_pose_aware(
                    shorts_mask=shorts_mask,
                    person_mask=person_mask,
                    joints_2d=j2_c,
                    pose3d_raw=p3_ens,
                    qwen=q,
                    crop_box=crop_box,
                    full_w=W,
                    full_h=H,
                    height_in=rec["height_in"],
                    start_year=rec["start_year"],
                )
                if meas and meas.get("qa_passed"):
                    meas["pose_source"] = p_src
                    meas["sam_person_score"] = round(person_score, 3)
                    meas["sam_shorts_score"] = round(shorts_score, 3)
                    n_pass += 1
                    if meas.get("has_3d_pose"):
                        n_3d += 1
                    sources[p_src] += 1
                    buf.append((okey, 1, p_src, json.dumps(meas)))
                else:
                    r_tag = "none" if meas is None else (",".join(meas.get("qa_flags") or ["qa_fail"]))
                    fail_reasons[r_tag.split(":")[0]] += 1
                    buf.append((okey, 0, p_src, json.dumps({"rejected": r_tag, "meas": meas})))

        if len(buf) >= 100 or idx == len(todo):
            conn.executemany(
                "INSERT OR REPLACE INTO shorts_rtmw_upgrade(obs_key, passed, pose_source, result_json) VALUES (?,?,?,?)",
                buf,
            )
            conn.commit()
            buf.clear()
            if idx % 200 == 0 or idx == len(todo):
                dt = max(0.1, time.time() - t0)
                print(
                    f"  Shorts [{idx:,}/{len(todo):,}] {idx/dt:.2f} img/s | pass={n_pass:,} ({100*n_pass/idx:.1f}%) "
                    f"| 3D={100*n_3d/max(1,n_pass):.1f}% | src={dict(sources)} | top_fail={fail_reasons.most_common(3)}",
                    flush=True,
                )
                mx.clear_cache()

    print(f"[Stage 1: Shorts] Complete in {time.time()-t0:.1f}s! Passed={n_pass:,}/{len(todo):,}", flush=True)


def stage_socks(conn: sqlite3.Connection, sam: SAM3Fast):
    done = {r[0] for r in conn.execute("SELECT obs_key FROM sock_rtmw_upgrade").fetchall()}
    qwen_map = {k: json.loads(v) for k, v in conn.execute("SELECT obs_key, qwen_json FROM sock_qwen_cache").fetchall()}
    rtm_map = {k: json.loads(v) for k, v in conn.execute("SELECT obs_key, pose_json FROM rtmw_vitpose_cache").fetchall()}
    # Use upgraded shorts px_per_inch where passed, else fall back to original verified_obs px_per_inch
    up_shorts = {}
    for ok, passed, rj in conn.execute("SELECT obs_key, passed, result_json FROM shorts_rtmw_upgrade").fetchall():
        if passed:
            up_shorts[ok] = json.loads(rj)

    rows = conn.execute(
        "SELECT obs_key, season, player_name, local_path, record_json FROM verified_obs ORDER BY obs_key"
    ).fetchall()

    todo = [r for r in rows if r[0] not in done]
    sam_todo = []
    fast_rej = []
    for r in todo:
        okey, season, pname, lp, rj = r
        qs = qwen_map.get(okey) or {}
        vis = qs.get("sock_visibility", "clear_cuff")
        if vis == "occluded_or_cropped":
            fast_rej.append((okey, season, pname, 0, json.dumps({"rejected": "vlm_cropped_or_occluded", "qwen_sock": qs})))
        elif qs.get("tights_hide_cuff") or vis == "blended_with_tights":
            # Strictly preserve unconditional zero-tolerance exclusion of blended compression tights!
            fast_rej.append((okey, season, pname, 0, json.dumps({"rejected": "tights_hide_cuff", "qwen_sock": qs})))
        else:
            sam_todo.append(r)

    if fast_rej:
        conn.executemany(
            "INSERT OR REPLACE INTO sock_rtmw_upgrade(obs_key, season, player_name, passed, result_json) VALUES (?,?,?,?,?)",
            fast_rej,
        )
        conn.commit()

    print(
        f"\n[Stage 2: Socks SAM3Fast + Consensus/RTMW3D] Total={len(rows):,} | Done={len(done):,} "
        f"| Fast-rejected={len(fast_rej):,} (cropped/tights) | To run SAM3Fast={len(sam_todo):,}",
        flush=True,
    )
    if not sam_todo:
        return

    t0 = time.time()
    n_pass = 0
    n_3d = 0
    rej_reasons = Counter()
    buf = []

    for idx, (okey, season, pname, lp, rj) in enumerate(sam_todo, 1):
        rec = json.loads(rj)
        qs = qwen_map.get(okey) or {}
        rv = rtm_map.get(okey)
        if not rv:
            rej_reasons["no_rtmw_cache"] += 1
            buf.append((okey, season, pname, 0, json.dumps({"rejected": "no_rtmw_cache", "qwen_sock": qs})))
            continue

        try:
            with Image.open(lp) as im:
                im = im.convert("RGB")
                W, H = im.size
                lbox, _ = get_lower_crop_box(rec, W, H)
                im_low = im.crop(lbox)
        except Exception as e:
            rej_reasons["io_error"] += 1
            buf.append((okey, season, pname, 0, json.dumps({"rejected": f"io_error:{e}", "qwen_sock": qs})))
            continue

        ppi = up_shorts[okey]["px_per_inch"] if okey in up_shorts else rec["measurement"]["px_per_inch"]
        leg_joints, tibia_pitches, has_3d = extract_sock_leg_joints_and_3d_tibia(rv, lbox, ppi)

        if not leg_joints:
            rej_reasons["no_leg_joints"] += 1
            buf.append((okey, season, pname, 0, json.dumps({"rejected": "no_leg_joints", "qwen_sock": qs})))
            continue

        enc = sam.encode_image(im_low)
        _, sock_sc, sock_m = sam.decode_prompt(enc, "sock", score_threshold=0.25, return_masks=True)
        _, shoe_sc, shoe_m = sam.decode_prompt(enc, "shoe", score_threshold=0.25, return_masks=True)

        res = measure_socks_pose_aware(
            sock_m, sock_sc, shoe_m, shoe_sc,
            leg_joints, tibia_pitches,
            ppi, rec["height_in"], rec["start_year"],
            qs, lbox, W, H,
            rec.get("qwen_verdict", {}).get("pose", "standing_upright"),
            has_3d,
        )
        if res and res.get("qa_passed"):
            n_pass += 1
            if res.get("has_3d_pose"):
                n_3d += 1
            res["qwen_sock"] = qs
            res["pose_source"] = "consensus_vitpose_rtmw3d"
            buf.append((okey, season, pname, 1, json.dumps(res)))
        else:
            r_str = res.get("rejected", "unknown") if res else "none"
            rej_reasons[r_str] += 1
            buf.append((okey, season, pname, 0, json.dumps({"rejected": r_str, "qwen_sock": qs})))

        if len(buf) >= 100 or idx == len(sam_todo):
            conn.executemany(
                "INSERT OR REPLACE INTO sock_rtmw_upgrade(obs_key, season, player_name, passed, result_json) VALUES (?,?,?,?,?)",
                buf,
            )
            conn.commit()
            buf.clear()
            if idx % 200 == 0 or idx == len(sam_todo):
                dt = max(0.1, time.time() - t0)
                print(
                    f"  Socks [{idx:,}/{len(sam_todo):,}] {idx/dt:.2f} img/s | pass={n_pass:,} ({100*n_pass/idx:.1f}%) "
                    f"| 3D={100*n_3d/max(1,n_pass):.1f}% | top_rej={rej_reasons.most_common(4)}",
                    flush=True,
                )
                mx.clear_cache()

    print(f"[Stage 2: Socks] Complete in {time.time()-t0:.1f}s! Passed={n_pass:,}/{len(sam_todo):,}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["shorts", "socks", "all"], default="all")
    args = ap.parse_args()

    conn = sqlite3.connect(DB_PATH)
    init_staging_tables(conn)

    t0 = time.time()
    print(f"Loading SAM3Fast from {SAM3_PATH}...", flush=True)
    sam = SAM3Fast(SAM3_PATH, score_threshold=0.25)
    print(f"  Loaded SAM3Fast in {time.time()-t0:.1f}s", flush=True)

    if args.stage in ("shorts", "all"):
        stage_shorts(conn, sam)
    if args.stage in ("socks", "all"):
        stage_socks(conn, sam)

    s_pass = conn.execute("SELECT COUNT(*) FROM shorts_rtmw_upgrade WHERE passed=1").fetchone()[0]
    k_pass = conn.execute("SELECT COUNT(*) FROM sock_rtmw_upgrade WHERE passed=1").fetchone()[0]
    k_seas = conn.execute("SELECT COUNT(DISTINCT season) FROM sock_rtmw_upgrade WHERE passed=1").fetchone()[0]
    print(f"\nSTAGING SUMMARY: Shorts passed={s_pass:,}/3,698 | Socks passed={k_pass:,} across {k_seas}/81 seasons!", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
