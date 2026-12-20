"""
3D-Pose-Aware NBA Sock Height Measurement Engine (v2).
Combines:
  - SAM3.1-Multiplex-BF16-MLX pixel masks ("sock" + "shoe") on zoomed lower-body crop
  - Collapsed-profile-leg guard + Voronoi two-leg assignment + ankle-anchored connected
    component filtering (eliminates crossed-leg bleed, knee pads, floating calf bands,
    and background players)
  - Native macOS Vision 3D Human Body Pose (camera-space left_tibia_pitch_deg / right_tibia_pitch_deg)
  - Qwen4-35B-A3B-8bit semantic sock audit (catches blended full-length tights, calf sleeves,
    cropped ankles, true bare-shin no-show socks, and classic striped tube socks)
  - Known official player heights (adjusting for post-2019 barefoot vs pre-2019 in-shoe listings)
"""
import math
import numpy as np
import cv2


def get_lower_crop_box(rec: dict, W: int, H: int) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    ov = rec.get("measurement", {}).get("overlay", {})
    c1000 = ov.get("crop_box_1000", [0, 0, 1000, 1000])
    cx0 = max(0, int(round(c1000[0] * W / 1000.0)))
    cy0 = max(0, int(round(c1000[1] * H / 1000.0)))
    cx1 = min(W, int(round(c1000[2] * W / 1000.0)))
    cy1 = min(H, int(round(c1000[3] * H / 1000.0)))
    waist_y1000 = ov.get("waist_y_1000")
    if waist_y1000 is not None:
        ly0 = max(cy0, int(round((waist_y1000 - 30) * H / 1000.0)))
    else:
        ly0 = cy0 + int(0.35 * (cy1 - cy0))
    if cy1 - ly0 < 120:
        ly0 = max(0, cy1 - max(120, int(0.6 * (cy1 - cy0))))
    return (cx0, ly0, cx1, cy1), (cx0, cy0, cx1, cy1)


def seg_dist_points(xs: np.ndarray, ys: np.ndarray, ax: float, ay: float, kx: float, ky: float) -> np.ndarray:
    dx, dy = kx - ax, ky - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-6:
        return np.hypot(xs - ax, ys - ay)
    t = np.clip(((xs - ax) * dx + (ys - ay) * dy) / L2, 0.0, 1.0)
    px = ax + t * dx
    py = ay + t * dy
    return np.hypot(xs - px, ys - py)


def mask_to_polygon_1000(mask_crop: np.ndarray, crop_box: tuple[int, int, int, int], full_w: int, full_h: int) -> list[list[int]]:
    x0, y0, _, _ = crop_box
    u8 = (mask_crop.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    eps = 0.015 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, eps, True)
    poly = []
    for pt in approx.reshape(-1, 2):
        fx = int(round((pt[0] + x0) / full_w * 1000))
        fy = int(round((pt[1] + y0) / full_h * 1000))
        poly.append([max(0, min(1000, fx)), max(0, min(1000, fy))])
    return poly


def build_voronoi_leg_masks(
    shape_hw: tuple[int, int],
    leg_geom: dict[str, tuple[tuple[float, float], tuple[float, float]]],
) -> dict[str, np.ndarray]:
    H, W = shape_hw
    sides = list(leg_geom.keys())
    if len(sides) <= 1:
        return {s: np.ones((H, W), dtype=bool) for s in sides}
    yy, xx = np.mgrid[0:H, 0:W]
    d = {}
    for s, (kxy, axy) in leg_geom.items():
        d[s] = seg_dist_points(xx.astype(np.float32), yy.astype(np.float32), axy[0], axy[1], kxy[0], kxy[1])
    return {
        "left": d["left"] <= d["right"] + 2.0,
        "right": d["right"] <= d["left"] + 2.0,
    }


def measure_socks_pose_aware(
    sock_masks: np.ndarray,
    sock_scores: np.ndarray,
    shoe_masks: np.ndarray,
    shoe_scores: np.ndarray,
    leg_joints: dict[str, tuple[tuple[float, float], tuple[float, float]]],
    tibia_pitches: dict[str, float | None],
    px_per_inch: float,
    height_in: float,
    start_year: int,
    qwen_sock: dict,
    lower_box: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
    pose_label: str = "standing_upright",
    has_3d_pose: bool = False,
) -> dict | None:
    lx0, ly0, lx1, ly1 = lower_box
    lw, lh = lx1 - lx0, ly1 - ly0
    if lw < 20 or lh < 40:
        return {"rejected": "tiny_crop"}

    vis = qwen_sock.get("sock_visibility", "clear_cuff")
    if vis == "occluded_or_cropped":
        return {"rejected": "vlm_cropped_or_occluded"}
    # Strictly reject same-color blended full-length compression pants/tights where cuff boundary is hidden
    if qwen_sock.get("tights_hide_cuff") or vis == "blended_with_tights":
        return {"rejected": "tights_hide_cuff"}

    barefoot_h = height_in if start_year >= 2019 else (height_in - 1.25)
    tibia_in_anat = 0.246 * barefoot_h

    # Step 1: Filter valid anatomical shins
    valid_legs = {}
    for side, (kxy, axy) in leg_joints.items():
        kx, ky = kxy
        ax, ay = axy
        L_shin = math.hypot(kx - ax, ky - ay)
        tp = tibia_pitches.get(side)
        if L_shin < 30.0:
            continue
        if ay >= lh - 4 or ay < 4 or ax < 1 or ax > lw - 1:
            continue
        if tp is not None and tp > 54.0:
            continue
        cos_tib = max(0.58, min(1.0, math.cos(math.radians(tp)))) if tp is not None else 0.965
        est_shin_in = L_shin / max(0.5, px_per_inch * cos_tib)
        shin_ratio = est_shin_in / tibia_in_anat
        if shin_ratio < 0.45 or shin_ratio > 1.72:
            continue
        valid_legs[side] = (kxy, axy, L_shin, tp, cos_tib, shin_ratio)

    # Collapsed-profile-leg guard (fixes Dolph Schayes where occluded back knee drops onto front shin!)
    if "left" in valid_legs and "right" in valid_legs:
        lk, la, lL, _, _, lsr = valid_legs["left"]
        rk, ra, rL, _, _, rsr = valid_legs["right"]
        ankle_dist = math.hypot(la[0] - ra[0], la[1] - ra[1])
        maxL = max(lL, rL)
        if ankle_dist < 0.25 * maxL and min(lL, rL) < 0.75 * maxL:
            # Drop the squished duplicate leg whose shin ratio is farther from 1.0
            if abs(lsr - 1.0) > abs(rsr - 1.0):
                del valid_legs["left"]
            else:
                del valid_legs["right"]

    if not valid_legs:
        return {"rejected": "no_valid_shin_geometry"}

    voronoi = build_voronoi_leg_masks((lh, lw), {s: (v[0], v[1]) for s, v in valid_legs.items()})

    # Filter SAM3 sock masks by relative confidence so low-confidence hallucinations never beat crisp detections
    if len(sock_scores) > 0:
        max_sc = float(np.max(sock_scores))
        min_keep_sc = max(0.28, 0.58 * max_sc)
        keep_idx = [i for i in range(len(sock_scores)) if sock_scores[i] >= min_keep_sc]
        keep_idx.sort(key=lambda i: float(sock_scores[i]), reverse=True)
        filt_sock_masks = [sock_masks[i] for i in keep_idx]
        filt_sock_scores = [float(sock_scores[i]) for i in keep_idx]
    else:
        filt_sock_masks, filt_sock_scores = [], []

    if len(shoe_scores) > 0:
        s_idx = sorted(range(len(shoe_scores)), key=lambda i: float(shoe_scores[i]), reverse=True)
        filt_shoe_masks = [shoe_masks[i] for i in s_idx]
        filt_shoe_scores = [float(shoe_scores[i]) for i in s_idx]
    else:
        filt_shoe_masks, filt_shoe_scores = [], []

    leg_results = {}
    for side, (kxy, axy, L_shin, tp, cos_tib, shin_ratio) in valid_legs.items():
        kx, ky = kxy
        ax, ay = axy
        ux, uy = (kx - ax) / L_shin, (ky - ay) / L_shin
        nx, ny = -uy, ux
        vor = voronoi[side]

        # Match shoe mask around this ankle
        shoe_top_t = None
        best_shoe_mask = None
        best_shoe_d = 1e9
        for sm, ssc in zip(filt_shoe_masks, filt_shoe_scores):
            m_loc = sm & vor
            ys, xs = np.where(m_loc)
            if len(ys) < 16:
                continue
            vx, vy = xs - ax, ys - ay
            t_vals = vx * ux + vy * uy
            p_vals = np.abs(vx * nx + vy * ny)
            near = (t_vals >= -0.48 * L_shin) & (t_vals <= 0.32 * L_shin) & (p_vals <= 0.44 * L_shin)
            if near.sum() < 12:
                continue
            med_d = float(np.median(np.hypot(vx[near], vy[near])))
            if med_d < best_shoe_d:
                best_shoe_d = med_d
                best_shoe_mask = m_loc
                axis_near = (p_vals <= 0.24 * L_shin) & (t_vals >= -0.35 * L_shin) & (t_vals <= 0.35 * L_shin)
                shoe_top_t = float(np.percentile(t_vals[axis_near], 92)) if axis_near.sum() >= 6 else float(np.percentile(t_vals[near], 92))

        # Match highest-confidence ankle-anchored sock component on THIS leg
        best_comp = None
        best_comp_ts = None
        best_sock_sc = 0.0
        best_rank = -1.0

        for sm, ssc in zip(filt_sock_masks, filt_sock_scores):
            m_vor = sm & vor
            ys, xs = np.where(m_vor)
            if len(ys) < 14:
                continue
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(m_vor.astype(np.uint8), connectivity=8)
            for lbl in range(1, n_lbl):
                if stats[lbl, cv2.CC_STAT_AREA] < 14:
                    continue
                comp = labels == lbl
                cys, cxs = np.where(comp)
                vx, vy = cxs - ax, cys - ay
                t_vals = vx * ux + vy * uy
                p_vals = np.abs(vx * nx + vy * ny)
                in_corr = (t_vals >= -0.25 * L_shin) & (t_vals <= 1.12 * L_shin) & (p_vals <= 0.34 * L_shin)
                cnt = int(in_corr.sum())
                if cnt < 14 or float(in_corr.mean()) < 0.45:
                    continue
                ts = t_vals[in_corr]
                bot_t = float(np.percentile(ts, 5))
                max_bot = max(0.28 * L_shin, (shoe_top_t + 0.14 * L_shin) if shoe_top_t is not None else 0.28 * L_shin)
                if bot_t > max_bot:
                    continue
                # Reject masks extending clearly above the knee into the thigh (full-length compression tights!)
                if float(np.percentile(t_vals, 96)) > 1.24 * L_shin and float((t_vals > 1.14 * L_shin).mean()) > 0.18:
                    continue
                ankle_prox = max(0.0, 1.0 - abs(bot_t) / (0.35 * L_shin))
                rank = ssc * 0.60 + float(in_corr.mean()) * 0.25 + ankle_prox * 0.15
                if rank > best_rank:
                    best_rank = rank
                    best_comp = comp
                    best_comp_ts = ts
                    best_sock_sc = ssc

        is_no_show = False
        if best_comp is None:
            if vis == "no_show_bare_shin" and shoe_top_t is not None:
                cuff_t = max(0.0, min(0.26 * L_shin, shoe_top_t))
                is_no_show = True
                best_sock_sc = 0.50
            else:
                continue
        else:
            cuff_t = max(0.0, min(1.08 * L_shin, float(np.percentile(best_comp_ts, 97))))

        pct_shin = cuff_t / L_shin
        sock_tibia_in = pct_shin * tibia_in_anat
        sock_direct_3d_in = cuff_t / max(0.5, px_per_inch * cos_tib)
        sock_raw_2d_in = cuff_t / max(0.5, px_per_inch)

        if shoe_top_t is not None:
            above_shoe_px = max(0.0, cuff_t - max(0.0, shoe_top_t))
            above_shoe_in = (above_shoe_px / L_shin) * tibia_in_anat
        else:
            above_shoe_in = None

        leg_results[side] = {
            "side": side,
            "L_shin_px": round(L_shin, 1),
            "shin_ratio": round(shin_ratio, 2),
            "cuff_t_px": round(cuff_t, 1),
            "shoe_top_t_px": round(shoe_top_t, 1) if shoe_top_t is not None else None,
            "pct_shin": round(pct_shin * 100.0, 1),
            "sock_in": round(sock_tibia_in, 2),
            "sock_direct_3d_in": round(sock_direct_3d_in, 2),
            "sock_raw_2d_in": round(sock_raw_2d_in, 2),
            "above_shoe_in": round(above_shoe_in, 2) if above_shoe_in is not None else None,
            "tibia_pitch_deg": round(tp, 1) if tp is not None else None,
            "sock_score": round(best_sock_sc, 3),
            "is_no_show": is_no_show,
            "knee_xy": kxy,
            "ankle_xy": axy,
            "cuff_xy": (ax + cuff_t * ux, ay + cuff_t * uy),
            "sock_mask": best_comp,
            "shoe_mask": best_shoe_mask,
        }

    if not leg_results:
        return {"rejected": "no_valid_sock_mask"}

    if len(leg_results) == 2:
        L, R = leg_results["left"], leg_results["right"]
        diff = abs(L["sock_in"] - R["sock_in"])
        if diff <= 3.5:
            wL = (math.cos(math.radians(L["tibia_pitch_deg"] or 15.0)) ** 2) * (0.5 + 0.5 * L["sock_score"])
            wR = (math.cos(math.radians(R["tibia_pitch_deg"] or 15.0)) ** 2) * (0.5 + 0.5 * R["sock_score"])
            wt = wL + wR
            sock_in = (wL * L["sock_in"] + wR * R["sock_in"]) / wt
            sock_dir = (wL * L["sock_direct_3d_in"] + wR * R["sock_direct_3d_in"]) / wt
            sock_2d = (wL * L["sock_raw_2d_in"] + wR * R["sock_raw_2d_in"]) / wt
            pct_shin = (wL * L["pct_shin"] + wR * R["pct_shin"]) / wt
            abv_list = [x["above_shoe_in"] for x in (L, R) if x["above_shoe_in"] is not None]
            above_shoe_in = sum(abv_list) / len(abv_list) if abv_list else None
            prim = L if (L["tibia_pitch_deg"] or 20) <= (R["tibia_pitch_deg"] or 20) else R
            legs_used = "both"
        else:
            scL = L["sock_score"] - 0.004 * (L["tibia_pitch_deg"] or 20.0)
            scR = R["sock_score"] - 0.004 * (R["tibia_pitch_deg"] or 20.0)
            prim = L if scL >= scR else R
            sock_in = prim["sock_in"]
            sock_dir = prim["sock_direct_3d_in"]
            sock_2d = prim["sock_raw_2d_in"]
            pct_shin = prim["pct_shin"]
            above_shoe_in = prim["above_shoe_in"]
            legs_used = prim["side"]
    else:
        prim = next(iter(leg_results.values()))
        sock_in = prim["sock_in"]
        sock_dir = prim["sock_direct_3d_in"]
        sock_2d = prim["sock_raw_2d_in"]
        pct_shin = prim["pct_shin"]
        above_shoe_in = prim["above_shoe_in"]
        legs_used = prim["side"]

    best_sc = max(lr["sock_score"] for lr in leg_results.values())
    vlm_style = qwen_sock.get("sock_style", "unknown")

    # Smart tights & calf-sleeve fusion rules:
    # - Reject calf sleeves whenever SAM grabbed a tall sleeve (>7.5" or >5.5" when VLM says no_show/quarter)
    if qwen_sock.get("wearing_calf_sleeve"):
        if sock_in > 7.5 or (vlm_style in ("no_show_ankle", "low_quarter") and sock_in > 5.5):
            return {"rejected": "calf_sleeve_contamination"}
    # - Reject same-color blended tights unless SAM cleanly segmented a crisp contrasting sock cuff (<9.0", sc>=0.48)
    if qwen_sock.get("tights_hide_cuff") or vis == "blended_with_tights":
        if sock_in > 9.0 or pct_shin > 52.0 or best_sc < 0.48 or prim["is_no_show"]:
            return {"rejected": "tights_hide_cuff"}

    if sock_in < 0.2 or sock_in > 20.5 or pct_shin > 108.0:
        return {"rejected": f"out_of_bounds_{sock_in:.1f}"}

    # Severe VLM-vs-SAM contradiction gates
    if vlm_style == "no_show_ankle" and sock_in > 8.5:
        return {"rejected": "vlm_noshow_vs_high_mask"}
    if vlm_style == "knee_high_tube" and sock_in < 4.5:
        return {"rejected": "vlm_kneehigh_vs_tiny_mask"}

    sock_polys, cuff_pts, ankle_pts, knee_pts = [], [], [], []
    for side, lr in leg_results.items():
        if lr["sock_mask"] is not None:
            poly = mask_to_polygon_1000(lr["sock_mask"], lower_box, full_w, full_h)
            if poly:
                sock_polys.append(poly)
        cx, cy = lr["cuff_xy"]
        ax, ay = lr["ankle_xy"]
        kx, ky = lr["knee_xy"]
        cuff_pts.append([int(round((cx + lx0) / full_w * 1000)), int(round((cy + ly0) / full_h * 1000))])
        ankle_pts.append([int(round((ax + lx0) / full_w * 1000)), int(round((ay + ly0) / full_h * 1000))])
        knee_pts.append([int(round((kx + lx0) / full_w * 1000)), int(round((ky + ly0) / full_h * 1000))])

    if len(leg_results) == 2 and abs(leg_results["left"]["sock_in"] - leg_results["right"]["sock_in"]) <= 2.5 and best_sc >= 0.45:
        conf = "high"
    elif best_sc >= 0.35 or prim["is_no_show"]:
        conf = "medium"
    else:
        conf = "low"

    return {
        "qa_passed": True,
        "sock_height_in": round(sock_in, 2),
        "sock_height_cm": round(sock_in * 2.54, 1),
        "sock_direct_3d_in": round(sock_dir, 2),
        "sock_2d_raw_in": round(sock_2d, 2),
        "pose_correction_in": round(sock_in - sock_2d, 2),
        "pct_shin": round(pct_shin, 1),
        "pct_height": round(sock_in / height_in * 100.0, 2),
        "above_shoe_in": round(above_shoe_in, 2) if above_shoe_in is not None else None,
        "tibia_pitch_deg": prim["tibia_pitch_deg"],
        "has_3d_pose": has_3d_pose and (prim["tibia_pitch_deg"] is not None),
        "legs_used": legs_used,
        "sock_score": round(best_sc, 3),
        "is_no_show": prim["is_no_show"],
        "confidence": conf,
        "vlm_style": vlm_style,
        "wearing_tights": bool(qwen_sock.get("wearing_tights")),
        "has_stripes": bool(qwen_sock.get("has_stripes")),
        "overlay": {
            "sock_polygons_1000": sock_polys,
            "cuff_pts_1000": cuff_pts,
            "ankle_pts_1000": ankle_pts,
            "knee_pts_1000": knee_pts,
        },
    }
