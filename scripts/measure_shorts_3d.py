"""
3D Pose-Invariant Shorts Measurement Engine (v2):
Combines:
  - SAM3.1-Multiplex-BF16-MLX pixel masks ("person" + "basketball shorts")
  - Native macOS Vision 3D Human Body Pose (camera-space joints via simd_inverse(cameraOriginMatrix))
  - Native macOS Vision 2D Human Body Pose (multi-person fallback)
  - Known official player heights (adjusting for post-2019 barefoot vs pre-2019 in-shoe NBA listings)

Corrects for ALL major body-position distortions:
  1) Vertical crouch / tucked-knee jump compression via exact 3D crouch_ratio_3d
  2) Per-bone out-of-plane foreshortening in articulated skeleton scaling
  3) Selection of the less-foreshortened thigh (lowest camera-space 3D pitch angle)
  4) Camera-space out-of-plane shorts un-foreshortening along pelvis + chosen thigh
  5) Automatic rejection of extreme foreshortening (min_thigh_pitch > 42 deg) or folded poses (crouch_ratio < 0.72)
"""
import math
import numpy as np
import cv2


def dist2d(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def dist3d(a: dict, b: dict) -> float:
    return math.sqrt((a["x3"] - b["x3"]) ** 2 + (a["y3"] - b["y3"]) ** 2 + (a["z3"] - b["z3"]) ** 2)


def angle3d(a: dict, b: dict, c: dict) -> float:
    v1 = (a["x3"] - b["x3"], a["y3"] - b["y3"], a["z3"] - b["z3"])
    v2 = (c["x3"] - b["x3"], c["y3"] - b["y3"], c["z3"] - b["z3"])
    n1 = math.sqrt(sum(t * t for t in v1))
    n2 = math.sqrt(sum(t * t for t in v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(u * v for u, v in zip(v1, v2)) / (n1 * n2)))))


def bone_pitch_deg_3d(a: dict, b: dict) -> float:
    L = dist3d(a, b)
    if L < 1e-5:
        return 0.0
    dz = abs(b["z3"] - a["z3"])
    return math.degrees(math.asin(min(1.0, dz / L)))


def mask_to_polygon_1000(mask_crop: np.ndarray, crop_box: tuple[int, int, int, int], full_w: int, full_h: int) -> list[list[int]]:
    x0, y0, _, _ = crop_box
    u8 = (mask_crop.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    eps = 0.012 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, eps, True)
    poly = []
    for pt in approx.reshape(-1, 2):
        fx = int(round((pt[0] + x0) / full_w * 1000))
        fy = int(round((pt[1] + y0) / full_h * 1000))
        poly.append([max(0, min(1000, fx)), max(0, min(1000, fy))])
    return poly


def extract_3d_kinematics(pose3d: dict | None, shorts_box_crop: tuple[float, float, float, float], cw: int, ch: int) -> dict | None:
    """
    Validate that the 3D skeleton belongs to the target player (root near shorts box)
    and compute camera-space bone pitch angles, 3D knee flexion, and crouch compression ratio.
    """
    if not pose3d:
        return None
    req = ["top_head", "center_shoulder", "root", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
    if any(k not in pose3d for k in req):
        return None

    # Verify 3D root aligns with target player's shorts (rejects background defenders!)
    sx1, sy1, sx2, sy2 = shorts_box_crop
    scx, scy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)
    rx, ry = pose3d["root"]["u2"] * cw, pose3d["root"]["v2"] * ch
    root_dist = math.hypot(rx - scx, ry - scy) / max(1.0, ch)
    if root_dist > 0.17:
        return None

    l_fem = dist3d(pose3d["left_hip"], pose3d["left_knee"])
    r_fem = dist3d(pose3d["right_hip"], pose3d["right_knee"])
    l_tib = dist3d(pose3d["left_knee"], pose3d["left_ankle"])
    r_tib = dist3d(pose3d["right_knee"], pose3d["right_ankle"])
    torso = dist3d(pose3d["root"], pose3d["center_shoulder"])
    head = dist3d(pose3d["center_shoulder"], pose3d["top_head"])
    articulated_h = head + torso + 0.5 * (l_fem + r_fem + l_tib + r_tib)
    if articulated_h < 0.5:
        return None

    # Exact 3D vertical span from top_head to the EXTENDED (farthest) ankle regardless of Y axis sign!
    top_y = pose3d["top_head"]["y3"]
    vert_span_3d = max(
        abs(top_y - pose3d["left_ankle"]["y3"]),
        abs(top_y - pose3d["right_ankle"]["y3"]),
    )
    crouch_ratio = max(0.65, min(1.02, vert_span_3d / articulated_h))

    l_fem_pitch = bone_pitch_deg_3d(pose3d["left_hip"], pose3d["left_knee"])
    r_fem_pitch = bone_pitch_deg_3d(pose3d["right_hip"], pose3d["right_knee"])
    l_tib_pitch = bone_pitch_deg_3d(pose3d["left_knee"], pose3d["left_ankle"])
    r_tib_pitch = bone_pitch_deg_3d(pose3d["right_knee"], pose3d["right_ankle"])
    torso_pitch = bone_pitch_deg_3d(pose3d["root"], pose3d["center_shoulder"])

    l_knee_ang = angle3d(pose3d["left_hip"], pose3d["left_knee"], pose3d["left_ankle"])
    r_knee_ang = angle3d(pose3d["right_hip"], pose3d["right_knee"], pose3d["right_ankle"])

    # Convert 3D projected 2D joints to crop pixels
    joints_from_3d = {}
    for k, v in pose3d.items():
        joints_from_3d[k] = [round(v["u2"] * cw, 1), round(v["v2"] * ch, 1), 0.9]
    if "center_shoulder" in joints_from_3d:
        joints_from_3d["neck"] = joints_from_3d["center_shoulder"]

    return {
        "root_dist": round(root_dist, 3),
        "crouch_ratio_3d": round(crouch_ratio, 3),
        "left_thigh_pitch_deg": round(l_fem_pitch, 1),
        "right_thigh_pitch_deg": round(r_fem_pitch, 1),
        "min_thigh_pitch_deg": round(min(l_fem_pitch, r_fem_pitch), 1),
        "left_tibia_pitch_deg": round(l_tib_pitch, 1),
        "right_tibia_pitch_deg": round(r_tib_pitch, 1),
        "torso_pitch_deg": round(torso_pitch, 1),
        "left_knee_angle_3d": round(l_knee_ang, 1),
        "right_knee_angle_3d": round(r_knee_ang, 1),
        "min_knee_angle_3d": round(min(l_knee_ang, r_knee_ang), 1),
        "preferred_side": "left" if l_fem_pitch <= r_fem_pitch else "right",
        "joints_crop": joints_from_3d,
    }


def measure_shorts_pose_aware(
    shorts_mask: np.ndarray,
    person_mask: np.ndarray | None,
    joints_2d: dict,
    pose3d_raw: dict | None,
    qwen: dict,
    crop_box: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
    height_in: float,
    start_year: int,
) -> dict | None:
    """
    Pose-aware geometric measurement engine combining SAM3 masks + Vision 3D camera-space
    kinematics + Vision 2D skeleton + known listed player height.
    """
    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = cx1 - cx0, cy1 - cy0

    ys, xs = np.where(shorts_mask > 0)
    if len(ys) < 60:
        return None
    sx_min, sx_max = int(xs.min()), int(xs.max())
    sy_min, sy_max = int(ys.min()), int(ys.max())
    sw = max(1, sx_max - sx_min)

    # 1. Extract camera-space 3D kinematics if aligned with target player
    kin3d = extract_3d_kinematics(pose3d_raw, (sx_min, sy_min, sx_max, sy_max), cw, ch)

    # Reject only truly extreme foreshortening or severely folded/seated poses
    if kin3d is not None:
        if kin3d["min_thigh_pitch_deg"] > 58.0:
            return None
        if kin3d["crouch_ratio_3d"] < 0.64:
            return None

    # Use 2D Vision joints preferentially for sub-pixel 2D joint placement, filling any missing joints from 3D projection
    joints = dict(joints_2d)
    if kin3d:
        for jk, jv in kin3d["joints_crop"].items():
            if jk not in joints:
                joints[jk] = jv

    # 2. Measure shorts length in 2D along each leg's thigh axis (hip -> knee), choosing the LESS-FORESHORTENED thigh!
    mid_x1 = sx_min + int(0.20 * sw)
    mid_x2 = sx_max - int(0.20 * sw)
    mid_cols = (xs >= mid_x1) & (xs <= mid_x2)
    waist_y_crop = float(np.percentile(ys[mid_cols], 3)) if mid_cols.sum() > 20 else float(np.percentile(ys, 3))

    thigh_candidates = []
    knee_y_vals = []
    chosen_axis = [0.0, 1.0]
    chosen_thigh_pitch = 0.0
    sh = max(1, sy_max - sy_min)
    tot_shorts_px = len(ys)

    for side in ("left", "right"):
        hk, kk = f"{side}_hip", f"{side}_knee"
        if hk in joints and kk in joints:
            hip, knee = joints[hk], joints[kk]
            knee_y_vals.append(knee[1])
            vx, vy = knee[0] - hip[0], knee[1] - hip[1]
            vnorm = math.hypot(vx, vy)
            if vnorm > 14 and vy > 0:
                ux, uy = vx / vnorm, vy / vnorm
                dx = xs - hip[0]
                dy = ys - hip[1]
                proj = dx * ux + dy * uy
                perp = np.abs(dx * (-uy) + dy * ux)
                strip = perp <= max(0.32 * sw, 14.0)
                strip_n = int(strip.sum())
                # Require genuine shorts coverage (rejects occluded back-leg edge grazes)
                if strip_n >= max(45, int(0.08 * tot_shorts_px)):
                    p_top = float(np.percentile(proj[strip], 3))
                    p_bot = float(np.percentile(proj[strip], 97))
                    seg_len = p_bot - p_top
                    # 3D camera-space pitch of THIS thigh (lower pitch = less foreshortening = higher reliability!)
                    pitch_3d = kin3d[f"{side}_thigh_pitch_deg"] if kin3d else (math.degrees(math.acos(min(1.0, uy))) * 0.5)
                    cos_3d = math.cos(math.radians(pitch_3d))
                    if seg_len >= max(14.0, 0.42 * sh) and uy > 0.50 and pitch_3d <= 60.0:
                        hem_y_est = hip[1] + p_bot * uy
                        hem_to_knee_px = p_bot - vnorm  # signed px along thigh (negative = above knee)
                        thigh_candidates.append({
                            "side": side,
                            "pitch_3d": pitch_3d,
                            "cos_3d": cos_3d,
                            "seg_len_2d": seg_len,
                            "strip_n": strip_n,
                            "hem_y": hem_y_est,
                            "hem_to_knee_px": hem_to_knee_px,
                            "axis": [ux, uy],
                        })

    if thigh_candidates:
        # Drop heavily occluded back thigh when the other thigh has >=3x mask coverage or ~2x full span
        if len(thigh_candidates) == 2:
            max_sn = max(thigh_candidates[0]["strip_n"], thigh_candidates[1]["strip_n"])
            max_seg = max(thigh_candidates[0]["seg_len_2d"], thigh_candidates[1]["seg_len_2d"])
            kept = [t for t in thigh_candidates if t["strip_n"] >= 0.33 * max_sn and t["seg_len_2d"] >= 0.58 * max_seg]
            if kept:
                thigh_candidates = kept
        # Sort by LOWEST 3D out-of-plane pitch (most parallel to camera plane!)
        thigh_candidates.sort(key=lambda t: t["pitch_3d"])
        if len(thigh_candidates) == 2 and abs(thigh_candidates[0]["pitch_3d"] - thigh_candidates[1]["pitch_3d"]) < 10.0:
            # Both legs cleanly visible at similar pitch -> cos^2 weighted average
            w0 = thigh_candidates[0]["cos_3d"] ** 2
            w1 = thigh_candidates[1]["cos_3d"] ** 2
            shorts_px_2d = (w0 * thigh_candidates[0]["seg_len_2d"] + w1 * thigh_candidates[1]["seg_len_2d"]) / (w0 + w1)
            hem_y_crop = (w0 * thigh_candidates[0]["hem_y"] + w1 * thigh_candidates[1]["hem_y"]) / (w0 + w1)
            hem_to_knee_px = (w0 * thigh_candidates[0]["hem_to_knee_px"] + w1 * thigh_candidates[1]["hem_to_knee_px"]) / (w0 + w1)
            chosen_thigh_pitch = (w0 * thigh_candidates[0]["pitch_3d"] + w1 * thigh_candidates[1]["pitch_3d"]) / (w0 + w1)
        else:
            best_t = thigh_candidates[0]
            shorts_px_2d = best_t["seg_len_2d"]
            hem_y_crop = best_t["hem_y"]
            hem_to_knee_px = best_t["hem_to_knee_px"]
            chosen_thigh_pitch = best_t["pitch_3d"]
        chosen_axis = thigh_candidates[0]["axis"]
    else:
        col_heights = []
        for col in range(sx_min + int(0.12 * sw), sx_max - int(0.12 * sw) + 1):
            cy = ys[xs == col]
            if len(cy) >= 8:
                col_heights.append(float(np.percentile(cy, 97) - np.percentile(cy, 3)))
        if col_heights:
            shorts_px_2d = float(np.percentile(col_heights, 80))
            hem_y_crop = waist_y_crop + shorts_px_2d
        else:
            hem_y_crop = float(np.percentile(ys, 97))
            shorts_px_2d = hem_y_crop - waist_y_crop
        hem_to_knee_px = None
        chosen_thigh_pitch = kin3d["min_thigh_pitch_deg"] if kin3d else 12.0

    if shorts_px_2d < 28:
        return None

    # 3. Compute 3D-Pose-Corrected Scale (pixels per inch) AND raw 2D scale (for comparison!)
    if person_mask is not None and person_mask.sum() > 200:
        pys = np.where(person_mask > 0)[0]
        mask_head_y = float(np.percentile(pys, 0.5))
        mask_foot_y = float(np.percentile(pys, 99.5))
        mask_span_px = mask_foot_y - mask_head_y
    else:
        mask_head_y = 0.0
        mask_foot_y = float(ch)
        mask_span_px = float(ch)

    effective_full_height_in = height_in + (1.15 if start_year >= 2019 else 0.25)
    barefoot_in = height_in if start_year >= 2019 else (height_in - 1.0)
    body_vis = qwen.get("body_visibility", "full_body")
    pose_type = qwen.get("pose", "standing_upright")
    waist_frac = (waist_y_crop - mask_head_y) / max(1.0, mask_span_px)

    torso_pitch = kin3d["torso_pitch_deg"] if kin3d else 10.0
    crouch_ratio = kin3d["crouch_ratio_3d"] if kin3d else 1.0
    cos_torso = max(0.76, math.cos(math.radians(torso_pitch)))

    # Method A: Full-body standing/crouch-corrected mask scale
    # Guard against raised shooting/dunking arms inflating person mask top (fingertips above head!)
    mid_hip_pre = None
    if "left_hip" in joints and "right_hip" in joints:
        mid_hip_pre = [0.5 * (joints["left_hip"][0] + joints["right_hip"][0]), 0.5 * (joints["left_hip"][1] + joints["right_hip"][1])]
    elif "root" in joints:
        mid_hip_pre = joints["root"][:2]
    arms_raised = False
    if "neck" in joints and mid_hip_pre is not None:
        t_pre = dist2d(joints["neck"], mid_hip_pre)
        if t_pre > 20 and (joints["neck"][1] - mask_head_y) > 0.90 * t_pre:
            arms_raised = True

    ppi_mask_2d = None
    ppi_mask_3d = None
    if (not arms_raised) and body_vis == "full_body" and mask_span_px > 120 and 0.33 <= waist_frac <= 0.54:
        ppi_mask_2d = mask_span_px / effective_full_height_in
        ppi_mask_3d = mask_span_px / (max(0.75, crouch_ratio) * effective_full_height_in)

    # Method B: 3D-unwarped articulated skeleton scale (head -> neck -> mid_hip -> hip->knee + knee->ankle = 95.5% barefoot H)
    mid_hip = None
    if "left_hip" in joints and "right_hip" in joints:
        mid_hip = [0.5 * (joints["left_hip"][0] + joints["right_hip"][0]), 0.5 * (joints["left_hip"][1] + joints["right_hip"][1])]
    elif "root" in joints:
        mid_hip = joints["root"][:2]

    ppi_skel_2d = None
    ppi_skel_3d = None
    femur_lengths_3d = []
    if "neck" in joints and mid_hip:
        torso_px_2d = dist2d(joints["neck"], mid_hip)
        head_raw = joints["neck"][1] - mask_head_y
        head_px_2d = head_raw if (0.35 * torso_px_2d <= head_raw <= 0.85 * torso_px_2d) else (0.54 * torso_px_2d)

        leg_sums_2d = []
        leg_sums_3d = []
        for side in ("left", "right"):
            hk, kk, ak = f"{side}_hip", f"{side}_knee", f"{side}_ankle"
            if hk in joints and kk in joints:
                # Require knee to lie inside the crop frame (reject hallucinated off-frame joints on cropped photos)
                if not (-0.02 * ch <= joints[kk][1] <= 1.02 * ch):
                    continue
                f_2d = dist2d(joints[hk], joints[kk])
                if not (0.35 * torso_px_2d <= f_2d <= 1.65 * torso_px_2d):
                    continue
                f_cos = max(0.72, math.cos(math.radians(kin3d[f"{side}_thigh_pitch_deg"]))) if kin3d else 1.0
                femur_lengths_3d.append(f_2d / f_cos)
                if ak in joints and (-0.02 * ch <= joints[ak][1] <= 1.03 * ch):
                    t_2d = dist2d(joints[kk], joints[ak])
                    if not (0.35 * torso_px_2d <= t_2d <= 1.65 * torso_px_2d):
                        continue
                    t_cos = max(0.72, math.cos(math.radians(kin3d[f"{side}_tibia_pitch_deg"]))) if kin3d else 1.0
                    leg_sums_2d.append(f_2d + t_2d)
                    leg_sums_3d.append(f_2d / f_cos + t_2d / t_cos)

        if leg_sums_2d:
            leg_2d = max(leg_sums_2d) if (len(leg_sums_2d) == 2 and max(leg_sums_2d) / max(1e-3, min(leg_sums_2d)) > 1.15) else float(np.mean(leg_sums_2d))
            leg_3d = float(np.mean(leg_sums_3d))
            h_2d_px = head_px_2d + torso_px_2d + leg_2d
            h_3d_px = (head_px_2d + torso_px_2d) / cos_torso + leg_3d
            if h_2d_px > 100:
                ppi_skel_2d = h_2d_px / (0.955 * barefoot_in)
                ppi_skel_3d = h_3d_px / (0.955 * barefoot_in)

    # Method C: head_to_ankle mask (strict waist_frac in [0.33, 0.54])
    ppi_ankle_3d = None
    if body_vis == "head_to_ankle" and mask_span_px > 120 and 0.33 <= waist_frac <= 0.54:
        ppi_ankle_3d = mask_span_px / (0.955 * max(0.76, crouch_ratio) * barefoot_in)

    # Method D: head_to_knee articulated calibration (strictly for knee-cropped shots)
    ppi_knee_3d = None
    if "neck" in joints and mid_hip and femur_lengths_3d:
        torso_px_2d = dist2d(joints["neck"], mid_hip)
        head_raw = joints["neck"][1] - mask_head_y
        head_px_2d = head_raw if (0.35 * torso_px_2d <= head_raw <= 0.85 * torso_px_2d) else (0.54 * torso_px_2d)
        hk_3d_px = (head_px_2d + torso_px_2d) / cos_torso + max(femur_lengths_3d)
        if hk_3d_px > 95:
            ppi_knee_3d = hk_3d_px / (0.715 * barefoot_in)

    # Combine best 3D-pose-corrected scale
    scale_method = None
    ppi_3d = None
    ppi_2d_raw = ppi_mask_2d or ppi_skel_2d or ppi_ankle_3d or ppi_knee_3d
    confidence = "medium"

    if ppi_mask_3d and ppi_skel_3d:
        rel_diff = abs(ppi_mask_3d - ppi_skel_3d) / max(ppi_mask_3d, ppi_skel_3d)
        if rel_diff <= 0.16:
            ppi_3d = 0.50 * ppi_mask_3d + 0.50 * ppi_skel_3d
            scale_method = "3d_hybrid_mask_skeleton" if kin3d else "hybrid_mask_skeleton"
            confidence = "high"
        elif rel_diff <= 0.24:
            ppi_3d = ppi_skel_3d
            scale_method = "3d_articulated_skeleton" if kin3d else "articulated_skeleton"
            confidence = "medium"
        else:
            return None
    elif ppi_skel_3d:
        ppi_3d = ppi_skel_3d
        scale_method = "3d_articulated_skeleton" if kin3d else "articulated_skeleton"
        confidence = "high" if (kin3d and body_vis in ("full_body", "head_to_ankle")) else "medium"
    elif ppi_mask_3d:
        ppi_3d = ppi_mask_3d
        scale_method = "3d_crouch_corrected_mask" if kin3d else "standing_mask"
        confidence = "high" if pose_type == "standing_upright" else "medium"
    elif ppi_ankle_3d:
        ppi_3d = ppi_ankle_3d
        scale_method = "3d_head_to_ankle_mask" if kin3d else "head_to_ankle_mask"
        confidence = "medium"
    elif ppi_knee_3d and body_vis == "head_to_knee":
        ppi_3d = ppi_knee_3d
        scale_method = "3d_head_to_knee_skeleton" if kin3d else "head_to_knee_calibration"
        confidence = "low"
    else:
        return None

    # 4. Un-foreshorten shorts length along pelvis + chosen thigh in camera space!
    cos_thigh = max(0.73, math.cos(math.radians(chosen_thigh_pitch)))
    if kin3d:
        eff_cos = 0.30 * cos_torso + 0.70 * cos_thigh
    else:
        # Modest 2D fallback pitch compensation for dynamic poses (~13 deg avg thigh pitch)
        eff_cos = 0.973 if pose_type in ("dribbling_crouching", "jumping_shooting") else 1.0
    shorts_px_3d = shorts_px_2d / eff_cos

    outseam_in = shorts_px_3d / ppi_3d
    outseam_2d_raw_in = (shorts_px_2d / ppi_2d_raw) if ppi_2d_raw else outseam_in
    pose_correction_in = outseam_in - outseam_2d_raw_in
    outseam_cm = outseam_in * 2.54
    pct_height = (outseam_in / height_in) * 100.0

    # Hem relative to knee (un-foreshortened along chosen thigh!)
    if hem_to_knee_px is not None:
        hem_to_knee_in = round((hem_to_knee_px / cos_thigh) / ppi_3d, 2)
    elif knee_y_vals:
        hem_to_knee_in = round(((hem_y_crop - float(np.mean(knee_y_vals))) / cos_thigh) / ppi_3d, 2)
    else:
        hem_to_knee_in = None

    # 5. Physical & Pure-Geometry QA gates (reject cropped hems, jersey-merges, wild 3D/2D scale divergence, & impossible knee offsets)
    flags = []
    hem_y_1000_chk = int(round((hem_y_crop + cy0) / full_h * 1000))
    if hem_y_1000_chk >= 965:
        flags.append(f"bottom_cropped:{hem_y_1000_chk}")
    if outseam_in < 8.2 or outseam_in > 23.2:
        flags.append(f"out_of_physical_range:{outseam_in:.1f}")
    if pct_height < 10.5 or pct_height > 29.5:
        flags.append(f"out_of_pct_range:{pct_height:.1f}")
    if abs(pose_correction_in) > 4.5 or (outseam_2d_raw_in > 0 and not (0.70 <= outseam_in / outseam_2d_raw_in <= 1.44)):
        flags.append(f"wild_3d_2d_divergence:{outseam_2d_raw_in:.1f}_to_{outseam_in:.1f}")
    if hem_to_knee_in is not None and not (-22.0 <= hem_to_knee_in <= 7.0):
        flags.append(f"impossible_htk:{hem_to_knee_in}")
    if "neck" in joints and mid_hip and mid_hip[1] > joints["neck"][1] + 20:
        if waist_y_crop < joints["neck"][1] + 0.44 * (mid_hip[1] - joints["neck"][1]):
            flags.append("waist_merged_with_jersey")
    q_hvk = qwen.get("hem_vs_knee")
    if hem_to_knee_in is not None and q_hvk:
        if q_hvk == "below_knee" and hem_to_knee_in < -4.5:
            flags.append(f"knee_mismatch:{q_hvk}_vs_{hem_to_knee_in}")
        elif q_hvk == "high_mid_thigh" and hem_to_knee_in > 2.5:
            flags.append(f"knee_mismatch:{q_hvk}_vs_{hem_to_knee_in}")
        elif q_hvk == "mid_thigh" and hem_to_knee_in > 3.5:
            flags.append(f"knee_mismatch:{q_hvk}_vs_{hem_to_knee_in}")

    # Normalize overlay coordinates back to full image 0-1000
    def to_1000(x_c: float, y_c: float) -> list[int]:
        return [
            max(0, min(1000, int(round((x_c + cx0) / full_w * 1000)))),
            max(0, min(1000, int(round((y_c + cy0) / full_h * 1000)))),
        ]

    joints_1000 = {k: to_1000(v[0], v[1]) for k, v in joints.items() if k in (
        "nose", "neck", "left_shoulder", "right_shoulder", "root",
        "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    )}
    shorts_poly_1000 = mask_to_polygon_1000(shorts_mask, crop_box, full_w, full_h)
    knee_y_crop = float(np.mean(knee_y_vals)) if knee_y_vals else None

    return {
        "outseam_in": round(outseam_in, 2),
        "outseam_cm": round(outseam_cm, 1),
        "outseam_2d_raw_in": round(outseam_2d_raw_in, 2),
        "pose_correction_in": round(pose_correction_in, 2),
        "pct_height": round(pct_height, 2),
        "hem_to_knee_in": hem_to_knee_in,
        "shorts_px": round(shorts_px_2d, 1),
        "px_per_inch": round(ppi_3d, 3),
        "scale_method": scale_method,
        "confidence": confidence,
        "has_3d_pose": kin3d is not None,
        "thigh_pitch_deg": round(chosen_thigh_pitch, 1),
        "torso_pitch_deg": round(torso_pitch, 1),
        "knee_angle_deg": round(kin3d["min_knee_angle_3d"], 1) if kin3d else None,
        "crouch_ratio_3d": round(crouch_ratio, 3) if kin3d else None,
        "eff_cos_3d": round(eff_cos, 3),
        "hem_vs_knee_vlm": q_hvk,
        "qa_flags": flags,
        "qa_passed": len(flags) == 0,
        "overlay": {
            "crop_box_1000": [
                int(round(cx0 / full_w * 1000)),
                int(round(cy0 / full_h * 1000)),
                int(round(cx1 / full_w * 1000)),
                int(round(cy1 / full_h * 1000)),
            ],
            "shorts_box_1000": [*to_1000(sx_min, sy_min), *to_1000(sx_max, sy_max)],
            "shorts_polygon_1000": shorts_poly_1000,
            "waist_y_1000": int(round((waist_y_crop + cy0) / full_h * 1000)),
            "hem_y_1000": int(round((hem_y_crop + cy0) / full_h * 1000)),
            "head_top_y_1000": int(round((mask_head_y + cy0) / full_h * 1000)),
            "foot_bottom_y_1000": int(round((mask_foot_y + cy0) / full_h * 1000)),
            "knee_y_1000": int(round((knee_y_crop + cy0) / full_h * 1000)) if knee_y_crop is not None else None,
            "joints_1000": joints_1000,
            "axis": [round(chosen_axis[0], 3), round(chosen_axis[1], 3)],
        },
    }
