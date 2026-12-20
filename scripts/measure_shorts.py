"""
Stage 4: Local AI Computer Vision Pipeline to measure NBA basketball shorts outseam
length from season-dated photographs + known listed player height.

Pipeline stages (all running 100% locally on Apple Silicon):
  Pass 1 — Qwen4-35B-A3B-8bit (mlx-vlm):
      Verifies the target player is in an authentic NBA uniform, classifies body
      visibility & pose, localizes target_person_box and shorts_box (critical in
      multi-player game photos), and estimates visual hem-vs-knee relationship.
  Pass 2 — SAM3.1-Multiplex-BF16-MLX (mlx-cv) + Apple Vision Human Body Pose:
      Segments precise pixel masks for "person" and "basketball shorts" inside the
      localized target crop, extracts 19 anatomical joints via VNDetectHumanBodyPose,
      computes articulated standing-height pixels-per-inch (correcting for knee bend
      and sneaker soles), measures shorts outseam along the thigh axis, cross-checks
      with Qwen4, and saves polygon contours + overlay geometry for UI rendering.

Usage:
  .venv/bin/python scripts/measure_shorts.py --mode all
  .venv/bin/python scripts/measure_shorts.py --mode qwen     # Pass 1 only
  .venv/bin/python scripts/measure_shorts.py --mode sam      # Pass 2 only
"""
import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import Vision
from Foundation import NSURL

DATA_DIR = Path("data")
IMG_DIR = DATA_DIR / "images"
QWEN_CACHE_PATH = DATA_DIR / "qwen_audit_cache.json"
CV_CACHE_PATH = DATA_DIR / "cv_measurements_cache.json"

QWEN_MODEL_PATH = "/Users/toddsherman/Local Models/Qwen4-35B-A3B-8bit"
SAM3_MODEL_PATH = "/Users/toddsherman/Local Models/SAM3.1-Multiplex-BF16-MLX"


def image_key(item: dict) -> str:
    raw = f"{item['season']}|{item['wiki_title']}|{item.get('file_title') or item.get('url')}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_json(path: Path, data: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def extract_json_from_text(text: str) -> dict | None:
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        # Attempt gentle cleanup of trailing commas
        s = re.sub(r",\s*}", "}", m.group(0))
        s = re.sub(r",\s*]", "]", s)
        try:
            return json.loads(s)
        except Exception:
            return None


def box_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def box_overlap_frac(inner: list[float], outer: list[float]) -> float:
    ax1, ay1, ax2, ay2 = inner
    bx1, by1, bx2, by2 = outer
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    return inter / area_a


# =============================================================================
# PASS 1: Qwen4-35B-A3B-8bit Visual Verification & Localization
# =============================================================================
def run_qwen_pass(queue: list[dict]):
    cache = load_json(QWEN_CACHE_PATH)
    todo = [item for item in queue if item["local_path"] and Path(item["local_path"]).exists() and image_key(item) not in cache]
    print(f"[Pass 1: Qwen4] Total queue={len(queue)}, already cached={len(queue)-len(todo)}, to process={len(todo)}")
    if not todo:
        return cache

    from mlx_vlm import load as vlm_load, generate as vlm_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    t0 = time.time()
    print(f"Loading Qwen4-35B-A3B-8bit from {QWEN_MODEL_PATH}...")
    model, processor = vlm_load(QWEN_MODEL_PATH)
    print(f"Qwen4 loaded in {time.time()-t0:.2f}s")

    for idx, item in enumerate(todo, 1):
        key = image_key(item)
        img_path = item["local_path"]
        team_hint = f" ({item['team']})" if item.get("team") else ""
        prompt_text = (
            f"You are auditing a basketball photo for a historical study of NBA shorts length.\n"
            f"Expected player: {item['player_name']}{team_hint}, NBA season: {item['season']}.\n"
            f"Inspect the image carefully and locate {item['player_name']} (if multiple players appear, focus ONLY on {item['player_name']}; if unsure who is who in a group team photo, pick the most clearly standing front-row player matching {item['player_name']}).\n"
            f"Return ONLY a single valid JSON object with these exact keys:\n"
            f"- is_valid_nba_uniform (boolean): true ONLY if the target player is wearing an NBA basketball jersey and shorts (false for street clothes, suit, FIBA/Olympic/national team jersey, college jersey, statue, or portrait with no shorts).\n"
            f"- is_target_player_visible (boolean): true if the target player (or plausible subject matching the era/team) is clearly visible.\n"
            f"- body_visibility (string): one of 'full_body' (head to shoes/feet visible), 'head_to_ankle' (feet slightly clipped), 'head_to_knee' (knees visible, lower legs cropped), 'partial_unusable' (waist-up, headshot, or knees/shorts cropped off).\n"
            f"- pose (string): one of 'standing_upright', 'walking_jogging', 'dribbling_crouching', 'jumping_shooting', 'seated_unusable'.\n"
            f"- shorts_visibility (string): one of 'clear_both_edges' (both top waistband and bottom hem of shorts clearly visible), 'minor_occlusion' (mostly visible), 'unusable' (hidden/cropped/blocked).\n"
            f"- camera_angle (string): one of 'front_or_three_quarter', 'side_profile', 'back', 'extreme_angle'.\n"
            f"- target_person_box_1000 ([x1,y1,x2,y2]): tight bounding box of the target player in 0-1000 normalized image coords.\n"
            f"- shorts_box_1000 ([x1,y1,x2,y2]): tight bounding box of ONLY the target player's shorts (waistband top to hem bottom) in 0-1000 coords.\n"
            f"- head_top_y_1000 (int): y coord (0-1000) of top of target player's head.\n"
            f"- waistband_y_1000 (int): y coord (0-1000) of top edge of shorts waistband (where jersey meets shorts).\n"
            f"- shorts_hem_y_1000 (int): y coord (0-1000) of bottom hem edge of shorts on the straighter leg.\n"
            f"- knee_y_1000 (int): y coord (0-1000) of target player's knee joint center on that leg.\n"
            f"- shoe_bottom_y_1000 (int or null): y coord (0-1000) of bottom of target player's lowest shoe/foot (null if cropped off).\n"
            f"- hem_vs_knee (string): one of 'high_mid_thigh', 'mid_thigh', 'above_knee', 'at_knee', 'below_knee'.\n"
            f"- notes (string): short 6-word observation."
        )
        t1 = time.time()
        try:
            prompt = apply_chat_template(processor, model.config, prompt_text, num_images=1, enable_thinking=False)
            out = vlm_generate(model, processor, prompt, image=[img_path], max_tokens=340, temperature=0.0)
            parsed = extract_json_from_text(out.text)
            if parsed is None:
                parsed = {"parse_error": True, "raw": out.text[:300]}
        except Exception as e:
            parsed = {"error": str(e)}

        cache[key] = {
            "season": item["season"],
            "player_name": item["player_name"],
            "local_path": img_path,
            "qwen": parsed,
            "elapsed_s": round(time.time() - t1, 2),
        }
        status = "OK" if (parsed.get("is_valid_nba_uniform") and parsed.get("shorts_visibility") != "unusable" and parsed.get("body_visibility") in ("full_body", "head_to_ankle", "head_to_knee") and parsed.get("pose") != "seated_unusable") else "SKIP"
        if idx % 10 == 0 or idx == len(todo) or idx <= 5:
            print(f"  [{idx}/{len(todo)}] {item['season']} {item['player_name'][:20]:20s} -> {status} ({parsed.get('body_visibility')}, {parsed.get('pose')}, {parsed.get('hem_vs_knee')}) [{cache[key]['elapsed_s']}s]")
        if idx % 15 == 0 or idx == len(todo):
            save_json(QWEN_CACHE_PATH, cache)

    return cache


# =============================================================================
# PASS 2: Apple Vision Body Pose + SAM3.1 Pixel Segmentation & Geometry
# =============================================================================
def detect_vision_poses(img_path: Path, W: int, H: int) -> list[dict]:
    """Run native macOS Vision human body pose detection on an image file."""
    file_url = NSURL.fileURLWithPath_(str(img_path.resolve()))
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(file_url, None)
    req = Vision.VNDetectHumanBodyPoseRequest.alloc().init()
    ok, err = handler.performRequests_error_([req], None)
    if not ok or not req.results():
        return []

    joint_map = {
        "nose": Vision.VNHumanBodyPoseObservationJointNameNose,
        "left_eye": Vision.VNHumanBodyPoseObservationJointNameLeftEye,
        "right_eye": Vision.VNHumanBodyPoseObservationJointNameRightEye,
        "left_ear": Vision.VNHumanBodyPoseObservationJointNameLeftEar,
        "right_ear": Vision.VNHumanBodyPoseObservationJointNameRightEar,
        "neck": Vision.VNHumanBodyPoseObservationJointNameNeck,
        "left_shoulder": Vision.VNHumanBodyPoseObservationJointNameLeftShoulder,
        "right_shoulder": Vision.VNHumanBodyPoseObservationJointNameRightShoulder,
        "root": Vision.VNHumanBodyPoseObservationJointNameRoot,
        "left_hip": Vision.VNHumanBodyPoseObservationJointNameLeftHip,
        "right_hip": Vision.VNHumanBodyPoseObservationJointNameRightHip,
        "left_knee": Vision.VNHumanBodyPoseObservationJointNameLeftKnee,
        "right_knee": Vision.VNHumanBodyPoseObservationJointNameRightKnee,
        "left_ankle": Vision.VNHumanBodyPoseObservationJointNameLeftAnkle,
        "right_ankle": Vision.VNHumanBodyPoseObservationJointNameRightAnkle,
    }

    poses = []
    for obs in req.results():
        pts, _ = obs.recognizedPointsForGroupKey_error_(Vision.VNHumanBodyPoseObservationJointsGroupNameAll, None)
        if not pts:
            continue
        joints = {}
        for name, jkey in joint_map.items():
            p = pts.get(jkey)
            if p and p.confidence() >= 0.15:
                x = float(p.location().x) * W
                y = (1.0 - float(p.location().y)) * H
                joints[name] = [round(x, 1), round(y, 1), round(float(p.confidence()), 3)]
        if joints:
            poses.append(joints)
    return poses


def dist2d(a: list[float], b: list[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def knee_angle_deg(hip: list[float], knee: list[float], ankle: list[float]) -> float:
    v1 = (hip[0] - knee[0], hip[1] - knee[1])
    v2 = (ankle[0] - knee[0], ankle[1] - knee[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-3 or n2 < 1e-3:
        return 180.0
    cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def mask_to_polygon_1000(mask_crop: np.ndarray, crop_box: tuple[int, int, int, int], full_w: int, full_h: int) -> list[list[int]]:
    """Extract simplified contour polygon of a crop mask in full-image 0-1000 coords."""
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


def measure_shorts_from_mask_and_pose(
    shorts_mask: np.ndarray,
    person_mask: np.ndarray | None,
    joints: dict,
    qwen: dict,
    crop_box: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
    height_in: float,
    start_year: int,
) -> dict | None:
    """
    Core geometric measurement engine combining:
      - SAM3.1 pixel masks (shorts + person)
      - Apple Vision anatomical joints
      - Qwen4 visual landmark cross-check
      - Known official player height
    """
    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = cx1 - cx0, cy1 - cy0

    ys, xs = np.where(shorts_mask > 0)
    if len(ys) < 60:
        return None

    # --- 1. Measure shorts pixel length along thigh axis (avoiding wide-stride vertical inflation) ---
    sx_min, sx_max = int(xs.min()), int(xs.max())
    sy_min, sy_max = int(ys.min()), int(ys.max())
    sw = max(1, sx_max - sx_min)

    # Robust waistband top y (across middle 60% of shorts horizontal extent)
    mid_x1 = sx_min + int(0.20 * sw)
    mid_x2 = sx_max - int(0.20 * sw)
    mid_cols = (xs >= mid_x1) & (xs <= mid_x2)
    waist_y_crop = float(np.percentile(ys[mid_cols], 3)) if mid_cols.sum() > 20 else float(np.percentile(ys, 3))

    # Measure along thigh direction if hip & knee joints exist; otherwise column-wise robust vertical span
    thigh_lengths = []
    hem_y_candidates = []
    knee_y_vals = []
    chosen_axis = [0.0, 1.0]

    for side in ("left", "right"):
        hk, kk = f"{side}_hip", f"{side}_knee"
        if hk in joints and kk in joints:
            hip = joints[hk]
            knee = joints[kk]
            knee_y_vals.append(knee[1])
            vx, vy = knee[0] - hip[0], knee[1] - hip[1]
            vnorm = math.hypot(vx, vy)
            if vnorm > 15 and vy > 0:  # thigh pointing downward
                ux, uy = vx / vnorm, vy / vnorm
                # Select shorts mask pixels belonging to this thigh (within half-width of thigh centerline)
                # Perpendicular distance from point (x,y) to line through hip along u:
                dx = xs - hip[0]
                dy = ys - hip[1]
                proj = dx * ux + dy * uy
                perp = np.abs(dx * (-uy) + dy * ux)
                strip = perp <= max(0.32 * sw, 14.0)
                if strip.sum() >= 35:
                    p_top = float(np.percentile(proj[strip], 3))
                    p_bot = float(np.percentile(proj[strip], 97))
                    seg_len = p_bot - p_top
                    # Also check leg angle from vertical; prefer the straighter leg
                    vert_cos = uy
                    if seg_len > 15 and vert_cos > 0.65:
                        thigh_lengths.append((vert_cos, seg_len, hip[1] + p_bot * uy, [ux, uy]))

    if thigh_lengths:
        # Sort by vertical alignment (straightest leg is least foreshortened/twisted)
        thigh_lengths.sort(key=lambda t: -t[0])
        if len(thigh_lengths) == 2 and abs(thigh_lengths[0][0] - thigh_lengths[1][0]) < 0.08:
            shorts_px = 0.5 * (thigh_lengths[0][1] + thigh_lengths[1][1])
            hem_y_crop = 0.5 * (thigh_lengths[0][2] + thigh_lengths[1][2])
        else:
            shorts_px = thigh_lengths[0][1]
            hem_y_crop = thigh_lengths[0][2]
        chosen_axis = thigh_lengths[0][3]
    else:
        # Fallback: compute column-wise shorts height across core columns and take 75th percentile
        # (ignores wide striding split gap while capturing true outseam height)
        col_heights = []
        for col in range(sx_min + int(0.12 * sw), sx_max - int(0.12 * sw) + 1):
            cy = ys[xs == col]
            if len(cy) >= 8:
                col_heights.append(float(np.percentile(cy, 97) - np.percentile(cy, 3)))
        if col_heights:
            shorts_px = float(np.percentile(col_heights, 80))
            hem_y_crop = waist_y_crop + shorts_px
        else:
            hem_y_crop = float(np.percentile(ys, 97))
            shorts_px = hem_y_crop - waist_y_crop

    if shorts_px < 12:
        return None

    # --- 2. Compute Pixels-Per-Inch Scale (ppi) using multiple cross-checked methods ---
    # Head top from SAM3 person mask (or Qwen4 fallback)
    if person_mask is not None and person_mask.sum() > 200:
        pys, pxs = np.where(person_mask > 0)
        mask_head_y = float(np.percentile(pys, 0.5))
        mask_foot_y = float(np.percentile(pys, 99.5))
        mask_span_px = mask_foot_y - mask_head_y
    else:
        mask_head_y = (qwen.get("head_top_y_1000") or 0) / 1000.0 * full_h - cy0
        q_shoe = qwen.get("shoe_bottom_y_1000")
        mask_foot_y = (q_shoe / 1000.0 * full_h - cy0) if q_shoe else ch
        mask_span_px = mask_foot_y - mask_head_y

    # Note on shoe sole thickness:
    # Pre-2019 NBA listed heights were in-shoes (~1" included); post-2019 official heights are barefoot,
    # so in-game sneakers add ~1.2" to visible head-to-sole span.
    effective_full_height_in = height_in + (1.15 if start_year >= 2019 else 0.25)

    # Check knee bend angle from Vision Pose
    leg_angles = []
    leg_bone_sums = []
    femur_lengths = []
    for side in ("left", "right"):
        hk, kk, ak = f"{side}_hip", f"{side}_knee", f"{side}_ankle"
        if hk in joints and kk in joints:
            femur_lengths.append(dist2d(joints[hk], joints[kk]))
            if ak in joints:
                ang = knee_angle_deg(joints[hk], joints[kk], joints[ak])
                leg_angles.append(ang)
                leg_bone_sums.append(dist2d(joints[hk], joints[kk]) + dist2d(joints[kk], joints[ak]))

    avg_knee_angle = float(np.mean(leg_angles)) if leg_angles else 170.0
    body_vis = qwen.get("body_visibility", "full_body")
    pose_type = qwen.get("pose", "standing_upright")

    # Method A: Full-body standing mask height
    # Physics invariant: on a true unoccluded full-body standing person, the shorts waistband
    # sits ~35%-52% down from crown to floor. If waist_frac > 0.53, legs are bent/kneeling/cropped!
    waist_frac = (waist_y_crop - mask_head_y) / max(1.0, mask_span_px)
    ppi_mask = None
    if body_vis == "full_body" and mask_span_px > 120 and 0.30 <= waist_frac <= 0.53:
        if pose_type in ("standing_upright", "walking_jogging") and avg_knee_angle >= 148:
            ppi_mask = mask_span_px / effective_full_height_in
        elif pose_type == "jumping_shooting" and avg_knee_angle >= 145:
            ppi_mask = mask_span_px / effective_full_height_in
        elif pose_type == "dribbling_crouching" and 0.32 <= waist_frac <= 0.51:
            ppi_mask = mask_span_px / (0.94 * effective_full_height_in)
        elif not leg_angles:
            ppi_mask = mask_span_px / effective_full_height_in

    # Method B: Articulated skeleton height (head_top -> neck -> mid_hip -> knee -> ankle = 95.5% of height!)
    ppi_skel = None
    mid_hip = None
    if "left_hip" in joints and "right_hip" in joints:
        mid_hip = [0.5 * (joints["left_hip"][0] + joints["right_hip"][0]), 0.5 * (joints["left_hip"][1] + joints["right_hip"][1])]
    elif "root" in joints:
        mid_hip = joints["root"][:2]
    elif "left_hip" in joints:
        mid_hip = joints["left_hip"][:2]
    elif "right_hip" in joints:
        mid_hip = joints["right_hip"][:2]

    if "neck" in joints and mid_hip and leg_bone_sums:
        torso_px = dist2d(joints["neck"], mid_hip)
        # Head top to neck: use SAM3 head top if plausible, else nose/eye anatomical proxy
        head_to_neck_raw = joints["neck"][1] - mask_head_y
        # Anatomically head_top->neck is ~0.55 * (neck->hip)
        if 0.35 * torso_px <= head_to_neck_raw <= 0.85 * torso_px:
            head_to_neck_px = head_to_neck_raw
        else:
            head_to_neck_px = 0.54 * torso_px
        # Use straighter/longer leg to avoid foreshortened bent-back leg
        leg_px = max(leg_bone_sums) if len(leg_bone_sums) == 2 and (max(leg_bone_sums) / max(min(leg_bone_sums), 1e-3) > 1.15) else float(np.mean(leg_bone_sums))
        head_to_ankle_px = head_to_neck_px + torso_px + leg_px
        if head_to_ankle_px > 100:
            # Barefoot height -> ankle is 95.5% of stature
            barefoot_in = height_in if start_year >= 2019 else (height_in - 1.0)
            ppi_skel = head_to_ankle_px / (0.955 * barefoot_in)

    # Method C: Head-to-knee anatomical calibration (fallback for cropped lower legs / head_to_knee shots)
    ppi_knee = None
    if "neck" in joints and mid_hip and femur_lengths:
        torso_px = dist2d(joints["neck"], mid_hip)
        head_to_neck_raw = joints["neck"][1] - mask_head_y
        head_to_neck_px = head_to_neck_raw if (0.35 * torso_px <= head_to_neck_raw <= 0.85 * torso_px) else (0.54 * torso_px)
        femur_px = max(femur_lengths)
        head_to_knee_px = head_to_neck_px + torso_px + femur_px
        if head_to_knee_px > 90:
            barefoot_in = height_in if start_year >= 2019 else (height_in - 1.0)
            ppi_knee = head_to_knee_px / (0.715 * barefoot_in)
    elif body_vis == "head_to_knee" and qwen.get("knee_y_1000") and qwen.get("head_top_y_1000"):
        hk_px = (qwen["knee_y_1000"] - qwen["head_top_y_1000"]) / 1000.0 * full_h
        if hk_px > 90:
            barefoot_in = height_in if start_year >= 2019 else (height_in - 1.0)
            ppi_knee = hk_px / (0.715 * barefoot_in)

    # Method D: Full-body head_to_ankle mask (strict waist_frac <= 0.53 rejects thigh-cropped or kneeling poses!)
    ppi_ankle_mask = None
    if body_vis == "head_to_ankle" and mask_span_px > 120 and 0.30 <= waist_frac <= 0.53 and pose_type in ("standing_upright", "walking_jogging"):
        barefoot_in = height_in if start_year >= 2019 else (height_in - 1.0)
        ppi_ankle_mask = mask_span_px / (0.955 * barefoot_in)

    # Method E: Head-to-knee mask calibration (strict waist_frac 0.44-0.63 when lower legs cropped right at knee)
    ppi_knee_mask = None
    if body_vis == "head_to_knee" and mask_span_px > 110 and 0.44 <= waist_frac <= 0.63 and pose_type in ("standing_upright", "walking_jogging"):
        barefoot_in = height_in if start_year >= 2019 else (height_in - 1.0)
        ppi_knee_mask = mask_span_px / (0.73 * barefoot_in)

    # Combine best available scale estimates (torso_calibration dropped — too noisy on angled/cropped photos)
    scale_method = None
    ppi = None
    confidence = "medium"

    if ppi_mask and ppi_skel:
        rel_diff = abs(ppi_mask - ppi_skel) / max(ppi_mask, ppi_skel)
        if rel_diff <= 0.14:
            ppi = 0.55 * ppi_mask + 0.45 * ppi_skel
            scale_method = "hybrid_mask_skeleton"
            confidence = "high"
        else:
            if pose_type == "standing_upright" and avg_knee_angle >= 165:
                ppi = ppi_mask
                scale_method = "standing_mask"
                confidence = "high"
            else:
                ppi = ppi_skel
                scale_method = "articulated_skeleton"
                confidence = "medium"
    elif ppi_skel:
        ppi = ppi_skel
        scale_method = "articulated_skeleton"
        confidence = "high" if body_vis in ("full_body", "head_to_ankle") else "medium"
    elif ppi_mask:
        ppi = ppi_mask
        scale_method = "standing_mask"
        confidence = "high" if pose_type == "standing_upright" else "medium"
    elif ppi_ankle_mask:
        ppi = ppi_ankle_mask
        scale_method = "head_to_ankle_mask"
        confidence = "medium"
    elif ppi_knee and ppi_knee_mask and abs(ppi_knee - ppi_knee_mask) / max(ppi_knee, ppi_knee_mask) <= 0.16:
        ppi = 0.5 * (ppi_knee + ppi_knee_mask)
        scale_method = "head_to_knee_calibration"
        confidence = "medium"
    elif ppi_knee:
        ppi = ppi_knee
        scale_method = "head_to_knee_calibration"
        confidence = "low"
    elif ppi_knee_mask:
        ppi = ppi_knee_mask
        scale_method = "head_to_knee_mask"
        confidence = "low"
    else:
        return None

    outseam_in = shorts_px / ppi
    outseam_cm = outseam_in * 2.54
    pct_height = (outseam_in / height_in) * 100.0

    # Hem relative to knee (negative = above knee, positive = below knee)
    knee_y_crop = None
    if knee_y_vals:
        knee_y_crop = float(np.mean(knee_y_vals))
    elif qwen.get("knee_y_1000"):
        knee_y_crop = qwen["knee_y_1000"] / 1000.0 * full_h - cy0

    hem_to_knee_in = round((hem_y_crop - knee_y_crop) / ppi, 2) if knee_y_crop is not None else None

    # --- 3. Independent Qwen4 Landmark Cross-Check ---
    qwen_outseam_in = None
    q_wb, q_hm, q_hd, q_sh = qwen.get("waistband_y_1000"), qwen.get("shorts_hem_y_1000"), qwen.get("head_top_y_1000"), qwen.get("shoe_bottom_y_1000")
    if q_wb is not None and q_hm is not None and q_hd is not None and q_sh is not None and (q_sh - q_hd) > 180 and (q_hm > q_wb):
        qwen_outseam_in = round(((q_hm - q_wb) / (q_sh - q_hd)) * effective_full_height_in, 2)

    # Physical & cross-validation sanity checks
    flags = []
    if outseam_in < 8.8 or outseam_in > 25.0:
        flags.append(f"out_of_physical_range:{outseam_in:.1f}")
    if pct_height < 11.5 or pct_height > 32.5:
        flags.append(f"out_of_pct_range:{pct_height:.1f}")
    if qwen_outseam_in is not None and abs(outseam_in - qwen_outseam_in) > 4.2 and pose_type == "standing_upright":
        flags.append(f"qwen_disagreement:{outseam_in:.1f}_vs_{qwen_outseam_in:.1f}")
    # Check hem_vs_knee consistency
    q_hvk = qwen.get("hem_vs_knee")
    if hem_to_knee_in is not None and q_hvk:
        if q_hvk == "below_knee" and hem_to_knee_in < -2.5:
            flags.append(f"knee_mismatch:{q_hvk}_vs_{hem_to_knee_in}")
        elif q_hvk in ("high_mid_thigh", "mid_thigh") and hem_to_knee_in > 0.5:
            flags.append(f"knee_mismatch:{q_hvk}_vs_{hem_to_knee_in}")
        elif q_hvk == "above_knee" and hem_to_knee_in > 2.0:
            flags.append(f"knee_mismatch:{q_hvk}_vs_{hem_to_knee_in}")

    # Convert crop coordinates back to full-image 0-1000 normalized overlay geometry for the frontend!
    def to_1000(x_c: float, y_c: float) -> list[int]:
        return [
            max(0, min(1000, int(round((x_c + cx0) / full_w * 1000)))),
            max(0, min(1000, int(round((y_c + cy0) / full_h * 1000)))),
        ]

    joints_1000 = {k: to_1000(v[0], v[1]) for k, v in joints.items()}
    shorts_poly_1000 = mask_to_polygon_1000(shorts_mask, crop_box, full_w, full_h)

    return {
        "outseam_in": round(outseam_in, 2),
        "outseam_cm": round(outseam_cm, 1),
        "pct_height": round(pct_height, 2),
        "hem_to_knee_in": hem_to_knee_in,
        "shorts_px": round(shorts_px, 1),
        "px_per_inch": round(ppi, 3),
        "scale_method": scale_method,
        "confidence": confidence,
        "knee_angle_deg": round(avg_knee_angle, 1),
        "qwen_outseam_in": qwen_outseam_in,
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
            "shorts_box_1000": [
                *to_1000(sx_min, sy_min),
                *to_1000(sx_max, sy_max),
            ],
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


def run_sam_pass(queue: list[dict], qwen_cache: dict):
    cv_cache = load_json(CV_CACHE_PATH)

    # Filter to images that passed Qwen4 visual audit and aren't yet measured
    eligible = []
    for item in queue:
        key = image_key(item)
        if key in cv_cache:
            continue
        qentry = qwen_cache.get(key)
        if not qentry:
            continue
        q = qentry.get("qwen", {})
        if not q.get("is_valid_nba_uniform"):
            continue
        if q.get("shorts_visibility") == "unusable":
            continue
        if q.get("body_visibility") not in ("full_body", "head_to_ankle", "head_to_knee"):
            continue
        if q.get("pose") == "seated_unusable":
            continue
        if not item.get("local_path") or not Path(item["local_path"]).exists():
            continue
        eligible.append((key, item, q))

    print(f"[Pass 2: SAM3.1 + Vision Pose] Eligible to measure: {len(eligible)} (already cached: {len(cv_cache)})")
    if not eligible:
        return cv_cache

    from mlx_cv.models.sam3 import SAM3Processor
    t0 = time.time()
    print(f"Loading SAM3.1 from {SAM3_MODEL_PATH}...")
    sam = SAM3Processor.from_pretrained(SAM3_MODEL_PATH)
    print(f"SAM3.1 loaded in {time.time()-t0:.2f}s")

    tmp_crop_path = DATA_DIR / "_tmp_crop.jpg"

    for idx, (key, item, q) in enumerate(eligible, 1):
        t1 = time.time()
        img = Image.open(item["local_path"]).convert("RGB")
        W, H = img.size

        # Crop around Qwen4's target_person_box_1000 with 14% padding
        pbox = q.get("target_person_box_1000")
        if pbox and len(pbox) == 4 and pbox[2] > pbox[0] + 40 and pbox[3] > pbox[1] + 80:
            px1, py1, px2, py2 = pbox[0] / 1000 * W, pbox[1] / 1000 * H, pbox[2] / 1000 * W, pbox[3] / 1000 * H
            pad_x = 0.14 * (px2 - px1)
            pad_y = 0.08 * (py2 - py1)
            cx0 = max(0, int(px1 - pad_x))
            cy0 = max(0, int(py1 - pad_y))
            cx1 = min(W, int(px2 + pad_x))
            cy1 = min(H, int(py2 + pad_y))
        else:
            cx0, cy0, cx1, cy1 = 0, 0, W, H

        crop = img.crop((cx0, cy0, cx1, cy1))
        cw, ch = crop.size
        crop.save(tmp_crop_path, quality=95)

        # Map Qwen4 boxes into crop pixel coordinates
        q_pbox_crop = None
        if pbox and len(pbox) == 4:
            q_pbox_crop = [pbox[0] / 1000 * W - cx0, pbox[1] / 1000 * H - cy0, pbox[2] / 1000 * W - cx0, pbox[3] / 1000 * H - cy0]
        sbox = q.get("shorts_box_1000")
        q_sbox_crop = None
        if sbox and len(sbox) == 4 and sbox[2] > sbox[0] and sbox[3] > sbox[1]:
            q_sbox_crop = [sbox[0] / 1000 * W - cx0, sbox[1] / 1000 * H - cy0, sbox[2] / 1000 * W - cx0, sbox[3] / 1000 * H - cy0]

        # 1. SAM3 "person" segmentation
        person_mask = None
        person_score = 0.0
        try:
            rp = sam.predict(crop, "person")
            if rp.detections.boxes is not None and len(rp.detections.boxes) > 0:
                best_i = 0
                best_val = -1.0
                for i, b in enumerate(rp.detections.boxes):
                    sc = float(rp.detections.scores[i])
                    if sc < 0.25:
                        continue
                    val = sc
                    if q_pbox_crop:
                        val = 0.7 * box_iou(b.tolist(), q_pbox_crop) + 0.3 * sc
                    if val > best_val:
                        best_val = val
                        best_i = i
                if best_val > 0.2:
                    person_mask = np.asarray(rp.masks.data[best_i]) > 0.5
                    person_score = float(rp.detections.scores[best_i])
        except Exception as e:
            pass

        # 2. SAM3 "basketball shorts" segmentation (fallback "shorts")
        shorts_mask = None
        shorts_score = 0.0
        shorts_iou = 0.0
        for sprompt in ("basketball shorts", "shorts"):
            try:
                rs = sam.predict(crop, sprompt)
                if rs.detections.boxes is not None and len(rs.detections.boxes) > 0:
                    best_i = -1
                    best_val = -1.0
                    best_iou = 0.0
                    for i, b in enumerate(rs.detections.boxes):
                        sc = float(rs.detections.scores[i])
                        if sc < 0.20:
                            continue
                        blist = b.tolist()
                        # Must be mostly inside target person box if we have it
                        if q_pbox_crop and box_overlap_frac(blist, q_pbox_crop) < 0.45:
                            continue
                        iou = box_iou(blist, q_sbox_crop) if q_sbox_crop else sc
                        val = 0.75 * iou + 0.25 * sc
                        if val > best_val:
                            best_val = val
                            best_i = i
                            best_iou = iou
                    if best_i >= 0 and (best_iou >= 0.28 or not q_sbox_crop):
                        shorts_mask = np.asarray(rs.masks.data[best_i]) > 0.5
                        shorts_score = float(rs.detections.scores[best_i])
                        shorts_iou = best_iou
                        break
            except Exception:
                pass

        # 3. Apple Vision Human Body Pose on the crop
        poses = detect_vision_poses(tmp_crop_path, cw, ch)
        best_joints = {}
        if poses:
            # Pick pose with most joints inside target person box/mask
            best_cnt = -1
            for pj in poses:
                cnt = 0
                for jname, (jx, jy, jc) in pj.items():
                    ix, iy = int(max(0, min(cw - 1, jx))), int(max(0, min(ch - 1, jy)))
                    if person_mask is not None:
                        if person_mask[iy, ix]:
                            cnt += 2
                    elif q_pbox_crop:
                        if q_pbox_crop[0] <= jx <= q_pbox_crop[2] and q_pbox_crop[1] <= jy <= q_pbox_crop[3]:
                            cnt += 1
                    else:
                        cnt += 1
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_joints = pj

        # 4. Compute geometric measurement
        meas = None
        if shorts_mask is not None:
            meas = measure_shorts_from_mask_and_pose(
                shorts_mask=shorts_mask,
                person_mask=person_mask,
                joints=best_joints,
                qwen=q,
                crop_box=(cx0, cy0, cx1, cy1),
                full_w=W,
                full_h=H,
                height_in=item["height_in"],
                start_year=item["start_year"],
            )

        cv_cache[key] = {
            "season": item["season"],
            "player_name": item["player_name"],
            "local_path": item["local_path"],
            "sam_person_score": round(person_score, 3),
            "sam_shorts_score": round(shorts_score, 3),
            "sam_shorts_iou_qwen": round(shorts_iou, 3),
            "vision_joints_count": len(best_joints),
            "measurement": meas,
            "elapsed_s": round(time.time() - t1, 2),
        }

        if idx % 20 == 0 or idx == len(eligible) or idx <= 5:
            if meas:
                print(f"  [{idx}/{len(eligible)}] {item['season']} {item['player_name'][:18]:18s} -> {meas['outseam_in']:5.2f}\" ({meas['scale_method']}, conf={meas['confidence']}, qa={meas['qa_passed']}) [{cv_cache[key]['elapsed_s']}s]")
            else:
                print(f"  [{idx}/{len(eligible)}] {item['season']} {item['player_name'][:18]:18s} -> NO_MASK [{cv_cache[key]['elapsed_s']}s]")
        if idx % 30 == 0 or idx == len(eligible):
            save_json(CV_CACHE_PATH, cv_cache)

    if tmp_crop_path.exists():
        tmp_crop_path.unlink()
    return cv_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", default="data/download_queue.json")
    parser.add_argument("--mode", choices=["all", "qwen", "sam"], default="all")
    args = parser.parse_args()

    queue = json.loads(Path(args.queue).read_text())
    if args.mode in ("all", "qwen"):
        qwen_cache = run_qwen_pass(queue)
    else:
        qwen_cache = load_json(QWEN_CACHE_PATH)

    if args.mode in ("all", "sam"):
        run_sam_pass(queue, qwen_cache)


if __name__ == "__main__":
    main()
