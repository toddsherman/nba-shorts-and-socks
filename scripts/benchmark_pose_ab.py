"""
Rigorous Multi-Pose A/B Precision Benchmark:
Compares our current Apple Vision (bin/pose3d) baseline against:
  1. RTMW3D-X alone (133-kpt 2D + corrected metric 3D Z + heels)
  2. ViTPose+ Huge 2D + RTMW3D-X 3D Z + RTMW3D-X heels (hybrid)
  3. Consensus 2D (confidence-weighted ViTPose+ Huge + RTMW3D-X) + RTMW3D-X 3D Z + heels

Evaluated strictly apples-to-apples on:
  - ALL multi-pose shorts groups (every player-season with >=2 verified photos)
  - Stratified cross-pose shorts set (all 4 poses + Apple Vision 3D fallback photos)
  - ALL multi-pose sock groups (every player-season with >=2 clean sock photos)
  - Rescue audit on the sock candidates previously dropped for missing Apple Vision leg joints

Zero post-hoc pose fitting: pure rigid-body 3D geometry only.
"""
import json
import math
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from rtmlib.tools.pose_estimation import RTMPose3d
from transformers import AutoProcessor, VitPoseForPoseEstimation

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_shorts_3d import measure_shorts_pose_aware, dist2d

DB_PATH = Path("data/v3_cache.sqlite")
RTMW_ONNX = "/Users/toddsherman/Local Models/RTMW-WholeBody/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx"
VITPOSE_DIR = "/Users/toddsherman/Local Models/vitpose-plus-huge"

# COCO-17 indices shared by both ViTPose+ Huge and RTMW3D-X (first 17 of 133):
# 0=nose, 1=leye, 2=reye, 3=lear, 4=rear, 5=lsh, 6=rsh, 7=lelb, 8=relb,
# 9=lwri, 10=rwri, 11=lhip, 12=rhip, 13=lknee, 14=rknee, 15=lank, 16=rank
# RTMW3D-X Foot keypoints: 17=l_big_toe, 18=l_small_toe, 19=l_heel, 20=r_big_toe, 21=r_small_toe, 22=r_heel
COCO_MAP = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}
FOOT_MAP = {
    "left_big_toe": 17,
    "left_heel": 19,
    "right_big_toe": 20,
    "right_heel": 22,
}


def rasterize_polygon_1000(poly_1000: list[list[int]], crop_box: tuple[int, int, int, int], W: int, H: int) -> np.ndarray:
    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
    mask = np.zeros((ch, cw), dtype=np.uint8)
    if not poly_1000 or len(poly_1000) < 3:
        return mask
    pts = np.array([
        [int(round(p[0] * W / 1000.0)) - cx0, int(round(p[1] * H / 1000.0)) - cy0]
        for p in poly_1000
    ], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def build_synthetic_person_mask(head_y_1000: int, foot_y_1000: int, crop_box: tuple[int, int, int, int], W: int, H: int) -> np.ndarray:
    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
    mask = np.zeros((ch, cw), dtype=np.uint8)
    hy = max(0, min(ch - 1, int(round(head_y_1000 * H / 1000.0)) - cy0))
    fy = max(hy + 1, min(ch - 1, int(round(foot_y_1000 * H / 1000.0)) - cy0))
    # Fill central vertical strip so percentiles 0.5 and 99.5 recover exact head_y and foot_y
    x0, x1 = max(0, cw // 4), min(cw, 3 * cw // 4)
    if x1 <= x0:
        x0, x1 = 0, cw
    mask[hy:fy + 1, x0:x1] = 1
    return mask


def run_rtmw_and_vitpose(items: list[dict]) -> dict[str, dict]:
    """Run RTMW3D-X (CPU) and ViTPose+ Huge (MPS batch=16) on all benchmark items."""
    print(f"Loading RTMW3D-X from {RTMW_ONNX}...")
    t0 = time.time()
    rtm = RTMPose3d(
        onnx_model=RTMW_ONNX,
        model_input_size=(288, 384),
        backend="onnxruntime",
        device="cpu",
    )
    print(f"  Loaded RTMW3D-X in {time.time()-t0:.2f}s")

    # Stage 1: RTMW3D-X
    t1 = time.time()
    rtm_out = {}
    valid_items = []
    for it in items:
        img = cv2.imread(it["local_path"])
        if img is None:
            continue
        H, W = img.shape[:2]
        c = it["crop_box_1000"]
        bx = [c[0] * W / 1000.0, c[1] * H / 1000.0, c[2] * W / 1000.0, c[3] * H / 1000.0]
        k3d, scores, simcc, k2d = rtm(img, bboxes=[bx])
        # Decode Z cleanly using true simcc_z width = 576 -> max loc = 288, center = 144!
        z_m = (simcc[0, :, 2] / 144.0 - 1.0) * 2.1744869
        rtm_out[it["obs_key"]] = {
            "W": W,
            "H": H,
            "bbox": bx,
            "rtm_k2d": k2d[0, :23].tolist(),   # 17 body + 6 foot
            "rtm_sc": scores[0, :23].tolist(),
            "rtm_z_m": z_m[:23].tolist(),
        }
        valid_items.append((it, img, W, H, bx))
    dt_rtm = time.time() - t1
    print(f"  RTMW3D-X ran on {len(valid_items)} images in {dt_rtm:.1f}s ({len(valid_items)/max(0.1,dt_rtm):.1f} img/s)")

    # Stage 2: ViTPose+ Huge on MPS in batches of 16
    t2 = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(VITPOSE_DIR)
    model = VitPoseForPoseEstimation.from_pretrained(VITPOSE_DIR).to(device).eval()
    print(f"  Loaded ViTPose+ Huge on {device} in {time.time()-t2:.2f}s")

    t3 = time.time()
    BS = 16
    with torch.no_grad():
        for i in range(0, len(valid_items), BS):
            chunk = valid_items[i:i + BS]
            pil_imgs = []
            coco_boxes = []
            for it, img, W, H, bx in chunk:
                pil_imgs.append(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                x1, y1, x2, y2 = bx
                coco_boxes.append([[x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)]])
            inputs = processor(images=pil_imgs, boxes=coco_boxes, return_tensors="pt").to(device)
            inputs["dataset_index"] = torch.zeros(len(chunk), dtype=torch.long, device=device)
            outputs = model(**inputs)
            res = processor.post_process_pose_estimation(outputs, boxes=coco_boxes)
            for (it, img, W, H, bx), r_list in zip(chunk, res):
                if r_list:
                    kp = r_list[0]["keypoints"].cpu().numpy()   # (17, 2)
                    sc = r_list[0]["scores"].cpu().numpy()      # (17,)
                    rtm_out[it["obs_key"]]["vit_k2d"] = kp.tolist()
                    rtm_out[it["obs_key"]]["vit_sc"] = sc.tolist()
                else:
                    rtm_out[it["obs_key"]]["vit_k2d"] = None
                    rtm_out[it["obs_key"]]["vit_sc"] = None
    dt_vit = time.time() - t3
    print(f"  ViTPose+ Huge ran on {len(valid_items)} images in {dt_vit:.1f}s ({len(valid_items)/max(0.1,dt_vit):.1f} img/s)")
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return rtm_out


def build_pose_package(
    pose_data: dict,
    crop_box: tuple[int, int, int, int],
    height_in: float,
    start_year: int,
    mode: str,
    use_heels_for_scale: bool = False,
    min_sc: float = 0.35,
) -> tuple[dict, dict | None]:
    """
    Construct (joints_2d_crop, pose3d_raw) compatible with measure_shorts_pose_aware!
    mode in:
      - 'rtmw':      RTMW3D-X 2D + RTMW3D-X metric 3D Z
      - 'vitpose':   ViTPose+ Huge 2D + RTMW3D-X metric 3D Z
      - 'consensus': Confidence-weighted ViTPose+ Huge + RTMW3D-X 2D + RTMW3D-X metric 3D Z
    """
    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
    rtm_k = np.array(pose_data["rtm_k2d"], dtype=np.float64)
    rtm_s = np.array(pose_data["rtm_sc"], dtype=np.float64)
    rtm_z = np.array(pose_data["rtm_z_m"], dtype=np.float64)
    vit_k = np.array(pose_data["vit_k2d"], dtype=np.float64) if pose_data.get("vit_k2d") is not None else None
    vit_s = np.array(pose_data["vit_sc"], dtype=np.float64) if pose_data.get("vit_sc") is not None else None

    joints_2d = {}
    full_xy = {}
    for name, idx in COCO_MAP.items():
        rx, ry, rs = float(rtm_k[idx, 0]), float(rtm_k[idx, 1]), float(rtm_s[idx])
        has_v = vit_k is not None and vit_s is not None
        vx = float(vit_k[idx, 0]) if has_v else rx
        vy = float(vit_k[idx, 1]) if has_v else ry
        vs = float(vit_s[idx]) if has_v else 0.0

        if mode == "rtmw":
            x, y, s = rx, ry, rs
        elif mode == "vitpose":
            x, y, s = (vx, vy, vs) if has_v else (rx, ry, rs)
        else:  # consensus
            if has_v and vs >= min_sc and rs >= min_sc:
                # Slightly favor ViTPose+ Huge for crisp 2D localization (0.60 vs 0.40) weighted by confidence
                wv = 0.60 * vs
                wr = 0.40 * rs
                x = (wv * vx + wr * rx) / (wv + wr)
                y = (wv * vy + wr * ry) / (wv + wr)
                s = max(vs, rs)
            elif has_v and vs >= min_sc:
                x, y, s = vx, vy, vs
            else:
                x, y, s = rx, ry, rs

        if s >= min_sc:
            joints_2d[name] = [x - cx0, y - cy0, round(s, 3)]
            full_xy[name] = (x, y, s)

    # Foot keypoints from RTMW3D-X (heels + toes)
    for name, idx in FOOT_MAP.items():
        if float(rtm_s[idx]) >= 0.35:
            joints_2d[name] = [float(rtm_k[idx, 0]) - cx0, float(rtm_k[idx, 1]) - cy0, round(float(rtm_s[idx]), 3)]
            full_xy[name] = (float(rtm_k[idx, 0]), float(rtm_k[idx, 1]), float(rtm_s[idx]))

    # Synthesize neck / center_shoulder, root, and top_head (required by extract_3d_kinematics)
    if "left_shoulder" in joints_2d and "right_shoulder" in joints_2d:
        ls, rs_j = joints_2d["left_shoulder"], joints_2d["right_shoulder"]
        joints_2d["neck"] = [0.5 * (ls[0] + rs_j[0]), 0.5 * (ls[1] + rs_j[1]), min(ls[2], rs_j[2])]
        joints_2d["center_shoulder"] = joints_2d["neck"]
    if "left_hip" in joints_2d and "right_hip" in joints_2d:
        lh, rh = joints_2d["left_hip"], joints_2d["right_hip"]
        joints_2d["root"] = [0.5 * (lh[0] + rh[0]), 0.5 * (lh[1] + rh[1]), min(lh[2], rh[2])]

    # Build metric 3D skeleton in exact Apple Vision camera-space dict format:
    # {joint_name: {"u2": x_crop/cw, "v2": y_crop/ch, "x3": meters, "y3": meters, "z3": meters}}
    req = ["center_shoulder", "root", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
    if any(k not in joints_2d for k in req):
        return joints_2d, None

    # Estimate initial px_to_m self-consistently from articulated 2D+3D skeleton & player's known barefoot height!
    barefoot_m = (height_in if start_year >= 2019 else (height_in - 1.0)) * 0.0254
    # Synthesize top_head from nose + eyes + ears (or neck + 0.54 * torso)
    neck = joints_2d["neck"]
    root = joints_2d["root"]
    torso_2d = dist2d(neck, root)
    if "nose" in joints_2d and joints_2d["nose"][1] < neck[1]:
        # Nose to crown is ~0.55 * (neck - nose)
        head_top_x = joints_2d["nose"][0]
        head_top_y = joints_2d["nose"][1] - 0.55 * (neck[1] - joints_2d["nose"][1])
        head_z = float(rtm_z[0])
    else:
        head_top_x = neck[0]
        head_top_y = neck[1] - 0.54 * torso_2d
        head_z = 0.5 * (float(rtm_z[5]) + float(rtm_z[6]))
    joints_2d["top_head"] = [head_top_x, head_top_y, 0.8]

    # Map z_m for each required joint
    z_map = {
        "top_head": head_z,
        "center_shoulder": 0.5 * (float(rtm_z[5]) + float(rtm_z[6])),
        "root": 0.5 * (float(rtm_z[11]) + float(rtm_z[12])),
        "left_shoulder": float(rtm_z[5]),
        "right_shoulder": float(rtm_z[6]),
        "left_hip": float(rtm_z[11]),
        "right_hip": float(rtm_z[12]),
        "left_knee": float(rtm_z[13]),
        "right_knee": float(rtm_z[14]),
        "left_ankle": float(rtm_z[15]),
        "right_ankle": float(rtm_z[16]),
    }

    # Fixed-point iteration (3 steps) to find exact px_to_m such that articulated 3D skeleton = 0.955 * barefoot_m!
    # Start with 2D estimate:
    h_2d_px = (
        dist2d(joints_2d["top_head"], neck)
        + torso_2d
        + 0.5 * (
            dist2d(joints_2d["left_hip"], joints_2d["left_knee"])
            + dist2d(joints_2d["right_hip"], joints_2d["right_knee"])
            + dist2d(joints_2d["left_knee"], joints_2d["left_ankle"])
            + dist2d(joints_2d["right_knee"], joints_2d["right_ankle"])
        )
    )
    if h_2d_px < 40:
        return joints_2d, None
    px_to_m = (0.955 * barefoot_m) / h_2d_px
    for _ in range(4):
        def seg3(a, b):
            dx = (joints_2d[b][0] - joints_2d[a][0]) * px_to_m
            dy = (joints_2d[b][1] - joints_2d[a][1]) * px_to_m
            dz = z_map[b] - z_map[a]
            return math.sqrt(dx * dx + dy * dy + dz * dz)
        h3 = (
            seg3("top_head", "center_shoulder")
            + seg3("center_shoulder", "root")
            + 0.5 * (
                seg3("left_hip", "left_knee") + seg3("right_hip", "right_knee")
                + seg3("left_knee", "left_ankle") + seg3("right_knee", "right_ankle")
            )
        )
        if h3 > 0.3:
            px_to_m *= (0.955 * barefoot_m) / h3

    pose3d = {}
    for k, z_val in z_map.items():
        if k in joints_2d:
            xj, yj = joints_2d[k][0], joints_2d[k][1]
            pose3d[k] = {
                "u2": xj / cw,
                "v2": yj / ch,
                "x3": xj * px_to_m,
                "y3": -yj * px_to_m,  # Y-up like Apple Vision
                "z3": z_val,
            }

    return joints_2d, pose3d


def eval_shorts_config(
    label: str,
    records: list[dict],
    pose_cache: dict[str, dict],
    av_pose_cache: dict[str, dict],
    mode: str,
    multipose_keys: set[tuple[str, str]],
) -> dict:
    """Evaluate a shorts pose config across all benchmark records."""
    by_pose = defaultdict(list)
    by_mp = defaultdict(list)
    all_vals = []
    passed = 0
    locked_3d = 0
    raw_by_mp = defaultdict(list)
    raw_by_pose = defaultdict(list)
    htk_diffs = []
    orig_diffs = []

    # Compute season-controlled pose residuals (removes era confounding between 1950s upright & 2000s crouching!)
    season_vals = defaultdict(list)
    val_rows = []
    for it in records:
        obs_key = it["obs_key"]
        rec = it["rec"]
        m_orig = rec["measurement"]
        ov = m_orig["overlay"]
        W, H = it["W"], it["H"]
        c = ov["crop_box_1000"]
        crop_box = (
            max(0, int(round(c[0] * W / 1000.0))),
            max(0, int(round(c[1] * H / 1000.0))),
            min(W, int(round(c[2] * W / 1000.0))),
            min(H, int(round(c[3] * H / 1000.0))),
        )
        pose_lbl = rec.get("qwen_verdict", {}).get("pose", "unknown")
        mp_key = (rec["season"], rec["bref_id"])

        if mode == "stored_av_orig":
            res = m_orig
        else:
            shorts_mask = rasterize_polygon_1000(ov.get("shorts_polygon_1000", []), crop_box, W, H)
            person_mask = build_synthetic_person_mask(
                ov.get("head_top_y_1000", c[1]),
                ov.get("foot_bottom_y_1000", c[3]),
                crop_box, W, H,
            )
            if mode == "av_repro":
                av = av_pose_cache.get(obs_key, {})
                p3 = av.get("pose3d")
                cw, ch = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
                j2 = {}
                best_p2, best_d = None, 1e9
                for p2 in (av.get("poses2d") or []):
                    pts = [v for v in p2.values() if isinstance(v, dict) and "u2" in v]
                    if not pts:
                        continue
                    mx = sum(v["u2"] for v in pts) / len(pts)
                    my = sum(v["v2"] for v in pts) / len(pts)
                    d = math.hypot(mx - 0.5, my - 0.5)
                    if d < best_d:
                        best_d = d
                        best_p2 = p2
                if best_p2:
                    for jk, jv in best_p2.items():
                        if jv.get("conf", 0) >= 0.25:
                            j2[jk] = [jv["u2"] * cw, jv["v2"] * ch, jv["conf"]]
                elif ov.get("joints_1000"):
                    cx0, cy0 = crop_box[0], crop_box[1]
                    j2 = {k: [v[0]*W/1000.0 - cx0, v[1]*H/1000.0 - cy0, 0.9] for k, v in ov["joints_1000"].items()}
            elif mode == "hybrid_av3d_rtm3d":
                pd = pose_cache.get(obs_key)
                if not pd:
                    continue
                j2, p3_rtm = build_pose_package(pd, crop_box, rec["height_in"], rec["start_year"], "consensus")
                av = av_pose_cache.get(obs_key, {})
                p3_av = av.get("pose3d")
                p3 = p3_av if p3_av else p3_rtm
            else:
                pd = pose_cache.get(obs_key)
                if not pd:
                    continue
                j2, p3 = build_pose_package(pd, crop_box, rec["height_in"], rec["start_year"], mode)

            res = measure_shorts_pose_aware(
                shorts_mask=shorts_mask,
                person_mask=person_mask,
                joints_2d=j2,
                pose3d_raw=p3,
                qwen=rec.get("qwen_verdict", {}),
                crop_box=crop_box,
                full_w=W,
                full_h=H,
                height_in=rec["height_in"],
                start_year=rec["start_year"],
            )

        if res and res.get("qa_passed"):
            passed += 1
            if res.get("has_3d_pose"):
                locked_3d += 1
            val = res["outseam_in"]
            val_2d = res["outseam_2d_raw_in"]
            all_vals.append(val)
            by_pose[pose_lbl].append(val)
            raw_by_pose[pose_lbl].append(val_2d)
            decade = (rec["start_year"] // 5) * 5
            season_vals[decade].append(val)
            val_rows.append((decade, pose_lbl, val, val_2d))
            if mp_key in multipose_keys:
                by_mp[mp_key].append(val)
                raw_by_mp[mp_key].append(val_2d)
            orig_diffs.append(val - m_orig["outseam_in"])

    dec_means = {d: float(np.mean(vs)) for d, vs in season_vals.items()}
    pose_resid = defaultdict(list)
    pose_resid_2d = defaultdict(list)
    for dec, pl, v, v2 in val_rows:
        pose_resid[pl].append(v - dec_means[dec])
        pose_resid_2d[pl].append(v2 - dec_means[dec])

    mp_sds = [float(np.std(vs, ddof=1)) for vs in by_mp.values() if len(vs) >= 2]
    mp_raw_sds = [float(np.std(vs, ddof=1)) for vs in raw_by_mp.values() if len(vs) >= 2]
    res_means = {p: float(np.mean(vs)) for p, vs in pose_resid.items() if len(vs) >= 10}
    res_spread = max(res_means.values()) - min(res_means.values()) if len(res_means) >= 2 else 0.0
    res_2d_means = {p: float(np.mean(vs)) for p, vs in pose_resid_2d.items() if len(vs) >= 10}
    res_2d_spread = max(res_2d_means.values()) - min(res_2d_means.values()) if len(res_2d_means) >= 2 else 0.0

    print(f"\n[{label}]")
    print(f"  Passed QA: {passed}/{len(records)} ({passed/len(records)*100:.1f}%) | 3D Locked: {locked_3d}/{max(1,passed)} ({locked_3d/max(1,passed)*100:.1f}%)")
    print(f"  Multi-pose groups (>=2): {len(mp_sds)} | Within-player SD: {np.mean(mp_sds):.3f}\" (median={np.median(mp_sds):.3f}\") [2D raw: {np.mean(mp_raw_sds):.3f}\"]")
    print(f"  Mean outseam: {np.mean(all_vals):.2f}\" | Mean diff vs orig: {np.mean(orig_diffs):+.2f}\" (MAD={np.mean(np.abs(orig_diffs)):.2f}\")")
    print(f"  Era-controlled 4-pose bias: " + " | ".join(f"{k[:6]}={v:+.2f}\"" for k, v in sorted(res_means.items())) + f"  -> spread={res_spread:.2f}\" [2D: {res_2d_spread:.2f}\"]")
    return {
        "label": label,
        "passed": passed,
        "n": len(records),
        "locked_3d_pct": round(locked_3d / max(1, passed) * 100.0, 1),
        "mp_groups": len(mp_sds),
        "mp_sd_mean": round(float(np.mean(mp_sds)), 3),
        "mp_sd_med": round(float(np.median(mp_sds)), 3),
        "pose_spread": round(res_spread, 3),
    }


def eval_socks_pose_consistency(
    sock_records: list[dict],
    pose_cache: dict[str, dict],
    av_pose_cache: dict[str, dict],
    dropped_leg_records: list[dict],
) -> None:
    """
    Compare Apple Vision vs RTMW3D-X / ViTPose+ Huge / Consensus on:
      1. Multi-pose sock height consistency (re-projecting stored SAM3 cuff/ankle/knee masks onto new knee-ankle axes!)
      2. Tibia 3D lock rate & ankle-to-knee localization
      3. Rescue rate on the sock photos previously dropped for no_leg_joints / no_valid_shin_geometry!
    """
    print("\n" + "=" * 76)
    print("SOCK HEIGHT BENCHMARK: Multi-Pose Consistency + Dropped-Leg Rescue Audit")
    print("=" * 76)

    for mode_name in ["stored_av", "rtmw", "vitpose", "consensus"]:
        by_mp = defaultdict(list)
        by_pose = defaultdict(list)
        passed = 0
        locked_3d = 0
        for it in sock_records:
            obs_key = it["obs_key"]
            rec = it["rec"]
            sm = it["sock_res"]
            mp_key = (rec["season"], rec["bref_id"])
            pose_lbl = rec.get("qwen_verdict", {}).get("pose", "unknown")

            if mode_name == "stored_av":
                val = sm["sock_height_in"]
                passed += 1
                if sm.get("has_3d_pose"):
                    locked_3d += 1
                by_mp[mp_key].append(val)
                by_pose[pose_lbl].append(val)
                continue

            pd = pose_cache.get(obs_key)
            if not pd:
                continue
            W, H = pd["W"], pd["H"]
            rtm_k = np.array(pd["rtm_k2d"], dtype=np.float64)
            rtm_s = np.array(pd["rtm_sc"], dtype=np.float64)
            rtm_z = np.array(pd["rtm_z_m"], dtype=np.float64)
            vit_k = np.array(pd["vit_k2d"], dtype=np.float64) if pd.get("vit_k2d") is not None else None
            vit_s = np.array(pd["vit_sc"], dtype=np.float64) if pd.get("vit_sc") is not None else None

            def get_pt(idx):
                rx, ry, rs = float(rtm_k[idx, 0]), float(rtm_k[idx, 1]), float(rtm_s[idx])
                has_v = vit_k is not None and vit_s is not None
                vx, vy, vs = (float(vit_k[idx, 0]), float(vit_k[idx, 1]), float(vit_s[idx])) if has_v else (rx, ry, 0.0)
                if mode_name == "rtmw":
                    return (rx, ry, rs)
                elif mode_name == "vitpose":
                    return (vx, vy, vs) if has_v else (rx, ry, rs)
                else:
                    if has_v and vs >= 0.35 and rs >= 0.35:
                        wv, wr = 0.60 * vs, 0.40 * rs
                        return ((wv * vx + wr * rx) / (wv + wr), (wv * vy + wr * ry) / (wv + wr), max(vs, rs))
                    return (vx, vy, vs) if (has_v and vs >= 0.35) else (rx, ry, rs)

            # Recompute sock height from stored cuff_pts_1000 projected onto NEW knee->ankle axis!
            cuff_pts = sm.get("overlay", {}).get("cuff_pts_1000", [])
            if not cuff_pts:
                continue
            barefoot_h = rec["height_in"] if rec["start_year"] >= 2019 else (rec["height_in"] - 1.25)
            tibia_in_anat = 0.246 * barefoot_h
            px_to_m = 0.0254 / max(0.5, rec["measurement"]["px_per_inch"])

            leg_vals = []
            has3 = False
            for side, ki, ai in [("left", 13, 15), ("right", 14, 16)]:
                kx, ky, ks = get_pt(ki)
                ax, ay, as_ = get_pt(ai)
                if ks < 0.35 or as_ < 0.35:
                    continue
                L_shin = math.hypot(kx - ax, ky - ay)
                if L_shin < 25.0:
                    continue
                ux, uy = (kx - ax) / L_shin, (ky - ay) / L_shin
                # Match nearest stored cuff point to this shin
                best_t = None
                best_d = 1e9
                for cp in cuff_pts:
                    cx, cy = cp[0] * W / 1000.0, cp[1] * H / 1000.0
                    t = (cx - ax) * ux + (cy - ay) * uy
                    p = abs((cx - ax) * (-uy) + (cy - ay) * ux)
                    if p < 0.35 * L_shin and -0.15 * L_shin <= t <= 1.15 * L_shin and p < best_d:
                        best_d = p
                        best_t = max(0.0, min(1.08 * L_shin, t))
                if best_t is not None:
                    dz_m = abs(float(rtm_z[ki] - rtm_z[ai]))
                    L_m = L_shin * px_to_m
                    pitch = math.degrees(math.atan2(dz_m, max(1e-5, L_m)))
                    has3 = True
                    sock_in = (best_t / L_shin) * tibia_in_anat
                    leg_vals.append((sock_in, math.cos(math.radians(pitch)) ** 2))
            if leg_vals:
                passed += 1
                if has3:
                    locked_3d += 1
                wt = sum(w for _, w in leg_vals)
                val = sum(v * w for v, w in leg_vals) / wt
                by_mp[mp_key].append(val)
                by_pose[pose_lbl].append(val)

        mp_sds = [float(np.std(vs, ddof=1)) for vs in by_mp.values() if len(vs) >= 2]
        pm = {p: float(np.mean(vs)) for p, vs in by_pose.items() if len(vs) >= 8}
        spread = max(pm.values()) - min(pm.values()) if len(pm) >= 2 else 0.0
        print(f"  [{mode_name:10s}] passed={passed}/{len(sock_records)} | 3D={locked_3d/max(1,passed)*100:5.1f}% | MP groups={len(mp_sds)} | within-player SD={np.mean(mp_sds):.3f}\" (med={np.median(mp_sds):.3f}\") | pose_spread={spread:.2f}\"")

    # Rescue audit on previously dropped leg-joint sock photos!
    rescued_rtm = 0
    rescued_vit = 0
    rescued_cons = 0
    for it in dropped_leg_records:
        pd = pose_cache.get(it["obs_key"])
        if not pd:
            continue
        W, H = pd["W"], pd["H"]
        rk, rs = np.array(pd["rtm_k2d"]), np.array(pd["rtm_sc"])
        vk = np.array(pd["vit_k2d"]) if pd.get("vit_k2d") is not None else None
        vs = np.array(pd["vit_sc"]) if pd.get("vit_sc") is not None else None

        def has_valid_shin(k, s):
            if k is None or s is None:
                return False
            for ki, ai in [(13, 15), (14, 16)]:
                if s[ki] >= 0.45 and s[ai] >= 0.45:
                    L = math.hypot(k[ki, 0] - k[ai, 0], k[ki, 1] - k[ai, 1])
                    ay = k[ai, 1]
                    if L >= 35.0 and 4 <= ay <= H - 4:
                        return True
            return False

        ok_r = has_valid_shin(rk, rs)
        ok_v = has_valid_shin(vk, vs)
        if ok_r:
            rescued_rtm += 1
        if ok_v:
            rescued_vit += 1
        if ok_r or ok_v:
            rescued_cons += 1

    n_drop = len(dropped_leg_records)
    print(f"\n  Dropped Apple-Vision leg-joint sock photos tested: {n_drop}")
    print(f"    Rescuable valid shins (RTMW3D-X):      {rescued_rtm}/{n_drop} ({rescued_rtm/max(1,n_drop)*100:.1f}%)")
    print(f"    Rescuable valid shins (ViTPose+ Huge): {rescued_vit}/{n_drop} ({rescued_vit/max(1,n_drop)*100:.1f}%)")
    print(f"    Rescuable valid shins (Union/Cons):    {rescued_cons}/{n_drop} ({rescued_cons/max(1,n_drop)*100:.1f}%)")


def main():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT v.obs_key, v.season, v.bref_id, v.player_name, v.local_path, v.record_json,
               p.pose_json, s.passed, s.result_json
        FROM verified_obs v
        LEFT JOIN sock_pose3d_cache p ON v.obs_key = p.obs_key
        LEFT JOIN sock_measurements s ON v.obs_key = s.obs_key
    """).fetchall()

    # Identify all multi-pose shorts groups AND all multi-pose sock groups
    shorts_by_ps = defaultdict(list)
    socks_by_ps = defaultdict(list)
    all_items = {}
    av_pose_cache = {}
    dropped_leg = []

    for obs_key, season, bref_id, name, path, rj, pj, spassed, srj in rows:
        rec = json.loads(rj)
        m = rec["measurement"]
        ov = m["overlay"]
        item = {
            "obs_key": obs_key,
            "season": season,
            "bref_id": bref_id,
            "player_name": name,
            "local_path": path,
            "crop_box_1000": ov["crop_box_1000"],
            "rec": rec,
            "sock_passed": bool(spassed),
            "sock_res": json.loads(srj) if srj else None,
        }
        all_items[obs_key] = item
        if pj:
            av_pose_cache[obs_key] = json.loads(pj)
        shorts_by_ps[(season, bref_id)].append(item)
        if spassed and item["sock_res"] and item["sock_res"].get("qa_passed"):
            socks_by_ps[(season, bref_id)].append(item)
        elif item["sock_res"] and item["sock_res"].get("rejected") in ("no_leg_joints", "no_valid_shin_geometry"):
            dropped_leg.append(item)

    mp_shorts_keys = {k for k, v in shorts_by_ps.items() if len(v) >= 2}
    mp_socks_keys = {k for k, v in socks_by_ps.items() if len(v) >= 2}

    # Build benchmark selection:
    # 1) ALL multi-pose shorts items
    # 2) ALL multi-pose sock items
    # 3) Stratified sample of 400 additional shorts items (100 per pose, prioritizing Apple Vision 3D fallback!)
    # 4) Sample of 150 dropped-leg sock candidates (to measure rescue rate)
    bench_keys = set()
    for k in mp_shorts_keys:
        for it in shorts_by_ps[k]:
            bench_keys.add(it["obs_key"])
    for k in mp_socks_keys:
        for it in socks_by_ps[k]:
            bench_keys.add(it["obs_key"])

    rng = np.random.default_rng(42)
    by_pose_rem = defaultdict(list)
    for ok, it in all_items.items():
        if ok not in bench_keys:
            by_pose_rem[it["rec"].get("qwen_verdict", {}).get("pose", "unknown")].append(ok)
    for p, oks in by_pose_rem.items():
        # Take up to 100 per pose, half from has_3d_pose=False if available
        no3d = [ok for ok in oks if not all_items[ok]["rec"]["measurement"].get("has_3d_pose")]
        yes3d = [ok for ok in oks if all_items[ok]["rec"]["measurement"].get("has_3d_pose")]
        pick = list(rng.choice(no3d, size=min(45, len(no3d)), replace=False)) if no3d else []
        pick += list(rng.choice(yes3d, size=min(100 - len(pick), len(yes3d)), replace=False)) if yes3d else []
        bench_keys.update(pick)

    dropped_sample = list(dropped_leg)
    rng.shuffle(dropped_sample)
    dropped_sample = dropped_sample[:150]
    for it in dropped_sample:
        bench_keys.add(it["obs_key"])

    bench_list = [all_items[ok] for ok in sorted(bench_keys)]
    print(f"Benchmark set: {len(bench_list)} unique NBA photos "
          f"(MP shorts groups={len(mp_shorts_keys)}, MP sock groups={len(mp_socks_keys)}, dropped_leg={len(dropped_sample)})")

    pose_cache = run_rtmw_and_vitpose(bench_list)

    # Attach actual image W, H
    shorts_eval_set = []
    for it in bench_list:
        pd = pose_cache.get(it["obs_key"])
        if pd:
            it["W"], it["H"] = pd["W"], pd["H"]
            shorts_eval_set.append(it)

    print("\n" + "=" * 76)
    print(f"SHORTS BENCHMARK ({len(shorts_eval_set)} photos, {len(mp_shorts_keys)} multi-pose player-seasons)")
    print("=" * 76)

    for label, mode in [
        ("0. Baseline: Stored Apple Vision (exact prod)", "stored_av_orig"),
        ("1. Baseline Repro: Apple Vision on poly mask", "av_repro"),
        ("2. RTMW3D-X (2D + corrected metric 3D Z)", "rtmw"),
        ("3. ViTPose+ Huge 2D + RTMW3D-X metric 3D Z", "vitpose"),
        ("4. Consensus 2D (ViTPose+RTMW) + RTMW3D-X 3D", "consensus"),
        ("5. Hybrid: Consensus 2D + AV3D/RTMW3D fallback", "hybrid_av3d_rtm3d"),
    ]:
        eval_shorts_config(label, shorts_eval_set, pose_cache, av_pose_cache, mode, mp_shorts_keys)

    # Evaluate socks on all passed sock records inside bench_list
    sock_eval_set = [it for it in shorts_eval_set if it["sock_passed"] and it["sock_res"] and it["sock_res"].get("qa_passed")]
    eval_socks_pose_consistency(sock_eval_set, pose_cache, av_pose_cache, dropped_sample)


if __name__ == "__main__":
    main()
