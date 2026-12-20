"""
Empirical benchmark of our 3D Pose-Invariant Shorts Measurement Engine vs naive 2D
on all 301 existing verified NBA photos across standing, jogging, crouching, and jumping poses.
"""
import json
import math
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

DATA_DIR = Path("data")


def dist3(a: dict, b: dict) -> float:
    return math.sqrt((a["x3"] - b["x3"]) ** 2 + (a["y3"] - b["y3"]) ** 2 + (a["z3"] - b["z3"]) ** 2)


def angle3(a: dict, b: dict, c: dict) -> float:
    v1 = (a["x3"] - b["x3"], a["y3"] - b["y3"], a["z3"] - b["z3"])
    v2 = (c["x3"] - b["x3"], c["y3"] - b["y3"], c["z3"] - b["z3"])
    n1 = math.sqrt(sum(t * t for t in v1))
    n2 = math.sqrt(sum(t * t for t in v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(u * v for u, v in zip(v1, v2)) / (n1 * n2)))))


def compute_3d_outseam(p3: dict, poly_1000: list, waist_y_1000: int, hem_y_1000: int, crop_box_1000: list, full_w: int, full_h: int, height_in: float, start_year: int) -> dict | None:
    """
    Compute 3D foreshortening-invariant shorts outseam using Vision 3D joints + SAM3 shorts polygon.
    """
    req_joints = ["top_head", "center_shoulder", "root", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
    if not p3 or any(k not in p3 for k in req_joints):
        return None

    cx0 = crop_box_1000[0] / 1000.0 * full_w
    cy0 = crop_box_1000[1] / 1000.0 * full_h
    cw = max(1.0, (crop_box_1000[2] - crop_box_1000[0]) / 1000.0 * full_w)
    ch = max(1.0, (crop_box_1000[3] - crop_box_1000[1]) / 1000.0 * full_h)

    # Convert 3D joint projected 2D coords (crop normalized) -> crop pixels
    def j2(name: str) -> tuple[float, float]:
        return (p3[name]["u2"] * cw, p3[name]["v2"] * ch)

    # 1. Compute 3D articulated standing skeleton height (100% invariant to crouch/jump/tilt!)
    l_fem3 = dist3(p3["left_hip"], p3["left_knee"])
    r_fem3 = dist3(p3["right_hip"], p3["right_knee"])
    l_tib3 = dist3(p3["left_knee"], p3["left_ankle"])
    r_tib3 = dist3(p3["right_knee"], p3["right_ankle"])
    torso3 = dist3(p3["root"], p3["center_shoulder"])
    head3 = dist3(p3["center_shoulder"], p3["top_head"])
    # In Vision 3D, top_head -> ankle is ~95.5% of barefoot standing stature
    skel3_head_to_ankle = head3 + torso3 + 0.5 * (l_fem3 + r_fem3 + l_tib3 + r_tib3)
    if skel3_head_to_ankle < 0.5:
        return None

    barefoot_in = height_in if start_year >= 2019 else (height_in - 1.0)
    # Calibrate 3D Vision meters -> true inches using player's known height!
    in_per_m3 = (0.955 * barefoot_in) / skel3_head_to_ankle
    torso_in = torso3 * in_per_m3

    # Convert shorts polygon from full-image 0-1000 to crop pixels
    if len(poly_1000) < 3:
        return None
    pts = np.array([[pt[0] / 1000.0 * full_w - cx0, pt[1] / 1000.0 * full_h - cy0] for pt in poly_1000], dtype=float)
    # Densify polygon boundary points so percentiles along any thigh axis are smooth
    dense = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        steps = max(2, int(np.hypot(*(b - a)) / 3))
        for t in np.linspace(0, 1, steps, endpoint=False):
            dense.append(a * (1 - t) + b * t)
    dense = np.array(dense)
    xs, ys = dense[:, 0], dense[:, 1]
    sw = max(1.0, float(xs.max() - xs.min()))

    # 2. Torso pitch & upper waistband rise above root/mid_hip
    root2 = np.array(j2("root"))
    sh2 = np.array(j2("center_shoulder"))
    tvec2 = sh2 - root2
    tlen2 = float(np.hypot(*tvec2))
    if tlen2 < 20:
        return None
    tu = tvec2 / tlen2  # unit vector pointing UP the spine from root -> shoulder

    # Torso 3D out-of-plane pitch angle
    t_dz = abs(p3["center_shoulder"]["z3"] - p3["root"]["z3"])
    torso_pitch_deg = math.degrees(math.asin(min(1.0, t_dz / max(1e-5, torso3))))

    # Project waistband points above root along torso axis
    proj_up = (xs - root2[0]) * tu[0] + (ys - root2[1]) * tu[1]
    rise_px = float(np.percentile(proj_up, 96))
    # Clamp rise fraction to anatomically plausible waistband height (-0.05 to +0.35 of torso)
    f_rise = max(-0.04, min(0.36, rise_px / tlen2))
    rise_in = f_rise * torso_in

    # 3. For each thigh (left & right), compute 3D pitch, knee flexion, and co-planar femur drop fraction
    leg_estimates = []
    pitches = []
    knees = []
    for side in ("left", "right"):
        hk, kk, ak = f"{side}_hip", f"{side}_knee", f"{side}_ankle"
        fem3 = dist3(p3[hk], p3[kk])
        fem_in = fem3 * in_per_m3
        dz = abs(p3[kk]["z3"] - p3[hk]["z3"])
        pitch_deg = math.degrees(math.asin(min(1.0, dz / max(1e-5, fem3))))
        cos_pitch = math.cos(math.radians(pitch_deg))
        k_ang = angle3(p3[hk], p3[kk], p3[ak])
        pitches.append(pitch_deg)
        knees.append(k_ang)

        h2 = np.array(j2(hk))
        k2 = np.array(j2(kk))
        fvec2 = k2 - h2
        flen2 = float(np.hypot(*fvec2))
        if flen2 < 12 or pitch_deg > 62.0:
            continue
        fu = fvec2 / flen2  # unit vector pointing from hip -> knee

        dx = xs - h2[0]
        dy = ys - h2[1]
        proj = dx * fu[0] + dy * fu[1]
        perp = np.abs(dx * (-fu[1]) + dy * fu[0])
        strip = perp <= max(0.38 * sw, 16.0)
        if strip.sum() < 8:
            strip = np.ones(len(xs), dtype=bool)
        drop_px = float(np.percentile(proj[strip], 96))
        f_thigh = drop_px / flen2
        if not (0.15 <= f_thigh <= 1.38):
            continue
        drop_in = f_thigh * fem_in
        hem_to_knee_in = (f_thigh - 1.0) * fem_in
        # Weight by cos^2(pitch) so less foreshortened leg strongly dominates!
        weight = max(0.05, cos_pitch ** 2)
        leg_estimates.append((weight, drop_in, hem_to_knee_in, pitch_deg, f_thigh))

    if not leg_estimates:
        return None

    tot_w = sum(x[0] for x in leg_estimates)
    drop_in_w = sum(x[0] * x[1] for x in leg_estimates) / tot_w
    htk_in_w = sum(x[0] * x[2] for x in leg_estimates) / tot_w
    outseam_3d_in = rise_in + drop_in_w

    return {
        "outseam_3d_in": round(outseam_3d_in, 2),
        "rise_in": round(rise_in, 2),
        "drop_in": round(drop_in_w, 2),
        "hem_to_knee_3d_in": round(htk_in_w, 2),
        "min_thigh_pitch_deg": round(min(pitches), 1),
        "max_thigh_pitch_deg": round(max(pitches), 1),
        "torso_pitch_deg": round(torso_pitch_deg, 1),
        "min_knee_angle_deg": round(min(knees), 1),
        "max_knee_angle_deg": round(max(knees), 1),
    }


def main():
    d = json.loads(Path("web/public/data/nba_shorts_dataset.json").read_text())
    all_p = [p for s in d["seasons"] for p in s["players"]]
    inputs = []
    for p in all_p:
        cb = p["overlay"]["crop_box_1000"]
        W, H = p["img_width"], p["img_height"]
        crop = [int(cb[0] / 1000 * W), int(cb[1] / 1000 * H), int(cb[2] / 1000 * W), int(cb[3] / 1000 * H)]
        inputs.append({"id": p["id"], "path": "web/public" + p["image_url"], "crop": crop})

    Path("data/_bench_p3d_in.json").write_text(json.dumps(inputs))
    t0 = time.time()
    subprocess.run(["bin/pose3d", "data/_bench_p3d_in.json", "data/_bench_p3d_out.json"], check=True)
    dt = time.time() - t0
    outs = {o["id"]: o for o in json.loads(Path("data/_bench_p3d_out.json").read_text())}
    print(f"3D Pose processed {len(outs)} images in {dt:.1f}s ({dt/len(outs)*1000:.0f}ms/img)")

    by_pose_diff = defaultdict(list)
    upright_diffs = []
    high_pitch_diffs = []
    success = 0
    for p in all_p:
        o = outs.get(p["id"])
        if not o or not o.get("pose3d"):
            continue
        ov = p["overlay"]
        r3 = compute_3d_outseam(
            o["pose3d"], ov["shorts_polygon_1000"], ov["waist_y_1000"], ov["hem_y_1000"],
            ov["crop_box_1000"], p["img_width"], p["img_height"], p["height_in"], p["start_year"]
        )
        if not r3:
            continue
        success += 1
        diff = r3["outseam_3d_in"] - p["outseam_in"]
        by_pose_diff[p["pose"]].append((p["outseam_in"], r3["outseam_3d_in"], diff, r3["min_thigh_pitch_deg"]))
        if p["pose"] == "standing_upright" and r3["min_thigh_pitch_deg"] < 15:
            upright_diffs.append(diff)
        if r3["min_thigh_pitch_deg"] >= 30:
            high_pitch_diffs.append(diff)

    print(f"3D outseam succeeded on {success}/{len(all_p)} ({100*success/len(all_p):.1f}%) photos!")
    print(f"\nUpright low-pitch (<15 deg, n={len(upright_diffs)}): mean(3D - 2D) = {np.mean(upright_diffs):+.2f}\", median = {np.median(upright_diffs):+.2f}\", std = {np.std(upright_diffs):.2f}\"")
    print(f"High-pitch (>=30 deg, n={len(high_pitch_diffs)}):    mean(3D - 2D) = {np.mean(high_pitch_diffs):+.2f}\", median = {np.median(high_pitch_diffs):+.2f}\", std = {np.std(high_pitch_diffs):.2f}\"")
    print("\nBreakdown by Pose:")
    for po, vals in sorted(by_pose_diff.items()):
        d_arr = [x[2] for x in vals]
        p_arr = [x[3] for x in vals]
        print(f"  {po:20s} (n={len(vals):3d}) | mean_pitch={np.mean(p_arr):4.1f}deg | 2D_mean={np.mean([x[0] for x in vals]):5.2f}\" -> 3D_mean={np.mean([x[1] for x in vals]):5.2f}\" | delta={np.mean(d_arr):+.2f}\"")


if __name__ == "__main__":
    main()
