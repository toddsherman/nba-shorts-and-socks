"""
Shared Pose Ensemble Helpers combining:
  - ViTPose+ Huge (17-kpt SOTA 2D localization, weight 0.60)
  - RTMW3D-X (133-kpt 2D + foot heels/toes + corrected metric 3D Z, weight 0.40)
  - Apple Vision 3D (camera-space 3D skeleton, sign-aligned 50/50 ensemble when both lock)

Coordinate convention notes (empirically verified via rigid-body L/R femur/tibia tests):
  - RTMW3D-X ONNX simcc_z has 576 bins (split_ratio=2 -> max=288, center=144), so
    z_m = (simcc_z_loc / 144.0 - 1.0) * 2.1744869 with +Z AWAY from camera.
  - Apple Vision 3D uses +Z TOWARD camera and +Y UP.
  - We negate RTMW3D-X Z (-z_m) before fusing with Apple Vision 3D so both share +Z toward camera.
"""
import math
import numpy as np

from measure_shorts_3d import dist2d, extract_3d_kinematics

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


def build_consensus_2d_and_rtmw3d(
    rv: dict,
    crop_box: tuple[int, int, int, int],
    height_in: float,
    start_year: int,
    min_sc: float = 0.35,
) -> tuple[dict, dict | None]:
    """
    Build confidence-weighted 2D consensus joints (ViTPose+ Huge 0.60 + RTMW3D-X 0.40)
    plus sign-aligned metric 3D skeleton from RTMW3D-X (+Y up, +Z toward camera).
    """
    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
    rtm_k = np.array(rv["rtm_k2d"], dtype=np.float64)
    rtm_s = np.array(rv["rtm_sc"], dtype=np.float64)
    rtm_z = np.array(rv["rtm_z_m"], dtype=np.float64)
    vit_k = np.array(rv["vit_k2d"], dtype=np.float64) if rv.get("vit_k2d") is not None else None
    vit_s = np.array(rv["vit_sc"], dtype=np.float64) if rv.get("vit_sc") is not None else None

    joints_2d = {}
    for name, idx in COCO_MAP.items():
        rx, ry, rs = float(rtm_k[idx, 0]), float(rtm_k[idx, 1]), float(rtm_s[idx])
        has_v = vit_k is not None and vit_s is not None
        vx = float(vit_k[idx, 0]) if has_v else rx
        vy = float(vit_k[idx, 1]) if has_v else ry
        vs = float(vit_s[idx]) if has_v else 0.0

        if has_v and vs >= min_sc and rs >= min_sc:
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

    for name, idx in FOOT_MAP.items():
        if float(rtm_s[idx]) >= 0.35:
            joints_2d[name] = [float(rtm_k[idx, 0]) - cx0, float(rtm_k[idx, 1]) - cy0, round(float(rtm_s[idx]), 3)]

    if "left_shoulder" in joints_2d and "right_shoulder" in joints_2d:
        ls, rs_j = joints_2d["left_shoulder"], joints_2d["right_shoulder"]
        joints_2d["neck"] = [0.5 * (ls[0] + rs_j[0]), 0.5 * (ls[1] + rs_j[1]), min(ls[2], rs_j[2])]
        joints_2d["center_shoulder"] = joints_2d["neck"]
    if "left_hip" in joints_2d and "right_hip" in joints_2d:
        lh, rh = joints_2d["left_hip"], joints_2d["right_hip"]
        joints_2d["root"] = [0.5 * (lh[0] + rh[0]), 0.5 * (lh[1] + rh[1]), min(lh[2], rh[2])]

    req = ["center_shoulder", "root", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
    if any(k not in joints_2d for k in req):
        return joints_2d, None

    barefoot_m = (height_in if start_year >= 2019 else (height_in - 1.0)) * 0.0254
    neck = joints_2d["neck"]
    root = joints_2d["root"]
    torso_2d = dist2d(neck, root)
    if "nose" in joints_2d and joints_2d["nose"][1] < neck[1]:
        head_top_x = joints_2d["nose"][0]
        head_top_y = joints_2d["nose"][1] - 0.55 * (neck[1] - joints_2d["nose"][1])
        head_z = -float(rtm_z[0])
    else:
        head_top_x = neck[0]
        head_top_y = neck[1] - 0.54 * torso_2d
        head_z = -0.5 * (float(rtm_z[5]) + float(rtm_z[6]))
    joints_2d["top_head"] = [head_top_x, head_top_y, 0.8]

    # Negate rtm_z so +Z points TOWARD camera (matching Apple Vision 3D camera frame)
    z_map = {
        "top_head": head_z,
        "center_shoulder": -0.5 * (float(rtm_z[5]) + float(rtm_z[6])),
        "root": -0.5 * (float(rtm_z[11]) + float(rtm_z[12])),
        "left_shoulder": -float(rtm_z[5]),
        "right_shoulder": -float(rtm_z[6]),
        "left_hip": -float(rtm_z[11]),
        "right_hip": -float(rtm_z[12]),
        "left_knee": -float(rtm_z[13]),
        "right_knee": -float(rtm_z[14]),
        "left_ankle": -float(rtm_z[15]),
        "right_ankle": -float(rtm_z[16]),
    }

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
                "y3": -yj * px_to_m,
                "z3": z_val,
            }
    return joints_2d, pose3d


def build_shorts_pose_ensemble(
    rv: dict,
    av_pose3d: dict | None,
    crop_box: tuple[int, int, int, int],
    shorts_box_crop: tuple[float, float, float, float] | None,
    height_in: float,
    start_year: int,
    w_av: float = 0.50,
) -> tuple[dict, dict | None, str]:
    """
    Build Consensus 2D joints + Sign-Aligned 50/50 3D Ensemble (Apple Vision 3D + RTMW3D-X)
    with seamless fallback to whichever 3D model locked on the target player.
    """
    cw, ch = max(1, crop_box[2] - crop_box[0]), max(1, crop_box[3] - crop_box[1])
    joints_2d, p3_rtm = build_consensus_2d_and_rtmw3d(rv, crop_box, height_in, start_year)

    av_ok = False
    if av_pose3d and shorts_box_crop is not None:
        kin_av = extract_3d_kinematics(av_pose3d, shorts_box_crop, cw, ch)
        if kin_av is not None and kin_av["min_thigh_pitch_deg"] <= 58.0 and kin_av["crouch_ratio_3d"] >= 0.64:
            av_ok = True

    if av_ok and p3_rtm is not None:
        w_r = 1.0 - w_av
        av_y_sign = 1.0 if av_pose3d["top_head"]["y3"] > av_pose3d["root"]["y3"] else -1.0
        p3 = {}
        for k, v in p3_rtm.items():
            if k in av_pose3d:
                p3[k] = {
                    "u2": v["u2"],
                    "v2": v["v2"],
                    "x3": w_av * (av_pose3d[k]["x3"] - av_pose3d["root"]["x3"]) + w_r * (v["x3"] - p3_rtm["root"]["x3"]),
                    "y3": w_av * av_y_sign * (av_pose3d[k]["y3"] - av_pose3d["root"]["y3"]) + w_r * (v["y3"] - p3_rtm["root"]["y3"]),
                    "z3": w_av * (av_pose3d[k]["z3"] - av_pose3d["root"]["z3"]) + w_r * (v["z3"] - p3_rtm["root"]["z3"]),
                }
            else:
                p3[k] = v
        return joints_2d, p3, "ensemble_av3d_rtmw3d"
    elif av_ok:
        return joints_2d, av_pose3d, "av3d_only"
    elif p3_rtm is not None:
        return joints_2d, p3_rtm, "rtmw3d_only"
    return joints_2d, None, "2d_consensus_only"


def extract_sock_leg_joints_and_3d_tibia(
    rv: dict,
    lower_box: tuple[int, int, int, int],
    px_per_inch: float,
    min_sc: float = 0.35,
) -> tuple[dict, dict, bool]:
    """
    Extract high-precision Consensus 2D (ViTPose+ Huge + RTMW3D-X) knee & ankle joints
    in lower-body crop coordinates + RTMW3D-X metric 3D tibia pitch angles.
    (RTMW3D-X tibia 3D pitch had 3.1x higher rigid-body correlation than Apple Vision 3D
    and 100% 3D lock rate.)
    """
    lx0, ly0, _, _ = lower_box
    rtm_k = np.array(rv["rtm_k2d"], dtype=np.float64)
    rtm_s = np.array(rv["rtm_sc"], dtype=np.float64)
    rtm_z = np.array(rv["rtm_z_m"], dtype=np.float64)
    vit_k = np.array(rv["vit_k2d"], dtype=np.float64) if rv.get("vit_k2d") is not None else None
    vit_s = np.array(rv["vit_sc"], dtype=np.float64) if rv.get("vit_sc") is not None else None
    has_v = vit_k is not None and vit_s is not None

    def get_pt(idx: int):
        rx, ry, rs = float(rtm_k[idx, 0]), float(rtm_k[idx, 1]), float(rtm_s[idx])
        vx = float(vit_k[idx, 0]) if has_v else rx
        vy = float(vit_k[idx, 1]) if has_v else ry
        vs = float(vit_s[idx]) if has_v else 0.0
        if has_v and vs >= min_sc and rs >= min_sc:
            wv, wr = 0.60 * vs, 0.40 * rs
            return ((wv * vx + wr * rx) / (wv + wr) - lx0, (wv * vy + wr * ry) / (wv + wr) - ly0, max(vs, rs))
        if has_v and vs >= min_sc:
            return (vx - lx0, vy - ly0, vs)
        if rs >= min_sc:
            return (rx - lx0, ry - ly0, rs)
        return None

    px_to_m = 0.0254 / max(0.5, px_per_inch)
    leg_joints = {}
    tibia_pitches = {}
    has_3d = False

    for side, ki, ai in [("left", 13, 15), ("right", 14, 16)]:
        kp = get_pt(ki)
        ap = get_pt(ai)
        if kp is None or ap is None:
            continue
        kxy = (kp[0], kp[1])
        axy = (ap[0], ap[1])
        L_px = math.hypot(kxy[0] - axy[0], kxy[1] - axy[1])
        if L_px < 15.0:
            continue
        leg_joints[side] = (kxy, axy)
        if float(rtm_s[ki]) >= 0.30 and float(rtm_s[ai]) >= 0.30:
            dz_m = abs(float(rtm_z[ki] - rtm_z[ai]))
            L_m = L_px * px_to_m
            tibia_pitches[side] = round(math.degrees(math.atan2(dz_m, max(1e-5, L_m))), 1)
            has_3d = True
        else:
            tibia_pitches[side] = None

    return leg_joints, tibia_pitches, has_3d
