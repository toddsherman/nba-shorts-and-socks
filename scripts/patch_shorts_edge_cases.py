"""
Surgical Re-Pass on Shorts Edge Cases (~380 photos, ~2.5 min):
  1. Re-runs RTMW3D-X + ViTPose+ Huge using TIGHT `target_person_box_1000` (zero padding)
     on any crowded multi-player crop where:
       - Stage 1 shorts box IoU vs verified_obs < 0.45 (player switch!), OR
       - Stage 1 failed (254 non-passed photos), OR
       - Consensus mid_hip drifted far from verified_obs shorts box.
  2. Re-runs SAM3Fast + upgraded measure_shorts_3d.py (which now includes the surgical
     occluded-thigh edge-graze filter + raised-arms guard) on:
       - All ~113 photos where occluded-thigh filter changes the leg choice,
       - All 29 low-IoU (<0.45) multi-player crops (enforcing IoU >= 0.30 with verified shorts),
       - All 254 non-passed photos from Stage 1.
  3. Also updates `rtmw_vitpose_cache` and re-measures socks for any photo whose tight
     multi-player pose changed (so both studies stay 100% synchronized!).
"""
import json
import math
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
import torch
from PIL import Image
from rtmlib.tools.pose_estimation import RTMPose3d
from transformers import AutoProcessor, VitPoseForPoseEstimation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sam3_fast import SAM3Fast
from measure_shorts_3d import measure_shorts_pose_aware, extract_3d_kinematics
from measure_socks_3d import get_lower_crop_box, measure_socks_pose_aware
from pose_ensemble import build_shorts_pose_ensemble, extract_sock_leg_joints_and_3d_tibia
from benchmark_pose_ab import rasterize_polygon_1000

DB_PATH = Path("data/v3_cache.sqlite")
RTMW_ONNX = "/Users/toddsherman/Local Models/RTMW-WholeBody/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx"
VITPOSE_DIR = "/Users/toddsherman/Local Models/vitpose-plus-huge"
SAM3_PATH = "/Users/toddsherman/Local Models/SAM3.1-Multiplex-BF16-MLX"


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1])) + max(1.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(1.0, ua)


def needs_edge_graze_repass(m1: dict, rv: dict, av_p3, rec: dict) -> bool:
    ov = m1["overlay"]
    W, H = rv["W"], rv["H"]
    c = ov["crop_box_1000"]
    cb = (int(round(c[0]*W/1000)), int(round(c[1]*H/1000)), int(round(c[2]*W/1000)), int(round(c[3]*H/1000)))
    cw, ch = max(1, cb[2]-cb[0]), max(1, cb[3]-cb[1])
    sm = rasterize_polygon_1000(ov.get("shorts_polygon_1000", []), cb, W, H)
    ys, xs = np.where(sm > 0)
    if len(ys) < 60:
        return False
    sbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
    sw, sh = max(1, int(xs.max()-xs.min())), max(1, int(ys.max()-ys.min()))
    tot_px = len(ys)
    j2, p3, _ = build_shorts_pose_ensemble(rv, av_p3, cb, sbox, rec["height_in"], rec["start_year"])
    kin3d = extract_3d_kinematics(p3, sbox, cw, ch)
    c_orig, c_surg = [], []
    for side in ("left", "right"):
        hk, kk = f"{side}_hip", f"{side}_knee"
        if hk not in j2 or kk not in j2:
            continue
        hip, knee = j2[hk], j2[kk]
        vx, vy = knee[0] - hip[0], knee[1] - hip[1]
        vn = math.hypot(vx, vy)
        if vn <= 14 or vy <= 0:
            continue
        ux, uy = vx / vn, vy / vn
        dx, dy = xs - hip[0], ys - hip[1]
        proj = dx * ux + dy * uy
        perp = np.abs(dx * (-uy) + dy * ux)
        sn = int((perp <= max(0.32 * sw, 14.0)).sum())
        if sn < 30:
            continue
        strip = perp <= max(0.32 * sw, 14.0)
        seg = float(np.percentile(proj[strip], 97) - np.percentile(proj[strip], 3))
        pitch = kin3d[f"{side}_thigh_pitch_deg"] if kin3d else (math.degrees(math.acos(min(1.0, uy))) * 0.5)
        if seg > 14 and uy > 0.50 and pitch <= 60.0:
            c_orig.append((side, sn, seg))
            if sn >= max(45, int(0.08 * tot_px)) and seg >= max(14.0, 0.42 * sh):
                c_surg.append((side, sn, seg))
    if len(c_surg) == 2:
        msn = max(c_surg[0][1], c_surg[1][1])
        mseg = max(c_surg[0][2], c_surg[1][2])
        kept = [x for x in c_surg if x[1] >= 0.33 * msn and x[2] >= 0.58 * mseg]
        if kept:
            c_surg = kept
    return len(c_orig) != len(c_surg)


def main():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT v.obs_key, v.season, v.player_name, v.local_path, v.record_json, p.pose_json, r.pose_json, u.passed, u.result_json
        FROM verified_obs v
        LEFT JOIN sock_pose3d_cache p ON v.obs_key = p.obs_key
        JOIN rtmw_vitpose_cache r ON v.obs_key = r.obs_key
        JOIN shorts_rtmw_upgrade u ON v.obs_key = u.obs_key
    """).fetchall()

    tight_pose_keys = set()
    sam_repass_keys = set()
    reasons = Counter()
    row_map = {}

    for row in rows:
        ok, s, nm, lp, rj, pj, rvj, up, urj = row
        rec = json.loads(rj)
        av_p3 = (json.loads(pj) if pj else {}).get("pose3d")
        rv = json.loads(rvj)
        m0 = rec["measurement"]
        b0 = m0["overlay"]["shorts_box_1000"]
        row_map[ok] = (ok, s, nm, lp, rec, av_p3, rv, up, urj)

        if not up:
            sam_repass_keys.add(ok)
            reasons["failed_stage1"] += 1
            # Check if tight person box differs meaningfully from padded crop box -> re-pose tightly!
            pbox = rec.get("qwen_verdict", {}).get("target_person_box_1000")
            if pbox and len(pbox) == 4:
                tight_pose_keys.add(ok)
            continue

        m1 = json.loads(urj)
        b1 = m1["overlay"]["shorts_box_1000"]
        ov_iou = box_iou(b0, b1)
        if ov_iou < 0.45:
            sam_repass_keys.add(ok)
            tight_pose_keys.add(ok)
            reasons["low_iou_player_switch"] += 1
            continue

        # Also check if hip drifted far outside verified shorts box on any large-diff (>4.0") case
        if abs(m1["outseam_in"] - m0["outseam_in"]) > 4.0:
            j1 = m1["overlay"].get("joints_1000") or {}
            if "root" in j1:
                rx, ry = j1["root"]
                dx = max(0, b0[0] - rx, rx - b0[2])
                dy = max(0, b0[1] - ry, ry - b0[3])
                if math.hypot(dx, dy) > 85:
                    tight_pose_keys.add(ok)
                    sam_repass_keys.add(ok)
                    reasons["hip_drift_crowd"] += 1
                    continue

        if needs_edge_graze_repass(m1, rv, av_p3, rec):
            sam_repass_keys.add(ok)
            reasons["occluded_thigh_edge_graze"] += 1

    print(f"Surgical Re-Pass Targets: {len(sam_repass_keys)} SAM3Fast re-measures | {len(tight_pose_keys)} tight-box re-poses")
    print("  Reasons:", dict(reasons), flush=True)

    # Step 1: Re-run RTMW3D-X + ViTPose+ Huge on tight target_person_box_1000 for crowded crops
    updated_pose_keys = set()
    if tight_pose_keys:
        t0 = time.time()
        rtm = RTMPose3d(onnx_model=RTMW_ONNX, model_input_size=(288, 384), backend="onnxruntime", device="cpu")
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        proc = AutoProcessor.from_pretrained(VITPOSE_DIR)
        vit = VitPoseForPoseEstimation.from_pretrained(VITPOSE_DIR).to(device).eval()

        tight_list = []
        for ok in sorted(tight_pose_keys):
            _, s, nm, lp, rec, av_p3, rv, up, urj = row_map[ok]
            pbox = rec.get("qwen_verdict", {}).get("target_person_box_1000")
            if not pbox or len(pbox) != 4:
                continue
            img = cv2.imread(lp)
            if img is None:
                continue
            H, W = img.shape[:2]
            # Tight target_person_box_1000 with minimal 2% horizontal margin (excludes side-by-side defenders!)
            x1 = max(0.0, pbox[0] * W / 1000.0)
            y1 = max(0.0, pbox[1] * H / 1000.0)
            x2 = min(float(W), pbox[2] * W / 1000.0)
            y2 = min(float(H), pbox[3] * H / 1000.0)
            if x2 - x1 < 25 or y2 - y1 < 60:
                continue
            bx = [x1, y1, x2, y2]
            k3d, scores, simcc, k2d = rtm(img, bboxes=[bx])
            z_m = (simcc[0, :, 2] / 144.0 - 1.0) * 2.1744869
            tight_list.append((ok, img, W, H, bx, k2d[0, :23], scores[0, :23], z_m[:23]))

        # Run ViTPose+ Huge on tight boxes in batches of 16
        with torch.no_grad():
            for i in range(0, len(tight_list), 16):
                chunk = tight_list[i:i+16]
                pil_imgs = [Image.fromarray(cv2.cvtColor(c[1], cv2.COLOR_BGR2RGB)) for c in chunk]
                cboxes = [[[c[4][0], c[4][1], max(1.0, c[4][2]-c[4][0]), max(1.0, c[4][3]-c[4][1])]] for c in chunk]
                inp = proc(images=pil_imgs, boxes=cboxes, return_tensors="pt").to(device)
                inp["dataset_index"] = torch.zeros(len(chunk), dtype=torch.long, device=device)
                out = vit(**inp)
                res = proc.post_process_pose_estimation(out, boxes=cboxes)
                for (ok, _, W, H, bx, rk, rs, rz), r_list in zip(chunk, res):
                    new_rv = {
                        "W": W, "H": H, "bbox": [round(x, 2) for x in bx],
                        "rtm_k2d": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in rk],
                        "rtm_sc": [round(float(s_), 4) for s_ in rs],
                        "rtm_z_m": [round(float(z_), 4) for z_ in rz],
                    }
                    if r_list:
                        kp = r_list[0]["keypoints"].cpu().numpy()
                        sc = r_list[0]["scores"].cpu().numpy()
                        new_rv["vit_k2d"] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in kp]
                        new_rv["vit_sc"] = [round(float(s_), 4) for s_ in sc]
                    else:
                        new_rv["vit_k2d"] = None
                        new_rv["vit_sc"] = None
                    # Only accept tight pose if its mid_hip is CLOSER to verified shorts box than previous pose!
                    _, s, nm, lp, rec, av_p3, old_rv, up, urj = row_map[ok]
                    b0 = rec["measurement"]["overlay"]["shorts_box_1000"]
                    scx, scy = 0.5*(b0[0]+b0[2])*W/1000.0, 0.5*(b0[1]+b0[3])*H/1000.0
                    def hip_d(d):
                        k = d["vit_k2d"] if d.get("vit_k2d") else d["rtm_k2d"]
                        hx = 0.5*(k[11][0]+k[12][0]); hy = 0.5*(k[11][1]+k[12][1])
                        return math.hypot(hx - scx, hy - scy)
                    if hip_d(new_rv) <= hip_d(old_rv) + 15.0:
                        row_map[ok] = (ok, s, nm, lp, rec, av_p3, new_rv, up, urj)
                        conn.execute("INSERT OR REPLACE INTO rtmw_vitpose_cache(obs_key, pose_json) VALUES (?,?)", (ok, json.dumps(new_rv)))
                        updated_pose_keys.add(ok)
        conn.commit()
        del rtm, vit, proc
        if device == "mps":
            torch.mps.empty_cache()
        print(f"  Tight-box re-posed {len(tight_list)} crowded crops ({len(updated_pose_keys)} improved hip alignment) in {time.time()-t0:.1f}s", flush=True)

    # Step 2: Re-run SAM3Fast + upgraded measure_shorts_3d.py on all sam_repass_keys!
    t1 = time.time()
    sam = SAM3Fast(SAM3_PATH, score_threshold=0.25)
    recovered = 0
    improved = 0
    still_fail = 0
    qwen_sock_map = {k: json.loads(v) for k, v in conn.execute("SELECT obs_key, qwen_json FROM sock_qwen_cache").fetchall()}

    for idx, ok in enumerate(sorted(sam_repass_keys), 1):
        _, s, nm, lp, rec, av_p3, rv, prev_up, _ = row_map[ok]
        m0 = rec["measurement"]
        ov0 = m0["overlay"]
        q = rec.get("qwen_verdict", {})

        try:
            with Image.open(lp) as im:
                im = im.convert("RGB")
                W, H = im.size
                c1000 = ov0["crop_box_1000"]
                cx0, cy0 = max(0, int(round(c1000[0]*W/1000.0))), max(0, int(round(c1000[1]*H/1000.0)))
                cx1, cy1 = min(W, int(round(c1000[2]*W/1000.0))), min(H, int(round(c1000[3]*H/1000.0)))
                crop_box = (cx0, cy0, cx1, cy1)
                cw, ch = max(1, cx1-cx0), max(1, cy1-cy0)
                crop = im.crop(crop_box)
        except Exception:
            continue

        pbox1000 = q.get("target_person_box_1000")
        q_pbox_crop = [pbox1000[0]/1000*W-cx0, pbox1000[1]/1000*H-cy0, pbox1000[2]/1000*W-cx0, pbox1000[3]/1000*H-cy0] if (pbox1000 and len(pbox1000)==4) else None
        b0 = ov0["shorts_box_1000"]
        prev_sbox_crop = [b0[0]/1000*W-cx0, b0[1]/1000*H-cy0, b0[2]/1000*W-cx0, b0[3]/1000*H-cy0]

        j2_pre, _, _ = build_shorts_pose_ensemble(rv, None, crop_box, None, rec["height_in"], rec["start_year"])
        mid_hip = (0.5*(j2_pre["left_hip"][0]+j2_pre["right_hip"][0]), 0.5*(j2_pre["left_hip"][1]+j2_pre["right_hip"][1])) if ("left_hip" in j2_pre and "right_hip" in j2_pre) else None

        enc = sam.encode_image(crop)
        person_mask, person_score = None, 0.0
        try:
            pb, ps_, pm = sam.decode_prompt(enc, "person", score_threshold=0.25, return_masks=True)
            if len(pb) > 0:
                bi, bv = 0, -1.0
                for i, b in enumerate(pb):
                    sc = float(ps_[i])
                    val = (0.7 * box_iou(b.tolist(), q_pbox_crop) + 0.3 * sc) if q_pbox_crop else sc
                    if val > bv: bv, bi = val, i
                if bv > 0.2:
                    person_mask, person_score = pm[bi], float(ps_[bi])
        except Exception:
            pass

        shorts_mask, shorts_score = None, 0.0
        for sprompt in ("basketball shorts", "shorts"):
            try:
                sb, ss_, sm = sam.decode_prompt(enc, sprompt, score_threshold=0.25, return_masks=True)
                if len(sb) > 0:
                    bi, br = -1, -1.0
                    for i, b in enumerate(sb):
                        m = sm[i]
                        if int(m.sum()) < 75: continue
                        # Enforce overlap with verified target player's shorts box (prevents defender switch!)
                        s_iou = box_iou(b.tolist(), prev_sbox_crop)
                        if s_iou < 0.30:
                            continue
                        rank = float(ss_[i]) + 1.2 * s_iou
                        if rank > br: br, bi = rank, i
                    if bi >= 0:
                        shorts_mask, shorts_score = sm[bi], float(ss_[bi])
                        break
            except Exception:
                pass

        if shorts_mask is not None:
            ys, xs = np.where(shorts_mask > 0)
            if len(ys) >= 60:
                sbox_crop = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
                j2_c, p3_ens, p_src = build_shorts_pose_ensemble(rv, av_p3, crop_box, sbox_crop, rec["height_in"], rec["start_year"], w_av=0.50)
                meas = measure_shorts_pose_aware(
                    shorts_mask, person_mask, j2_c, p3_ens, q, crop_box, W, H, rec["height_in"], rec["start_year"]
                )
                if meas and meas.get("qa_passed"):
                    meas["pose_source"] = p_src
                    meas["sam_person_score"] = round(person_score, 3)
                    meas["sam_shorts_score"] = round(shorts_score, 3)
                    conn.execute(
                        "INSERT OR REPLACE INTO shorts_rtmw_upgrade(obs_key, passed, pose_source, result_json) VALUES (?,?,?,?)",
                        (ok, 1, p_src, json.dumps(meas)),
                    )
                    if not prev_up:
                        recovered += 1
                    else:
                        improved += 1

                    # If tight pose updated this crowded photo, also sync its sock measurement!
                    if ok in updated_pose_keys:
                        qs = qwen_sock_map.get(ok) or {}
                        vis = qs.get("sock_visibility", "clear_cuff")
                        if vis != "occluded_or_cropped" and not (qs.get("tights_hide_cuff") or vis == "blended_with_tights"):
                            with Image.open(lp) as im2:
                                im2 = im2.convert("RGB")
                                lbox, _ = get_lower_crop_box(rec, W, H)
                                im_low = im2.crop(lbox)
                            lj, tp, h3 = extract_sock_leg_joints_and_3d_tibia(rv, lbox, meas["px_per_inch"])
                            if lj:
                                enc_l = sam.encode_image(im_low)
                                _, sk_sc, sk_m = sam.decode_prompt(enc_l, "sock", score_threshold=0.25, return_masks=True)
                                _, sh_sc, sh_m = sam.decode_prompt(enc_l, "shoe", score_threshold=0.25, return_masks=True)
                                sres = measure_socks_pose_aware(
                                    sk_m, sk_sc, sh_m, sh_sc, lj, tp, meas["px_per_inch"],
                                    rec["height_in"], rec["start_year"], qs, lbox, W, H,
                                    q.get("pose", "standing_upright"), h3,
                                )
                                if sres and sres.get("qa_passed"):
                                    sres["qwen_sock"] = qs
                                    sres["pose_source"] = "consensus_vitpose_rtmw3d"
                                    conn.execute(
                                        "INSERT OR REPLACE INTO sock_rtmw_upgrade(obs_key, season, player_name, passed, result_json) VALUES (?,?,?,?,?)",
                                        (ok, s, nm, 1, json.dumps(sres)),
                                    )
                else:
                    if not prev_up:
                        still_fail += 1
                    else:
                        # If a crowded low-IoU switch failed after enforcing true target IoU>=0.30, mark failed so we don't keep a wrong defender!
                        if ok in tight_pose_keys:
                            r_tag = "none" if meas is None else ",".join(meas.get("qa_flags") or ["qa_fail"])
                            conn.execute(
                                "INSERT OR REPLACE INTO shorts_rtmw_upgrade(obs_key, passed, pose_source, result_json) VALUES (?,?,?,?)",
                                (ok, 0, p_src, json.dumps({"rejected": r_tag})),
                            )
        if idx % 100 == 0 or idx == len(sam_repass_keys):
            conn.commit()
            mx.clear_cache()
            print(f"  Re-pass [{idx}/{len(sam_repass_keys)}] recovered={recovered} improved={improved} still_fail={still_fail} ({time.time()-t1:.1f}s)", flush=True)

    conn.commit()
    tot_s = conn.execute("SELECT COUNT(*) FROM shorts_rtmw_upgrade WHERE passed=1").fetchone()[0]
    tot_k = conn.execute("SELECT COUNT(*) FROM sock_rtmw_upgrade WHERE passed=1").fetchone()[0]
    print(f"\nSURGICAL RE-PASS DONE in {time.time()-t1:.1f}s! Final staging: Shorts={tot_s:,}/3,698 | Socks={tot_k:,}", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
