"""
30-Photo Multi-Era Pilot Benchmark v2 for 3D-Pose-Aware NBA Sock Height Measurement.
Fixes applied from v1 visual inspection:
  1. Split SAM3 "sock" masks into connected components so crossed legs NEVER contaminate each other's cuff!
  2. Qwen4-35B-A3B-8bit with enable_thinking=False + compact JSON (~4 img/s) to catch calf sleeves,
     blended compression tights, cropped ankles, and genuine no-show bare-shin socks!
  3. Anatomical tibia-length cross-check gate + strict per-component ankle anchoring!
"""
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import numpy as np
import cv2
from PIL import Image, ImageDraw

sys.path.insert(0, "scripts")
from sam3_fast import SAM3Fast
from measure_shorts_3d import extract_3d_kinematics

SAM3_PATH = "/Users/toddsherman/Local Models/SAM3.1-Multiplex-BF16-MLX"
QWEN_PATH = "/Users/toddsherman/Local Models/Qwen4-35B-A3B-8bit"

VIS_MAP = {"c": "clear_cuff", "n": "no_show_bare_shin", "t": "blended_with_tights", "x": "occluded_or_cropped"}
STYLE_MAP = {"n": "no_show_ankle", "q": "low_quarter", "m": "mid_calf_crew", "h": "high_calf", "k": "knee_high_tube", "u": "unknown"}


def extract_json(text: str) -> dict:
    s_i, e_i = text.find("{"), text.rfind("}")
    if s_i != -1 and e_i != -1 and e_i > s_i:
        try:
            return json.loads(text[s_i:e_i + 1])
        except Exception:
            pass
    return {}


def parse_qwen_sock(text: str) -> dict:
    raw = extract_json(text)
    if not raw:
        return {"parse_error": True, "raw": text[:80]}
    v = VIS_MAP.get(str(raw.get("v", "x"))[:1].lower(), "occluded_or_cropped")
    s = STYLE_MAP.get(str(raw.get("s", "u"))[:1].lower(), "unknown")
    return {
        "sock_visibility": v,
        "sock_style": s,
        "wearing_tights": bool(int(raw.get("t", 0))) if str(raw.get("t", 0)).isdigit() else bool(raw.get("t", False)),
        "tights_hide_cuff": bool(int(raw.get("th", 0))) if str(raw.get("th", 0)).isdigit() else bool(raw.get("th", False)),
        "wearing_calf_sleeve": bool(int(raw.get("cs", 0))) if str(raw.get("cs", 0)).isdigit() else bool(raw.get("cs", False)),
        "has_stripes": bool(int(raw.get("st", 0))) if str(raw.get("st", 0)).isdigit() else bool(raw.get("st", False)),
    }


def get_lower_crop_box(rec: dict, W: int, H: int):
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


def split_mask_components(masks: np.ndarray, scores: np.ndarray, min_area: int = 16) -> list[tuple[np.ndarray, float]]:
    """Split each SAM3 binary mask into individual connected components (1 sock = 1 component)."""
    comps = []
    for m, sc in zip(masks, scores):
        u8 = m.astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
        for lbl in range(1, n_lbl):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                comps.append((labels == lbl, float(sc)))
    return comps


def measure_leg_sock(
    sock_comps: list[tuple[np.ndarray, float]],
    shoe_comps: list[tuple[np.ndarray, float]],
    knee_xy: tuple[float, float],
    ankle_xy: tuple[float, float],
    tibia_pitch_deg: float | None,
    px_per_inch: float,
    height_in: float,
    start_year: int,
    qwen_sock: dict,
    crop_h: int,
):
    kx, ky = knee_xy
    ax, ay = ankle_xy
    dx, dy = kx - ax, ky - ay
    L_shin = math.hypot(dx, dy)
    if L_shin < 32.0:
        return None
    if ay >= crop_h - 6:
        return None
    if tibia_pitch_deg is not None and tibia_pitch_deg > 54.0:
        return None

    # Anatomical tibia proportion check: reject hallucinated/crossed knee-ankle joints
    barefoot_h = height_in if start_year >= 2019 else (height_in - 1.25)
    tibia_in_anat = 0.246 * barefoot_h
    cos_tib = math.cos(math.radians(tibia_pitch_deg)) if tibia_pitch_deg is not None else 0.965
    cos_tib = max(0.58, min(1.0, cos_tib))
    est_shin_in = L_shin / max(0.5, px_per_inch * cos_tib)
    shin_ratio = est_shin_in / tibia_in_anat
    if shin_ratio < 0.50 or shin_ratio > 1.65:
        return None

    ux, uy = dx / L_shin, dy / L_shin
    nx, ny = -uy, ux

    # Match shoe component closest to THIS ankle
    shoe_top_t = None
    best_shoe_mask = None
    best_shoe_d = 1e9
    for m, sc in shoe_comps:
        ys, xs = np.where(m)
        vx, vy = xs - ax, ys - ay
        t_vals = vx * ux + vy * uy
        p_vals = np.abs(vx * nx + vy * ny)
        near = (t_vals >= -0.45 * L_shin) & (t_vals <= 0.30 * L_shin) & (p_vals <= 0.42 * L_shin)
        if near.sum() < 12:
            continue
        med_d = float(np.median(np.hypot(vx[near], vy[near])))
        if med_d < best_shoe_d:
            best_shoe_d = med_d
            best_shoe_mask = m
            axis_near = (p_vals <= 0.24 * L_shin) & (t_vals >= -0.35 * L_shin) & (t_vals <= 0.35 * L_shin)
            if axis_near.sum() >= 6:
                shoe_top_t = float(np.percentile(t_vals[axis_near], 92))
            else:
                shoe_top_t = float(np.percentile(t_vals[near], 92))

    # Match SINGLE sock connected component that is anchored at THIS ankle and hugs THIS shin!
    best_comp = None
    best_comp_score = -1.0
    best_comp_ts = None
    best_sock_sc = 0.0

    for m, sc in sock_comps:
        ys, xs = np.where(m)
        vx, vy = xs - ax, ys - ay
        t_vals = vx * ux + vy * uy
        p_vals = np.abs(vx * nx + vy * ny)

        # Component must predominantly belong to THIS leg's corridor (prevents grabbing background/other leg's sock!)
        in_corr = (t_vals >= -0.25 * L_shin) & (t_vals <= 1.05 * L_shin) & (p_vals <= 0.30 * L_shin)
        frac_in = float(in_corr.mean())
        cnt_in = int(in_corr.sum())
        if cnt_in < 16 or frac_in < 0.45:
            continue

        ts = t_vals[in_corr]
        bot_t = float(np.percentile(ts, 5))
        top_t = float(np.percentile(ts, 97))

        # Must connect down near THIS ankle / shoe collar (rejects floating knee pads & other leg's high sock!)
        max_bot = max(0.28 * L_shin, (shoe_top_t + 0.14 * L_shin) if shoe_top_t is not None else 0.28 * L_shin)
        if bot_t > max_bot:
            continue
        # Must NOT extend well past the knee (rejects full-length compression tights!)
        if float(np.percentile(t_vals, 97)) > 1.15 * L_shin and float((t_vals > 1.06 * L_shin).mean()) > 0.12:
            continue

        # Score candidate component by closeness of its bottom to ankle + corridor alignment + SAM confidence
        ankle_prox = max(0.0, 1.0 - abs(bot_t) / (0.35 * L_shin))
        rank = frac_in * 0.5 + ankle_prox * 0.3 + sc * 0.2 + min(0.2, cnt_in / 2000.0)
        if rank > best_comp_score:
            best_comp_score = rank
            best_comp = m
            best_comp_ts = ts
            best_sock_sc = sc

    is_no_show = False
    if best_comp is None:
        if qwen_sock.get("sock_visibility") == "no_show_bare_shin" and shoe_top_t is not None:
            cuff_t = max(0.0, shoe_top_t)
            is_no_show = True
            best_sock_sc = 0.5
        else:
            return None
    else:
        cuff_t = max(0.0, min(1.06 * L_shin, float(np.percentile(best_comp_ts, 97))))

    pct_shin = cuff_t / L_shin
    sock_tibia_in = pct_shin * tibia_in_anat
    sock_direct_3d_in = cuff_t / max(0.5, px_per_inch * cos_tib)
    sock_raw_2d_in = cuff_t / max(0.5, px_per_inch)
    above_shoe_in = (max(0.0, cuff_t - max(0.0, shoe_top_t)) / L_shin * tibia_in_anat) if shoe_top_t is not None else None

    return {
        "L_shin_px": round(L_shin, 1),
        "shin_ratio": round(shin_ratio, 2),
        "cuff_t_px": round(cuff_t, 1),
        "pct_shin": round(pct_shin * 100.0, 1),
        "sock_tibia_ratio_in": round(sock_tibia_in, 2),
        "sock_direct_3d_in": round(sock_direct_3d_in, 2),
        "sock_raw_2d_in": round(sock_raw_2d_in, 2),
        "above_shoe_in": round(above_shoe_in, 2) if above_shoe_in is not None else None,
        "tibia_pitch_deg": round(tibia_pitch_deg, 1) if tibia_pitch_deg is not None else None,
        "sock_score": round(best_sock_sc, 3),
        "is_no_show": is_no_show,
        "cuff_xy": (ax + cuff_t * ux, ay + cuff_t * uy),
        "sock_mask": best_comp,
        "shoe_mask": best_shoe_mask,
    }


def main():
    t0 = time.time()
    conn = sqlite3.connect("data/v3_cache.sqlite")
    rows = conn.execute("SELECT obs_key, season, player_name, local_path, record_json FROM verified_obs ORDER BY season").fetchall()

    by_dec = {}
    for r in rows:
        rec = json.loads(r[4])
        if rec.get("qwen_verdict", {}).get("body_visibility") not in ("full_body", "head_to_ankle"):
            continue
        ov = rec.get("measurement", {}).get("overlay", {})
        j = ov.get("joints_1000") or {}
        if not (("left_knee" in j and "left_ankle" in j) or ("right_knee" in j and "right_ankle" in j)):
            continue
        dec = (int(r[1][:4]) // 10) * 10
        by_dec.setdefault(dec, []).append((r[0], r[1], r[2], r[3], rec))

    pilot = []
    for dec in sorted(by_dec):
        pool = by_dec[dec]
        n_pick = 3 if dec < 1970 else 4
        step = max(1, len(pool) // n_pick)
        for i in range(n_pick):
            pilot.append(pool[min(len(pool) - 1, i * step)])
    pilot = pilot[:30]

    td = tempfile.mkdtemp(prefix="sock_pilot2_")
    pose_inputs = []
    crop_info = {}
    qwen_paths = []
    for okey, season, pname, lp, rec in pilot:
        with Image.open(lp) as im:
            im = im.convert("RGB")
            W, H = im.size
            lbox, pbox = get_lower_crop_box(rec, W, H)
            lower_im = im.crop(lbox)
            full_p_im = im.crop(pbox)
            lpath_lower = os.path.join(td, f"{okey}_lower.jpg")
            lpath_fullp = os.path.join(td, f"{okey}_fullp.jpg")
            lower_im.save(lpath_lower, quality=92)
            full_p_im.save(lpath_fullp, quality=92)
            lw, lh = lower_im.size
            scale = 384.0 / max(lw, lh)
            nw, nh = max(1, int(round(lw * scale))), max(1, int(round(lh * scale)))
            lb = Image.new("RGB", (384, 384), (0, 0, 0))
            lb.paste(lower_im.resize((nw, nh), Image.Resampling.BILINEAR), ((384 - nw) // 2, (384 - nh) // 2))
            lpath_lb = os.path.join(td, f"{okey}_lb.jpg")
            lb.save(lpath_lb, quality=85)
            pose_inputs.append({"id": okey, "path": lpath_fullp})
            qwen_paths.append((okey, lpath_lb))
            crop_info[okey] = {
                "season": season, "player_name": pname, "local_path": lp, "rec": rec,
                "W": W, "H": H, "lbox": lbox, "pbox": pbox,
                "lpath_lower": lpath_lower, "lpath_fullp": lpath_fullp,
            }

    # 1. Pose3D
    p_in, p_out = os.path.join(td, "p_in.json"), os.path.join(td, "p_out.json")
    with open(p_in, "w") as f:
        json.dump(pose_inputs, f)
    subprocess.run(["./bin/pose3d", p_in, p_out], check=True)
    with open(p_out) as f:
        pose_map = {x["id"]: x for x in json.load(f)}
    print(f"[1/3] bin/pose3d: {time.time() - t0:.1f}s")

    # 2. Qwen4 with enable_thinking=False + compact JSON!
    t1 = time.time()
    import transformers
    transformers.logging.set_verbosity_error()
    from mlx_vlm import load as vlm_load, batch_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, proc = vlm_load(QWEN_PATH)
    ptxt = (
        'Inspect the main NBA player\'s lower legs, socks & shoes.\n'
        'Reply raw JSON only (no markdown): {"v":"c|n|t|x","s":"n|q|m|h|k|u","t":0|1,"th":0|1,"cs":0|1,"st":0|1}\n'
        'v: c=clear sock cuff above shoe, n=bare shin to shoe collar (no-show sock), '
        't=same-color tights/sleeve hide where sock cuff ends, x=ankles cropped or occluded.\n'
        's: n=no_show/ankle, q=low_quarter, m=mid_calf_crew, h=high_calf, k=knee_high_tube, u=unknown.\n'
        't=1 if wearing long compression tights/leggings. th=1 ONLY if tights match sock color & hide sock cuff (if white sock over black tights, th=0 & v=c!). '
        'cs=1 if wearing a calf/shin compression sleeve (NOT a sock). st=1 if socks have classic athletic stripes.'
    )
    qwen_results = {}
    for bi in range(0, len(qwen_paths), 16):
        chunk = qwen_paths[bi:bi + 16]
        prompts = [apply_chat_template(proc, model.config, ptxt, num_images=1, enable_thinking=False) for _ in chunk]
        imgs = [p for _, p in chunk]
        out = batch_generate(model, proc, images=imgs, prompts=prompts, max_tokens=48)
        for (okey, _), txt in zip(chunk, out.texts):
            qwen_results[okey] = parse_qwen_sock(txt)
    del model, proc
    import mlx.core as mx
    mx.clear_cache()
    dt_q = time.time() - t1
    print(f"[2/3] Qwen4 sock audit: {dt_q:.1f}s ({len(pilot)/dt_q:.2f} img/s)")

    # 3. SAM3Fast
    t2 = time.time()
    sam = SAM3Fast(SAM3_PATH, score_threshold=0.22)
    tiles = []
    n_ok = 0
    for okey, season, pname, lp, rec in pilot:
        ci = crop_info[okey]
        lbox, pbox, W, H = ci["lbox"], ci["pbox"], ci["W"], ci["H"]
        lx0, ly0, lx1, ly1 = lbox
        lw, lh = lx1 - lx0, ly1 - ly0
        px0, py0, px1, py1 = pbox
        pw, ph = px1 - px0, py1 - py0

        im_low = Image.open(ci["lpath_lower"]).convert("RGB")
        enc = sam.encode_image(im_low)
        _, sock_scores, sock_masks = sam.decode_prompt(enc, "sock", score_threshold=0.22, return_masks=True)
        _, shoe_scores, shoe_masks = sam.decode_prompt(enc, "shoe", score_threshold=0.25, return_masks=True)
        sock_comps = split_mask_components(sock_masks, sock_scores, min_area=16)
        shoe_comps = split_mask_components(shoe_masks, shoe_scores, min_area=20)

        pd = pose_map.get(okey, {})
        ov = rec["measurement"]["overlay"]
        sbox1000 = ov.get("shorts_box_1000", [250, 350, 750, 600])
        sbox_p = (
            sbox1000[0] * W / 1000.0 - px0, sbox1000[1] * H / 1000.0 - py0,
            sbox1000[2] * W / 1000.0 - px0, sbox1000[3] * H / 1000.0 - py0,
        )
        kin3d = extract_3d_kinematics(pd.get("pose3d"), sbox_p, pw, ph)
        j1000 = ov.get("joints_1000") or {}

        def get_pt(name):
            if name in j1000:
                return (j1000[name][0] * W / 1000.0 - lx0, j1000[name][1] * H / 1000.0 - ly0)
            if kin3d and name in kin3d["joints_crop"]:
                jc = kin3d["joints_crop"][name]
                return (jc[0] + px0 - lx0, jc[1] + py0 - ly0)
            return None

        qs = qwen_results.get(okey, {})
        px_per_in = rec["measurement"]["px_per_inch"]
        height_in = rec["height_in"]
        sy = rec["start_year"]

        leg_res = {}
        for side in ("left", "right"):
            kpt, apt = get_pt(f"{side}_knee"), get_pt(f"{side}_ankle")
            if kpt is None or apt is None:
                continue
            tp = kin3d[f"{side}_tibia_pitch_deg"] if kin3d else None
            res = measure_leg_sock(
                sock_comps, shoe_comps, kpt, apt, tp, px_per_in, height_in, sy, qs, lh
            )
            if res is not None:
                res["knee_xy"] = kpt
                res["ankle_xy"] = apt
                leg_res[side] = res

        chosen = None
        rej = None
        if qs.get("tights_hide_cuff") or qs.get("sock_visibility") == "blended_with_tights":
            rej = "tights_hide_cuff"
        elif qs.get("wearing_calf_sleeve"):
            rej = "calf_sleeve"
        elif qs.get("sock_visibility") == "occluded_or_cropped":
            rej = "vlm_cropped_occ"
        elif len(leg_res) == 2:
            L, R = leg_res["left"], leg_res["right"]
            if abs(L["sock_tibia_ratio_in"] - R["sock_tibia_ratio_in"]) <= 3.5:
                wL = math.cos(math.radians(L["tibia_pitch_deg"] or 15.0)) ** 2
                wR = math.cos(math.radians(R["tibia_pitch_deg"] or 15.0)) ** 2
                chosen = {
                    "sock_in": round((wL * L["sock_tibia_ratio_in"] + wR * R["sock_tibia_ratio_in"]) / (wL + wR), 2),
                    "dir_in": round((wL * L["sock_direct_3d_in"] + wR * R["sock_direct_3d_in"]) / (wL + wR), 2),
                    "pct_shin": round((wL * L["pct_shin"] + wR * R["pct_shin"]) / (wL + wR), 1),
                }
            else:
                pick = L if (L["tibia_pitch_deg"] or 20) <= (R["tibia_pitch_deg"] or 20) else R
                chosen = {"sock_in": pick["sock_tibia_ratio_in"], "dir_in": pick["sock_direct_3d_in"], "pct_shin": pick["pct_shin"]}
        elif len(leg_res) == 1:
            pick = next(iter(leg_res.values()))
            chosen = {"sock_in": pick["sock_tibia_ratio_in"], "dir_in": pick["sock_direct_3d_in"], "pct_shin": pick["pct_shin"]}
        else:
            rej = "no_valid_sock"

        if chosen:
            n_ok += 1
        print(
            f"  {season} {pname:20s} | VLM={qs.get('sock_style','?'):14s} vis={qs.get('sock_visibility','?'):19s} T={int(bool(qs.get('wearing_tights')))}/{int(bool(qs.get('tights_hide_cuff')))} CS={int(bool(qs.get('wearing_calf_sleeve')))} ST={int(bool(qs.get('has_stripes')))} | "
            + (f"OK: {chosen['sock_in']:5.2f}\" (dir={chosen['dir_in']:5.2f}\", {chosen['pct_shin']:4.1f}%)" if chosen else f"REJ: {rej}")
        )

        # Render annotated tile
        vis_np = np.array(im_low).copy()
        for side, lr in leg_res.items():
            if lr["shoe_mask"] is not None:
                vis_np[lr["shoe_mask"]] = (vis_np[lr["shoe_mask"]] * 0.65 + np.array([245, 158, 11]) * 0.35).astype(np.uint8)
            if lr["sock_mask"] is not None:
                vis_np[lr["sock_mask"]] = (vis_np[lr["sock_mask"]] * 0.55 + np.array([52, 211, 153]) * 0.45).astype(np.uint8)
        tile_im = Image.fromarray(vis_np)
        draw = ImageDraw.Draw(tile_im)
        for side, lr in leg_res.items():
            kx, ky = lr["knee_xy"]
            ax, ay = lr["ankle_xy"]
            cx, cy = lr["cuff_xy"]
            draw.line([(ax, ay), (kx, ky)], fill=(56, 189, 248), width=max(2, lw // 120))
            r_dot = max(4, lw // 70)
            draw.ellipse([ax - r_dot, ay - r_dot, ax + r_dot, ay + r_dot], fill=(250, 204, 21))
            draw.ellipse([kx - r_dot, ky - r_dot, kx + r_dot, ky + r_dot], fill=(56, 189, 248))
            draw.ellipse([cx - r_dot - 1, cy - r_dot - 1, cx + r_dot + 1, cy + r_dot + 1], fill=(244, 63, 94), outline=(255, 255, 255))

        card = Image.new("RGB", (280, 360), (15, 20, 30))
        tw, th = tile_im.size
        sc = min(272.0 / tw, 290.0 / th)
        ntw, nth = max(1, int(tw * sc)), max(1, int(th * sc))
        card.paste(tile_im.resize((ntw, nth), Image.Resampling.LANCZOS), ((280 - ntw) // 2, 64))
        cd = ImageDraw.Draw(card)
        cd.text((6, 4), f"{season} {pname[:20]}", fill=(255, 255, 255))
        if chosen:
            cd.text((6, 20), f"Sock:{chosen['sock_in']:.1f}\" ({chosen['pct_shin']:.0f}% shin)", fill=(52, 211, 153))
        else:
            cd.text((6, 20), f"REJ: {rej}", fill=(248, 113, 113))
        cd.text((6, 36), f"{qs.get('sock_style','?')[:14]} T:{int(bool(qs.get('wearing_tights')))}/{int(bool(qs.get('tights_hide_cuff')))} CS:{int(bool(qs.get('wearing_calf_sleeve')))} ST:{int(bool(qs.get('has_stripes')))}", fill=(148, 163, 184))
        tiles.append(card)

    print(f"[3/3] SAM3Fast: {time.time() - t2:.1f}s | Passed: {n_ok}/{len(pilot)}")
    cols, rows_n = 6, 5
    sheet = Image.new("RGB", (cols * 280, rows_n * 360), (8, 11, 18))
    for i, tile in enumerate(tiles):
        r_i, c_i = divmod(i, cols)
        sheet.paste(tile, (c_i * 280, r_i * 360))
    sheet.save("data/qa_sheets/qa_sock_pilot_v2.jpg", quality=92)
    print("Saved data/qa_sheets/qa_sock_pilot_v2.jpg")


if __name__ == "__main__":
    main()
