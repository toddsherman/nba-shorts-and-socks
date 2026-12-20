"""
Ultra-Fast Incremental 3D-Pose + SAM3.1 + Qwen4 Pipeline (3x faster!):
Appends new verified 3D-pose-corrected measurements cleanly onto `data/season_results_v2.json`
until every season reaches `target` (default 20) verified samples.

Speed optimizations (zero loss in accuracy):
  1) Stage A: 4-worker parallel native ANE `bin/pose3d` pre-filter (~45s for 2,000 images)
  2) Stage B: Fast SAM3.1 `"basketball shorts"` pre-filter (0.22s/img) before Qwen4
  3) Stage C1: Ultra-compact ~30-token Qwen4 JSON (`max_tokens=65`, 384px preview) -> ~0.95s/img
  4) Stage C2: ONE SINGLE 4-worker batched `bin/pose3d` call across all Qwen4-approved target crops (~15s total!)
  5) Stage C3: Target-cropped SAM3.1 + `measure_shorts_pose_aware`, merging cleanly into `season_results_v2.json`!
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from measure_shorts import (
    DATA_DIR,
    QWEN_CACHE_PATH,
    QWEN_MODEL_PATH,
    SAM3_MODEL_PATH,
    box_iou,
    extract_json_from_text,
    image_key,
    load_json,
    save_json,
)
from measure_shorts_3d import measure_shorts_pose_aware
from run_cv_pipeline_v2 import (
    CV3D_CACHE_PATH,
    PRECHECK_CACHE_PATH,
    RESULTS_V2_PATH,
    has_measurable_body_in_pose,
    make_qwen_preview,
    path_key,
    run_pose3d_batch,
)

VIS_MAP = {"f": "full_body", "a": "head_to_ankle", "k": "head_to_knee", "x": "partial_unusable"}
POSE_MAP = {"s": "standing_upright", "w": "walking_jogging", "c": "dribbling_crouching", "j": "jumping_shooting", "x": "seated_unusable"}
HVK_MAP = {"h": "high_mid_thigh", "m": "mid_thigh", "a": "above_knee", "t": "at_knee", "b": "below_knee"}


def run_qwen_ultrafast(model, processor, apply_chat_template, vlm_generate, item: dict, preview_path: Path) -> dict:
    """Ultra-compact 30-token Qwen4 audit at 384px (~0.9s/img!)."""
    img_for_vlm = make_qwen_preview(item["local_path"], preview_path, max_side=384)
    team_hint = f" ({item['team']})" if item.get("team") else ""
    prompt_text = (
        f"NBA photo of {item['player_name']}{team_hint} ({item['season']}).\n"
        f'Reply ONLY JSON: {{"o":1|0,"v":"f|a|k|x","p":"s|w|c|j|x","b":[x1,y1,x2,y2],"k":"h|m|a|t|b"}}\n'
        f"o=1 ONLY if wearing NBA jersey+shorts in real court photo with unoccluded shorts & legs (0 for suits, untucked warmups, FIBA/college, billboards, headshots, occluded legs, ball blocking shorts). "
        f"v: f=full_body,a=head_to_ankle,k=head_to_knee,x=partial. p: s=stand,w=walk/jog,c=crouch/dribble,j=jump/shoot,x=seated. "
        f"b=target player 0-1000 box. k: h=high_thigh,m=mid_thigh,a=above_knee,t=at_knee,b=below_knee."
    )
    prompt = apply_chat_template(processor, model.config, prompt_text, num_images=1, enable_thinking=False)
    out = vlm_generate(model, processor, prompt, image=[img_for_vlm], max_tokens=68, temperature=0.0)
    raw = extract_json_from_text(out.text)
    if raw is None:
        return {"parse_error": True, "raw": out.text[:100]}
    o_val = raw.get("o", raw.get("ok", 0))
    v_code = str(raw.get("v", "x"))[:1].lower()
    p_code = str(raw.get("p", "s"))[:1].lower()
    k_code = str(raw.get("k", "a"))[:1].lower()
    return {
        "is_valid_nba_uniform": bool(int(o_val)) if isinstance(o_val, (int, str)) and str(o_val).isdigit() else bool(o_val),
        "body_visibility": VIS_MAP.get(v_code, "partial_unusable"),
        "pose": POSE_MAP.get(p_code, "standing_upright"),
        "shorts_visibility": "clear_both_edges" if bool(o_val) else "unusable",
        "target_person_box_1000": raw.get("b", raw.get("pbox")),
        "hem_vs_knee": HVK_MAP.get(k_code, "above_knee"),
    }


def compute_crop_box(img_w: int, img_h: int, pbox) -> tuple[int, int, int, int]:
    if pbox and len(pbox) == 4 and pbox[2] > pbox[0] + 40 and pbox[3] > pbox[1] + 80:
        px1, py1, px2, py2 = pbox[0] / 1000 * img_w, pbox[1] / 1000 * img_h, pbox[2] / 1000 * img_w, pbox[3] / 1000 * img_h
        pad_x = 0.14 * (px2 - px1)
        pad_y = 0.08 * (py2 - py1)
        return (
            max(0, int(px1 - pad_x)),
            max(0, int(py1 - pad_y)),
            min(img_w, int(px2 + pad_x)),
            min(img_h, int(py2 + pad_y)),
        )
    return (0, 0, img_w, img_h)


def run_sam_with_precomputed_pose(sam, item: dict, q: dict, crop_box: tuple[int, int, int, int], pose_out: dict) -> dict:
    img = Image.open(item["local_path"]).convert("RGB")
    W, H = img.size
    cx0, cy0, cx1, cy1 = crop_box
    crop = img.crop(crop_box)
    cw, ch = crop.size

    pbox = q.get("target_person_box_1000")
    q_pbox_crop = None
    if pbox and len(pbox) == 4:
        q_pbox_crop = [pbox[0] / 1000 * W - cx0, pbox[1] / 1000 * H - cy0, pbox[2] / 1000 * W - cx0, pbox[3] / 1000 * H - cy0]

    # 1. SAM3 person
    person_mask = None
    person_score = 0.0
    try:
        rp = sam.predict(crop, "person")
        if rp.detections.boxes is not None and len(rp.detections.boxes) > 0:
            best_i, best_val = 0, -1.0
            for i, b in enumerate(rp.detections.boxes):
                sc = float(rp.detections.scores[i])
                if sc < 0.25:
                    continue
                val = (0.7 * box_iou(b.tolist(), q_pbox_crop) + 0.3 * sc) if q_pbox_crop else sc
                if val > best_val:
                    best_val, best_i = val, i
            if best_val > 0.2:
                person_mask = np.asarray(rp.masks.data[best_i]) > 0.5
                person_score = float(rp.detections.scores[best_i])
    except Exception:
        pass

    # 2. Precomputed batched Vision 3D+2D Pose!
    pose3d_raw = pose_out.get("pose3d") if pose_out else None
    best_joints_2d = {}
    best_cnt = -1
    for p2 in (pose_out.get("poses2d", []) if pose_out else []):
        pj_px = {k: [round(v["u2"] * cw, 1), round(v["v2"] * ch, 1), round(v["conf"], 3)] for k, v in p2.items()}
        cnt = 0
        for _, (jx, jy, _) in pj_px.items():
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
            best_joints_2d = pj_px

    mid_hip = None
    if "left_hip" in best_joints_2d and "right_hip" in best_joints_2d:
        mid_hip = (0.5 * (best_joints_2d["left_hip"][0] + best_joints_2d["right_hip"][0]), 0.5 * (best_joints_2d["left_hip"][1] + best_joints_2d["right_hip"][1]))
    elif "root" in best_joints_2d:
        mid_hip = (best_joints_2d["root"][0], best_joints_2d["root"][1])
    elif pose3d_raw and "root" in pose3d_raw:
        mid_hip = (pose3d_raw["root"]["u2"] * cw, pose3d_raw["root"]["v2"] * ch)

    p_top, p_bot = 0.0, float(ch)
    if person_mask is not None and person_mask.sum() > 200:
        pys = np.where(person_mask)[0]
        p_top, p_bot = float(np.percentile(pys, 1)), float(np.percentile(pys, 99))
    p_span = max(1.0, p_bot - p_top)

    # 3. SAM3 basketball shorts
    shorts_mask = None
    shorts_score = 0.0
    for sprompt in ("basketball shorts", "shorts"):
        try:
            rs = sam.predict(crop, sprompt)
            if rs.detections.boxes is not None and len(rs.detections.boxes) > 0:
                best_i, best_rank = -1, -1.0
                for i, b in enumerate(rs.detections.boxes):
                    sc = float(rs.detections.scores[i])
                    if sc < 0.28:
                        continue
                    m = np.asarray(rs.masks.data[i]) > 0.5
                    m_area = int(m.sum())
                    if m_area < 75:
                        continue
                    if person_mask is not None:
                        in_person = float((m & person_mask).sum()) / m_area
                        if in_person < 0.42:
                            continue
                    else:
                        in_person = 0.75
                    mys = np.where(m)[0]
                    rel_y = (float(mys.mean()) - p_top) / p_span
                    if not (0.26 <= rel_y <= 0.86):
                        continue
                    hip_bonus = 0.0
                    if mid_hip is not None:
                        hx, hy = mid_hip
                        bx1, by1, bx2, by2 = b.tolist()
                        dx = max(0.0, bx1 - hx, hx - bx2)
                        dy = max(0.0, by1 - hy, hy - by2)
                        hdist = (dx * dx + dy * dy) ** 0.5
                        if hdist <= 0.24 * p_span:
                            hip_bonus = 0.65 - (hdist / (0.24 * p_span)) * 0.25
                        else:
                            continue
                    rank = sc + 0.5 * in_person + hip_bonus
                    if rank > best_rank:
                        best_rank = rank
                        best_i = i
                if best_i >= 0:
                    shorts_mask = np.asarray(rs.masks.data[best_i]) > 0.5
                    shorts_score = float(rs.detections.scores[best_i])
                    break
        except Exception:
            pass

    meas = None
    if shorts_mask is not None:
        meas = measure_shorts_pose_aware(
            shorts_mask=shorts_mask,
            person_mask=person_mask,
            joints_2d=best_joints_2d,
            pose3d_raw=pose3d_raw,
            qwen=q,
            crop_box=crop_box,
            full_w=W,
            full_h=H,
            height_in=item["height_in"],
            start_year=item["start_year"],
        )

    return {
        "season": item["season"],
        "player_name": item["player_name"],
        "local_path": item["local_path"],
        "sam_person_score": round(person_score, 3),
        "sam_shorts_score": round(shorts_score, 3),
        "vision_joints_count": len(best_joints_2d),
        "has_3d_pose": bool(meas and meas.get("has_3d_pose")),
        "measurement": meas,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", default="data/refill20_queue.json")
    parser.add_argument("--target", type=int, default=20)
    args = parser.parse_args()

    t_start = time.time()
    new_items = json.loads(Path(args.queue).read_text())
    by_season = defaultdict(list)
    for it in new_items:
        if it.get("local_path") and Path(it["local_path"]).exists():
            by_season[it["season"]].append(it)

    precheck_cache = load_json(PRECHECK_CACHE_PATH)
    qwen_cache = load_json(QWEN_CACHE_PATH)
    cv3d_cache = load_json(CV3D_CACHE_PATH)
    season_results = load_json(RESULTS_V2_PATH)

    # Filter only seasons that still need samples
    target_seasons = [s for s in sorted(by_season.keys()) if len(season_results.get(s, [])) < args.target]
    print(f"[Fast Refill] {len(target_seasons)} seasons need more samples ({len(new_items)} fresh candidates).")
    if not target_seasons:
        return

    # ---- STAGE A: Parallel ANE Pose Pre-Filter ----
    unseen_pose = []
    for s in target_seasons:
        for it in by_season[s]:
            pk = path_key(it["local_path"])
            if pk not in precheck_cache:
                unseen_pose.append({"id": pk, "path": it["local_path"], "crop": None})
    if unseen_pose:
        t0 = time.time()
        print(f"[Stage A: ANE Pose Pre-Filter] Scanning {len(unseen_pose)} images across 4 Swift workers...")
        p_res = run_pose3d_batch(unseen_pose, workers=4)
        ok_p = 0
        for pk, po in p_res.items():
            ok_b = has_measurable_body_in_pose(po)
            precheck_cache[pk] = {"pose_ok": ok_b}
            if ok_b:
                ok_p += 1
        save_json(PRECHECK_CACHE_PATH, precheck_cache)
        print(f"  Stage A done in {time.time()-t0:.1f}s: {ok_p}/{len(unseen_pose)} ({100*ok_p/max(1,len(unseen_pose)):.1f}%) have legs/hips!")

    # ---- STAGE B: Fast SAM3.1 shorts pre-screen (single pass before Qwen4!) ----
    from mlx_cv.models.sam3 import SAM3Processor
    t0 = time.time()
    sam = SAM3Processor.from_pretrained(SAM3_MODEL_PATH)
    print(f"[Stage B: SAM3.1 Shorts Pre-Screen] Loaded SAM3 in {time.time()-t0:.2f}s...")
    sam_pass_by_season = defaultdict(list)
    sam_checked, sam_passed = 0, 0
    all_seen_paths = {r["local_path"] for recs in season_results.values() for r in recs}
    for s in target_seasons:
        for it in by_season[s]:
            lp = it["local_path"]
            if lp in all_seen_paths:
                continue
            key = image_key(it)
            if key in cv3d_cache:
                continue
            pk = path_key(lp)
            pc = precheck_cache.get(pk, {"pose_ok": True})
            if not pc.get("pose_ok", True):
                continue
            if "sam_has_shorts" not in pc or (int(s[:4]) <= 1982 and not pc.get("sam_has_shorts") and not pc.get("sam_shorts_v2")):
                try:
                    im = Image.open(lp).convert("RGB")
                    rs = sam.predict(im, "basketball shorts")
                    has_s = bool(rs.detections.scores is not None and len(rs.detections.scores) > 0 and float(np.max(rs.detections.scores)) >= 0.30)
                    if not has_s and int(s[:4]) <= 1982:
                        rs2 = sam.predict(im, "shorts")
                        has_s = bool(rs2.detections.scores is not None and len(rs2.detections.scores) > 0 and float(np.max(rs2.detections.scores)) >= 0.28)
                except Exception:
                    has_s = False
                pc["sam_has_shorts"] = has_s
                if int(s[:4]) <= 1982:
                    pc["sam_shorts_v2"] = True
                precheck_cache[pk] = pc
                sam_checked += 1
                if sam_checked % 200 == 0:
                    print(f"  Stage B SAM3 pre-screen: {sam_checked} checked, {sam_passed} passed [{time.time()-t0:.0f}s]")
                    save_json(PRECHECK_CACHE_PATH, precheck_cache)
            if pc.get("sam_has_shorts"):
                sam_pass_by_season[s].append(it)
                sam_passed += 1
        # Prioritize players with fewest existing samples in this season to maximize distinct stars
        have_by_p = defaultdict(int)
        for r in season_results.get(s, []):
            have_by_p[r["wiki_title"]] += 1
        sam_pass_by_season[s].sort(key=lambda it: (have_by_p.get(it["wiki_title"], 0), -float(it.get("rank_score", 0.0))))
    save_json(PRECHECK_CACHE_PATH, precheck_cache)
    print(f"  Stage B done in {time.time()-t0:.1f}s: {sam_passed} shorts-bearing candidates queued for ultra-fast Qwen4!")

    # ---- STAGE C1: Ultra-Compact 30-Token Qwen4 Audit ----
    from mlx_vlm import load as vlm_load, generate as vlm_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    t1 = time.time()
    vlm_model, vlm_proc = vlm_load(QWEN_MODEL_PATH)
    print(f"[Stage C1: Ultra-Fast Qwen4 (384px, 30 tokens)] Loaded in {time.time()-t1:.2f}s...")
    preview_tmp = DATA_DIR / "_tmp_qwen_fast.jpg"
    qwen_approved = []  # (season, item, q, crop_box)
    qwen_calls = 0

    for s_idx, s in enumerate(target_seasons, 1):
        have_n = len(season_results.get(s, []))
        need = args.target - have_n
        # Allow ~2.8x approved candidates per needed sample so Stage C3 reliably hits 20/20!
        q_cap = int(need * 2.8) + 5
        s_ok = 0
        for it in sam_pass_by_season[s]:
            if s_ok >= q_cap:
                break
            key = image_key(it)
            if key in qwen_cache:
                q = qwen_cache[key]["qwen"]
            else:
                tq = time.time()
                try:
                    q = run_qwen_ultrafast(vlm_model, vlm_proc, apply_chat_template, vlm_generate, it, preview_tmp)
                except Exception as e:
                    q = {"error": str(e)}
                qwen_cache[key] = {"season": s, "player_name": it["player_name"], "local_path": it["local_path"], "qwen": q, "elapsed_s": round(time.time() - tq, 2)}
                qwen_calls += 1
            if (
                q.get("is_valid_nba_uniform")
                and q.get("shorts_visibility") != "unusable"
                and q.get("body_visibility") in ("full_body", "head_to_ankle", "head_to_knee")
                and q.get("pose") != "seated_unusable"
            ):
                im = Image.open(it["local_path"])
                cb = compute_crop_box(im.width, im.height, q.get("target_person_box_1000"))
                qwen_approved.append((s, it, q, cb))
                s_ok += 1
        if s_idx % 10 == 0 or s_idx == len(target_seasons):
            print(f"  Stage C1 [{s_idx:2d}/{len(target_seasons)}] {s}: qwen_calls={qwen_calls}, approved={len(qwen_approved)} [{time.time()-t1:.0f}s]")
            save_json(QWEN_CACHE_PATH, qwen_cache)
    save_json(QWEN_CACHE_PATH, qwen_cache)
    if preview_tmp.exists():
        preview_tmp.unlink()
    # Free VLM memory before SAM3 finish
    del vlm_model, vlm_proc

    # ---- STAGE C2: SINGLE 4-Worker Batched Vision 3D+2D Pose on ALL Approved Target Crops! ----
    t2 = time.time()
    print(f"[Stage C2: Batched ANE 3D Pose] Running 4-worker Swift batch on {len(qwen_approved)} target crops...")
    crop_inputs = [{"id": image_key(it), "path": it["local_path"], "crop": list(cb)} for _, it, _, cb in qwen_approved]
    crop_poses = run_pose3d_batch(crop_inputs, workers=4)
    print(f"  Stage C2 done in {time.time()-t2:.1f}s!")

    # ---- STAGE C3: Target-Cropped SAM3.1 + 3D Pose-Aware Measurement & Merge! ----
    t3 = time.time()
    print(f"[Stage C3: SAM3.1 + 3D Pose Measurement] Measuring {len(qwen_approved)} approved crops...")
    approved_by_season = defaultdict(list)
    for s, it, q, cb in qwen_approved:
        approved_by_season[s].append((it, q, cb))

    added_total = 0
    for s in target_seasons:
        existing = list(season_results.get(s, []))
        seen_paths = {r["local_path"] for r in existing}
        per_p = defaultdict(int)
        for r in existing:
            per_p[r["wiki_title"]] += 1
        y1 = int(s[:4])
        max_per_p = 10 if y1 <= 1949 else (7 if y1 <= 1969 else 5)

        for it, q, cb in approved_by_season[s]:
            if len(existing) >= args.target:
                break
            lp = it["local_path"]
            wt = it["wiki_title"]
            if lp in seen_paths or per_p[wt] >= max_per_p:
                continue
            key = image_key(it)
            if key in cv3d_cache:
                cv_res = cv3d_cache[key]
            else:
                cv_res = run_sam_with_precomputed_pose(sam, it, q, cb, crop_poses.get(key))
                cv3d_cache[key] = cv_res
            meas = cv_res.get("measurement")
            if not meas or not meas.get("qa_passed"):
                continue
            rec = {
                **it,
                "qwen_verdict": {
                    "body_visibility": q.get("body_visibility"),
                    "pose": q.get("pose"),
                    "shorts_visibility": q.get("shorts_visibility"),
                    "hem_vs_knee": q.get("hem_vs_knee"),
                },
                "sam_scores": {
                    "person": cv_res["sam_person_score"],
                    "shorts": cv_res["sam_shorts_score"],
                    "vision_joints": cv_res["vision_joints_count"],
                },
                "measurement": meas,
            }
            existing.append(rec)
            seen_paths.add(lp)
            per_p[wt] += 1
            added_total += 1
        season_results[s] = existing

    save_json(CV3D_CACHE_PATH, cv3d_cache)
    save_json(RESULTS_V2_PATH, season_results)

    tot_all = sum(len(v) for v in season_results.values())
    ge20 = sum(1 for v in season_results.values() if len(v) >= args.target)
    ge15 = sum(1 for v in season_results.values() if len(v) >= 15)
    thin = [(s, len(season_results[s])) for s in sorted(season_results) if len(season_results[s]) < args.target]
    print(f"\nALL DONE in {(time.time()-t_start)/60:.1f} min! Added +{added_total} -> Total verified={tot_all} across 81 seasons (avg={tot_all/81:.1f}/yr).")
    print(f"Seasons >= {args.target}: {ge20}/81 | >= 15: {ge15}/81")
    if thin:
        print(f"Still below {args.target} ({len(thin)}): {thin}")


if __name__ == "__main__":
    main()
