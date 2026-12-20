"""
Fast Zero-Qwen Recovery Pass:
Re-evaluates ALL already-cached Qwen4-approved NBA photos across all seasons still
below 20 verified samples using our refined SAM3 matching (in_person>=0.42, hdist<=0.24)
and refined 3D Pose QA bounds — ZERO new downloads and ZERO new Qwen4 calls!
"""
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
    SAM3_MODEL_PATH,
    box_iou,
    image_key,
    load_json,
    save_json,
)
from measure_shorts_3d import measure_shorts_pose_aware
from run_cv_pipeline_v2 import CV3D_CACHE_PATH, RESULTS_V2_PATH, run_pose3d_batch
from run_cv_pipeline_v2_fast import compute_crop_box


def run_sam_refined(sam, item: dict, q: dict, crop_box: tuple[int, int, int, int], pose_out: dict) -> dict:
    img = Image.open(item["local_path"]).convert("RGB")
    W, H = img.size
    cx0, cy0, cx1, cy1 = crop_box
    crop = img.crop(crop_box)
    cw, ch = crop.size

    pbox = q.get("target_person_box_1000")
    q_pbox_crop = None
    if pbox and len(pbox) == 4:
        q_pbox_crop = [pbox[0] / 1000 * W - cx0, pbox[1] / 1000 * H - cy0, pbox[2] / 1000 * W - cx0, pbox[3] / 1000 * H - cy0]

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


def main(target: int = 20):
    t0 = time.time()
    q_all = json.loads(Path("data/download_queue_v2.json").read_text())
    qwen_cache = load_json(QWEN_CACHE_PATH)
    cv3d_cache = load_json(CV3D_CACHE_PATH)
    sr = load_json(RESULTS_V2_PATH)

    # Gather ALL Qwen4-approved items in thin (<20) seasons that aren't already in season_results_v2!
    candidates = []
    seen_lp_global = {r["local_path"] for recs in sr.values() for r in recs}

    for it in q_all:
        slbl = it["season"]
        if len(sr.get(slbl, [])) >= target:
            continue
        lp = it.get("local_path", "")
        if not lp or lp in seen_lp_global or not Path(lp).exists():
            continue
        key = image_key(it)
        qe = qwen_cache.get(key)
        if not qe:
            continue
        q = qe.get("qwen", {})
        if (
            not q.get("is_valid_nba_uniform")
            or q.get("shorts_visibility") == "unusable"
            or q.get("body_visibility") not in ("full_body", "head_to_ankle", "head_to_knee")
            or q.get("pose") == "seated_unusable"
        ):
            continue
        im = Image.open(lp)
        cb = compute_crop_box(im.width, im.height, q.get("target_person_box_1000"))
        candidates.append((slbl, it, q, cb))
        seen_lp_global.add(lp)

    print(f"[Zero-Qwen Recovery] Found {len(candidates)} already-Qwen4-approved photos in <{target} seasons!")
    if not candidates:
        return

    # 1. Single batched 4-worker ANE 3D Pose across all recovery crops!
    t1 = time.time()
    crop_inputs = [{"id": image_key(it), "path": it["local_path"], "crop": list(cb)} for _, it, _, cb in candidates]
    poses = run_pose3d_batch(crop_inputs, workers=4)
    print(f"  Batched ANE 3D Pose done in {time.time()-t1:.1f}s!")

    # 2. SAM3 + Refined 3D Pose Measurement!
    from mlx_cv.models.sam3 import SAM3Processor
    sam = SAM3Processor.from_pretrained(SAM3_MODEL_PATH)
    by_s = defaultdict(list)
    for slbl, it, q, cb in candidates:
        by_s[slbl].append((it, q, cb))

    added = 0
    for slbl in sorted(by_s.keys()):
        existing = list(sr.get(slbl, []))
        per_p = defaultdict(int)
        for r in existing:
            per_p[r["wiki_title"]] += 1
        y1 = int(slbl[:4])
        max_per_p = 7 if y1 <= 1967 else (5 if y1 <= 1979 else 4)

        for it, q, cb in by_s[slbl]:
            if len(existing) >= target:
                break
            wt = it["wiki_title"]
            if per_p[wt] >= max_per_p:
                continue
            key = image_key(it)
            cv_res = run_sam_refined(sam, it, q, cb, poses.get(key))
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
            per_p[wt] += 1
            added += 1
        sr[slbl] = existing

    save_json(CV3D_CACHE_PATH, cv3d_cache)
    save_json(RESULTS_V2_PATH, sr)

    tot = sum(len(v) for v in sr.values())
    ge20 = sum(1 for v in sr.values() if len(v) >= 20)
    ge18 = sum(1 for v in sr.values() if len(v) >= 18)
    thin = [(s, len(sr[s])) for s in sorted(sr) if len(sr[s]) < 20]
    print(f"\nRECOVERY DONE in {time.time()-t0:.1f}s! Added +{added} -> Total verified={tot} across 81 seasons (avg={tot/81:.1f}/yr)")
    print(f"Seasons >= 20: {ge20}/81 | >= 18: {ge18}/81")
    print(f"Still below 20 ({len(thin)}): {thin}")


if __name__ == "__main__":
    main()
