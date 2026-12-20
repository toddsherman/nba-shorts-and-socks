"""
Stage 4 (Unified Fast Runner):
Loads BOTH Qwen4-35B-A3B-8bit (~60 GB) and SAM3.1-Multiplex-BF16-MLX (~2 GB) ONCE
into Apple Silicon unified memory (512 GB Mac Studio), then processes NBA seasons
1946-47 through 2026-27 with smart per-season early stopping:
  - Stops each season once it achieves `target_per_season` (default 5) unique-player,
    QA-passed, high/medium-confidence measurements (minimum 3 required per season).
  - Resizes a temporary 672px preview for Qwen4 to double visual prefill speed,
    while running SAM3.1 + Apple Vision Pose on the full-resolution image!
  - Checkpoints every single season so the run is 100% resumable.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image
import numpy as np

from measure_shorts import (
    CV_CACHE_PATH,
    DATA_DIR,
    QWEN_CACHE_PATH,
    QWEN_MODEL_PATH,
    SAM3_MODEL_PATH,
    box_iou,
    box_overlap_frac,
    detect_vision_poses,
    extract_json_from_text,
    image_key,
    load_json,
    measure_shorts_from_mask_and_pose,
    save_json,
)

RESULTS_PATH = DATA_DIR / "season_results.json"


def make_qwen_preview(src_path: str, tmp_path: Path, max_side: int = 672) -> str:
    im = Image.open(src_path).convert("RGB")
    ms = max(im.width, im.height)
    if ms > max_side:
        scale = max_side / ms
        im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.Resampling.LANCZOS)
    im.save(tmp_path, format="JPEG", quality=88)
    return str(tmp_path)


def run_qwen_single(model, processor, apply_chat_template, vlm_generate, item: dict, preview_path: Path) -> dict:
    img_for_vlm = make_qwen_preview(item["local_path"], preview_path, max_side=512)
    team_hint = f" ({item['team']})" if item.get("team") else ""
    prompt_text = (
        f"Audit this NBA photo of {item['player_name']}{team_hint} ({item['season']}).\n"
        f"Return ONLY compact JSON with exact keys:\n"
        f'{{"ok":true/false,"vis":"full_body|head_to_ankle|head_to_knee|partial","pose":"standing_upright|walking_jogging|dribbling_crouching|jumping_shooting|seated_unusable","svis":"clear_both_edges|minor_occlusion|unusable","pbox":[x1,y1,x2,y2],"sbox":[x1,y1,x2,y2],"hvk":"high_mid_thigh|mid_thigh|above_knee|at_knee|below_knee"}}\n'
        f"Rules: ok=true ONLY if {item['player_name']} wears an NBA jersey+shorts in a real photo with unoccluded shorts & legs (ok=false for suits, FIBA/Olympic/college jerseys, headshots, statues, drawings, team group photos where legs are blocked by kneeling players, or heavy watermarks). Boxes in 0-1000 coords."
    )
    prompt = apply_chat_template(processor, model.config, prompt_text, num_images=1, enable_thinking=False)
    out = vlm_generate(model, processor, prompt, image=[img_for_vlm], max_tokens=170, temperature=0.0)
    raw = extract_json_from_text(out.text)
    if raw is None:
        return {"parse_error": True, "raw": out.text[:160]}
    # Normalize compact keys into standard schema
    return {
        "is_valid_nba_uniform": bool(raw.get("ok", raw.get("is_valid_nba_uniform", False))),
        "body_visibility": raw.get("vis", raw.get("body_visibility", "partial_unusable")),
        "pose": raw.get("pose", "standing_upright"),
        "shorts_visibility": raw.get("svis", raw.get("shorts_visibility", "unusable")),
        "target_person_box_1000": raw.get("pbox", raw.get("target_person_box_1000")),
        "shorts_box_1000": raw.get("sbox", raw.get("shorts_box_1000")),
        "hem_vs_knee": raw.get("hvk", raw.get("hem_vs_knee")),
        "notes": raw.get("notes", ""),
    }


def run_sam_single(sam, item: dict, q: dict, tmp_crop_path: Path) -> dict:
    img = Image.open(item["local_path"]).convert("RGB")
    W, H = img.size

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

    q_pbox_crop = None
    if pbox and len(pbox) == 4:
        q_pbox_crop = [pbox[0] / 1000 * W - cx0, pbox[1] / 1000 * H - cy0, pbox[2] / 1000 * W - cx0, pbox[3] / 1000 * H - cy0]
    sbox = q.get("shorts_box_1000")
    q_sbox_crop = None
    if sbox and len(sbox) == 4 and sbox[2] > sbox[0] and sbox[3] > sbox[1]:
        q_sbox_crop = [sbox[0] / 1000 * W - cx0, sbox[1] / 1000 * H - cy0, sbox[2] / 1000 * W - cx0, sbox[3] / 1000 * H - cy0]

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

    # 2. Apple Vision Pose FIRST so we know the exact hip/knee location of the target player!
    poses = detect_vision_poses(tmp_crop_path, cw, ch)
    best_joints = {}
    if poses:
        best_cnt = -1
        for pj in poses:
            cnt = 0
            for _, (jx, jy, _) in pj.items():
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

    # Compute target anatomical pelvic reference point from Vision Pose or person_mask
    mid_hip = None
    if "left_hip" in best_joints and "right_hip" in best_joints:
        mid_hip = (0.5 * (best_joints["left_hip"][0] + best_joints["right_hip"][0]), 0.5 * (best_joints["left_hip"][1] + best_joints["right_hip"][1]))
    elif "root" in best_joints:
        mid_hip = (best_joints["root"][0], best_joints["root"][1])
    elif "left_hip" in best_joints:
        mid_hip = (best_joints["left_hip"][0], best_joints["left_hip"][1])
    elif "right_hip" in best_joints:
        mid_hip = (best_joints["right_hip"][0], best_joints["right_hip"][1])

    p_top, p_bot = 0.0, float(ch)
    if person_mask is not None and person_mask.sum() > 200:
        pys = np.where(person_mask)[0]
        p_top, p_bot = float(np.percentile(pys, 1)), float(np.percentile(pys, 99))
    p_span = max(1.0, p_bot - p_top)

    # 3. SAM3 basketball shorts — match strictly to target player using person_mask overlap + Vision hips!
    shorts_mask = None
    shorts_score = 0.0
    shorts_iou = 0.0
    for sprompt in ("basketball shorts", "shorts"):
        try:
            rs = sam.predict(crop, sprompt)
            if rs.detections.boxes is not None and len(rs.detections.boxes) > 0:
                best_i, best_rank = -1, -1.0
                for i, b in enumerate(rs.detections.boxes):
                    sc = float(rs.detections.scores[i])
                    if sc < 0.30:
                        continue
                    m = np.asarray(rs.masks.data[i]) > 0.5
                    m_area = int(m.sum())
                    if m_area < 80:
                        continue
                    # Must substantially overlap the target player's person_mask (excludes defenders!)
                    if person_mask is not None:
                        in_person = float((m & person_mask).sum()) / m_area
                        if in_person < 0.55:
                            continue
                    else:
                        in_person = 0.8
                    mys, mxs = np.where(m)
                    mcx, mcy = float(mxs.mean()), float(mys.mean())
                    # Check anatomical vertical zone inside person mask (pelvis/thigh is 32%..82% down person)
                    rel_y = (mcy - p_top) / p_span
                    if not (0.28 <= rel_y <= 0.85):
                        continue
                    # Bonus if mask contains or sits right on detected hip/pelvis joint!
                    hip_bonus = 0.0
                    if mid_hip is not None:
                        hx, hy = mid_hip
                        # Distance from hip to mask bounding box
                        bx1, by1, bx2, by2 = b.tolist()
                        dx = max(0.0, bx1 - hx, hx - bx2)
                        dy = max(0.0, by1 - hy, hy - by2)
                        hdist = (dx * dx + dy * dy) ** 0.5
                        if hdist <= 0.14 * p_span:
                            hip_bonus = 0.65 - (hdist / (0.14 * p_span)) * 0.25
                        else:
                            # Far away from target player's hips -> likely another player!
                            continue
                    # Soft tie-breaker with Qwen sbox ONLY if sbox isn't identical to pbox
                    q_bonus = 0.0
                    if q_sbox_crop is not None and q_pbox_crop is not None:
                        if box_iou(q_sbox_crop, q_pbox_crop) < 0.75:
                            q_bonus = 0.25 * box_iou(b.tolist(), q_sbox_crop)
                    rank = sc + 0.5 * in_person + hip_bonus + q_bonus
                    if rank > best_rank:
                        best_rank = rank
                        best_i = i
                if best_i >= 0:
                    shorts_mask = np.asarray(rs.masks.data[best_i]) > 0.5
                    shorts_score = float(rs.detections.scores[best_i])
                    if q_sbox_crop is not None:
                        shorts_iou = box_iou(rs.detections.boxes[best_i].tolist(), q_sbox_crop)
                    break
        except Exception:
            pass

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

    return {
        "season": item["season"],
        "player_name": item["player_name"],
        "local_path": item["local_path"],
        "sam_person_score": round(person_score, 3),
        "sam_shorts_score": round(shorts_score, 3),
        "sam_shorts_iou_qwen": round(shorts_iou, 3),
        "vision_joints_count": len(best_joints),
        "measurement": meas,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", default="data/download_queue.json")
    parser.add_argument("--target", type=int, default=4, help="Target QA-passed unique players per season (3-5)")
    parser.add_argument("--seasons", default="", help="Optional comma-separated subset of seasons to process")
    args = parser.parse_args()

    queue = json.loads(Path(args.queue).read_text())
    by_season = defaultdict(list)
    for item in queue:
        by_season[item["season"]].append(item)

    target_seasons = sorted(by_season.keys())
    if args.seasons:
        wanted = set(s.strip() for s in args.seasons.split(",") if s.strip())
        target_seasons = [s for s in target_seasons if s in wanted]

    qwen_cache = load_json(QWEN_CACHE_PATH)
    cv_cache = load_json(CV_CACHE_PATH)
    season_results = load_json(RESULTS_PATH)

    # Load BOTH local AI models ONCE into 512 GB unified memory
    from mlx_cv.models.sam3 import SAM3Processor
    from mlx_vlm import load as vlm_load, generate as vlm_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    t0 = time.time()
    print(f"Loading SAM3.1 ({SAM3_MODEL_PATH})...")
    sam = SAM3Processor.from_pretrained(SAM3_MODEL_PATH)
    print(f"SAM3.1 ready in {time.time()-t0:.2f}s. Loading Qwen4-35B-A3B-8bit ({QWEN_MODEL_PATH})...")
    t1 = time.time()
    vlm_model, vlm_proc = vlm_load(QWEN_MODEL_PATH)
    print(f"Qwen4-35B-A3B-8bit ready in {time.time()-t1:.2f}s. Starting {len(target_seasons)} seasons (target={args.target}/season)!")

    preview_tmp = DATA_DIR / "_tmp_qwen_preview.jpg"
    crop_tmp = DATA_DIR / "_tmp_sam_crop.jpg"
    t_all = time.time()
    qwen_calls = 0
    sam_calls = 0

    for s_idx, slbl in enumerate(target_seasons, 1):
        items = by_season[slbl]
        accepted_high_med = {}  # wiki_title -> record
        accepted_low = {}       # wiki_title -> record (head_to_knee backup)

        for item in items:
            wt = item["wiki_title"]
            # If we already have enough high/med unique players, stop this season early!
            if len(accepted_high_med) >= args.target:
                break
            # Skip player if already have a high/med accepted measurement for this player this season
            if wt in accepted_high_med:
                continue
            if not Path(item["local_path"]).exists():
                continue

            key = image_key(item)

            # Pass 1: Qwen4
            if key in qwen_cache:
                q = qwen_cache[key]["qwen"]
            else:
                tq = time.time()
                try:
                    q = run_qwen_single(vlm_model, vlm_proc, apply_chat_template, vlm_generate, item, preview_tmp)
                except Exception as e:
                    q = {"error": str(e)}
                qwen_cache[key] = {
                    "season": slbl,
                    "player_name": item["player_name"],
                    "local_path": item["local_path"],
                    "qwen": q,
                    "elapsed_s": round(time.time() - tq, 2),
                }
                qwen_calls += 1

            # Gate on Qwen4 verdict
            if not q.get("is_valid_nba_uniform"):
                continue
            if q.get("shorts_visibility") == "unusable":
                continue
            if q.get("body_visibility") not in ("full_body", "head_to_ankle", "head_to_knee"):
                continue
            if q.get("pose") == "seated_unusable":
                continue

            # Pass 2: SAM3.1 + Apple Vision Pose
            if key in cv_cache:
                cv_res = cv_cache[key]
            else:
                ts = time.time()
                cv_res = run_sam_single(sam, item, q, crop_tmp)
                cv_res["elapsed_s"] = round(time.time() - ts, 2)
                cv_cache[key] = cv_res
                sam_calls += 1

            meas = cv_res.get("measurement")
            if not meas or not meas.get("qa_passed"):
                continue

            rec = {
                **item,
                "qwen_verdict": {
                    "body_visibility": q.get("body_visibility"),
                    "pose": q.get("pose"),
                    "shorts_visibility": q.get("shorts_visibility"),
                    "hem_vs_knee": q.get("hem_vs_knee"),
                    "notes": q.get("notes", ""),
                },
                "sam_scores": {
                    "person": cv_res["sam_person_score"],
                    "shorts": cv_res["sam_shorts_score"],
                    "shorts_iou_qwen": cv_res["sam_shorts_iou_qwen"],
                    "vision_joints": cv_res["vision_joints_count"],
                },
                "measurement": meas,
            }

            if meas["confidence"] in ("high", "medium"):
                accepted_high_med[wt] = rec
            elif wt not in accepted_low:
                accepted_low[wt] = rec

        # Combine high/med first, then fill up to args.target with low (head_to_knee) only if needed
        chosen = list(accepted_high_med.values())
        for wt, rec in accepted_low.items():
            if len(chosen) >= args.target:
                break
            if wt not in accepted_high_med:
                chosen.append(rec)

        season_results[slbl] = chosen
        avg_in = round(float(np.mean([c["measurement"]["outseam_in"] for c in chosen])), 2) if chosen else 0.0
        hm_cnt = len(accepted_high_med)
        print(f"[{s_idx:2d}/{len(target_seasons)}] {slbl}: {len(chosen)} players ({hm_cnt} high/med) | mean={avg_in:5.2f}\" | players={[ (c['player_name'].split()[-1], c['measurement']['outseam_in']) for c in chosen ]}")

        # Checkpoint caches every season!
        save_json(QWEN_CACHE_PATH, qwen_cache)
        save_json(CV_CACHE_PATH, cv_cache)
        save_json(RESULTS_PATH, season_results)

    for p in (preview_tmp, crop_tmp):
        if p.exists():
            p.unlink()

    thin = [s for s in sorted(season_results.keys()) if len(season_results[s]) < 3]
    elapsed = time.time() - t_all
    print(f"\nFINISHED in {elapsed/60:.1f} min! (Qwen4 calls={qwen_calls}, SAM3 calls={sam_calls})")
    print(f"Seasons with >= 3 verified players: {len(season_results) - len(thin)}/{len(season_results)}")
    if thin:
        print(f"Thin seasons (< 3 players) needing targeted gap-fill: {thin}")


if __name__ == "__main__":
    main()
