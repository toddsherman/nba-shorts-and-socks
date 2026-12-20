"""
Stage 4 (v2 — 20/year + 3D Pose-Invariant Measurement Pipeline):
Ultra-fast, high-precision 3-stage local AI pipeline across all 81 NBA seasons:

  Stage A — Parallel Native ANE Pre-Filter (`bin/pose3d` across 4 workers):
      Eliminates images with no detected human legs/hips in ~45 seconds total.
  Stage B — Fast SAM3.1 `"basketball shorts"` Pre-Filter (0.24s/img):
      Eliminates suits, street clothes, portraits, and non-uniform photos BEFORE Qwen4.
  Stage C — Unified Qwen4-35B-A3B-8bit (448px, compact 60-token JSON) +
            Target-Cropped SAM3.1 + Camera-Space 3D Vision Pose (`measure_shorts_pose_aware`):
      Processes all 81 seasons with round-robin player diversity (up to 3 distinct samples
      per player per season), early-stopping each season at `target` (default 20) verified
      3D-pose-corrected measurements!

All stages checkpoint cleanly and reuse Round 1 Qwen4 audits where available.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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

PRECHECK_CACHE_PATH = DATA_DIR / "precheck_v2_cache.json"
CV3D_CACHE_PATH = DATA_DIR / "cv3d_measurements_cache.json"
RESULTS_V2_PATH = DATA_DIR / "season_results_v2.json"


def path_key(local_path: str) -> str:
    return hashlib.sha1(local_path.encode()).hexdigest()[:16]


def run_pose3d_batch(inputs: list[dict], workers: int = 4) -> dict[str, dict]:
    """Run compiled native Swift `bin/pose3d` in parallel chunks across Apple Neural Engine."""
    if not inputs:
        return {}
    chunk_size = max(1, (len(inputs) + workers - 1) // workers)
    chunks = [inputs[i:i + chunk_size] for i in range(0, len(inputs), chunk_size)]

    def run_chunk(idx_chunk):
        idx, ch = idx_chunk
        fin = DATA_DIR / f"_p3d_in_{idx}.json"
        fout = DATA_DIR / f"_p3d_out_{idx}.json"
        fin.write_text(json.dumps(ch))
        subprocess.run(["bin/pose3d", str(fin), str(fout)], check=True)
        res = json.loads(fout.read_text())
        fin.unlink(missing_ok=True)
        fout.unlink(missing_ok=True)
        return res

    out_map = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res_list in ex.map(run_chunk, enumerate(chunks)):
            for r in res_list:
                out_map[r["id"]] = r
    return out_map


def run_pose3d_single(local_path: str, crop: list[int] | None) -> dict:
    fin = DATA_DIR / "_p3d_single_in.json"
    fout = DATA_DIR / "_p3d_single_out.json"
    fin.write_text(json.dumps([{"id": "one", "path": local_path, "crop": crop}]))
    subprocess.run(["bin/pose3d", str(fin), str(fout)], check=True)
    res = json.loads(fout.read_text())
    return res[0] if res else {}


def has_measurable_body_in_pose(pose_out: dict) -> bool:
    """Quick ANE pre-filter: require at least one person with hip + knee detected inside frame."""
    p3 = pose_out.get("pose3d")
    if p3 and ("left_hip" in p3 or "right_hip" in p3) and ("left_knee" in p3 or "right_knee" in p3):
        # Check knees aren't way off-frame
        ky = min(p3.get("left_knee", {"v2": 2.0})["v2"], p3.get("right_knee", {"v2": 2.0})["v2"])
        if 0.15 <= ky <= 1.05:
            return True
    for p2 in pose_out.get("poses2d", []):
        has_hip = "left_hip" in p2 or "right_hip" in p2 or "root" in p2
        has_knee = "left_knee" in p2 or "right_knee" in p2
        if has_hip and has_knee:
            return True
    return False


def make_qwen_preview(src_path: str, tmp_path: Path, max_side: int = 448) -> str:
    im = Image.open(src_path).convert("RGB")
    ms = max(im.width, im.height)
    if ms > max_side:
        scale = max_side / ms
        im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.Resampling.LANCZOS)
    im.save(tmp_path, format="JPEG", quality=86)
    return str(tmp_path)


def run_qwen_compact(model, processor, apply_chat_template, vlm_generate, item: dict, preview_path: Path) -> dict:
    """Fast 448px + compact 70-token Qwen4 audit (no sbox needed since SAM3+Vision-Hip handles shorts!)."""
    img_for_vlm = make_qwen_preview(item["local_path"], preview_path, max_side=448)
    team_hint = f" ({item['team']})" if item.get("team") else ""
    prompt_text = (
        f"Audit NBA photo of {item['player_name']}{team_hint} ({item['season']}).\n"
        f"Return ONLY compact JSON:\n"
        f'{{"ok":true/false,"vis":"full_body|head_to_ankle|head_to_knee|partial","pose":"standing_upright|walking_jogging|dribbling_crouching|jumping_shooting|seated_unusable","svis":"clear_both_edges|minor_occlusion|unusable","pbox":[x1,y1,x2,y2],"hvk":"high_mid_thigh|mid_thigh|above_knee|at_knee|below_knee"}}\n'
        f"ok=true ONLY if {item['player_name']} wears NBA jersey+shorts in a real game/court photo with unoccluded shorts & legs (false for suits, untucked warmups covering shorts, FIBA/Olympic/college, billboards, illustrations, headshots, team group photos blocking legs, or basketball blocking shorts). pbox=target player box 0-1000."
    )
    prompt = apply_chat_template(processor, model.config, prompt_text, num_images=1, enable_thinking=False)
    out = vlm_generate(model, processor, prompt, image=[img_for_vlm], max_tokens=115, temperature=0.0)
    raw = extract_json_from_text(out.text)
    if raw is None:
        return {"parse_error": True, "raw": out.text[:140]}
    return {
        "is_valid_nba_uniform": bool(raw.get("ok", raw.get("is_valid_nba_uniform", False))),
        "body_visibility": raw.get("vis", raw.get("body_visibility", "partial_unusable")),
        "pose": raw.get("pose", "standing_upright"),
        "shorts_visibility": raw.get("svis", raw.get("shorts_visibility", "unusable")),
        "target_person_box_1000": raw.get("pbox", raw.get("target_person_box_1000")),
        "hem_vs_knee": raw.get("hvk", raw.get("hem_vs_knee")),
    }


def run_sam_and_3d_pose(sam, item: dict, q: dict) -> dict:
    """Run target-cropped SAM3.1 ('person' + 'basketball shorts') + camera-space Vision 3D+2D Pose."""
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

    q_pbox_crop = None
    if pbox and len(pbox) == 4:
        q_pbox_crop = [pbox[0] / 1000 * W - cx0, pbox[1] / 1000 * H - cy0, pbox[2] / 1000 * W - cx0, pbox[3] / 1000 * H - cy0]

    # 1. SAM3 "person"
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

    # 2. Native Swift Vision 3D + 2D Pose on the target crop
    pose_out = run_pose3d_single(item["local_path"], [cx0, cy0, cx1, cy1])
    pose3d_raw = pose_out.get("pose3d")

    # Convert 2D poses to crop pixel coords and pick the skeleton inside person_mask
    best_joints_2d = {}
    best_cnt = -1
    for p2 in pose_out.get("poses2d", []):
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

    # Determine hip anchor for matching SAM3 shorts mask strictly to target player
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

    # 3. SAM3 "basketball shorts" strictly matched to target player's person_mask + hips
    shorts_mask = None
    shorts_score = 0.0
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
                    if person_mask is not None:
                        in_person = float((m & person_mask).sum()) / m_area
                        if in_person < 0.55:
                            continue
                    else:
                        in_person = 0.8
                    mys = np.where(m)[0]
                    rel_y = (float(mys.mean()) - p_top) / p_span
                    if not (0.28 <= rel_y <= 0.85):
                        continue
                    hip_bonus = 0.0
                    if mid_hip is not None:
                        hx, hy = mid_hip
                        bx1, by1, bx2, by2 = b.tolist()
                        dx = max(0.0, bx1 - hx, hx - bx2)
                        dy = max(0.0, by1 - hy, hy - by2)
                        hdist = (dx * dx + dy * dy) ** 0.5
                        if hdist <= 0.15 * p_span:
                            hip_bonus = 0.65 - (hdist / (0.15 * p_span)) * 0.25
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
        "vision_joints_count": len(best_joints_2d),
        "has_3d_pose": bool(meas and meas.get("has_3d_pose")),
        "measurement": meas,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", default="data/download_queue_v2.json")
    parser.add_argument("--target", type=int, default=20, help="Target verified samples per season")
    parser.add_argument("--max-per-player", type=int, default=3, help="Max verified samples per player per season")
    parser.add_argument("--seasons", default="", help="Optional comma-separated season subset")
    parser.add_argument("--skip-precheck", action="store_true")
    args = parser.parse_args()

    queue = json.loads(Path(args.queue).read_text())
    by_season = defaultdict(list)
    for it in queue:
        if it.get("local_path") and Path(it["local_path"]).exists():
            by_season[it["season"]].append(it)

    target_seasons = sorted(by_season.keys())
    if args.seasons:
        wanted = {s.strip() for s in args.seasons.split(",") if s.strip()}
        target_seasons = [s for s in target_seasons if s in wanted]

    precheck_cache = load_json(PRECHECK_CACHE_PATH)
    qwen_cache = load_json(QWEN_CACHE_PATH)
    cv3d_cache = load_json(CV3D_CACHE_PATH)
    season_results = load_json(RESULTS_V2_PATH)

    # ---- STAGE A: Parallel ANE 3D+2D Pose Pre-Filter on all unseen images ----
    if not args.skip_precheck:
        unseen_pose = []
        for slbl in target_seasons:
            for it in by_season[slbl]:
                pk = path_key(it["local_path"])
                if pk not in precheck_cache:
                    unseen_pose.append({"id": pk, "path": it["local_path"], "crop": None})
        if unseen_pose:
            t0 = time.time()
            print(f"[Stage A: ANE Pose Pre-Filter] Scanning {len(unseen_pose)} images across 4 parallel Swift workers...")
            p_res = run_pose3d_batch(unseen_pose, workers=4)
            passed_p = 0
            for pk, po in p_res.items():
                ok_body = has_measurable_body_in_pose(po)
                precheck_cache[pk] = {"pose_ok": ok_body}
                if ok_body:
                    passed_p += 1
            save_json(PRECHECK_CACHE_PATH, precheck_cache)
            print(f"  Stage A done in {time.time()-t0:.1f}s: {passed_p}/{len(unseen_pose)} ({100*passed_p/max(1,len(unseen_pose)):.1f}%) have measurable hips+knees!")

    # Load BOTH SAM3.1 and Qwen4-35B-A3B-8bit ONCE into 512 GB unified memory
    from mlx_cv.models.sam3 import SAM3Processor
    from mlx_vlm import load as vlm_load, generate as vlm_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    t0 = time.time()
    print(f"Loading SAM3.1 ({SAM3_MODEL_PATH})...")
    sam = SAM3Processor.from_pretrained(SAM3_MODEL_PATH)
    print(f"SAM3.1 ready in {time.time()-t0:.2f}s. Loading Qwen4-35B-A3B-8bit ({QWEN_MODEL_PATH})...")
    t1 = time.time()
    vlm_model, vlm_proc = vlm_load(QWEN_MODEL_PATH)
    print(f"Qwen4-35B-A3B-8bit ready in {time.time()-t1:.2f}s. Processing {len(target_seasons)} seasons (target={args.target}/season, max_per_player={args.max_per_player})!")

    preview_tmp = DATA_DIR / "_tmp_qwen_preview_v2.jpg"
    t_all = time.time()
    qwen_calls = 0
    sam_pre_skips = 0
    sam_full_calls = 0

    for s_idx, slbl in enumerate(target_seasons, 1):
        items = by_season[slbl]
        accepted_hm: list[dict] = []
        accepted_low: list[dict] = []
        per_player_cnt: dict[str, int] = defaultdict(int)
        seen_paths: set[str] = set()

        for item in items:
            if len(accepted_hm) >= args.target:
                break
            lp = item["local_path"]
            if lp in seen_paths:
                continue
            wt = item["wiki_title"]
            if per_player_cnt[wt] >= args.max_per_player:
                continue

            pk = path_key(lp)
            key = image_key(item)

            # Fast pre-filter check (skip if ANE found no measurable hips/knees, unless already Qwen-approved from Round 1!)
            pc = precheck_cache.get(pk, {"pose_ok": True})
            if not pc.get("pose_ok", True) and key not in qwen_cache:
                continue

            # Stage B (on-demand per image BEFORE Qwen4): ultra-fast 0.22s SAM3 shorts check on full image!
            if "sam_has_shorts" not in pc and key not in qwen_cache:
                try:
                    im_full = Image.open(lp).convert("RGB")
                    rs0 = sam.predict(im_full, "basketball shorts")
                    has_s = bool(rs0.detections.scores is not None and len(rs0.detections.scores) > 0 and float(np.max(rs0.detections.scores)) >= 0.30)
                except Exception:
                    has_s = False
                pc["sam_has_shorts"] = has_s
                precheck_cache[pk] = pc
            if not pc.get("sam_has_shorts", True) and key not in qwen_cache:
                sam_pre_skips += 1
                continue

            # Stage C1: Qwen4 compact audit (reusing Round 1 cache whenever present!)
            if key in qwen_cache:
                q = qwen_cache[key]["qwen"]
            else:
                tq = time.time()
                try:
                    q = run_qwen_compact(vlm_model, vlm_proc, apply_chat_template, vlm_generate, item, preview_tmp)
                except Exception as e:
                    q = {"error": str(e)}
                qwen_cache[key] = {
                    "season": slbl,
                    "player_name": item["player_name"],
                    "local_path": lp,
                    "qwen": q,
                    "elapsed_s": round(time.time() - tq, 2),
                }
                qwen_calls += 1

            if (
                not q.get("is_valid_nba_uniform")
                or q.get("shorts_visibility") == "unusable"
                or q.get("body_visibility") not in ("full_body", "head_to_ankle", "head_to_knee")
                or q.get("pose") == "seated_unusable"
            ):
                continue

            # Stage C2: Target-cropped SAM3.1 + Camera-Space 3D Vision Pose measurement!
            if key in cv3d_cache:
                cv_res = cv3d_cache[key]
            else:
                ts = time.time()
                cv_res = run_sam_and_3d_pose(sam, item, q)
                cv_res["elapsed_s"] = round(time.time() - ts, 2)
                cv3d_cache[key] = cv_res
                sam_full_calls += 1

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
                },
                "sam_scores": {
                    "person": cv_res["sam_person_score"],
                    "shorts": cv_res["sam_shorts_score"],
                    "vision_joints": cv_res["vision_joints_count"],
                },
                "measurement": meas,
            }

            seen_paths.add(lp)
            per_player_cnt[wt] += 1
            if meas["confidence"] in ("high", "medium"):
                accepted_hm.append(rec)
            else:
                accepted_low.append(rec)

        chosen = accepted_hm + accepted_low[:max(0, args.target - len(accepted_hm))]
        season_results[slbl] = chosen
        uniq_p = len({c["wiki_title"] for c in chosen})
        n_3d = sum(1 for c in chosen if c["measurement"].get("has_3d_pose"))
        avg_in = round(float(np.mean([c["measurement"]["outseam_in"] for c in chosen])), 2) if chosen else 0.0
        avg_2d = round(float(np.mean([c["measurement"]["outseam_2d_raw_in"] for c in chosen])), 2) if chosen else 0.0
        print(f"[{s_idx:2d}/{len(target_seasons)}] {slbl}: {len(chosen):2d} samples ({uniq_p:2d} unique players, {n_3d:2d} w/3D pose) | 3D_mean={avg_in:5.2f}\" (2D={avg_2d:5.2f}\") | qwen={qwen_calls} sam_skip={sam_pre_skips}")

        # Checkpoint every season!
        save_json(PRECHECK_CACHE_PATH, precheck_cache)
        save_json(QWEN_CACHE_PATH, qwen_cache)
        save_json(CV3D_CACHE_PATH, cv3d_cache)
        save_json(RESULTS_V2_PATH, season_results)

    if preview_tmp.exists():
        preview_tmp.unlink()

    thin = [(s, len(season_results[s])) for s in sorted(season_results) if len(season_results[s]) < args.target]
    tot = sum(len(v) for v in season_results.values())
    print(f"\nFINISHED in {(time.time()-t_all)/60:.1f} min! Total verified={tot}, Qwen calls={qwen_calls}, SAM pre-skips={sam_pre_skips}, SAM3D runs={sam_full_calls}")
    print(f"Seasons >= {args.target}: {len(season_results)-len(thin)}/{len(season_results)}")
    if thin:
        print(f"Seasons below {args.target} ({len(thin)}): {thin}")


if __name__ == "__main__":
    main()
