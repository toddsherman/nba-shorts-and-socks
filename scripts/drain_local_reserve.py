"""
Drain Local Reserve (Zero Downloads):
Evaluates every remaining already-downloaded, pose_ok candidate on local disk
across all seasons below `target` (default 20):
  1) Includes already-Qwen4-approved unmeasured candidates (0 VLM calls)
  2) Evaluates pose_ok images that were previously skipped by the uncropped SAM3 pre-filter
     (especially crucial for B&W 1946-1965 vintage photos & multi-player modern photos)
  3) Uses our strict pure-geometry 3D-pose measurement invariants + near-dup dhash guard.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from measure_shorts import (
    DATA_DIR,
    QWEN_CACHE_PATH,
    QWEN_MODEL_PATH,
    SAM3_MODEL_PATH,
    image_key,
    load_json,
    save_json,
)
from run_cv_pipeline_v2 import CV3D_CACHE_PATH, PRECHECK_CACHE_PATH, RESULTS_V2_PATH, path_key, run_pose3d_batch
from run_cv_pipeline_v2_fast import compute_crop_box, run_qwen_ultrafast, run_sam_with_precomputed_pose


def is_near_dup(dhash_hex: str, pname: str, seen_dh: list[tuple[int, str]]) -> bool:
    if not dhash_hex:
        return False
    try:
        v = int(dhash_hex, 16)
    except Exception:
        return False
    return any(bin(v ^ pv).count("1") <= 6 and pn == pname for pv, pn in seen_dh)


def main(target: int = 20):
    t_start = time.time()
    q_all = json.loads(Path("data/download_queue_v2.json").read_text())
    precheck_cache = load_json(PRECHECK_CACHE_PATH)
    qwen_cache = load_json(QWEN_CACHE_PATH)
    cv3d_cache = load_json(CV3D_CACHE_PATH)
    sr = load_json(RESULTS_V2_PATH)
    ph = json.loads(Path("data/players_heights.json").read_text())

    NAME_NORM = {"Ken Sailors": "Kenny Sailors", "Zydrunas Ilgauskas": "Žydrūnas Ilgauskas"}

    thin = {s: target - len(sr.get(s, [])) for s in sorted(sr.keys()) if len(sr.get(s, [])) < target}
    print(f"[Drain Local Reserve] {len(thin)}/81 seasons below {target} (missing {sum(thin.values())} total).")
    if not thin:
        return

    global_used_lp = {r["local_path"] for recs in sr.values() for r in recs}

    # Gather already-approved unmeasured AND pose_ok un-Qwen'd local candidates
    qwen_approved = []  # (season, item, q, crop_box)
    to_qwen_by_s = defaultdict(list)
    seen_key = set()

    for it in q_all:
        s = it["season"]
        if s not in thin:
            continue
        lp = it.get("local_path", "")
        if not lp or lp in global_used_lp or not Path(lp).exists():
            continue
        key = image_key(it)
        if key in seen_key:
            continue
        seen_key.add(key)

        # Ensure synced height & normalized player name
        if it["player_name"] in NAME_NORM:
            it["player_name"] = NAME_NORM[it["player_name"]]
        pe = ph.get(it.get("wiki_title", ""))
        if pe and pe.get("height") and abs(it["height_in"] - pe["height"]["height_in"]) > 0.1:
            it["height_in"] = pe["height"]["height_in"]
            it["height_cm"] = pe["height"]["height_cm"]
            it["height_display"] = pe["height"]["display"]

        if key in qwen_cache:
            q = qwen_cache[key].get("qwen", {})
            if (
                key not in cv3d_cache
                and q.get("is_valid_nba_uniform")
                and q.get("shorts_visibility") != "unusable"
                and q.get("body_visibility") in ("full_body", "head_to_ankle", "head_to_knee")
                and q.get("pose") != "seated_unusable"
            ):
                im = Image.open(lp)
                cb = compute_crop_box(im.width, im.height, q.get("target_person_box_1000"))
                qwen_approved.append((s, it, q, cb))
        else:
            pc = precheck_cache.get(path_key(lp), {"pose_ok": True})
            if pc.get("pose_ok", True):
                sam_flag = 0 if pc.get("sam_has_shorts") else 1
                to_qwen_by_s[s].append((sam_flag, it))

    print(f"  Already Qwen4-approved & unmeasured: {len(qwen_approved)}")
    print(f"  pose_ok & never Qwen4-evaluated: {sum(len(v) for v in to_qwen_by_s.values())}")

    # Run ultra-fast Qwen4 on remaining pose_ok candidates (prioritizing sam_has_shorts=True and fewest-sample players!)
    from mlx_vlm import load as vlm_load, generate as vlm_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    t1 = time.time()
    vlm_model, vlm_proc = vlm_load(QWEN_MODEL_PATH)
    print(f"[Stage 1: Qwen4 Reserve Audit] Loaded in {time.time()-t1:.2f}s...")
    preview_tmp = DATA_DIR / "_tmp_qwen_reserve.jpg"
    approved_counts = defaultdict(int)
    for s, _, _, _ in qwen_approved:
        approved_counts[s] += 1

    qwen_calls = 0
    for idx, s in enumerate(sorted(thin.keys()), 1):
        need = thin[s]
        q_cap = int(need * 3.0) + 5
        if approved_counts[s] >= q_cap:
            continue
        have_by_p = defaultdict(int)
        for r in sr.get(s, []):
            have_by_p[r["wiki_title"]] += 1
        cands = to_qwen_by_s.get(s, [])
        cands.sort(key=lambda tup: (tup[0], have_by_p.get(tup[1]["wiki_title"], 0), -float(tup[1].get("rank_score", 0.0))))

        for _, it in cands:
            if approved_counts[s] >= q_cap:
                break
            key = image_key(it)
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
                approved_counts[s] += 1

        if idx % 15 == 0 or idx == len(thin):
            print(f"  Qwen4 Reserve [{idx:2d}/{len(thin)}] {s}: calls={qwen_calls}, total_approved={len(qwen_approved)} [{time.time()-t1:.0f}s]")
            save_json(QWEN_CACHE_PATH, qwen_cache)

    save_json(QWEN_CACHE_PATH, qwen_cache)
    if preview_tmp.exists():
        preview_tmp.unlink()
    del vlm_model, vlm_proc

    if not qwen_approved:
        print("No new approved candidates.")
        return

    # Stage 2: Single 4-worker batched ANE 3D Pose
    t2 = time.time()
    print(f"[Stage 2: Batched ANE 3D Pose] Running 4-worker Swift batch on {len(qwen_approved)} crops...")
    crop_inputs = [{"id": image_key(it), "path": it["local_path"], "crop": list(cb)} for _, it, _, cb in qwen_approved]
    crop_poses = run_pose3d_batch(crop_inputs, workers=4)
    print(f"  Stage 2 done in {time.time()-t2:.1f}s!")

    # Stage 3: SAM3.1 + Strict Pure-Geometry 3D Pose Measurement
    from mlx_cv.models.sam3 import SAM3Processor
    sam = SAM3Processor.from_pretrained(SAM3_MODEL_PATH)
    app_by_s = defaultdict(list)
    for s, it, q, cb in qwen_approved:
        app_by_s[s].append((it, q, cb))

    added = 0
    for s in sorted(app_by_s.keys()):
        existing = list(sr.get(s, []))
        seen_paths = {r["local_path"] for r in existing}
        per_p = defaultdict(int)
        seen_dh = []
        for r in existing:
            per_p[r["wiki_title"]] += 1
            if r.get("dhash"):
                try:
                    seen_dh.append((int(r["dhash"], 16), r["player_name"]))
                except Exception:
                    pass
        y1 = int(s[:4])
        max_per_p = 10 if y1 <= 1949 else (7 if y1 <= 1969 else 5)

        # Sort approved by players with fewest existing samples first
        app_by_s[s].sort(key=lambda tup: per_p.get(tup[0]["wiki_title"], 0))
        for it, q, cb in app_by_s[s]:
            if len(existing) >= target:
                break
            lp = it["local_path"]
            wt = it["wiki_title"]
            if lp in seen_paths or per_p[wt] >= max_per_p:
                continue
            if is_near_dup(it.get("dhash", ""), it["player_name"], seen_dh):
                continue
            key = image_key(it)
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
            if it.get("dhash"):
                try:
                    seen_dh.append((int(it["dhash"], 16), it["player_name"]))
                except Exception:
                    pass
            added += 1
        sr[s] = existing

    save_json(CV3D_CACHE_PATH, cv3d_cache)
    save_json(RESULTS_V2_PATH, sr)

    tot = sum(len(v) for v in sr.values())
    ge20 = sum(1 for v in sr.values() if len(v) >= target)
    ge16 = sum(1 for v in sr.values() if len(v) >= 16)
    still_thin = [(s, len(sr[s])) for s in sorted(sr) if len(sr[s]) < target]
    print(f"\nRESERVE DRAIN DONE in {(time.time()-t_start)/60:.1f} min! Added +{added} -> Total={tot} across 81 seasons (avg={tot/81:.1f}/yr)")
    print(f"Seasons >= 20: {ge20}/81 | >= 16: {ge16}/81 | min={min(len(v) for v in sr.values())}")
    if still_thin:
        print(f"Still below {target} ({len(still_thin)}): {still_thin}")


if __name__ == "__main__":
    main()
