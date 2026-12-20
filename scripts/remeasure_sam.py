import json
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mlx_cv.models.sam3 import SAM3Processor
from run_cv_pipeline import run_sam_single, RESULTS_PATH
from measure_shorts import (
    CV_CACHE_PATH,
    DATA_DIR,
    QWEN_CACHE_PATH,
    SAM3_MODEL_PATH,
    image_key,
    load_json,
    save_json,
)


def main():
    queue = json.loads(Path("data/download_queue.json").read_text())
    by_season = defaultdict(list)
    for it in queue:
        by_season[it["season"]].append(it)

    qwen_cache = load_json(QWEN_CACHE_PATH)
    cv_cache = {}
    season_results = {}

    t0 = time.time()
    sam = SAM3Processor.from_pretrained(SAM3_MODEL_PATH)
    print(f"SAM3 loaded in {time.time()-t0:.2f}s — re-measuring all cached Qwen4 ok=True photos with Vision-Hip+Person-Mask matching...")

    crop_tmp = DATA_DIR / "_tmp_sam_crop.jpg"
    total_sam = 0
    for s_idx, slbl in enumerate(sorted(by_season.keys()), 1):
        hm, low = {}, {}
        for item in by_season[slbl]:
            if len(hm) >= 5:
                break
            wt = item["wiki_title"]
            if wt in hm or not Path(item["local_path"]).exists():
                continue
            key = image_key(item)
            qe = qwen_cache.get(key)
            if not qe:
                continue
            q = qe["qwen"]
            if (
                not q.get("is_valid_nba_uniform")
                or q.get("shorts_visibility") == "unusable"
                or q.get("body_visibility") not in ("full_body", "head_to_ankle", "head_to_knee")
                or q.get("pose") == "seated_unusable"
            ):
                continue
            res = run_sam_single(sam, item, q, crop_tmp)
            cv_cache[key] = res
            total_sam += 1
            meas = res.get("measurement")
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
                    "person": res["sam_person_score"],
                    "shorts": res["sam_shorts_score"],
                    "shorts_iou_qwen": res["sam_shorts_iou_qwen"],
                    "vision_joints": res["vision_joints_count"],
                },
                "measurement": meas,
            }
            if meas["confidence"] in ("high", "medium"):
                hm[wt] = rec
            elif wt not in low:
                low[wt] = rec

        chosen = list(hm.values())
        for wt, rec in low.items():
            if len(chosen) >= 5:
                break
            if wt not in hm:
                chosen.append(rec)
        season_results[slbl] = chosen
        avg = round(float(np.mean([c["measurement"]["outseam_in"] for c in chosen])), 2) if chosen else 0.0
        summary_p = [(c["player_name"].split()[-1], c["measurement"]["outseam_in"]) for c in chosen]
        print(f"[{s_idx:2d}/81] {slbl}: {len(chosen)} players ({len(hm)} hm) mean={avg:5.2f}\" -> {summary_p}")

    if crop_tmp.exists():
        crop_tmp.unlink()
    save_json(CV_CACHE_PATH, cv_cache)
    save_json(RESULTS_PATH, season_results)
    thin3 = [s for s in sorted(season_results) if len(season_results[s]) < 3]
    tot_obs = sum(len(v) for v in season_results.values())
    print(f"\nDONE in {time.time()-t0:.1f}s ({total_sam} SAM3 runs)! Total clean obs={tot_obs}, seasons >=3: {81-len(thin3)}/81, <3 ({len(thin3)}): {thin3}")


if __name__ == "__main__":
    main()
