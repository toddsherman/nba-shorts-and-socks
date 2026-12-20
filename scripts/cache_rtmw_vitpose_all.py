"""
Cache RTMW3D-X (133-kpt 2D + corrected metric 3D Z + foot heels/toes) and
ViTPose+ Huge (17-kpt SOTA 2D on MPS) for all 3,698 verified NBA observations
into SQLite table `rtmw_vitpose_cache` inside `data/v3_cache.sqlite`.

Notes:
  - Uses our verified SimCC-Z bugfix: ONNX simcc_z has 576 bins (split_ratio=2 -> max=288,
    center=144), so metric root-relative Z in meters is:
      z_m = (simcc_z_loc / 144.0 - 1.0) * 2.1744869
    (fixes rtmlib's upstream /192 height-width bug; verified by scale-free rigid femur test).
  - Resumable: skips obs_keys already stored in `rtmw_vitpose_cache`.
"""
import json
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from rtmlib.tools.pose_estimation import RTMPose3d
from transformers import AutoProcessor, VitPoseForPoseEstimation

DB_PATH = Path("data/v3_cache.sqlite")
RTMW_ONNX = "/Users/toddsherman/Local Models/RTMW-WholeBody/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx"
VITPOSE_DIR = "/Users/toddsherman/Local Models/vitpose-plus-huge"


def main():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS rtmw_vitpose_cache (
            obs_key TEXT PRIMARY KEY,
            pose_json TEXT
        )
    """)
    conn.commit()

    done_keys = {r[0] for r in conn.execute("SELECT obs_key FROM rtmw_vitpose_cache")}
    rows = conn.execute(
        "SELECT obs_key, local_path, record_json FROM verified_obs ORDER BY obs_key"
    ).fetchall()

    todo = []
    for obs_key, local_path, rj in rows:
        if obs_key in done_keys:
            continue
        rec = json.loads(rj)
        c1000 = rec["measurement"]["overlay"]["crop_box_1000"]
        todo.append((obs_key, local_path, c1000))

    print(f"Total verified_obs: {len(rows)} | Already cached: {len(done_keys)} | To run: {len(todo)}")
    if not todo:
        print("All poses already cached!")
        return

    # Stage 1: RTMW3D-X on CPU (~24 img/s -> ~2.5 min for 3,698)
    print(f"\n[Stage 1/2] Loading RTMW3D-X ({RTMW_ONNX})...")
    rtm = RTMPose3d(
        onnx_model=RTMW_ONNX,
        model_input_size=(288, 384),
        backend="onnxruntime",
        device="cpu",
    )

    t0 = time.time()
    rtm_results = {}
    valid_meta = []
    for idx, (obs_key, local_path, c1000) in enumerate(todo):
        img = cv2.imread(local_path)
        if img is None:
            print(f"  WARN: could not read {local_path}")
            continue
        H, W = img.shape[:2]
        bx = [c1000[0] * W / 1000.0, c1000[1] * H / 1000.0, c1000[2] * W / 1000.0, c1000[3] * H / 1000.0]
        k3d, scores, simcc, k2d = rtm(img, bboxes=[bx])
        z_m = (simcc[0, :, 2] / 144.0 - 1.0) * 2.1744869
        rtm_results[obs_key] = {
            "W": W,
            "H": H,
            "bbox": [round(x, 2) for x in bx],
            "rtm_k2d": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in k2d[0, :23]],
            "rtm_sc": [round(float(s), 4) for s in scores[0, :23]],
            "rtm_z_m": [round(float(z), 4) for z in z_m[:23]],
        }
        valid_meta.append((obs_key, local_path, W, H, bx))
        if (idx + 1) % 500 == 0 or (idx + 1) == len(todo):
            dt = time.time() - t0
            print(f"  RTMW3D-X: {idx+1}/{len(todo)} ({(idx+1)/max(0.1,dt):.1f} img/s, elapsed {dt:.1f}s)", flush=True)

    del rtm

    # Stage 2: ViTPose+ Huge on MPS in batches of 16 (~50 img/s -> ~1.2 min for 3,698)
    print(f"\n[Stage 2/2] Loading ViTPose+ Huge ({VITPOSE_DIR})...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(VITPOSE_DIR)
    model = VitPoseForPoseEstimation.from_pretrained(VITPOSE_DIR).to(device).eval()

    t1 = time.time()
    BS = 16
    pending_writes = []
    with torch.no_grad():
        for i in range(0, len(valid_meta), BS):
            chunk = valid_meta[i:i + BS]
            pil_imgs = []
            coco_boxes = []
            ok_chunk = []
            for obs_key, local_path, W, H, bx in chunk:
                img = cv2.imread(local_path)
                if img is None:
                    continue
                pil_imgs.append(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                x1, y1, x2, y2 = bx
                coco_boxes.append([[x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)]])
                ok_chunk.append(obs_key)
            if not ok_chunk:
                continue
            inputs = processor(images=pil_imgs, boxes=coco_boxes, return_tensors="pt").to(device)
            inputs["dataset_index"] = torch.zeros(len(ok_chunk), dtype=torch.long, device=device)
            outputs = model(**inputs)
            res = processor.post_process_pose_estimation(outputs, boxes=coco_boxes)
            for obs_key, r_list in zip(ok_chunk, res):
                entry = rtm_results[obs_key]
                if r_list:
                    kp = r_list[0]["keypoints"].cpu().numpy()
                    sc = r_list[0]["scores"].cpu().numpy()
                    entry["vit_k2d"] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in kp]
                    entry["vit_sc"] = [round(float(s), 4) for s in sc]
                else:
                    entry["vit_k2d"] = None
                    entry["vit_sc"] = None
                pending_writes.append((obs_key, json.dumps(entry)))

            if len(pending_writes) >= 256 or (i + BS) >= len(valid_meta):
                conn.executemany(
                    "INSERT OR REPLACE INTO rtmw_vitpose_cache (obs_key, pose_json) VALUES (?, ?)",
                    pending_writes,
                )
                conn.commit()
                pending_writes.clear()

            done_cnt = min(i + BS, len(valid_meta))
            if done_cnt % 512 == 0 or done_cnt == len(valid_meta):
                dt = time.time() - t1
                print(f"  ViTPose+ Huge: {done_cnt}/{len(valid_meta)} ({done_cnt/max(0.1,dt):.1f} img/s, elapsed {dt:.1f}s)", flush=True)

    del model
    if device == "mps":
        torch.mps.empty_cache()

    total_cached = conn.execute("SELECT COUNT(*) FROM rtmw_vitpose_cache").fetchone()[0]
    print(f"\nDONE! Total rows in rtmw_vitpose_cache: {total_cached}")
    conn.close()


if __name__ == "__main__":
    main()
