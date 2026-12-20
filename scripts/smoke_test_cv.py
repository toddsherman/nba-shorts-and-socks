import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
import Vision
import Quartz
from Foundation import NSURL

os.makedirs("data/smoke", exist_ok=True)
img_path = Path("data/smoke/jordan_1987.jpg")

if not img_path.exists():
    # Fetch image URL via Wikimedia API
    api = "https://commons.wikimedia.org/w/api.php?action=query&titles=File:Jordan_by_Lipofsky_16577.jpg&prop=imageinfo&iiprop=url&iiurlwidth=1024&format=json"
    req = urllib.request.Request(api, headers={"User-Agent": "NBAShortsResearch/1.0 (local research)"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.load(r)
    page = list(d["query"]["pages"].values())[0]
    url = page["imageinfo"][0].get("thumburl") or page["imageinfo"][0]["url"]
    print("Downloading:", url)
    req2 = urllib.request.Request(url, headers={"User-Agent": "NBAShortsResearch/1.0 (local research)"})
    with urllib.request.urlopen(req2, timeout=20) as r2:
        img_path.write_bytes(r2.read())

img = Image.open(img_path).convert("RGB")
W, H = img.size
print(f"Image size: {W}x{H}")

# 1. Test Apple Vision Human Body Pose
t0 = time.time()
file_url = NSURL.fileURLWithPath_(str(img_path.resolve()))
handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(file_url, None)
req_pose = Vision.VNDetectHumanBodyPoseRequest.alloc().init()
ok, err = handler.performRequests_error_([req_pose], None)
results = req_pose.results() or []
print(f"Vision Pose: {len(results)} people detected in {time.time()-t0:.3f}s")
for idx, obs in enumerate(results[:3]):
    pts, perr = obs.recognizedPointsForGroupKey_error_(Vision.VNHumanBodyPoseObservationJointsGroupNameAll, None)
    summary = {}
    for k in [
        Vision.VNHumanBodyPoseObservationJointNameNose,
        Vision.VNHumanBodyPoseObservationJointNameNeck,
        Vision.VNHumanBodyPoseObservationJointNameRoot,
        Vision.VNHumanBodyPoseObservationJointNameLeftHip,
        Vision.VNHumanBodyPoseObservationJointNameRightHip,
        Vision.VNHumanBodyPoseObservationJointNameLeftKnee,
        Vision.VNHumanBodyPoseObservationJointNameRightKnee,
        Vision.VNHumanBodyPoseObservationJointNameLeftAnkle,
        Vision.VNHumanBodyPoseObservationJointNameRightAnkle,
    ]:
        p = pts.get(k)
        if p and p.confidence() > 0.1:
            # Vision coordinates have origin at bottom-left! Convert to top-left pixel coords.
            x = p.location().x * W
            y = (1.0 - p.location().y) * H
            summary[str(k).split("_")[-1]] = (round(x, 1), round(y, 1), round(p.confidence(), 2))
    print(f"  Person {idx}: {summary}")

# 2. Test SAM 3.1 local checkpoint
t0 = time.time()
from mlx_cv.models.sam3 import SAM3Processor
sam_path = "/Users/toddsherman/Local Models/SAM3.1-Multiplex-BF16-MLX"
print("Loading SAM3.1 from:", sam_path)
sam = SAM3Processor.from_pretrained(sam_path)
print(f"SAM3.1 loaded in {time.time()-t0:.2f}s")

for prompt in ["person", "basketball shorts", "shorts"]:
    t1 = time.time()
    pred = sam.predict(img, prompt)
    print(f"SAM3 prompt='{prompt}' in {time.time()-t1:.2f}s -> type={type(pred)}, dir={[a for a in dir(pred) if not a.startswith('_')]}")
    if hasattr(pred, "scores"):
        print("  scores:", np.asarray(pred.scores).tolist()[:5])
    if hasattr(pred, "boxes"):
        print("  boxes:", np.asarray(pred.boxes).tolist()[:5])
    if hasattr(pred, "masks"):
        masks = np.asarray(pred.masks)
        print("  masks shape:", masks.shape)

# 3. Test Qwen4-35B-A3B-8bit local checkpoint
t0 = time.time()
from mlx_vlm import load as vlm_load, generate as vlm_generate
from mlx_vlm.prompt_utils import apply_chat_template
qwen_path = "/Users/toddsherman/Local Models/Qwen4-35B-A3B-8bit"
print("Loading Qwen4-35B-A3B-8bit from:", qwen_path)
model, processor = vlm_load(qwen_path)
print(f"Qwen4 loaded in {time.time()-t0:.2f}s")

t1 = time.time()
prompt_text = (
    "Inspect this NBA photo of Michael Jordan. Return ONLY valid JSON with keys: "
    "is_target_player (bool), nba_uniform (bool), body_visibility (full_body|head_to_ankle|head_to_knee|partial), "
    "pose (standing|running|jumping|crouching), target_person_box_1000 ([x1,y1,x2,y2] normalized 0-1000), "
    "shorts_box_1000 ([x1,y1,x2,y2] normalized 0-1000), hem_vs_knee (high_thigh|mid_thigh|above_knee|at_knee|below_knee)."
)
prompt = apply_chat_template(processor, model.config, prompt_text, num_images=1, enable_thinking=False)
out = vlm_generate(model, processor, prompt, image=[str(img_path)], max_tokens=256, temperature=0.0)
print(f"Qwen4 generated in {time.time()-t1:.2f}s:")
print(out.text)
