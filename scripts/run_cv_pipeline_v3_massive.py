"""
High-Throughput Massive-Scale 3D Pose CV Pipeline (v3):
Designed to scale from 1,491 observations to 10,000–20,000+ unique NBA player-seasons
across all 81 NBA seasons (1946–47 through 2026–27) on Apple Silicon M5 Ultra.

Architecture & Throughput Optimizations:
  - SQLite ACID checkpoint store (`data/v3_cache.sqlite`) — zero slow JSON rewrites, instant resume
  - Seeds directly from verified v2 results (`data/season_results_v2.json`) so zero prior work is lost
  - Stage 0: `SigLIP2-so400m-patch14-384` (local SSD copy, bs=64 MPS, ~35 img/s) rejects headshots, suits, crowds, graphics
  - Stage 1: 16-worker native Apple Neural Engine `bin/pose3d` (~61 img/s) rejects frames without legs/hips
  - Stage 2: `SAM3Fast` (`return_masks=False`, ~4 img/s) pre-screens for detectable basketball shorts
  - Stage 3: Batched `Qwen4-35B-A3B-8bit` via `mlx_vlm.batch_generate` (bs=16, 384x384 letterboxed + exact coordinate un-letterbox, ~2.5-3.0 img/s)
             — stops evaluating additional photos for a (bref_id, season) once it has enough approved candidates!
  - Stage 4: 16-worker batched ANE `bin/pose3d` on all Qwen4-approved target crops (~61 img/s)
  - Stage 5: `SAM3Fast` vision-feature-reusing dual-prompt segmentation ("person" + "basketball shorts"/"shorts", 2.23 img/s)
             + `measure_shorts_pose_aware` strict pure-geometry 3D invariants + near-dup dhash guard!
"""
import argparse
import hashlib
import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from measure_shorts import (
    DATA_DIR,
    QWEN_MODEL_PATH,
    SAM3_MODEL_PATH,
    box_iou,
    extract_json_from_text,
)
from measure_shorts_3d import measure_shorts_pose_aware
from run_cv_pipeline_v2 import has_measurable_body_in_pose, run_pose3d_batch
from run_cv_pipeline_v2_fast import HVK_MAP, POSE_MAP, VIS_MAP, compute_crop_box
from sam3_fast import SAM3Fast

SIGLIP_MODEL_PATH = "/Users/toddsherman/Local Models/siglip2-so400m-patch14-384"
SQLITE_PATH = DATA_DIR / "v3_cache.sqlite"
CENSUS_PATH = DATA_DIR / "nba_full_census.json"
RESULTS_V2_PATH = DATA_DIR / "season_results_v2.json"
RESULTS_V3_PATH = DATA_DIR / "season_results_v3.json"


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(SQLITE_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS siglip_cache (
            path_key TEXT PRIMARY KEY,
            score REAL,
            ok INTEGER
        );
        CREATE TABLE IF NOT EXISTS pose_cache (
            path_key TEXT PRIMARY KEY,
            pose_ok INTEGER
        );
        CREATE TABLE IF NOT EXISTS sam_pre_cache (
            path_key TEXT PRIMARY KEY,
            has_shorts INTEGER,
            checked_vintage INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS qwen_cache (
            item_key TEXT PRIMARY KEY,
            qwen_json TEXT
        );
        CREATE TABLE IF NOT EXISTS cv3d_cache (
            item_key TEXT PRIMARY KEY,
            passed INTEGER,
            result_json TEXT
        );
        CREATE TABLE IF NOT EXISTS verified_obs (
            obs_key TEXT PRIMARY KEY,
            season TEXT,
            bref_id TEXT,
            player_name TEXT,
            local_path TEXT UNIQUE,
            dhash TEXT,
            record_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_ver_season_bref ON verified_obs(season, bref_id);
        """
    )
    conn.commit()
    return conn


def pkey(lp: str) -> str:
    return hashlib.sha1(lp.encode()).hexdigest()[:16]


def ikey(it: dict) -> str:
    return hashlib.sha1(f"{it['season']}|{it.get('bref_id') or it['player_name']}|{it['local_path']}".encode()).hexdigest()[:16]


def seed_from_v2(conn: sqlite3.Connection):
    """Import all existing verified v2 measurements into v3 SQLite store, enriched with BBRef bref_id, pos, games, mp."""
    cur = conn.execute("SELECT COUNT(*) FROM verified_obs")
    if cur.fetchone()[0] > 0:
        return
    if not RESULTS_V2_PATH.exists() or not CENSUS_PATH.exists():
        return

    census = json.loads(CENSUS_PATH.read_text())
    # Build lookup (season, lower_name) -> census player record
    season_name_map = {}
    global_name_map = {}
    for slbl, sdata in census["seasons"].items():
        for p in sdata["players"]:
            nl = p["name"].lower().strip()
            season_name_map[(slbl, nl)] = p
            global_name_map[nl] = p
            wtl = (p.get("wiki_title") or "").lower().strip()
            if wtl:
                season_name_map[(slbl, wtl)] = p
                global_name_map[wtl] = p

    sr2 = json.loads(RESULTS_V2_PATH.read_text())
    inserted = 0
    for slbl, recs in sr2.items():
        for r in recs:
            nl = r["player_name"].lower().strip()
            wtl = (r.get("wiki_title") or "").lower().strip()
            cp = season_name_map.get((slbl, nl)) or season_name_map.get((slbl, wtl)) or global_name_map.get(nl) or global_name_map.get(wtl)
            bref_id = cp["bref_id"] if cp else f"v2_{hashlib.md5(nl.encode()).hexdigest()[:8]}"
            rec = dict(r)
            rec["bref_id"] = bref_id
            if cp:
                rec["pos"] = cp.get("pos", "")
                rec["games"] = cp.get("games", 0)
                rec["mp"] = cp.get("mp", 0)
                if cp.get("team") and (not rec.get("team") or "Category:" in rec.get("team", "")):
                    rec["team"] = cp["team"]
            ok_key = hashlib.sha1(f"v2|{slbl}|{rec['local_path']}".encode()).hexdigest()[:16]
            try:
                conn.execute(
                    "INSERT OR IGNORE INTO verified_obs(obs_key, season, bref_id, player_name, local_path, dhash, record_json) VALUES (?,?,?,?,?,?,?)",
                    (ok_key, slbl, bref_id, rec["player_name"], rec["local_path"], rec.get("dhash", ""), json.dumps(rec)),
                )
                inserted += 1
            except sqlite3.IntegrityError:
                pass
    conn.commit()
    print(f"[Seed v2 -> v3] Imported {inserted} verified v2 observations into {SQLITE_PATH}", flush=True)


def run_siglip_stage(conn: sqlite3.Connection, items: list[dict], threshold: float = -0.04):
    """Stage 0: Batched SigLIP2-so400m zero-shot court/full-body filter (~35 img/s on MPS)."""
    # Check cache
    existing = dict(conn.execute("SELECT path_key, ok FROM siglip_cache").fetchall())
    todo = []
    seen_pk = set()
    for it in items:
        lp = it["local_path"]
        pk = pkey(lp)
        if pk not in existing and pk not in seen_pk and Path(lp).exists():
            seen_pk.add(pk)
            todo.append((pk, lp))

    if not todo:
        return

    import torch
    from transformers import AutoModel, AutoProcessor

    t0 = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[Stage 0: SigLIP2 Filter] Loading SigLIP2 on {device} for {len(todo):,} images...", flush=True)
    proc = AutoProcessor.from_pretrained(SIGLIP_MODEL_PATH)
    model = AutoModel.from_pretrained(SIGLIP_MODEL_PATH, dtype=torch.float16).to(device).eval()

    texts = [
        "a full body photograph of a basketball player wearing jersey and basketball shorts on a court",
        "a basketball player playing in an NBA game showing jersey and shorts",
        "a closeup portrait headshot of a person's face and shoulders",
        "a person wearing a business suit jacket street clothes or at a press podium",
        "a logo graphic trophy banner empty stadium crowd or text card",
    ]
    with torch.no_grad():
        t_inp = proc(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(device)
        t_feat = model.get_text_features(**t_inp)
        if hasattr(t_feat, "pooler_output"):
            t_feat = t_feat.pooler_output
        t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)
        logit_scale = model.logit_scale.exp()
        logit_bias = model.logit_bias

    bs = 64
    passed = 0
    rows_buf = []
    t1 = time.time()
    for i in range(0, len(todo), bs):
        batch = todo[i : i + bs]
        imgs, valid_pks = [], []
        for pk, lp in batch:
            try:
                imgs.append(Image.open(lp).convert("RGB"))
                valid_pks.append(pk)
            except Exception:
                rows_buf.append((pk, -1.0, 0))
        if imgs:
            with torch.no_grad():
                im_inp = proc(images=imgs, return_tensors="pt").to(device)
                i_feat = model.get_image_features(**im_inp)
                if hasattr(i_feat, "pooler_output"):
                    i_feat = i_feat.pooler_output
                i_feat = i_feat / i_feat.norm(dim=-1, keepdim=True)
                logits = (i_feat @ t_feat.T) * logit_scale + logit_bias
                probs = torch.sigmoid(logits).cpu().numpy()
            for pk, pr in zip(valid_pks, probs):
                score = float(max(pr[0], pr[1]) - max(pr[2], pr[3], pr[4]))
                ok = 1 if score >= threshold else 0
                passed += ok
                rows_buf.append((pk, round(score, 4), ok))
        if len(rows_buf) >= 512 or i + bs >= len(todo):
            conn.executemany("INSERT OR REPLACE INTO siglip_cache(path_key, score, ok) VALUES (?,?,?)", rows_buf)
            conn.commit()
            rows_buf.clear()
        if (i + bs) % 1024 == 0 or i + bs >= len(todo):
            dt = max(0.1, time.time() - t1)
            done = min(len(todo), i + bs)
            print(f"  SigLIP2 [{done:,}/{len(todo):,}] passed={passed:,} ({100*passed/done:.1f}%) | {done/dt:.1f} img/s", flush=True)

    del model, proc
    if device == "mps":
        torch.mps.empty_cache()


def run_pose_prefilter(conn: sqlite3.Connection, items: list[dict]):
    """Stage 1: 16-worker native ANE bin/pose3d (~61 img/s)."""
    existing = dict(conn.execute("SELECT path_key, pose_ok FROM pose_cache").fetchall())
    todo = []
    seen = set()
    for it in items:
        lp = it["local_path"]
        pk = pkey(lp)
        if pk not in existing and pk not in seen and Path(lp).exists():
            seen.add(pk)
            todo.append({"id": pk, "path": lp, "crop": None})
    if not todo:
        return

    t0 = time.time()
    print(f"[Stage 1: 16-Worker ANE Pose3D Pre-Filter] Scanning {len(todo):,} images...", flush=True)
    # Chunk into batches of 2000 for incremental progress & SQLite saves
    passed = 0
    for i in range(0, len(todo), 2000):
        chunk = todo[i : i + 2000]
        res = run_pose3d_batch(chunk, workers=16)
        rows = []
        for entry in chunk:
            pk = entry["id"]
            ok = 1 if has_measurable_body_in_pose(res.get(pk)) else 0
            passed += ok
            rows.append((pk, ok))
        conn.executemany("INSERT OR REPLACE INTO pose_cache(path_key, pose_ok) VALUES (?,?)", rows)
        conn.commit()
        done = min(len(todo), i + 2000)
        print(f"  Pose3D [{done:,}/{len(todo):,}] passed={passed:,} ({100*passed/done:.1f}%) [{time.time()-t0:.1f}s]", flush=True)


def run_sam_prescreen(conn: sqlite3.Connection, sam: SAM3Fast, items: list[dict]):
    """Stage 2: Fast SAM3Fast box-only shorts pre-screen (return_masks=False, ~4 img/s)."""
    existing = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT path_key, has_shorts, checked_vintage FROM sam_pre_cache").fetchall()}
    todo = []
    seen = set()
    for it in items:
        lp = it["local_path"]
        pk = pkey(lp)
        is_vint = 1 if int(it["season"][:4]) <= 1982 else 0
        ex = existing.get(pk)
        if ex is not None and (ex[0] == 1 or not is_vint or ex[1] == 1):
            continue
        if pk not in seen and Path(lp).exists():
            seen.add(pk)
            todo.append((pk, lp, is_vint))
    if not todo:
        return

    t0 = time.time()
    print(f"[Stage 2: SAM3Fast Box-Only Shorts Pre-Screen] Scanning {len(todo):,} images...", flush=True)
    passed = 0
    buf = []
    for idx, (pk, lp, is_vint) in enumerate(todo, 1):
        try:
            im = Image.open(lp).convert("RGB")
            enc = sam.encode_image(im)
            _, scores, _ = sam.decode_prompt(enc, "basketball shorts", score_threshold=0.28, return_masks=False)
            has_s = 1 if len(scores) > 0 else 0
            if not has_s and is_vint:
                _, s2, _ = sam.decode_prompt(enc, "shorts", score_threshold=0.27, return_masks=False)
                has_s = 1 if len(s2) > 0 else 0
        except Exception:
            has_s = 0
        passed += has_s
        buf.append((pk, has_s, is_vint))
        if len(buf) >= 200 or idx == len(todo):
            conn.executemany("INSERT OR REPLACE INTO sam_pre_cache(path_key, has_shorts, checked_vintage) VALUES (?,?,?)", buf)
            conn.commit()
            buf.clear()
            dt = max(0.1, time.time() - t0)
            print(f"  SAM3 Pre-Screen [{idx:,}/{len(todo):,}] passed={passed:,} ({100*passed/idx:.1f}%) | {idx/dt:.2f} img/s", flush=True)


def make_letterbox_384(lp: str, out_path: Path) -> tuple[float, int, int, int, int]:
    """Letterbox image to fixed 384x384 (preserving exact aspect ratio) and return (scale, pad_x, pad_y, nw, nh)."""
    im = Image.open(lp).convert("RGB")
    W, H = im.size
    scale = 384.0 / max(W, H)
    nw, nh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (384, 384), (0, 0, 0))
    px = (384 - nw) // 2
    py = (384 - nh) // 2
    canvas.paste(resized, (px, py))
    canvas.save(out_path, "JPEG", quality=85)
    return scale, px, py, nw, nh


def unletterbox_box_1000(b: list, pad_x: int, pad_y: int, nw: int, nh: int) -> list[int] | None:
    if not b or len(b) != 4:
        return None
    try:
        x1 = int(round(((float(b[0]) / 1000.0 * 384.0) - pad_x) / nw * 1000.0))
        y1 = int(round(((float(b[1]) / 1000.0 * 384.0) - pad_y) / nh * 1000.0))
        x2 = int(round(((float(b[2]) / 1000.0 * 384.0) - pad_x) / nw * 1000.0))
        y2 = int(round(((float(b[3]) / 1000.0 * 384.0) - pad_y) / nh * 1000.0))
        x1, x2 = max(0, min(1000, x1)), max(0, min(1000, x2))
        y1, y2 = max(0, min(1000, y1)), max(0, min(1000, y2))
        if x2 > x1 + 30 and y2 > y1 + 60:
            return [x1, y1, x2, y2]
    except Exception:
        pass
    return None


def parse_qwen_compact(text: str, lb_meta: tuple) -> dict:
    raw = extract_json_from_text(text)
    if raw is None:
        return {"parse_error": True, "raw": text[:90]}
    o_val = raw.get("o", raw.get("ok", 0))
    v_code = str(raw.get("v", "x"))[:1].lower()
    p_code = str(raw.get("p", "s"))[:1].lower()
    k_code = str(raw.get("k", "a"))[:1].lower()
    _, px, py, nw, nh = lb_meta
    pbox = unletterbox_box_1000(raw.get("b", raw.get("pbox")), px, py, nw, nh)
    return {
        "is_valid_nba_uniform": bool(int(o_val)) if isinstance(o_val, (int, str)) and str(o_val).isdigit() else bool(o_val),
        "body_visibility": VIS_MAP.get(v_code, "partial_unusable"),
        "pose": POSE_MAP.get(p_code, "standing_upright"),
        "shorts_visibility": "clear_both_edges" if bool(o_val) else "unusable",
        "target_person_box_1000": pbox,
        "hem_vs_knee": HVK_MAP.get(k_code, "above_knee"),
    }


def run_batched_qwen(conn: sqlite3.Connection, candidates: list[dict], max_per_ps: int = 1, max_approved_per_ps: int = 3) -> list[tuple[dict, dict]]:
    """Stage 3: Batched Qwen4-35B-A3B-8bit (bs=16, 384x384 letterbox, ~2.5-3.0 img/s)."""
    q_cache = {k: json.loads(v) for k, v in conn.execute("SELECT item_key, qwen_json FROM qwen_cache").fetchall()}
    cv_tried = {r[0] for r in conn.execute("SELECT item_key FROM cv3d_cache").fetchall()}
    have_ps = defaultdict(int)
    for s, bid in conn.execute("SELECT season, bref_id FROM verified_obs").fetchall():
        have_ps[(s, bid)] += 1

    # Group candidates by (season, bref_id) so we only run Qwen4 on player-seasons still needing photos!
    by_ps = defaultdict(list)
    for it in candidates:
        ps = (it["season"], it["bref_id"])
        if have_ps[ps] >= max_per_ps:
            continue
        k = ikey(it)
        if k in cv_tried:
            continue
        by_ps[ps].append(it)

    approved_pairs = []  # (item, qwen_dict)
    to_eval = []
    app_per_ps = defaultdict(int)

    for ps, clist in by_ps.items():
        # First collect any already-cached Qwen4 approvals for this player-season
        rem = []
        for it in clist:
            k = ikey(it)
            if k in q_cache:
                q = q_cache[k]
                if (
                    q.get("is_valid_nba_uniform")
                    and q.get("shorts_visibility") != "unusable"
                    and q.get("body_visibility") in ("full_body", "head_to_ankle", "head_to_knee")
                    and q.get("pose") != "seated_unusable"
                ):
                    if app_per_ps[ps] < max_approved_per_ps:
                        approved_pairs.append((it, q))
                        app_per_ps[ps] += 1
            else:
                rem.append(it)
        # Queue up to (max_approved_per_ps * 2) fresh items for this player-season
        need_q = max(0, max_approved_per_ps - app_per_ps[ps])
        if need_q > 0 and rem:
            to_eval.extend(rem[: need_q * 2 + 1])

    print(f"[Stage 3: Batched Qwen4-35B-A3B] Cached approvals={len(approved_pairs):,}, fresh VLM calls queued={len(to_eval):,} across {len(by_ps):,} uncovered player-seasons", flush=True)
    if not to_eval:
        return approved_pairs

    from mlx_vlm import batch_generate, load as vlm_load
    from mlx_vlm.prompt_utils import apply_chat_template

    t0 = time.time()
    model, proc = vlm_load(QWEN_MODEL_PATH)
    print(f"  Loaded Qwen4 in {time.time()-t0:.2f}s...", flush=True)

    tmp_dir = DATA_DIR / "_tmp_v3_lb"
    tmp_dir.mkdir(exist_ok=True)
    bs = 16
    t1 = time.time()
    eval_done = 0
    fresh_ok = 0

    for i in range(0, len(to_eval), bs):
        # Skip items whose (season, bref_id) ALREADY got enough approvals in an earlier batch!
        batch_items = [it for it in to_eval[i : i + bs] if app_per_ps[(it["season"], it["bref_id"])] < max_approved_per_ps]
        if not batch_items:
            continue
        img_paths, prompts, lb_metas, valid_items = [], [], [], []
        for idx_b, it in enumerate(batch_items):
            p_out = tmp_dir / f"b_{idx_b}.jpg"
            try:
                lbm = make_letterbox_384(it["local_path"], p_out)
            except Exception:
                continue
            team_hint = f" ({it['team']})" if it.get("team") else ""
            ptxt = (
                f"NBA photo of {it['player_name']}{team_hint} ({it['season']}).\n"
                f'Reply raw JSON only (no markdown): {{"o":1|0,"v":"f|a|k|x","p":"s|w|c|j|x","b":[x1,y1,x2,y2],"k":"h|m|a|t|b"}}\n'
                f"o=1 ONLY if wearing NBA jersey+shorts in real court photo with unoccluded shorts & legs (0 for suits, untucked warmups, FIBA/college, billboards, headshots, cropped thighs, ball blocking shorts). "
                f"v:f=full_body,a=head_to_ankle,k=head_to_knee,x=partial. p:s=stand,w=walk/jog,c=crouch/dribble,j=jump/shoot,x=seated. "
                f"b=target player 0-1000 box. k:h=high_thigh,m=mid_thigh,a=above_knee,t=at_knee,b=below_knee."
            )
            prompts.append(apply_chat_template(proc, model.config, ptxt, num_images=1, enable_thinking=False))
            img_paths.append(str(p_out))
            lb_metas.append(lbm)
            valid_items.append(it)

        if not valid_items:
            continue
        try:
            resp = batch_generate(model, proc, images=img_paths, prompts=prompts, max_tokens=56)
            texts = resp.texts
        except Exception as e:
            print(f"  [Batch error] {e}", flush=True)
            continue

        rows_buf = []
        for it, txt, lbm in zip(valid_items, texts, lb_metas):
            q = parse_qwen_compact(txt, lbm)
            k = ikey(it)
            rows_buf.append((k, json.dumps(q)))
            if (
                q.get("is_valid_nba_uniform")
                and q.get("shorts_visibility") != "unusable"
                and q.get("body_visibility") in ("full_body", "head_to_ankle", "head_to_knee")
                and q.get("pose") != "seated_unusable"
            ):
                ps = (it["season"], it["bref_id"])
                approved_pairs.append((it, q))
                app_per_ps[ps] += 1
                fresh_ok += 1

        conn.executemany("INSERT OR REPLACE INTO qwen_cache(item_key, qwen_json) VALUES (?,?)", rows_buf)
        conn.commit()
        eval_done += len(valid_items)
        if eval_done % 160 < bs or i + bs >= len(to_eval):
            dt = max(0.1, time.time() - t1)
            print(f"  Qwen4 Batch [{eval_done:,}/{len(to_eval):,}] approved={fresh_ok:,} ({100*fresh_ok/max(1,eval_done):.1f}%) | {eval_done/dt:.2f} img/s", flush=True)

    # Clean tmp dir & free GPU RAM
    for f in tmp_dir.glob("*.jpg"):
        f.unlink(missing_ok=True)
    del model, proc
    return approved_pairs


def measure_with_sam3fast(sam: SAM3Fast, it: dict, q: dict, crop_box: tuple[int, int, int, int], pose_out: dict) -> dict:
    img = Image.open(it["local_path"]).convert("RGB")
    W, H = img.size
    cx0, cy0, cx1, cy1 = crop_box
    crop = img.crop(crop_box)
    cw, ch = crop.size

    pbox = q.get("target_person_box_1000")
    q_pbox_crop = None
    if pbox and len(pbox) == 4:
        q_pbox_crop = [pbox[0] / 1000 * W - cx0, pbox[1] / 1000 * H - cy0, pbox[2] / 1000 * W - cx0, pbox[3] / 1000 * H - cy0]

    # Encode crop ONCE and decode BOTH "person" and "basketball shorts"/"shorts"!
    enc = sam.encode_image(crop)

    person_mask = None
    person_score = 0.0
    try:
        p_boxes, p_scores, p_masks = sam.decode_prompt(enc, "person", score_threshold=0.25, return_masks=True)
        if len(p_boxes) > 0:
            best_i, best_val = 0, -1.0
            for i, b in enumerate(p_boxes):
                sc = float(p_scores[i])
                val = (0.7 * box_iou(b.tolist(), q_pbox_crop) + 0.3 * sc) if q_pbox_crop else sc
                if val > best_val:
                    best_val, best_i = val, i
            if best_val > 0.2:
                person_mask = p_masks[best_i]
                person_score = float(p_scores[best_i])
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
            s_boxes, s_scores, s_masks = sam.decode_prompt(enc, sprompt, score_threshold=0.28, return_masks=True)
            if len(s_boxes) > 0:
                best_i, best_rank = -1, -1.0
                for i, b in enumerate(s_boxes):
                    sc = float(s_scores[i])
                    m = s_masks[i]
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
                    shorts_mask = s_masks[best_i]
                    shorts_score = float(s_scores[best_i])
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
            height_in=it["height_in"],
            start_year=it["start_year"],
        )

    return {
        "sam_person_score": round(person_score, 3),
        "sam_shorts_score": round(shorts_score, 3),
        "vision_joints_count": len(best_joints_2d),
        "has_3d_pose": bool(meas and meas.get("has_3d_pose")),
        "measurement": meas,
    }


def dump_v3_json(conn: sqlite3.Connection):
    by_s = defaultdict(list)
    for s, rjson in conn.execute("SELECT season, record_json FROM verified_obs ORDER BY season, bref_id").fetchall():
        by_s[s].append(json.loads(rjson))
    RESULTS_V3_PATH.write_text(json.dumps(dict(sorted(by_s.items())), indent=2))
    tot = sum(len(v) for v in by_s.values())
    uniq_ps = len({(s, r.get("bref_id") or r["player_name"]) for s, recs in by_s.items() for r in recs})
    uniq_p = len({r.get("bref_id") or r["player_name"] for recs in by_s.values() for r in recs})
    print(f"[Saved {RESULTS_V3_PATH}] {tot:,} total obs | {uniq_ps:,} unique player-seasons | {uniq_p:,} unique players across {len(by_s)} seasons", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", required=True, help="Path to wave candidate queue JSON")
    parser.add_argument("--max-per-ps", type=int, default=1, help="Target verified photos per (player, season)")
    parser.add_argument("--skip-siglip", action="store_true")
    parser.add_argument("--skip-sam-prescreen", action="store_true")
    parser.add_argument("--siglip-thr", type=float, default=0.0)
    args = parser.parse_args()
    try:
        import transformers
        transformers.logging.set_verbosity_error()
    except Exception:
        pass

    t_start = time.time()
    conn = init_db()
    seed_from_v2(conn)

    raw_items = json.loads(Path(args.queue).read_text())
    used_lps = {r[0] for r in conn.execute("SELECT local_path FROM verified_obs").fetchall()}
    have_ps = defaultdict(int)
    for s, bid in conn.execute("SELECT season, bref_id FROM verified_obs").fetchall():
        have_ps[(s, bid)] += 1

    # Filter to existing files belonging to player-seasons still needing photos
    items = [
        it for it in raw_items
        if it.get("local_path")
        and it["local_path"] not in used_lps
        and have_ps[(it["season"], it["bref_id"])] < args.max_per_ps
        and Path(it["local_path"]).exists()
    ]
    print(f"[v3 Massive Pipeline] Queue={args.queue} -> {len(items):,} fresh candidates for uncovered player-seasons (max_per_ps={args.max_per_ps})", flush=True)
    if not items:
        dump_v3_json(conn)
        return

    # Stage 0: SigLIP2
    if not args.skip_siglip:
        run_siglip_stage(conn, items, threshold=args.siglip_thr)
        sig_ok = {r[0] for r in conn.execute("SELECT path_key FROM siglip_cache WHERE ok=1").fetchall()}
        items = [it for it in items if pkey(it["local_path"]) in sig_ok]
        print(f"  After Stage 0 (SigLIP2): {len(items):,} survivors", flush=True)

    # Stage 1: 16-Worker ANE Pose3D
    run_pose_prefilter(conn, items)
    pose_ok = {r[0] for r in conn.execute("SELECT path_key FROM pose_cache WHERE pose_ok=1").fetchall()}
    items = [it for it in items if pkey(it["local_path"]) in pose_ok]
    print(f"  After Stage 1 (Pose3D): {len(items):,} survivors", flush=True)

    # Stage 2: SAM3Fast Box-Only Shorts Pre-Screen (optional; skipping saves ~30% time when SigLIP+Pose already filtered!)
    if not args.skip_sam_prescreen:
        sam = SAM3Fast(SAM3_MODEL_PATH, score_threshold=0.25)
        run_sam_prescreen(conn, sam, items)
        sam_ok = {r[0] for r in conn.execute("SELECT path_key FROM sam_pre_cache WHERE has_shorts=1").fetchall()}
        items = [it for it in items if pkey(it["local_path"]) in sam_ok]
        print(f"  After Stage 2 (SAM3 Shorts Pre-Screen): {len(items):,} survivors", flush=True)
        del sam

    # Stage 3: Batched Qwen4-35B-A3B (bs=16)
    approved = run_batched_qwen(conn, items, max_per_ps=args.max_per_ps)
    if not approved:
        dump_v3_json(conn)
        return

    # Stage 4: 16-Worker Batched ANE Pose3D on ALL Qwen4-approved target crops
    crop_inputs = []
    crops_meta = []
    for it, q in approved:
        try:
            im = Image.open(it["local_path"])
            cb = compute_crop_box(im.width, im.height, q.get("target_person_box_1000"))
        except Exception:
            continue
        k = ikey(it)
        crop_inputs.append({"id": k, "path": it["local_path"], "crop": list(cb)})
        crops_meta.append((it, q, cb, k))

    t4 = time.time()
    print(f"[Stage 4: 16-Worker ANE Pose3D on {len(crop_inputs):,} Target Crops]...", flush=True)
    crop_poses = {}
    for i in range(0, len(crop_inputs), 2000):
        crop_poses.update(run_pose3d_batch(crop_inputs[i : i + 2000], workers=16))
    print(f"  Stage 4 done in {time.time()-t4:.1f}s!", flush=True)

    # Stage 5: SAM3Fast Dual-Prompt Segmentation + Strict 3D Measurement
    t5 = time.time()
    print(f"[Stage 5: SAM3Fast Dual-Prompt + 3D Pose Measurement on {len(crops_meta):,} Crops]...", flush=True)
    sam = SAM3Fast(SAM3_MODEL_PATH, score_threshold=0.25)

    # Track existing dhashes per (season, bref_id)
    seen_dh_ps = defaultdict(list)
    for s, bid, dh in conn.execute("SELECT season, bref_id, dhash FROM verified_obs").fetchall():
        if dh:
            try:
                seen_dh_ps[(s, bid)].append(int(dh, 16))
            except Exception:
                pass

    added = 0
    cv_buf = []
    ver_buf = []
    for idx, (it, q, cb, k) in enumerate(crops_meta, 1):
        ps = (it["season"], it["bref_id"])
        if have_ps[ps] >= args.max_per_ps:
            continue
        dh = it.get("dhash", "")
        if dh:
            try:
                dv = int(dh, 16)
                if any(bin(dv ^ pv).count("1") <= 6 for pv in seen_dh_ps[ps]):
                    continue
            except Exception:
                pass

        cv_res = measure_with_sam3fast(sam, it, q, cb, crop_poses.get(k))
        meas = cv_res.get("measurement")
        passed = 1 if (meas and meas.get("qa_passed")) else 0
        cv_buf.append((k, passed, json.dumps({"sam_shorts": cv_res["sam_shorts_score"], "passed": passed})))

        if passed:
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
            ver_buf.append((k, it["season"], it["bref_id"], it["player_name"], it["local_path"], dh, json.dumps(rec)))
            have_ps[ps] += 1
            if dh:
                try:
                    seen_dh_ps[ps].append(int(dh, 16))
                except Exception:
                    pass
            added += 1

        if idx % 100 == 0 or idx == len(crops_meta):
            conn.executemany("INSERT OR REPLACE INTO cv3d_cache(item_key, passed, result_json) VALUES (?,?,?)", cv_buf)
            if ver_buf:
                conn.executemany(
                    "INSERT OR IGNORE INTO verified_obs(obs_key, season, bref_id, player_name, local_path, dhash, record_json) VALUES (?,?,?,?,?,?,?)",
                    ver_buf,
                )
            conn.commit()
            cv_buf.clear()
            ver_buf.clear()
            dt = max(0.1, time.time() - t5)
            print(f"  Stage 5 [{idx:,}/{len(crops_meta):,}] added=+{added:,} | {idx/dt:.2f} img/s", flush=True)

    dump_v3_json(conn)
    print(f"WAVE COMPLETE in {(time.time()-t_start)/60:.1f} min! Added +{added:,} verified observations.", flush=True)


if __name__ == "__main__":
    main()
