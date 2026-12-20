"""
Full-League NBA Sock Height CV Pipeline (3,699 verified observations across 81 seasons).
Resumable ACID-checkpointed stages stored in data/v3_cache.sqlite:
  Stage 1 (`--stage pose`): 16-worker ANE bin/pose3d on all 3,699 player crops (~40s)
  Stage 2 (`--stage qwen`): Batched Qwen4-35B-A3B-8bit (enable_thinking=False via ar hook, bs=16, ~3 img/s)
  Stage 3 (`--stage sam`):  SAM3Fast ("sock" + "shoe", ~3 img/s) + Voronoi 3D tibia measurement
  Or `--stage all` to run all 3 stages sequentially.
"""
import argparse
import concurrent.futures
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from PIL import Image

sys.path.insert(0, "scripts")
from measure_shorts_3d import extract_3d_kinematics
from measure_socks_3d import get_lower_crop_box, measure_socks_pose_aware

DB_PATH = "data/v3_cache.sqlite"
QWEN_PATH = "/Users/toddsherman/Local Models/Qwen4-35B-A3B-8bit"
SAM3_PATH = "/Users/toddsherman/Local Models/SAM3.1-Multiplex-BF16-MLX"

VIS_MAP = {"c": "clear_cuff", "n": "no_show_bare_shin", "t": "blended_with_tights", "x": "occluded_or_cropped"}
STYLE_MAP = {"n": "no_show_ankle", "q": "low_quarter", "m": "mid_calf_crew", "h": "high_calf", "k": "knee_high_tube", "u": "unknown"}

SOCK_PROMPT = (
    "Inspect the main NBA player's lower legs, socks & shoes.\n"
    'Reply raw compact JSON only: {"v":"c|n|t|x","s":"n|q|m|h|k|u","t":0|1,"th":0|1,"cs":0|1,"st":0|1}\n'
    "v: c=clear sock cuff above shoe, n=bare shin to shoe collar (no-show sock), "
    "t=same-color tights/sleeve hide sock cuff, x=ankles cropped or occluded.\n"
    "s: n=no_show/ankle, q=low_quarter, m=mid_calf_crew, h=high_calf, k=knee_high_tube, u=unknown.\n"
    "t=1 if long compression tights. th=1 ONLY if tights match sock color & hide sock cuff (white sock over black tights -> th=0,v=c). "
    "cs=1 if wearing tall calf/shin compression sleeve (NOT a sock). st=1 if striped socks."
)


def init_tables(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sock_pose3d_cache (
            obs_key TEXT PRIMARY KEY,
            pose_json TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sock_qwen_cache (
            obs_key TEXT PRIMARY KEY,
            qwen_json TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sock_measurements (
            obs_key TEXT PRIMARY KEY,
            season TEXT,
            player_name TEXT,
            passed INTEGER,
            result_json TEXT
        )
    """)
    conn.commit()


def load_verified_rows(conn: sqlite3.Connection):
    rows = conn.execute(
        "SELECT obs_key, season, bref_id, player_name, local_path, record_json FROM verified_obs ORDER BY season, obs_key"
    ).fetchall()
    out = []
    for okey, season, bid, pname, lp, rj in rows:
        if lp and os.path.exists(lp):
            out.append((okey, season, bid, pname, lp, json.loads(rj)))
    return out


def parse_qwen_sock(text: str) -> dict:
    s_i, e_i = text.find("{"), text.rfind("}")
    raw = None
    if s_i != -1 and e_i != -1 and e_i > s_i:
        try:
            raw = json.loads(text[s_i : e_i + 1])
        except Exception:
            raw = None
    if not raw:
        return {"parse_error": True, "raw": text[:90], "sock_visibility": "clear_cuff", "sock_style": "unknown"}
    def b(k):
        val = raw.get(k, 0)
        return bool(int(val)) if str(val).isdigit() else bool(val)
    return {
        "sock_visibility": VIS_MAP.get(str(raw.get("v", "x"))[:1].lower(), "occluded_or_cropped"),
        "sock_style": STYLE_MAP.get(str(raw.get("s", "u"))[:1].lower(), "unknown"),
        "wearing_tights": b("t"),
        "tights_hide_cuff": b("th"),
        "wearing_calf_sleeve": b("cs"),
        "has_stripes": b("st"),
    }


def _pose_worker(shard_items: list[dict], td: str, sid: int) -> dict[str, dict]:
    inp = os.path.join(td, f"p_in_{sid}.json")
    outp = os.path.join(td, f"p_out_{sid}.json")
    with open(inp, "w") as f:
        json.dump(shard_items, f)
    subprocess.run(["./bin/pose3d", inp, outp], check=True)
    with open(outp) as f:
        return {x["id"]: x for x in json.load(f)}


def stage_pose(conn: sqlite3.Connection, rows: list):
    done_keys = {r[0] for r in conn.execute("SELECT obs_key FROM sock_pose3d_cache").fetchall()}
    todo = [r for r in rows if r[0] not in done_keys]
    if not todo:
        print(f"[Stage 1: Pose3D] All {len(rows):,} crops already cached!", flush=True)
        return

    t0 = time.time()
    print(f"[Stage 1: 16-Worker ANE Pose3D] Processing {len(todo):,} player crops...", flush=True)
    with tempfile.TemporaryDirectory(prefix="sock_p3d_") as td:
        # Save player crops in parallel threads so bin/pose3d reads exact target-player boxes
        def prep_crop(item):
            okey, _, _, _, lp, rec = item
            try:
                with Image.open(lp) as im:
                    im = im.convert("RGB")
                    W, H = im.size
                    _, pbox = get_lower_crop_box(rec, W, H)
                    out_jpg = os.path.join(td, f"{okey}.jpg")
                    im.crop(pbox).save(out_jpg, quality=90)
                return {"id": okey, "path": out_jpg}
            except Exception:
                return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            pose_items = [x for x in ex.map(prep_crop, todo) if x is not None]

        print(f"  Cropped {len(pose_items):,} images in {time.time()-t0:.1f}s; running 16 ANE pose3d workers...", flush=True)
        workers = 16
        shards = [pose_items[i::workers] for i in range(workers)]
        all_pose = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_pose_worker, sh, td, idx) for idx, sh in enumerate(shards) if sh]
            for fut in concurrent.futures.as_completed(futs):
                all_pose.update(fut.result())

    # Store compact kinematics + pose3d/poses2d
    buf = []
    n_3d = 0
    for okey, _, _, _, _, rec in todo:
        pd = all_pose.get(okey) or {}
        if pd.get("pose3d"):
            n_3d += 1
        # Keep pose3d + first 2 poses2d + dims (compact!)
        compact = {
            "width": pd.get("width"),
            "height": pd.get("height"),
            "pose3d": pd.get("pose3d"),
            "poses2d": (pd.get("poses2d") or [])[:2],
        }
        buf.append((okey, json.dumps(compact)))
    conn.executemany("INSERT OR REPLACE INTO sock_pose3d_cache(obs_key, pose_json) VALUES (?,?)", buf)
    conn.commit()
    print(f"[Stage 1: Pose3D] Done! {len(buf):,} crops in {time.time()-t0:.1f}s ({len(buf)/max(0.1,time.time()-t0):.1f} img/s) | 3D pose locked: {n_3d:,} ({100*n_3d/max(1,len(buf)):.1f}%)", flush=True)


def stage_qwen(conn: sqlite3.Connection, rows: list):
    done_keys = {r[0] for r in conn.execute("SELECT obs_key FROM sock_qwen_cache").fetchall()}
    # Only audit photos where body_visibility != head_to_knee (or has knee+ankle joints!)
    todo = []
    skipped_knee_only = 0
    for r in rows:
        okey, season, bid, pname, lp, rec = r
        if okey in done_keys:
            continue
        bv = rec.get("qwen_verdict", {}).get("body_visibility", "")
        j1000 = rec.get("measurement", {}).get("overlay", {}).get("joints_1000") or {}
        has_shin_j = ("left_knee" in j1000 and "left_ankle" in j1000) or ("right_knee" in j1000 and "right_ankle" in j1000)
        if bv == "head_to_knee" and not has_shin_j:
            skipped_knee_only += 1
            conn.execute(
                "INSERT OR REPLACE INTO sock_qwen_cache(obs_key, qwen_json) VALUES (?,?)",
                (okey, json.dumps({"sock_visibility": "occluded_or_cropped", "sock_style": "unknown", "skipped_head_to_knee": True})),
            )
            continue
        todo.append(r)
    if skipped_knee_only:
        conn.commit()
    if not todo:
        print(f"[Stage 2: Qwen4] All {len(rows):,} records already audited!", flush=True)
        return

    t0 = time.time()
    print(f"[Stage 2: Batched Qwen4-35B-A3B-8bit] Auditing {len(todo):,} lower-body crops (skipped {skipped_knee_only} knee-only)...", flush=True)
    import transformers
    transformers.logging.set_verbosity_error()
    from mlx_vlm import load as vlm_load, batch_generate
    from mlx_vlm.generate import ar
    import mlx.core as mx

    # Hook ar.apply_chat_template to pass enable_thinking=False natively (100% JSON parse!)
    _orig_act = ar.apply_chat_template
    ar.apply_chat_template = lambda *a, **kw: _orig_act(*a, enable_thinking=False, **kw)

    model, proc = vlm_load(QWEN_PATH)
    print(f"  Loaded Qwen4 in {time.time()-t0:.1f}s", flush=True)

    bs = 16
    t1 = time.time()
    parse_ok = 0
    vis_counts = Counter()
    with tempfile.TemporaryDirectory(prefix="sock_qwen_lb_") as td:
        for i in range(0, len(todo), bs):
            chunk = todo[i : i + bs]
            img_paths, valid_chunk = [], []
            for bi, item in enumerate(chunk):
                okey, _, _, _, lp, rec = item
                try:
                    with Image.open(lp) as im:
                        im = im.convert("RGB")
                        W, H = im.size
                        lbox, _ = get_lower_crop_box(rec, W, H)
                        low = im.crop(lbox)
                        sc = 384.0 / max(low.size)
                        nw, nh = max(1, int(round(low.size[0] * sc))), max(1, int(round(low.size[1] * sc)))
                        lb = Image.new("RGB", (384, 384), (0, 0, 0))
                        lb.paste(low.resize((nw, nh), Image.Resampling.BILINEAR), ((384 - nw) // 2, (384 - nh) // 2))
                        p_out = os.path.join(td, f"b_{bi}.jpg")
                        lb.save(p_out, quality=85)
                        img_paths.append(p_out)
                        valid_chunk.append(item)
                except Exception:
                    continue
            if not valid_chunk:
                continue
            prompts = [SOCK_PROMPT] * len(valid_chunk)
            out = batch_generate(model, proc, images=img_paths, prompts=prompts, max_tokens=48)
            buf = []
            for item, txt in zip(valid_chunk, out.texts):
                parsed = parse_qwen_sock(txt)
                if not parsed.get("parse_error"):
                    parse_ok += 1
                vis_counts[parsed.get("sock_visibility", "?")] += 1
                buf.append((item[0], json.dumps(parsed)))
            conn.executemany("INSERT OR REPLACE INTO sock_qwen_cache(obs_key, qwen_json) VALUES (?,?)", buf)
            conn.commit()
            done = min(len(todo), i + bs)
            if done % 160 == 0 or done == len(todo):
                dt = max(0.1, time.time() - t1)
                print(
                    f"  Qwen4 [{done:,}/{len(todo):,}] {done/dt:.2f} img/s | parse={100*parse_ok/done:.1f}% | vis={dict(vis_counts)}",
                    flush=True,
                )

    del model, proc
    mx.clear_cache()
    ar.apply_chat_template = _orig_act
    print(f"[Stage 2: Qwen4] Complete in {time.time()-t1:.1f}s!", flush=True)


def stage_sam(conn: sqlite3.Connection, rows: list):
    done_keys = {r[0] for r in conn.execute("SELECT obs_key FROM sock_measurements").fetchall()}
    qwen_map = {k: json.loads(v) for k, v in conn.execute("SELECT obs_key, qwen_json FROM sock_qwen_cache").fetchall()}
    pose_map = {k: json.loads(v) for k, v in conn.execute("SELECT obs_key, pose_json FROM sock_pose3d_cache").fetchall()}

    todo = [r for r in rows if r[0] not in done_keys]
    if not todo:
        print(f"[Stage 3: SAM3Fast] All {len(rows):,} records already measured!", flush=True)
        return

    # Fast-skip rows Qwen4 already marked occluded_or_cropped before loading SAM3
    sam_todo = []
    fast_rej = []
    for r in todo:
        okey, season, bid, pname, lp, rec = r
        qs = qwen_map.get(okey) or {}
        if qs.get("sock_visibility") == "occluded_or_cropped":
            fast_rej.append((okey, season, pname, 0, json.dumps({"rejected": "vlm_cropped_or_occluded", "qwen_sock": qs})))
        else:
            sam_todo.append(r)
    if fast_rej:
        conn.executemany("INSERT OR REPLACE INTO sock_measurements(obs_key, season, player_name, passed, result_json) VALUES (?,?,?,?,?)", fast_rej)
        conn.commit()

    t0 = time.time()
    print(f"[Stage 3: SAM3Fast Sock+Shoe] Measuring {len(sam_todo):,} lower-body crops (fast-rejected {len(fast_rej)} cropped/occluded)...", flush=True)
    from sam3_fast import SAM3Fast
    import mlx.core as mx

    sam = SAM3Fast(SAM3_PATH, score_threshold=0.25)
    print(f"  Loaded SAM3Fast in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    n_pass = 0
    rej_reasons = Counter()
    buf = []

    for idx, (okey, season, bid, pname, lp, rec) in enumerate(sam_todo, 1):
        qs = qwen_map.get(okey) or {}
        pd = pose_map.get(okey) or {}
        try:
            with Image.open(lp) as im:
                im = im.convert("RGB")
                W, H = im.size
                lbox, pbox = get_lower_crop_box(rec, W, H)
                im_low = im.crop(lbox)
        except Exception as e:
            buf.append((okey, season, pname, 0, json.dumps({"rejected": f"io_error:{e}"})))
            continue

        lx0, ly0, lx1, ly1 = lbox
        px0, py0, px1, py1 = pbox
        pw, ph = px1 - px0, py1 - py0

        # Extract 3D tibia pitch & projected joints from bin/pose3d
        ov = rec["measurement"]["overlay"]
        sbox1000 = ov.get("shorts_box_1000", [250, 350, 750, 600])
        sbox_p = (
            sbox1000[0] * W / 1000.0 - px0,
            sbox1000[1] * H / 1000.0 - py0,
            sbox1000[2] * W / 1000.0 - px0,
            sbox1000[3] * H / 1000.0 - py0,
        )
        kin3d = extract_3d_kinematics(pd.get("pose3d"), sbox_p, pw, ph)

        j1000 = ov.get("joints_1000") or {}
        # Fill knee/ankle from stored verified joints first, falling back to kin3d or fresh 2D pose
        poses2d = pd.get("poses2d") or []
        p2_best = poses2d[0] if poses2d else {}

        def get_pt(name):
            if name in j1000:
                return (j1000[name][0] * W / 1000.0 - lx0, j1000[name][1] * H / 1000.0 - ly0)
            if kin3d and name in kin3d["joints_crop"]:
                jc = kin3d["joints_crop"][name]
                return (jc[0] + px0 - lx0, jc[1] + py0 - ly0)
            if name in p2_best and p2_best[name].get("conf", 0) >= 0.25:
                # poses2d normalized to player crop (pw, ph)
                return (p2_best[name]["u2"] * pw + px0 - lx0, p2_best[name]["v2"] * ph + py0 - ly0)
            return None

        leg_joints, tibia_pitches = {}, {}
        for side in ("left", "right"):
            kpt, apt = get_pt(f"{side}_knee"), get_pt(f"{side}_ankle")
            if kpt and apt:
                leg_joints[side] = (kpt, apt)
                tibia_pitches[side] = kin3d[f"{side}_tibia_pitch_deg"] if kin3d else None

        if not leg_joints:
            rej_reasons["no_leg_joints"] += 1
            buf.append((okey, season, pname, 0, json.dumps({"rejected": "no_leg_joints", "qwen_sock": qs})))
            continue

        # Run SAM3Fast ONCE per lower-body crop -> decode "sock" and "shoe"
        enc = sam.encode_image(im_low)
        _, sock_sc, sock_m = sam.decode_prompt(enc, "sock", score_threshold=0.25, return_masks=True)
        _, shoe_sc, shoe_m = sam.decode_prompt(enc, "shoe", score_threshold=0.25, return_masks=True)

        res = measure_socks_pose_aware(
            sock_m, sock_sc, shoe_m, shoe_sc,
            leg_joints, tibia_pitches,
            rec["measurement"]["px_per_inch"], rec["height_in"], rec["start_year"],
            qs, lbox, W, H,
            rec.get("qwen_verdict", {}).get("pose", "standing_upright"),
            kin3d is not None,
        )
        if res and res.get("qa_passed"):
            n_pass += 1
            res["qwen_sock"] = qs
            buf.append((okey, season, pname, 1, json.dumps(res)))
        else:
            r_str = res.get("rejected", "unknown") if res else "none"
            rej_reasons[r_str] += 1
            buf.append((okey, season, pname, 0, json.dumps({"rejected": r_str, "qwen_sock": qs})))

        if len(buf) >= 100 or idx == len(sam_todo):
            conn.executemany(
                "INSERT OR REPLACE INTO sock_measurements(obs_key, season, player_name, passed, result_json) VALUES (?,?,?,?,?)",
                buf,
            )
            conn.commit()
            buf.clear()
            if idx % 200 == 0 or idx == len(sam_todo):
                dt = max(0.1, time.time() - t1)
                print(
                    f"  SAM3Fast [{idx:,}/{len(sam_todo):,}] {idx/dt:.2f} img/s | passed={n_pass:,} ({100*n_pass/idx:.1f}%) | top_rej={rej_reasons.most_common(4)}",
                    flush=True,
                )
                mx.clear_cache()

    print(f"[Stage 3: SAM3Fast] Complete in {time.time()-t1:.1f}s! Passed={n_pass:,}/{len(sam_todo):,}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pose", "qwen", "sam", "all"], default="all")
    args = ap.parse_args()

    conn = sqlite3.connect(DB_PATH)
    init_tables(conn)
    rows = load_verified_rows(conn)
    print(f"Loaded {len(rows):,} verified observations from {DB_PATH}", flush=True)

    if args.stage in ("pose", "all"):
        stage_pose(conn, rows)
    if args.stage in ("qwen", "all"):
        stage_qwen(conn, rows)
    if args.stage in ("sam", "all"):
        stage_sam(conn, rows)

    tot_pass = conn.execute("SELECT COUNT(*) FROM sock_measurements WHERE passed=1").fetchone()[0]
    tot_seasons = conn.execute("SELECT COUNT(DISTINCT season) FROM sock_measurements WHERE passed=1").fetchone()[0]
    print(f"SUMMARY: {tot_pass:,} verified sock measurements across {tot_seasons}/81 NBA seasons!", flush=True)


if __name__ == "__main__":
    main()
