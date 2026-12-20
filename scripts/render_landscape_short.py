"""
Native 16:9 Landscape Short Renderer (1920x1080 @ 60 FPS):
"81 Years of NBA Shorts vs. Socks" — companion widescreen edit using the EXACT same
64.61s cloned-voice narration + 75-flip accelerating SFX soundtrack
(exports/_short_soundtrack.wav + exports/_short_audio_manifest.json + exports/_montage_v5.json).

Native side-by-side 16:9 visual-first layout (zero commentary text):
  - Act 1 (0:00–10.10s): Zero-text widescreen accelerating 75-player CC/PD CV flip
    (328ms -> 38ms/cut), sample-locked to the accelerating card-flick SFX.
  - Act 2 (10.10–24.85s): Left 2x3 compact 6-Lab AI spotlight lighting up in Parakeet sync +
    Right giant live CV photo scan side-by-side with synced 6'6" animated silhouette.
  - Act 3 (24.85–45.09s): Left giant animated 6'6" silhouette + live shorts/socks cards +
    Right massive widescreen 81-season dual-axis scatter & trend scrub (1946–2026).
  - Act 4 (45.09–52.92s): Left giant r = -0.93 / r = -0.90 KPI rail + Right massive
    widescreen 1965–2026 inverse mirror scatter & trend chart (zero commentary box).
  - Act 5 (52.92–60.24s): Full-width widescreen ~22" stacked decade bar chart with
    21.7" AVG · ±1.1" SD header badge (zero commentary text).
  - Act 6 (60.24–64.61s): Three wide side-by-side era silhouette cards (1978–79, 2004–05,
    2026–27) with full brackets + todd.sh/shortsandsocks footer (zero commentary text).

Output: exports/nba_shorts_vs_socks_landscape_short.mp4
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_story_video as rsv
import render_vertical_short as rvs

W, H = 1920, 1080
FPS = 60

OUT_MP4 = Path("exports/nba_shorts_vs_socks_landscape_short.mp4")
AUDIO_MANIFEST = Path("exports/_short_audio_manifest.json")
DATASET_JSON = Path("web/public/data/nba_shorts_dataset.json")
MONTAGE_SPEC_PATH = Path("exports/_montage_v5.json")

BG_HEX = rsv.BG_HEX
CARD_BG = rsv.CARD_BG
CARD_BORDER = rsv.CARD_BORDER
AMBER = rsv.AMBER
AMBER_LT = rsv.AMBER_LT
CYAN = rsv.CYAN
CYAN_LT = rsv.CYAN_LT
WHITE = rsv.WHITE
SLATE_200 = rsv.SLATE_200
SLATE_400 = rsv.SLATE_400
SLATE_500 = rsv.SLATE_500
EMERALD = rsv.EMERALD

clamp = rsv.clamp
ease_out_cubic = rsv.ease_out_cubic
ease_in_out_cubic = rsv.ease_in_out_cubic
hash_jitter = rsv.hash_jitter
interp_season = rsv.interp_season

f_display = rvs.f_display
f_sans = rvs.f_sans
f_mono = rvs.f_mono
text_size = rvs.text_size
draw_centered_text = rvs.draw_centered_text
draw_pill = rvs.draw_pill
short_license_label = rvs.short_license_label
draw_phone_silhouette = rvs.draw_phone_silhouette
_S4_PCHIP = rvs._S4_PCHIP

_LG = {}


def make_landscape_bg() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W * 0.50) / (W * 0.65)
    dy = (yy - H * 0.35) / (H * 0.72)
    glow = np.exp(-(dx * dx + dy * dy) * 1.25)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:, :, 0] = BG_HEX[0] + 11.0 * glow
    img[:, :, 1] = BG_HEX[1] + 14.0 * glow
    img[:, :, 2] = BG_HEX[2] + 22.0 * glow
    return np.clip(img, 0, 255).astype(np.uint8)


def render_landscape_cv_card(card: dict) -> np.ndarray:
    """
    Pure zero-text 1920x1080 widescreen frame of an NBA player with:
      - Blurred dark full-bleed 16:9 ambient background fill (zero black pillarboxes)
      - Wider court-context crop centered cleanly at full height (y = 32..1048)
      - Vivid glowing Amber SAM 3.1 shorts mask + Cyan SAM 3.1 sock masks + 3D pose skeleton
      - Zero text, zero player names, zero HUD boxes
    """
    im = Image.open(card["local_path"]).convert("RGB")
    W0, H0 = im.size
    cb = card["crop_box_1000"]

    cw0 = (cb[2] - cb[0]) * W0 / 1000.0
    ch0 = (cb[3] - cb[1]) * H0 / 1000.0
    # Generous horizontal court context for 16:9 widescreen framing!
    x0 = max(0, int(cb[0] * W0 / 1000.0 - 0.55 * cw0))
    y0 = max(0, int(cb[1] * H0 / 1000.0 - 0.08 * ch0))
    x1 = min(W0, int(cb[2] * W0 / 1000.0 + 0.55 * cw0))
    y1 = min(H0, int(cb[3] * H0 / 1000.0 + 0.08 * ch0))
    crop = im.crop((x0, y0, x1, y1))
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)

    # 1. Full-bleed blurred dark backdrop covering all 1920x1080 pixels
    sc_bg = max(W / cw, H / ch)
    bg_w, bg_h = max(W, int(cw * sc_bg)), max(H, int(ch * sc_bg))
    bg_im = crop.resize((bg_w, bg_h), Image.Resampling.BILINEAR)
    bx0, by0 = (bg_w - W) // 2, (bg_h - H) // 2
    bg_im = bg_im.crop((bx0, by0, bx0 + W, by0 + H)).filter(ImageFilter.GaussianBlur(radius=28))
    bg_arr = (np.asarray(bg_im, dtype=np.float32) * 0.28).astype(np.uint8)
    canvas = Image.fromarray(bg_arr).convert("RGBA")

    # 2. Sharp foreground player filling vertical height cleanly (h = 1016px)
    stage_w, stage_h = W, 1020
    sc = min(stage_w / cw, stage_h / ch)
    nw, nh = max(1, int(cw * sc)), max(1, int(ch * sc))
    fg_im = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (W - nw) // 2
    oy = (H - nh) // 2
    # Soft feather edge blend on left/right edges when portrait crop is narrower than 1920
    if nw < W - 8:
        mask = Image.new("L", (nw, nh), 255)
        edge_w = min(44, nw // 8)
        m_arr = np.full((nh, nw), 255, dtype=np.uint8)
        ramp = np.linspace(0, 255, edge_w, dtype=np.uint8)
        m_arr[:, :edge_w] = ramp[None, :]
        m_arr[:, -edge_w:] = ramp[::-1][None, :]
        mask = Image.fromarray(m_arr, mode="L")
        canvas.paste(fg_im, (ox, oy), mask)
    else:
        canvas.paste(fg_im, (ox, oy))

    def map_pt(p1000):
        return (ox + (p1000[0] * W0 / 1000.0 - x0) * sc, oy + (p1000[1] * H0 / 1000.0 - y0) * sc)

    # 3. Vivid glowing CV overlays (SAM 3.1 masks + 3D skeleton + crisp reticle corners)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p_tl = map_pt((cb[0], cb[1]))
    p_br = map_pt((cb[2], cb[3]))
    rx0, ry0 = max(24, int(p_tl[0]) - 20), max(24, int(p_tl[1]) - 16)
    rx1, ry1 = min(W - 24, int(p_br[0]) + 20), min(H - 24, int(p_br[1]) + 16)
    clen = 44
    c_ret = (248, 250, 252, 190)
    for (cx, cy, dx, dy) in [
        (rx0, ry0, clen, clen),
        (rx1, ry0, -clen, clen),
        (rx0, ry1, clen, -clen),
        (rx1, ry1, -clen, -clen),
    ]:
        d.line([(cx, cy), (cx + dx, cy)], fill=c_ret, width=5)
        d.line([(cx, cy), (cx, cy + dy)], fill=c_ret, width=5)

    spoly = card.get("shorts_poly_1000") or []
    if len(spoly) >= 3:
        pts = [map_pt(p) for p in spoly]
        d.polygon(pts, fill=(*AMBER, 118), outline=(*AMBER_LT, 255))
        for i in range(len(pts)):
            d.line([pts[i], pts[(i + 1) % len(pts)]], fill=(*AMBER_LT, 255), width=6)

    for kpoly in (card.get("sock_polys_1000") or []):
        if len(kpoly) >= 3:
            pts = [map_pt(p) for p in kpoly]
            d.polygon(pts, fill=(*CYAN, 130), outline=(*CYAN_LT, 255))
            for i in range(len(pts)):
                d.line([pts[i], pts[(i + 1) % len(pts)]], fill=(*CYAN_LT, 255), width=6)

    jmap = card.get("joints_1000") or {}
    bones = [
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"),
        ("left_hip", "right_hip"),
        ("left_hip", "left_knee"),
        ("right_hip", "right_knee"),
        ("left_knee", "left_ankle"),
        ("right_knee", "right_ankle"),
    ]
    for a, b in bones:
        if a in jmap and b in jmap:
            d.line([map_pt(jmap[a]), map_pt(jmap[b])], fill=(248, 250, 252, 220), width=5)
    for jk, jv in jmap.items():
        px, py = map_pt(jv)
        col = AMBER_LT if ("hip" in jk or "knee" in jk) else (CYAN_LT if "ankle" in jk else WHITE)
        d.ellipse((px - 8, py - 8, px + 8, py + 8), fill=(*col, 255), outline=(10, 14, 22, 245), width=3)

    canvas = Image.alpha_composite(canvas, ov).convert("RGB")
    return np.asarray(canvas, dtype=np.uint8)


def draw_landscape_dual_chart(
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    seasons: list[dict],
    eras: list[dict],
    min_year: int,
    max_year: int,
    reveal_year: float,
    show_playhead: bool = True,
    show_dots: bool = True,
    corr_badge: str | None = None,
) -> dict:
    """Widescreen 16:9 Dual-Axis Mirror Chart with bold readable ticks, thick curves, and scatter cloud."""
    x0, y0, x1, y1 = rect
    pad_l, pad_r, pad_t, pad_b = 84, 80, 56, 62
    gx0, gx1 = x0 + pad_l, x1 - pad_r
    gy0, gy1 = y0 + pad_t, y1 - pad_b
    gw = max(1, gx1 - gx0)
    gh = max(1, gy1 - gy0)

    sh_min, sh_max = 8.0, 24.5
    sk_min, sk_max = 0.0, 17.0

    def xs(yr: float) -> float:
        return gx0 + ((yr - min_year) / max(1.0, max_year - min_year)) * gw

    def ys_sh(v: float) -> float:
        return gy1 - ((clamp(v, sh_min, sh_max) - sh_min) / (sh_max - sh_min)) * gh

    def ys_sk(v: float) -> float:
        return gy1 - ((clamp(v, sk_min, sk_max) - sk_min) / (sk_max - sk_min)) * gh

    ov = np.zeros((H, W, 4), dtype=np.uint8)

    # 1. Neutral alternating era bands
    for ei, era in enumerate(eras):
        ex1 = int(xs(max(min_year, era["start_year"])))
        ex2 = int(xs(min(max_year, era["end_year"])))
        if ex2 <= ex1:
            continue
        ov[gy0:gy1, ex1:ex2] = (255, 255, 255, int(255 * (0.036 if ei % 2 == 0 else 0.008)))
        if ei > 0 and gx0 < ex1 < gx1:
            cv2.line(ov, (ex1, gy0), (ex1, gy1), (255, 255, 255, 30), 1, cv2.LINE_AA)

    # 2. Horizontal grid lines
    for tv in (10, 14, 18, 22):
        yy = int(round(ys_sh(tv)))
        cv2.line(ov, (gx0, yy), (gx1, yy), (52, 64, 86, 195), 2, cv2.LINE_AA)

    # 3. Sample density bars along baseline
    max_n = max(s["n_players"] for s in seasons)
    for s in seasons:
        yr = s["start_year"]
        if yr < min_year or yr > max_year or yr > reveal_year + 0.4:
            continue
        bx = int(round(xs(yr)))
        bh = max(4, int((s["n_players"] / max_n) * 44))
        is_sel = show_playhead and abs(yr - reveal_year) < 0.55
        col = (226, 232, 240, 165) if is_sel else (56, 189, 248, 42)
        cv2.rectangle(ov, (bx - 3, gy1 - bh), (bx + 3, gy1), col, -1)

    # 4. Individual Scatter Clouds
    if show_dots:
        for s_idx, s in enumerate(seasons):
            yr = s["start_year"]
            if yr < min_year or yr > max_year or yr > reveal_year + 0.25:
                continue
            is_sel = show_playhead and abs(yr - reveal_year) < 0.65
            rad = 5 if is_sel else 3
            c_sh = (*AMBER_LT, 245) if is_sel else (*AMBER, 70)
            c_sk = (*CYAN_LT, 245) if is_sel else (*CYAN, 76)

            for i, d_pt in enumerate(s.get("dots") or []):
                dx = int(round(xs(yr + hash_jitter(s_idx * 10007 + i * 31))))
                dy = int(round(ys_sh(d_pt[0])))
                if gx0 <= dx <= gx1 and gy0 <= dy <= gy1:
                    cv2.circle(ov, (dx, dy), rad, c_sh, -1, cv2.LINE_AA)

            for i, d_pt in enumerate(s.get("sock_dots") or []):
                dx = int(round(xs(yr + hash_jitter(s_idx * 10007 + i * 31 + 7919))))
                dy = int(round(ys_sk(d_pt[0])))
                if gx0 <= dx <= gx1 and gy0 <= dy <= gy1:
                    cv2.circle(ov, (dx, dy), rad, c_sk, -1, cv2.LINE_AA)

    vis_s = [s for s in seasons if min_year <= s["start_year"] <= max_year]

    def build_curve(val_fn, y_fn):
        pts = []
        for idx, s in enumerate(vis_s):
            yr = s["start_year"]
            if yr <= reveal_year:
                pts.append((xs(yr), y_fn(val_fn(s))))
            else:
                if idx > 0:
                    sp = vis_s[idx - 1]
                    y0p = sp["start_year"]
                    if y0p < reveal_year < yr:
                        u = (reveal_year - y0p) / (yr - y0p)
                        v_i = val_fn(sp) + u * (val_fn(s) - val_fn(sp))
                        pts.append((xs(reveal_year), y_fn(v_i)))
                break
        return pts

    # 5. Bold Smooth Curves
    sh_pts = build_curve(lambda s: s["trend_in"], ys_sh)
    sk_pts = build_curve(lambda s: s["sock"]["trend_in"], ys_sk)

    if len(sk_pts) >= 2:
        p_arr = np.array(sk_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(ov, [p_arr], False, (*CYAN, 96), 14, cv2.LINE_AA)
        cv2.polylines(ov, [p_arr], False, (*CYAN_LT, 255), 6, cv2.LINE_AA)

    if len(sh_pts) >= 2:
        p_arr = np.array(sh_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(ov, [p_arr], False, (*AMBER, 96), 14, cv2.LINE_AA)
        cv2.polylines(ov, [p_arr], False, (*AMBER_LT, 255), 6, cv2.LINE_AA)

    # 6. Neutral White Vertical Playhead
    px_play = None
    if show_playhead and min_year <= reveal_year <= max_year:
        px_play = int(round(xs(reveal_year)))
        cv2.line(ov, (px_play, gy0), (px_play, gy1), (241, 245, 249, 240), 3, cv2.LINE_AA)
        st = interp_season(seasons, reveal_year)
        cy_sh = int(round(ys_sh(st["shorts_in"])))
        cy_sk = int(round(ys_sk(st["sock_in"])))
        cv2.circle(ov, (px_play, cy_sh), 11, (*AMBER_LT, 255), -1, cv2.LINE_AA)
        cv2.circle(ov, (px_play, cy_sh), 11, (13, 17, 24, 255), 3, cv2.LINE_AA)
        cv2.circle(ov, (px_play, cy_sk), 11, (*CYAN_LT, 255), -1, cv2.LINE_AA)
        cv2.circle(ov, (px_play, cy_sk), 11, (13, 17, 24, 255), 3, cv2.LINE_AA)

    a_ch = ov[:, :, 3:4].astype(np.float32) / 255.0
    frame[:] = (ov[:, :, :3].astype(np.float32) * a_ch + frame.astype(np.float32) * (1.0 - a_ch)).astype(np.uint8)

    pil = Image.fromarray(frame)
    d = ImageDraw.Draw(pil)
    f_axis = f_mono(24, "Bold")
    f_hdr = f_mono(23, "Bold")

    d.text((x0 + 12, gy0 - 40), "SHORTS", font=f_hdr, fill=AMBER_LT)
    for tv in (10, 14, 18, 22):
        yy = ys_sh(tv)
        txt = f'{tv}"'
        tw, th, bx, by = text_size(d, txt, f_axis)
        d.text((gx0 - 14 - tw - bx, yy - by - th / 2.0), txt, font=f_axis, fill=AMBER_LT)

    sw_h, _, sbx_h, _ = text_size(d, "SOCKS", f_hdr)
    d.text((x1 - 12 - sw_h - sbx_h, gy0 - 40), "SOCKS", font=f_hdr, fill=CYAN_LT)
    for tv in (0, 4, 8, 12, 16):
        yy = ys_sk(tv)
        txt = f'{tv}"'
        tw, th, bx, by = text_size(d, txt, f_axis)
        d.text((gx1 + 14 - bx, yy - by - th / 2.0), txt, font=f_axis, fill=CYAN_LT)

    pill_x = None
    if px_play is not None:
        pill_x = max(gx0 + 76, min(gx1 - 76, px_play))

    if min_year == 1965:
        year_ticks = [1965, 1975, 1985, 1995, 2005, 2015, 2026]
    else:
        year_ticks = [1946, 1960, 1975, 1990, 2005, 2026]
    f_yr = f_mono(23, "Bold")
    for yt in year_ticks:
        tx = xs(yt)
        d.line([(tx, gy1), (tx, gy1 + 9)], fill=SLATE_400, width=2)
        if pill_x is not None and abs(tx - pill_x) < 112:
            continue
        draw_centered_text(d, tx, gy1 + 30, str(yt), f_yr, SLATE_400)

    if pill_x is not None:
        yr_i = int(round(clamp(reveal_year, min_year, max_year)))
        s_lbl = f"{yr_i}-{str(yr_i + 1)[-2:]}"
        draw_pill(
            d, pill_x, gy1 + 30, s_lbl, f_mono(23, "Heavy"),
            fill_bg=(248, 250, 252), fill_txt=(11, 15, 23),
            outline=(11, 15, 23), pad_x=15, pad_y=7, radius=10, width=3,
            centered_x=True, centered_y=True,
        )

    if corr_badge:
        draw_pill(
            d, gx0 + 16, gy0 + 16, corr_badge, f_mono(24, "Bold"),
            fill_bg=(13, 21, 34), fill_txt=CYAN_LT,
            outline=CYAN, pad_x=16, pad_y=9, radius=10, width=2,
        )

    frame[:] = np.asarray(pil)
    return {
        "gx0": gx0, "gy0": gy0, "gx1": gx1, "gy1": gy1,
        "gw": gw, "gh": gh, "xs": xs, "ys_sh": ys_sh, "ys_sk": ys_sk,
    }


def get_landscape_montage_img(ci: int) -> np.ndarray:
    cache = _LG.setdefault("montage_cache", {})
    if ci not in cache:
        cache[ci] = render_landscape_cv_card(_LG["montage_cards"][ci])
    return cache[ci]


def render_l_frame(frame_idx: int) -> np.ndarray:
    t = frame_idx / FPS
    manifest = _LG["manifest"]
    ds = _LG["ds"]
    seasons = ds["seasons"]
    eras = ds["eras"]
    flips = _LG["flips"]
    act2_cards = _LG["act2_cards"]
    beats = {b["id"]: b for b in manifest["beats"]}

    b1 = beats["s1_hook"]
    b2 = beats["s2_models"]
    b3 = beats["s3_rise"]
    b4 = beats["s4_flip"]
    b5 = beats["s5_mirror"]
    b6 = beats["s6_fabric"]
    b7 = beats["s7_outro"]

    # ==================== ACT 1: ZERO-TEXT WIDESCREEN ACCELERATING 75-PLAYER CV FLIP ====================
    if t < b1["end_sec"]:
        dur = b1["end_sec"] - b1["start_sec"]
        lo, hi = 0, len(flips) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if t < flips[mid]["end"]:
                hi = mid
            else:
                lo = mid + 1
        ci = lo
        f_st, f_en = flips[ci]["start"], flips[ci]["end"]
        slot_u = clamp((t - f_st) / max(0.01, f_en - f_st))

        base = get_landscape_montage_img(ci)
        zoom_amt = 0.026 * (1.0 - 0.55 * (ci / max(1, len(flips) - 1)))
        z = 1.0 + zoom_amt * ease_out_cubic(slot_u)
        if z > 1.001:
            zw, zh = int(W / z), int(H / z)
            zx0, zy0 = (W - zw) // 2, (H - zh) // 2
            frame = cv2.resize(base[zy0:zy0 + zh, zx0:zx0 + zw], (W, H), interpolation=cv2.INTER_LINEAR)
        else:
            frame = base.copy()

        if slot_u < 0.16:
            fl = (1.0 - slot_u / 0.16) * 0.18
            frame = np.clip(frame.astype(np.float32) * (1.0 - fl) + 255.0 * fl, 0, 255).astype(np.uint8)

        if t > dur - 0.16:
            fo = 1.0 - ease_in_out_cubic(clamp((t - (dur - 0.16)) / 0.16))
            frame = (frame.astype(np.float32) * fo + _LG["bg"].astype(np.float32) * (1.0 - fo)).astype(np.uint8)
        return frame

    frame = _LG["bg"].copy()
    pil = Image.fromarray(frame)
    d = ImageDraw.Draw(pil)

    # ==================== ACT 2: WIDESCREEN 6-LAB SPOTLIGHT (LEFT) + CV SCAN & SILHOUETTE (RIGHT) ====================
    if t < b2["end_sec"]:
        lt = t - b2["start_sec"]
        dur = b2["end_sec"] - b2["start_sec"]
        fade = ease_out_cubic(clamp(lt / 0.24)) * (1.0 - ease_in_out_cubic(clamp((lt - (dur - 0.24)) / 0.24)))

        d.text((54, 42), "LOCAL AI MODELS", font=f_display(76), fill=WHITE)
        frame[:] = np.asarray(pil)

        labs = [
            ("META AI", "SAM 3.1", "Masks", AMBER_LT, (48, 34, 15), 4.32, 7.04),
            ("ALIBABA", "Qwen 4", "Tights", EMERALD, (14, 44, 34), 7.04, 9.60),
            ("GOOGLE", "SigLIP 2", "Filter", CYAN_LT, (14, 38, 52), 9.60, 11.84),
            ("OPENMMLAB", "RTMW3D-X", "3D Pose", AMBER_LT, (48, 34, 15), 11.84, 13.04),
            ("USYD / JD", "ViTPose+", "2D Joints", CYAN_LT, (14, 38, 52), 13.04, 14.16),
            ("APPLE", "Vision 3D", "3D Pose", WHITE, (30, 42, 62), 14.16, 15.40),
        ]

        # Left Panel: 2 cols x 3 rows (x = 54..826, y = 138..1026)
        cw_l, ch_l, gx_l, gy_l = 376, 280, 20, 24
        lx0 = 54
        for idx, (lab, mdl, tag_role, accent, glow_bg, t_on, t_off) in enumerate(labs):
            row, col = divmod(idx, 2)
            enter = ease_out_cubic(clamp((lt - idx * 0.10) / 0.32))
            if enter <= 0.02:
                continue
            is_active = (t_on <= lt < t_off)
            is_seen = lt >= t_on
            cx1 = lx0 + col * (cw_l + gx_l)
            cy1 = 138 + row * (ch_l + gy_l) + int(14 * (1.0 - enter)) - (4 if is_active else 0)

            bg_c = glow_bg if is_active else ((20, 27, 40) if is_seen else CARD_BG)
            bd_c = accent if is_active else ((accent[0] // 2 + 30, accent[1] // 2 + 30, accent[2] // 2 + 30) if is_seen else CARD_BORDER)
            bw_l = 4 if is_active else 2

            rsv.draw_rounded_box(frame, cx1, cy1, cx1 + cw_l, cy1 + ch_l, 20, bg_c, bd_c, bw_l, 0.98 * enter)
            pl = Image.fromarray(frame)
            dl = ImageDraw.Draw(pl)

            pill_fill = accent if is_active else (26, 36, 54)
            pill_txt = (10, 14, 22) if is_active else accent
            draw_pill(
                dl, cx1 + 22, cy1 + 22, lab, f_mono(22, "Bold"),
                fill_bg=pill_fill, fill_txt=pill_txt, outline=accent,
                pad_x=14, pad_y=7, radius=10, width=2,
            )
            dl.text((cx1 + 22, cy1 + 98), mdl, font=f_display(74), fill=WHITE)
            dl.text((cx1 + 22, cy1 + 206), tag_role, font=f_mono(24, "Bold"), fill=accent if is_active else SLATE_400)
            frame[:] = np.asarray(pl)

        # Right Showcase Card: Giant Live CV Scan + Giant Synced Silhouette (x = 856..1866, y = 138..1026)
        rsv.draw_rounded_box(frame, 856, 138, 1866, 1026, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        slot_dur = dur / max(1, len(act2_cards))
        si = min(len(act2_cards) - 1, int(lt / slot_dur))
        slot_u = clamp((lt - si * slot_dur) / slot_dur)
        card = act2_cards[si]

        scan_f = ease_out_cubic(clamp(slot_u / 0.40))
        ov_a = ease_out_cubic(clamp((slot_u - 0.04) / 0.25))
        photo_img = rsv.render_photo_with_cv(card, 452, 796, overlay_alpha=ov_a, scan_frac=scan_f)

        pb = Image.fromarray(frame)
        pb.paste(photo_img, (878, 174))
        db = ImageDraw.Draw(pb)
        lic_s = short_license_label(card["license"])
        db.text((878, 984), f"Wikimedia Commons · {lic_s}", font=f_mono(18, "Medium"), fill=SLATE_400)
        frame[:] = np.asarray(pb)

        prev_card = act2_cards[max(0, si - 1)]
        m_u = ease_in_out_cubic(clamp(slot_u / 0.24)) if si > 0 else 1.0
        sh_live = prev_card["shorts_in"] + m_u * (card["shorts_in"] - prev_card["shorts_in"])
        sk_live = prev_card["sock_in"] + m_u * (card["sock_in"] - prev_card["sock_in"])
        st_live = 1.0 if int(card["season"][:4]) < 1982 else 0.0

        draw_phone_silhouette(
            frame,
            cx=1624,
            top_y=192,
            height_px=776,
            shorts_in=sh_live,
            sock_in=sk_live,
            stripes_alpha=st_live,
            jersey_num=card["season"][2:4],
            show_brackets=True,
            show_knee_label=True,
            bracket_val_px=36,
            bracket_lbl_px=22,
        )

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _LG["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 3: WIDESCREEN 81-YEAR TIME-LAPSE (LEFT SILHOUETTE + RIGHT CHART) ====================
    if t < b4["end_sec"]:
        if t < b3["end_sec"]:
            u = ease_in_out_cubic((t - b3["start_sec"]) / max(0.1, b3["end_sec"] - b3["start_sec"]))
            cur_yr = 1946.0 + u * (1979.0 - 1946.0)
        else:
            lt4 = clamp(t - b4["start_sec"], 0.0, 13.5)
            cur_yr = float(clamp(float(_S4_PCHIP(lt4)), 1979.0, 2026.0))

        fade = ease_out_cubic(clamp((t - b3["start_sec"]) / 0.28)) * (1.0 - ease_in_out_cubic(clamp((t - (b4["end_sec"] - 0.28)) / 0.28)))
        st = interp_season(seasons, cur_yr)

        # Left Card: Giant Year + Live Readouts + Giant 6'6" Silhouette (x = 48..698, y = 48..1032)
        rsv.draw_rounded_box(frame, 48, 48, 698, 1032, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        ps = Image.fromarray(frame)
        dsp = ImageDraw.Draw(ps)

        draw_centered_text(dsp, 373, 114, st["season"], f_display(116), WHITE)

        # Two crisp side-by-side live readout pills at bottom of left card
        dsp.rounded_rectangle([76, 868, 362, 1004], radius=16, fill=(36, 26, 13), outline=AMBER, width=3)
        draw_centered_text(dsp, 219, 898, "SHORTS", f_mono(22, "Bold"), AMBER)
        draw_centered_text(dsp, 219, 956, f'{st["shorts_in"]:.1f}"', f_mono(52, "Heavy"), AMBER_LT)

        dsp.rounded_rectangle([384, 868, 670, 1004], radius=16, fill=(13, 32, 43), outline=CYAN, width=3)
        draw_centered_text(dsp, 527, 898, "SOCKS", f_mono(22, "Bold"), CYAN)
        draw_centered_text(dsp, 527, 956, f'{st["sock_in"]:.1f}"', f_mono(52, "Heavy"), CYAN_LT)
        frame[:] = np.asarray(ps)

        draw_phone_silhouette(
            frame,
            cx=373,
            top_y=188,
            height_px=648,
            shorts_in=st["shorts_in"],
            sock_in=st["sock_in"],
            stripes_alpha=clamp(st["stripes_pct"] / 55.0, 0.0, 1.0),
            jersey_num=st["season"][2:4],
            show_brackets=True,
            show_knee_label=True,
            bracket_val_px=36,
            bracket_lbl_px=22,
        )

        # Right Card: MASSIVE Widescreen 81-Season Dual-Axis Chart (x = 724..1872, y = 48..1032)
        rsv.draw_rounded_box(frame, 724, 48, 1872, 1032, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        geo = draw_landscape_dual_chart(
            frame,
            rect=(736, 70, 1860, 962),
            seasons=seasons,
            eras=eras,
            min_year=1946,
            max_year=2026,
            reveal_year=cur_yr,
            show_playhead=True,
            show_dots=True,
            corr_badge="r = -0.93" if cur_yr >= 1988 else None,
        )

        pl = Image.fromarray(frame)
        dl = ImageDraw.Draw(pl)
        if cur_yr >= 2004.0:
            txt_p = '2004: 18.5"'
            tw_p = text_size(dl, txt_p, f_mono(24, "Bold"))[0] + 32
            draw_pill(
                dl, geo["gx1"] - 18 - tw_p, geo["gy0"] + 16, txt_p, f_mono(24, "Bold"),
                fill_bg=(36, 26, 13), fill_txt=AMBER_LT, outline=AMBER,
                pad_x=16, pad_y=9, radius=10, width=2,
            )
        elif cur_yr >= 1978.0:
            txt_p = '1978: 10.8"'
            tw_p = text_size(dl, txt_p, f_mono(24, "Bold"))[0] + 32
            draw_pill(
                dl, geo["gx1"] - 18 - tw_p, geo["gy0"] + 16, txt_p, f_mono(24, "Bold"),
                fill_bg=(13, 32, 43), fill_txt=CYAN_LT, outline=CYAN,
                pad_x=16, pad_y=9, radius=10, width=2,
            )

        dl.rounded_rectangle([940, 988, 978, 998], radius=3, fill=AMBER_LT)
        dl.text((992, 978), "SHORTS (3,698)", font=f_mono(23, "Bold"), fill=AMBER_LT)
        dl.rounded_rectangle([1360, 988, 1398, 998], radius=3, fill=CYAN_LT)
        dl.text((1412, 978), "SOCKS (2,428)", font=f_mono(23, "Bold"), fill=CYAN_LT)
        frame[:] = np.asarray(pl)

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _LG["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 4: WIDESCREEN PURE INVERSE MIRROR (ZERO COMMENTARY!) ====================
    if t < b5["end_sec"]:
        lt = t - b5["start_sec"]
        dur = b5["end_sec"] - b5["start_sec"]
        fade = ease_out_cubic(clamp(lt / 0.26)) * (1.0 - ease_in_out_cubic(clamp((lt - (dur - 0.26)) / 0.26)))

        # Left Rail: Two Tall Bold Stat Cards (x = 48..500, y = 48..1032)
        rsv.draw_rounded_box(frame, 48, 48, 500, 526, 22, CARD_BG, CYAN, 3, 0.97)
        rsv.draw_rounded_box(frame, 48, 554, 500, 1032, 22, CARD_BG, AMBER, 3, 0.97)
        pc = Image.fromarray(frame)
        dc = ImageDraw.Draw(pc)

        draw_centered_text(dc, 274, 154, "1965–2026 TREND", f_mono(26, "Bold"), SLATE_400)
        draw_centered_text(dc, 274, 286, "r = -0.93", f_mono(68, "Heavy"), CYAN_LT)
        draw_centered_text(dc, 274, 412, "R² = 87%", f_mono(30, "Bold"), SLATE_200)

        draw_centered_text(dc, 274, 660, "RAW ANNUAL MEANS", f_mono(26, "Bold"), SLATE_400)
        draw_centered_text(dc, 274, 792, "r = -0.90", f_mono(68, "Heavy"), AMBER_LT)
        draw_centered_text(dc, 274, 918, "2005–26: r = -0.70", f_mono(26, "Bold"), SLATE_200)
        frame[:] = np.asarray(pc)

        # Right Stage: MASSIVE Widescreen 1965–2026 Mirror Chart (x = 526..1872, y = 48..1032)
        rsv.draw_rounded_box(frame, 526, 48, 1872, 1032, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        geo = draw_landscape_dual_chart(
            frame,
            rect=(538, 76, 1860, 1006),
            seasons=seasons,
            eras=eras,
            min_year=1965,
            max_year=2026,
            reveal_year=2026.0,
            show_playhead=False,
            show_dots=True,
            corr_badge=None,
        )

        pa = Image.fromarray(frame)
        da = ImageDraw.Draw(pa)
        if lt > 0.45:
            x78 = int(round(geo["xs"](1978)))
            y78 = int(round(geo["ys_sk"](10.8)))
            box78 = draw_pill(
                da, max(geo["gx0"] + 140, x78), geo["gy0"] + 50, '1978: 10.8"', f_mono(26, "Bold"),
                fill_bg=(13, 32, 44), fill_txt=CYAN_LT, outline=CYAN,
                pad_x=18, pad_y=10, radius=10, width=2, centered_x=True, centered_y=True,
            )
            da.line([(x78, box78[3]), (x78, y78 - 12)], fill=CYAN_LT, width=3)
            da.ellipse([x78 - 9, y78 - 9, x78 + 9, y78 + 9], fill=CYAN_LT, outline=(11, 16, 26), width=2)

        if lt > 1.40:
            x04 = int(round(geo["xs"](2004)))
            y04 = int(round(geo["ys_sh"](18.5)))
            box04 = draw_pill(
                da, min(geo["gx1"] - 140, x04), geo["gy0"] + 50, '2004: 18.5"', f_mono(26, "Bold"),
                fill_bg=(38, 27, 13), fill_txt=AMBER_LT, outline=AMBER,
                pad_x=18, pad_y=10, radius=10, width=2, centered_x=True, centered_y=True,
            )
            da.line([(x04, box04[3]), (x04, y04 - 12)], fill=AMBER_LT, width=3)
            da.ellipse([x04 - 9, y04 - 9, x04 + 9, y04 + 9], fill=AMBER_LT, outline=(11, 16, 26), width=2)
        frame[:] = np.asarray(pa)

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _LG["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 5: WIDESCREEN FULL-WIDTH ~22" LEG-FABRIC BARS (ZERO COMMENTARY!) ====================
    if t < b6["end_sec"]:
        lt = t - b6["start_sec"]
        dur = b6["end_sec"] - b6["start_sec"]
        fade = ease_out_cubic(clamp(lt / 0.26)) * (1.0 - ease_in_out_cubic(clamp((lt - (dur - 0.26)) / 0.26)))

        d.text((54, 44), "SHORTS + SOCKS  ·  1965–2026", font=f_display(76), fill=WHITE)
        # Clean right-aligned numeric summary badge
        p_stat = '21.7" AVG  ·  ±1.1" SD'
        tw_st = text_size(d, p_stat, f_mono(34, "Heavy"))[0] + 44
        draw_pill(
            d, W - 54 - tw_st, 48, p_stat, f_mono(34, "Heavy"),
            fill_bg=CARD_BG, fill_txt=AMBER_LT, outline=AMBER,
            pad_x=22, pad_y=12, radius=14, width=3,
        )
        frame[:] = np.asarray(pil)

        # Massive Widescreen Bar Chart Card (x = 48..1872, y = 142..1032)
        rsv.draw_rounded_box(frame, 48, 142, 1872, 1032, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        pl = Image.fromarray(frame)
        dl = ImageDraw.Draw(pl)

        decades = [
            ("1950s*", 11.1, 6.3),
            ("1970s", 11.0, 10.3),
            ("1980s", 12.0, 8.5),
            ("1990s", 16.0, 4.6),
            ("2000s", 18.3, 4.3),
            ("2010s", 18.0, 5.4),
            ("2020s", 16.6, 5.7),
        ]
        by_bot, by_top, max_in = 900, 232, 26.5

        def yb(val_in: float) -> int:
            return int(round(by_bot - (val_in / max_in) * (by_bot - by_top)))

        f_yt = f_mono(26, "Bold")
        for gv in (5, 10, 15, 20, 25):
            gy = yb(gv)
            dl.line([(164, gy), (1824, gy)], fill=(44, 56, 76), width=2)
            txt_g = f'{gv}"'
            tw_g, th_g, bx_g, by_g = text_size(dl, txt_g, f_yt)
            dl.text((146 - tw_g - bx_g, gy - by_g - th_g / 2.0), txt_g, font=f_yt, fill=SLATE_400)

        if lt > 0.30:
            y_ref = yb(21.7)
            for rx in range(380, 1824, 26):
                dl.line([(rx, y_ref), (min(1824, rx + 14), y_ref)], fill=(214, 224, 238), width=3)
            txt_ref = 'AVG: 21.7"'
            tw_ref = text_size(dl, txt_ref, f_mono(26, "Bold"))[0] + 34
            box_ref = draw_pill(
                dl, 1824 - tw_ref, 164, txt_ref, f_mono(26, "Bold"),
                fill_bg=(13, 18, 28), fill_txt=WHITE, outline=WHITE,
                pad_x=17, pad_y=9, radius=10, width=2,
            )
            dl.line([(1804, box_ref[3]), (1804, y_ref)], fill=SLATE_200, width=2)

        # 7 Wide Bold Stacked Bars generously distributed across 1,620px!
        bw, gap_b = 152, 76
        total_w = 7 * bw + 6 * gap_b
        bx0 = 164 + (1660 - total_w) // 2
        f_tot = f_mono(28, "Bold")
        f_dec = f_mono(26, "Bold")

        for idx_d, (dlbl, sh_v, sk_v) in enumerate(decades):
            bx = bx0 + idx_d * (bw + gap_b)
            bu = ease_out_cubic(clamp((lt - (0.12 + idx_d * 0.09)) / 0.80))
            sk_h, sh_h = sk_v * bu, sh_v * bu
            y_sk_top, y_sh_top = yb(sk_h), yb(sk_h + sh_h)
            is_pre = (idx_d == 0)

            if by_bot > y_sk_top + 2:
                dl.rounded_rectangle(
                    [bx, y_sk_top, bx + bw, by_bot], radius=8,
                    fill=(28, 108, 126) if is_pre else CYAN,
                    outline=CYAN_LT, width=2,
                )
            if y_sk_top - 3 > y_sh_top + 2:
                dl.rounded_rectangle(
                    [bx, y_sh_top, bx + bw, y_sk_top - 3], radius=8,
                    fill=(132, 92, 24) if is_pre else AMBER,
                    outline=AMBER_LT, width=2,
                )

            if bu > 0.72:
                tot_s = f'{sh_v + sk_v:.1f}"'
                pill_cy = y_sh_top - 32
                if not is_pre and (sh_v + sk_v) < 21.7:
                    pill_cy = min(pill_cy, yb(21.7) - 28)
                tw_p, th_p, _, _ = text_size(dl, tot_s, f_tot)
                hx0 = int(bx + bw / 2.0 - tw_p / 2.0 - 15)
                hy0 = int(pill_cy - th_p / 2.0 - 11)
                hx1 = int(bx + bw / 2.0 + tw_p / 2.0 + 15)
                hy1 = int(pill_cy + th_p / 2.0 + 11)
                dl.rounded_rectangle([hx0, hy0, hx1, hy1], radius=10, fill=CARD_BG)
                draw_pill(
                    dl, bx + bw / 2.0, pill_cy, tot_s, f_tot,
                    fill_bg=(13, 19, 30), fill_txt=SLATE_400 if is_pre else WHITE,
                    outline=SLATE_500 if is_pre else (90, 112, 146),
                    pad_x=11, pad_y=7, radius=8, width=2, centered_x=True, centered_y=True,
                )

            draw_centered_text(dl, bx + bw / 2.0, by_bot + 34, dlbl, f_dec, SLATE_400 if is_pre else SLATE_200)

        dl.rounded_rectangle([164, 974, 200, 990], radius=4, fill=AMBER)
        dl.text((214, 967), "SHORTS", font=f_mono(25, "Bold"), fill=AMBER_LT)
        dl.rounded_rectangle([386, 974, 422, 990], radius=4, fill=CYAN)
        dl.text((436, 967), "SOCKS", font=f_mono(25, "Bold"), fill=CYAN_LT)
        dl.text((610, 967), "*1950s baseline", font=f_mono(24, "Medium"), fill=SLATE_400)
        frame[:] = np.asarray(pl)

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _LG["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 6: WIDESCREEN TRIPLE-ERA SILHOUETTE FINALE (ZERO COMMENTARY!) ====================
    lt = t - b7["start_sec"]
    dur = b7["end_sec"] - b7["start_sec"]
    fade = ease_out_cubic(clamp(lt / 0.26)) * (1.0 - ease_in_out_cubic(clamp((lt - (dur - 0.26)) / 0.26)))

    draw_centered_text(d, W / 2.0, 62, "1946 – 2027", f_display(90), WHITE)
    draw_centered_text(d, W / 2.0, 130, "3,698 SHORTS  ·  2,428 SOCKS  ·  r = -0.93", f_mono(26, "Bold"), CYAN_LT)
    frame[:] = np.asarray(pil)

    # Three Wide Generous Era Cards side-by-side (each 576px wide -> room for full brackets!)
    trio = [
        (356, "1978–79", 10.8, 10.8, 1.0, "78"),
        (960, "2004–05", 18.5, 4.1, 0.0, "04"),
        (1564, "2026–27", 16.6, 5.3, 0.0, "26"),
    ]
    for cx, yr_s, sh_v, sk_v, st_a, jnum in trio:
        rsv.draw_rounded_box(frame, cx - 284, 174, cx + 284, 964, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        pt = Image.fromarray(frame)
        dtp = ImageDraw.Draw(pt)
        draw_centered_text(dtp, cx, 232, yr_s, f_display(76), WHITE)
        frame[:] = np.asarray(pt)

        draw_phone_silhouette(
            frame,
            cx=cx,
            top_y=294,
            height_px=636,
            shorts_in=sh_v,
            sock_in=sk_v,
            stripes_alpha=st_a,
            jersey_num=jnum,
            show_brackets=True,
            show_knee_label=True,
            bracket_val_px=34,
            bracket_lbl_px=22,
        )

    pf_o = Image.fromarray(frame)
    df_o = ImageDraw.Draw(pf_o)
    draw_centered_text(df_o, W / 2.0, 1018, "todd.sh/shortsandsocks", f_mono(34, "Bold"), CYAN_LT)
    frame[:] = np.asarray(pf_o)

    if fade < 0.999:
        frame = (frame.astype(np.float32) * fade).astype(np.uint8)
    return frame


def init_l_worker(manifest_dict, ds_dict, montage_spec_dict):
    _LG["manifest"] = manifest_dict
    _LG["ds"] = ds_dict
    _LG["montage_cards"] = montage_spec_dict["cards"]
    _LG["flips"] = montage_spec_dict["flips"]
    _LG["act2_cards"] = montage_spec_dict["act2_showcase"]
    _LG["bg"] = make_landscape_bg()
    _LG["montage_cache"] = {}


def render_l_chunk(args: tuple[int, int, int, str]) -> str:
    chunk_id, f_start, f_end, out_seg = args
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p",
        out_seg,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(f_start, f_end):
        rgb = render_l_frame(fi)
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg chunk {chunk_id} failed with rc={rc}")
    return out_seg


def render_preview_sheet(out_path: Path):
    """Render an 8-frame widescreen QA contact sheet (2 cols x 4 rows) covering every Act."""
    manifest = json.loads(AUDIO_MANIFEST.read_text())
    ds = json.loads(DATASET_JSON.read_text())
    spec = json.loads(MONTAGE_SPEC_PATH.read_text())
    init_l_worker(manifest, ds, spec)

    sample_times = [
        (0.50, "Act 1 · Zero-Text Flip 1"),
        (8.60, "Act 1 · Accelerating Sprint"),
        (15.20, "Act 2 · Meta SAM 3.1"),
        (22.40, "Act 2 · OpenMMLab 3D"),
        (39.80, "Act 3 · 2004 Baggy Peak"),
        (48.50, "Act 4 · Pure Mirror"),
        (57.50, "Act 5 · Pure ~22in Bars"),
        (62.50, "Act 6 · 3-Era Finale"),
    ]
    tw, th = 960, 540
    sheet = Image.new("RGB", (tw * 2, th * 4), (8, 11, 17))
    for i, (ts, lbl) in enumerate(sample_times):
        fi = int(round(ts * FPS))
        rgb = render_l_frame(fi)
        im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, tw, 34], fill=(0, 0, 0))
        d.text((12, 7), f"t={ts:.2f}s | {lbl}", font=f_mono(18, "Bold"), fill=(255, 230, 100))
        r, c = divmod(i, 2)
        sheet.paste(im, (c * tw, r * th))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_path), quality=90)
    print(f"Saved 8-frame landscape preview sheet -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=str, default=None, help="Render 8-frame preview JPG instead of full MP4")
    args = ap.parse_args()

    if args.preview:
        render_preview_sheet(Path(args.preview))
        return

    t0 = time.time()
    manifest = json.loads(AUDIO_MANIFEST.read_text())
    ds = json.loads(DATASET_JSON.read_text())
    spec = json.loads(MONTAGE_SPEC_PATH.read_text())
    print(f"Loaded {len(spec['cards'])} verified CC/PD players for widescreen zero-text CV montage.", flush=True)

    total_sec = float(manifest["total_sec"])
    total_frames = int(math.ceil(total_sec * FPS))
    n_workers = min(12, os.cpu_count() or 8)
    print(f"Rendering {total_frames:,} landscape 16:9 frames ({total_sec:.2f}s @ {FPS} FPS, {W}x{H}) across {n_workers} workers...", flush=True)

    with tempfile.TemporaryDirectory(prefix="nba_lshort_chunks_") as td:
        td_p = Path(td)
        chunk_size = math.ceil(total_frames / n_workers)
        tasks = []
        for ci in range(n_workers):
            fs = ci * chunk_size
            fe = min(total_frames, (ci + 1) * chunk_size)
            if fs < fe:
                tasks.append((ci, fs, fe, str(td_p / f"lseg_{ci:02d}.mp4")))

        with ProcessPoolExecutor(
            max_workers=len(tasks),
            initializer=init_l_worker,
            initargs=(manifest, ds, spec),
        ) as ex:
            seg_files = list(ex.map(render_l_chunk, tasks))

        dt_ren = time.time() - t0
        print(f"  Rendered {total_frames:,} frames in {dt_ren:.1f}s ({total_frames / max(0.1, dt_ren):.1f} fps effective)!", flush=True)

        concat_txt = td_p / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in seg_files))

        OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "warning",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-i", manifest["wav_path"],
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            str(OUT_MP4),
        ], check=True)

    print(f"\nLANDSCAPE SHORT COMPLETE in {time.time() - t0:.1f}s -> {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
