"""
1080p 60 FPS Broadcast-Grade Data Documentary Renderer:
"81 Years of NBA Shorts vs. Socks (1946–2027)"

Combines:
  - Frame-exact audio timing from exports/_audio_manifest.json (Kokoro-82M-mlx narration + stereo underscore)
  - Real verified measurements from web/public/data/nba_shorts_dataset.json (3,698 shorts + 2,428 socks)
  - 100% Public Domain & Creative Commons NBA player photographs with real SAM3 + 3D Pose overlays
  - Custom anti-aliased animated 6'6" player silhouette (shorts hemline, knee line, socks + historical stripes)
  - Progressive dual-axis scatter cloud + trend curves + neutral white playhead + neutral white era bands
  - Animated +5-year lead-lag curve slide (r = -0.93 -> -0.98)
  - Animated leg-fabric conservation chart (~22") and Macro vs. Within-Season comparison

Renders in parallel across 12 CPU workers into H.264 1080p 60 FPS + AAC 48 kHz stereo ->
  exports/nba_shorts_vs_socks_story.mp4
"""
import json
import math
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FPS = 60

OUT_MP4 = Path("exports/nba_shorts_vs_socks_story.mp4")
AUDIO_MANIFEST = Path("exports/_audio_manifest.json")
DATASET_JSON = Path("web/public/data/nba_shorts_dataset.json")
DB_PATH = Path("data/v3_cache.sqlite")

# macOS System Fonts
FONT_DISPLAY = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"
FONT_SANS_BOLD = "/System/Library/Fonts/HelveticaNeue.ttc"
FONT_SANS = "/System/Library/Fonts/HelveticaNeue.ttc"
FONT_MONO = "/System/Library/Fonts/SFNSMono.ttf"

# Palette (matching web app: amber = shorts, cyan = socks, neutral white = playhead & era bands)
BG_HEX = (13, 17, 24)
CARD_BG = (19, 24, 34)
CARD_BORDER = (42, 52, 70)
AMBER = (245, 158, 11)
AMBER_LT = (251, 191, 36)
CYAN = (34, 211, 238)
CYAN_LT = (103, 232, 249)
WHITE = (248, 250, 252)
SLATE_200 = (226, 232, 240)
SLATE_400 = (148, 163, 184)
SLATE_500 = (100, 116, 139)
EMERALD = (52, 211, 153)

# Globals initialized per worker
_G = {}


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def hash_jitter(seed: int) -> float:
    x = (seed ^ 0x9E3779B9) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    return ((x % 1000) / 1000.0 - 0.5) * 0.62


def load_font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    key = (path, size, index)
    cache = _G.setdefault("fonts", {})
    if key not in cache:
        try:
            cache[key] = ImageFont.truetype(path, size, index=index)
        except Exception:
            cache[key] = ImageFont.truetype(FONT_SANS, size, index=0)
    return cache[key]


def make_vignette_bg() -> np.ndarray:
    """Pre-compute sleek dark studio background with subtle radial spotlight."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W * 0.50) / (W * 0.65)
    dy = (yy - H * 0.25) / (H * 0.75)
    r2 = dx * dx + dy * dy
    glow = np.exp(-r2 * 1.2)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:, :, 0] = BG_HEX[0] + 10.0 * glow
    img[:, :, 1] = BG_HEX[1] + 13.0 * glow
    img[:, :, 2] = BG_HEX[2] + 20.0 * glow
    return np.clip(img, 0, 255).astype(np.uint8)


def draw_rounded_box(img_bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int, radius: int,
                     fill_rgb=CARD_BG, border_rgb=CARD_BORDER, border_w: int = 1, alpha: float = 0.96):
    """Draw smooth rounded card onto RGB numpy array."""
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    if x2 <= x1 or y2 <= y1:
        return
    pil = Image.fromarray(img_bgr)
    ov = Image.new("RGBA", (x2 - x1 + 4, y2 - y1 + 4), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle(
        [2, 2, x2 - x1 + 2, y2 - y1 + 2],
        radius=radius,
        fill=(*fill_rgb, int(255 * alpha)),
        outline=(*border_rgb, int(255 * min(1.0, alpha + 0.04))) if border_w > 0 else None,
        width=border_w,
    )
    pil.paste(ov, (x1 - 2, y1 - 2), ov)
    img_bgr[:] = np.asarray(pil)


def draw_silhouette(
    target_rgb: np.ndarray,
    cx: float,
    top_y: float,
    height_px: float,
    shorts_in: float,
    sock_in: float,
    stripes_alpha: float = 0.0,
    jersey_num: str = "78",
    show_brackets: bool = True,
    show_knee_label: bool = True,
    alpha: float = 1.0,
):
    """
    Draw a razor-sharp 2x-supersampled 6'6" (78") basketball player silhouette with:
      - Anatomical head, torso, jersey, arms, legs, knees, ankles, shoes
      - Live-animated Amber Shorts (waistband -> hem; leg width widens slightly with bagginess)
      - Dashed horizontal Knee Line (0")
      - Live-animated Cyan Socks (ankle -> cuff; 1970s horizontal stripes fade with stripes_alpha)
      - Crisp left/right dimension brackets & mono readouts
    """
    if alpha <= 0.01:
        return
    S = 2  # 2x supersampling for crisp vector anti-aliasing
    pad_x = int(height_px * 0.58)
    pad_y = 26
    bw = int(pad_x * 2)
    bh = int(height_px + pad_y * 2)
    ov = Image.new("RGBA", (bw * S, bh * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Coordinate helper relative to silhouette box (scale to 78-inch player = height_px)
    ox = pad_x * S
    oy = pad_y * S
    sc = (height_px * S) / 78.0  # pixels per inch at 2x SSAA

    def pt(x_in: float, y_in: float):
        return (ox + x_in * sc, oy + y_in * sc)

    # Anatomical landmarks (inches from crown = 0 down to floor = 78):
    # Head: 0..9.5 | Neck: 9.5..12.5 | Shoulders: 13.5 | Waistband: 31.5
    # Crotch: 39.5 | Knee: 53.5 | Ankle: 72.5 | Floor/Shoe bottom: 78.0
    body_col = (46, 56, 74, 255)
    body_edge = (96, 114, 142, 220)
    skin_col = (58, 70, 92, 255)

    # 1. Head & Neck
    d.ellipse([pt(-4.1, 0.5), pt(4.1, 9.8)], fill=body_col, outline=body_edge, width=2)
    d.rectangle([pt(-2.1, 9.2), pt(2.1, 13.2)], fill=body_col)

    # 2. Arms (athletic slightly-bent basketball stance)
    for sgn in (-1, 1):
        arm_poly = [
            pt(sgn * 7.6, 13.5),
            pt(sgn * 10.6, 15.0),
            pt(sgn * 12.2, 26.5),
            pt(sgn * 11.4, 37.5),
            pt(sgn * 9.1, 37.2),
            pt(sgn * 9.4, 26.5),
            pt(sgn * 7.4, 18.5),
        ]
        d.polygon(arm_poly, fill=skin_col, outline=body_edge)
        # Hand
        d.ellipse([pt(sgn * 10.2 - 1.5, 36.8), pt(sgn * 10.2 + 1.5, 40.2)], fill=skin_col, outline=body_edge, width=2)

    # 3. Jersey Torso (classic tank silhouette)
    torso_poly = [
        pt(-7.8, 13.4), pt(7.8, 13.4),
        pt(6.6, 32.0), pt(-6.6, 32.0),
    ]
    d.polygon(torso_poly, fill=(32, 41, 58, 255), outline=(108, 128, 160, 230))
    # Jersey collar U-cut
    d.arc([pt(-3.2, 11.2), pt(3.2, 17.2)], start=15, end=165, fill=(148, 163, 184, 210), width=3)

    # Subtle jersey number
    f_num = load_font(FONT_DISPLAY, max(18, int(9.5 * sc)))
    tb = d.textbbox((0, 0), jersey_num, font=f_num)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    d.text((ox - tw / 2, oy + 19.5 * sc - th / 2), jersey_num, font=f_num, fill=(148, 163, 184, 165))

    # 4. Bare Legs (waist -> ankle)
    for sgn in (-1, 1):
        leg_poly = [
            pt(sgn * 6.3, 31.8),
            pt(sgn * 1.1, 31.8),
            pt(sgn * 1.6, 53.5),
            pt(sgn * 2.2, 72.8),
            pt(sgn * 4.8, 72.8),
            pt(sgn * 5.6, 53.5),
        ]
        d.polygon(leg_poly, fill=skin_col, outline=body_edge)

    # 5. Sneakers (72.0 -> 78.0)
    for sgn in (-1, 1):
        shoe_poly = [
            pt(sgn * 2.0, 72.2),
            pt(sgn * 5.0, 72.2),
            pt(sgn * 6.6, 75.8),
            pt(sgn * 6.6, 77.8),
            pt(sgn * 1.5, 77.8),
            pt(sgn * 1.6, 75.0),
        ]
        d.polygon(shoe_poly, fill=(226, 232, 240, 235), outline=(100, 116, 139, 255))
        # Midsole line
        d.line([pt(sgn * 1.6, 76.7), pt(sgn * 6.5, 76.7)], fill=(71, 85, 105, 255), width=2)

    # 6. ANIMATED CYAN SOCKS (rising from ankle y=72.6 upward by sock_in!)
    sock_h = clamp(sock_in, 1.0, 17.5)
    sock_top_y = 72.6 - sock_h
    sock_bot_y = 73.0
    for sgn in (-1, 1):
        # Taper slightly with calf width
        top_w_in = 1.6 + 0.025 * sock_h
        top_w_out = 4.9 + 0.045 * sock_h
        sock_poly = [
            pt(sgn * top_w_in, sock_top_y),
            pt(sgn * top_w_out, sock_top_y),
            pt(sgn * 5.0, sock_bot_y),
            pt(sgn * 2.1, sock_bot_y),
        ]
        d.polygon(sock_poly, fill=(*CYAN, 232), outline=(*CYAN_LT, 255))
        # Classic 1970s athletic stripes near top cuff when stripes_alpha > 0.08 and sock_h >= 5.0
        if stripes_alpha > 0.08 and sock_h >= 5.0:
            st_a = int(230 * clamp(stripes_alpha))
            for k, dy in enumerate([1.1, 2.2, 3.3]):
                sy = sock_top_y + dy
                if sy < sock_bot_y - 0.8:
                    col_st = (248, 250, 252, st_a) if k != 1 else (245, 158, 11, st_a)
                    d.line([pt(sgn * (top_w_in + 0.15), sy), pt(sgn * (top_w_out - 0.1), sy)], fill=col_st, width=max(3, int(0.55 * sc)))
        # Crisp top cuff highlight
        d.line([pt(sgn * top_w_in, sock_top_y), pt(sgn * top_w_out, sock_top_y)], fill=(255, 255, 255, 230), width=3)

    # 7. ANIMATED AMBER SHORTS (waist y=31.5 downward by shorts_in!)
    sh_len = clamp(shorts_in, 8.5, 23.0)
    waist_y = 31.5
    hem_y = waist_y + sh_len
    # Baggy factor: 1970s short-shorts are trim; 2000s 18.5"+ shorts flare noticeably wider!
    baggy = clamp((sh_len - 11.0) / 8.5, 0.0, 1.0)
    out_w = 6.7 + 1.45 * baggy
    in_gap = 0.85 - 0.35 * baggy
    crotch_y = min(hem_y - 1.8, 39.2 + 3.2 * baggy)

    shorts_poly = [
        pt(-6.6, waist_y), pt(6.6, waist_y),
        pt(out_w, hem_y), pt(in_gap, hem_y),
        pt(0.0, crotch_y),
        pt(-in_gap, hem_y), pt(-out_w, hem_y),
    ]
    d.polygon(shorts_poly, fill=(*AMBER, 228), outline=(*AMBER_LT, 255))
    # Waistband detail
    d.rectangle([pt(-6.6, waist_y), pt(6.6, waist_y + 1.6)], fill=(251, 191, 36, 245), outline=(254, 243, 199, 200), width=2)
    # Side trim stripe on shorts
    for sgn in (-1, 1):
        d.line([pt(sgn * 6.2, waist_y + 1.6), pt(sgn * (out_w - 0.4), hem_y)], fill=(254, 243, 199, 130), width=3)

    # 8. Dashed Knee Reference Line (y = 53.5")
    ky = oy + 53.5 * sc
    for x_seg in range(int(ox - 12.5 * sc), int(ox + 12.5 * sc), 16):
        d.line([(x_seg, ky), (min(int(ox + 12.5 * sc), x_seg + 9), ky)], fill=(226, 232, 240, 130), width=2)
    if show_knee_label:
        f_tiny = load_font(FONT_MONO, max(16, int(1.95 * sc)))
        d.text((ox + 13.0 * sc, ky - 11), "KNEE", font=f_tiny, fill=(148, 163, 184, 185))

    # 9. Architectural Ruler Brackets & Readouts
    if show_brackets:
        # Left bracket: Shorts Outseam (waist_y -> hem_y)
        bx_l = ox - (out_w + 4.8) * sc
        wy_px = oy + waist_y * sc
        hy_px = oy + hem_y * sc
        d.line([(bx_l, wy_px), (bx_l, hy_px)], fill=(*AMBER_LT, 235), width=3)
        d.line([(bx_l - 8, wy_px), (bx_l + 8, wy_px)], fill=(*AMBER_LT, 235), width=3)
        d.line([(bx_l - 8, hy_px), (bx_l + 8, hy_px)], fill=(*AMBER_LT, 235), width=3)
        f_val = load_font(FONT_MONO, max(24, int(3.0 * sc)))
        f_lbl = load_font(FONT_MONO, max(16, int(1.65 * sc)))
        s_txt = f'{shorts_in:.1f}"'
        sb = d.textbbox((0, 0), s_txt, font=f_val)
        sw_t = sb[2] - sb[0]
        sh_t = sb[3] - sb[1]
        mid_sy = 0.5 * (wy_px + hy_px)
        d.text((bx_l - 18 - sw_t, mid_sy - sh_t - 4), s_txt, font=f_val, fill=(*AMBER_LT, 255))
        lb = d.textbbox((0, 0), "SHORTS", font=f_lbl)
        d.text((bx_l - 18 - (lb[2] - lb[0]), mid_sy + 10), "SHORTS", font=f_lbl, fill=(*AMBER, 225))

        # Right bracket: Sock Height (sock_top_y -> 72.6 ankle)
        bx_r = ox + (out_w + 4.8) * sc
        sy_top = oy + sock_top_y * sc
        sy_bot = oy + 72.6 * sc
        d.line([(bx_r, sy_top), (bx_r, sy_bot)], fill=(*CYAN_LT, 235), width=3)
        d.line([(bx_r - 8, sy_top), (bx_r + 8, sy_top)], fill=(*CYAN_LT, 235), width=3)
        d.line([(bx_r - 8, sy_bot), (bx_r + 8, sy_bot)], fill=(*CYAN_LT, 235), width=3)
        k_txt = f'{sock_in:.1f}"'
        kb = d.textbbox((0, 0), k_txt, font=f_val)
        kh_t = kb[3] - kb[1]
        mid_ky = 0.5 * (sy_top + sy_bot)
        d.text((bx_r + 18, mid_ky - kh_t - 4), k_txt, font=f_val, fill=(*CYAN_LT, 255))
        d.text((bx_r + 18, mid_ky + 10), "SOCKS", font=f_lbl, fill=(*CYAN, 225))

    # Downsample 2x -> 1x with LANCZOS for razor-sharp anti-aliasing
    small = ov.resize((bw, bh), Image.Resampling.LANCZOS)
    if alpha < 0.999:
        r, g, b, a = small.split()
        a = a.point(lambda p: int(p * alpha))
        small = Image.merge("RGBA", (r, g, b, a))

    pil_dst = Image.fromarray(target_rgb)
    pil_dst.paste(small, (int(cx - pad_x), int(top_y - pad_y)), small)
    target_rgb[:] = np.asarray(pil_dst)


def build_cc_photo_cards() -> list[dict]:
    """Pre-load 8 Public Domain / Creative Commons NBA legend photos + real CV overlays."""
    conn = sqlite3.connect(DB_PATH)
    targets = [
        ("1948-49", "George Mikan"),
        ("1960-61", "Bill Russell"),
        ("1970-71", "Wilt Chamberlain"),
        ("1975-76", "Rick Barry"),
        ("1987-88", "Michael Jordan"),
        ("2007-08", "Allen Iverson"),
        ("2012-13", "Kevin Durant"),
        ("2021-22", "Jayson Tatum"),
    ]
    cards = []
    for seas, nm in targets:
        rows = conn.execute("""
            SELECT v.local_path, v.record_json, s.passed, s.result_json
            FROM verified_obs v
            LEFT JOIN sock_measurements s ON v.obs_key = s.obs_key
            WHERE v.season = ? AND v.player_name = ?
        """, (seas, nm)).fetchall()
        for lp, rj, sp, sj in rows:
            rec = json.loads(rj)
            lic = rec.get("license") or ""
            if not any(x in lic for x in ["CC", "Public domain"]):
                continue
            if not sp or not Path(lp).exists():
                continue
            m = rec["measurement"]
            sm = json.loads(sj)
            cards.append({
                "season": seas,
                "name": nm,
                "height_display": rec.get("height_display", ""),
                "shorts_in": m["outseam_in"],
                "sock_in": sm["sock_height_in"],
                "license": lic,
                "local_path": lp,
                "crop_box_1000": m["overlay"]["crop_box_1000"],
                "shorts_poly_1000": m["overlay"].get("shorts_polygon_1000", []),
                "joints_1000": m["overlay"].get("joints_1000", {}),
                "sock_polys_1000": sm.get("overlay", {}).get("sock_polygons_1000", []),
                "cuff_pts_1000": sm.get("overlay", {}).get("cuff_pts_1000", []),
                "ankle_pts_1000": sm.get("overlay", {}).get("ankle_pts_1000", []),
                "knee_pts_1000": sm.get("overlay", {}).get("knee_pts_1000", []),
            })
            break
    conn.close()
    return cards


def render_photo_with_cv(card: dict, box_w: int, box_h: int, overlay_alpha: float = 1.0, scan_frac: float = 1.0) -> Image.Image:
    """Render cropped player photo inside (box_w, box_h) with glowing SAM3 polygons & 3D pose joints."""
    im = Image.open(card["local_path"]).convert("RGB")
    W0, H0 = im.size
    cb = card["crop_box_1000"]
    # Expand crop slightly for clean portrait framing
    cw0 = (cb[2] - cb[0]) * W0 / 1000.0
    ch0 = (cb[3] - cb[1]) * H0 / 1000.0
    x0 = max(0, int(cb[0] * W0 / 1000.0 - 0.14 * cw0))
    y0 = max(0, int(cb[1] * H0 / 1000.0 - 0.05 * ch0))
    x1 = min(W0, int(cb[2] * W0 / 1000.0 + 0.14 * cw0))
    y1 = min(H0, int(cb[3] * H0 / 1000.0 + 0.05 * ch0))
    crop = im.crop((x0, y0, x1, y1))
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)

    # Fit cover/contain nicely inside dark frame
    sc = min(box_w / cw, box_h / ch)
    nw, nh = max(1, int(cw * sc)), max(1, int(ch * sc))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (box_w, box_h), (14, 18, 26, 255))
    ox = (box_w - nw) // 2
    oy = (box_h - nh) // 2
    canvas.paste(resized, (ox, oy))

    def map_pt(p1000):
        return (ox + (p1000[0] * W0 / 1000.0 - x0) * sc, oy + (p1000[1] * H0 / 1000.0 - y0) * sc)

    if overlay_alpha > 0.02:
        ov = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        oa = clamp(overlay_alpha)
        scan_y = oy + nh * clamp(scan_frac)

        # Amber shorts polygon
        spoly = card.get("shorts_poly_1000") or []
        if len(spoly) >= 3:
            pts = [map_pt(p) for p in spoly]
            if min(p[1] for p in pts) <= scan_y:
                d.polygon(pts, fill=(*AMBER, int(72 * oa)), outline=(*AMBER_LT, int(245 * oa)))
                # Thicker outline
                for i in range(len(pts)):
                    d.line([pts[i], pts[(i + 1) % len(pts)]], fill=(*AMBER_LT, int(245 * oa)), width=3)

        # Cyan sock polygons
        for kpoly in (card.get("sock_polys_1000") or []):
            if len(kpoly) >= 3:
                pts = [map_pt(p) for p in kpoly]
                if min(p[1] for p in pts) <= scan_y:
                    d.polygon(pts, fill=(*CYAN, int(85 * oa)), outline=(*CYAN_LT, int(250 * oa)))
                    for i in range(len(pts)):
                        d.line([pts[i], pts[(i + 1) % len(pts)]], fill=(*CYAN_LT, int(250 * oa)), width=3)

        # Skeleton bones & joints
        jmap = card.get("joints_1000") or {}
        bones = [
            ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
            ("left_hip", "right_hip"), ("left_hip", "left_knee"), ("right_hip", "right_knee"),
            ("left_knee", "left_ankle"), ("right_knee", "right_ankle"),
        ]
        for a, b in bones:
            if a in jmap and b in jmap:
                pa, pb = map_pt(jmap[a]), map_pt(jmap[b])
                if max(pa[1], pb[1]) <= scan_y + 30:
                    d.line([pa, pb], fill=(248, 250, 252, int(155 * oa)), width=2)
        for jk, jv in jmap.items():
            px, py = map_pt(jv)
            if py <= scan_y + 20:
                col = AMBER_LT if ("hip" in jk or "knee" in jk) else (CYAN_LT if "ankle" in jk else WHITE)
                d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(*col, int(240 * oa)), outline=(13, 17, 24, int(220 * oa)), width=2)

        # Glowing scan beam while scanning
        if 0.02 < scan_frac < 0.99:
            sy = int(scan_y)
            d.rectangle([ox, max(oy, sy - 26), ox + nw, sy], fill=(34, 211, 238, 35))
            d.line([(ox, sy), (ox + nw, sy)], fill=(248, 250, 252, 230), width=3)

        canvas = Image.alpha_composite(canvas, ov)

    return canvas.convert("RGB")


def draw_dual_axis_chart(
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    seasons: list[dict],
    eras: list[dict],
    min_year: int,
    max_year: int,
    reveal_year: float,
    sock_shift_yrs: float = 0.0,
    show_ghost_sock: bool = False,
    show_playhead: bool = True,
    show_dots: bool = True,
    corr_badge: str | None = None,
    unit_suffix: str = '"',
):
    """
    Draw the exact dark-mode Dual-Axis Mirror Chart (Shorts left axis 8.0-24.5",
    Socks right axis 0.0-17.0") with neutral white alternating era bands, individual
    amber & cyan scatter clouds, 95% CI ribbons, glowing smooth trend curves, and
    neutral white vertical playhead.
    """
    x0, y0, x1, y1 = rect
    pad_l, pad_r, pad_t, pad_b = 76, 76, 46, 62
    gx0, gx1 = x0 + pad_l, x1 - pad_r
    gy0, gy1 = y0 + pad_t, y1 - pad_b
    gw = max(1, gx1 - gx0)
    gh = max(1, gy1 - gy0)

    sh_min, sh_max = 8.0, 24.5
    sk_min, sk_max = 0.0, 17.0

    def xs(yr: float) -> float:
        return gx0 + ((yr - min_year) / max(1.0, max_year - min_year)) * gw

    def ys_sh(v: float) -> float:
        c = clamp(v, sh_min, sh_max)
        return gy1 - ((c - sh_min) / (sh_max - sh_min)) * gh

    def ys_sk(v: float) -> float:
        c = clamp(v, sk_min, sk_max)
        return gy1 - ((c - sk_min) / (sk_max - sk_min)) * gh

    # 1. Neutral alternating white era bands + subtle vertical dividers (honoring R10!)
    ov = np.zeros((H, W, 4), dtype=np.uint8)
    for ei, era in enumerate(eras):
        ex1 = int(xs(max(min_year, era["start_year"])))
        ex2 = int(xs(min(max_year, era["end_year"])))
        if ex2 <= ex1:
            continue
        a_val = int(255 * (0.032 if ei % 2 == 0 else 0.006))
        ov[gy0:gy1, ex1:ex2] = (255, 255, 255, a_val)
        if ei > 0 and gx0 < ex1 < gx1:
            cv2.line(ov, (ex1, gy0), (ex1, gy1), (255, 255, 255, 22), 1, cv2.LINE_AA)

    # 2. Horizontal grid lines (Shorts ticks: 10, 14, 18, 22)
    for tv in (10, 14, 18, 22):
        yy = int(round(ys_sh(tv)))
        cv2.line(ov, (gx0, yy), (gx1, yy), (45, 56, 76, 175), 1, cv2.LINE_AA)

    # 3. Sample density mini-bars along baseline
    max_n = max(s["n_players"] for s in seasons)
    for s in seasons:
        yr = s["start_year"]
        if yr < min_year or yr > max_year or yr > reveal_year + 0.4:
            continue
        bx = int(round(xs(yr)))
        bh = max(3, int((s["n_players"] / max_n) * 32))
        is_sel = show_playhead and abs(yr - reveal_year) < 0.55
        col = (226, 232, 240, 140) if is_sel else (56, 189, 248, 36)
        cv2.rectangle(ov, (bx - 3, gy1 - bh), (bx + 3, gy1), col, -1)

    # 4. Individual Scatter Clouds (3,698 amber shorts dots + 2,428 cyan sock dots!)
    if show_dots:
        for s_idx, s in enumerate(seasons):
            yr = s["start_year"]
            if yr < min_year or yr > max_year or yr > reveal_year + 0.25:
                continue
            is_sel = show_playhead and abs(yr - reveal_year) < 0.65
            rad = 4 if is_sel else 2
            a_sh = 235 if is_sel else 66
            a_sk = 235 if is_sel else 72
            c_sh = (*AMBER_LT, a_sh) if is_sel else (*AMBER, a_sh)
            c_sk = (*CYAN_LT, a_sk) if is_sel else (*CYAN, a_sk)

            for i, d in enumerate(s.get("dots") or []):
                dx = int(round(xs(yr + hash_jitter(s_idx * 10007 + i * 31))))
                dy = int(round(ys_sh(d[0])))
                if gx0 <= dx <= gx1 and gy0 <= dy <= gy1:
                    cv2.circle(ov, (dx, dy), rad, c_sh, -1, cv2.LINE_AA)

            # Sock dots also shift cleanly when sock_shift_yrs > 0!
            sy_eff = yr + sock_shift_yrs
            if min_year <= sy_eff <= max_year and sy_eff <= reveal_year + 0.25 + sock_shift_yrs:
                for i, d in enumerate(s.get("sock_dots") or []):
                    dx = int(round(xs(sy_eff + hash_jitter(s_idx * 10007 + i * 31 + 7919))))
                    dy = int(round(ys_sk(d[0])))
                    if gx0 <= dx <= gx1 and gy0 <= dy <= gy1:
                        cv2.circle(ov, (dx, dy), rad, c_sk, -1, cv2.LINE_AA)

    # 5. Filter seasons in visible range up to reveal_year (with smooth fractional endpoint interpolation!)
    vis_s = [s for s in seasons if min_year <= s["start_year"] <= max_year]

    def build_curve(val_fn, y_fn, x_offset: float = 0.0, clip_to_reveal: bool = True):
        pts = []
        for idx, s in enumerate(vis_s):
            yr = s["start_year"] + x_offset
            if yr < min_year or yr > max_year:
                continue
            if clip_to_reveal and yr > reveal_year:
                # Smooth linear interpolation to exact fractional reveal_year!
                if idx > 0:
                    prev = vis_s[idx - 1]
                    pyr = prev["start_year"] + x_offset
                    if pyr < reveal_year and yr > pyr:
                        frac = (reveal_year - pyr) / (yr - pyr)
                        v = val_fn(prev) + frac * (val_fn(s) - val_fn(prev))
                        pts.append((xs(reveal_year), y_fn(v)))
                break
            pts.append((xs(yr), y_fn(val_fn(s))))
        return pts

    # 95% CI Ribbons (subtle translucent)
    sh_hi = build_curve(lambda s: s["ci95_high_in"], ys_sh)
    sh_lo = build_curve(lambda s: s["ci95_low_in"], ys_sh)
    if len(sh_hi) >= 2:
        poly = np.array(sh_hi + sh_lo[::-1], dtype=np.int32)
        cv2.fillPoly(ov, [poly], (*AMBER, 34), cv2.LINE_AA)

    sk_hi = build_curve(lambda s: s["sock"]["ci95_high_in"], ys_sk, x_offset=sock_shift_yrs, clip_to_reveal=(sock_shift_yrs == 0))
    sk_lo = build_curve(lambda s: s["sock"]["ci95_low_in"], ys_sk, x_offset=sock_shift_yrs, clip_to_reveal=(sock_shift_yrs == 0))
    if len(sk_hi) >= 2:
        poly = np.array(sk_hi + sk_lo[::-1], dtype=np.int32)
        cv2.fillPoly(ov, [poly], (*CYAN, 34), cv2.LINE_AA)

    # Optional faint ghost of unshifted sock curve during Lead-Lag animation!
    if show_ghost_sock and sock_shift_yrs > 0.05:
        ghost_pts = build_curve(lambda s: s["sock"]["trend_in"], ys_sk, x_offset=0.0, clip_to_reveal=False)
        for i in range(0, len(ghost_pts) - 1, 2):
            p1 = (int(round(ghost_pts[i][0])), int(round(ghost_pts[i][1])))
            p2 = (int(round(ghost_pts[i + 1][0])), int(round(ghost_pts[i + 1][1])))
            cv2.line(ov, p1, p2, (*CYAN, 138), 2, cv2.LINE_AA)

    # Smooth glowing Trend Curves (outer soft glow + crisp inner line)
    sh_pts = build_curve(lambda s: s["trend_in"], ys_sh)
    if len(sh_pts) >= 2:
        arr = np.array(sh_pts, dtype=np.int32)
        cv2.polylines(ov, [arr], False, (*AMBER, 70), 10, cv2.LINE_AA)
        cv2.polylines(ov, [arr], False, (*AMBER, 255), 4, cv2.LINE_AA)

    sk_pts = build_curve(lambda s: s["sock"]["trend_in"], ys_sk, x_offset=sock_shift_yrs, clip_to_reveal=(sock_shift_yrs == 0))
    if len(sk_pts) >= 2:
        arr = np.array(sk_pts, dtype=np.int32)
        cv2.polylines(ov, [arr], False, (*CYAN, 70), 10, cv2.LINE_AA)
        cv2.polylines(ov, [arr], False, (*CYAN, 255), 4, cv2.LINE_AA)

    # Bottom axis spine
    cv2.line(ov, (gx0, gy1), (gx1, gy1), (71, 85, 105, 220), 2, cv2.LINE_AA)

    # Neutral White Playhead Line (R9!) + Color-Matched Trend Markers
    px_play = None
    if show_playhead and min_year <= reveal_year <= max_year:
        px_play = int(round(xs(reveal_year)))
        cv2.line(ov, (px_play, gy0), (px_play, gy1), (248, 250, 252, 225), 2, cv2.LINE_AA)
        if sh_pts:
            sx_p, sy_p = int(round(sh_pts[-1][0])), int(round(sh_pts[-1][1]))
            cv2.circle(ov, (sx_p, sy_p), 9, (13, 17, 24, 255), -1, cv2.LINE_AA)
            cv2.circle(ov, (sx_p, sy_p), 7, (*AMBER, 255), -1, cv2.LINE_AA)
        if sk_pts:
            kx_p, ky_p = int(round(sk_pts[-1][0])), int(round(sk_pts[-1][1]))
            cv2.circle(ov, (kx_p, ky_p), 9, (13, 17, 24, 255), -1, cv2.LINE_AA)
            cv2.circle(ov, (kx_p, ky_p), 7, (*CYAN, 255), -1, cv2.LINE_AA)

    # Alpha-composite vector overlay onto frame
    a = ov[:, :, 3:4].astype(np.float32) / 255.0
    frame[:] = (frame.astype(np.float32) * (1.0 - a) + ov[:, :, :3].astype(np.float32) * a).astype(np.uint8)

    # Crisp PIL typography pass (axes, era labels, playhead year pill, optional corr badge)
    pil = Image.fromarray(frame)
    d = ImageDraw.Draw(pil)
    f_era = load_font(FONT_DISPLAY, 17)
    f_axis = load_font(FONT_MONO, 15)
    f_axis_hdr = load_font(FONT_MONO, 13)

    # Era labels along top
    for era in eras:
        ex1 = xs(max(min_year, era["start_year"]))
        ex2 = xs(min(max_year, era["end_year"]))
        if ex2 - ex1 < 85:
            continue
        lbl = era["short_name"].upper()
        tb = d.textbbox((0, 0), lbl, font=f_era)
        d.text((0.5 * (ex1 + ex2) - (tb[2] - tb[0]) / 2, gy0 - 26), lbl, font=f_era, fill=SLATE_400)

    # Left Y-axis (Shorts - Amber)
    d.text((gx0 - 66, gy0 - 26), "SHORTS", font=f_axis_hdr, fill=AMBER_LT)
    for tv in (10, 14, 18, 22):
        yy = ys_sh(tv)
        txt = f'{tv}{unit_suffix}'
        tb = d.textbbox((0, 0), txt, font=f_axis)
        d.text((gx0 - 14 - (tb[2] - tb[0]), yy - 9), txt, font=f_axis, fill=AMBER_LT)

    # Right Y-axis (Socks - Cyan)
    d.text((gx1 + 12, gy0 - 26), "SOCKS", font=f_axis_hdr, fill=CYAN_LT)
    for tv in (0, 4, 8, 12, 16):
        yy = ys_sk(tv)
        txt = f'{tv}{unit_suffix}'
        d.text((gx1 + 14, yy - 9), txt, font=f_axis, fill=CYAN_LT)

    # X-axis year ticks
    year_ticks = [y for y in [1946, 1955, 1965, 1975, 1985, 1995, 2005, 2015, 2026] if min_year <= y <= max_year]
    for yt in year_ticks:
        tx = xs(yt)
        d.line([(tx, gy1), (tx, gy1 + 7)], fill=SLATE_500, width=1)
        s_yt = str(yt)
        tb = d.textbbox((0, 0), s_yt, font=f_axis)
        d.text((tx - (tb[2] - tb[0]) / 2, gy1 + 12), s_yt, font=f_axis, fill=SLATE_400)

    # Neutral White Season Pill on Playhead
    if px_play is not None:
        yr_i = int(round(clamp(reveal_year, min_year, max_year)))
        s_lbl = f"{yr_i}-{str(yr_i + 1)[-2:]}"
        pill_x = max(gx0 + 46, min(gx1 - 46, px_play))
        d.rounded_rectangle([pill_x - 44, gy1 + 32, pill_x + 44, gy1 + 57], radius=6, fill=(241, 245, 249))
        f_pill = load_font(FONT_MONO, 15)
        tb = d.textbbox((0, 0), s_lbl, font=f_pill)
        d.text((pill_x - (tb[2] - tb[0]) / 2, gy1 + 36), s_lbl, font=f_pill, fill=(13, 17, 24))

    # Optional On-Chart Correlation Pill
    if corr_badge:
        f_b = load_font(FONT_MONO, 17)
        tb = d.textbbox((0, 0), corr_badge, font=f_b)
        bw = (tb[2] - tb[0]) + 32
        d.rounded_rectangle([gx0 + 18, gy0 + 16, gx0 + 18 + bw, gy0 + 54], radius=9, fill=(13, 20, 31), outline=(56, 72, 98), width=2)
        d.text((gx0 + 34, gy0 + 25), corr_badge, font=f_b, fill=CYAN_LT)

    frame[:] = np.asarray(pil)


def interp_season(seasons: list[dict], yr_f: float) -> dict:
    """Smooth continuous linear interpolation across the 81 NBA seasons."""
    yr_c = clamp(yr_f, seasons[0]["start_year"], seasons[-1]["start_year"])
    idx0 = int(math.floor(yr_c - seasons[0]["start_year"]))
    idx0 = max(0, min(len(seasons) - 1, idx0))
    idx1 = min(len(seasons) - 1, idx0 + 1)
    f = yr_c - seasons[idx0]["start_year"]
    s0, s1 = seasons[idx0], seasons[idx1]
    return {
        "year_int": int(round(yr_c)),
        "season": f"{int(round(yr_c))}-{str(int(round(yr_c)) + 1)[-2:]}",
        "era": s0["era_id"],
        "shorts_in": s0["trend_in"] + f * (s1["trend_in"] - s0["trend_in"]),
        "sock_in": s0["sock"]["trend_in"] + f * (s1["sock"]["trend_in"] - s0["sock"]["trend_in"]),
        "stripes_pct": s0["sock"]["stripes_pct"] + f * (s1["sock"]["stripes_pct"] - s0["sock"]["stripes_pct"]),
        "tights_pct": s0["sock"]["tights_pct"] + f * (s1["sock"]["tights_pct"] - s0["sock"]["tights_pct"]),
    }


def render_frame(frame_idx: int) -> np.ndarray:
    t = frame_idx / FPS
    manifest = _G["manifest"]
    ds = _G["ds"]
    seasons = ds["seasons"]
    eras = ds["eras"]
    cards = _G["cards"]
    beats = {b["id"]: b for b in manifest["beats"]}

    frame = _G["bg"].copy()
    pil = Image.fromarray(frame)
    d = ImageDraw.Draw(pil)

    # Era lookup
    era_names = {e["id"]: e["name"] for e in eras}

    b1 = beats["act1_hook"]
    b2 = beats["act2_model"]
    b3a = beats["act3_pioneers"]
    b3b = beats["act3_tubesocks"]
    b3c = beats["act3_baggy"]
    b3d = beats["act3_modern"]
    b4a = beats["act4_corr"]
    b4b = beats["act4_leadlag"]
    b5 = beats["act5_fabric_macro"]
    b6 = beats["act6_outro"]

    # ==================== ACT 1: CURIOSITY HOOK & DATA PULL ====================
    if t < b1["end_sec"]:
        u = clamp((t - b1["start_sec"]) / max(0.1, b1["end_sec"] - b1["start_sec"]))
        fade_in = ease_out_cubic(clamp(t / 0.7))
        fade_out = 1.0 - ease_in_out_cubic(clamp((t - (b1["end_sec"] - 0.55)) / 0.55))
        a = fade_in * fade_out

        # Eyebrow pill
        f_eye = load_font(FONT_MONO, 19)
        eye = "A DATA CURIOSITY STUDY  ·  1946–47 TO 2026–27"
        eb = d.textbbox((0, 0), eye, font=f_eye)
        ew = eb[2] - eb[0]
        d.rounded_rectangle([W/2 - ew/2 - 22, 110, W/2 + ew/2 + 22, 148], radius=19, fill=(28, 35, 50), outline=(*AMBER, 160), width=1)
        d.text((W/2 - ew/2, 118), eye, font=f_eye, fill=AMBER_LT)

        # Massive split title
        f_h1 = load_font(FONT_DISPLAY, 118)
        t_pre = "81 YEARS OF "
        t_sh = "NBA SHORTS"
        t_vs = " VS. "
        t_sk = "SOCKS"
        w_pre = d.textbbox((0, 0), t_pre, font=f_h1)[2]
        w_sh = d.textbbox((0, 0), t_sh, font=f_h1)[2]
        w_vs = d.textbbox((0, 0), t_vs, font=f_h1)[2]
        w_sk = d.textbbox((0, 0), t_sk, font=f_h1)[2]
        tx = (W - (w_pre + w_sh + w_vs + w_sk)) / 2
        ty = 178 + int(22 * (1.0 - ease_out_cubic(clamp(t / 0.8))))
        d.text((tx, ty), t_pre, font=f_h1, fill=WHITE)
        d.text((tx + w_pre, ty), t_sh, font=f_h1, fill=AMBER_LT)
        d.text((tx + w_pre + w_sh, ty), t_vs, font=f_h1, fill=SLATE_400)
        d.text((tx + w_pre + w_sh + w_vs, ty), t_sk, font=f_h1, fill=CYAN_LT)

        # Subtitle
        f_sub = load_font(FONT_SANS, 30, index=0)
        sub = "How much did NBA shorts actually change — and did socks move right along with them?"
        sb = d.textbbox((0, 0), sub, font=f_sub)
        d.text(((W - (sb[2] - sb[0])) / 2, 318), sub, font=f_sub, fill=SLATE_200)

        frame[:] = np.asarray(pil)

        # 4 Animated Data-Pull Counter Cards (roll up cleanly starting at t = 2.8s!)
        roll_u = ease_out_cubic(clamp((t - 2.6) / 3.2))
        kpis = [
            ("NBA SEASONS", f"{int(round(81 * roll_u))}", "1946–47 to 2026–27", WHITE),
            ("OFFICIAL PLAYERS", f"{int(round(5480 * roll_u)):,}", "26,252 player-seasons", SLATE_200),
            ("VERIFIED SHORTS", f"{int(round(3698 * roll_u)):,}", "3D pose-corrected", AMBER_LT),
            ("VERIFIED SOCKS", f"{int(round(2428 * roll_u)):,}", "100% 3D tibia-locked", CYAN_LT),
        ]
        card_w, card_h, gap = 360, 148, 28
        sx0 = (W - (4 * card_w + 3 * gap)) // 2
        cy0 = 408
        for i, (k_lbl, k_val, k_sub, k_col) in enumerate(kpis):
            ka = ease_out_cubic(clamp((t - (1.8 + i * 0.25)) / 0.6))
            if ka <= 0.02:
                continue
            cx1 = sx0 + i * (card_w + gap)
            dy = int(20 * (1.0 - ka))
            draw_rounded_box(frame, cx1, cy0 + dy, cx1 + card_w, cy0 + card_h + dy, 16, CARD_BG, CARD_BORDER, 2, 0.94 * ka)
            pil2 = Image.fromarray(frame)
            d2 = ImageDraw.Draw(pil2)
            d2.text((cx1 + 24, cy0 + dy + 20), k_lbl, font=load_font(FONT_MONO, 15), fill=SLATE_400)
            d2.text((cx1 + 24, cy0 + dy + 46), k_val, font=load_font(FONT_MONO, 48), fill=k_col)
            d2.text((cx1 + 24, cy0 + dy + 108), k_sub, font=load_font(FONT_SANS, 17), fill=SLATE_400)
            frame[:] = np.asarray(pil2)

        # Gliding Public-Domain / CC Legends Filmstrip along bottom (seamless edge-to-edge tiling)
        strip_a = ease_out_cubic(clamp((t - 0.8) / 0.9))
        if strip_a > 0.02:
            pil3 = Image.fromarray(frame)
            d3 = ImageDraw.Draw(pil3)
            tw_c, th_c = 205, 295
            spacing = 24
            step_x = tw_c + spacing
            n_c = len(_G["filmstrip_imgs"])
            scroll_x = int(t * 28) % (n_c * step_x)
            for idx_rep in range(n_c * 2):
                idx_c = idx_rep % n_c
                px = 40 + idx_rep * step_x - scroll_x
                py = 615
                if -tw_c - 10 < px < W + 10:
                    d3.rounded_rectangle([px - 3, py - 3, px + tw_c + 3, py + th_c + 52], radius=12, fill=CARD_BG, outline=CARD_BORDER, width=2)
                    pil3.paste(_G["filmstrip_imgs"][idx_c], (px, py))
                    card = cards[idx_c]
                    d3.text((px + 10, py + th_c + 7), card["name"][:18], font=load_font(FONT_SANS, 16), fill=WHITE)
                    d3.text((px + 10, py + th_c + 28), f"{card['season']} · {card['license'][:13]}", font=load_font(FONT_MONO, 12), fill=SLATE_400)
            frame[:] = np.asarray(pil3)

        if a < 0.999:
            frame = (frame.astype(np.float32) * a + _G["bg"].astype(np.float32) * (1.0 - a)).astype(np.uint8)
        return frame

    # ==================== ACT 2: HOW THE 3D CV MODEL & SILHOUETTE WORK ====================
    if t < b2["end_sec"]:
        lt = t - b2["start_sec"]
        dur = b2["end_sec"] - b2["start_sec"]
        fade = ease_out_cubic(clamp(lt / 0.5)) * (1.0 - ease_in_out_cubic(clamp((lt - (dur - 0.5)) / 0.5)))

        # Header
        d.text((84, 52), "01 · COMPUTER-VISION MEASUREMENT PIPELINE", font=load_font(FONT_MONO, 18), fill=CYAN_LT)
        d.text((84, 82), "3D POSE-CORRECTED SEGMENTATION + HEIGHT CALIBRATION", font=load_font(FONT_DISPLAY, 58), fill=WHITE)
        frame[:] = np.asarray(pil)

        # Cycle cleanly through 4 CC/PD showcase icons: Wilt -> Rick Barry -> Jordan -> Tatum
        show_idx_list = [2, 3, 4, 7]
        slot_dur = dur / len(show_idx_list)
        si = min(len(show_idx_list) - 1, int(lt / slot_dur))
        slot_u = clamp((lt - si * slot_dur) / slot_dur)
        card_idx = show_idx_list[si]
        card = cards[card_idx]

        # Left Panel: Player Photo + Real Animated SAM3/Pose Scan
        draw_rounded_box(frame, 84, 168, 990, 995, 20, CARD_BG, CARD_BORDER, 2, 0.96)
        scan_frac = ease_out_cubic(clamp(slot_u / 0.52))
        ov_a = ease_out_cubic(clamp((slot_u - 0.08) / 0.35))
        photo_img = render_photo_with_cv(card, 520, 740, overlay_alpha=ov_a, scan_frac=scan_frac)
        pil2 = Image.fromarray(frame)
        pil2.paste(photo_img, (112, 198))
        d2 = ImageDraw.Draw(pil2)

        # Telemetry column inside left panel (right side of photo)
        tx = 656
        d2.text((tx, 206), card["season"], font=load_font(FONT_MONO, 20), fill=AMBER_LT)
        d2.text((tx, 236), card["name"].upper(), font=load_font(FONT_DISPLAY, 48), fill=WHITE)
        d2.text((tx, 294), f"Official Height: {card['height_display']}", font=load_font(FONT_MONO, 19), fill=SLATE_400)

        # Measured readout boxes
        d2.rounded_rectangle([tx, 344, 962, 444], radius=12, fill=(28, 25, 20), outline=AMBER, width=2)
        d2.text((tx + 18, 358), "SHORTS OUTSEAM (3D)", font=load_font(FONT_MONO, 14), fill=AMBER)
        d2.text((tx + 18, 382), f'{card["shorts_in"]:.1f}"', font=load_font(FONT_MONO, 42), fill=AMBER_LT)

        d2.rounded_rectangle([tx, 464, 962, 564], radius=12, fill=(16, 30, 38), outline=CYAN, width=2)
        d2.text((tx + 18, 478), "SOCK HEIGHT ABOVE ANKLE", font=load_font(FONT_MONO, 14), fill=CYAN)
        d2.text((tx + 18, 502), f'{card["sock_in"]:.1f}"', font=load_font(FONT_MONO, 42), fill=CYAN_LT)

        # Pipeline chips
        chips = [
            ("SAM3.1-Multiplex", "Pixel masks: shorts, sock, shoe", AMBER_LT),
            ("ViTPose+ & RTMW3D-X", "98% shorts / 100% sock 3D lock", CYAN_LT),
            ("Qwen4-35B-A3B Audit", "Excludes blended compression tights", EMERALD),
        ]
        for ci, (ct, cd, cc) in enumerate(chips):
            cy = 602 + ci * 92
            d2.rounded_rectangle([tx, cy, 962, cy + 78], radius=12, fill=(14, 19, 28), outline=CARD_BORDER, width=1)
            d2.text((tx + 16, cy + 12), ct, font=load_font(FONT_MONO, 16), fill=cc)
            d2.text((tx + 16, cy + 40), cd, font=load_font(FONT_SANS, 16), fill=SLATE_200)

        d2.text((112, 954), f"Photo: Wikimedia Commons ({card['license']})", font=load_font(FONT_MONO, 13), fill=SLATE_500)
        frame[:] = np.asarray(pil2)

        # Right Panel: Live Synced 6'6" Basketball Silhouette!
        draw_rounded_box(frame, 1026, 168, 1836, 995, 20, CARD_BG, CARD_BORDER, 2, 0.96)
        pil3 = Image.fromarray(frame)
        d3 = ImageDraw.Draw(pil3)
        d3.text((1060, 198), "LIVE 6'6\" PROPORTION MODEL", font=load_font(FONT_MONO, 17), fill=SLATE_200)
        d3.text((1060, 224), f"{card['name']} ({card['season']})", font=load_font(FONT_DISPLAY, 40), fill=WHITE)
        frame[:] = np.asarray(pil3)

        # Smoothly morph silhouette from previous showcase player into current one
        prev_card = cards[show_idx_list[max(0, si - 1)]]
        m_u = ease_in_out_cubic(clamp(slot_u / 0.28)) if si > 0 else 1.0
        sh_live = prev_card["shorts_in"] + m_u * (card["shorts_in"] - prev_card["shorts_in"])
        sk_live = prev_card["sock_in"] + m_u * (card["sock_in"] - prev_card["sock_in"])
        st_live = 1.0 if int(card["season"][:4]) < 1982 else 0.0
        draw_silhouette(
            frame,
            cx=1431,
            top_y=295,
            height_px=655,
            shorts_in=sh_live,
            sock_in=sk_live,
            stripes_alpha=st_live,
            jersey_num=card["season"][2:4],
            show_brackets=True,
        )

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _G["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 3: 81-YEAR TIME-LAPSE (SILHOUETTE + DUAL-AXIS CHART) ====================
    if t < b3d["end_sec"]:
        # Map exact narration beats -> exact historical seasons!
        if t < b3a["end_sec"]:
            u = ease_in_out_cubic((t - b3a["start_sec"]) / max(0.1, b3a["end_sec"] - b3a["start_sec"]))
            cur_yr = 1946.0 + u * (1964.0 - 1946.0)
        elif t < b3b["end_sec"]:
            u = ease_in_out_cubic((t - b3b["start_sec"]) / max(0.1, b3b["end_sec"] - b3b["start_sec"]))
            cur_yr = 1964.0 + u * (1979.0 - 1964.0)
        elif t < b3c["end_sec"]:
            u = ease_in_out_cubic((t - b3c["start_sec"]) / max(0.1, b3c["end_sec"] - b3c["start_sec"]))
            cur_yr = 1979.0 + u * (2005.0 - 1979.0)
        else:
            u = ease_in_out_cubic((t - b3d["start_sec"]) / max(0.1, b3d["end_sec"] - b3d["start_sec"]))
            cur_yr = 2005.0 + u * (2026.0 - 2005.0)

        fade = ease_out_cubic(clamp((t - b3a["start_sec"]) / 0.5)) * (1.0 - ease_in_out_cubic(clamp((t - (b3d["end_sec"] - 0.5)) / 0.5)))
        st = interp_season(seasons, cur_yr)

        # Header
        d.text((64, 42), "02 · 81 SEASONS OF NBA SHORTS VS. SOCKS (1946–2027)", font=load_font(FONT_MONO, 17), fill=AMBER_LT)
        d.text((64, 70), "WATCH THE SILHOUETTE & DUAL-AXIS CURVES MOVE TOGETHER", font=load_font(FONT_DISPLAY, 52), fill=WHITE)
        frame[:] = np.asarray(pil)

        # Left Silhouette Column (x=64..584)
        draw_rounded_box(frame, 64, 146, 584, 1020, 20, CARD_BG, CARD_BORDER, 2, 0.96)
        pil_s = Image.fromarray(frame)
        ds_p = ImageDraw.Draw(pil_s)
        ds_p.text((94, 170), st["season"], font=load_font(FONT_DISPLAY, 72), fill=WHITE)
        era_str = era_names.get(st["era"], "").upper()
        ds_p.text((94, 248), era_str, font=load_font(FONT_MONO, 15), fill=SLATE_400)
        # Bottom live style indicators
        ds_p.rounded_rectangle([90, 938, 326, 994], radius=10, fill=(14, 19, 28), outline=CARD_BORDER, width=1)
        ds_p.text((106, 948), "STRIPED SOCKS", font=load_font(FONT_MONO, 12), fill=SLATE_400)
        ds_p.text((106, 966), f"{st['stripes_pct']:.0f}%", font=load_font(FONT_MONO, 21), fill=CYAN_LT)

        ds_p.rounded_rectangle([342, 938, 558, 994], radius=10, fill=(14, 19, 28), outline=CARD_BORDER, width=1)
        ds_p.text((358, 948), "FULL TIGHTS", font=load_font(FONT_MONO, 12), fill=SLATE_400)
        ds_p.text((358, 966), f"{st['tights_pct']:.0f}%", font=load_font(FONT_MONO, 21), fill=SLATE_200)
        frame[:] = np.asarray(pil_s)

        draw_silhouette(
            frame,
            cx=324,
            top_y=292,
            height_px=615,
            shorts_in=st["shorts_in"],
            sock_in=st["sock_in"],
            stripes_alpha=clamp(st["stripes_pct"] / 55.0, 0.0, 1.0),
            jersey_num=st["season"][2:4],
            show_brackets=True,
        )

        # Right Dual-Axis Chart Panel (x=612..1856)
        draw_rounded_box(frame, 612, 146, 1856, 1020, 20, CARD_BG, CARD_BORDER, 2, 0.96)
        draw_dual_axis_chart(
            frame,
            rect=(624, 184, 1844, 946),
            seasons=seasons,
            eras=eras,
            min_year=1946,
            max_year=2026,
            reveal_year=cur_yr,
            show_playhead=True,
            show_dots=True,
            corr_badge="1965–2026 Inverse Correlation: r = -0.93" if cur_yr >= 1988 else None,
        )

        # Chart bottom legend strip
        pil_l = Image.fromarray(frame)
        dl = ImageDraw.Draw(pil_l)
        ly = 972
        f_leg = load_font(FONT_MONO, 15)
        dl.rectangle([660, ly + 6, 688, ly + 11], fill=AMBER)
        dl.text((698, ly), "Shorts Trend & 3,698 Points (Left Axis)", font=f_leg, fill=SLATE_200)
        dl.rectangle([1115, ly + 6, 1143, ly + 11], fill=CYAN)
        dl.text((1153, ly), "Sock Trend & 2,428 Points (Right Axis)", font=f_leg, fill=SLATE_200)

        # Dynamic on-chart milestone callout pills neatly stacked on right (zero overlap with left corr badge!)
        if cur_yr >= 1978.0:
            ma = ease_out_cubic(clamp((cur_yr - 1978.0) / 2.5))
            if ma > 0.05:
                dl.rounded_rectangle([1474, 246, 1756, 284], radius=8, fill=(16, 30, 38), outline=CYAN, width=1)
                dl.text((1488, 256), '1978–79 Peak Socks: 10.8"', font=load_font(FONT_MONO, 15), fill=CYAN_LT)
        if cur_yr >= 2004.0:
            ma = ease_out_cubic(clamp((cur_yr - 2004.0) / 2.5))
            if ma > 0.05:
                dl.rounded_rectangle([1474, 294, 1756, 332], radius=8, fill=(32, 25, 16), outline=AMBER, width=1)
                dl.text((1488, 304), '2004–05 Baggy Peak: 18.5"', font=load_font(FONT_MONO, 15), fill=AMBER_LT)

        frame[:] = np.asarray(pil_l)

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _G["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 4: STATISTICAL STRENGTH + 5-YEAR LEAD-LAG SLIDE ====================
    if t < b4b["end_sec"]:
        is_lead = t >= b4b["start_sec"]
        fade = ease_out_cubic(clamp((t - b4a["start_sec"]) / 0.5)) * (1.0 - ease_in_out_cubic(clamp((t - (b4b["end_sec"] - 0.5)) / 0.5)))

        # Compute animated +5-year sock curve slide during Act 4b!
        if not is_lead:
            shift_u = 0.0
            sock_shift = 0.0
            disp_r = -0.934
            disp_raw_r = -0.902
        else:
            lt_b = t - b4b["start_sec"]
            # Begin sliding at ~2.8s into Beat 4b ("Slide the sock curve forward five seasons...")
            shift_u = ease_in_out_cubic(clamp((lt_b - 2.6) / 3.2))
            sock_shift = 5.0 * shift_u
            disp_r = -0.934 + shift_u * (-0.984 - (-0.934))
            disp_raw_r = -0.902 + shift_u * (-0.955 - (-0.902))

        d.text((74, 42), "03 · STATISTICAL FINDINGS (1965–2026)" if not is_lead else "03 · SURPRISE FINDING: SOCKS LEAD SHORTS BY 5 YEARS",
               font=load_font(FONT_MONO, 18), fill=CYAN_LT)
        d.text((74, 72),
               "A REMARKABLY TIGHT INVERSE MIRROR" if not is_lead else "SHIFT SOCKS FORWARD +5 SEASONS — THEY LOCK AT r = -0.98",
               font=load_font(FONT_DISPLAY, 56), fill=WHITE)
        frame[:] = np.asarray(pil)

        # Top 3 Stat Cards
        stat_cards = [
            ("SMOOTHED CORRELATION", f"r = {disp_r:.2f}", "R² = 97% when shifted +5 yrs" if shift_u > 0.5 else "R² = 87% across 62 seasons", CYAN_LT),
            ("RAW ANNUAL MEANS", f"r = {disp_raw_r:.2f}", "Lag +5 yrs raw peak" if shift_u > 0.5 else "Slope: -0.76\" sock per +1\" short", AMBER_LT),
            ("MULTI-YEAR DIFFERENCING", "r = -0.51", "5-yr raw changes (p < 0.02)" if not is_lead else "Socks move first · Shorts follow", EMERALD),
        ]
        cw_s, ch_s, gap_s = 568, 118, 34
        for i, (sl, sv, ss, sc_col) in enumerate(stat_cards):
            cx1 = 74 + i * (cw_s + gap_s)
            draw_rounded_box(frame, cx1, 152, cx1 + cw_s, 152 + ch_s, 14, CARD_BG, sc_col if (i == 0 and shift_u > 0.4) else CARD_BORDER, 2, 0.95)
            p_c = Image.fromarray(frame)
            dc = ImageDraw.Draw(p_c)
            dc.text((cx1 + 22, 166), sl, font=load_font(FONT_MONO, 14), fill=SLATE_400)
            dc.text((cx1 + 22, 190), sv, font=load_font(FONT_MONO, 40), fill=sc_col)
            dc.text((cx1 + 22, 240), ss, font=load_font(FONT_SANS, 16), fill=SLATE_200)
            frame[:] = np.asarray(p_c)

        # Full-Width 1965-2026 Chart
        draw_rounded_box(frame, 74, 294, 1846, 956, 20, CARD_BG, CARD_BORDER, 2, 0.96)
        badge_txt = (
            f"Socks Shifted +{sock_shift:.1f} Yrs -> Trend r = {disp_r:.2f} (Raw {disp_raw_r:.2f})"
            if sock_shift > 0.1
            else "1965–2026 Synchronous (Lag 0): Trend r = -0.93 (Raw -0.90)"
        )
        draw_dual_axis_chart(
            frame,
            rect=(96, 314, 1824, 938),
            seasons=seasons,
            eras=eras,
            min_year=1965,
            max_year=2026,
            reveal_year=2026.0,
            sock_shift_yrs=sock_shift,
            show_ghost_sock=is_lead,
            show_playhead=False,
            show_dots=True,
            corr_badge=badge_txt,
        )

        # Draw animated "+5 YRS ->" horizontal arrows at BOTH the 1978 peak AND the 1998 trough!
        if sock_shift > 0.25:
            pil_a = Image.fromarray(frame)
            da = ImageDraw.Draw(pil_a)
            gx0_4, gw_4 = 172, 1748 - 172
            for ref_yr, ay, lbl_dy in [(1978, 526, -28), (1998, 760, 12)]:
                ax1 = gx0_4 + ((ref_yr - 1965) / 61.0) * gw_4
                ax2 = gx0_4 + ((ref_yr + sock_shift - 1965) / 61.0) * gw_4
                da.line([(ax1, ay), (ax2, ay)], fill=WHITE, width=3)
                da.polygon([(ax2 + 2, ay), (ax2 - 11, ay - 7), (ax2 - 11, ay + 7)], fill=WHITE)
                da.text((ax1 + 8, ay + lbl_dy), f"+{sock_shift:.1f} YRS", font=load_font(FONT_MONO, 16), fill=WHITE)
            frame[:] = np.asarray(pil_a)

        # Bottom Insight Strip
        pil_f = Image.fromarray(frame)
        df = ImageDraw.Draw(pil_f)
        if not is_lead:
            ftxt = "Not just a one-way trend: both curves reversed direction together after 2005 (2005–2026 trend r = -0.70)."
        else:
            ftxt = "Why socks lead: players switch socks overnight, while team shorts wait for multi-year uniform & apparel redesigns."
        fb = df.textbbox((0, 0), ftxt, font=load_font(FONT_SANS, 23))
        df.text(((W - (fb[2] - fb[0])) / 2, 992), ftxt, font=load_font(FONT_SANS, 23), fill=SLATE_200)
        frame[:] = np.asarray(pil_f)

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _G["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 5: CONSERVATION OF LEG FABRIC + MACRO VS INDIVIDUAL ====================
    if t < b5["end_sec"]:
        lt = t - b5["start_sec"]
        dur = b5["end_sec"] - b5["start_sec"]
        fade = ease_out_cubic(clamp(lt / 0.5)) * (1.0 - ease_in_out_cubic(clamp((lt - (dur - 0.5)) / 0.5)))

        d.text((74, 46), "04 · TWO SURPRISING MECHANISMS BEHIND THE MIRROR", font=load_font(FONT_MONO, 18), fill=AMBER_LT)
        d.text((74, 76), "CONSERVATION OF LEG FABRIC  &  MACRO VS. INDIVIDUAL CHOICE", font=load_font(FONT_DISPLAY, 54), fill=WHITE)
        frame[:] = np.asarray(pil)

        # LEFT PANEL: Stacked Decade Fabric Conservation (1970s..2020s)
        draw_rounded_box(frame, 74, 162, 992, 998, 20, CARD_BG, CARD_BORDER, 2, 0.96)
        pil_l = Image.fromarray(frame)
        dl = ImageDraw.Draw(pil_l)
        dl.text((110, 194), "A · CONSERVATION OF TOTAL LEG FABRIC (1965–2026)", font=load_font(FONT_MONO, 17), fill=AMBER_LT)
        dl.text((110, 224), "Shorts + Socks stayed near 22\" for 60 straight years", font=load_font(FONT_SANS, 22), fill=SLATE_200)

        decades = [
            ("1950s*", 11.1, 6.3),
            ("1970s", 11.0, 10.3),
            ("1980s", 12.0, 8.5),
            ("1990s", 16.0, 4.6),
            ("2000s", 18.3, 4.3),
            ("2010s", 18.0, 5.4),
            ("2020s", 16.6, 5.7),
        ]
        by_bot = 865
        by_top = 335
        max_in = 26.0

        def yb(val_in: float) -> int:
            return int(by_bot - (val_in / max_in) * (by_bot - by_top))

        # Horizontal grid + 21.7" average reference line
        for gv in (5, 10, 15, 20, 25):
            gy = yb(gv)
            dl.line([(135, gy), (955, gy)], fill=(38, 48, 66), width=1)
            dl.text((92, gy - 9), f'{gv}"', font=load_font(FONT_MONO, 14), fill=SLATE_500)

        grow_u = ease_out_cubic(clamp((lt - 0.5) / 2.2))
        bw = 78
        gap_b = 34
        bx0 = 165
        for idx_d, (dlbl, sh_v, sk_v) in enumerate(decades):
            bx = bx0 + idx_d * (bw + gap_b)
            bu = ease_out_cubic(clamp((lt - (0.4 + idx_d * 0.18)) / 1.1))
            sk_h = sk_v * bu
            sh_h = sh_v * bu
            y_sk_top = yb(sk_h)
            y_sh_top = yb(sk_h + sh_h)

            is_pre = idx_d == 0
            # Bottom block: Cyan Socks
            if by_bot > y_sk_top + 2:
                dl.rounded_rectangle([bx, y_sk_top, bx + bw, by_bot], radius=4,
                                     fill=(*CYAN, 120) if is_pre else CYAN, outline=CYAN_LT, width=1)
            # Top block: Amber Shorts
            if y_sk_top - 2 > y_sh_top + 2:
                dl.rounded_rectangle([bx, y_sh_top, bx + bw, y_sk_top - 2], radius=4,
                                     fill=(*AMBER, 130) if is_pre else AMBER, outline=AMBER_LT, width=1)

            # Totals above bar
            if bu > 0.7:
                tot_s = f'{sh_v + sk_v:.1f}"'
                tb = dl.textbbox((0, 0), tot_s, font=load_font(FONT_MONO, 16))
                dl.text((bx + bw/2 - (tb[2]-tb[0])/2, y_sh_top - 26), tot_s, font=load_font(FONT_MONO, 16), fill=SLATE_400 if is_pre else WHITE)
            # Decade label below
            lb = dl.textbbox((0, 0), dlbl, font=load_font(FONT_MONO, 15))
            dl.text((bx + bw/2 - (lb[2]-lb[0])/2, by_bot + 14), dlbl, font=load_font(FONT_MONO, 15), fill=SLATE_400)

        # Dashed 21.7" conservation reference line across 1970s-2020s (badge parked cleanly in top header space — zero overlap!)
        if grow_u > 0.35:
            y_ref = yb(21.7)
            for rx in range(268, 955, 16):
                dl.line([(rx, y_ref), (min(955, rx + 9), y_ref)], fill=WHITE, width=2)
            dl.rounded_rectangle([616, 276, 954, 310], radius=7, fill=(13, 17, 24), outline=WHITE, width=1)
            dl.text((630, 284), '1965–2026 Avg: 21.7" (SD 1.1")', font=load_font(FONT_MONO, 15), fill=WHITE)
            dl.line([(930, 310), (930, y_ref)], fill=(226, 232, 240), width=1)

        dl.text((110, 932), "*1950s pioneers preceded the tube-sock boom (total only 17.4\").", font=load_font(FONT_SANS, 16), fill=SLATE_400)
        dl.rectangle([110, 964, 130, 976], fill=AMBER)
        dl.text((138, 960), "Shorts Outseam", font=load_font(FONT_MONO, 14), fill=SLATE_200)
        dl.rectangle([310, 964, 330, 976], fill=CYAN)
        dl.text((338, 960), "Sock Height Above Ankle", font=load_font(FONT_MONO, 14), fill=SLATE_200)
        frame[:] = np.asarray(pil_l)

        # RIGHT PANEL: Macro Era vs. Same-Season Individual Player Correlation
        draw_rounded_box(frame, 1024, 162, 1846, 998, 20, CARD_BG, CARD_BORDER, 2, 0.96)
        pil_r = Image.fromarray(frame)
        dr = ImageDraw.Draw(pil_r)
        dr.text((1060, 194), "B · MACRO WAVE VS. SAME-SEASON INDIVIDUALS", font=load_font(FONT_MONO, 17), fill=CYAN_LT)
        dr.text((1060, 224), "Tested across 2,424 exact paired player-photos", font=load_font(FONT_SANS, 22), fill=SLATE_200)

        bars = [
            ("Macro Era Trend (1965–2026)", "r = -0.93", 0.934, CYAN),
            ("Macro Raw Seasons (1965–2026)", "r = -0.90", 0.902, AMBER),
            ("Within-Season: Transition (1985–2004)", "r = -0.12", 0.118, EMERALD),
            ("Within-Season: All Paired Photos", "r = -0.03", 0.032, SLATE_400),
            ("Within-Season: Modern (2005–2026)", "r =  0.00", 0.004, SLATE_500),
        ]
        # Animate right panel bars as narrator reaches second half of Beat 5 (~6.8s into Beat 5)
        bar_max_w = 680
        for bi, (blbl, bval, bmag, bcol) in enumerate(bars):
            by = 306 + bi * 102
            bu = ease_out_cubic(clamp((lt - (5.8 + bi * 0.25)) / 1.1))
            dr.text((1060, by), blbl, font=load_font(FONT_SANS, 20), fill=WHITE if bi < 2 else SLATE_200)
            dr.text((1710, by), bval, font=load_font(FONT_MONO, 20), fill=bcol)
            # Track
            dr.rounded_rectangle([1060, by + 34, 1060 + bar_max_w, by + 62], radius=8, fill=(24, 31, 44))
            fw = max(8, int(bar_max_w * bmag * bu))
            if bu > 0.02:
                dr.rounded_rectangle([1060, by + 34, 1060 + fw, by + 62], radius=8, fill=bcol)

        # Takeaway summary box
        dr.rounded_rectangle([1060, 826, 1810, 962], radius=14, fill=(14, 19, 28), outline=(56, 72, 98), width=1)
        dr.text((1084, 844), "WHAT THIS PROVES", font=load_font(FONT_MONO, 15), fill=CYAN_LT)
        dr.text((1084, 872), "Individual players don't balance bare skin inch-for-inch.", font=load_font(FONT_SANS, 20), fill=WHITE)
        dr.text((1084, 904), "The mirror is a generational silhouette cycle — led by", font=load_font(FONT_SANS, 20), fill=SLATE_200)
        dr.text((1084, 932), "players' socks first, with team shorts following 5 yrs later.", font=load_font(FONT_SANS, 20), fill=SLATE_200)
        frame[:] = np.asarray(pil_r)

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _G["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 6: TRIPLE-ERA SILHOUETTE OUTRO ====================
    lt = t - b6["start_sec"]
    dur = b6["end_sec"] - b6["start_sec"]
    fade_in = ease_out_cubic(clamp(lt / 0.6))
    fade_out = 1.0 - ease_in_out_cubic(clamp((lt - (dur - 1.1)) / 1.1))
    fade = fade_in * fade_out

    f_h = load_font(FONT_DISPLAY, 76)
    ht = "81 YEARS OF NBA SHORTS & SOCKS"
    hb = d.textbbox((0, 0), ht, font=f_h)
    d.text(((W - (hb[2] - hb[0])) / 2, 62), ht, font=f_h, fill=WHITE)

    sub = "3,698 Shorts  ·  2,428 Socks  ·  1965–2026 Mirror r = -0.93  ·  Socks Lead +5 Yrs (r = -0.98)"
    sb = d.textbbox((0, 0), sub, font=load_font(FONT_MONO, 20))
    d.text(((W - (sb[2] - sb[0])) / 2, 152), sub, font=load_font(FONT_MONO, 20), fill=CYAN_LT)
    frame[:] = np.asarray(pil)

    trio = [
        (430, "1978–79", "TUBE-SOCK PEAK", 10.8, 10.8, 1.0, "78"),
        (960, "2004–05", "BAGGY PEAK", 18.5, 4.1, 0.0, "04"),
        (1490, "2026–27", "MODERN CUT", 16.6, 5.3, 0.0, "26"),
    ]
    for cx, yr_s, era_s, sh_v, sk_v, st_a, jnum in trio:
        draw_rounded_box(frame, cx - 230, 215, cx + 230, 995, 20, CARD_BG, CARD_BORDER, 2, 0.96)
        p_t = Image.fromarray(frame)
        dt_p = ImageDraw.Draw(p_t)
        yb = dt_p.textbbox((0, 0), yr_s, font=load_font(FONT_DISPLAY, 54))
        dt_p.text((cx - (yb[2] - yb[0]) / 2, 236), yr_s, font=load_font(FONT_DISPLAY, 54), fill=WHITE)
        eb = dt_p.textbbox((0, 0), era_s, font=load_font(FONT_MONO, 15))
        dt_p.text((cx - (eb[2] - eb[0]) / 2, 298), era_s, font=load_font(FONT_MONO, 15), fill=AMBER_LT if "BAGGY" in era_s else CYAN_LT)
        frame[:] = np.asarray(p_t)

        draw_silhouette(
            frame,
            cx=cx,
            top_y=342,
            height_px=620,
            shorts_in=sh_v,
            sock_in=sk_v,
            stripes_alpha=st_a,
            jersey_num=jnum,
            show_brackets=True,
        )

    if fade < 0.999:
        frame = (frame.astype(np.float32) * fade).astype(np.uint8)
    return frame


def init_worker(manifest_dict, ds_dict, cards_list):
    _G["manifest"] = manifest_dict
    _G["ds"] = ds_dict
    _G["cards"] = cards_list
    _G["bg"] = make_vignette_bg()
    _G["fonts"] = {}
    # Pre-crop filmstrip thumbnails once per worker
    thumbs = []
    for c in cards_list:
        thumbs.append(render_photo_with_cv(c, 205, 295, overlay_alpha=0.55, scan_frac=1.0))
    _G["filmstrip_imgs"] = thumbs


def render_chunk(args: tuple[int, int, int, str]) -> str:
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
        rgb = render_frame(fi)
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg chunk {chunk_id} failed with rc={rc}")
    return out_seg


def main():
    t0 = time.time()
    manifest = json.loads(AUDIO_MANIFEST.read_text())
    ds = json.loads(DATASET_JSON.read_text())
    cards = build_cc_photo_cards()

    total_sec = float(manifest["total_sec"])
    total_frames = int(math.ceil(total_sec * FPS))
    n_workers = min(12, os.cpu_count() or 8)
    print(f"Rendering {total_frames:,} frames ({total_sec:.2f}s @ {FPS} FPS, {W}x{H}) across {n_workers} workers...", flush=True)
    print(f"  Loaded {len(cards)} Public Domain / CC NBA player photo overlays.", flush=True)

    with tempfile.TemporaryDirectory(prefix="nba_video_chunks_") as td:
        td_p = Path(td)
        chunk_size = math.ceil(total_frames / n_workers)
        tasks = []
        for ci in range(n_workers):
            fs = ci * chunk_size
            fe = min(total_frames, (ci + 1) * chunk_size)
            if fs < fe:
                tasks.append((ci, fs, fe, str(td_p / f"seg_{ci:02d}.mp4")))

        with ProcessPoolExecutor(
            max_workers=len(tasks),
            initializer=init_worker,
            initargs=(manifest, ds, cards),
        ) as ex:
            seg_files = list(ex.map(render_chunk, tasks))

        dt_ren = time.time() - t0
        print(f"  Rendered all {total_frames:,} frames in {dt_ren:.1f}s ({total_frames/max(0.1,dt_ren):.1f} fps effective)!", flush=True)

        # Concatenate video chunks losslessly + mux AAC 192k stereo audio with faststart
        concat_txt = td_p / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in seg_files))

        OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
        mux_cmd = [
            "ffmpeg", "-y", "-loglevel", "warning",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-i", manifest["wav_path"],
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            "-shortest",
            str(OUT_MP4),
        ]
        subprocess.run(mux_cmd, check=True)

    sz_mb = OUT_MP4.stat().st_size / 1e6
    print(f"\nVIDEO COMPLETE in {time.time()-t0:.1f}s -> {OUT_MP4} ({sz_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
