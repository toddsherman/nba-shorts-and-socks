"""
Native 9:16 Vertical YouTube Short / Reel Renderer (1080x1920 @ 60 FPS):
"81 Years of NBA Shorts vs. Socks" — Phone-Legibility Edition.

Narrated in Todd Sherman's locally-cloned studio voice (Qwen3-TTS-12Hz-1.7B-Base,
59.03s total runtime), frame-synced via local Parakeet-TDT-0.6B-v3 token timestamps.

Design Principles (Mobile / Phone-Screen First):
  - All critical visual content inside YouTube Shorts / Reels safe zone (y = 110..1670).
  - Bold/Heavy variable SFNSMono + Helvetica Neue Bold + DIN Condensed Bold typography.
  - Minimum body/label font >= 24px (subtle Wikimedia attribution >= 18px).
  - Section titles 80–118px, KPI numbers 52–72px, chart ticks 24–25px, bold 6px+14px curves,
    bigger scatter points (r=3 / r=5), and 34–38px silhouette dimension callouts.
  - Strictly Public Domain / Wikimedia Commons CC photographs (18 visually-verified legends).

Output: exports/nba_shorts_vs_socks_vertical_short.mp4
"""
import argparse
import json
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_story_video as rsv

W, H = 1080, 1920
FPS = 60

OUT_MP4 = Path("exports/nba_shorts_vs_socks_vertical_short.mp4")
AUDIO_MANIFEST = Path("exports/_short_audio_manifest.json")
DATASET_JSON = Path("web/public/data/nba_shorts_dataset.json")
DB_PATH = Path("data/v3_cache.sqlite")

FONT_DISPLAY = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"
FONT_SANS = "/System/Library/Fonts/HelveticaNeue.ttc"
FONT_MONO = "/System/Library/Fonts/SFNSMono.ttf"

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

# Short, scannable phone-friendly era badge labels for Act 3
ERA_BADGE_MAP = {
    "satin_pioneers": "EARLY SATIN ERA",
    "classic_short": "SHORT-SHORTS ERA",
    "showtime_transition": "80s CROSSOVER",
    "fab_five_shift": "90s BAGGY SHIFT",
    "peak_baggy": "PEAK BAGGY ERA",
    "modern_athletic": "MODERN REVERSAL",
}

# Monotonic C1 year curve for s4_flip (0..10.03s):
#   0.00s -> 1979.0 | 2.30s -> 1988.5 ("late eighties, curves crossed")
#   5.55s -> 2004.5 ("by two thousand four") | 7.50s -> 2005.5 ("socks retreated to ankle")
#   9.55s -> 2026.0 ("Since then, both reversed.") | 10.50s -> 2026.0
_S4_PCHIP = PchipInterpolator(
    [0.0, 2.30, 5.55, 7.50, 9.55, 10.50],
    [1979.0, 1988.5, 2004.5, 2005.5, 2026.0, 2026.0],
)

_VG = {}


def f_display(size: int) -> ImageFont.FreeTypeFont:
    key = ("disp", size)
    cache = _VG.setdefault("fonts", {})
    if key not in cache:
        cache[key] = ImageFont.truetype(FONT_DISPLAY, size, index=0)
    return cache[key]


def f_sans(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    # HelveticaNeue.ttc: index 1 = Bold, index 10 = Medium
    idx = 1 if bold else 10
    key = ("sans", size, idx)
    cache = _VG.setdefault("fonts", {})
    if key not in cache:
        cache[key] = ImageFont.truetype(FONT_SANS, size, index=idx)
    return cache[key]


def f_mono(size: int, weight: str = "Bold") -> ImageFont.FreeTypeFont:
    # SFNSMono.ttf defaults to Light unless set_variation_by_name is applied!
    key = ("mono", size, weight)
    cache = _VG.setdefault("fonts", {})
    if key not in cache:
        f = ImageFont.truetype(FONT_MONO, size, index=0)
        try:
            f.set_variation_by_name(weight)
        except Exception:
            pass
        cache[key] = f
    return cache[key]


def text_size(d: ImageDraw.ImageDraw, txt: str, font: ImageFont.FreeTypeFont) -> tuple[int, int, int, int]:
    tb = d.textbbox((0, 0), txt, font=font)
    return tb[2] - tb[0], tb[3] - tb[1], tb[0], tb[1]


def draw_centered_text(
    d: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    txt: str,
    font: ImageFont.FreeTypeFont,
    fill,
):
    w, h, bx, by = text_size(d, txt, font)
    d.text((cx - bx - w / 2.0, cy - by - h / 2.0), txt, font=font, fill=fill)


def draw_pill(
    d: ImageDraw.ImageDraw,
    x: float,
    y: float,
    txt: str,
    font: ImageFont.FreeTypeFont,
    fill_bg,
    fill_txt,
    outline=None,
    pad_x: int = 18,
    pad_y: int = 10,
    radius: int = 10,
    width: int = 2,
    centered_x: bool = False,
    centered_y: bool = False,
) -> tuple[int, int, int, int]:
    tw, th, bx, by = text_size(d, txt, font)
    pw = tw + 2 * pad_x
    ph = th + 2 * pad_y
    x0 = int(round(x - pw / 2.0)) if centered_x else int(round(x))
    y0 = int(round(y - ph / 2.0)) if centered_y else int(round(y))
    x1, y1 = x0 + int(pw), y0 + int(ph)
    d.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill_bg, outline=outline, width=width if outline else 0)
    d.text((x0 + pad_x - bx, y0 + pad_y - by), txt, font=font, fill=fill_txt)
    return (x0, y0, x1, y1)


def make_vertical_bg() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W * 0.50) / (W * 0.72)
    dy = (yy - H * 0.30) / (H * 0.65)
    glow = np.exp(-(dx * dx + dy * dy) * 1.25)
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:, :, 0] = BG_HEX[0] + 11.0 * glow
    img[:, :, 1] = BG_HEX[1] + 14.0 * glow
    img[:, :, 2] = BG_HEX[2] + 22.0 * glow
    return np.clip(img, 0, 255).astype(np.uint8)


def build_montage_cards() -> list[dict]:
    """
    18 visually-verified, strictly Public Domain / Wikimedia Commons CC
    NBA legends spanning 1948–2024 for the rapid full-screen CV opening montage.
    """
    conn = sqlite3.connect(str(DB_PATH))
    picks = [
        ("1948-49", "George Mikan", None),
        ("1962-63", "Bill Russell", None),
        ("1970-71", "Wilt Chamberlain", None),
        ("1970-71", "Jerry West", None),
        ("1975-76", "Rick Barry", None),
        ("1984-85", "Michael Jordan", None),
        ("1986-87", "Kareem Abdul-Jabbar", None),
        ("1987-88", "Michael Jordan", "michael_jordan_0e72b324b7"),
        ("2006-07", "Kobe Bryant", None),
        ("2006-07", "Dirk Nowitzki", None),
        ("2008-09", "Kevin Garnett", None),
        ("2008-09", "Allen Iverson", None),
        ("2010-11", "Stephen Curry", None),
        ("2012-13", "Tim Duncan", None),
        ("2012-13", "Kevin Durant", "kevin_durant_76c325edcb"),
        ("2013-14", "Chris Paul", None),
        ("2021-22", "Jayson Tatum", "jayson_tatum_v2_fd3392ab0b"),
        ("2023-24", "LeBron James", None),
    ]
    cards = []
    for seas, nm, path_hint in picks:
        rows = conn.execute("""
            SELECT v.local_path, v.record_json, s.passed, s.result_json
            FROM verified_obs v
            LEFT JOIN sock_measurements s ON v.obs_key = s.obs_key
            WHERE v.season = ? AND v.player_name = ?
        """, (seas, nm)).fetchall()
        best = None
        for lp, rj, sp, sj in rows:
            if not sp or not Path(lp).exists():
                continue
            if path_hint and path_hint not in lp:
                continue
            rec = json.loads(rj)
            lic = rec.get("license") or ""
            if not any(x in lic for x in ["CC", "Public domain"]):
                continue
            m = rec["measurement"]
            sm = json.loads(sj)
            with Image.open(lp) as im:
                W0, H0 = im.size
            cb = m["overlay"]["crop_box_1000"]
            ch = (cb[3] - cb[1]) * H0 / 1000.0
            if best is None or ch > best[0]:
                best = (ch, {
                    "season": seas,
                    "name": nm,
                    "height_display": rec.get("height_display", ""),
                    "shorts_in": float(m["outseam_in"]),
                    "sock_in": float(sm["sock_height_in"]),
                    "license": lic,
                    "local_path": lp,
                    "crop_box_1000": cb,
                    "shorts_poly_1000": m["overlay"].get("shorts_polygon_1000", []),
                    "joints_1000": m["overlay"].get("joints_1000", {}),
                    "sock_polys_1000": sm.get("overlay", {}).get("sock_polygons_1000", []),
                })
        if best:
            cards.append(best[1])
    conn.close()
    return cards


def short_license_label(lic: str) -> str:
    if "Public domain" in lic:
        return "Public Domain"
    if "CC0" in lic:
        return "CC0"
    if "CC BY-SA" in lic:
        return "CC BY-SA"
    if "CC BY" in lic:
        return "CC BY"
    return lic[:16]


def render_fullscreen_cv_card(card: dict) -> np.ndarray:
    """
    Edge-to-edge 1080x1920 full-screen portrait frame of an NBA legend with:
      - Blurred dark full-bleed background fill
      - Razor-sharp full-body portrait centered cleanly between top banner and bottom HUD
      - Bold glowing Amber SAM 3.1 shorts mask + Cyan SAM 3.1 sock masks + 3D pose skeleton
      - Top & bottom dark gradient scrims for crisp mobile HUD readability
    """
    im = Image.open(card["local_path"]).convert("RGB")
    W0, H0 = im.size
    cb = card["crop_box_1000"]

    cw0 = (cb[2] - cb[0]) * W0 / 1000.0
    ch0 = (cb[3] - cb[1]) * H0 / 1000.0
    x0 = max(0, int(cb[0] * W0 / 1000.0 - 0.24 * cw0))
    y0 = max(0, int(cb[1] * H0 / 1000.0 - 0.10 * ch0))
    x1 = min(W0, int(cb[2] * W0 / 1000.0 + 0.24 * cw0))
    y1 = min(H0, int(cb[3] * H0 / 1000.0 + 0.10 * ch0))
    crop = im.crop((x0, y0, x1, y1))
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)

    # 1. Full-bleed blurred backdrop
    sc_bg = max(W / cw, H / ch)
    bg_w, bg_h = max(W, int(cw * sc_bg)), max(H, int(ch * sc_bg))
    bg_im = crop.resize((bg_w, bg_h), Image.Resampling.BILINEAR)
    bx0, by0 = (bg_w - W) // 2, (bg_h - H) // 2
    bg_im = bg_im.crop((bx0, by0, bx0 + W, by0 + H)).filter(ImageFilter.GaussianBlur(radius=22))
    bg_arr = (np.asarray(bg_im, dtype=np.float32) * 0.32).astype(np.uint8)
    canvas = Image.fromarray(bg_arr).convert("RGBA")

    # 2. Sharp foreground player framing (fits cleanly in y=268..1372 between top title & bottom HUD)
    stage_w, stage_h = W, 1110
    sc = min(stage_w / cw, stage_h / ch)
    nw, nh = max(1, int(cw * sc)), max(1, int(ch * sc))
    fg_im = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (W - nw) // 2
    oy = 266 + (stage_h - nh) // 2
    canvas.paste(fg_im, (ox, oy))

    def map_pt(p1000):
        return (ox + (p1000[0] * W0 / 1000.0 - x0) * sc, oy + (p1000[1] * H0 / 1000.0 - y0) * sc)

    # 3. Bold glowing CV overlays
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p_tl = map_pt((cb[0], cb[1]))
    p_br = map_pt((cb[2], cb[3]))
    rx0, ry0 = max(24, int(p_tl[0]) - 18), max(268, int(p_tl[1]) - 14)
    rx1, ry1 = min(W - 24, int(p_br[0]) + 18), min(1366, int(p_br[1]) + 14)
    clen = 46
    c_ret = (248, 250, 252, 175)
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
        d.polygon(pts, fill=(*AMBER, 112), outline=(*AMBER_LT, 255))
        for i in range(len(pts)):
            d.line([pts[i], pts[(i + 1) % len(pts)]], fill=(*AMBER_LT, 255), width=7)

    for kpoly in (card.get("sock_polys_1000") or []):
        if len(kpoly) >= 3:
            pts = [map_pt(p) for p in kpoly]
            d.polygon(pts, fill=(*CYAN, 124), outline=(*CYAN_LT, 255))
            for i in range(len(pts)):
                d.line([pts[i], pts[(i + 1) % len(pts)]], fill=(*CYAN_LT, 255), width=7)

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
            d.line([map_pt(jmap[a]), map_pt(jmap[b])], fill=(248, 250, 252, 210), width=5)
    for jk, jv in jmap.items():
        px, py = map_pt(jv)
        col = AMBER_LT if ("hip" in jk or "knee" in jk) else (CYAN_LT if "ankle" in jk else WHITE)
        d.ellipse((px - 9, py - 9, px + 9, py + 9), fill=(*col, 252), outline=(10, 14, 22, 245), width=3)

    canvas = Image.alpha_composite(canvas, ov).convert("RGB")
    arr = np.asarray(canvas, dtype=np.float32)

    # 4. Cinematic top & bottom gradient scrims
    yy = np.arange(H, dtype=np.float32)[:, None]
    top_scrim = np.clip((410.0 - yy) / 410.0, 0.0, 1.0) ** 1.40 * 0.82
    bot_scrim = np.clip((yy - 1270.0) / 440.0, 0.0, 1.0) ** 1.30 * 0.88
    keep = (1.0 - np.maximum(top_scrim, bot_scrim))[:, :, None]
    arr = arr * keep + np.array([10.0, 14.0, 22.0], dtype=np.float32) * (1.0 - keep)
    return np.clip(arr, 0, 255).astype(np.uint8)


def draw_phone_silhouette(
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
    bracket_val_px: int = 38,
    bracket_lbl_px: int = 24,
    alpha: float = 1.0,
):
    """
    2x-supersampled 6'6" (78") basketball player silhouette tailored for phone screens:
      - Bold dimension brackets with 34–42px Heavy mono readouts & 22–24px Bold labels
      - Crisp dashed anatomical knee line (53.5") with non-overlapping KNEE tag
      - Live-animated Amber Shorts + Cyan Socks with historical 1970s stripes
    """
    if alpha <= 0.01:
        return
    S = 2
    pad_x = max(300, int(height_px * 0.64))
    pad_y = 32
    bw = int(pad_x * 2)
    bh = int(height_px + pad_y * 2)
    ov = Image.new("RGBA", (bw * S, bh * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    ox = pad_x * S
    oy = pad_y * S
    sc = (height_px * S) / 78.0

    def pt(x_in: float, y_in: float):
        return (ox + x_in * sc, oy + y_in * sc)

    body_col = (46, 56, 74, 255)
    body_edge = (106, 124, 154, 230)
    skin_col = (60, 72, 96, 255)

    # 1. Head & Neck
    d.ellipse([pt(-4.1, 0.5), pt(4.1, 9.8)], fill=body_col, outline=body_edge, width=3)
    d.rectangle([pt(-2.1, 9.2), pt(2.1, 13.2)], fill=body_col)

    # 2. Arms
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
        d.ellipse([pt(sgn * 10.2 - 1.5, 36.8), pt(sgn * 10.2 + 1.5, 40.2)], fill=skin_col, outline=body_edge, width=2)

    # 3. Jersey Torso
    torso_poly = [
        pt(-7.8, 13.4), pt(7.8, 13.4),
        pt(6.6, 32.0), pt(-6.6, 32.0),
    ]
    d.polygon(torso_poly, fill=(32, 41, 58, 255), outline=(116, 136, 170, 235))
    d.arc([pt(-3.2, 11.2), pt(3.2, 17.2)], start=15, end=165, fill=(148, 163, 184, 220), width=4)

    f_num = f_display(max(24, int(10.0 * sc)))
    tw_n, th_n, bx_n, by_n = text_size(d, jersey_num, f_num)
    d.text((ox - bx_n - tw_n / 2.0, oy + 21.5 * sc - by_n - th_n / 2.0), jersey_num, font=f_num, fill=(176, 190, 210, 185))

    # 4. Bare Legs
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

    # 5. Sneakers
    for sgn in (-1, 1):
        shoe_poly = [
            pt(sgn * 2.0, 72.2),
            pt(sgn * 5.0, 72.2),
            pt(sgn * 6.6, 75.8),
            pt(sgn * 6.6, 77.8),
            pt(sgn * 1.5, 77.8),
            pt(sgn * 1.6, 75.0),
        ]
        d.polygon(shoe_poly, fill=(226, 232, 240, 240), outline=(100, 116, 139, 255))
        d.line([pt(sgn * 1.6, 76.7), pt(sgn * 6.5, 76.7)], fill=(71, 85, 105, 255), width=3)

    # 6. Animated Cyan Socks
    sock_h = clamp(sock_in, 1.0, 17.5)
    sock_top_y = 72.6 - sock_h
    sock_bot_y = 73.0
    for sgn in (-1, 1):
        top_w_in = 1.6 + 0.025 * sock_h
        top_w_out = 4.9 + 0.045 * sock_h
        sock_poly = [
            pt(sgn * top_w_in, sock_top_y),
            pt(sgn * top_w_out, sock_top_y),
            pt(sgn * 5.0, sock_bot_y),
            pt(sgn * 2.1, sock_bot_y),
        ]
        d.polygon(sock_poly, fill=(*CYAN, 238), outline=(*CYAN_LT, 255))
        if stripes_alpha > 0.08 and sock_h >= 5.0:
            st_a = int(235 * clamp(stripes_alpha))
            for k, dy in enumerate([1.1, 2.2, 3.3]):
                sy = sock_top_y + dy
                if sy < sock_bot_y - 0.8:
                    col_st = (248, 250, 252, st_a) if k != 1 else (245, 158, 11, st_a)
                    d.line([pt(sgn * (top_w_in + 0.15), sy), pt(sgn * (top_w_out - 0.1), sy)], fill=col_st, width=max(4, int(0.60 * sc)))
        d.line([pt(sgn * top_w_in, sock_top_y), pt(sgn * top_w_out, sock_top_y)], fill=(255, 255, 255, 240), width=4)

    # 7. Animated Amber Shorts
    sh_len = clamp(shorts_in, 8.5, 23.0)
    waist_y = 31.5
    hem_y = waist_y + sh_len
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
    d.polygon(shorts_poly, fill=(*AMBER, 235), outline=(*AMBER_LT, 255))
    d.rectangle([pt(-6.6, waist_y), pt(6.6, waist_y + 1.6)], fill=(251, 191, 36, 250), outline=(254, 243, 199, 210), width=2)
    for sgn in (-1, 1):
        d.line([pt(sgn * 6.2, waist_y + 1.6), pt(sgn * (out_w - 0.4), hem_y)], fill=(254, 243, 199, 145), width=4)

    # 8. Dashed Knee Reference Line (y = 53.5")
    ky = oy + 53.5 * sc
    kx_span = 11.5 * sc if show_brackets else 12.2 * sc
    for x_seg in range(int(ox - kx_span), int(ox + kx_span), 20):
        d.line([(x_seg, ky), (min(int(ox + kx_span), x_seg + 12), ky)], fill=(226, 232, 240, 165), width=4)

    bx_offset = (out_w + 4.4) * sc
    if show_knee_label:
        f_kn = f_mono(max(20, bracket_lbl_px - 2) * S, "Bold")
        tw_k, th_k, bx_k, by_k = text_size(d, "KNEE", f_kn)
        kx_lbl = (ox + bx_offset + 22) if show_brackets else (ox + 12.6 * sc)
        d.text((kx_lbl - bx_k, ky - by_k - th_k / 2.0), "KNEE", font=f_kn, fill=(176, 194, 218, 225))

    # 9. Bold Phone-Readable Dimension Brackets & Readouts
    if show_brackets:
        f_val = f_mono(bracket_val_px * S, "Heavy")
        f_lbl = f_mono(bracket_lbl_px * S, "Bold")

        # Left bracket: Shorts Outseam
        bx_l = ox - bx_offset
        wy_px = oy + waist_y * sc
        hy_px = oy + hem_y * sc
        d.line([(bx_l, wy_px), (bx_l, hy_px)], fill=(*AMBER_LT, 250), width=5)
        d.line([(bx_l - 12, wy_px), (bx_l + 12, wy_px)], fill=(*AMBER_LT, 250), width=5)
        d.line([(bx_l - 12, hy_px), (bx_l + 12, hy_px)], fill=(*AMBER_LT, 250), width=5)

        s_txt = f'{shorts_in:.1f}"'
        sw_t, sh_t, sbx, sby = text_size(d, s_txt, f_val)
        lw_t, lh_t, lbx, lby = text_size(d, "SHORTS", f_lbl)
        mid_sy = 0.5 * (wy_px + hy_px)
        d.text((bx_l - 24 - sw_t - sbx, mid_sy - sh_t - 6 - sby), s_txt, font=f_val, fill=(*AMBER_LT, 255))
        d.text((bx_l - 24 - lw_t - lbx, mid_sy + 14 - lby), "SHORTS", font=f_lbl, fill=(*AMBER, 240))

        # Right bracket: Sock Height
        bx_r = ox + bx_offset
        sy_top = oy + sock_top_y * sc
        sy_bot = oy + 72.6 * sc
        d.line([(bx_r, sy_top), (bx_r, sy_bot)], fill=(*CYAN_LT, 250), width=5)
        d.line([(bx_r - 12, sy_top), (bx_r + 12, sy_top)], fill=(*CYAN_LT, 250), width=5)
        d.line([(bx_r - 12, sy_bot), (bx_r + 12, sy_bot)], fill=(*CYAN_LT, 250), width=5)

        k_txt = f'{sock_in:.1f}"'
        kw_t, kh_t, kbx, kby = text_size(d, k_txt, f_val)
        _, _, klbx, klby = text_size(d, "SOCKS", f_lbl)
        # Keep label centered on bracket, clamped cleanly away from KNEE label & bottom edge
        mid_ky = max(ky + 54 * S, min(sy_bot - 18 * S, 0.5 * (sy_top + sy_bot)))
        d.text((bx_r + 24 - kbx, mid_ky - kh_t - 6 - kby), k_txt, font=f_val, fill=(*CYAN_LT, 255))
        d.text((bx_r + 24 - klbx, mid_ky + 14 - klby), "SOCKS", font=f_lbl, fill=(*CYAN, 240))

    small = ov.resize((bw, bh), Image.Resampling.LANCZOS)
    if alpha < 0.999:
        r, g, b, a = small.split()
        a = a.point(lambda p: int(p * alpha))
        small = Image.merge("RGBA", (r, g, b, a))

    pil_dst = Image.fromarray(target_rgb)
    pil_dst.paste(small, (int(round(cx - pad_x)), int(round(top_y - pad_y))), small)
    target_rgb[:] = np.asarray(pil_dst)


def draw_vertical_dual_chart(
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
    """
    Phone-optimized Dual-Axis Mirror Chart:
      - 24–25px Bold mono axis ticks & headers
      - Thicker trend curves (6px crisp core + 14px glow)
      - Larger scatter dots (r=3 normal, r=5 selected)
      - Larger 24px Bold white playhead season pill
    Returns geometry dict (gx0, gy0, gx1, gy1, gw, gh, xs, ys_sh, ys_sk) for exact callouts.
    """
    x0, y0, x1, y1 = rect
    pad_l, pad_r, pad_t = 88, 84, 54
    pad_b = 58 if show_playhead else 56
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
        bh = max(4, int((s["n_players"] / max_n) * 38))
        is_sel = show_playhead and abs(yr - reveal_year) < 0.55
        col = (226, 232, 240, 160) if is_sel else (56, 189, 248, 40)
        cv2.rectangle(ov, (bx - 2, gy1 - bh), (bx + 2, gy1), col, -1)

    # 4. Individual Scatter Clouds (r = 3 normal, r = 5 selected)
    if show_dots:
        for s_idx, s in enumerate(seasons):
            yr = s["start_year"]
            if yr < min_year or yr > max_year or yr > reveal_year + 0.25:
                continue
            is_sel = show_playhead and abs(yr - reveal_year) < 0.65
            rad = 5 if is_sel else 3
            c_sh = (*AMBER_LT, 245) if is_sel else (*AMBER, 68)
            c_sk = (*CYAN_LT, 245) if is_sel else (*CYAN, 74)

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

    # 5. Bold Smooth Curves (14px outer glow + 6px crisp bright core)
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

    # 7. Crisp Phone-Readable Axes, Year Ticks, Playhead Pill & Optional Correlation Badge
    pil = Image.fromarray(frame)
    d = ImageDraw.Draw(pil)
    f_axis = f_mono(25, "Bold")
    f_hdr = f_mono(24, "Bold")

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

    # Compute playhead pill position first so overlapping X-axis year ticks yield cleanly
    pill_x = None
    if px_play is not None:
        pill_x = max(gx0 + 76, min(gx1 - 76, px_play))

    # Well-spaced 24px Bold year ticks (skip ticks that would collide with gliding playhead pill!)
    if min_year == 1965:
        year_ticks = [1965, 1980, 1995, 2010, 2026]
    else:
        year_ticks = [1946, 1965, 1985, 2005, 2026]
    f_yr = f_mono(24, "Bold")
    for yt in year_ticks:
        tx = xs(yt)
        d.line([(tx, gy1), (tx, gy1 + 9)], fill=SLATE_400, width=2)
        if pill_x is not None and abs(tx - pill_x) < 114:
            continue
        draw_centered_text(d, tx, gy1 + 29, str(yt), f_yr, SLATE_400)

    # Crisp 24px Bold white playhead pill cleanly hovering along X-axis
    if pill_x is not None:
        yr_i = int(round(clamp(reveal_year, min_year, max_year)))
        s_lbl = f"{yr_i}-{str(yr_i + 1)[-2:]}"
        draw_pill(
            d, pill_x, gy1 + 28, s_lbl, f_mono(24, "Heavy"),
            fill_bg=(248, 250, 252), fill_txt=(11, 15, 23),
            outline=(11, 15, 23), pad_x=16, pad_y=8, radius=10, width=3,
            centered_x=True, centered_y=True,
        )

    if corr_badge:
        draw_pill(
            d, gx0 + 14, gy0 + 14, corr_badge, f_mono(24, "Bold"),
            fill_bg=(13, 21, 34), fill_txt=CYAN_LT,
            outline=CYAN, pad_x=16, pad_y=9, radius=10, width=2,
        )

    frame[:] = np.asarray(pil)
    return {
        "gx0": gx0, "gy0": gy0, "gx1": gx1, "gy1": gy1,
        "gw": gw, "gh": gh, "xs": xs, "ys_sh": ys_sh, "ys_sk": ys_sk,
    }


def render_v_frame(frame_idx: int) -> np.ndarray:
    t = frame_idx / FPS
    manifest = _VG["manifest"]
    ds = _VG["ds"]
    seasons = ds["seasons"]
    eras = ds["eras"]
    montage_cards = _VG["montage_cards"]
    montage_imgs = _VG["montage_imgs"]
    beats = {b["id"]: b for b in manifest["beats"]}

    b1 = beats["s1_hook"]
    b2 = beats["s2_models"]
    b3 = beats["s3_rise"]
    b4 = beats["s4_flip"]
    b5 = beats["s5_mirror"]
    b6 = beats["s6_fabric"]
    b7 = beats["s7_outro"]

    # ==================== ACT 1: FULL-SCREEN RAPID-FIRE CV PLAYER MONTAGE ====================
    if t < b1["end_sec"]:
        dur = b1["end_sec"] - b1["start_sec"]
        n_cards = len(montage_cards)
        slot_dur = dur / max(1, n_cards)
        ci = min(n_cards - 1, int(t / slot_dur))
        slot_u = clamp((t - ci * slot_dur) / slot_dur)
        card = montage_cards[ci]

        base = montage_imgs[ci]
        z = 1.0 + 0.032 * ease_out_cubic(slot_u)
        if z > 1.001:
            zw, zh = int(W / z), int(H / z)
            zx0, zy0 = (W - zw) // 2, (H - zh) // 2
            frame = cv2.resize(base[zy0:zy0 + zh, zx0:zx0 + zw], (W, H), interpolation=cv2.INTER_LINEAR)
        else:
            frame = base.copy()

        # Subtle kinetic flash pulse on each player cut
        if slot_u < 0.14:
            fl = (1.0 - slot_u / 0.14) * 0.20
            frame = np.clip(frame.astype(np.float32) * (1.0 - fl) + 255.0 * fl, 0, 255).astype(np.uint8)

        # Animated cyan CV scan beam
        scan_y = int(280 + ease_out_cubic(slot_u) * 1070)
        if 280 <= scan_y <= 1360:
            s_ov = frame[max(0, scan_y - 3):min(H, scan_y + 3), :, :].astype(np.float32)
            frame[max(0, scan_y - 3):min(H, scan_y + 3), :, :] = np.clip(s_ov * 0.50 + np.array([56, 211, 248]) * 0.50, 0, 255).astype(np.uint8)

        pil = Image.fromarray(frame)
        d = ImageDraw.Draw(pil)

        # Top Bold Safe-Zone Banner (y = 112..292)
        draw_pill(
            d, W / 2.0, 134, "81 NBA SEASONS  ·  1946–2027", f_mono(24, "Bold"),
            fill_bg=(11, 18, 30), fill_txt=CYAN_LT, outline=CYAN,
            pad_x=24, pad_y=10, radius=22, width=2, centered_x=True, centered_y=True,
        )

        # Giant punchy title with crisp drop shadow
        fh1 = f_display(124)
        p1, p2, p3 = "NBA SHORTS ", "VS. ", "SOCKS"
        w1 = d.textbbox((0, 0), p1, font=fh1)[2]
        w2 = d.textbbox((0, 0), p2, font=fh1)[2]
        w3 = d.textbbox((0, 0), p3, font=fh1)[2]
        tx0 = (W - (w1 + w2 + w3)) / 2.0
        ty0 = 176
        for dx, dy in [(0, 5), (4, 4), (-3, 4)]:
            d.text((tx0 + dx, ty0 + dy), p1 + p2 + p3, font=fh1, fill=(7, 10, 16))
        d.text((tx0, ty0), p1, font=fh1, fill=AMBER_LT)
        d.text((tx0 + w1, ty0), p2, font=fh1, fill=WHITE)
        d.text((tx0 + w1 + w2, ty0), p3, font=fh1, fill=CYAN_LT)
        frame[:] = np.asarray(pil)

        # Bottom Live Telemetry HUD Glass Card (y = 1384..1668 — Shorts safe zone!)
        rsv.draw_rounded_box(frame, 36, 1384, 1044, 1668, 24, (11, 16, 26), (62, 82, 114), 3, 0.92)
        ph = Image.fromarray(frame)
        dh = ImageDraw.Draw(ph)

        # Progress strip across top of HUD card
        prog = (ci + slot_u) / max(1, n_cards)
        dh.rounded_rectangle([64, 1406, 1016, 1416], radius=5, fill=(30, 41, 59))
        dh.rounded_rectangle([64, 1406, max(78, int(64 + 952 * prog)), 1416], radius=5, fill=AMBER_LT)

        # Row 1: Season · Official Height · Counter (24px Bold Mono)
        meta_str = f"{card['season']}  ·  {card['height_display']}  ·  {ci + 1:02d}/{n_cards}"
        dh.text((64, 1432), meta_str, font=f_mono(24, "Bold"), fill=CYAN_LT)

        # Left side: HUGE Player Name (72px Display, auto-fit long names cleanly) + >=18px CC credit
        nm_up = card["name"].upper()
        fnm = f_display(74)
        if text_size(dh, nm_up, fnm)[0] > 515:
            fnm = f_display(60)
        dh.text((64, 1488), nm_up, font=fnm, fill=WHITE)

        lic_short = short_license_label(card["license"])
        dh.text((64, 1618), f"SAM 3.1 + 3D Pose · Wikimedia ({lic_short})", font=f_mono(18, "Medium"), fill=SLATE_400)

        # Right side: TWO HUGE BOLD 52px METRIC PILLS!
        dh.rounded_rectangle([594, 1468, 798, 1644], radius=16, fill=(38, 27, 13), outline=AMBER, width=3)
        draw_centered_text(dh, 696, 1502, "SHORTS", f_mono(24, "Bold"), AMBER)
        draw_centered_text(dh, 696, 1580, f'{card["shorts_in"]:.1f}"', f_mono(52, "Heavy"), AMBER_LT)

        dh.rounded_rectangle([814, 1468, 1018, 1644], radius=16, fill=(13, 33, 44), outline=CYAN, width=3)
        draw_centered_text(dh, 916, 1502, "SOCKS", f_mono(24, "Bold"), CYAN)
        draw_centered_text(dh, 916, 1580, f'{card["sock_in"]:.1f}"', f_mono(52, "Heavy"), CYAN_LT)

        frame[:] = np.asarray(ph)

        if t > dur - 0.26:
            fo = 1.0 - ease_in_out_cubic(clamp((t - (dur - 0.26)) / 0.26))
            frame = (frame.astype(np.float32) * fo + _VG["bg"].astype(np.float32) * (1.0 - fo)).astype(np.uint8)
        return frame

    frame = _VG["bg"].copy()
    pil = Image.fromarray(frame)
    d = ImageDraw.Draw(pil)

    # ==================== ACT 2: 6-LAB AI MAKERS SPOTLIGHT (7.12s -> 21.87s) ====================
    if t < b2["end_sec"]:
        lt = t - b2["start_sec"]
        dur = b2["end_sec"] - b2["start_sec"]
        fade = ease_out_cubic(clamp(lt / 0.28)) * (1.0 - ease_in_out_cubic(clamp((lt - (dur - 0.28)) / 0.28)))

        d.text((44, 106), "01 · LOCAL AI  ·  3,698 SHORTS · 2,428 SOCKS", font=f_mono(24, "Bold"), fill=CYAN_LT)
        d.text((44, 148), "BUILT WITH 6 LOCAL AI LABS", font=f_display(84), fill=WHITE)
        frame[:] = np.asarray(pil)

        # Frame-exact Parakeet token timestamps inside s2_models (7.1208s -> 21.8651s):
        #   Meta's SAM 3.1:        lt = 4.32..7.04s
        #   Alibaba's Qwen 4:      lt = 7.04..9.60s
        #   Google's SigLIP 2:     lt = 9.60..11.84s
        #   OpenMMLab:             lt = 11.84..13.04s
        #   University of Sydney:  lt = 13.04..14.16s
        #   Apple:                 lt = 14.16..15.00s
        labs = [
            ("META AI", "SAM 3.1", "Shorts & socks masks", AMBER_LT, (48, 34, 15), 4.32, 7.04),
            ("ALIBABA", "Qwen 4", "Tights & uniform check", EMERALD, (14, 44, 34), 7.04, 9.60),
            ("GOOGLE", "SigLIP 2", "Filters 32,742 photos", CYAN_LT, (14, 38, 52), 9.60, 11.84),
            ("OPENMMLAB", "RTMW3D-X", "Metric 3D body pose", AMBER_LT, (48, 34, 15), 11.84, 13.04),
            ("USYD / JD", "ViTPose+", "2D joint consensus", CYAN_LT, (14, 38, 52), 13.04, 14.16),
            ("APPLE", "Vision 3D", "Native 3D pose + MLX", WHITE, (30, 42, 62), 14.16, 15.20),
        ]

        cw_l, ch_l, gx_l, gy_l = 486, 222, 24, 18
        lx0 = (W - (2 * cw_l + gx_l)) // 2
        for idx, (lab, mdl, role, accent, glow_bg, t_on, t_off) in enumerate(labs):
            row, col = divmod(idx, 2)
            enter = ease_out_cubic(clamp((lt - idx * 0.12) / 0.36))
            if enter <= 0.02:
                continue
            is_active = (t_on <= lt < t_off)
            is_seen = lt >= t_on
            cx1 = lx0 + col * (cw_l + gx_l)
            cy1 = 238 + row * (ch_l + gy_l) + int(16 * (1.0 - enter)) - (5 if is_active else 0)

            bg_c = glow_bg if is_active else ((20, 27, 40) if is_seen else CARD_BG)
            bd_c = accent if is_active else ((accent[0] // 2 + 30, accent[1] // 2 + 30, accent[2] // 2 + 30) if is_seen else CARD_BORDER)
            bw_l = 4 if is_active else 2

            rsv.draw_rounded_box(frame, cx1, cy1, cx1 + cw_l, cy1 + ch_l, 20, bg_c, bd_c, bw_l, 0.98 * enter)
            pl = Image.fromarray(frame)
            dl = ImageDraw.Draw(pl)

            # Large Lab Maker Pill (24px Bold Mono)
            pill_fill = accent if is_active else (26, 36, 54)
            pill_txt = (10, 14, 22) if is_active else accent
            draw_pill(
                dl, cx1 + 22, cy1 + 18, lab, f_mono(24, "Bold"),
                fill_bg=pill_fill, fill_txt=pill_txt, outline=accent,
                pad_x=16, pad_y=8, radius=10, width=2,
            )

            # Glowing active indicator dot
            if is_active:
                dl.ellipse([cx1 + cw_l - 38, cy1 + 26, cx1 + cw_l - 20, cy1 + 44], fill=accent)

            # Huge Bold Model Name (62px Display)
            dl.text((cx1 + 22, cy1 + 78), mdl, font=f_display(64), fill=WHITE)

            # Short 3-4 word Role (26px Bold Sans)
            dl.text((cx1 + 22, cy1 + 162), role, font=f_sans(26, bold=True), fill=WHITE if is_active else (SLATE_200 if is_seen else SLATE_400))
            frame[:] = np.asarray(pl)

        # Bottom Live Proof Card: CV Photo Scan + Synced 6'6" Silhouette (y = 958..1668)
        rsv.draw_rounded_box(frame, 42, 958, 1038, 1668, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        show_idxs = [2, 7, 8, 16]  # Wilt 1970, Jordan 1987, Kobe 2006, Tatum 2021
        slot_dur = dur / len(show_idxs)
        si = min(len(show_idxs) - 1, int(lt / slot_dur))
        slot_u = clamp((lt - si * slot_dur) / slot_dur)
        card = montage_cards[show_idxs[si]]

        scan_f = ease_out_cubic(clamp(slot_u / 0.42))
        ov_a = ease_out_cubic(clamp((slot_u - 0.05) / 0.28))
        photo_img = rsv.render_photo_with_cv(card, 418, 578, overlay_alpha=ov_a, scan_frac=scan_f)

        pb = Image.fromarray(frame)
        pb.paste(photo_img, (66, 1028))
        db = ImageDraw.Draw(pb)

        hdr_live = f"LIVE CV  ·  {card['season']} {card['name'].upper()} ({card['height_display']})"
        f_live = f_mono(24, "Bold")
        if text_size(db, hdr_live, f_live)[0] > 940:
            hdr_live = f"LIVE CV  ·  {card['season']} {card['name'].upper()}"
        db.text((66, 980), hdr_live, font=f_live, fill=AMBER_LT)

        lic_s = short_license_label(card["license"])
        db.text((66, 1622), f"Wikimedia Commons · {lic_s}", font=f_mono(18, "Medium"), fill=SLATE_400)

        # Right side clean header above silhouette (cx = 782)
        draw_centered_text(db, 782, 1054, "3D PROPORTION MODEL", f_mono(24, "Bold"), SLATE_200)
        frame[:] = np.asarray(pb)

        prev_card = montage_cards[show_idxs[max(0, si - 1)]]
        m_u = ease_in_out_cubic(clamp(slot_u / 0.25)) if si > 0 else 1.0
        sh_live = prev_card["shorts_in"] + m_u * (card["shorts_in"] - prev_card["shorts_in"])
        sk_live = prev_card["sock_in"] + m_u * (card["sock_in"] - prev_card["sock_in"])
        st_live = 1.0 if int(card["season"][:4]) < 1982 else 0.0

        draw_phone_silhouette(
            frame,
            cx=782,
            top_y=1092,
            height_px=546,
            shorts_in=sh_live,
            sock_in=sk_live,
            stripes_alpha=st_live,
            jersey_num=card["season"][2:4],
            show_brackets=True,
            show_knee_label=True,
            bracket_val_px=34,
            bracket_lbl_px=22,
        )

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _VG["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 3: 81-YEAR VERTICAL TIME-LAPSE (21.87s -> 39.39s) ====================
    if t < b4["end_sec"]:
        if t < b3["end_sec"]:
            u = ease_in_out_cubic((t - b3["start_sec"]) / max(0.1, b3["end_sec"] - b3["start_sec"]))
            cur_yr = 1946.0 + u * (1979.0 - 1946.0)
        else:
            lt4 = clamp(t - b4["start_sec"], 0.0, 10.5)
            cur_yr = float(clamp(float(_S4_PCHIP(lt4)), 1979.0, 2026.0))

        fade = ease_out_cubic(clamp((t - b3["start_sec"]) / 0.30)) * (1.0 - ease_in_out_cubic(clamp((t - (b4["end_sec"] - 0.30)) / 0.30)))
        st = interp_season(seasons, cur_yr)

        d.text((44, 110), "02 · 81 SEASONS OF NBA SHORTS VS. SOCKS", font=f_mono(24, "Bold"), fill=AMBER_LT)
        frame[:] = np.asarray(pil)

        # Top Card: Simplified Huge Left HUD + Giant 6'6" Silhouette (y = 148..912)
        rsv.draw_rounded_box(frame, 40, 148, 1040, 912, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        ps = Image.fromarray(frame)
        dsp = ImageDraw.Draw(ps)

        # Giant Season Headline (116px Display!)
        dsp.text((70, 168), st["season"], font=f_display(116), fill=WHITE)

        # Bold Era Pill (24px Bold Mono)
        era_id = st["era"]
        era_lbl = ERA_BADGE_MAP.get(era_id, era_id.upper())
        era_accent = CYAN_LT if era_id in ("classic_short", "modern_athletic") else (AMBER_LT if era_id in ("fab_five_shift", "peak_baggy") else SLATE_200)
        draw_pill(
            dsp, 70, 304, era_lbl, f_mono(24, "Bold"),
            fill_bg=(22, 30, 46), fill_txt=era_accent, outline=era_accent,
            pad_x=16, pad_y=9, radius=10, width=2,
        )

        # HUGE Live Shorts Readout Card (58px Heavy!)
        dsp.rounded_rectangle([70, 392, 378, 586], radius=16, fill=(36, 26, 13), outline=AMBER, width=3)
        dsp.text((94, 414), "SHORTS", font=f_mono(26, "Bold"), fill=AMBER)
        dsp.text((94, 468), f'{st["shorts_in"]:.1f}"', font=f_mono(62, "Heavy"), fill=AMBER_LT)

        # HUGE Live Socks Readout Card (58px Heavy!)
        dsp.rounded_rectangle([70, 610, 378, 804], radius=16, fill=(13, 32, 43), outline=CYAN, width=3)
        dsp.text((94, 632), "SOCKS", font=f_mono(26, "Bold"), fill=CYAN)
        dsp.text((94, 686), f'{st["sock_in"]:.1f}"', font=f_mono(62, "Heavy"), fill=CYAN_LT)

        # Clean contextual line below readouts (24px Bold)
        if st["stripes_pct"] >= 35.0:
            ctx_s, ctx_c = f"STRIPED SOCKS: {st['stripes_pct']:.0f}%", CYAN_LT
        elif st["tights_pct"] >= 20.0:
            ctx_s, ctx_c = f"FULL TIGHTS: {st['tights_pct']:.0f}%", SLATE_200
        else:
            ctx_s, ctx_c = '6\'6" SCALE MODEL', SLATE_400
        dsp.text((70, 838), ctx_s, font=f_mono(24, "Bold"), fill=ctx_c)
        frame[:] = np.asarray(ps)

        # Giant Animated Silhouette with 38px Bold Dimension Brackets
        draw_phone_silhouette(
            frame,
            cx=718,
            top_y=176,
            height_px=706,
            shorts_in=st["shorts_in"],
            sock_in=st["sock_in"],
            stripes_alpha=clamp(st["stripes_pct"] / 55.0, 0.0, 1.0),
            jersey_num=st["season"][2:4],
            show_brackets=True,
            show_knee_label=True,
            bracket_val_px=38,
            bracket_lbl_px=24,
        )

        # Bottom Card: Dual-Axis Scatter + Trend Chart (y = 934..1668)
        rsv.draw_rounded_box(frame, 40, 934, 1040, 1668, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        geo = draw_vertical_dual_chart(
            frame,
            rect=(48, 954, 1032, 1602),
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

        # Bold dynamic milestone callout pill at top-right of chart (zero clutter!)
        if cur_yr >= 2004.0:
            txt_p = '2004 SHORTS: 18.5"'
            tw_p = text_size(dl, txt_p, f_mono(24, "Bold"))[0] + 32
            draw_pill(
                dl, geo["gx1"] - 18 - tw_p, geo["gy0"] + 14, txt_p, f_mono(24, "Bold"),
                fill_bg=(36, 26, 13), fill_txt=AMBER_LT, outline=AMBER,
                pad_x=16, pad_y=9, radius=10, width=2,
            )
        elif cur_yr >= 1978.0:
            txt_p = '1978 SOCKS: 10.8"'
            tw_p = text_size(dl, txt_p, f_mono(24, "Bold"))[0] + 32
            draw_pill(
                dl, geo["gx1"] - 18 - tw_p, geo["gy0"] + 14, txt_p, f_mono(24, "Bold"),
                fill_bg=(13, 32, 43), fill_txt=CYAN_LT, outline=CYAN,
                pad_x=16, pad_y=9, radius=10, width=2,
            )

        # Big crisp legend row inside bottom of chart card (y = 1624)
        dl.rounded_rectangle([120, 1624, 156, 1634], radius=3, fill=AMBER_LT)
        dl.text((170, 1614), "SHORTS (3,698)", font=f_mono(24, "Bold"), fill=AMBER_LT)
        dl.rounded_rectangle([576, 1624, 612, 1634], radius=3, fill=CYAN_LT)
        dl.text((626, 1614), "SOCKS (2,428)", font=f_mono(24, "Bold"), fill=CYAN_LT)
        frame[:] = np.asarray(pl)

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _VG["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 4: SYNCHRONOUS INVERSE MIRROR (39.39s -> 47.22s) ====================
    if t < b5["end_sec"]:
        lt = t - b5["start_sec"]
        dur = b5["end_sec"] - b5["start_sec"]
        fade = ease_out_cubic(clamp(lt / 0.28)) * (1.0 - ease_in_out_cubic(clamp((lt - (dur - 0.28)) / 0.28)))

        d.text((44, 106), "03 · STATISTICAL PROOF  ·  1965–2026", font=f_mono(24, "Bold"), fill=CYAN_LT)
        d.text((44, 146), "THE INVERSE MIRROR", font=f_display(90), fill=WHITE)
        frame[:] = np.asarray(pil)

        # Two Giant KPI Stat Cards (y = 244..442)
        rsv.draw_rounded_box(frame, 42, 244, 528, 442, 20, CARD_BG, CYAN, 3, 0.97)
        rsv.draw_rounded_box(frame, 552, 244, 1038, 442, 20, CARD_BG, AMBER, 3, 0.97)
        pc = Image.fromarray(frame)
        dc = ImageDraw.Draw(pc)

        draw_centered_text(dc, 285, 276, "TREND CORRELATION", f_mono(24, "Bold"), SLATE_400)
        draw_centered_text(dc, 285, 344, "r = -0.93", f_mono(72, "Heavy"), CYAN_LT)
        draw_centered_text(dc, 285, 412, "R² = 87% · 62 SEASONS", f_mono(24, "Bold"), SLATE_200)

        draw_centered_text(dc, 795, 276, "RAW ANNUAL MEANS", f_mono(24, "Bold"), SLATE_400)
        draw_centered_text(dc, 795, 344, "r = -0.90", f_mono(72, "Heavy"), AMBER_LT)
        draw_centered_text(dc, 795, 412, "POST-2005: r = -0.70", f_mono(24, "Bold"), SLATE_200)
        frame[:] = np.asarray(pc)

        # Tall Synchronous 1965–2026 Mirror Chart (y = 462..1392 — zero lag slide!)
        rsv.draw_rounded_box(frame, 42, 462, 1038, 1392, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        geo = draw_vertical_dual_chart(
            frame,
            rect=(48, 480, 1032, 1374),
            seasons=seasons,
            eras=eras,
            min_year=1965,
            max_year=2026,
            reveal_year=2026.0,
            show_playhead=False,
            show_dots=True,
            corr_badge=None,
        )

        # Crisp Animated Peak Badges (24px Bold) floating cleanly in open top sky with vertical pointers!
        pa = Image.fromarray(frame)
        da = ImageDraw.Draw(pa)
        if lt > 0.55:
            x78 = int(round(geo["xs"](1978)))
            y78 = int(round(geo["ys_sk"](10.8)))
            box78 = draw_pill(
                da, max(geo["gx0"] + 150, x78), geo["gy0"] + 46, '1978 SOCKS: 10.8"', f_mono(24, "Bold"),
                fill_bg=(13, 32, 44), fill_txt=CYAN_LT, outline=CYAN,
                pad_x=16, pad_y=9, radius=10, width=2, centered_x=True, centered_y=True,
            )
            da.line([(x78, box78[3]), (x78, y78 - 10)], fill=CYAN_LT, width=3)
            da.ellipse([x78 - 8, y78 - 8, x78 + 8, y78 + 8], fill=CYAN_LT, outline=(11, 16, 26), width=2)

        if lt > 1.65:
            x04 = int(round(geo["xs"](2004)))
            y04 = int(round(geo["ys_sh"](18.5)))
            box04 = draw_pill(
                da, min(geo["gx1"] - 165, x04), geo["gy0"] + 46, '2004 SHORTS: 18.5"', f_mono(24, "Bold"),
                fill_bg=(38, 27, 13), fill_txt=AMBER_LT, outline=AMBER,
                pad_x=16, pad_y=9, radius=10, width=2, centered_x=True, centered_y=True,
            )
            da.line([(x04, box04[3]), (x04, y04 - 10)], fill=AMBER_LT, width=3)
            da.ellipse([x04 - 8, y04 - 8, x04 + 8, y04 + 8], fill=AMBER_LT, outline=(11, 16, 26), width=2)

        if lt > 2.90:
            txt_rev = "2005–26 REVERSAL: r = -0.70"
            tw_r = text_size(da, txt_rev, f_mono(24, "Bold"))[0] + 32
            draw_pill(
                da, geo["gx1"] - 14 - tw_r, geo["gy1"] - 76, txt_rev, f_mono(24, "Bold"),
                fill_bg=(13, 32, 30), fill_txt=EMERALD, outline=EMERALD,
                pad_x=16, pad_y=9, radius=10, width=2,
            )
        frame[:] = np.asarray(pa)

        # Crisp 2-Line Bottom Takeaway Card (y = 1412..1668)
        rsv.draw_rounded_box(frame, 42, 1412, 1038, 1668, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        pf = Image.fromarray(frame)
        df = ImageDraw.Draw(pf)
        df.text((76, 1442), "NOT JUST A ONE-WAY TREND", font=f_mono(24, "Bold"), fill=AMBER_LT)
        df.text((76, 1496), "Both curves reversed together after 2005.", font=f_sans(38, bold=True), fill=WHITE)
        df.text((76, 1564), 'Shorts fell -1.9" as socks rose +1.4" (r = -0.70)', font=f_sans(34, bold=True), fill=CYAN_LT)
        frame[:] = np.asarray(pf)

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _VG["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 5: ~22" LEG-FABRIC CONSERVATION (47.22s -> 54.66s) ====================
    if t < b6["end_sec"]:
        lt = t - b6["start_sec"]
        dur = b6["end_sec"] - b6["start_sec"]
        fade = ease_out_cubic(clamp(lt / 0.28)) * (1.0 - ease_in_out_cubic(clamp((lt - (dur - 0.28)) / 0.28)))

        d.text((44, 106), "04 · LEG-FABRIC CONSERVATION", font=f_mono(24, "Bold"), fill=AMBER_LT)
        d.text((44, 146), '~22" SLIDING UP & DOWN THE LEG', font=f_display(82), fill=WHITE)
        frame[:] = np.asarray(pil)

        # MUCH Taller & Bolder Stacked Decade Bar Chart Card (y = 242..1276, h = 1034px!)
        rsv.draw_rounded_box(frame, 40, 242, 1040, 1276, 22, CARD_BG, CARD_BORDER, 2, 0.96)
        pl = Image.fromarray(frame)
        dl = ImageDraw.Draw(pl)
        dl.text((72, 268), "SHORTS + SOCKS COMBINED BY DECADE", font=f_mono(24, "Bold"), fill=WHITE)

        decades = [
            ("1950s*", 11.1, 6.3),
            ("1970s", 11.0, 10.3),
            ("1980s", 12.0, 8.5),
            ("1990s", 16.0, 4.6),
            ("2000s", 18.3, 4.3),
            ("2010s", 18.0, 5.4),
            ("2020s", 16.6, 5.7),
        ]
        by_bot, by_top, max_in = 1132, 400, 26.5

        def yb(val_in: float) -> int:
            return int(round(by_bot - (val_in / max_in) * (by_bot - by_top)))

        # Grid & 24px Bold Y-axis labels
        f_yt = f_mono(24, "Bold")
        for gv in (5, 10, 15, 20, 25):
            gy = yb(gv)
            dl.line([(132, gy), (1004, gy)], fill=(44, 56, 76), width=2)
            txt_g = f'{gv}"'
            tw_g, th_g, bx_g, by_g = text_size(dl, txt_g, f_yt)
            dl.text((120 - tw_g - bx_g, gy - by_g - th_g / 2.0), txt_g, font=f_yt, fill=SLATE_400)

        # Bold Dashed 21.7" Reference Line BEHIND bars & total pills
        if lt > 0.35:
            y_ref = yb(21.7)
            for rx in range(250, 1004, 22):
                dl.line([(rx, y_ref), (min(1004, rx + 12), y_ref)], fill=(214, 224, 238), width=3)
            txt_ref = '60-YR AVG: 21.7"'
            tw_ref = text_size(dl, txt_ref, f_mono(24, "Bold"))[0] + 32
            box_ref = draw_pill(
                dl, 1004 - tw_ref, 320, txt_ref, f_mono(24, "Bold"),
                fill_bg=(13, 18, 28), fill_txt=WHITE, outline=WHITE,
                pad_x=16, pad_y=8, radius=10, width=2,
            )
            dl.line([(986, box_ref[3]), (986, y_ref)], fill=SLATE_200, width=2)

        # 7 Wide Bold Stacked Bars + 26px Bold Total Pills with clean halo clearing dashed line!
        bw, gap_b, bx0 = 94, 25, 148
        f_tot = f_mono(26, "Bold")
        f_dec = f_mono(24, "Bold")
        for idx_d, (dlbl, sh_v, sk_v) in enumerate(decades):
            bx = bx0 + idx_d * (bw + gap_b)
            bu = ease_out_cubic(clamp((lt - (0.15 + idx_d * 0.10)) / 0.85))
            sk_h, sh_h = sk_v * bu, sh_v * bu
            y_sk_top, y_sh_top = yb(sk_h), yb(sk_h + sh_h)
            is_pre = (idx_d == 0)

            if by_bot > y_sk_top + 2:
                dl.rounded_rectangle(
                    [bx, y_sk_top, bx + bw, by_bot], radius=7,
                    fill=(28, 108, 126) if is_pre else CYAN,
                    outline=CYAN_LT, width=2,
                )
            if y_sk_top - 3 > y_sh_top + 2:
                dl.rounded_rectangle(
                    [bx, y_sh_top, bx + bw, y_sk_top - 3], radius=7,
                    fill=(132, 92, 24) if is_pre else AMBER,
                    outline=AMBER_LT, width=2,
                )

            if bu > 0.72:
                tot_s = f'{sh_v + sk_v:.1f}"'
                # Place pill cleanly above bar top (nudge slightly above dashed 21.7" line for 1970s-1990s so zero collision!)
                pill_cy = y_sh_top - 28
                if not is_pre and (sh_v + sk_v) < 21.7:
                    pill_cy = min(pill_cy, yb(21.7) - 24)
                # Subtle dark halo so dashed line breaks cleanly around pill
                tw_p, th_p, _, _ = text_size(dl, tot_s, f_tot)
                hx0 = int(bx + bw / 2.0 - tw_p / 2.0 - 13)
                hy0 = int(pill_cy - th_p / 2.0 - 10)
                hx1 = int(bx + bw / 2.0 + tw_p / 2.0 + 13)
                hy1 = int(pill_cy + th_p / 2.0 + 10)
                dl.rounded_rectangle([hx0, hy0, hx1, hy1], radius=10, fill=CARD_BG)
                draw_pill(
                    dl, bx + bw / 2.0, pill_cy, tot_s, f_tot,
                    fill_bg=(13, 19, 30), fill_txt=SLATE_400 if is_pre else WHITE,
                    outline=SLATE_500 if is_pre else (90, 112, 146),
                    pad_x=9, pad_y=6, radius=8, width=2, centered_x=True, centered_y=True,
                )

            draw_centered_text(dl, bx + bw / 2.0, by_bot + 30, dlbl, f_dec, SLATE_400 if is_pre else SLATE_200)

        # Clean 24px Bold Legend Row
        dl.rounded_rectangle([72, 1218, 104, 1234], radius=4, fill=AMBER)
        dl.text((116, 1211), "SHORTS", font=f_mono(24, "Bold"), fill=AMBER_LT)
        dl.rounded_rectangle([264, 1218, 296, 1234], radius=4, fill=CYAN)
        dl.text((308, 1211), "SOCKS", font=f_mono(24, "Bold"), fill=CYAN_LT)
        dl.text((466, 1211), "*Pre-tube-sock era", font=f_mono(24, "Medium"), fill=SLATE_400)
        frame[:] = np.asarray(pl)

        # GIANT Phone-Readable Bottom Callout Card (y = 1300..1668, h = 368px!)
        # 6b ("It's wild how stable it is.") begins at lt = 5.52s -> pop banner at lt = 5.44s!
        pop_u = ease_out_cubic(clamp((lt - 5.44) / 0.26))
        rsv.draw_rounded_box(
            frame, 40, 1300, 1040, 1668, 24,
            (22, 29, 44) if pop_u > 0.05 else CARD_BG,
            CYAN_LT if pop_u > 0.2 else CARD_BORDER,
            4 if pop_u > 0.2 else 2,
            0.97,
        )
        pr = Image.fromarray(frame)
        dr = ImageDraw.Draw(pr)

        # Giant KPI Row: 21.7" AVG · ±1.1" SD (62px Heavy!)
        p_a, p_sep, p_b = '21.7" AVG', "  ·  ", '±1.1" SD'
        f_big = f_mono(60, "Heavy")
        wa = dr.textbbox((0, 0), p_a, font=f_big)[2]
        ws = dr.textbbox((0, 0), p_sep, font=f_big)[2]
        wb = dr.textbbox((0, 0), p_b, font=f_big)[2]
        sx0 = (W - (wa + ws + wb)) / 2.0
        dr.text((sx0, 1334), p_a, font=f_big, fill=AMBER_LT)
        dr.text((sx0 + wa, 1334), p_sep, font=f_big, fill=SLATE_400)
        dr.text((sx0 + wa + ws, 1334), p_b, font=f_big, fill=CYAN_LT)

        draw_centered_text(dr, W / 2.0, 1432, "60 YEARS OF SHORTS + SOCKS (1965–2026)", f_mono(24, "Bold"), SLATE_200)

        # Animated Bold Punchline Banner right on beat 6b!
        if pop_u > 0.02:
            slide_y = int(round(20 * (1.0 - pop_u)))
            bx1, by1, bx2, by2 = 82, 1482 + slide_y, 998, 1624 + slide_y
            dr.rounded_rectangle([bx1, by1, bx2, by2], radius=18, fill=(14, 38, 50), outline=CYAN_LT, width=4)
            draw_centered_text(dr, W / 2.0, (by1 + by2) / 2.0 + 3, "IT'S WILD HOW STABLE IT IS.", f_display(82), WHITE)
        else:
            dr.rounded_rectangle([82, 1488, 998, 1618], radius=18, fill=(16, 22, 33), outline=(42, 54, 74), width=2)
            draw_centered_text(dr, W / 2.0, 1553, "FABRIC MOVED UP & DOWN — TOTAL HELD STEADY", f_mono(24, "Bold"), SLATE_400)

        frame[:] = np.asarray(pr)

        if fade < 0.999:
            frame = (frame.astype(np.float32) * fade + _VG["bg"].astype(np.float32) * (1.0 - fade)).astype(np.uint8)
        return frame

    # ==================== ACT 6: TRIPLE-ERA OUTRO + PLOT TWIST (54.66s -> 59.03s) ====================
    lt = t - b7["start_sec"]
    dur = b7["end_sec"] - b7["start_sec"]
    # Stay bright right through "basketball." (lt=4.16s), quick crisp tail fade over final 0.22s
    fade = ease_out_cubic(clamp(lt / 0.26)) * (1.0 - ease_in_out_cubic(clamp((lt - (dur - 0.22)) / 0.22)))

    draw_centered_text(d, W / 2.0, 154, "81 YEARS OF", f_display(88), SLATE_200)
    draw_centered_text(d, W / 2.0, 248, "NBA SHORTS & SOCKS", f_display(106), WHITE)
    draw_centered_text(d, W / 2.0, 326, "3,698 SHORTS  ·  2,428 SOCKS  ·  r = -0.93", f_mono(25, "Bold"), CYAN_LT)
    frame[:] = np.asarray(pil)

    trio = [
        (204, "1978–79", "SOCK PEAK", 10.8, 10.8, 1.0, "78", CYAN_LT),
        (540, "2004–05", "BAGGY PEAK", 18.5, 4.1, 0.0, "04", AMBER_LT),
        (876, "2026–27", "MODERN CUT", 16.6, 5.3, 0.0, "26", EMERALD),
    ]
    for cx, yr_s, era_s, sh_v, sk_v, st_a, jnum, era_col in trio:
        rsv.draw_rounded_box(frame, cx - 156, 368, cx + 156, 1384, 20, CARD_BG, CARD_BORDER, 2, 0.96)
        pt = Image.fromarray(frame)
        dtp = ImageDraw.Draw(pt)
        draw_centered_text(dtp, cx, 424, yr_s, f_display(68), WHITE)
        draw_centered_text(dtp, cx, 480, era_s, f_mono(24, "Bold"), era_col)
        draw_centered_text(dtp, cx, 1296, f'SHORTS {sh_v:.1f}"', f_mono(26, "Bold"), AMBER_LT)
        draw_centered_text(dtp, cx, 1344, f'SOCKS  {sk_v:.1f}"', f_mono(26, "Bold"), CYAN_LT)
        frame[:] = np.asarray(pt)

        draw_phone_silhouette(
            frame,
            cx=cx,
            top_y=520,
            height_px=730,
            shorts_in=sh_v,
            sock_in=sk_v,
            stripes_alpha=st_a,
            jersey_num=jnum,
            show_brackets=False,
            show_knee_label=False,
        )

    # Playful Bold Punchline Banner timed right to Parakeet timestamp lt=2.48s ("I'm not even into basketball.")
    twist_u = ease_out_cubic(clamp((lt - 2.42) / 0.24))
    if twist_u > 0.02:
        slide_y = int(round(22 * (1.0 - twist_u)))
        rsv.draw_rounded_box(frame, 44, 1418 + slide_y, 1036, 1576 + slide_y, 22, (42, 29, 12), AMBER_LT, 4, 0.98 * twist_u)
        pf_o = Image.fromarray(frame)
        df_o = ImageDraw.Draw(pf_o)
        f_tw = f_display(70)
        t_left, t_right = "PLOT TWIST: ", "NOT EVEN INTO BASKETBALL"
        wl = df_o.textbbox((0, 0), t_left, font=f_tw)[2]
        wr = df_o.textbbox((0, 0), t_right, font=f_tw)[2]
        tb_all = df_o.textbbox((0, 0), t_left + t_right, font=f_tw)
        th_all = tb_all[3] - tb_all[1]
        tx_tw = (W - (wl + wr)) / 2.0
        ty_tw = (1418 + 1576) / 2.0 + slide_y - tb_all[1] - th_all / 2.0
        df_o.text((tx_tw, ty_tw), t_left, font=f_tw, fill=AMBER_LT)
        df_o.text((tx_tw + wl, ty_tw), t_right, font=f_tw, fill=WHITE)
    else:
        pf_o = Image.fromarray(frame)
        df_o = ImageDraw.Draw(pf_o)
        draw_centered_text(df_o, W / 2.0, 1496, 'Dashed line marks knee height (6\'6" model)', f_mono(24, "Medium"), SLATE_400)

    # Clean Footer URL (safe zone y <= 1670)
    draw_centered_text(df_o, W / 2.0, 1632, "todd.sh/shortsandsocks", f_mono(32, "Bold"), CYAN_LT)
    frame[:] = np.asarray(pf_o)

    if fade < 0.999:
        frame = (frame.astype(np.float32) * fade).astype(np.uint8)
    return frame


def init_v_worker(manifest_dict, ds_dict, montage_cards_list):
    _VG["manifest"] = manifest_dict
    _VG["ds"] = ds_dict
    _VG["montage_cards"] = montage_cards_list
    _VG["bg"] = make_vertical_bg()
    _VG["fonts"] = {}
    _VG["montage_imgs"] = [render_fullscreen_cv_card(c) for c in montage_cards_list]


def render_v_chunk(args: tuple[int, int, int, str]) -> str:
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
        rgb = render_v_frame(fi)
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg chunk {chunk_id} failed with rc={rc}")
    return out_seg


def render_preview_sheet(out_path: Path):
    """Render an 8-frame QA contact sheet (4x2 grid) covering every Act & key pop moment."""
    manifest = json.loads(AUDIO_MANIFEST.read_text())
    ds = json.loads(DATASET_JSON.read_text())
    montage_cards = build_montage_cards()
    init_v_worker(manifest, ds, montage_cards)

    # 8 strategic timestamps spanning all 6 Acts + key sync highlights
    sample_times = [
        (3.05, "Act 1 · Hook Montage"),
        (12.20, "Act 2 · Meta SAM 3.1"),
        (20.60, "Act 2 · USyd ViTPose+"),
        (28.50, "Act 3a · 1978 Peak"),
        (35.00, "Act 3b · 2004 Peak"),
        (44.20, "Act 4 · Mirror r=-0.93"),
        (53.60, "Act 5 · Stable Callout"),
        (57.90, "Act 6 · Plot Twist"),
    ]
    tw, th = 540, 960
    sheet = Image.new("RGB", (tw * 4, th * 2), (8, 11, 17))
    for i, (ts, lbl) in enumerate(sample_times):
        fi = int(round(ts * FPS))
        rgb = render_v_frame(fi)
        im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, tw, 36], fill=(0, 0, 0))
        d.text((12, 8), f"t={ts:.2f}s | {lbl}", font=f_mono(18, "Bold"), fill=(255, 230, 100))
        r, c = divmod(i, 4)
        sheet.paste(im, (c * tw, r * th))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_path), quality=92)
    print(f"Saved 8-frame preview contact sheet -> {out_path}", flush=True)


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
    montage_cards = build_montage_cards()
    print(f"Loaded {len(montage_cards)} verified CC/PD legends for rapid full-screen CV montage.", flush=True)

    total_sec = float(manifest["total_sec"])
    total_frames = int(math.ceil(total_sec * FPS))
    n_workers = min(12, os.cpu_count() or 8)
    print(f"Rendering {total_frames:,} vertical 9:16 frames ({total_sec:.2f}s @ {FPS} FPS, {W}x{H}) across {n_workers} workers...", flush=True)

    with tempfile.TemporaryDirectory(prefix="nba_vshort_chunks_") as td:
        td_p = Path(td)
        chunk_size = math.ceil(total_frames / n_workers)
        tasks = []
        for ci in range(n_workers):
            fs = ci * chunk_size
            fe = min(total_frames, (ci + 1) * chunk_size)
            if fs < fe:
                tasks.append((ci, fs, fe, str(td_p / f"vseg_{ci:02d}.mp4")))

        with ProcessPoolExecutor(
            max_workers=len(tasks),
            initializer=init_v_worker,
            initargs=(manifest, ds, montage_cards),
        ) as ex:
            seg_files = list(ex.map(render_v_chunk, tasks))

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

    print(f"\nVERTICAL SHORT COMPLETE in {time.time() - t0:.1f}s -> {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
