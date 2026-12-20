"""
Local Audio Feedback, Pause-Tuning & Per-Sentence Regeneration Studio
=====================================================================
Runs at http://127.0.0.1:5179/ (zero third-party web framework dependencies).

Features:
  - Full-track waveform player (Voice + Music OR Dry Voice) with clickable scrubbing
    and live sentence highlighting.
  - Per-sentence Play / Play-From-Here, quick feedback tags, and free-text comments
    auto-saved to exports/voice_auditions/audio_feedback.json.
  - Live pause-after slider (0.05s - 0.85s) & subtle pitch-preserving tempo slider (0.92x - 1.10x).
  - Live per-sentence local regeneration via Qwen3-TTS-12Hz-1.7B-Base + parakeet-tdt-0.6b-v3
    (lazy-loaded on first regen click and kept warm in memory) with 3 Todd prosody reference
    styles (Declarative, Energetic, Deep Closer), 2-sentence period-drop toggle, temperature
    control, and side-by-side 3-take auditioning with full take history.
"""
import json
import math
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import polish_todd_audio as pta
from generate_narration_audio import synthesize_ambient_bed, trim_silence

PORT = 5179
ROOT = Path(__file__).resolve().parent.parent
AUD_DIR = ROOT / "exports/voice_auditions"
SENT_DIR = AUD_DIR / "sentences"
TAKES_DIR = AUD_DIR / "takes"
TAKES_DIR.mkdir(parents=True, exist_ok=True)
STATE_PATH = AUD_DIR / "studio_state.json"
FEEDBACK_PATH = AUD_DIR / "audio_feedback.json"
DRY_V2 = AUD_DIR / "todd_short_voice_v2.wav"
MIX_V2 = AUD_DIR / "todd_short_mix_v2.wav"
MANIFEST_V2 = AUD_DIR / "_short_audio_manifest_v2.json"

TARGET_SR = 48000

REFS = {
    "declarative": {
        "label": "Declarative (clean period)",
        "path": str(AUD_DIR / "todd_ref_clean.wav"),
    },
    "energetic": {
        "label": "Energetic (upbeat)",
        "path": str(AUD_DIR / "todd_ref_energetic.wav"),
    },
    "deep": {
        "label": "Deep Closer (low / punchy)",
        "path": str(AUD_DIR / "todd_ref_deep.wav"),
    },
}

BEAT_LABELS = {
    "s1_hook": "Act 1 · Hook (Full-Screen Rapid CV Flip)",
    "s2_models": "Act 2 · AI Model Labs Spotlight",
    "s3_rise": "Act 3a · 1946–1979 Tube-Sock Rise",
    "s4_flip": "Act 3b · 1979–2026 Baggy Peak & Reversal",
    "s5_mirror": "Act 4 · Inverse Mirror (r = -0.93)",
    "s6_fabric": "Act 5 · ~22\" Leg-Fabric Conservation",
    "s7_outro": "Act 6 · Triple-Era Finale",
}

_MODEL_LOCK = threading.Lock()
_MODELS = {"tts": None, "stt": None, "ref_texts": {}}
_STATE_LOCK = threading.Lock()


def get_models():
    """Lazy-load Qwen3-TTS + Parakeet on first Regenerate click and keep warm in RAM."""
    with _MODEL_LOCK:
        if _MODELS["stt"] is None:
            from mlx_audio.stt.utils import load_model as load_stt
            from mlx_audio.tts.utils import load_model as load_tts
            print("[studio] Loading parakeet-tdt-0.6b-v3 + Qwen3-TTS-12Hz-1.7B-Base...", flush=True)
            _MODELS["stt"] = load_stt(pta.PARAKEET_DIR)
            for rk, rinfo in REFS.items():
                if Path(rinfo["path"]).exists():
                    _MODELS["ref_texts"][rk] = _MODELS["stt"].generate(rinfo["path"]).text.strip()
            _MODELS["tts"] = load_tts(pta.QWEN_TTS_DIR)
            print("[studio] Local TTS & ASR models warm and ready!", flush=True)
        return _MODELS["tts"], _MODELS["stt"], _MODELS["ref_texts"]


def apply_atempo(wf: np.ndarray, sr: int, tempo: float) -> np.ndarray:
    """Pitch-preserving subtle tempo trim via ffmpeg atempo (0.85x .. 1.25x)."""
    if abs(tempo - 1.0) < 0.005:
        return wf
    tempo = max(0.85, min(1.25, float(tempo)))
    tmp_in = TAKES_DIR / "_atempo_in.wav"
    tmp_out = TAKES_DIR / "_atempo_out.wav"
    wavfile.write(str(tmp_in), sr, (np.clip(wf, -1, 1) * 32767.0).astype(np.int16))
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(tmp_in),
        "-af", f"atempo={tempo:.4f}", "-ar", str(sr), "-ac", "1", str(tmp_out),
    ], check=True)
    _, w2 = wavfile.read(str(tmp_out))
    tmp_in.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    return w2.astype(np.float64) / 32767.0


def load_or_init_state() -> dict:
    if STATE_PATH.exists():
        st = json.loads(STATE_PATH.read_text())
        if st.get("version") == 1 and len(st.get("sentences", [])) > 0:
            return st

    meta_p = SENT_DIR / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    items = []
    for s in pta.SENTENCES:
        sid = s["id"]
        src = SENT_DIR / f"{sid}.wav"
        base_take = TAKES_DIR / f"{sid}_take0.wav"
        if src.exists() and not base_take.exists():
            base_take.write_bytes(src.read_bytes())
        dur = 0.0
        if base_take.exists():
            sr, w = wavfile.read(str(base_take))
            dur = round(len(w) / sr, 3)
        items.append({
            "id": sid,
            "beat": s["beat"],
            "beat_label": BEAT_LABELS.get(s["beat"], s["beat"]),
            "text": s["text"],
            "pause_after": float(s["pause_after"]),
            "ref_style": "declarative",
            "period_drop": True,
            "temp": float(s.get("temp", 0.56)),
            "tempo": 1.0,
            "comment": "",
            "tags": [],
            "approved": False,
            "active_take": f"{sid}_take0.wav",
            "takes": [{
                "file": f"{sid}_take0.wav",
                "label": "Initial v2",
                "dur": dur,
                "asr": meta.get(sid, {}).get("asr", s["text"]),
                "ref_style": "declarative",
                "temp": float(s.get("temp", 0.56)),
                "period_drop": True,
                "seed": s.get("seed", 0),
            }],
        })
    st = {"version": 1, "lead_in": 0.16, "music_gain": 0.88, "sentences": items}
    save_state_and_feedback(st)
    return st


def save_state_and_feedback(st: dict):
    STATE_PATH.write_text(json.dumps(st, indent=2))
    # Also write a clean human/agent-readable feedback file
    fb = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_sec": st.get("total_sec", 0.0),
        "flagged_count": sum(1 for x in st["sentences"] if x["comment"].strip() or x["tags"]),
        "sentences": [
            {
                "id": x["id"],
                "beat": x["beat"],
                "start_sec": x.get("start_sec", 0.0),
                "end_sec": x.get("end_sec", 0.0),
                "dur_sec": x.get("dur_sec", 0.0),
                "pause_after": x["pause_after"],
                "tempo": x.get("tempo", 1.0),
                "text": x["text"],
                "approved": x.get("approved", False),
                "tags": x.get("tags", []),
                "comment": x.get("comment", ""),
                "active_take": x.get("active_take", ""),
            }
            for x in st["sentences"]
        ],
    }
    FEEDBACK_PATH.write_text(json.dumps(fb, indent=2))


def rebuild_full_audio(st: dict) -> dict:
    """Assemble active takes + pause_after + tempo into dry & music-mixed WAVs + waveform peaks."""
    lead_in = float(st.get("lead_in", 0.16))
    music_gain = float(st.get("music_gain", 0.88))
    segs = [np.zeros(int(round(lead_in * TARGET_SR)), dtype=np.float64)]
    cursor = lead_in
    beat_groups = {}
    beat_order = []

    for x in st["sentences"]:
        bid = x["beat"]
        if bid not in beat_groups:
            beat_groups[bid] = {"id": bid, "texts": [], "start_sec": cursor, "speech_start_sec": cursor}
            beat_order.append(bid)

        tf = TAKES_DIR / x["active_take"]
        if not tf.exists():
            tf = SENT_DIR / f"{x['id']}.wav"
        sr, w = wavfile.read(str(tf))
        wf = w.astype(np.float64) / 32767.0
        if sr != TARGET_SR:
            wf = pta.normalize_voice(wf, sr)
        tempo = float(x.get("tempo", 1.0))
        if abs(tempo - 1.0) >= 0.005:
            wf = apply_atempo(wf, TARGET_SR, tempo)
        # Keep active sentence WAV synced in SENT_DIR too
        wavfile.write(str(SENT_DIR / f"{x['id']}.wav"), TARGET_SR, (np.clip(wf, -1, 1) * 32767.0).astype(np.int16))

        dur = len(wf) / TARGET_SR
        pause = max(0.04, min(1.20, float(x["pause_after"])))
        x["start_sec"] = round(cursor, 3)
        x["speech_end_sec"] = round(cursor + dur, 3)
        x["dur_sec"] = round(dur, 3)
        x["end_sec"] = round(cursor + dur + pause, 3)

        segs.append(wf)
        segs.append(np.zeros(int(round(pause * TARGET_SR)), dtype=np.float64))

        beat_groups[bid]["texts"].append(x["text"])
        beat_groups[bid]["speech_end_sec"] = cursor + dur
        cursor += dur + pause
        beat_groups[bid]["end_sec"] = cursor

    voice_mono = np.concatenate(segs)
    total_sec = len(voice_mono) / TARGET_SR
    st["total_sec"] = round(total_sec, 3)

    # Smooth ducked stereo ambient underscore
    win = int(0.30 * TARGET_SR)
    kernel = np.ones(win, dtype=np.float64) / win
    env = np.clip(np.convolve(np.abs(voice_mono), kernel, mode="same") / 0.04, 0.0, 1.0)
    bed_stereo = synthesize_ambient_bed(total_sec, sr=TARGET_SR, voice_env=env)
    mix = np.zeros((len(voice_mono), 2), dtype=np.float64)
    mix[:, 0] = voice_mono + bed_stereo[:, 0] * music_gain
    mix[:, 1] = voice_mono + bed_stereo[:, 1] * music_gain
    peak = float(np.max(np.abs(mix))) + 1e-9
    if peak > 0.88:
        mix *= 0.88 / peak

    wavfile.write(str(DRY_V2), TARGET_SR, (np.clip(voice_mono, -1, 1) * 32767.0).astype(np.int16))
    wavfile.write(str(MIX_V2), TARGET_SR, (np.clip(mix, -1, 1) * 32767.0).astype(np.int16))

    # Downsample 360 waveform peaks for crisp canvas display
    n_bins = 360
    chunk = max(1, len(voice_mono) // n_bins)
    peaks = []
    for i in range(n_bins):
        sl = voice_mono[i * chunk:(i + 1) * chunk]
        peaks.append(round(float(np.max(np.abs(sl))) if len(sl) else 0.0, 4))
    max_p = max(peaks) or 1.0
    st["waveform"] = [round(p / max_p, 3) for p in peaks]
    st["audio_rev"] = int(time.time() * 1000)

    # Update manifest v2 so video re-sync is always 1 command away once audio is approved!
    beats_out = []
    for i, bid in enumerate(beat_order):
        bg = beat_groups[bid]
        s0 = bg["start_sec"] - (lead_in if i == 0 else 0.0)
        beats_out.append({
            "id": bid,
            "text": " ".join(bg["texts"]),
            "start_sec": round(s0, 4),
            "speech_start_sec": round(bg["speech_start_sec"], 4),
            "speech_end_sec": round(bg["speech_end_sec"], 4),
            "end_sec": round(bg["end_sec"], 4),
            "speech_dur_sec": round(bg["speech_end_sec"] - bg["speech_start_sec"], 4),
        })
    MANIFEST_V2.write_text(json.dumps({
        "model": "Qwen3-TTS-12Hz-1.7B-Base",
        "sample_rate": TARGET_SR,
        "total_sec": round(total_sec, 4),
        "wav_path": str(MIX_V2),
        "dry_path": str(DRY_V2),
        "beats": beats_out,
    }, indent=2))

    save_state_and_feedback(st)
    return st


def generate_takes_for_sentence(st: dict, sid: str, n_takes: int = 3) -> list[dict]:
    """Generate N fresh local Qwen3-TTS takes for ONE sentence using its current steering controls."""
    import mlx.core as mx
    tts, stt, ref_texts = get_models()
    item = next(x for x in st["sentences"] if x["id"] == sid)
    text = item["text"].strip()
    ref_style = item.get("ref_style", "declarative")
    if ref_style not in REFS or not Path(REFS[ref_style]["path"]).exists():
        ref_style = "declarative"
    ref_path = REFS[ref_style]["path"]
    ref_txt = ref_texts.get(ref_style) or stt.generate(ref_path).text.strip()
    period_drop = bool(item.get("period_drop", True))
    temp = float(item.get("temp", 0.56))
    full_prompt = (text + " Thanks for watching.") if period_drop else text

    new_takes = []
    tmp_wav = TAKES_DIR / f"_tmp_{sid}.wav"
    base_idx = len(item["takes"])
    seed_base = int(time.time() * 100) % 90000

    for k in range(n_takes):
        best_cut, best_sr, best_asr, best_sc, best_seed = None, 24000, "", -1.0, seed_base
        for sub in range(3):
            seed = seed_base + k * 313 + sub * 97
            mx.random.seed(seed)
            chunks, sr = [], 24000
            for res in tts.generate(text=full_prompt, ref_audio=ref_path, ref_text=ref_txt, temperature=temp):
                chunks.append(np.array(res.audio, dtype=np.float64).reshape(-1))
                sr = res.sample_rate
            raw = np.concatenate(chunks)
            pk = float(np.max(np.abs(raw))) + 1e-9
            wavfile.write(str(tmp_wav), sr, (np.clip(raw / pk * 0.9, -1, 1) * 32767.0).astype(np.int16))
            asr_full = stt.generate(str(tmp_wav))
            if period_drop:
                cut, ok = pta.slice_before_tail_buffer(raw, sr, asr_full)
                if not ok:
                    continue
            else:
                cut = raw
            cut = trim_silence(cut, sr, thresh=0.006, pad_ms=35)
            pk2 = float(np.max(np.abs(cut))) + 1e-9
            wavfile.write(str(tmp_wav), sr, (np.clip(cut / pk2 * 0.9, -1, 1) * 32767.0).astype(np.int16))
            asr_clean = stt.generate(str(tmp_wav)).text.strip()
            if period_drop and ("thank" in asr_clean.lower() or "watching" in asr_clean.lower()):
                continue
            sc = pta.match_ratio(text, asr_clean)
            if sc > best_sc:
                best_sc, best_cut, best_sr, best_asr, best_seed = sc, cut, sr, asr_clean, seed
            if sc >= 0.97:
                break

        if best_cut is not None:
            up = pta.normalize_voice(best_cut, best_sr)
            t_num = base_idx + len(new_takes)
            fname = f"{sid}_take{t_num}.wav"
            wavfile.write(str(TAKES_DIR / fname), TARGET_SR, (np.clip(up, -1, 1) * 32767.0).astype(np.int16))
            tk_obj = {
                "file": fname,
                "label": f"Take {t_num} ({ref_style})",
                "dur": round(len(up) / TARGET_SR, 3),
                "asr": best_asr,
                "asr_match": round(best_sc, 3),
                "ref_style": ref_style,
                "temp": temp,
                "period_drop": period_drop,
                "seed": best_seed,
            }
            item["takes"].append(tk_obj)
            new_takes.append(tk_obj)

    tmp_wav.unlink(missing_ok=True)
    if new_takes:
        # Auto-select the highest-ASR new take and rebuild the full mix immediately!
        best_new = max(new_takes, key=lambda t: t.get("asr_match", 0.0))
        item["active_take"] = best_new["file"]
        rebuild_full_audio(st)
    return new_takes


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NBA Short — Audio Feedback & Take Studio</title>
<style>
  :root {
    --bg: #0b0f18; --card: #121826; --card2: #172033; --border: #25324a;
    --amber: #f59e0b; --amber-lt: #fcd34d; --cyan: #06b6d4; --cyan-lt: #67e8f9;
    --emerald: #10b981; --rose: #f43f5e; --text: #f1f5f9; --muted: #94a3b8; --dim: #64748b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, sans-serif; line-height: 1.45; }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 20px 20px 80px; }
  .sticky-player {
    position: sticky; top: 0; z-index: 20;
    background: rgba(11, 15, 24, 0.94); backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border); padding: 14px 0 16px;
  }
  .sticky-inner { max-width: 1120px; margin: 0 auto; padding: 0 20px; }
  .top-row { display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap; margin-bottom: 10px; }
  .title-grp h1 { margin: 0; font-size: 18px; letter-spacing: 0.2px; display: flex; align-items: center; gap: 10px; }
  .pill { font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; padding: 3px 8px; border-radius: 99px; border: 1px solid var(--border); color: var(--cyan-lt); background: rgba(6,182,212,0.1); }
  .pill.amber { color: var(--amber-lt); border-color: rgba(245,158,11,0.4); background: rgba(245,158,11,0.12); }
  .pill.green { color: #6ee7b7; border-color: rgba(16,185,129,0.4); background: rgba(16,185,129,0.12); }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button {
    cursor: pointer; border: 1px solid var(--border); background: var(--card2); color: var(--text);
    border-radius: 8px; padding: 7px 12px; font-size: 13px; font-weight: 500; transition: all 0.14s;
  }
  button:hover { border-color: #475569; background: #1e293b; }
  button.primary { background: var(--cyan); color: #08101c; border-color: var(--cyan-lt); font-weight: 700; }
  button.primary:hover { background: var(--cyan-lt); }
  button.amber-btn { background: rgba(245,158,11,0.16); color: var(--amber-lt); border-color: rgba(245,158,11,0.5); }
  button.amber-btn:hover { background: rgba(245,158,11,0.28); }
  button.active-toggle { background: rgba(6,182,212,0.2); border-color: var(--cyan); color: var(--cyan-lt); }
  button:disabled { opacity: 0.5; cursor: wait; }
  .wave-box { position: relative; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 8px 10px 6px; }
  canvas#wave { width: 100%; height: 68px; display: block; cursor: pointer; }
  .time-row { display: flex; justify-content: space-between; align-items: center; margin-top: 6px; font-size: 12px; color: var(--muted); font-family: ui-monospace, Menlo, monospace; }
  .info-banner {
    margin: 16px 0 18px; padding: 12px 15px; border-radius: 12px;
    background: linear-gradient(135deg, rgba(6,182,212,0.08), rgba(245,158,11,0.06));
    border: 1px solid var(--border); font-size: 13px; color: var(--muted);
    display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;
  }
  .info-banner strong { color: var(--text); }
  .beat-hdr {
    margin: 22px 0 8px; font-size: 12px; font-family: ui-monospace, Menlo, monospace;
    color: var(--amber-lt); letter-spacing: 0.6px; text-transform: uppercase;
    display: flex; align-items: center; gap: 8px;
  }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 14px 16px; margin-bottom: 10px; transition: border-color 0.15s, box-shadow 0.15s;
  }
  .card.playing { border-color: var(--cyan); box-shadow: 0 0 0 1px rgba(6,182,212,0.35), 0 6px 24px rgba(6,182,212,0.08); }
  .card.flagged { border-left: 4px solid var(--amber); }
  .card.approved { border-left: 4px solid var(--emerald); }
  .card-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
  .id-grp { display: flex; align-items: center; gap: 8px; }
  .sid { font-family: ui-monospace, Menlo, monospace; font-weight: 700; font-size: 13px; background: #1e293b; color: var(--cyan-lt); padding: 3px 8px; border-radius: 6px; }
  .ts { font-family: ui-monospace, Menlo, monospace; font-size: 12px; color: var(--dim); }
  .card-actions { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .card-actions button { padding: 5px 10px; font-size: 12px; }
  .script-input {
    width: 100%; background: #0c121e; border: 1px solid #223047; color: var(--text);
    border-radius: 9px; padding: 9px 11px; font-size: 15px; font-family: inherit; resize: vertical; min-height: 44px;
  }
  .script-input:focus, .comment-input:focus { outline: none; border-color: var(--cyan); }
  .row-2 { display: grid; grid-template-columns: 1fr 270px; gap: 14px; margin-top: 10px; align-items: start; }
  @media (max-width: 780px) { .row-2 { grid-template-columns: 1fr; } }
  .comment-input {
    width: 100%; background: #0d1422; border: 1px solid #26354d; color: var(--amber-lt);
    border-radius: 9px; padding: 8px 10px; font-size: 13px; font-family: inherit; min-height: 38px; resize: vertical;
  }
  .comment-input::placeholder { color: var(--dim); }
  .tag-row { display: flex; gap: 5px; flex-wrap: wrap; margin-top: 6px; }
  .tag {
    font-size: 11px; padding: 3px 8px; border-radius: 99px; cursor: pointer; user-select: none;
    border: 1px solid #293852; background: #101726; color: var(--muted); transition: all 0.12s;
  }
  .tag:hover { border-color: var(--amber); color: var(--text); }
  .tag.on { background: rgba(245,158,11,0.22); border-color: var(--amber); color: var(--amber-lt); font-weight: 600; }
  .slider-box { background: #0d1422; border: 1px solid #223047; border-radius: 10px; padding: 9px 11px; }
  .slider-lbl { display: flex; justify-content: space-between; font-size: 11px; font-family: ui-monospace, Menlo, monospace; color: var(--muted); margin-bottom: 4px; }
  .slider-lbl b { color: var(--text); }
  input[type=range] { width: 100%; accent-color: var(--cyan); margin: 2px 0 6px; }
  .regen-drawer {
    margin-top: 10px; padding: 12px; border-radius: 10px; background: #0d1422; border: 1px solid #24334b;
  }
  .regen-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; align-items: end; }
  .field label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; font-family: ui-monospace, Menlo, monospace; }
  select {
    width: 100%; background: var(--card2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 8px; font-size: 12px;
  }
  .takes-list { margin-top: 10px; display: flex; flex-direction: column; gap: 6px; }
  .take-row {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    padding: 7px 10px; border-radius: 8px; background: #121a2b; border: 1px solid #233149; font-size: 12px;
  }
  .take-row.active { border-color: var(--emerald); background: rgba(16,185,129,0.09); }
  .take-meta { color: var(--muted); font-family: ui-monospace, Menlo, monospace; font-size: 11px; }
  .toast {
    position: fixed; bottom: 20px; right: 20px; z-index: 50;
    background: #172338; border: 1px solid var(--cyan); color: var(--text);
    padding: 10px 14px; border-radius: 10px; font-size: 13px; box-shadow: 0 10px 30px rgba(0,0,0,0.45);
    opacity: 0; pointer-events: none; transition: opacity 0.2s;
  }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
  <div class="sticky-player">
    <div class="sticky-inner">
      <div class="top-row">
        <div class="title-grp">
          <h1>
            NBA Short · Audio Review Studio
            <span class="pill" id="durPill">--.-s</span>
            <span class="pill amber" id="flagPill">0 comments</span>
          </h1>
        </div>
        <div class="controls">
          <button class="primary" id="playBtn" onclick="togglePlay()">▶ Play Full</button>
          <button id="modeMixBtn" class="active-toggle" onclick="setMode('mix')">Voice + Music</button>
          <button id="modeDryBtn" onclick="setMode('dry')">Dry Voice</button>
          <button class="amber-btn" onclick="copyFeedback()">📋 Copy Notes for Agent</button>
          <button onclick="rebuildMix()">↻ Rebuild Mix</button>
        </div>
      </div>
      <div class="wave-box">
        <canvas id="wave" width="1080" height="68"></canvas>
        <div class="time-row">
          <span id="curTime">00:00.0 / 00:00.0</span>
          <span id="nowPlaying">Click waveform or any sentence · Space to Play/Pause</span>
          <span id="saveStatus" style="color:#6ee7b7">● Auto-saved to audio_feedback.json</span>
        </div>
      </div>
    </div>
  </div>

  <div class="wrap">
    <div class="info-banner">
      <div>
        <strong>How to use:</strong> Play any sentence, drop quick tags or notes (auto-saved for me to read anytime), drag the <strong>Pause After</strong> slider for instant timing fixes, or open <strong>Steer &amp; Regenerate</strong> on any single line to generate 3 fresh local <code>Qwen3-TTS</code> takes without touching the video.
      </div>
    </div>
    <div id="cards"></div>
  </div>

  <audio id="mainAudio" preload="auto"></audio>
  <audio id="clipAudio" preload="auto"></audio>
  <div id="toast" class="toast"></div>

<script>
const QUICK_TAGS = [
  "Ends too high", "Needs stronger drop", "Pause too short",
  "Pause too long", "Too fast", "Too slow", "Weird emphasis", "Pronunciation off"
];
const BEAT_COLORS = {
  s1_hook: "#f59e0b", s2_models: "#06b6d4", s3_rise: "#38bdf8",
  s4_flip: "#fbbf24", s5_mirror: "#22d3ee", s6_fabric: "#10b981", s7_outro: "#e2e8f0"
};

let state = null;
let audioMode = "mix";
let openDrawers = new Set();
let rafId = null;
let saveTimers = {};

const mainAudio = document.getElementById("mainAudio");
const clipAudio = document.getElementById("clipAudio");
const canvas = document.getElementById("wave");
const ctx = canvas.getContext("2d");

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove("show"), 2600);
}

function fmt(s) {
  s = Math.max(0, s || 0);
  const m = Math.floor(s / 60);
  const r = (s - m * 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${r}`;
}

async function fetchState() {
  const res = await fetch("/api/state");
  state = await res.json();
  loadMainAudio(false);
  renderAll();
  drawWave();
}

function loadMainAudio(keepTime = true) {
  const wasPlaying = !mainAudio.paused;
  const t = keepTime ? mainAudio.currentTime : 0;
  mainAudio.src = `/audio/${audioMode}?rev=${state.audio_rev || Date.now()}`;
  mainAudio.onloadedmetadata = () => {
    if (keepTime && t < mainAudio.duration) mainAudio.currentTime = t;
    if (wasPlaying) mainAudio.play();
    updateTimeReadout();
    drawWave();
  };
}

function setMode(m) {
  audioMode = m;
  document.getElementById("modeMixBtn").classList.toggle("active-toggle", m === "mix");
  document.getElementById("modeDryBtn").classList.toggle("active-toggle", m === "dry");
  loadMainAudio(true);
}

function togglePlay() {
  clipAudio.pause();
  if (mainAudio.paused) {
    mainAudio.play();
  } else {
    mainAudio.pause();
  }
}

function playFrom(sec) {
  clipAudio.pause();
  mainAudio.currentTime = Math.max(0, sec);
  mainAudio.play();
}

function playSentence(sid) {
  const s = state.sentences.find(x => x.id === sid);
  if (!s) return;
  mainAudio.pause();
  clipAudio.src = `/audio/take/${encodeURIComponent(s.active_take)}?rev=${state.audio_rev}`;
  clipAudio.play();
  document.getElementById("nowPlaying").textContent = `Auditioning [${sid}] (${s.dur_sec}s)`;
  highlightCard(sid);
}

function playTake(fname, label) {
  mainAudio.pause();
  clipAudio.src = `/audio/take/${encodeURIComponent(fname)}?rev=${Date.now()}`;
  clipAudio.play();
  document.getElementById("nowPlaying").textContent = `Auditioning ${label}`;
}

function highlightCard(activeSid) {
  document.querySelectorAll(".card").forEach(el => {
    el.classList.toggle("playing", el.dataset.sid === activeSid);
  });
}

function drawWave() {
  if (!state || !state.waveform) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (rect.width > 0 && (canvas.width !== Math.round(rect.width * dpr))) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(68 * dpr);
  }
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const total = state.total_sec || 60;

  // Draw beat background bands & sentence boundaries
  state.sentences.forEach((s, idx) => {
    const x0 = (s.start_sec / total) * W;
    const x1 = (s.end_sec / total) * W;
    const isFlagged = (s.comment && s.comment.trim()) || (s.tags && s.tags.length);
    ctx.fillStyle = isFlagged ? "rgba(245,158,11,0.13)" : (idx % 2 === 0 ? "rgba(255,255,255,0.025)" : "rgba(255,255,255,0.005)");
    ctx.fillRect(x0, 0, Math.max(1, x1 - x0), H);
    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x0, 0); ctx.lineTo(x0, H); ctx.stroke();
  });

  // Draw peaks colored by active beat
  const wf = state.waveform;
  const barW = W / wf.length;
  for (let i = 0; i < wf.length; i++) {
    const tBin = (i / wf.length) * total;
    const s = state.sentences.find(x => tBin >= x.start_sec && tBin < x.end_sec);
    const col = s ? (BEAT_COLORS[s.beat] || "#06b6d4") : "#475569";
    const bh = Math.max(2 * dpr, wf[i] * (H * 0.82));
    const x = i * barW;
    const y = (H - bh) / 2;
    ctx.fillStyle = (tBin <= mainAudio.currentTime) ? col : col + "66";
    ctx.fillRect(x, y, Math.max(1.5 * dpr, barW - dpr), bh);
  }

  // Neutral white playhead
  const px = (mainAudio.currentTime / total) * W;
  ctx.strokeStyle = "#f8fafc";
  ctx.lineWidth = 2 * dpr;
  ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, H); ctx.stroke();
}

function updateTimeReadout() {
  if (!state) return;
  const ct = mainAudio.currentTime || 0;
  const tot = mainAudio.duration || state.total_sec || 0;
  document.getElementById("curTime").textContent = `${fmt(ct)} / ${fmt(tot)}`;
  const active = state.sentences.find(s => ct >= s.start_sec && ct < s.end_sec);
  if (active && !mainAudio.paused) {
    highlightCard(active.id);
    document.getElementById("nowPlaying").textContent = `Speaking [${active.id}] ${active.beat_label}`;
  }
}

function tick() {
  drawWave();
  updateTimeReadout();
  if (!mainAudio.paused) rafId = requestAnimationFrame(tick);
}

mainAudio.addEventListener("play", () => {
  document.getElementById("playBtn").textContent = "⏸ Pause";
  rafId = requestAnimationFrame(tick);
});
mainAudio.addEventListener("pause", () => {
  document.getElementById("playBtn").textContent = "▶ Play Full";
  cancelAnimationFrame(rafId);
  drawWave();
});
mainAudio.addEventListener("ended", () => {
  document.getElementById("playBtn").textContent = "▶ Play Full";
  highlightCard(null);
});
canvas.addEventListener("click", (e) => {
  if (!state) return;
  const r = canvas.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
  playFrom(frac * (mainAudio.duration || state.total_sec));
});
window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) {
    e.preventDefault();
    togglePlay();
  }
});

function updatePills() {
  document.getElementById("durPill").textContent = `${(state.total_sec || 0).toFixed(2)}s`;
  const flagged = state.sentences.filter(s => (s.comment && s.comment.trim()) || (s.tags && s.tags.length)).length;
  const fp = document.getElementById("flagPill");
  fp.textContent = `${flagged} line${flagged === 1 ? "" : "s"} commented`;
}

function scheduleSave(sid, patch, doRebuild = false) {
  document.getElementById("saveStatus").textContent = "◌ Saving...";
  clearTimeout(saveTimers[sid + (doRebuild ? "_r" : "")]);
  saveTimers[sid + (doRebuild ? "_r" : "")] = setTimeout(async () => {
    const res = await fetch("/api/update", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: sid, patch, rebuild: doRebuild }),
    });
    state = await res.json();
    document.getElementById("saveStatus").textContent = "● Saved to audio_feedback.json";
    updatePills();
    if (doRebuild) {
      loadMainAudio(true);
      renderAll();
      toast(`Updated timing (${state.total_sec.toFixed(2)}s)`);
    } else {
      drawWave();
    }
  }, doRebuild ? 350 : 280);
}

function toggleTag(sid, tag) {
  const s = state.sentences.find(x => x.id === sid);
  const idx = s.tags.indexOf(tag);
  if (idx >= 0) s.tags.splice(idx, 1); else s.tags.push(tag);
  if (s.tags.length) s.approved = false;
  scheduleSave(sid, { tags: s.tags, approved: s.approved }, false);
  renderAll();
}

function toggleApprove(sid) {
  const s = state.sentences.find(x => x.id === sid);
  s.approved = !s.approved;
  scheduleSave(sid, { approved: s.approved }, false);
  renderAll();
}

function toggleDrawer(sid) {
  if (openDrawers.has(sid)) openDrawers.delete(sid); else openDrawers.add(sid);
  renderAll();
}

async function selectTake(sid, fname) {
  const res = await fetch("/api/update", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id: sid, patch: { active_take: fname }, rebuild: true }),
  });
  state = await res.json();
  loadMainAudio(true);
  renderAll();
  toast(`Switched [${sid}] to ${fname}`);
}

async function regenerateSentence(sid, btn) {
  btn.disabled = true;
  const orig = btn.textContent;
  btn.textContent = "⏳ Generating 3 takes locally...";
  toast(`Running local Qwen3-TTS on [${sid}] (first run loads model ~6s)...`);
  try {
    const s = state.sentences.find(x => x.id === sid);
    const res = await fetch("/api/regenerate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        id: sid,
        text: s.text,
        ref_style: s.ref_style,
        period_drop: s.period_drop,
        temp: s.temp,
        n_takes: 3,
      }),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    state = data.state;
    openDrawers.add(sid);
    loadMainAudio(true);
    renderAll();
    toast(`Generated ${data.new_takes.length} fresh takes for [${sid}]!`);
    playSentence(sid);
  } catch (err) {
    toast("Regen error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

async function rebuildMix() {
  const res = await fetch("/api/rebuild", { method: "POST" });
  state = await res.json();
  loadMainAudio(true);
  renderAll();
  toast(`Rebuilt full mix (${state.total_sec.toFixed(2)}s)`);
}

function copyFeedback() {
  const lines = [];
  state.sentences.forEach(s => {
    if ((s.comment && s.comment.trim()) || (s.tags && s.tags.length)) {
      const tags = s.tags.length ? `[${s.tags.join(", ")}] ` : "";
      lines.push(`- [${s.id} @ ${fmt(s.start_sec)}] "${s.text}" -> ${tags}${s.comment.trim()}`);
    }
  });
  const txt = lines.length
    ? "Audio feedback from Studio:\n" + lines.join("\n")
    : "No comments flagged yet — all lines look good!";
  navigator.clipboard.writeText(txt).then(() => toast("Copied feedback summary to clipboard!"));
}

function esc(s) {
  return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function renderAll() {
  updatePills();
  const container = document.getElementById("cards");
  let html = "";
  let lastBeat = null;

  state.sentences.forEach(s => {
    if (s.beat !== lastBeat) {
      lastBeat = s.beat;
      html += `<div class="beat-hdr"><span style="width:9px;height:9px;border-radius:50%;background:${BEAT_COLORS[s.beat]||'#06b6d4'};display:inline-block"></span>${esc(s.beat_label)}</div>`;
    }
    const isFlagged = (s.comment && s.comment.trim()) || (s.tags && s.tags.length);
    const isOpen = openDrawers.has(s.id);
    const cls = `card${isFlagged ? " flagged" : (s.approved ? " approved" : "")}`;

    html += `
      <div class="${cls}" data-sid="${s.id}">
        <div class="card-top">
          <div class="id-grp">
            <span class="sid">${s.id}</span>
            <span class="ts">${fmt(s.start_sec)} – ${fmt(s.speech_end_sec)} (${(s.dur_sec||0).toFixed(2)}s + ${s.pause_after.toFixed(2)}s pause)</span>
          </div>
          <div class="card-actions">
            <button onclick="playSentence('${s.id}')">▶ Line</button>
            <button onclick="playFrom(${s.start_sec})">▶▶ From Here</button>
            <button class="${s.approved ? 'active-toggle' : ''}" onclick="toggleApprove('${s.id}')">${s.approved ? '✓ Locked' : '✓ Good'}</button>
            <button class="amber-btn" onclick="toggleDrawer('${s.id}')">${isOpen ? '▲ Hide Steering' : '⚙ Steer &amp; Regenerate (' + s.takes.length + ')'}</button>
          </div>
        </div>

        <textarea class="script-input" rows="2" oninput="onTextEdit('${s.id}', this.value)">${esc(s.text)}</textarea>

        <div class="row-2">
          <div>
            <textarea class="comment-input" rows="2" placeholder="Leave feedback on this sentence (intonation, pause, emphasis, wording)..." oninput="onCommentEdit('${s.id}', this.value)">${esc(s.comment)}</textarea>
            <div class="tag-row">
              ${QUICK_TAGS.map(t => `<span class="tag ${s.tags.includes(t) ? 'on' : ''}" onclick="toggleTag('${s.id}', '${esc(t)}')">${esc(t)}</span>`).join("")}
            </div>
          </div>
          <div class="slider-box">
            <div class="slider-lbl"><span>Pause after line</span><b id="plbl_${s.id}">${s.pause_after.toFixed(2)}s</b></div>
            <input type="range" min="0.06" max="0.85" step="0.02" value="${s.pause_after}" oninput="onPauseSlide('${s.id}', this.value)" />
            <div class="slider-lbl"><span>Tempo nudge</span><b id="tlbl_${s.id}">${(s.tempo||1).toFixed(2)}×</b></div>
            <input type="range" min="0.92" max="1.10" step="0.01" value="${s.tempo||1.0}" oninput="onTempoSlide('${s.id}', this.value)" />
          </div>
        </div>

        ${isOpen ? `
          <div class="regen-drawer">
            <div class="regen-grid">
              <div class="field">
                <label>TODD REFERENCE STYLE</label>
                <select onchange="onSteerChange('${s.id}', 'ref_style', this.value)">
                  <option value="declarative" ${s.ref_style==='declarative'?'selected':''}>Declarative (clean period)</option>
                  <option value="energetic" ${s.ref_style==='energetic'?'selected':''}>Energetic (upbeat)</option>
                  <option value="deep" ${s.ref_style==='deep'?'selected':''}>Deep Closer (low / punchy)</option>
                </select>
              </div>
              <div class="field">
                <label>ENDING CADENCE</label>
                <select onchange="onSteerChange('${s.id}', 'period_drop', this.value === 'true')">
                  <option value="true" ${s.period_drop?'selected':''}>Hard Period Drop (2-sent slice)</option>
                  <option value="false" ${!s.period_drop?'selected':''}>Natural Open Flow</option>
                </select>
              </div>
              <div class="field">
                <label>EXPRESSIVENESS (TEMP): <b id="tmplbl_${s.id}">${(s.temp||0.56).toFixed(2)}</b></label>
                <input type="range" min="0.42" max="0.80" step="0.02" value="${s.temp||0.56}" oninput="onTempSlide('${s.id}', this.value)" />
              </div>
              <div class="field">
                <button class="primary" style="width:100%;padding:9px 12px" onclick="regenerateSentence('${s.id}', this)">⚡ Regenerate 3 Takes</button>
              </div>
            </div>
            <div class="takes-list">
              ${s.takes.slice().reverse().map(tk => `
                <div class="take-row ${tk.file === s.active_take ? 'active' : ''}">
                  <div>
                    <strong>${esc(tk.label)}</strong>
                    <span class="take-meta"> · ${(tk.dur||0).toFixed(2)}s · ${tk.period_drop ? 'period-drop' : 'open'} · temp=${tk.temp}</span>
                    <div class="take-meta">${esc(tk.asr || '')}</div>
                  </div>
                  <div style="display:flex;gap:6px">
                    <button onclick="playTake('${esc(tk.file)}', '${esc(tk.label)}')">▶ Play</button>
                    ${tk.file === s.active_take
                      ? `<span class="pill green">Active</span>`
                      : `<button class="amber-btn" onclick="selectTake('${s.id}', '${esc(tk.file)}')">Use Take</button>`}
                  </div>
                </div>
              `).join("")}
            </div>
          </div>
        ` : ""}
      </div>
    `;
  });
  container.innerHTML = html;
}

function onTextEdit(sid, val) {
  const s = state.sentences.find(x => x.id === sid);
  s.text = val;
  scheduleSave(sid, { text: val }, false);
}
function onCommentEdit(sid, val) {
  const s = state.sentences.find(x => x.id === sid);
  s.comment = val;
  scheduleSave(sid, { comment: val }, false);
}
function onPauseSlide(sid, val) {
  const v = parseFloat(val);
  const s = state.sentences.find(x => x.id === sid);
  s.pause_after = v;
  const el = document.getElementById("plbl_" + sid);
  if (el) el.textContent = v.toFixed(2) + "s";
  scheduleSave(sid, { pause_after: v }, true);
}
function onTempoSlide(sid, val) {
  const v = parseFloat(val);
  const s = state.sentences.find(x => x.id === sid);
  s.tempo = v;
  const el = document.getElementById("tlbl_" + sid);
  if (el) el.textContent = v.toFixed(2) + "×";
  scheduleSave(sid, { tempo: v }, true);
}
function onTempSlide(sid, val) {
  const v = parseFloat(val);
  const s = state.sentences.find(x => x.id === sid);
  s.temp = v;
  const el = document.getElementById("tmplbl_" + sid);
  if (el) el.textContent = v.toFixed(2);
  scheduleSave(sid, { temp: v }, false);
}
function onSteerChange(sid, key, val) {
  const s = state.sentences.find(x => x.id === sid);
  s[key] = val;
  scheduleSave(sid, { [key]: val }, false);
}

fetchState();
</script>
</body>
</html>
"""


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, code=200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path, content_type: str):
        if not path.exists():
            self.send_error(404)
            return
        data = path.read_bytes()
        # Support HTTP Range headers so HTML5 audio scrubbing works seamlessly in all browsers!
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            spec = rng[6:].split(",")[0]
            a, b = spec.split("-")
            start = int(a) if a else 0
            end = int(b) if b else len(data) - 1
            end = min(end, len(data) - 1)
            chunk = data[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        p = parsed.path
        if p == "/" or p == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif p == "/api/state":
            with _STATE_LOCK:
                st = load_or_init_state()
                if "waveform" not in st or not MIX_V2.exists():
                    st = rebuild_full_audio(st)
            self._send_json(st)
        elif p == "/audio/mix":
            self._send_file(MIX_V2, "audio/wav")
        elif p == "/audio/dry":
            self._send_file(DRY_V2, "audio/wav")
        elif p.startswith("/audio/take/"):
            fname = Path(urllib.parse.unquote(p[len("/audio/take/"):])).name
            self._send_file(TAKES_DIR / fname, "audio/wav")
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        p = parsed.path
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        if p == "/api/update":
            with _STATE_LOCK:
                st = load_or_init_state()
                sid = body.get("id")
                patch = body.get("patch") or {}
                item = next((x for x in st["sentences"] if x["id"] == sid), None)
                if item is None:
                    self._send_json({"error": "Unknown sentence id"}, 404)
                    return
                for k in ("text", "comment", "tags", "approved", "pause_after", "tempo", "ref_style", "period_drop", "temp", "active_take"):
                    if k in patch:
                        item[k] = patch[k]
                if body.get("rebuild"):
                    st = rebuild_full_audio(st)
                else:
                    save_state_and_feedback(st)
            self._send_json(st)
        elif p == "/api/rebuild":
            with _STATE_LOCK:
                st = load_or_init_state()
                st = rebuild_full_audio(st)
            self._send_json(st)
        elif p == "/api/regenerate":
            sid = body.get("id")
            with _STATE_LOCK:
                st = load_or_init_state()
                item = next((x for x in st["sentences"] if x["id"] == sid), None)
                if item is None:
                    self._send_json({"error": "Unknown sentence id"}, 404)
                    return
                for k in ("text", "ref_style", "period_drop", "temp"):
                    if k in body:
                        item[k] = body[k]
                try:
                    new_takes = generate_takes_for_sentence(st, sid, n_takes=int(body.get("n_takes", 3)))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 500)
                    return
            self._send_json({"state": st, "new_takes": new_takes})
        else:
            self.send_error(404)


def main():
    with _STATE_LOCK:
        st = load_or_init_state()
        rebuild_full_audio(st)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), StudioHandler)
    print(f"Audio Review & Take Studio running at http://127.0.0.1:{PORT}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
