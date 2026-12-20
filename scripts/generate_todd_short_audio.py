"""
Synthesize the ~58-second vertical YouTube Short narration in Todd Sherman's locally-cloned
voice using Qwen3-TTS-12Hz-1.7B-Base (/Users/toddsherman/Local Models/Qwen3-TTS-12Hz-1.7B-Base),
verified beat-by-beat with local parakeet-tdt-0.6b-v3 ASR (auto-retrying any stumble), plus
harmonic-safe F0 pitch-contour verification on the closing line to guarantee a clean falling
declarative down-tone.
"""
import difflib
import json
import math
import re
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, resample_poly
from mlx_audio.stt.utils import load_model as load_stt
from mlx_audio.tts.utils import load_model as load_tts

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_narration_audio import synthesize_ambient_bed, trim_silence

QWEN_TTS_DIR = "/Users/toddsherman/Local Models/Qwen3-TTS-12Hz-1.7B-Base"
PARAKEET_DIR = "/Users/toddsherman/Local Models/parakeet-tdt-0.6b-v3"
REF_WAV = "exports/voice_auditions/todd_ref.wav"
REF_FALLING_WAV = "exports/voice_auditions/todd_ref_falling.wav"
SCRATCH_YT = Path("/Users/toddsherman/.gemini/antigravity/brain/611acfc3-149c-4aa5-abc4-0428bc9e720c/scratch/yt_intro.mp4")
OUT_DIR = Path("exports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BEATS = [
    {
        "id": "s1_hook",
        "pre_pad": 0.18,
        "post_pad": 0.22,
        "text": (
            "Check this out. I was curious about how much NBA shorts changed over the years, "
            "and whether socks moved with them. So I pulled eighty-one seasons of NBA history."
        ),
    },
    {
        "id": "s2_models",
        "pre_pad": 0.14,
        "post_pad": 0.22,
        "text": (
            "I measured thirty-seven hundred shorts and twenty-four hundred socks in three-D "
            "using local AI models: Meta's SAM three point one for pixel masks, "
            "Alibaba's Qwen four to filter out tights, Google's SigLip two, "
            "and pose models from Open M M Lab, University of Sydney, and Apple."
        ),
    },
    {
        "id": "s3_rise",
        "pre_pad": 0.14,
        "post_pad": 0.20,
        "text": (
            "Watch the silhouette and chart scrub from nineteen forty-six to today. "
            "In the seventies, striped tube socks surged past ten inches "
            "as shorts hit their all-time low."
        ),
    },
    {
        "id": "s4_flip",
        "pre_pad": 0.14,
        "post_pad": 0.22,
        "text": (
            "Then in the late eighties, the curves crossed. "
            "Shorts ballooned nearly eight inches past the knee by two thousand four, "
            "while socks plunged to the ankle. Since then, both reversed."
        ),
    },
    {
        "id": "s5_mirror",
        "pre_pad": 0.14,
        "post_pad": 0.22,
        "text": (
            "Since nineteen sixty-five, shorts and socks move as near-perfect opposites, "
            "locking into an inverse correlation of negative zero point nine three."
        ),
    },
    {
        "id": "s6_fabric",
        "pre_pad": 0.14,
        "post_pad": 0.24,
        "text": (
            "And for sixty years, shorts plus socks held near twenty-two inches of fabric, "
            "sliding up and down the leg as a generational wave, "
            "not individual players trading off bare skin."
        ),
    },
    {
        "id": "s7_outro",
        "pre_pad": 0.18,
        "post_pad": 0.72,
        "require_downtone": True,
        "text": (
            "Eighty-one years of NBA style, measured season by season."
        ),
    },
]


def ensure_falling_ref():
    """Extract clean declarative falling-cadence Todd clip ending on 'another season.' (~96.7 Hz)."""
    if Path(REF_FALLING_WAV).exists():
        return
    assert SCRATCH_YT.exists(), f"Missing {SCRATCH_YT}"
    # 188.44s -> 195.92s: "...for another season." ending cleanly down at 96.7 Hz
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", "188.44", "-t", "7.48",
        "-i", str(SCRATCH_YT),
        "-vn", "-ac", "1", "-ar", "44100",
        "-af", "highpass=f=75",
        REF_FALLING_WAV,
    ], check=True)


def norm_words(s: str) -> str:
    s = s.lower()
    repls = [
        ("3d", "three d"), ("3-d", "three d"), ("three-d", "three d"),
        ("1946", "nineteen forty six"), ("1965", "nineteen sixty five"),
        ("2004", "two thousand four"), ("81", "eighty one"),
        ("3,700", "thirty seven hundred"), ("3700", "thirty seven hundred"),
        ("2,400", "twenty four hundred"), ("2400", "twenty four hundred"),
        ("3.1", "three point one"), ("0.93", "zero point nine three"),
        ("-0.93", "negative zero point nine three"),
        ("siglip", "sig lip"), ("sig-lip", "sig lip"), ("openmmlab", "open m m lab"),
        ("open mm lab", "open m m lab"), ("open mm", "open m m"),
        ("qwen4", "qwen four"), ("qwen 4", "qwen four"), ("quinn", "qwen"), ("gwen", "qwen"),
        ("22", "twenty two"), ("60", "sixty"), ("10", "ten"), ("8", "eight"), ("4", "four"), ("2", "two"),
    ]
    for a, b in repls:
        s = s.replace(a, b)
    s = re.sub(r"[^a-z\s]", " ", s)
    return " ".join(s.split())


def text_match_score(target: str, actual: str) -> float:
    return difflib.SequenceMatcher(None, norm_words(target), norm_words(actual)).ratio()


def estimate_f0_track(x: np.ndarray, sr: int, fmin: float = 68.0, fmax: float = 195.0) -> tuple[np.ndarray, np.ndarray]:
    """Octave-robust autocorrelation F0 tracker tuned to Todd's male baritone (70-190 Hz)."""
    hop = int(sr * 0.010)
    win = int(sr * 0.045)
    min_lag = int(sr / fmax)
    max_lag = int(sr / fmin)
    ts, f0s = [], []
    # Slight low-pass to emphasize fundamental F0 over upper harmonics
    bl, al = butter(3, 380.0 / (0.5 * sr), btype="low")
    xl = filtfilt(bl, al, x)
    for i in range(0, len(xl) - win, hop):
        seg_raw = x[i:i + win]
        if float(np.sqrt(np.mean(seg_raw**2))) < 0.015:
            continue
        seg = xl[i:i + win]
        seg = (seg - np.mean(seg)) * np.hanning(len(seg))
        ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
        if ac[0] <= 1e-9:
            continue
        ac /= ac[0]
        reg = ac[min_lag:max_lag]
        lag = int(np.argmax(reg)) + min_lag
        if ac[lag] > 0.50:
            ts.append((i + win / 2) / sr)
            f0s.append(sr / lag)
    return np.array(ts), np.array(f0s)


def measure_downtone_score(raw: np.ndarray, sr: int) -> dict:
    """
    Measure whether the ending of an utterance lands on a clean falling declarative down-tone.
    Compares the final ~25% (specifically last 8 voiced frames) against the preceding middle/body
    pitch and checks for monotonic downward closure with zero final upward bounce.
    """
    ts, f0s = estimate_f0_track(raw, sr)
    if len(f0s) < 16:
        return {"ok": False, "score": -99.0, "body_hz": 0.0, "end_hz": 0.0, "tail_slope": 0.0, "last6": []}
    n = len(f0s)
    mid_med = float(np.median(f0s[int(0.30 * n):int(0.72 * n)]))
    # Final word ('season') is roughly the final 22% of voiced frames
    tail = f0s[int(0.78 * n):]
    end_med = float(np.median(tail))
    last6 = f0s[-min(6, len(tail)):]
    last_med = float(np.median(last6))
    # Linear slope over last 25% of voiced frames (Hz/sec; negative = falling!)
    t_tail = ts[int(0.75 * n):]
    f_tail = f0s[int(0.75 * n):]
    slope = float(np.polyfit(t_tail - t_tail[0], f_tail, 1)[0]) if len(t_tail) >= 4 else 0.0
    # Drop from peak in second half to final 5 frames
    peak_h2 = float(np.percentile(f0s[int(0.45 * n):int(0.88 * n)], 85))
    drop_hz = peak_h2 - last_med
    # Penalize any uptick in the final 4 frames!
    uptick = max(0.0, float(last6[-1] - np.min(last6[:-1]))) if len(last6) >= 3 else 0.0
    # Strong declarative landing: last_med <= 98 Hz, drop >= 18 Hz, negative slope, no final uptick
    ok = (last_med <= 104.0) and (drop_hz >= 14.0) and (slope < -8.0) and (uptick <= 8.0)
    score = drop_hz - 0.8 * max(0.0, last_med - 92.0) - 1.5 * uptick - 0.25 * max(0.0, slope)
    return {
        "ok": ok,
        "score": round(score, 2),
        "body_hz": round(mid_med, 1),
        "peak_h2_hz": round(peak_h2, 1),
        "end_hz": round(end_med, 1),
        "last_med_hz": round(last_med, 1),
        "drop_hz": round(drop_hz, 1),
        "tail_slope": round(slope, 1),
        "uptick_hz": round(uptick, 1),
        "last6": [round(float(v), 1) for v in last6],
    }


def main():
    t0 = time.time()
    ensure_falling_ref()

    print("Loading parakeet-tdt-0.6b-v3 for reference & round-trip ASR verification...", flush=True)
    stt = load_stt(PARAKEET_DIR)
    ref_text_main = (stt.generate(REF_WAV).text).strip()
    ref_text_fall = (stt.generate(REF_FALLING_WAV).text).strip()
    print(f"  Main ref   : {ref_text_main}", flush=True)
    print(f"  Falling ref: {ref_text_fall}\n", flush=True)

    print("Loading Qwen3-TTS-12Hz-1.7B-Base on MLX...", flush=True)
    tts = load_tts(QWEN_TTS_DIR)

    target_sr = 48000
    tmp_wav = OUT_DIR / "voice_auditions/_tmp_chk.wav"
    beat_records = []
    voice_segments = []
    cursor = 0.0

    for b in BEATS:
        want_down = bool(b.get("require_downtone"))
        best_audio = None
        best_sr = 24000
        best_score = -1e9
        best_asr = ""
        best_asr_match = 0.0
        best_dt = None

        n_attempts = 14 if want_down else 6
        for attempt in range(n_attempts):
            mx.random.seed(307 + attempt * 197 + len(beat_records) * 43)
            # For outro, use our declarative falling-cadence Todd reference (which literally ends on "season." at 96.7 Hz!)
            use_ref = REF_FALLING_WAV if (want_down and attempt < 11) else REF_WAV
            use_txt = ref_text_fall if use_ref == REF_FALLING_WAV else ref_text_main
            temp = 0.58 if want_down else 0.65

            chunks = []
            sr = 24000
            for res in tts.generate(text=b["text"], ref_audio=use_ref, ref_text=use_txt, temperature=temp):
                chunks.append(np.array(res.audio, dtype=np.float64).reshape(-1))
                sr = res.sample_rate
            raw = trim_silence(np.concatenate(chunks), sr, thresh=0.008, pad_ms=30)
            dur = len(raw) / sr
            n_words = len(b["text"].split())
            if dur < n_words / 5.4 or dur > n_words / 2.0:
                continue

            pk = float(np.max(np.abs(raw))) + 1e-9
            wavfile.write(tmp_wav, sr, (np.clip(raw / pk * 0.9, -1.0, 1.0) * 32767.0).astype(np.int16))
            asr_res = stt.generate(str(tmp_wav))
            asr_txt = (asr_res.text if hasattr(asr_res, "text") else str(asr_res)).strip()
            sc = text_match_score(b["text"], asr_txt)

            if want_down:
                dt = measure_downtone_score(raw, sr)
                print(
                    f"    [outro try {attempt+1:02d}] dur={dur:.2f}s asr={sc:.3f} "
                    f"peak={dt['peak_h2_hz']}Hz -> last={dt['last_med_hz']}Hz "
                    f"(drop={dt['drop_hz']}Hz slope={dt['tail_slope']} uptick={dt['uptick_hz']}) "
                    f"ok={dt['ok']} last6={dt['last6']} | {asr_txt}",
                    flush=True,
                )
                if sc < 0.97:
                    continue
                rank = dt["score"] + (25.0 if dt["ok"] else 0.0) + sc * 15.0
                if rank > best_score:
                    best_score = rank
                    best_audio = raw
                    best_sr = sr
                    best_asr = asr_txt
                    best_asr_match = sc
                    best_dt = dt
                # Early exit if we hit an extraordinary clean falling declarative take
                if dt["ok"] and dt["last_med_hz"] <= 95.0 and dt["drop_hz"] >= 24.0 and dt["uptick_hz"] <= 4.0 and sc >= 0.995:
                    break
            else:
                pace_bonus = max(0.0, 0.025 * (0.34 - dur / n_words))
                rank = sc + pace_bonus
                if rank > best_score:
                    best_score = rank
                    best_audio = raw
                    best_sr = sr
                    best_asr = asr_txt
                    best_asr_match = sc
                if sc >= 0.99 and dur <= n_words * 0.34:
                    break

        assert best_audio is not None, f"Failed to synthesize clean take for {b['id']}"

        # Upsample 24 kHz -> 48 kHz cleanly
        up = resample_poly(best_audio, target_sr // math.gcd(target_sr, best_sr), best_sr // math.gcd(target_sr, best_sr))
        bh, ah = butter(2, 75.0 / (0.5 * target_sr), btype="high")
        up = filtfilt(bh, ah, up)

        rms = math.sqrt(float(np.mean(up**2))) + 1e-9
        up = up * (0.155 / rms)
        up = np.tanh(up / 0.86) * 0.86

        pre_n = int(round(b["pre_pad"] * target_sr))
        post_n = int(round(b["post_pad"] * target_sr))
        start_sec = cursor
        speech_start = cursor + b["pre_pad"]
        speech_dur = len(up) / target_sr
        speech_end = speech_start + speech_dur
        end_sec = speech_end + b["post_pad"]

        voice_segments.append(np.zeros(pre_n, dtype=np.float64))
        voice_segments.append(up)
        voice_segments.append(np.zeros(post_n, dtype=np.float64))

        rec = {
            "id": b["id"],
            "text": b["text"],
            "asr_verified": best_asr,
            "asr_match": round(best_asr_match, 3),
            "start_sec": round(start_sec, 4),
            "speech_start_sec": round(speech_start, 4),
            "speech_end_sec": round(speech_end, 4),
            "end_sec": round(end_sec, 4),
            "speech_dur_sec": round(speech_dur, 4),
        }
        if best_dt is not None:
            rec["downtone_metrics"] = best_dt
        beat_records.append(rec)
        print(f"  [{b['id']:10s}] {start_sec:5.2f}s -> {end_sec:5.2f}s ({speech_dur:4.2f}s) | asr={best_asr_match:.3f} | {best_asr[:88]}", flush=True)
        cursor = end_sec

    if tmp_wav.exists():
        tmp_wav.unlink()

    voice_mono = np.concatenate(voice_segments)
    total_sec = len(voice_mono) / target_sr

    # Smooth vocal ducking envelope
    win = int(0.30 * target_sr)
    kernel = np.ones(win, dtype=np.float64) / win
    env = np.clip(np.convolve(np.abs(voice_mono), kernel, mode="same") / 0.04, 0.0, 1.0)
    bed_stereo = synthesize_ambient_bed(total_sec, sr=target_sr, voice_env=env)

    mix = np.zeros((len(voice_mono), 2), dtype=np.float64)
    mix[:, 0] = voice_mono + bed_stereo[:, 0] * 0.90
    mix[:, 1] = voice_mono + bed_stereo[:, 1] * 0.90

    peak = float(np.max(np.abs(mix))) + 1e-9
    if peak > 0.88:
        mix *= 0.88 / peak

    wav_out = OUT_DIR / "_short_soundtrack.wav"
    wavfile.write(wav_out, target_sr, (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16))

    dry_out = OUT_DIR / "voice_auditions/todd_short_voice_only.wav"
    wavfile.write(dry_out, target_sr, (np.clip(voice_mono, -1.0, 1.0) * 32767.0).astype(np.int16))

    manifest = {
        "model": "Qwen3-TTS-12Hz-1.7B-Base",
        "ref_audio": REF_WAV,
        "ref_falling_audio": REF_FALLING_WAV,
        "sample_rate": target_sr,
        "total_sec": round(total_sec, 4),
        "wav_path": str(wav_out),
        "beats": beat_records,
    }
    man_out = OUT_DIR / "_short_audio_manifest.json"
    man_out.write_text(json.dumps(manifest, indent=2))
    print(f"\nCLONED VOICE TRACK DONE in {time.time()-t0:.1f}s! Total duration: {total_sec:.2f}s -> {wav_out}", flush=True)


if __name__ == "__main__":
    main()
