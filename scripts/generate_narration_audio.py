"""
Synthesize studio-quality first-person narration using local Kokoro-82M-mlx
(from /Users/toddsherman/Local Models/Kokoro-82M-mlx), measure exact beat timestamps
to the millisecond, and mix with a subtle, warm stereo ambient underscore for the
81-Year NBA Shorts & Socks data story video.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, resample_poly
from mlx_audio.tts.utils import load_model

MODEL_PATH = "/Users/toddsherman/Local Models/Kokoro-82M-mlx"
OUT_DIR = Path("exports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Crisp, punchy ~85-second first-person documentary script (spelled-out years & decimals for clear prosody)
BEATS = [
    {
        "id": "act1_hook",
        "act": "hook",
        "pre_pad": 0.55,
        "post_pad": 0.45,
        "text": (
            "I kept wondering how much NBA shorts actually changed over time, "
            "and whether socks moved with them. "
            "So I pulled every single season of NBA history, from nineteen forty-six to today."
        ),
    },
    {
        "id": "act2_model",
        "act": "model",
        "pre_pad": 0.30,
        "post_pad": 0.40,
        "text": (
            "Using local computer-vision models and each player's official height, "
            "I measured thirty-seven hundred pairs of shorts and twenty-four hundred pairs of socks in three-D, "
            "correcting for body pose and filtering out full-length compression tights."
        ),
    },
    {
        "id": "act3_pioneers",
        "act": "timeline_pioneers",
        "pre_pad": 0.25,
        "post_pad": 0.30,
        "text": (
            "Watch the silhouette and the chart scrub across eighty-one seasons. "
            "Early on, both stayed short: eleven-inch shorts, and six-inch socks."
        ),
    },
    {
        "id": "act3_tubesocks",
        "act": "timeline_tubesocks",
        "pre_pad": 0.20,
        "post_pad": 0.30,
        "text": (
            "In the sixties and seventies, striped tube socks surged past ten inches, "
            "peaking in nineteen seventy-eight right as shorts hit their all-time low."
        ),
    },
    {
        "id": "act3_baggy",
        "act": "timeline_baggy",
        "pre_pad": 0.20,
        "post_pad": 0.35,
        "text": (
            "Then in the late eighties, the curves crossed. "
            "Shorts ballooned nearly eight inches down past the knee, peaking at eighteen point five inches in two thousand four, "
            "while socks plunged seven inches to the ankle."
        ),
    },
    {
        "id": "act3_modern",
        "act": "timeline_modern",
        "pre_pad": 0.20,
        "post_pad": 0.45,
        "text": (
            "Since the mid two-thousands, both curves reversed together: "
            "shorts pulled back nearly two inches, and crew socks climbed back past five."
        ),
    },
    {
        "id": "act4_corr",
        "act": "stats_corr",
        "pre_pad": 0.30,
        "post_pad": 0.30,
        "text": (
            "Since nineteen sixty-five, the inverse correlation is striking: "
            "negative zero point nine zero raw, and negative zero point nine three smoothed, "
            "holding up even over three- and five-year changes."
        ),
    },
    {
        "id": "act4_leadlag",
        "act": "stats_leadlag",
        "pre_pad": 0.25,
        "post_pad": 0.45,
        "text": (
            "Even wilder: socks lead shorts by five years. "
            "Shift the sock curve forward five seasons, and they lock together at negative zero point nine eight. "
            "Players change socks overnight, while team shorts wait for uniform redesigns."
        ),
    },
    {
        "id": "act5_fabric_macro",
        "act": "stats_fabric",
        "pre_pad": 0.30,
        "post_pad": 0.45,
        "text": (
            "Two final surprises. For sixty years, shorts plus socks stayed almost constant around twenty-two inches of total fabric, "
            "just sliding up and down the leg. "
            "Yet within any single season, player-to-player correlation is near zero, "
            "proving this is a generational fashion wave."
        ),
    },
    {
        "id": "act6_outro",
        "act": "outro",
        "pre_pad": 0.35,
        "post_pad": 1.60,
        "text": (
            "Eighty-one years of NBA style, measured and mapped season by season."
        ),
    },
]


def trim_silence(x: np.ndarray, sr: int, thresh: float = 0.008, pad_ms: int = 35) -> np.ndarray:
    nz = np.where(np.abs(x) > thresh)[0]
    if len(nz) == 0:
        return x
    pad = int(sr * pad_ms / 1000.0)
    s = max(0, int(nz[0]) - pad)
    e = min(len(x), int(nz[-1]) + pad)
    return x[s:e]


def synthesize_ambient_bed(total_sec: float, sr: int = 48000, voice_env: np.ndarray | None = None) -> np.ndarray:
    """
    Create a warm, unobtrusive documentary ambient synth pad (Cmaj9 -> Am9 -> Fmaj7 -> G6)
    with gentle stereo width, soft low-pass warmth, and smooth voice-aware ducking.
    """
    n = int(round(total_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr

    # 4-chord warm progression cycling every 16 seconds (4s per chord)
    chords = [
        [130.81, 196.00, 246.94, 293.66, 329.63],  # Cmaj9 (C3, G3, B3, D4, E4)
        [110.00, 164.81, 196.00, 246.94, 329.63],  # Am9   (A2, E3, G3, B3, E4)
        [87.31,  130.81, 164.81, 220.00, 261.63],  # Fmaj7 (F2, C3, E3, A3, C4)
        [98.00,  146.83, 196.00, 246.94, 329.63],  # G6    (G2, D3, G3, B3, E4)
    ]
    chord_dur = 4.5
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    n_chords = int(math.ceil(total_sec / chord_dur)) + 1
    for ci in range(n_chords):
        t0 = ci * chord_dur
        t1 = (ci + 1) * chord_dur
        # Crossfade overlap of 1.2s for glassy seamless pad transitions
        s_idx = max(0, int((t0 - 0.6) * sr))
        e_idx = min(n, int((t1 + 0.6) * sr))
        if e_idx <= s_idx:
            continue
        seg_t = t[s_idx:e_idx]
        # Smooth raised-cosine envelope over chord window
        u = np.clip((seg_t - (t0 - 0.6)) / ((t1 + 0.6) - (t0 - 0.6)), 0.0, 1.0)
        env = np.sin(np.pi * u) ** 1.35

        notes = chords[ci % len(chords)]
        seg_l = np.zeros_like(seg_t)
        seg_r = np.zeros_like(seg_t)
        for ni, f in enumerate(notes):
            amp = 0.26 if ni == 0 else (0.16 if ni <= 2 else 0.10)
            # Gentle chorus detuning L/R
            det = 1.0 + (0.0018 if ni % 2 == 0 else -0.0018)
            pan = 0.35 + 0.30 * (ni / max(1, len(notes) - 1))
            sig_a = np.sin(2 * np.pi * f * seg_t) + 0.22 * np.sin(2 * np.pi * 2.0 * f * seg_t)
            sig_b = np.sin(2 * np.pi * (f * det) * seg_t + 0.7) + 0.18 * np.sin(2 * np.pi * 2.0 * f * det * seg_t + 0.4)
            seg_l += amp * ((1.0 - pan) * sig_a + pan * sig_b)
            seg_r += amp * (pan * sig_a + (1.0 - pan) * sig_b)

        left[s_idx:e_idx] += seg_l * env
        right[s_idx:e_idx] += seg_r * env

    # Subtle gentle pulse (66 BPM soft muted sub-kick shimmer, very quiet)
    beat_period = 60.0 / 68.0
    n_beats = int(total_sec / beat_period)
    for b in range(n_beats):
        tb = b * beat_period
        si = int(tb * sr)
        ei = min(n, si + int(0.18 * sr))
        if ei <= si:
            continue
        bt = np.arange(ei - si) / sr
        kick = 0.14 * np.sin(2 * np.pi * (72.0 * np.exp(-bt * 16.0) + 42.0) * bt) * np.exp(-bt * 18.0)
        left[si:ei] += kick
        right[si:ei] += kick

    # Warm low-pass at 900 Hz so music never competes with voice intelligibility (1-5 kHz)
    b_lp, a_lp = butter(3, 850.0 / (0.5 * sr), btype="low")
    left = filtfilt(b_lp, a_lp, left)
    right = filtfilt(b_lp, a_lp, right)

    # Normalize bed level to subtle -23 dB (~0.068 RMS) and duck gently under speech
    rms = math.sqrt(float(np.mean(0.5 * (left**2 + right**2)))) + 1e-9
    gain = 0.055 / rms
    left *= gain
    right *= gain

    # Fade in (1.0s) and fade out (2.2s)
    fi = min(n, int(1.0 * sr))
    fo = min(n, int(2.2 * sr))
    left[:fi] *= np.linspace(0.0, 1.0, fi)
    right[:fi] *= np.linspace(0.0, 1.0, fi)
    left[-fo:] *= np.linspace(1.0, 0.0, fo)
    right[-fo:] *= np.linspace(1.0, 0.0, fo)

    if voice_env is not None and len(voice_env) == n:
        # Duck music by ~3.5 dB when speaking, swell gracefully during pauses/outro
        duck = 1.0 - 0.36 * voice_env
        left *= duck
        right *= duck

    return np.stack([left, right], axis=1)


def main():
    t0 = time.time()
    print(f"Loading Kokoro-82M-mlx from {MODEL_PATH}...", flush=True)
    model = load_model(MODEL_PATH)

    voice_name = "am_fenrir"
    speed = 1.12
    target_sr = 48000

    beat_records = []
    voice_segments = []
    cursor = 0.0

    for b in BEATS:
        chunks = []
        src_sr = 24000
        for res in model.generate(text=b["text"], voice=voice_name, speed=speed):
            chunks.append(np.array(res.audio, dtype=np.float64).reshape(-1))
            src_sr = res.sample_rate
        raw = trim_silence(np.concatenate(chunks), src_sr)
        # Upsample cleanly from 24 kHz -> 48 kHz
        up = resample_poly(raw, target_sr // math.gcd(target_sr, src_sr), src_sr // math.gcd(target_sr, src_sr))

        # Subtle warm broadcast vocal EQ: 75 Hz high-pass to remove sub-rumble
        bh, ah = butter(2, 75.0 / (0.5 * target_sr), btype="high")
        up = filtfilt(bh, ah, up)

        # Normalize each clip gently to consistent conversational RMS (~0.145)
        rms = math.sqrt(float(np.mean(up**2))) + 1e-9
        up = up * (0.145 / rms)
        # Soft limiter so peaks never clip
        up = np.tanh(up / 0.85) * 0.85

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

        beat_records.append({
            "id": b["id"],
            "act": b["act"],
            "text": b["text"],
            "start_sec": round(start_sec, 4),
            "speech_start_sec": round(speech_start, 4),
            "speech_end_sec": round(speech_end, 4),
            "end_sec": round(end_sec, 4),
            "speech_dur_sec": round(speech_dur, 4),
        })
        print(f"  [{b['id']:18s}] {start_sec:6.2f}s -> {end_sec:6.2f}s (speech {speech_dur:5.2f}s)", flush=True)
        cursor = end_sec

    voice_mono = np.concatenate(voice_segments)
    total_sec = len(voice_mono) / target_sr

    # Build smooth speech activity envelope for musical ducking
    win = int(0.35 * target_sr)
    abs_v = np.abs(voice_mono)
    kernel = np.ones(win, dtype=np.float64) / win
    env = np.convolve(abs_v, kernel, mode="same")
    env = np.clip(env / 0.04, 0.0, 1.0)

    bed_stereo = synthesize_ambient_bed(total_sec, sr=target_sr, voice_env=env)

    # Mix centered voice + subtle stereo ambient pad
    mix = np.zeros((len(voice_mono), 2), dtype=np.float64)
    mix[:, 0] = voice_mono + bed_stereo[:, 0]
    mix[:, 1] = voice_mono + bed_stereo[:, 1]

    # Final peak normalize to -1.2 dB (~0.87)
    peak = float(np.max(np.abs(mix))) + 1e-9
    if peak > 0.87:
        mix *= 0.87 / peak

    wav_out = OUT_DIR / "_soundtrack.wav"
    wavfile.write(wav_out, target_sr, (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16))

    manifest = {
        "voice": voice_name,
        "sample_rate": target_sr,
        "total_sec": round(total_sec, 4),
        "wav_path": str(wav_out),
        "beats": beat_records,
    }
    man_out = OUT_DIR / "_audio_manifest.json"
    man_out.write_text(json.dumps(manifest, indent=2))
    print(f"\nDONE in {time.time()-t0:.2f}s! Total duration: {total_sec:.2f}s -> {wav_out} ({wav_out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
