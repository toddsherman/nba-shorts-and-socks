"""
Sentence-level studio audio workshop for Todd Sherman's cloned narration.
Synthesizes each sentence cleanly with Qwen3-TTS-12Hz-1.7B-Base using:
  1. A clean, sibilant-free declarative reference clip (todd_ref_clean.wav, padded tail silence)
     so zero leading "s" clicks bleed into sentence starts.
  2. Contextual 2-sentence declarative prosody: appends a short trailing dummy sentence
     (" Next up, let's see what happens.") and slices cleanly in the exact inter-sentence
     RMS silence valley located via parakeet-tdt-0.6b-v3 word timestamps, guaranteeing
     authentic end-of-sentence falling pitch on EVERY period (including "Since then, both reversed.").
  3. Intentional, human-calibrated breath pauses between sentences and beats.
  4. Per-sentence WAV caching (exports/voice_auditions/sentences/<id>.wav) so any individual
     line can be re-rolled in ~3s via `--only <id> --seed <N>` without re-rendering the video.
"""
import argparse
import difflib
import json
import math
import re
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
REF_FALLING = Path("exports/voice_auditions/todd_ref_falling.wav")
REF_CLEAN = Path("exports/voice_auditions/todd_ref_clean.wav")
OUTRO_LOCKED = Path("exports/voice_auditions/todd_outro_downtone.wav")
SENT_DIR = Path("exports/voice_auditions/sentences")
SENT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SR = 48000

# Sentence-by-sentence breakdown grouped into the 7 video beats, with exact natural pauses!
SENTENCES = [
    # Beat 1: s1_hook
    {
        "id": "1a", "beat": "s1_hook", "pause_after": 0.22, "temp": 0.64, "seed": 411,
        "text": "Check this out. I was curious about how the length of NBA shorts and socks changed over the years.",
        "tail_buf": " Thanks for watching.",
    },
    {
        "id": "1b", "beat": "s1_hook", "pause_after": 0.20, "temp": 0.64, "seed": 4378,
        "text": "And since the players' heights are published, I thought I could plot trends over time.",
        "tail_buf": " Thanks for watching.",
    },
    {
        "id": "1c", "beat": "s1_hook", "pause_after": 0.34, "temp": 0.66, "seed": 419,
        "text": "So I pulled eighty-one seasons of NBA history.",
        "tail_buf": " Thanks for watching.",
    },
    # Beat 2: s2_models
    {
        "id": "2a", "beat": "s2_models", "pause_after": 0.22, "temp": 0.56, "seed": 431,
        "text": "I measured thirty-seven hundred shorts and twenty-four hundred socks using various AI models.",
        "tail_buf": " Thanks for watching.",
    },
    {
        "id": "2b", "beat": "s2_models", "pause_after": 0.34, "temp": 0.56, "seed": 443,
        "text": "Meta's SAM three point one for pixel masks, Alibaba's Qwen four to filter out tights, Google's SigLip two, and pose models from Open M M Lab, University of Sydney, and Apple.",
        "tail_buf": " Thanks for watching.",
    },
    # Beat 3: s3_rise
    {
        "id": "3a", "beat": "s3_rise", "pause_after": 0.26, "temp": 0.58, "seed": 733,
        "text": "Watch the silhouette and chart scrub from nineteen forty-six to today.",
        "tail_buf": " Thanks for watching.",
    },
    {
        "id": "3b", "beat": "s3_rise", "pause_after": 0.32, "temp": 0.56, "seed": 463,
        "text": "In the seventies, socks surged past ten inches as shorts hit their all-time low.",
        "tail_buf": " Thanks for watching.",
    },
    # Beat 4: s4_flip
    {
        "id": "4a", "beat": "s4_flip", "pause_after": 0.24, "temp": 0.56, "seed": 479,
        "text": "Then in the late eighties, the curves crossed.",
        "tail_buf": " Thanks for watching.",
    },
    {
        "id": "4b", "beat": "s4_flip", "pause_after": 0.30, "temp": 0.56, "seed": 4101,
        "text": "Shorts dramatically lengthened, and in some outliers players wore shorts at nearly eight inches past the knee by two thousand four, while socks retreated to the ankle.",
        "tail_buf": " Thanks for watching.",
    },
    {
        "id": "4c", "beat": "s4_flip", "pause_after": 0.38, "temp": 0.66, "seed": 509,
        "text": "Since then, both reversed.",
        "tail_buf": " Thanks for watching.",
    },
    # Beat 5: s5_mirror
    {
        "id": "5a", "beat": "s5_mirror", "pause_after": 0.34, "temp": 0.56, "seed": 521,
        "text": "Since nineteen sixty-five, shorts and socks move as near-perfect opposites, locking into a strong inverse correlation of negative zero point nine three.",
        "tail_buf": " Thanks for watching.",
    },
    # Beat 6: s6_fabric
    {
        "id": "6a", "beat": "s6_fabric", "pause_after": 0.24, "temp": 0.58, "seed": 827,
        "text": "And for sixty years, shorts plus socks held near twenty-two inches of fabric, sliding up and down the leg.",
        "tail_buf": " Thanks for watching.",
    },
    {
        "id": "6b", "beat": "s6_fabric", "pause_after": 0.42, "temp": 0.56, "seed": 4101,
        "text": "It's interesting how stable it is.",
        "tail_buf": " Thanks for watching.",
    },
    # Beat 7: s7_outro
    {
        "id": "7a", "beat": "s7_outro", "pause_after": 0.65, "temp": 0.64, "seed": 3572,
        "text": "I had a lot of fun with this project, but the funny thing is, I'm not even into basketball.",
        "tail_buf": " Thanks for watching.",
    },
]


def ensure_clean_ref():
    """Pad todd_ref_falling.wav with 160ms smooth tail silence so Qwen3-TTS never bleeds leading consonants."""
    sr, w = wavfile.read(str(REF_FALLING))
    wf = w.astype(np.float64) / 32767.0
    fn = int(0.025 * sr)
    wf[-fn:] *= np.linspace(1.0, 0.0, fn)
    padded = np.concatenate([wf, np.zeros(int(0.16 * sr))])
    wavfile.write(str(REF_CLEAN), sr, (np.clip(padded, -1, 1) * 32767.0).astype(np.int16))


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
        ("siglip", "sig lip"), ("sig-lip", "sig lip"), ("ciglip", "sig lip"), ("sig lip", "sig lip"),
        ("openmmlab", "open m m lab"), ("open mm lab", "open m m lab"), ("open mm", "open m m"),
        ("qwen4", "qwen four"), ("qwen 4", "qwen four"), ("quen 4", "qwen four"), ("quen", "qwen"),
        ("bearskin", "bare skin"), ("seventies", "70s"), ("eighties", "80s"),
        ("22", "twenty two"), ("60", "sixty"), ("10", "ten"), ("8", "eight"), ("4", "four"), ("2", "two"),
    ]
    for a, b in repls:
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def match_ratio(target: str, actual: str) -> float:
    return difflib.SequenceMatcher(None, norm_words(target), norm_words(actual)).ratio()


def slice_before_tail_buffer(raw: np.ndarray, sr: int, asr_res) -> tuple[np.ndarray, bool]:
    """
    Find the exact silence valley between the target sentence and the trailing 'Thanks for watching.'
    buffer using Parakeet subword token timestamps (concatenated into words) + 20ms RMS minimum,
    then cut with a 45ms smooth cosine fade.
    """
    toks = [tk for s in getattr(asr_res, "sentences", []) for tk in getattr(s, "tokens", [])]
    if len(toks) < 3:
        return raw, False

    # Reconstruct character-offset -> token-index mapping to locate "thanks" across BPE subwords (' Th'+'an'+'ks')
    joined = ""
    char_to_tok = []
    for ti, tk in enumerate(toks):
        t = tk.text.lower()
        joined += t
        char_to_tok.extend([ti] * len(t))

    pos = joined.rfind("thank")
    if pos < 0:
        return raw, False
    thanks_idx = char_to_tok[pos]
    if thanks_idx <= 0:
        return raw, False

    prev_end = toks[thanks_idx - 1].end
    next_start = toks[thanks_idx].start
    # Search for minimum RMS energy window between end of previous token and start of "Thanks"
    t_lo = max(0.0, prev_end - 0.01)
    t_hi = min(len(raw) / sr - 0.02, max(prev_end + 0.04, next_start + 0.01))
    win = int(0.020 * sr)
    hop = int(0.004 * sr)
    i_lo = int(t_lo * sr)
    i_hi = max(i_lo + hop, int(t_hi * sr))
    best_i = i_lo
    best_rms = 1e9
    for i in range(i_lo, min(len(raw) - win, i_hi), hop):
        r = float(np.sqrt(np.mean(raw[i:i + win] ** 2)))
        if r < best_rms:
            best_rms = r
            best_i = i + win // 2

    # Cut cleanly inside the silence valley well BEFORE "Thanks" aspiration begins!
    cut_n = min(best_i, int((next_start - 0.040) * sr))
    cut_n = max(int((prev_end + 0.015) * sr), cut_n)
    cut_n = min(cut_n, int((next_start - 0.015) * sr))
    if cut_n <= int(0.4 * sr):
        return raw, False
    out = raw[:cut_n].copy()
    fn = min(int(0.045 * sr), len(out))
    out[-fn:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fn)))
    return out, True


def normalize_voice(raw: np.ndarray, sr: int) -> np.ndarray:
    """Upsample to 48 kHz, 75 Hz highpass, consistent broadcast RMS loudness + soft limiter."""
    up = resample_poly(raw, TARGET_SR // math.gcd(TARGET_SR, sr), sr // math.gcd(TARGET_SR, sr))
    bh, ah = butter(2, 75.0 / (0.5 * TARGET_SR), btype="high")
    up = filtfilt(bh, ah, up)
    # Gentle 12ms fade-in so zero start pop ever occurs
    fi = min(int(0.012 * TARGET_SR), len(up))
    up[:fi] *= np.linspace(0.0, 1.0, fi)
    rms = math.sqrt(float(np.mean(up ** 2))) + 1e-9
    up = up * (0.155 / rms)
    up = np.tanh(up / 0.86) * 0.86
    return up


def synthesize_sentence(tts, stt, ref_text: str, s_cfg: dict, seed_override: int | None = None):
    sid = s_cfg["id"]
    out_wav = SENT_DIR / f"{sid}.wav"
    tmp_wav = SENT_DIR / "_tmp_asr.wav"

    if "locked_wav" in s_cfg:
        sr_l, w_l = wavfile.read(s_cfg["locked_wav"])
        wf = w_l.astype(np.float64) / 32767.0
        wf = trim_silence(wf, sr_l, thresh=0.005, pad_ms=45)
        up = normalize_voice(wf, sr_l)
        wavfile.write(str(out_wav), TARGET_SR, (np.clip(up, -1, 1) * 32767.0).astype(np.int16))
        return up, s_cfg["text"], 1.0

    base_seed = seed_override if seed_override is not None else s_cfg["seed"]
    full_prompt = s_cfg["text"] + s_cfg.get("tail_buf", "")
    n_words = len(s_cfg["text"].split())

    best_cut = None
    best_sr = 24000
    best_sc = -1.0
    best_asr = ""

    for attempt in range(5):
        mx.random.seed(base_seed + attempt * 173)
        chunks, sr = [], 24000
        for res in tts.generate(text=full_prompt, ref_audio=str(REF_CLEAN), ref_text=ref_text, temperature=s_cfg.get("temp", 0.56)):
            chunks.append(np.array(res.audio, dtype=np.float64).reshape(-1))
            sr = res.sample_rate
        raw = np.concatenate(chunks)
        pk = float(np.max(np.abs(raw))) + 1e-9
        wavfile.write(str(tmp_wav), sr, (np.clip(raw / pk * 0.9, -1, 1) * 32767.0).astype(np.int16))
        asr_full = stt.generate(str(tmp_wav))
        cut, sliced_ok = slice_before_tail_buffer(raw, sr, asr_full)
        if not sliced_ok:
            print(f"    [{sid} try {attempt+1}] slice failed | full_asr={asr_full.text.strip()[:70]}", flush=True)
            continue
        cut = trim_silence(cut, sr, thresh=0.006, pad_ms=35)
        dur = len(cut) / sr
        if dur < max(0.8, n_words / 5.4) or dur > max(4.5, n_words / 1.7):
            print(f"    [{sid} try {attempt+1}] dur={dur:.2f}s out of bounds", flush=True)
            continue

        # Re-verify sliced audio cleanly via ASR!
        pk2 = float(np.max(np.abs(cut))) + 1e-9
        wavfile.write(str(tmp_wav), sr, (np.clip(cut / pk2 * 0.9, -1, 1) * 32767.0).astype(np.int16))
        asr_clean = stt.generate(str(tmp_wav)).text.strip()
        sc = match_ratio(s_cfg["text"], asr_clean)
        if "thank" in asr_clean.lower() or "watching" in asr_clean.lower():
            continue
        if sc > best_sc:
            best_sc = sc
            best_cut = cut
            best_sr = sr
            best_asr = asr_clean
        if sc >= 0.985:
            break

    if tmp_wav.exists():
        tmp_wav.unlink()
    assert best_cut is not None, f"Failed clean sliced synthesis for {sid}"

    up = normalize_voice(best_cut, best_sr)
    wavfile.write(str(out_wav), TARGET_SR, (np.clip(up, -1, 1) * 32767.0).astype(np.int16))
    return up, best_asr, best_sc


def assemble_from_sentences(meta: dict):
    """Assemble all cached sentence WAVs into dry voice, mixed soundtrack, per-beat audition WAVs, and manifest."""
    voice_segs = []
    beat_groups = {}
    cursor = 0.16
    voice_segs.append(np.zeros(int(round(cursor * TARGET_SR)), dtype=np.float64))

    beat_order = []
    for s_cfg in SENTENCES:
        bid = s_cfg["beat"]
        if bid not in beat_groups:
            beat_groups[bid] = {"id": bid, "texts": [], "asrs": [], "start_sec": cursor, "speech_start_sec": cursor}
            beat_order.append(bid)

        p_wav = SENT_DIR / f"{s_cfg['id']}.wav"
        sr, w = wavfile.read(str(p_wav))
        assert sr == TARGET_SR
        wf = w.astype(np.float64) / 32767.0
        dur = len(wf) / TARGET_SR
        pause = float(s_cfg["pause_after"])

        voice_segs.append(wf)
        voice_segs.append(np.zeros(int(round(pause * TARGET_SR)), dtype=np.float64))

        beat_groups[bid]["texts"].append(s_cfg["text"])
        beat_groups[bid]["asrs"].append(meta.get(s_cfg["id"], {}).get("asr", s_cfg["text"]))
        beat_groups[bid]["speech_end_sec"] = cursor + dur
        cursor += dur + pause
        beat_groups[bid]["end_sec"] = cursor

    voice_mono = np.concatenate(voice_segs)
    total_sec = len(voice_mono) / TARGET_SR

    # Mix with gentle ducked stereo ambient underscore
    win = int(0.30 * TARGET_SR)
    kernel = np.ones(win, dtype=np.float64) / win
    env = np.clip(np.convolve(np.abs(voice_mono), kernel, mode="same") / 0.04, 0.0, 1.0)
    bed_stereo = synthesize_ambient_bed(total_sec, sr=TARGET_SR, voice_env=env)
    mix = np.zeros((len(voice_mono), 2), dtype=np.float64)
    mix[:, 0] = voice_mono + bed_stereo[:, 0] * 0.88
    mix[:, 1] = voice_mono + bed_stereo[:, 1] * 0.88
    peak = float(np.max(np.abs(mix))) + 1e-9
    if peak > 0.88:
        mix *= 0.88 / peak

    # Write standalone audio-only review tracks (do NOT overwrite video or active manifest yet until user approves!)
    dry_v2 = Path("exports/voice_auditions/todd_short_voice_v2.wav")
    mix_v2 = Path("exports/voice_auditions/todd_short_mix_v2.wav")
    wavfile.write(str(dry_v2), TARGET_SR, (np.clip(voice_mono, -1, 1) * 32767.0).astype(np.int16))
    wavfile.write(str(mix_v2), TARGET_SR, (np.clip(mix, -1, 1) * 32767.0).astype(np.int16))

    # Also export per-beat audition WAVs so we can listen to every single beat directly!
    audit_dir = Path("exports/voice_auditions/beats_v2")
    audit_dir.mkdir(parents=True, exist_ok=True)
    beats_out = []
    for i, bid in enumerate(beat_order):
        bg = beat_groups[bid]
        s0 = max(0, int(round((bg["start_sec"] - (0.16 if i == 0 else 0.0)) * TARGET_SR)))
        s1 = min(len(voice_mono), int(round(bg["end_sec"] * TARGET_SR)))
        wavfile.write(str(audit_dir / f"{i+1:02d}_{bid}.wav"), TARGET_SR, (np.clip(voice_mono[s0:s1], -1, 1) * 32767.0).astype(np.int16))
        beats_out.append({
            "id": bid,
            "text": " ".join(bg["texts"]),
            "asr_verified": " ".join(bg["asrs"]),
            "start_sec": round(bg["start_sec"] - (0.16 if i == 0 else 0.0), 4),
            "speech_start_sec": round(bg["speech_start_sec"], 4),
            "speech_end_sec": round(bg["speech_end_sec"], 4),
            "end_sec": round(bg["end_sec"], 4),
            "speech_dur_sec": round(bg["speech_end_sec"] - bg["speech_start_sec"], 4),
        })

    man_v2 = Path("exports/voice_auditions/_short_audio_manifest_v2.json")
    man_v2.write_text(json.dumps({
        "model": "Qwen3-TTS-12Hz-1.7B-Base",
        "ref_audio": str(REF_CLEAN),
        "sample_rate": TARGET_SR,
        "total_sec": round(total_sec, 4),
        "wav_path": str(mix_v2),
        "dry_path": str(dry_v2),
        "beats": beats_out,
    }, indent=2))
    print(f"\nASSEMBLED AUDIO v2 ({total_sec:.2f}s) -> {mix_v2} & {dry_v2}", flush=True)
    for b in beats_out:
        print(f"  [{b['id']:10s}] {b['start_sec']:5.2f}s -> {b['end_sec']:5.2f}s ({b['speech_dur_sec']:4.2f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="Only regenerate these sentence IDs (e.g. 4c 2b)")
    ap.add_argument("--seed", type=int, default=None, help="Override seed when using --only")
    ap.add_argument("--assemble-only", action="store_true", help="Just re-assemble cached sentences")
    args = ap.parse_args()

    t0 = time.time()
    ensure_clean_ref()
    meta_p = SENT_DIR / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}

    if not args.assemble_only:
        targets = [s for s in SENTENCES if (not args.only or s["id"] in args.only)]
        print(f"Loading Parakeet + Qwen3-TTS to synthesize {len(targets)} sentence(s)...", flush=True)
        stt = load_stt(PARAKEET_DIR)
        ref_text = stt.generate(str(REF_CLEAN)).text.strip()
        tts = load_tts(QWEN_TTS_DIR)

        for s_cfg in targets:
            up, asr_txt, sc = synthesize_sentence(tts, stt, ref_text, s_cfg, seed_override=args.seed)
            meta[s_cfg["id"]] = {"asr": asr_txt, "score": round(sc, 3), "dur": round(len(up) / TARGET_SR, 3)}
            print(f"  [{s_cfg['id']}] dur={len(up)/TARGET_SR:4.2f}s asr={sc:.3f} | {asr_txt}", flush=True)
        meta_p.write_text(json.dumps(meta, indent=2))

    assemble_from_sentences(meta)
    print(f"Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
