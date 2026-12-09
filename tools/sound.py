"""Synthesize winter cove BGM (D-major 3/4 snow barcarolle), winter ambience, and plinkfx-style layered SFX.

Runs standalone (`python tools/sound.py`) or from Blender (`tools/build_media.py`) with pure Python + NumPy.
"""

from math import cos, pi, sin
from pathlib import Path
import wave
import numpy as np

from plinkfx_synth import (
    ICE_MODES,
    METAL_MODES,
    WOOD_MODES,
    _brown_noise,
    _pink_noise,
    _svf_process,
    dc_block,
    freeverb_stereo,
    level_audio,
    lookahead_limit,
    measure_lufs_max,
    render_sound,
)

OUT = Path(__file__).resolve().parents[1] / "media"
OUT.mkdir(exist_ok=True)
TAU = 2.0 * pi


def _write_wav(path: Path, samples_f64: np.ndarray, sr: int = 48000, stereo: bool = False):
    clipped = np.clip(samples_f64, -0.985, 0.985)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((2 if stereo else 1, 2, sr, 0, "NONE", "not compressed"))
        out.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Winter BGM instruments (48 kHz, D Major / B Minor snow-cove barcarolle)
# ---------------------------------------------------------------------------

def _felt_piano(freq: float, duration: float, sr: int, rng: np.random.Generator, velocity: float = 0.7) -> np.ndarray:
    """Warm, intimate felt upright piano with subtle hammer thump and string stiffness."""
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / sr
    # Gentle felt hammer attack (4.5 ms) + natural acoustic decay
    att = 1.0 - np.exp(-t / 0.0045)
    # Slightly stiff string overtones (inharmonicity B typical of upright piano)
    B = 0.00018
    # Velocity controls brightness (soft felt notes are warmer)
    bright = 0.45 + 0.55 * velocity
    partials = [
        (1, 1.00, 0.95),
        (2, 0.42 * bright, 1.65),
        (3, 0.18 * bright, 2.55),
        (4, 0.08 * bright, 3.80),
        (5, 0.035 * bright, 5.20),
        (6, 0.015 * bright, 6.80),
    ]
    sig = np.zeros(n, dtype=np.float64)
    # Slight double-string chorus detune on fundamental & 2nd harmonic
    for k, amp, dec in partials:
        fk = freq * k * np.sqrt(1.0 + B * k * k)
        if fk > sr * 0.42:
            continue
        env_k = np.exp(-dec * (0.72 + 0.0009 * freq) * t)
        if k <= 2:
            sig += amp * 0.55 * np.sin(TAU * fk * 1.00035 * t) * env_k
            sig += amp * 0.45 * np.sin(TAU * fk * 0.99965 * t + 0.4) * env_k
        else:
            sig += amp * np.sin(TAU * fk * t + k * 0.7) * env_k

    # Subtle muffled felt hammer thump (first ~28 ms)
    thump_n = min(n, int(sr * 0.032))
    if thump_n > 4:
        noise = rng.uniform(-1.0, 1.0, thump_n)
        thump = _svf_process(noise, float(sr), 0.9, 0, 520.0 + 300.0 * velocity, 180.0)
        tt = np.arange(thump_n, dtype=np.float64) / sr
        sig[:thump_n] += thump * np.exp(-tt * 115.0) * (0.14 * velocity)

    sig *= att
    rel = min(n, int(sr * 0.09))
    if rel > 1:
        sig[-rel:] *= np.cos(np.linspace(0.0, pi * 0.5, rel)) ** 2
    return sig * (0.55 * velocity)


def _winter_harp(freq: float, duration: float, sr: int, rng: np.random.Generator, brightness: float = 0.48, decay: float = 0.9972) -> np.ndarray:
    """Delicate Karplus-Strong winter harp / soft koto pluck (silky fingerpicked attack)."""
    n = int(round(sr * duration))
    period = max(2, int(round(sr / freq)))
    raw = rng.uniform(-1.0, 1.0, period).astype(np.float64)
    # 5-tap warm finger-pluck smoothing eliminates harsh high-frequency initial burst
    buf = np.convolve(raw, [0.10, 0.22, 0.36, 0.22, 0.10], mode="same")
    buf -= np.mean(buf)
    out = np.zeros(n, dtype=np.float64)
    idx = 0
    prev = 0.0
    a = brightness
    for i in range(n):
        cur = buf[idx]
        out[i] = cur
        nxt = buf[(idx + 1) % period]
        filt = decay * (a * cur + (1.0 - a) * nxt)
        prev = 0.22 * prev + 0.78 * filt
        buf[idx] = prev
        idx = (idx + 1) % period
    out = _svf_process(out, float(sr), 0.707, 0, 3800.0, 2600.0)
    att = min(n, int(sr * 0.008))
    rel = min(n, int(sr * 0.08))
    out[:att] *= np.linspace(0.0, 1.0, att)
    out[-rel:] *= np.cos(np.linspace(0.0, pi * 0.5, rel)) ** 2
    return out


def _celesta_note(freq: float, duration: float, sr: int, velocity: float = 0.75) -> np.ndarray:
    """Crystalline winter celesta / snow music-box chime with delicate tine sparkle."""
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / sr
    att = 1.0 - np.exp(-t / 0.003)
    # Fundamental + pure 2nd + quick glockenspiel/celesta bar overtones (2.756x, 5.404x)
    sig = (
        0.74 * np.sin(TAU * freq * t) * np.exp(-1.75 * t)
        + 0.18 * np.sin(TAU * freq * 2.0 * t + 0.2) * np.exp(-4.6 * t)
        + 0.075 * np.sin(TAU * freq * 2.756 * t) * np.exp(-14.5 * t)
        + 0.032 * np.sin(TAU * freq * 5.404 * t) * np.exp(-34.0 * t)
    )
    rel = min(n, int(sr * 0.07))
    env = att
    if rel > 1:
        env[-rel:] *= np.cos(np.linspace(0.0, pi * 0.5, rel)) ** 2
    return sig * env * velocity


def _winter_strings(freqs: list[float], duration: float, sr: int, swell_in: float = 0.75, swell_out: float = 0.90) -> np.ndarray:
    """Warm bowed winter cello & chamber string pad for dusk lantern warmth."""
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / sr
    env = np.ones(n, dtype=np.float64)
    att = min(n, int(sr * swell_in))
    rel = min(n, int(sr * swell_out))
    if att > 1:
        env[:att] = np.sin(np.linspace(0.0, pi * 0.5, att)) ** 2
    if rel > 1:
        env[-rel:] *= np.cos(np.linspace(0.0, pi * 0.5, rel)) ** 2

    # Slow expressive string vibrato (ramps in smoothly)
    vib_depth = 0.0022 * (1.0 - np.exp(-t / 0.65))
    vib = np.sin(TAU * 4.4 * t)
    sig = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate(freqs):
        # Two gently detuned bowed voices per note
        for det_i, det in enumerate((-0.0012, 0.0012)):
            f_inst = f * (1.0 + det) * (1.0 + vib_depth * vib)
            ph = np.cumsum(f_inst / sr) + idx * 0.31 + det_i * 1.1
            voice = (
                0.62 * np.sin(TAU * ph)
                + 0.25 * np.sin(TAU * 2.0 * ph)
                + 0.10 * np.sin(TAU * 3.0 * ph)
                + 0.035 * np.sin(TAU * 4.0 * ph)
            )
            sig += voice
    sig /= max(1.0, len(freqs) * 2.0)
    # Warm low-pass polish so strings sit like velvet behind piano & celesta
    sig = _svf_process(sig, float(sr), 0.707, 0, 1450.0, 1150.0)
    return sig * env


def _frost_glint(freq: float, duration: float, sr: int) -> np.ndarray:
    """Delicate high snowflake harmonic shimmer (sparse crystalline accent)."""
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / sr
    att = np.minimum(1.0, t / 0.010)
    sig = (
        0.72 * np.sin(TAU * freq * t) * np.exp(-2.6 * t)
        + 0.22 * np.sin(TAU * freq * 2.756 * t) * np.exp(-6.2 * t)
        + 0.06 * np.sin(TAU * freq * 3.99 * t) * np.exp(-10.0 * t)
    )
    rel = min(n, int(sr * 0.08))
    if rel > 1:
        att[-rel:] *= np.linspace(1.0, 0.0, rel)
    return sig * att


def _mix_pan(left: np.ndarray, right: np.ndarray, sig: np.ndarray, start_s: float, gain: float, pan: float, sr: int):
    i0 = int(round(start_s * sr))
    if i0 < 0 or i0 >= len(left):
        return
    i1 = min(len(left), i0 + len(sig))
    chunk = sig[: i1 - i0] * gain
    gl = cos((pan + 1.0) * pi * 0.25)
    gr = sin((pan + 1.0) * pi * 0.25)
    left[i0:i1] += chunk * gl
    right[i0:i1] += chunk * gr


def compose_bgm():
    """Compose a seamless 32.0-second winter barcarolle (3/4, 90 BPM, D Major) for Snow Cove."""
    sr = 48000
    loop_s = 32.0
    tail_s = 4.5
    n_loop = int(round(sr * loop_s))
    n_total = int(round(sr * (loop_s + tail_s)))
    rng = np.random.default_rng(20261208)
    left = np.zeros(n_total, dtype=np.float64)
    right = np.zeros(n_total, dtype=np.float64)

    # D Major / B Minor note table (Hz)
    N = {
        "A1": 55.00, "B1": 61.74, "C#2": 69.30, "D2": 73.42, "E2": 82.41, "F#2": 92.50, "G2": 98.00,
        "A2": 110.00, "B2": 123.47, "C#3": 138.59, "D3": 146.83, "E3": 164.81, "F#3": 185.00, "G3": 196.00,
        "A3": 220.00, "B3": 246.94, "C#4": 277.18, "D4": 293.66, "E4": 329.63, "F#4": 369.99, "G4": 392.00,
        "A4": 440.00, "B4": 493.88, "C#5": 554.37, "D5": 587.33, "E5": 659.25, "F#5": 739.99, "G5": 783.99,
        "A5": 880.00, "B5": 987.77, "C#6": 1108.73, "D6": 1174.66, "E6": 1318.51, "F#6": 1479.98,
    }

    # 90 BPM in 3/4 -> beat = 2/3 s, bar = 2.0 s, 16 bars = 32.0 s exact!
    beat = 2.0 / 3.0
    bar_s = 2.0

    # 16-bar A + B Winter Cove progression:
    # Each bar: (bass, felt_piano_chord, harp_6_eighths, string_pad_notes, pad_gain)
    bars = [
        # --- Section A (0-16s): Snow-Dusted Cove (雪汀晨光) ---
        ("D2", ["D3", "F#3", "A3", "E4"], ["D3", "A3", "E4", "F#4", "A4", "E4"], ["D3", "A3", "F#4"], 0.08),
        ("C#2", ["C#3", "E3", "A3", "E4"], ["C#3", "A3", "E4", "A4", "E4", "C#4"], ["C#3", "A3", "E4"], 0.08),
        ("B1", ["B2", "D3", "F#3", "C#4"], ["B2", "F#3", "C#4", "D4", "F#4", "C#4"], ["B2", "F#3", "D4"], 0.09),
        ("F#2", ["F#3", "A3", "C#4", "E4"], ["F#3", "C#4", "E4", "A4", "E4", "C#4"], ["F#3", "C#4", "E4"], 0.09),
        ("G2", ["G3", "B3", "D4", "F#4"], ["G3", "D4", "F#4", "A4", "B4", "F#4"], ["G3", "D4", "F#4"], 0.10),
        ("F#2", ["F#3", "A3", "D4", "E4"], ["F#3", "D4", "A4", "D5", "A4", "F#4"], ["F#3", "D4", "A4"], 0.10),
        ("E2", ["E3", "G3", "B3", "F#4"], ["E3", "B3", "F#4", "G4", "B4", "F#4"], ["E3", "B3", "G4"], 0.10),
        ("A2", ["A3", "D4", "E4", "G4"], ["A3", "E4", "G4", "C#5", "A4", "E4"], ["A3", "E4", "C#5"], 0.11),
        # --- Section B (16-32s): Lanterns at Dusk (薄暮灯影) ---
        ("G2", ["G3", "B3", "D4", "F#4"], ["G3", "D4", "F#4", "B4", "D5", "F#4"], ["G2", "D3", "F#3", "B3"], 0.16),
        ("G2", ["G3", "C#4", "E4", "A4"], ["G3", "E4", "A4", "C#5", "A4", "E4"], ["G2", "E3", "A3", "C#4"], 0.16),
        ("F#2", ["F#3", "A3", "C#4", "E4"], ["F#3", "C#4", "E4", "A4", "C#5", "E4"], ["F#2", "C#3", "E3", "A3"], 0.17),
        ("B1", ["B2", "F#3", "A3", "C#4"], ["B2", "F#3", "C#4", "D4", "A4", "F#4"], ["B2", "F#3", "A3", "D4"], 0.17),
        ("E2", ["E3", "G3", "B3", "D4"], ["E3", "B3", "D4", "F#4", "G4", "D4"], ["E2", "B2", "D3", "G3"], 0.16),
        ("A2", ["A3", "D4", "G4", "B4"], ["A3", "D4", "G4", "B4", "A4", "E4"], ["A2", "D3", "G3", "B3"], 0.15),
        ("D2", ["D3", "F#3", "A3", "E4"], ["D3", "A3", "E4", "F#4", "A4", "E4"], ["D2", "A2", "F#3", "E4"], 0.14),
        ("A2", ["A3", "D4", "E4", "B4"], ["A3", "E4", "B4", "D5", "A4", "E4"], ["A2", "E3", "B3", "D4"], 0.12),
    ]

    for b_idx, (bass, chord, arp, pad_notes, pad_gain) in enumerate(bars):
        t0 = b_idx * bar_s

        # 1. Warm bowed winter cello / chamber string pad
        pad = _winter_strings([N[k] for k in pad_notes], bar_s + 0.55, sr, swell_in=0.55, swell_out=0.65)
        _mix_pan(left, right, pad, t0, pad_gain, -0.06 if b_idx % 2 == 0 else 0.06, sr)

        # 2. Felt piano: deep bass on beat 1, tender gently rolled chord on beats 2 & 3 (classic 3/4 barcarolle!)
        bass_sig = _felt_piano(N[bass], 2.45, sr, rng, velocity=0.72 if b_idx < 8 else 0.78)
        _mix_pan(left, right, bass_sig, t0, 0.25, -0.18, sr)

        for beat_idx, vel_scale in ((1, 0.62), (2, 0.48)):
            bt = t0 + beat_idx * beat
            for ci, note_k in enumerate(chord):
                # Subtle 18 ms human roll across chord tones
                note_sig = _felt_piano(N[note_k], 1.55, sr, rng, velocity=vel_scale)
                _mix_pan(left, right, note_sig, bt + ci * 0.016, 0.115, -0.12 + ci * 0.08, sr)

        # 3. Delicate winter harp 6-eighth-note gentle ripple arpeggio
        for step, note_k in enumerate(arp):
            dt = step * (beat * 0.5)
            vel = 0.115 if step == 0 else (0.088 if step % 2 == 0 else 0.070)
            if b_idx >= 8:
                vel *= 1.08
            pluck = _winter_harp(N[note_k], 1.75, sr, rng, brightness=0.44, decay=0.9970)
            pan = -0.34 + (step / 5.0) * 0.68
            _mix_pan(left, right, pluck, t0 + dt, vel, pan, sr)

    # 4. Expressive winter melody: felt piano lead doubled delicately by crystalline celesta on luminous peaks
    # Format: (bar, beat_offset, note, dur_beats, vel, celesta_mix, pan)
    melody = [
        # Section A1 (Bars 0-3): gentle snow-cove opening phrase
        (0, 0.5, "F#5", 1.5, 0.72, 0.55, 0.14),
        (0, 2.0, "A5", 1.0, 0.76, 0.65, 0.18),
        (1, 0.0, "E5", 2.0, 0.72, 0.50, 0.12),
        (1, 2.0, "F#5", 1.0, 0.66, 0.45, 0.16),
        (2, 0.0, "D5", 1.5, 0.72, 0.45, 0.10),
        (2, 1.5, "C#5", 0.5, 0.62, 0.35, 0.12),
        (2, 2.0, "B4", 1.0, 0.66, 0.35, 0.08),
        (3, 0.0, "C#5", 2.5, 0.70, 0.50, 0.15),

        # Section A2 (Bars 4-7): playful winter lift & warm answer
        (4, 0.0, "D5", 1.5, 0.74, 0.55, 0.14),
        (4, 1.5, "E5", 0.5, 0.68, 0.45, 0.18),
        (4, 2.0, "F#5", 1.0, 0.76, 0.60, 0.20),
        (5, 0.0, "A5", 2.0, 0.80, 0.72, 0.22),
        (5, 2.0, "F#5", 1.0, 0.70, 0.50, 0.16),
        (6, 0.0, "G5", 1.5, 0.74, 0.58, 0.14),
        (6, 1.5, "F#5", 0.5, 0.66, 0.45, 0.12),
        (6, 2.0, "D5", 1.0, 0.68, 0.40, 0.10),
        (7, 0.0, "E5", 2.5, 0.72, 0.55, 0.16),

        # Section B1 (Bars 8-11): Dusk lantern bloom — soaring, tender, luminous!
        (8, 0.0, "F#5", 1.0, 0.76, 0.62, 0.16),
        (8, 1.0, "A5", 1.0, 0.80, 0.75, 0.20),
        (8, 2.0, "B5", 1.0, 0.84, 0.85, 0.24),
        (9, 0.0, "A5", 2.0, 0.80, 0.75, 0.20),
        (9, 2.0, "E5", 1.0, 0.72, 0.55, 0.14),
        (10, 0.0, "A5", 1.5, 0.78, 0.70, 0.18),
        (10, 1.5, "F#5", 0.5, 0.70, 0.55, 0.14),
        (10, 2.0, "E5", 1.0, 0.72, 0.52, 0.12),
        (11, 0.0, "D5", 2.5, 0.76, 0.60, 0.10),

        # Section B2 (Bars 12-15): Peaceful resolution & open turnaround back to Bar 0
        (12, 0.0, "D5", 1.0, 0.72, 0.50, 0.12),
        (12, 1.0, "E5", 1.0, 0.74, 0.58, 0.16),
        (12, 2.0, "F#5", 1.0, 0.78, 0.68, 0.20),
        (13, 0.0, "G5", 1.5, 0.76, 0.65, 0.18),
        (13, 1.5, "F#5", 0.5, 0.68, 0.50, 0.14),
        (13, 2.0, "E5", 1.0, 0.70, 0.52, 0.12),
        (14, 0.0, "F#5", 2.5, 0.78, 0.72, 0.16),
        (15, 0.0, "E5", 2.0, 0.68, 0.55, 0.14),
        (15, 2.0, "D5", 1.0, 0.62, 0.45, 0.10),
    ]

    for b_idx, beat_off, note_k, dur_beats, vel, cel_mix, pan in melody:
        onset = b_idx * bar_s + beat_off * beat
        dur = dur_beats * beat + 0.55
        fp = _felt_piano(N[note_k], dur, sr, rng, velocity=vel)
        _mix_pan(left, right, fp, onset, 0.21, pan - 0.06, sr)
        cel = _celesta_note(N[note_k], dur + 0.35, sr, velocity=vel)
        _mix_pan(left, right, cel, onset + 0.004, 0.135 * cel_mix, pan + 0.14, sr)

    # 5. Sparse snowflake / lantern frost-bell sparkles (delicate, high, airy)
    glints = [
        (1.33, "D6", -0.32, 0.048),
        (5.33, "F#6", 0.30, 0.042),
        (11.33, "E6", -0.26, 0.046),
        (16.66, "D6", 0.34, 0.052),
        (21.33, "F#6", -0.28, 0.048),
        (26.66, "E6", 0.26, 0.045),
        (29.33, "D6", -0.22, 0.050),
    ]
    for onset, note_k, pan, gain in glints:
        g_sig = _frost_glint(N[note_k], 2.1, sr)
        _mix_pan(left, right, g_sig, onset, gain, pan, sr)

    # 6. Lush wide stereo winter hall Freeverb
    left, right = freeverb_stereo(left, right, sr, size=0.58, wet_mix=0.25, damp_coef=0.50)

    # 7. Exact circular tail fold -> 100% seamless 32.0s loop with ZERO silence dip and ZERO wrap click!
    out_l = left[:n_loop].copy()
    out_r = right[:n_loop].copy()
    tail_len = n_total - n_loop
    out_l[:tail_len] += left[n_loop:]
    out_r[:tail_len] += right[n_loop:]

    out_l = dc_block(out_l, sr, 20.0)
    out_r = dc_block(out_r, sr, 20.0)

    # Level to cozy -16.0 LUFS max momentary (~ -18.5 LUFS integrated) with true peak <= -1.8 dBTP
    mono_ref = 0.5 * (out_l + out_r)
    cur_lufs = measure_lufs_max(mono_ref, sr)
    target_lufs = -15.5
    gain = 10.0 ** ((target_lufs - cur_lufs) / 20.0)
    out_l *= gain
    out_r *= gain

    ceil_lin = 10.0 ** (-1.8 / 20.0)
    peak = float(max(np.max(np.abs(out_l)), np.max(np.abs(out_r))))
    if peak > ceil_lin:
        # Apply gentle linked stereo peak limiting if needed
        scale = ceil_lin / peak
        out_l *= scale
        out_r *= scale

    stereo = np.stack([out_l, out_r], axis=-1)
    _write_wav(OUT / "bgm.wav", stereo, sr=sr, stereo=True)


# ---------------------------------------------------------------------------
# Winter Cove Ambience (48 kHz Stereo, 16.0s seamless loop)
# ---------------------------------------------------------------------------

def compose_winter_ambience():
    """Seamless 16.0s stereo winter cove ambience: icy water lapping, soft pine breeze, faint frost drops."""
    sr = 48000
    loop_s = 16.0
    xfade_s = 0.50
    n_loop = int(round(sr * loop_s))
    n_xfade = int(round(sr * xfade_s))
    n_gen = n_loop + n_xfade
    rng = np.random.default_rng(7719)
    t = np.arange(n_gen, dtype=np.float64) / sr

    channels = []
    for ch_idx in range(2):
        # Decorrelated pink & brown noise for spacious natural stereo lake air
        w1 = rng.uniform(-1.0, 1.0, n_gen)
        w2 = rng.uniform(-1.0, 1.0, n_gen)
        brown = _brown_noise(w1)
        pink = _pink_noise(w2)

        # 1. Slow cold-water lapping against wooden hull & shore ice (exact integer cycles per 16s)
        ph_off = ch_idx * 0.95
        lap_env = (
            0.56
            + 0.24 * np.sin(TAU * 3.0 * t / loop_s + ph_off)
            + 0.15 * np.sin(TAU * 5.0 * t / loop_s + ph_off * 1.7 + 0.6)
            + 0.08 * np.sin(TAU * 8.0 * t / loop_s + ph_off * 0.5)
        )
        water_low = _svf_process(brown, float(sr), 0.75, 0, 260.0, 260.0) * lap_env * 0.52
        water_mid = _svf_process(pink, float(sr), 1.1, 1, 520.0 + ch_idx * 45.0, 520.0 + ch_idx * 45.0) * (lap_env ** 1.6) * 0.14

        # 2. Soft winter cove breeze through snow-dusted cedar/birch (gentle, hiss-free)
        gust_env = (
            0.42
            + 0.34 * np.sin(TAU * 1.0 * t / loop_s + ch_idx * 0.65)
            + 0.22 * np.sin(TAU * 2.0 * t / loop_s + 1.4 - ch_idx * 0.5)
        )
        breeze_in = _pink_noise(rng.uniform(-1.0, 1.0, n_gen))
        breeze = _svf_process(breeze_in, float(sr), 1.4, 1, 460.0 + ch_idx * 60.0, 460.0 + ch_idx * 60.0) * gust_env * 0.26
        breeze_air = _svf_process(breeze_in, float(sr), 1.8, 1, 1180.0 - ch_idx * 90.0, 1180.0 - ch_idx * 90.0) * (gust_env ** 2) * 0.045

        sig = water_low + water_mid + breeze + breeze_air
        channels.append(sig)

    left, right = channels[0], channels[1]

    # 3. Very subtle, sparse snowmelt water drops & distant shore-ice glints (cozy detail, never intrusive)
    drops = [
        (2.1, 1174.66, 0.018, -0.45),
        (5.8, 1479.98, 0.014, 0.52),
        (9.4, 1318.51, 0.016, -0.30),
        (13.2, 1760.00, 0.012, 0.40),
    ]
    for onset, freq, gain, pan in drops:
        dn = int(sr * 0.14)
        dt = np.arange(dn, dtype=np.float64) / sr
        f_sweep = freq * (1.0 + 0.55 * (1.0 - np.exp(-dt * 42.0)))
        ph = np.cumsum(f_sweep / sr)
        drop_sig = np.sin(TAU * ph) * np.exp(-dt * 34.0) * (1.0 - np.exp(-dt * 700.0))
        _mix_pan(left, right, drop_sig, onset, gain, pan, sr)

    # 4. DC-block BEFORE loop wrap (discarding 0.25s warmup) so wrap sample N-1 -> 0 has zero jump!
    n_warm = int(round(sr * 0.25))
    left_dc = dc_block(np.concatenate([left[:n_warm], left]), sr, 24.0)[n_warm:]
    right_dc = dc_block(np.concatenate([right[:n_warm], right]), sr, 24.0)[n_warm:]

    # Seamless equal-power loop wrap (0.50 s crossfade)
    u = np.arange(n_xfade, dtype=np.float64) / n_xfade
    w_in = np.sin(u * pi * 0.5)
    w_out = np.cos(u * pi * 0.5)
    out_l = left_dc[:n_loop].copy()
    out_r = right_dc[:n_loop].copy()
    out_l[:n_xfade] = out_l[:n_xfade] * w_in + left_dc[n_loop : n_loop + n_xfade] * w_out
    out_r[:n_xfade] = out_r[:n_xfade] * w_in + right_dc[n_loop : n_loop + n_xfade] * w_out
    # Remove any residual mean offset without introducing an edge step
    out_l -= np.mean(out_l)
    out_r -= np.mean(out_r)

    # Level ambience cleanly to -24.5 LUFS max momentary (gentle, clear, hiss-free bed)
    mono_ref = 0.5 * (out_l + out_r)
    cur = measure_lufs_max(mono_ref, sr)
    gain = 10.0 ** ((-24.5 - cur) / 20.0)
    out_l *= gain
    out_r *= gain

    # Keep true peak gently under -6 dBTP
    peak = float(max(np.max(np.abs(out_l)), np.max(np.abs(out_r))))
    if peak > 0.50:
        out_l *= 0.50 / peak
        out_r *= 0.50 / peak

    stereo = np.stack([out_l, out_r], axis=-1)
    _write_wav(OUT / "lake.wav", stereo, sr=sr, stereo=True)


# ---------------------------------------------------------------------------
# plinkfx-style layered fishing & winter interaction SFX (48 kHz Mono)
# All pitched elements are tuned to D Major to harmonize with the winter BGM.
# ---------------------------------------------------------------------------

SFX_RECIPES: dict[str, dict] = {
    # 1. Bamboo rod cast: bail release click -> crisp dual-stage rod whip -> delicate line pay-out whirr
    "cast": {
        "targetLufs": -18.5,
        "ceilingDb": -1.6,
        "limit": True,
        "verb": [0.20, 0.09],
        "maxDuration": 0.54,
        "layers": [
            # Soft brass bail release transient
            {"wave": "noise", "bp": 2900, "q": 2.4, "a": 0.002, "d": 0.012, "shape": -6, "gain": 0.40},
            {"wave": "modal", "freq": 1850, "modes": METAL_MODES, "a": 0.002, "d": 0.024, "shape": -6, "gain": 0.14},
            # Bamboo rod swing whoosh (rising then falling bandpass, inspired by plinkfx world/whoosh)
            {"wave": "pink", "bp": 550, "bpTo": 2200, "q": 1.8, "at": 0.015, "a": 0.095, "d": 0.04, "shape": 1.3, "gain": 0.95},
            {"wave": "pink", "bp": 2150, "bpTo": 620, "q": 1.7, "at": 0.11, "a": 0.01, "d": 0.22, "shape": -4.2, "gain": 0.85},
            {"wave": "brown", "lp": 300, "at": 0.06, "a": 0.05, "d": 0.15, "shape": -3.5, "gain": 0.36},
            # Subtle warm bamboo rod flex resonance
            {"wave": "modal", "freq": 230, "modes": WOOD_MODES, "at": 0.05, "a": 0.008, "d": 0.11, "shape": -5, "gain": 0.24},
            # Delicate fishing line pay-out ticks
            *[
                {"wave": "noise", "bp": 2900 + (i % 3) * 380, "q": 3.2, "at": 0.115 + i * 0.026, "a": 0.002, "d": 0.010, "shape": -5.5, "gain": 0.19 - i * 0.016}
                for i in range(8)
            ],
        ],
    },
    # 2. Float & lure water entry: crisp plop -> cold-water splash spray -> rising resurface cork bubbles
    "splash": {
        "targetLufs": -17.5,
        "ceilingDb": -1.6,
        "limit": True,
        "verb": [0.28, 0.14],
        "maxDuration": 0.56,
        "layers": [
            # Entry tick & surface break
            {"wave": "noise", "bp": 2600, "bpTo": 900, "q": 1.1, "a": 0.002, "d": 0.045, "shape": -5.0, "gain": 0.72},
            {"wave": "noise", "lp": 3900, "lpTo": 720, "a": 0.003, "d": 0.28, "shape": -3.5, "gain": 0.62},
            # Sub-surface impact cavity thump
            {"wave": "sine", "freq": 260, "to": 82, "curve": 2.4, "a": 0.002, "d": 0.09, "shape": -4.5, "drive": 0.5, "gain": 0.88},
            # Primary air-cavity bloop upward sweep
            {"wave": "sine", "freq": 340, "to": 940, "curve": 3.2, "sweep": 0.065, "at": 0.018, "a": 0.002, "d": 0.075, "shape": -4.0, "gain": 0.75},
            # Cork bobbing back up: two lighter secondary bubbles
            {"wave": "sine", "freq": 560, "to": 1240, "curve": 3.0, "at": 0.095, "a": 0.002, "d": 0.055, "shape": -4.2, "gain": 0.42},
            {"wave": "sine", "freq": 720, "to": 1520, "curve": 3.2, "at": 0.165, "a": 0.002, "d": 0.045, "shape": -4.5, "gain": 0.24},
        ],
    },
    # 3. Fish bite alert (`plop`): bobber pulled under + crisp bubble + D-major winter frost-bell ping (A5 -> D6)
    "plop": {
        "targetLufs": -17.0,
        "ceilingDb": -1.6,
        "limit": True,
        "verb": [0.32, 0.16],
        "maxDuration": 0.62,
        "layers": [
            # Bobber tugged sharply under water
            {"wave": "sine", "freq": 660, "to": 230, "curve": 2.3, "a": 0.002, "d": 0.085, "shape": -4.2, "gain": 0.92},
            {"wave": "pink", "lp": 1700, "lpTo": 520, "a": 0.002, "d": 0.12, "shape": -4.5, "gain": 0.58},
            # Bright water-bubble pop right after tug
            {"wave": "sine", "freq": 420, "to": 1160, "curve": 3.0, "at": 0.045, "a": 0.002, "d": 0.07, "shape": -3.8, "gain": 0.65},
            # Gentle D-major frost-bell alert chime (A5 -> D6) so player notices bite warmly & clearly
            {"wave": "sine", "freq": 880.0, "fm": [2.76, 1.1, 0.045], "at": 0.055, "a": 0.002, "d": 0.22, "shape": -3.8, "gain": 0.42},
            {"wave": "sine", "freq": 1174.66, "fm": [2.76, 1.2, 0.06], "at": 0.130, "a": 0.002, "d": 0.34, "shape": -3.6, "gain": 0.48},
        ],
    },
    # 4. Hook set (`strike`): taut line snap + bamboo flex + energetic fish-turn splash + brass click
    "strike": {
        "targetLufs": -16.5,
        "ceilingDb": -1.5,
        "limit": True,
        "verb": [0.28, 0.14],
        "maxDuration": 0.65,
        "layers": [
            # Sharp rod & taut-line hook-set transient
            {"wave": "noise", "bp": 2800, "q": 1.6, "a": 0.002, "d": 0.022, "shape": -5.5, "drive": 1.0, "gain": 0.72},
            {"wave": "pluck", "freq": 587.33, "damp": 0.994, "blend": 0.46, "lp": 3600, "a": 0.002, "d": 0.16, "shape": -4.5, "gain": 0.55},
            # Energetic splash & subsurface fish surge
            {"wave": "noise", "lp": 4400, "lpTo": 680, "at": 0.012, "a": 0.004, "d": 0.34, "shape": -3.4, "drive": 0.7, "gain": 0.85},
            {"wave": "pink", "bp": 950, "bpTo": 360, "q": 1.3, "at": 0.015, "a": 0.005, "d": 0.26, "shape": -3.8, "gain": 0.70},
            {"wave": "sine", "freq": 195, "to": 64, "curve": 2.2, "at": 0.01, "a": 0.002, "d": 0.14, "shape": -4.2, "drive": 0.6, "gain": 0.80},
            # Bubbles & quick drag-engage click
            {"wave": "sine", "freq": 460, "to": 1100, "curve": 3.0, "at": 0.11, "a": 0.002, "d": 0.055, "shape": -4.0, "gain": 0.38},
            {"wave": "modal", "freq": 2200, "modes": METAL_MODES, "at": 0.08, "a": 0.002, "d": 0.04, "shape": -5.5, "gain": 0.20},
        ],
    },
    # 5. Fish breaking water (`lift`): crisp upward splash leap + glistening droplets
    "lift": {
        "targetLufs": -17.5,
        "ceilingDb": -1.6,
        "limit": True,
        "verb": [0.28, 0.15],
        "maxDuration": 0.56,
        "layers": [
            # Upward water breakout burst
            {"wave": "pink", "bp": 750, "bpTo": 2900, "q": 1.2, "a": 0.012, "d": 0.11, "shape": -3.2, "gain": 0.85},
            {"wave": "noise", "lp": 4200, "lpTo": 1100, "at": 0.035, "a": 0.006, "d": 0.28, "shape": -3.5, "gain": 0.72},
            {"wave": "sine", "freq": 220, "to": 520, "curve": 1.8, "a": 0.003, "d": 0.09, "shape": -4.0, "gain": 0.55},
            # Sparkling cascading water droplets
            *[
                {"wave": "sine", "freq": 680 + i * 140, "to": 1520 + i * 190, "curve": 3.2, "at": 0.09 + i * 0.048, "a": 0.002, "d": 0.042, "shape": -4.2, "gain": 0.34 - i * 0.045}
                for i in range(5)
            ],
        ],
    },
    # 6. Catch landed (`land`): joyful D-major winter harp flourish + luminous Dmaj9 celesta bell cadence!
    "land": {
        "targetLufs": -16.5,
        "ceilingDb": -1.5,
        "limit": True,
        "verb": [0.45, 0.24],
        "maxDuration": 1.35,
        "layers": [
            # Gentle sparkling frost-mist onset
            {"wave": "noise", "hp": 4800, "lp": 9800, "a": 0.005, "d": 0.24, "shape": -4.2, "gain": 0.07},
            # Warm plucked winter harp + celesta ascending D-major flourish (D5 - F#5 - A5 - D6)
            *[
                layer
                for at, f in [(0.00, 587.33), (0.075, 739.99), (0.150, 880.00), (0.230, 1174.66)]
                for layer in (
                    {"wave": "pluck", "freq": f, "damp": 0.9982, "blend": 0.46, "lp": 4200, "at": at, "a": 0.002, "d": 0.65, "shape": -3.0, "gain": 1.15},
                    {"wave": "sine", "freq": f, "fm": [2.76, 0.7, 0.06], "at": at + 0.002, "a": 0.002, "d": 0.38, "shape": -3.4, "gain": 0.34},
                )
            ],
            # Luminous celesta / snow-bell Dmaj9 chord bloom (D5, F#5, A5, E6)
            {"wave": "sine", "freq": 587.33, "fm": [2.76, 0.9, 0.11], "at": 0.22, "a": 0.003, "d": 0.78, "shape": -3.2, "gain": 0.38},
            {"wave": "sine", "freq": 739.99, "fm": [2.76, 0.8, 0.10], "at": 0.235, "a": 0.003, "d": 0.74, "shape": -3.2, "gain": 0.34},
            {"wave": "sine", "freq": 880.00, "fm": [2.76, 1.0, 0.11], "at": 0.250, "a": 0.003, "d": 0.78, "shape": -3.2, "gain": 0.38},
            {"wave": "sine", "freq": 1318.51, "fm": [2.76, 1.2, 0.13], "at": 0.285, "a": 0.003, "d": 0.85, "shape": -3.0, "gain": 0.32},
            # Warm octave-down triangle foundation
            {"wave": "triangle", "freq": 293.66, "at": 0.22, "a": 0.010, "h": 0.12, "d": 0.58, "shape": -3.0, "lp": 1500, "gain": 0.30},
        ],
    },
    # 7. Wooden oar dip & water glide (`oar`): soft oarlock warmth + smooth cold-water push + droplets
    "oar": {
        "targetLufs": -21.0,
        "ceilingDb": -2.0,
        "limit": True,
        "verb": [0.22, 0.10],
        "maxDuration": 0.62,
        "layers": [
            # Subtle warm wooden oarlock contact
            {"wave": "modal", "freq": 175, "modes": WOOD_MODES, "a": 0.004, "d": 0.08, "shape": -5.5, "gain": 0.22},
            # Smooth water blade entry & sweep
            {"wave": "pink", "lp": 980, "lpTo": 280, "a": 0.045, "h": 0.08, "d": 0.36, "shape": -3.2, "gain": 0.95},
            {"wave": "brown", "lp": 240, "a": 0.035, "h": 0.10, "d": 0.34, "shape": -3.0, "gain": 0.68},
            {"wave": "noise", "bp": 1500, "bpTo": 650, "q": 1.3, "at": 0.04, "a": 0.02, "d": 0.22, "shape": -4.0, "gain": 0.24},
            # Gentle trailing water droplets off blade
            {"wave": "sine", "freq": 620, "to": 1220, "curve": 3.0, "at": 0.24, "a": 0.002, "d": 0.045, "shape": -4.5, "gain": 0.18},
            {"wave": "sine", "freq": 780, "to": 1480, "curve": 3.0, "at": 0.33, "a": 0.002, "d": 0.040, "shape": -4.5, "gain": 0.13},
        ],
    },
    # 8. Brass fishing reel ratchet (`reel`): cozy softened plinkfx mechanic/ratchet clicks + light line pull
    "reel": {
        "targetLufs": -20.5,
        "ceilingDb": -2.0,
        "limit": True,
        "maxDuration": 0.28,
        "layers": [
            *[
                layer
                for i, at in enumerate((0.00, 0.058, 0.116, 0.174))
                for layer in (
                    {"wave": "noise", "bp": 1950 if i % 2 else 2450, "q": 3.0, "at": at, "a": 0.002, "d": 0.016, "shape": -5.5, "gain": 0.65},
                    {"wave": "modal", "freq": 1850 + (i % 2) * 160, "modes": METAL_MODES, "lp": 5200, "at": at, "a": 0.002, "d": 0.022, "shape": -5.8, "gain": 0.24},
                    {"wave": "pink", "bp": 880, "q": 1.8, "at": at, "a": 0.002, "d": 0.015, "shape": -5.0, "gain": 0.38},
                )
            ],
            # Subtle taut water ripple under the spinning reel
            {"wave": "pink", "bp": 1050, "q": 1.4, "a": 0.015, "h": 0.12, "d": 0.11, "shape": -3.2, "gain": 0.28},
        ],
    },
    # 9. Gentle retract / fish slipped (`miss`): soft line-zip + tender downward D-major sigh (A4 -> F#4)
    "miss": {
        "targetLufs": -20.0,
        "ceilingDb": -2.0,
        "limit": True,
        "verb": [0.28, 0.14],
        "maxDuration": 0.50,
        "layers": [
            {"wave": "pink", "bp": 1400, "bpTo": 520, "q": 1.6, "a": 0.015, "d": 0.16, "shape": -3.8, "gain": 0.50},
            {"wave": "triangle", "freq": 440.0, "lp": 1600, "at": 0.02, "a": 0.004, "d": 0.18, "shape": -3.5, "gain": 0.65},
            {"wave": "triangle", "freq": 369.99, "lp": 1400, "at": 0.135, "a": 0.004, "d": 0.28, "shape": -3.2, "gain": 0.60},
            {"wave": "sine", "freq": 369.99, "at": 0.135, "a": 0.006, "d": 0.28, "shape": -3.2, "gain": 0.35},
        ],
    },
    # 10. Paper & frost-wood UI toggle (`ui`): journal / help crisp page touch + soft wood-bell note
    "ui": {
        "targetLufs": -21.0,
        "ceilingDb": -2.0,
        "limit": True,
        "verb": [0.22, 0.12],
        "maxDuration": 0.28,
        "layers": [
            {"wave": "pink", "bp": 2300, "bpTo": 3400, "q": 1.5, "a": 0.003, "d": 0.032, "shape": -4.8, "gain": 0.45},
            {"wave": "modal", "freq": 587.33, "modes": ICE_MODES, "at": 0.008, "a": 0.002, "d": 0.14, "shape": -4.2, "gain": 0.52},
            {"wave": "sine", "freq": 880.0, "fm": [2.76, 0.6, 0.04], "at": 0.042, "a": 0.002, "d": 0.18, "shape": -3.8, "gain": 0.38},
        ],
    },
}


def synthesize_sfx():
    sr = 48000
    for name, recipe in SFX_RECIPES.items():
        samples = render_sound(recipe, sr=sr, seed=0)
        _write_wav(OUT / f"{name}.wav", samples, sr=sr, stereo=False)


def soundscape():
    compose_bgm()
    compose_winter_ambience()
    synthesize_sfx()


if __name__ == "__main__":
    soundscape()
    print(f"Synthesized winter BGM, ambience, and {len(SFX_RECIPES)} layered SFX to {OUT}")
