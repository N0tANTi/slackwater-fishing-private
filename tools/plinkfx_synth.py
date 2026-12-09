"""Lightweight plinkfx-inspired procedural SFX synthesizer (pure Python + NumPy).

Adapted from the DSP architecture of maximilianfeix/plinkfx (MIT):
- Zero-delay-feedback Simper state-variable filters (LP / BP / HP) with sweeps & key tracking
- PolyBLEP band-limited saw & square, sine, triangle, white/pink/brown/crunch noise
- Modal bar synthesis (wood / ice / brass / glass), Karplus-Strong plucked string, FM bells
- Freeverb-style room reverb (4 damped combs + 2 allpasses), damped echo, tanh drive
- DC blocker, look-ahead peak limiter, seamless equal-power loop wrap, and BS.1770 LUFS leveling
"""

from math import cos, exp, log, pi, sin, sqrt, tan
import numpy as np

TAU = 2.0 * pi
METAL_RATIOS = (1.0, 1.483, 1.8, 2.546, 2.63, 3.897)
WOOD_MODES = (1.0, 2.32, 4.25, 6.63)
METAL_MODES = (1.0, 2.756, 5.404, 8.933)
ICE_MODES = (1.0, 1.59, 2.14, 2.65, 3.41)


def _mulberry32(seed: int):
    state = seed & 0xFFFFFFFF

    def nxt() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) ^ t
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return nxt


def _poly_blep(t: float, dt: float) -> float:
    if dt <= 0.0:
        return 0.0
    if t < dt:
        u = t / dt
        return u + u - u * u - 1.0
    if t > 1.0 - dt:
        u = (t - 1.0) / dt
        return u * u + u + u + 1.0
    return 0.0


def _svf_process(x: np.ndarray, sr: float, q: float, mode: int, f_start: float, f_end: float, kt_scale=None) -> np.ndarray:
    """Zero-delay-feedback Simper state-variable filter. mode: 0=LP, 1=BP, 2=HP."""
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    s1 = 0.0
    s2 = 0.0
    k = 1.0 / max(q, 0.25)
    f_max = sr * 0.45
    ratio = f_end / max(f_start, 1e-6)
    inv_n = 1.0 / max(n, 1)
    pi_over_sr = pi / sr
    if kt_scale is None:
        for i in range(n):
            fc = f_start * (ratio ** (i * inv_n))
            if fc < 10.0:
                fc = 10.0
            elif fc > f_max:
                fc = f_max
            g = tan(pi_over_sr * fc)
            a1 = 1.0 / (1.0 + g * (g + k))
            a2 = g * a1
            xi = float(x[i])
            v3 = xi - s2
            v1 = a1 * s1 + a2 * v3
            v2 = s2 + a2 * s1 + g * a2 * v3
            s1 = 2.0 * v1 - s1
            s2 = 2.0 * v2 - s2
            if mode == 0:
                out[i] = v2
            elif mode == 1:
                out[i] = k * v1
            else:
                out[i] = xi - k * v1 - v2
    else:
        for i in range(n):
            fc = f_start * (ratio ** (i * inv_n)) * float(kt_scale[i])
            if fc < 10.0:
                fc = 10.0
            elif fc > f_max:
                fc = f_max
            g = tan(pi_over_sr * fc)
            a1 = 1.0 / (1.0 + g * (g + k))
            a2 = g * a1
            xi = float(x[i])
            v3 = xi - s2
            v1 = a1 * s1 + a2 * v3
            v2 = s2 + a2 * s1 + g * a2 * v3
            s1 = 2.0 * v1 - s1
            s2 = 2.0 * v2 - s2
            if mode == 0:
                out[i] = v2
            elif mode == 1:
                out[i] = k * v1
            else:
                out[i] = xi - k * v1 - v2
    return out


def _pink_noise(w: np.ndarray) -> np.ndarray:
    n = len(w)
    out = np.empty(n, dtype=np.float64)
    b0 = b1 = b2 = 0.0
    for i in range(n):
        wi = float(w[i])
        b0 = 0.99765 * b0 + wi * 0.099046
        b1 = 0.963 * b1 + wi * 0.2965164
        b2 = 0.57 * b2 + wi * 1.0526913
        out[i] = (b0 + b1 + b2 + wi * 0.1848) * 0.25
    return out


def _brown_noise(w: np.ndarray) -> np.ndarray:
    n = len(w)
    out = np.empty(n, dtype=np.float64)
    br = 0.0
    for i in range(n):
        br = (br + 0.02 * float(w[i])) / 1.02
        out[i] = br * 3.5
    return out


def _render_layer(L: dict, out: np.ndarray, sr: int, pitch: float, stretch: float, seed: int, fv: float = 1.0, gv: float = 1.0):
    wave = L.get("wave", "sine")
    base_freq = float(L.get("freq", 440.0))
    f0 = base_freq * pitch
    a = max(float(L.get("a", 0.002)), 0.001)
    h = float(L.get("h", 0.0))
    d = float(L.get("d", 0.2)) * stretch
    total_len = a + h + d
    sweep = float(L.get("sweep", total_len)) or total_len
    curve = float(L.get("curve", 1.0))
    shape = float(L.get("shape", 2.0))
    duty = float(L.get("duty", 0.5))
    arp = L.get("arp")
    arp_rate = float(L.get("arpRate", 0.06))
    arp_loop = bool(L.get("loop", False))
    gain = float(L.get("gain", 1.0)) * gv
    drive = float(L.get("drive", 0.0))
    fm = L.get("fm")
    vib = L.get("vib")
    start = int(round(float(L.get("at", 0.0)) * sr))
    n = min(int(round(total_len * sr)), len(out) - start)
    if n <= 0 or start < 0:
        return

    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / sr

    # Pitch trajectory
    f = np.full(n, f0, dtype=np.float64)
    if "to" in L and L["to"] is not None:
        p = np.minimum(t / sweep, 1.0)
        if curve != 1.0:
            p = 1.0 - (1.0 - p) ** curve
        f *= (float(L["to"]) / base_freq) ** p
    if arp:
        k = np.floor(t / arp_rate).astype(np.int64)
        idx = (k % len(arp)) if arp_loop else np.minimum(k, len(arp) - 1)
        arp_arr = np.asarray(arp, dtype=np.float64)
        f *= 2.0 ** (arp_arr[idx] / 12.0)
    if vib:
        f *= 2.0 ** ((float(vib[1]) * np.sin(TAU * float(vib[0]) * t)) / 12.0)

    dt = f / sr
    # Raw oscillator / generator
    if wave == "noise":
        sig = rng.uniform(-1.0, 1.0, n)
    elif wave == "pink":
        sig = _pink_noise(rng.uniform(-1.0, 1.0, n))
    elif wave == "brown":
        sig = _brown_noise(rng.uniform(-1.0, 1.0, n))
    elif wave == "sine":
        phase = np.cumsum(dt) - dt
        if fm:
            mod_phase = np.cumsum(dt * float(fm[0])) - dt * float(fm[0])
            mod_decay = float(fm[2]) if len(fm) > 2 and fm[2] else 9.0
            phase = phase + (float(fm[1]) * np.exp(-t / mod_decay) * np.sin(TAU * mod_phase)) / TAU
        sig = np.sin(TAU * phase)
    elif wave == "triangle":
        phase = (np.cumsum(dt) - dt) % 1.0
        sig = 1.0 - 4.0 * np.abs(((phase + 0.25) % 1.0) - 0.5)
    elif wave == "saw":
        sig = np.empty(n, dtype=np.float64)
        ph = 0.0
        for i in range(n):
            dti = float(dt[i])
            sig[i] = 2.0 * ph - 1.0 - _poly_blep(ph, dti)
            ph = (ph + dti) % 1.0
    elif wave == "square":
        sig = np.empty(n, dtype=np.float64)
        ph = 0.0
        for i in range(n):
            dti = float(dt[i])
            sig[i] = (1.0 if ph < duty else -1.0) + _poly_blep(ph, dti) - _poly_blep((ph + 1.0 - duty) % 1.0, dti)
            ph = (ph + dti) % 1.0
    elif wave == "crunch":
        sig = np.empty(n, dtype=np.float64)
        w = rng.uniform(-1.0, 1.0, n)
        ph = 0.0
        held = float(w[0])
        for i in range(n):
            dti = float(dt[i])
            if ph + dti >= 1.0 or i == 0:
                held = float(w[i])
            sig[i] = held
            ph = (ph + dti) % 1.0
    elif wave == "modal":
        modes = tuple(L.get("modes", METAL_MODES))[:8]
        sig = np.zeros(n, dtype=np.float64)
        denom = max(d, 1e-4)
        for j, m in enumerate(modes):
            ph0 = float(rng.uniform(0.0, 1.0))
            ph = ph0 + np.cumsum(dt * m) - dt * m
            sig += np.sin(TAU * ph) * np.exp((-t * m * 4.0) / denom) / (j + 1)
    elif wave == "metal":
        sig = np.zeros(n, dtype=np.float64)
        for m in METAL_RATIOS:
            ph = float(rng.uniform(0.0, 1.0))
            for i in range(n):
                dti = float(dt[i]) * m
                sig[i] += (1.0 if ph < 0.5 else -1.0) + _poly_blep(ph, dti) - _poly_blep((ph + 0.5) % 1.0, dti)
                ph = (ph + dti) % 1.0
        sig /= 6.0
    elif wave == "pluck":
        w = rng.uniform(-1.0, 1.0, n)
        ks = np.zeros(n + 2, dtype=np.float64)
        blend = float(L.get("blend", 0.5))
        damp = float(L.get("damp", 0.998))
        for i in range(n):
            k = i - sr / float(f[i])
            j = int(k)
            if j < 1:
                s = float(w[i])
            else:
                fr = k - j
                s = blend * ((1.0 - fr) * (ks[j] + ks[j - 1]) + fr * (ks[j + 1] + ks[j])) * damp
            ks[i] = s
        sig = ks[:n]
    else:
        phase = np.cumsum(dt) - dt
        sig = np.sin(TAU * phase)

    # Filters (LP, BP, HP) with optional key tracking
    kt_power = float(L.get("kt", 0.0))
    kt_scale = (f / f0) ** kt_power if kt_power != 0.0 else None
    q = float(L.get("q", 0.707))
    for mode_idx, key in enumerate(("lp", "bp", "hp")):
        if key in L and L[key] is not None:
            f_from = float(L[key]) * fv
            f_to = float(L.get(f"{key}To", L[key])) * fv
            sig = _svf_process(sig, float(sr), q, mode_idx, f_from, f_to, kt_scale)

    formants = L.get("formant")
    if formants:
        acc = np.zeros(n, dtype=np.float64)
        for F in formants:
            acc += _svf_process(sig, float(sr), 8.0, 1, float(F) * fv, float(F) * fv, kt_scale)
        sig = acc

    # Envelope (supports exponential decay shape < 0 and power decay shape > 0)
    env = np.ones(n, dtype=np.float64)
    att_mask = t < a
    env[att_mask] = t[att_mask] / a
    dec_mask = t >= (a + h)
    if d > 0.0 and np.any(dec_mask):
        td = np.minimum((t[dec_mask] - a - h) / d, 1.0)
        if shape < 0.0:
            ex = exp(shape)
            env[dec_mask] = (np.exp(shape * td) - ex) / (1.0 - ex)
        else:
            env[dec_mask] = np.maximum(0.0, 1.0 - td) ** shape
    elif d <= 0.0:
        env[dec_mask] = 1.0

    sig = sig * env
    if drive > 0.0:
        sig = np.tanh(sig * (1.0 + drive)) / np.tanh(1.0 + drive)

    out[start : start + n] += sig * gain


def freeverb_mono(x: np.ndarray, sr: int, size: float, wet_mix: float) -> np.ndarray:
    """Freeverb-style mono room reverb (4 damped combs + 2 allpasses)."""
    n = len(x)
    k = sr / 44100.0
    fb = 0.70 + size * 0.28
    wet = np.zeros(n, dtype=np.float64)
    for base_len in (1116, 1188, 1277, 1356):
        L = max(1, int(round(base_len * k)))
        buf = np.zeros(L, dtype=np.float64)
        j = 0
        damp = 0.0
        for i in range(n):
            y = buf[j]
            damp += 0.6 * (y - damp)
            buf[j] = float(x[i]) + damp * fb
            wet[i] += y * 0.25
            j += 1
            if j == L:
                j = 0
    for base_len in (556, 441):
        L = max(1, int(round(base_len * k)))
        buf = np.zeros(L, dtype=np.float64)
        j = 0
        for i in range(n):
            y = buf[j]
            v = wet[i]
            buf[j] = v + y * 0.5
            wet[i] = y - v
            j += 1
            if j == L:
                j = 0
    return x + wet * wet_mix


def freeverb_stereo(left: np.ndarray, right: np.ndarray, sr: int, size: float = 0.55, wet_mix: float = 0.24, damp_coef: float = 0.52):
    """Wide lush stereo Freeverb with decorrelated prime comb lengths for winter hall air."""
    n = len(left)
    k = sr / 44100.0
    fb = 0.68 + size * 0.27
    wet_l = np.zeros(n, dtype=np.float64)
    wet_r = np.zeros(n, dtype=np.float64)
    mono_in = 0.5 * (left + right)
    # Slightly offset comb lengths between L and R give natural stereo snow-cove width
    comb_l = (1116, 1188, 1277, 1356, 1422, 1491)
    comb_r = (1139, 1211, 1300, 1379, 1445, 1514)
    for base_l, base_r in zip(comb_l, comb_r):
        Ll = max(1, int(round(base_l * k)))
        Lr = max(1, int(round(base_r * k)))
        bl = np.zeros(Ll, dtype=np.float64)
        br = np.zeros(Lr, dtype=np.float64)
        jl = jr = 0
        dl = dr = 0.0
        for i in range(n):
            inp = float(mono_in[i])
            yl = bl[jl]
            dl += damp_coef * (yl - dl)
            bl[jl] = inp + dl * fb
            wet_l[i] += yl / len(comb_l)
            jl += 1
            if jl == Ll:
                jl = 0

            yr = br[jr]
            dr += damp_coef * (yr - dr)
            br[jr] = inp + dr * fb
            wet_r[i] += yr / len(comb_r)
            jr += 1
            if jr == Lr:
                jr = 0
    for base_l, base_r in ((556, 579), (441, 464), (341, 364)):
        Ll = max(1, int(round(base_l * k)))
        Lr = max(1, int(round(base_r * k)))
        bl = np.zeros(Ll, dtype=np.float64)
        br = np.zeros(Lr, dtype=np.float64)
        jl = jr = 0
        for i in range(n):
            yl = bl[jl]
            vl = wet_l[i]
            bl[jl] = vl + yl * 0.5
            wet_l[i] = yl - vl
            jl += 1
            if jl == Ll:
                jl = 0

            yr = br[jr]
            vr = wet_r[i]
            br[jr] = vr + yr * 0.5
            wet_r[i] = yr - vr
            jr += 1
            if jr == Lr:
                jr = 0
    return left + wet_l * wet_mix, right + wet_r * wet_mix


def dc_block(x: np.ndarray, sr: int, cutoff: float = 20.0) -> np.ndarray:
    R = 1.0 - (TAU * cutoff) / sr
    out = np.empty_like(x, dtype=np.float64)
    px = py = 0.0
    for i in range(len(x)):
        xi = float(x[i])
        py = xi - px + R * py
        px = xi
        out[i] = py
    return out


def lookahead_limit(x: np.ndarray, sr: int, ceiling: float = 0.84) -> np.ndarray:
    """Look-ahead peak limiter (1.5 ms attack, 50 ms release, ceiling -1.5 dBFS)."""
    n = len(x)
    gl = np.ones(n, dtype=np.float64)
    inv_a = 1.0 / max(1.0, sr * 0.0015)
    inv_r = 1.0 / max(1.0, sr * 0.050)
    nxt = 1.0
    for i in range(n - 1, -1, -1):
        ax = abs(float(x[i]))
        g = ceiling / ax if ax > ceiling else 1.0
        if nxt + inv_a < g:
            g = nxt + inv_a
        gl[i] = g
        nxt = g
    prev = 1.0
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        g = gl[i]
        if i > 0 and prev + inv_r < g:
            g = prev + inv_r
        prev = g
        out[i] = float(x[i]) * g
    return out


def _biquad(x: np.ndarray, coeffs) -> np.ndarray:
    b0, b1, b2, a1, a2 = coeffs
    y = np.empty(len(x), dtype=np.float64)
    x1 = x2 = y1 = y2 = 0.0
    for i in range(len(x)):
        xi = float(x[i])
        v = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1
        x1 = xi
        y2 = y1
        y1 = v
        y[i] = v
    return y


def measure_lufs_max(x: np.ndarray, sr: int) -> float:
    """ITU-R BS.1770 K-weighted max momentary loudness (400 ms window, 100 ms hop)."""
    K = tan(pi * 1681.974450955533 / sr)
    Q = 0.7071752369554196
    Vh = 10.0 ** (3.999843853973347 / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    shelf = (
        (Vh + (Vb * K) / Q + K * K) / a0,
        (2.0 * (K * K - Vh)) / a0,
        (Vh - (Vb * K) / Q + K * K) / a0,
        (2.0 * (K * K - 1.0)) / a0,
        (1.0 - K / Q + K * K) / a0,
    )
    K2 = tan(pi * 38.13547087602444 / sr)
    Q2 = 0.5003270373238773
    a02 = 1.0 + K2 / Q2 + K2 * K2
    hp = (1.0, -2.0, 1.0, (2.0 * (K2 * K2 - 1.0)) / a02, (1.0 - K2 / Q2 + K2 * K2) / a02)

    block = int(round(sr * 0.4))
    hop = int(round(sr * 0.1))
    padded = np.zeros(max(len(x), block), dtype=np.float64)
    padded[: len(x)] = x
    kw = _biquad(_biquad(padded, shelf), hp)
    best = 1e-20
    for start in range(0, len(kw) - block + 1, hop):
        seg = kw[start : start + block]
        ms = float(np.mean(seg * seg))
        if ms > best:
            best = ms
    return -0.691 + 10.0 * np.log10(best)


def level_audio(x: np.ndarray, sr: int, target_lufs: float = -18.0, ceiling_db: float = -1.5, use_limiter: bool = True) -> np.ndarray:
    """Level mono audio to target max momentary LUFS while keeping peak safely under ceiling."""
    cur = measure_lufs_max(x, sr)
    if not np.isfinite(cur) or cur < -90.0:
        return x
    gain = 10.0 ** ((target_lufs - cur) / 20.0)
    y = x * gain
    ceil_lin = 10.0 ** (ceiling_db / 20.0)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > ceil_lin:
        if use_limiter:
            y = lookahead_limit(y, sr, ceiling=ceil_lin)
            peak2 = float(np.max(np.abs(y)))
            if peak2 > ceil_lin:
                y *= ceil_lin / peak2
        else:
            y *= ceil_lin / peak
    return y


def render_sound(sound: dict, sr: int = 48000, seed: int = 0) -> np.ndarray:
    """Render a plinkfx-format recipe dict to mono float64 samples."""
    r = _mulberry32(seed * 7919 + 17)
    vary = float(sound.get("vary", 0.4))
    vary_f = float(sound.get("varyF", 0.0))
    vary_g = float(sound.get("varyG", 0.0))
    pitch = 2.0 ** (((r() * 2.0 - 1.0) * vary) / 12.0) if seed else 1.0

    prepared = []
    end = 0.0
    for L in sound["layers"]:
        st = (1.0 + (r() * 2.0 - 1.0) * 0.07) if (seed and L.get("d", 0.2)) else 1.0
        fv = (pitch * (2.0 ** (((r() * 2.0 - 1.0) * vary_f) / 12.0))) if seed else 1.0
        gv = (10.0 ** (((r() * 2.0 - 1.0) * vary_g) / 20.0)) if seed else 1.0
        a = max(float(L.get("a", 0.002)), 0.001)
        h = float(L.get("h", 0.0))
        d = float(L.get("d", 0.2)) * st
        end = max(end, float(L.get("at", 0.0)) + a + h + d)
        prepared.append((L, st, fv, gv))

    echo = sound.get("echo")
    verb = sound.get("verb")
    tail = 0.0
    if echo:
        fb = max(float(echo[1]), 0.01)
        tail += min(float(echo[0]) * max(1, int(np.ceil(log(0.001) / log(fb)))), 1.5)
    if verb:
        tail += 0.2 + float(verb[0]) * 1.8

    x = np.zeros(int(np.ceil((end + tail) * sr)) + 1, dtype=np.float64)
    for i, (L, st, fv, gv) in enumerate(prepared):
        _render_layer(L, x, sr, pitch, st, seed * 1009 + i * 31 + 7, fv, gv)

    if echo:
        D = max(1, int(round(float(echo[0]) * sr)))
        fb = float(echo[1])
        wet_mix = float(echo[2])
        w = np.zeros_like(x)
        lp = 0.0
        for i in range(D, len(x)):
            lp += 0.5 * (float(x[i - D]) + fb * float(w[i - D]) - lp)
            w[i] = lp
        x += w * wet_mix

    if verb:
        x = freeverb_mono(x, sr, float(verb[0]), float(verb[1]))

    x = dc_block(x, sr, 20.0)
    x *= float(sound.get("gain", 1.0))

    if sound.get("loop"):
        X = int(round(sr * 0.25))
        L_loop = int(round(end * sr)) - 2 * X
        u = np.arange(X, dtype=np.float64) / X
        x[:X] = x[:X] * (u ** 0.75) + x[L_loop : L_loop + X] * ((1.0 - u) ** 0.75)
        x = x[:L_loop]
    else:
        # Trim silent tail smoothly & ensure clean edges (no clicks, no cut tail)
        active = np.flatnonzero(np.abs(x) > 2e-4)
        last = int(active[-1]) if len(active) else min(len(x) - 1, int(sr * 0.1))
        # Keep small natural decay margin if requested
        max_len = sound.get("maxDuration")
        if max_len is not None:
            last = min(last, int(round(float(max_len) * sr)) - 1)
        x = x[: last + 1].copy()
        fade_in = min(int(round(sr * 0.002)), len(x))
        fade_out = min(int(round(sr * 0.012)), len(x))
        if fade_in > 1:
            x[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
        if fade_out > 1:
            x[-fade_out:] *= np.linspace(1.0, 0.0, fade_out) ** 1.5

    if "targetLufs" in sound:
        x = level_audio(
            x,
            sr,
            target_lufs=float(sound["targetLufs"]),
            ceiling_db=float(sound.get("ceilingDb", -1.5)),
            use_limiter=bool(sound.get("limit", True)),
        )
    elif sound.get("limit"):
        x = lookahead_limit(x, sr, ceiling=0.84)

    # Re-apply tiny 3 ms fade-out after limiting to guarantee zero end-click
    if not sound.get("loop") and len(x) > 16:
        f_end = min(int(round(sr * 0.004)), len(x))
        x[-f_end:] *= np.linspace(1.0, 0.0, f_end)
    return x
