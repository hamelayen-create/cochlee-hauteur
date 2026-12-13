"""Sons de test : complexes harmoniques, voyelles synthétiques, vocodeur d'implant cochléaire."""

from __future__ import annotations

import numpy as np
from .cochlea import FS, butterworth_gain, fft_filter

DURATION = 0.25


def _t(duration: float = DURATION, fs: int = FS) -> np.ndarray:
    return np.arange(int(duration * fs)) / fs


def ramp(x: np.ndarray, fs: int = FS, ms: float = 10.0) -> np.ndarray:
    n = int(ms * fs / 1000)
    w = np.ones_like(x)
    w[:n] = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    w[-n:] = w[:n][::-1]
    return x * w


def complex_tone(freqs, amps=None, phases=None, duration: float = DURATION, fs: int = FS) -> np.ndarray:
    t = _t(duration, fs)
    freqs = np.asarray(freqs, float)
    amps = np.ones_like(freqs) if amps is None else np.asarray(amps, float)
    phases = np.zeros_like(freqs) if phases is None else np.asarray(phases, float)
    x = (amps[:, None] * np.cos(2 * np.pi * freqs[:, None] * t + phases[:, None])).sum(axis=0)
    return ramp(x / np.sqrt(np.mean(x ** 2)), fs)


def harmonic_complex(f0: float, harmonics, **kw) -> np.ndarray:
    return complex_tone(f0 * np.asarray(harmonics, float), **kw)


def shifted_complex(f0: float, harmonics, shift: float, **kw) -> np.ndarray:
    """Composantes n·f0 + Δf : espacées de f0 mais non harmoniques (Schouten, 1962)."""
    return complex_tone(f0 * np.asarray(harmonics, float) + shift, **kw)


FORMANTS = {  # Peterson et Barney (1952), voix d'homme ; largeurs de bande usuelles
    "a": ((730, 80), (1090, 90), (2440, 120)),
    "i": ((270, 60), (2290, 100), (3010, 120)),
    "u": ((300, 60), (870, 80), (2240, 120)),
    "e": ((530, 60), (1840, 100), (2480, 120)),
    "o": ((570, 70), (840, 80), (2410, 120)),
}


def vowel(f0: float, which: str = "a", duration: float = DURATION, fs: int = FS, jitter: float = 0.0,
          rng: np.random.Generator | None = None) -> np.ndarray:
    """Voyelle par le modèle source-filtre : impulsions glottiques (pente −12 dB/octave)
    filtrées par trois résonances formantiques."""
    t = _t(duration, fs)
    n_max = int((fs / 2 - 200) / f0)
    h = np.arange(1, n_max + 1)
    f = h * f0
    amp = 1.0 / h ** 2
    for fc, bw in FORMANTS[which]:
        amp = amp * 1.0 / np.abs(1 - (f / fc) ** 2 + 1j * f * bw / fc ** 2)
    rng = rng or np.random.default_rng(0)
    phase = rng.uniform(0, 2 * np.pi, n_max) * jitter
    # légère modulation de f0 (vibrato de 5 Hz, ±0,5 %) pour un son plus naturel
    inst = 2 * np.pi * f0 * (t + 0.005 / (2 * np.pi * 5) * np.sin(2 * np.pi * 5 * t))
    x = (amp[:, None] * np.cos(h[:, None] * inst + phase[:, None])).sum(axis=0)
    return ramp(x / np.sqrt(np.mean(x ** 2)), fs)


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(len(x))
    noise *= np.sqrt(np.mean(x ** 2) / np.mean(noise ** 2)) * 10 ** (-snr_db / 20)
    return x + noise


def telephone(x: np.ndarray, fs: int = FS) -> np.ndarray:
    """Bande téléphonique 300-3400 Hz : la fondamentale d'une voix grave disparaît."""
    return fft_filter(x, lambda f: butterworth_gain(f, 300, 6, "band", 3400), fs)


def vocoder(x: np.ndarray, n_channels: int = 16, env_cutoff: float = 50.0, carrier: str = "noise",
            fmin: float = 200.0, fmax: float = 7000.0, fs: int = FS, seed: int = 0) -> np.ndarray:
    """Simulation acoustique d'un implant cochléaire (Shannon et coll., 1995).

    Le son est découpé en n_channels bandes (une par électrode) ; dans chaque bande
    on ne garde que l'enveloppe (redressement puis passe-bas à env_cutoff Hz),
    qui module un bruit ou une sinusoïde à la fréquence centrale de la bande.
    La structure fine temporelle, porteuse de la hauteur, est perdue.
    """
    rng = np.random.default_rng(seed)
    edges = np.geomspace(fmin, fmax, n_channels + 1)
    t = np.arange(len(x)) / fs
    out = np.zeros_like(x)
    for lo, hi in zip(edges[:-1], edges[1:]):
        band_gain = lambda f, lo=lo, hi=hi: butterworth_gain(f, lo, 3, "band", hi)
        band = fft_filter(x, band_gain, fs)
        env = np.maximum(fft_filter(np.abs(band), lambda f: butterworth_gain(f, env_cutoff, 2), fs), 0)
        if carrier == "noise":
            c = fft_filter(rng.standard_normal(len(x)), band_gain, fs)
            c /= np.sqrt(np.mean(c ** 2))
        else:
            c = np.sin(2 * np.pi * np.sqrt(lo * hi) * t)
        out += env * c
    return out / np.sqrt(np.mean(out ** 2))
