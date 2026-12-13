"""Trois façons d'estimer la hauteur (fréquence fondamentale f0).

1. **Autocorrélation sommaire** (Licklider, 1951 ; Meddis et O'Mard, 1997) :
   on calcule l'autocorrélation de l'activité de chaque fibre du nerf auditif,
   puis on somme sur les fibres. Le délai τ du plus haut pic donne la période,
   f0 = 1/τ. Modèle *temporel*, fondé sur le verrouillage de phase.
2. **YIN** (de Cheveigné et Kawahara, 2002) : fonction de différence
   d(τ) = Σ (x(t) − x(t+τ))², normalisée par sa moyenne cumulée ; on prend le
   premier creux sous un seuil. Standard en traitement de la parole et de la musique.
3. **Crible harmonique** (« subharmonic summation », Hermes, 1988) : on additionne
   le spectre aux multiples h·f0 de chaque candidat, avec un poids décroissant
   en h. Modèle *spectral*.

On compare aussi l'autocorrélation directe du signal (sans cochlée).
"""

from __future__ import annotations

import numpy as np

from .cochlea import FS, auditory_nerve

FMIN, FMAX = 60.0, 1000.0
LAG_WINDOW = 0.02  # secondes


def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Autocorrélation biaisée (le facteur 1 − τ/T favorise les petits délais), sur le dernier axe."""
    n = x.shape[-1]
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, nfft, axis=-1)
    r = np.fft.irfft(f * np.conj(f), nfft, axis=-1)[..., : max_lag + 1]
    return r / n


def _refine(y: np.ndarray, i: int) -> float:
    """Interpolation parabolique autour de l'indice i."""
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        if den != 0:
            delta = 0.5 * (a - c) / den
            if abs(delta) <= 1:
                return i + delta
    return float(i)


def summary_acf(x: np.ndarray, fs: int = FS, onset: float = 0.03, cfs=None,
                lag_window: float | None = LAG_WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Autocorrélation sommaire (somme sur les fibres), normalisée à 1 au délai nul.

    Les canaux les plus actifs pèsent le plus, comme dans Meddis et O'Mard (1997).
    Une fenêtre exp(−τ / 20 ms) traduit la mémoire limitée du mécanisme de
    comparaison temporelle ; elle évite de confondre la période avec ses
    multiples (erreurs d'octave vers le grave).
    """
    nerve, _ = auditory_nerve(x, cfs, fs)
    nerve = nerve[:, int(onset * fs):]
    nerve = nerve - nerve.mean(axis=1, keepdims=True)
    max_lag = int(fs / FMIN)
    s = acf(nerve, max_lag).sum(axis=0)
    lags = np.arange(max_lag + 1) / fs
    if lag_window:
        s = s * np.exp(-lags / lag_window)
    return lags, s / s[0]


def pitch_sacf(x: np.ndarray, fs: int = FS, cfs=None, fmin: float = FMIN, fmax: float = FMAX) -> tuple[float, float]:
    """(f0 estimée, saillance = hauteur du pic de l'autocorrélation sommaire)."""
    lags, s = summary_acf(x, fs, cfs=cfs)
    lo, hi = int(fs / fmax), int(fs / fmin)
    i = lo + int(np.argmax(s[lo:hi]))
    return fs / _refine(s, i), float(s[i])


def pitch_acf(x: np.ndarray, fs: int = FS) -> float:
    """Autocorrélation directe du signal, sans modèle d'oreille."""
    x = x - x.mean()
    r = acf(x, int(fs / FMIN))
    lo, hi = int(fs / FMAX), int(fs / FMIN)
    i = lo + int(np.argmax(r[lo:hi]))
    return fs / _refine(r, i)


def pitch_yin(x: np.ndarray, fs: int = FS, threshold: float = 0.15) -> float:
    max_lag = int(fs / FMIN)
    w = len(x) - max_lag
    x = x - x.mean()
    e = np.cumsum(np.r_[0.0, x ** 2])
    energy0 = e[w] - e[0]
    energy_tau = e[np.arange(max_lag + 1) + w] - e[np.arange(max_lag + 1)]
    cross = acf_window(x, w, max_lag)
    d = energy0 + energy_tau - 2 * cross
    d[0] = 0.0
    cmnd = np.ones_like(d)
    cum = np.cumsum(d[1:])
    cmnd[1:] = d[1:] * np.arange(1, max_lag + 1) / np.maximum(cum, 1e-12)
    lo = int(fs / FMAX)
    below = np.where(cmnd[lo:] < threshold)[0]
    if len(below):
        i = lo + below[0]
        while i + 1 < len(cmnd) and cmnd[i + 1] < cmnd[i]:
            i += 1
    else:
        i = lo + int(np.argmin(cmnd[lo:]))
    return fs / _refine(cmnd, i)


def acf_window(x: np.ndarray, w: int, max_lag: int) -> np.ndarray:
    """r(τ) = Σ_{t<w} x(t) x(t+τ), pour τ = 0..max_lag."""
    nfft = 1 << int(np.ceil(np.log2(w + max_lag + w)))
    a = np.fft.rfft(x[:w], nfft)
    b = np.fft.rfft(x[: w + max_lag], nfft)
    return np.fft.irfft(np.conj(a) * b, nfft)[: max_lag + 1]


def pitch_harmonic_sieve(x: np.ndarray, fs: int = FS, n_harm: int = 15, decay: float = 0.84) -> float:
    """Somme des sous-harmoniques sur le spectre d'amplitude compressé (Hermes, 1988)."""
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(4 * n)))
    spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n), nfft)) ** 0.5
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    cand = np.exp(np.linspace(np.log(FMIN), np.log(FMAX), 1200))
    score = np.zeros_like(cand)
    for h in range(1, n_harm + 1):
        fh = h * cand
        ok = fh < fs / 2 - 100
        score[ok] += decay ** (h - 1) * np.interp(fh[ok], freqs, spec)
    i = int(np.argmax(score))
    return float(cand[i])


METHODS = {
    "Autocorrélation du signal": pitch_acf,
    "YIN": pitch_yin,
    "Crible harmonique": pitch_harmonic_sieve,
    "Cochlée + autocorrélation sommaire": lambda x: pitch_sacf(x)[0],
}
