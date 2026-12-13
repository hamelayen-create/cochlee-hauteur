"""Modèle de périphérie auditive : banc de filtres gammatone et cellules ciliées.

La membrane basilaire décompose le son en fréquences : chaque point de la cochlée
répond à une bande autour de sa fréquence caractéristique fc, d'autant plus large
que fc est élevée. La largeur de bande rectangulaire équivalente mesurée chez
l'humain (Glasberg et Moore, 1990) vaut

    ERB(f) = 24,7 · (4,37 f / 1000 + 1)  Hz.

Le filtre gammatone d'ordre 4 (Patterson et coll., 1992) reproduit cette
sélectivité : g(t) = t³ · exp(−2π · 1,019 · ERB(fc) · t) · cos(2π fc t).

Les cellules ciliées internes transforment ensuite le mouvement en décharges du
nerf auditif : redressement simple alternance (seul un sens de déflexion ouvre
les canaux), compression, puis perte du verrouillage de phase au-dessus de
~1 kHz (filtre passe-bas).
"""

from __future__ import annotations

import numpy as np

FS = 16_000


def erb(f):
    return 24.7 * (4.37 * np.asarray(f, float) / 1000 + 1)


def erb_rate(f):
    """Nombre d'ERB en dessous de f (échelle « Cam »)."""
    return 21.4 * np.log10(4.37 * np.asarray(f, float) / 1000 + 1)


def erb_rate_inverse(e):
    return (10 ** (np.asarray(e, float) / 21.4) - 1) * 1000 / 4.37


def center_frequencies(n: int = 64, fmin: float = 80.0, fmax: float = 7000.0) -> np.ndarray:
    """n fréquences caractéristiques régulièrement espacées sur l'échelle ERB."""
    return erb_rate_inverse(np.linspace(erb_rate(fmin), erb_rate(fmax), n))


def gammatone_ir(fc: float, fs: int = FS, order: int = 4, duration: float = 0.064) -> np.ndarray:
    """Réponse impulsionnelle normalisée (gain 1 à fc)."""
    t = np.arange(int(duration * fs)) / fs
    b = 1.019 * erb(fc)
    g = t ** (order - 1) * np.exp(-2 * np.pi * b * t) * np.cos(2 * np.pi * fc * t)
    gain = np.abs(np.sum(g * np.exp(-2j * np.pi * fc * t)))
    return g / gain


def butterworth_gain(f, cutoff, order: int = 2, kind: str = "low", cutoff_high=None):
    """Module de la réponse d'un filtre de Butterworth (passe-bas, passe-haut ou passe-bande)."""
    f = np.abs(np.asarray(f, float)) + 1e-12
    if kind == "low":
        return 1 / np.sqrt(1 + (f / cutoff) ** (2 * order))
    if kind == "high":
        return 1 / np.sqrt(1 + (cutoff / f) ** (2 * order))
    return butterworth_gain(f, cutoff, order, "high") * butterworth_gain(f, cutoff_high, order, "low")


def fft_filter(x: np.ndarray, gain, fs: int = FS) -> np.ndarray:
    """Filtrage à phase nulle dans le domaine fréquentiel (sur le dernier axe).

    `gain` : fonction de la fréquence (Hz) renvoyant le module de la réponse."""
    n = x.shape[-1]
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    return np.fft.irfft(np.fft.rfft(x, nfft, axis=-1) * gain(f), nfft, axis=-1)[..., :n]


def filterbank(x: np.ndarray, cfs: np.ndarray, fs: int = FS) -> np.ndarray:
    """Sortie de la membrane basilaire, shape (canaux, échantillons) : convolution causale par FFT."""
    irs = np.stack([gammatone_ir(fc, fs) for fc in cfs])
    n = len(x) + irs.shape[1] - 1
    nfft = 1 << int(np.ceil(np.log2(n)))
    y = np.fft.irfft(np.fft.rfft(irs, nfft, axis=-1) * np.fft.rfft(x, nfft), nfft, axis=-1)
    return y[:, : len(x)]


def hair_cells(bm: np.ndarray, fs: int = FS, compression: float = 0.4, lowpass: float = 1200.0) -> np.ndarray:
    """Probabilité de décharge du nerf auditif (unités arbitraires)."""
    r = np.maximum(bm, 0.0) ** compression
    return np.maximum(fft_filter(r, lambda f: butterworth_gain(f, lowpass, 2), fs), 0.0)


def auditory_nerve(x: np.ndarray, cfs: np.ndarray | None = None, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    cfs = center_frequencies() if cfs is None else cfs
    return hair_cells(filterbank(x, cfs, fs), fs), cfs
