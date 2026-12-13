"""Toutes les expériences : python run_all.py  ->  figures/ et results.json."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coch.cochlea import FS, auditory_nerve, center_frequencies, erb, erb_rate
from coch.pitch import METHODS, acf, pitch_sacf, summary_acf
from coch.stimuli import (add_noise, harmonic_complex, shifted_complex, telephone, vocoder, vowel)

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
METHOD_COLORS = ["#a0aec0", "#2b6cb0", "#2f855a", "#dd6b20"]
VOWELS = "aeiou"
TEMPLATE_F0 = np.geomspace(95, 300, 8)  # gabarits appris sur des f0 différentes de celles du test


def missing_fundamental() -> dict:
    full = harmonic_complex(200, range(1, 11))
    missing = harmonic_complex(200, range(3, 11))
    nerve, cfs = auditory_nerve(missing)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1, 1.3, 1]})
    ax = axes[0]
    ax.stem(200 * np.arange(1, 11), np.ones(10), linefmt="#a0aec0", markerfmt="o", basefmt=" ",
            label="complet (harmoniques 1-10)")
    ml, sl, _ = ax.stem(200 * np.arange(3, 11), np.ones(8) * 0.8, linefmt="#dd6b20", markerfmt="s", basefmt=" ",
                        label="sans fondamentale (3-10)")
    ax.set_xlim(0, 2200); ax.set_ylim(0, 1.25)
    ax.set_xlabel("Fréquence (Hz)"); ax.set_yticks([])
    ax.set_title("Spectre : rien à 200 Hz ni à 400 Hz", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    ax = axes[1]
    seg = slice(int(0.1 * FS), int(0.13 * FS))
    t_ms = np.arange(seg.stop - seg.start) / FS * 1000
    img = nerve[:, seg] / nerve[:, seg].max(axis=1, keepdims=True)
    ax.imshow(img, aspect="auto", origin="lower", cmap="magma",
              extent=[t_ms[0], t_ms[-1], 0, len(cfs)])
    yt = [0, 16, 32, 48, 63]
    ax.set_yticks(yt, [f"{cfs[i]:.0f}" for i in yt])
    ax.set_ylabel("Fréquence caractéristique (Hz)")
    ax.set_xlabel("Temps (ms)")
    ax.grid(False)
    ax.set_title("Nerf auditif : toutes les fibres battent toutes les 5 ms", fontsize=10)

    ax = axes[2]
    out = {}
    for x, lab, c in ((full, "complet", "#a0aec0"), (missing, "sans fondamentale", "#dd6b20")):
        lags, s = summary_acf(x)
        ax.plot(lags * 1000, s, color=c, lw=1.6, label=lab)
        f0, sal = pitch_sacf(x)
        out[lab] = {"f0": f0, "saillance": sal}
    ax.axvline(5, color="k", ls=":", lw=1)
    ax.set_xlim(0, 16)
    ax.set_xlabel("Délai τ (ms)")
    ax.set_ylabel("Autocorrélation sommaire")
    ax.set_title("Pic à 5 ms : hauteur perçue 200 Hz", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle("La fondamentale absente : on entend 200 Hz alors que le son n'en contient pas", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "01_fondamentale_absente.png")
    plt.close(fig)
    return out


def pitch_shift() -> dict:
    """Composantes 7, 8 et 9 × 200 Hz décalées de Δf (Schouten, Ritsma et Cardozo, 1962)."""
    shifts = np.arange(0, 201, 5)
    fgrid = np.linspace(150, 300, 301)
    heat = []
    est = []
    for d in shifts:
        x = shifted_complex(200, range(7, 10), d)
        lags, s = summary_acf(x)
        heat.append(np.interp(1 / fgrid, lags, s))
        est.append(pitch_sacf(x, fmin=150, fmax=300)[0])
    heat = np.array(heat).T
    est = np.array(est)
    small = shifts <= 100
    slope = float(np.polyfit(shifts[small], est[small], 1)[0])

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.imshow(heat, aspect="auto", origin="lower", cmap="Greys",
              extent=[shifts[0], shifts[-1], fgrid[0], fgrid[-1]])
    for n, c in ((7, "#2b6cb0"), (8, "#dd6b20"), (9, "#2f855a")):
        ax.plot(shifts, (n * 200 + shifts) / n, color=c, lw=1.2, ls="--",
                label=f"(fₙ + Δf) / n, n = {n}")
    ax.plot(shifts, est, "o", color="#c53030", ms=3.5, label="hauteur du modèle (pic le plus haut)")
    ax.set_xlabel("Décalage Δf de toutes les composantes (Hz)")
    ax.set_ylabel("Hauteur candidate (Hz)")
    ax.set_ylim(150, 300)
    ax.grid(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"Composantes 1400 + Δf, 1600 + Δf, 1800 + Δf : la hauteur monte de Δf / 8\n"
                 f"(pente mesurée {slope:.4f}, règle de de Boer 0,125)".replace(".", ",") + f", puis saute d'une branche à l'autre",
                 fontsize=9.5)
    fig.savefig(FIG / "02_glissement_hauteur.png")
    plt.close(fig)
    return {"decalages": shifts.tolist(), "hauteur": est.tolist(), "pente": slope, "pente_de_boer": 1 / 8}


def resolvability() -> dict:
    """Contraste pic/creux du profil d'excitation à chaque harmonique."""
    cfs = center_frequencies(160, 50, 7500)
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for f0, c in ((100, "#2b6cb0"), (200, "#dd6b20"), (400, "#2f855a")):
        hmax = int(7000 / f0)
        x = harmonic_complex(f0, range(1, hmax + 1))
        nerve, _ = auditory_nerve(x, cfs)
        prof = 20 * np.log10(nerve[:, int(0.03 * FS):].mean(axis=1) + 1e-12)
        contrast = []
        for h in range(1, hmax):
            peak = np.interp(erb_rate(h * f0), erb_rate(cfs), prof)
            valley = np.interp(erb_rate((h + 0.5) * f0), erb_rate(cfs), prof)
            contrast.append(peak - valley)
        contrast = np.array(contrast)
        resolved = int(np.argmax(contrast < 1.0)) if np.any(contrast < 1.0) else len(contrast)
        out[f"{f0}"] = {"contraste_dB": contrast.tolist(), "derniere_harmonique_resolue": resolved}
        if f0 == 200:
            axes[0].plot(erb_rate(cfs), prof - prof.max(), color=c, lw=1.4)
            for h in range(1, hmax + 1):
                axes[0].axvline(erb_rate(h * f0), color="#cbd5e0", lw=0.6, zorder=0)
            for h in (1, 2, 4, 8, 12, 20, 30):
                axes[0].text(erb_rate(h * f0), 1.5, str(h), ha="center", fontsize=7, color="#4a5568")
        axes[1].plot(np.arange(1, hmax), contrast, "o-", color=c, ms=3, lw=1.2, label=f"f0 = {f0} Hz")
    axes[0].set_xlabel("Position le long de la cochlée (ERB-rate, Cam)")
    axes[0].set_ylabel("Activité moyenne (dB, relative)")
    axes[0].set_ylim(-25, 3)
    axes[0].set_title("Profil d'excitation d'un son à 200 Hz (numéros = rang harmonique)", fontsize=10)
    axes[1].axhline(1, color="k", ls=":", lw=1)
    axes[1].set_xlim(0, 25)
    axes[1].set_xlabel("Rang harmonique")
    axes[1].set_ylabel("Contraste pic − creux (dB)")
    axes[1].set_title("Au-delà du rang 5 à 8, la cochlée ne sépare plus les harmoniques", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "03_harmoniques_resolues.png")
    plt.close(fig)
    return out


def benchmark(seed: int = 7) -> dict:
    """Erreur grossière (> 20 %) des estimateurs sur des voyelles bruitées."""
    rng = np.random.default_rng(seed)
    snrs = [20, 10, 5, 0, -5]
    f0s = np.geomspace(80, 400, 10)
    out = {}
    for band in ("pleine bande", "téléphone (300-3400 Hz)"):
        res = {m: [] for m in METHODS}
        for snr in snrs:
            err = {m: [] for m in METHODS}
            for f0 in f0s:
                for v in VOWELS:
                    f = f0 * rng.uniform(0.97, 1.03)
                    x = add_noise(vowel(f, v, rng=rng), snr, rng)
                    if band.startswith("tél"):
                        x = telephone(x)
                    for m, fn in METHODS.items():
                        err[m].append(abs(fn(x) / f - 1) > 0.2)
            for m in METHODS:
                res[m].append(float(np.mean(err[m])))
        out[band] = res
    out["snr"] = snrs
    out["n_par_point"] = len(f0s) * len(VOWELS)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), sharey=True)
    for ax, band in zip(axes, ("pleine bande", "téléphone (300-3400 Hz)")):
        for (m, v), c in zip(out[band].items(), METHOD_COLORS):
            ax.plot(snrs, 100 * np.array(v), "o-", color=c, lw=1.8, label=m)
        ax.invert_xaxis()
        ax.set_xlabel("Rapport signal sur bruit (dB)")
        ax.set_title(f"Voyelles bruitées, {band}", fontsize=10)
    axes[0].set_ylabel("Erreurs grossières (> 20 %), en %")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "04_estimateurs.png")
    plt.close(fig)
    return out


def implant() -> dict:
    """Ce qu'un implant cochléaire transmet : le timbre (voyelle) mais pas la hauteur."""
    lag = np.arange(int(FS / 60) + 1) / FS

    def analyse(x):
        nerve, _ = auditory_nerve(x)
        nerve = nerve[:, int(0.03 * FS):]
        profile = np.log(nerve.mean(axis=1) + 1e-9)
        f0, _ = pitch_sacf(x)
        return profile, f0

    conditions = [("normal", None)] + [(f"{n} électrodes, enveloppe 50 Hz", (n, 50)) for n in (2, 4, 8, 16, 22)] \
        + [(f"{n} électrodes, enveloppe 400 Hz", (n, 400)) for n in (4, 8, 22)]
    f0s = np.geomspace(90, 320, 10)
    out = {}
    for name, cond in conditions:
        def proc(x, s):
            return x if cond is None else vocoder(x, cond[0], cond[1], "sine", seed=s)
        # gabarits appris sur d'autres f0 (l'auditeur s'est habitué à son implant)
        tmpl = {v: np.mean([analyse(proc(vowel(f, v), 1000 + j))[0] for j, f in enumerate(TEMPLATE_F0)], axis=0)
                for v in VOWELS}
        ok_v, ok_p, f_list = [], [], []
        for k, f0 in enumerate(f0s):
            for v in VOWELS:
                prof, p = analyse(proc(vowel(f0, v), k))
                corr = {u: np.corrcoef(prof, t)[0, 1] for u, t in tmpl.items()}
                ok_v.append(max(corr, key=corr.get) == v)
                ok_p.append(abs(np.log2(p / f0)) < 1 / 12)
                f_list.append(f0)
        ok_p, f_list = np.array(ok_p), np.array(f_list)
        out[name] = {"voyelle_reconnue": float(np.mean(ok_v)), "hauteur_a_un_demi_ton": float(np.mean(ok_p)),
                     "hauteur_f0_sous_200": float(ok_p[f_list < 200].mean()),
                     "hauteur_f0_sur_200": float(ok_p[f_list >= 200].mean())}

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ns = [2, 4, 8, 16, 22]
    vv = [out[f"{n} électrodes, enveloppe 50 Hz"]["voyelle_reconnue"] for n in ns]
    pp = [out[f"{n} électrodes, enveloppe 50 Hz"]["hauteur_a_un_demi_ton"] for n in ns]
    ax.plot(ns, 100 * np.array(vv), "o-", color="#2b6cb0", lw=2, label="voyelle reconnue")
    ax.plot(ns, 100 * np.array(pp), "s-", color="#c53030", lw=2, label="hauteur juste à un demi-ton près")
    for n in (4, 8, 22):
        r = out[f"{n} électrodes, enveloppe 400 Hz"]
        ax.plot(n, 100 * r["hauteur_a_un_demi_ton"], "s", mfc="white", color="#c53030", ms=7)
        ax.plot(n, 100 * r["voyelle_reconnue"], "o", mfc="white", color="#2b6cb0", ms=7)
    ax.axhline(100 * out["normal"]["voyelle_reconnue"], color="#2b6cb0", ls=":", lw=1)
    ax.axhline(100 * out["normal"]["hauteur_a_un_demi_ton"], color="#c53030", ls=":", lw=1)
    ax.axhline(20, color="k", lw=0.6)
    ax.text(22.3, 21, "hasard (voyelles)", fontsize=7, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Nombre d'électrodes (canaux du vocodeur)")
    ax.set_ylabel("Réussite (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Implant cochléaire simulé : le timbre passe, la hauteur se perd\n"
                 "(pointillés : oreille normale ; symboles vides : enveloppe jusqu'à 400 Hz)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.savefig(FIG / "05_implant_cochleaire.png")
    plt.close(fig)
    return out


def main() -> None:
    t = time.time()
    res = {}
    for name, fn in (("fondamentale_absente", missing_fundamental), ("glissement", pitch_shift),
                     ("resolution", resolvability), ("estimateurs", benchmark), ("implant", implant)):
        res[name] = fn()
        print(f"{name} ({time.time() - t:.0f} s)")
    with open(ROOT / "results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"terminé en {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
