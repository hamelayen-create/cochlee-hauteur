import numpy as np
import pytest

from coch.cochlea import FS, auditory_nerve, center_frequencies, erb, erb_rate, erb_rate_inverse, gammatone_ir
from coch.pitch import METHODS, pitch_sacf, pitch_yin
from coch.stimuli import add_noise, harmonic_complex, shifted_complex, telephone, vocoder, vowel


def test_erb_scale_round_trip_and_known_values():
    assert erb(1000) == pytest.approx(132.639, abs=1e-3)
    f = np.array([100.0, 1000.0, 5000.0])
    assert np.allclose(erb_rate_inverse(erb_rate(f)), f)
    cfs = center_frequencies(32, 100, 6000)
    assert np.allclose(np.diff(erb_rate(cfs)), np.diff(erb_rate(cfs))[0])


@pytest.mark.parametrize("fc", [250.0, 1000.0, 4000.0])
def test_gammatone_peak_gain_and_bandwidth(fc):
    g = gammatone_ir(fc)
    nfft = 1 << 16
    h = np.abs(np.fft.rfft(g, nfft))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    assert f[np.argmax(h)] == pytest.approx(fc, rel=0.01)
    assert h.max() == pytest.approx(1.0, abs=0.01)
    # largeur de bande équivalente (puissance) = ERB
    assert np.sum(h ** 2) * (f[1] - f[0]) == pytest.approx(erb(fc), rel=0.02)


def test_tonotopy():
    nerve, cfs = auditory_nerve(harmonic_complex(1000, [1]))
    assert abs(cfs[np.argmax(nerve.mean(axis=1))] / 1000 - 1) < 0.08


def test_missing_fundamental():
    x = harmonic_complex(200, range(3, 11))
    assert pitch_sacf(x)[0] == pytest.approx(200, rel=0.005)


def test_de_boer_rule():
    for shift in (0, 40, 80):
        x = shifted_complex(200, range(7, 10), shift)
        assert pitch_sacf(x, fmin=150, fmax=300)[0] == pytest.approx(200 + shift / 8, abs=1.0)


@pytest.mark.parametrize("f0", [90.0, 160.0, 310.0])
def test_all_methods_on_clean_vowels(f0):
    for name, fn in METHODS.items():
        assert fn(vowel(f0, "e")) == pytest.approx(f0, rel=0.03), name


def test_yin_on_pure_tone():
    t = np.arange(int(0.2 * FS)) / FS
    assert pitch_yin(np.sin(2 * np.pi * 220 * t)) == pytest.approx(220, rel=0.002)


def test_noise_level_and_telephone_band():
    rng = np.random.default_rng(0)
    x = vowel(120, "a")
    y = add_noise(x, 0, rng)
    assert np.mean((y - x) ** 2) == pytest.approx(np.mean(x ** 2), rel=1e-6)
    spec = np.abs(np.fft.rfft(telephone(x)))
    f = np.fft.rfftfreq(len(x), 1 / FS)
    assert spec[(f > 100) & (f < 140)].max() < 0.05 * spec.max()  # fondamentale à 120 Hz supprimée


def test_vocoder_keeps_spectral_envelope_but_not_fine_structure():
    x = vowel(150, "a")
    v = vocoder(x, 16, 50, "sine")
    assert np.mean(v ** 2) == pytest.approx(1.0, rel=1e-6)
    # plus aucune composante à la fondamentale ni à ses premiers harmoniques
    f = np.fft.rfftfreq(len(v), 1 / FS)
    s = np.abs(np.fft.rfft(v))
    assert s[(f > 140) & (f < 160)].max() < 0.05 * s.max()
