"""Wireless channel models. Pure NumPy.

Every function returns what a receiver would actually see:
    y      : received complex symbols
    h_hat  : the receiver's (imperfect) estimate of the channel
"""
import numpy as np


def snr_to_noise_var(snr_db):
    """Signal power is 1, so noise variance N0 = 10^(-SNR/10)."""
    return 10.0 ** (-np.asarray(snr_db) / 10.0)


def _cn(shape, var, rng):
    """Complex Gaussian noise with variance `var` (broadcastable)."""
    return np.sqrt(var / 2.0) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def awgn_channel(x, snr_db, rng):
    n0 = snr_to_noise_var(snr_db)
    y = x + _cn(x.shape, n0, rng)
    h_hat = np.ones_like(x)                      # no fading, channel = 1
    return y, h_hat


def rayleigh_channel(x, snr_db, rng, impaired=False):
    """Multipath (Rayleigh) fading: y = h*x + n,  h ~ CN(0,1).

    The receiver does NOT know h exactly. It estimates it from a pilot,
    so h_hat = h + e with error variance equal to the noise variance.
    If impaired=True, hardware impairments distort x first.
    """
    n0 = snr_to_noise_var(snr_db)
    h = _cn(x.shape, 1.0, rng)
    tx = hardware_impairments(x, rng) if impaired else x
    y = h * tx + _cn(x.shape, n0, rng)
    h_hat = h + _cn(x.shape, n0, rng)            # pilot-based (LS) estimate
    return y, h_hat


def hardware_impairments(x, rng):
    """Non-linear distortions that textbook receivers ignore."""
    # 1) Power-amplifier compression (AM/AM saturation)
    amp = np.abs(x)
    comp = amp / (1.0 + (amp / 1.1) ** 4) ** 0.25
    x = comp * np.exp(1j * np.angle(x))
    # 2) IQ imbalance (gain 1.15, phase 8 degrees)
    g, phi = 1.15, np.deg2rad(8.0)
    x = x.real + 1j * g * (x.imag * np.cos(phi) + x.real * np.sin(phi))
    # 3) Random phase noise (std ~ 6 degrees)
    x = x * np.exp(1j * np.deg2rad(6.0) * rng.standard_normal(x.shape))
    return x


def apply_channel(name, x, snr_db, rng):
    if name == "awgn":
        return awgn_channel(x, snr_db, rng)
    if name == "rayleigh":
        return rayleigh_channel(x, snr_db, rng, impaired=False)
    if name == "impaired":
        return rayleigh_channel(x, snr_db, rng, impaired=True)
    raise ValueError(f"Unknown channel '{name}'")
