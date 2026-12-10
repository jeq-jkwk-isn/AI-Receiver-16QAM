"""STAGE 1 - Synthetic dataset creation  (X features, y labels).

Uses NVIDIA Sionna if installed, otherwise the NumPy generator.
Both produce the same dataset format.
"""
import numpy as np
from . import config
from .modulation import qam16_map
from .channel import apply_channel


def generate_raw(num_symbols, snr_db, channel, rng):
    """Returns bits (N,4), y (N,) complex, h_hat (N,) complex."""
    bits = rng.integers(0, 2, size=(num_symbols, config.BITS_PER_SYMBOL))
    x = qam16_map(bits)
    y, h_hat = apply_channel(channel, x, snr_db, rng)
    return bits, y, h_hat


def to_features(y, h_hat, snr_db):
    """Neural-net input X: [Re(y), Im(y), Re(h_hat), Im(h_hat), SNR_scaled]."""
    snr = np.broadcast_to(np.asarray(snr_db, dtype=np.float32), y.shape)
    return np.stack(
        [y.real, y.imag, h_hat.real, h_hat.imag, (snr - 12.5) / 12.5], axis=1
    ).astype(np.float32)


def make_dataset(num_symbols, snr_range, channel, seed):
    """Training/validation set with a random SNR for every sample."""
    rng = np.random.default_rng(seed)
    snr_db = rng.uniform(snr_range[0], snr_range[1], size=num_symbols)
    bits, y, h_hat = generate_raw(num_symbols, snr_db, channel, rng)
    X = to_features(y, h_hat, snr_db)
    return X, bits.astype(np.float32), (y, h_hat, snr_db)


def make_eval_set(num_symbols, snr_db, channel, seed):
    """Test set at ONE fixed SNR."""
    rng = np.random.default_rng(seed)
    bits, y, h_hat = generate_raw(num_symbols, snr_db, channel, rng)
    return bits, y, h_hat, to_features(y, h_hat, snr_db)
