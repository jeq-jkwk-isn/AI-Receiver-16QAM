"""STAGE 2 - Classical baseline receiver (benchmark model).

Textbook receiver:
    1. Equalise  :  x_hat = y * conj(h_hat) / (|h_hat|^2 + N0)   (MMSE equaliser)
    2. Demap     :  pick the nearest 16-QAM point (minimum distance / hard decision)
"""
import numpy as np
from .modulation import constellation
from .channel import snr_to_noise_var


def classical_detect(y, h_hat, snr_db):
    n0 = snr_to_noise_var(snr_db)
    x_hat = y * np.conj(h_hat) / (np.abs(h_hat) ** 2 + n0)
    points, point_bits = constellation()
    # distance of every received symbol to every constellation point
    d = np.abs(x_hat[:, None] - points[None, :])
    nearest = np.argmin(d, axis=1)
    return point_bits[nearest]                   # (N,4) bit decisions
