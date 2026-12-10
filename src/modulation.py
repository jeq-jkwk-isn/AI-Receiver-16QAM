"""16-QAM mapper / constellation (Gray coded). Pure NumPy."""
import numpy as np

# Gray mapping for 2 bits -> amplitude level
_GRAY = {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3}
_NORM = np.sqrt(10.0)          # makes average symbol energy = 1


def qam16_map(bits):
    """bits: (N,4) array of 0/1 -> complex symbols (N,)"""
    # vectorised lookup: index = 2*b0 + b1
    lut = np.array([-3, -1, 3, 1])                 # index = 2*b0 + b1
    i_lvl = lut[2 * bits[:, 0] + bits[:, 1]]
    q_lvl = lut[2 * bits[:, 2] + bits[:, 3]]
    return (i_lvl + 1j * q_lvl) / _NORM


def constellation():
    """Returns (16,) complex points and (16,4) bits that generated them."""
    all_bits = np.array([[(n >> k) & 1 for k in (3, 2, 1, 0)] for n in range(16)])
    return qam16_map(all_bits), all_bits
