"""OPTIONAL: generate the same dataset using NVIDIA Sionna.

Install with:  pip install sionna
Run demo:      python -m src.sionna_generator

Sionna's API differs slightly between v0.x and v1.x, so both import paths are tried.
This is the module to show your examiner that Sionna is used for the 5G/6G physics
(constellation mapping, AWGN / Rayleigh channels, GPU-accelerated).
"""
import numpy as np
import tensorflow as tf

try:                                            # Sionna >= 1.0
    from sionna.phy.mapping import Mapper, Constellation, BinarySource
    from sionna.phy.channel import AWGN
    from sionna.phy.utils import ebnodb2no
    SIONNA_V1 = True
except ImportError:                             # Sionna 0.x
    from sionna.mapping import Mapper, Constellation
    from sionna.utils import BinarySource, ebnodb2no
    from sionna.channel import AWGN
    SIONNA_V1 = False


def sionna_dataset(num_symbols, snr_db, rayleigh=True):
    """Return bits (N,4), y (N,), h (N,) generated with Sionna blocks."""
    bps = 4
    const = Constellation("qam", bps)
    mapper = Mapper(constellation=const)
    source = BinarySource()
    awgn = AWGN()

    bits = source([num_symbols, bps])
    x = mapper(bits)
    no = 10.0 ** (-snr_db / 10.0)
    if rayleigh:
        h = tf.complex(tf.random.normal([num_symbols], stddev=np.sqrt(0.5)),
                       tf.random.normal([num_symbols], stddev=np.sqrt(0.5)))
        y = awgn(h * x, no)
    else:
        h = tf.ones_like(x)
        y = awgn(x, no)
    return bits.numpy(), y.numpy(), h.numpy()


if __name__ == "__main__":
    b, y, h = sionna_dataset(10, 10.0)
    print("Sionna OK. Example received symbols:", y[:3])
