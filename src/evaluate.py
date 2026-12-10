"""STAGE 4 - Evaluation: BER vs SNR for Classical vs AI."""
import csv
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config
from .data_generation import make_eval_set
from .classical_baseline import classical_detect


def ber(bits_true, bits_pred):
    """Bit Error Rate = wrong bits / total bits."""
    return float(np.mean(bits_true != bits_pred))


def evaluate(model=None):
    if model is None:
        model = tf.keras.models.load_model(config.MODEL_PATH)

    rows = []
    print(f"{'SNR(dB)':>8} {'Classical BER':>15} {'AI BER':>12}")
    for k, snr in enumerate(config.EVAL_SNR_LIST):
        bits, y, h_hat, X = make_eval_set(config.NUM_EVAL_SYMBOLS, snr,
                                          config.CHANNEL, seed=1000 + k)
        ber_cl = ber(bits, classical_detect(y, h_hat, snr))
        probs = model.predict(X, batch_size=65536, verbose=0)
        ber_ai = ber(bits, (probs > 0.5).astype(int))
        rows.append((snr, ber_cl, ber_ai))
        print(f"{snr:>8} {ber_cl:>15.5f} {ber_ai:>12.5f}")

    with open(config.CSV_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", "ber_classical", "ber_ai"])
        w.writerows(rows)

    snrs, cl, ai = zip(*rows)
    plt.figure(figsize=(7, 5))
    plt.semilogy(snrs, cl, "o-", label="Classical (MMSE + min-distance)")
    plt.semilogy(snrs, ai, "s-", label="AI (Neural Network)")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title(f"BER vs SNR - 16-QAM, channel = {config.CHANNEL}")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.PLOT_PATH, dpi=150)
    print("Saved plot ->", config.PLOT_PATH)
    return rows
