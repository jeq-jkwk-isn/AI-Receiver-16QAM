"""Central configuration. Change values here to run different experiments."""

# --- Modulation ---
BITS_PER_SYMBOL = 4            # 16-QAM -> 4 bits per (I,Q) point

# --- Channel ---
# "awgn"     : noise only (classical demapper is already optimal here)
# "rayleigh" : multipath (Rayleigh) fading + imperfect channel estimate
# "impaired" : Rayleigh fading + hardware impairments (amplifier
#              nonlinearity, IQ imbalance, phase noise) that classical
#              formulas do NOT model  -> AI shows the biggest gain
CHANNEL = "impaired"

# --- SNR ranges (dB) ---
TRAIN_SNR_RANGE = (0, 25)
EVAL_SNR_LIST = list(range(0, 26, 2))

# --- Dataset sizes ---
NUM_TRAIN_SYMBOLS = 600_000
NUM_VAL_SYMBOLS = 100_000
NUM_EVAL_SYMBOLS = 400_000     # per SNR point (x4 bits each)

# --- Training ---
EPOCHS = 30
BATCH_SIZE = 2048
LEARNING_RATE = 1e-3
SEED = 42

# --- Paths ---
MODEL_PATH = "results/ai_receiver.keras"
PLOT_PATH = "results/ber_vs_snr.png"
CSV_PATH = "results/ber_results.csv"
