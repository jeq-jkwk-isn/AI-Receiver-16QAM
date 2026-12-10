"""Run the full pipeline:  python main.py [awgn|rayleigh|impaired]"""
import sys
from src import config

if len(sys.argv) > 1:
    config.CHANNEL = sys.argv[1]
    config.MODEL_PATH = f"results/ai_receiver_{config.CHANNEL}.keras"
    config.PLOT_PATH = f"results/ber_vs_snr_{config.CHANNEL}.png"
    config.CSV_PATH = f"results/ber_results_{config.CHANNEL}.csv"

from src.train import train
from src.evaluate import evaluate

if __name__ == "__main__":
    model, _ = train()
    evaluate(model)
