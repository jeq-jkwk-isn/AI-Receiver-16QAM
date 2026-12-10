# AI Receiver for 5G/6G: Deep Learning vs Classical Detection (16-QAM)

A neural network learns to recover the original bits from noisy, distorted I/Q
samples, and is compared against a textbook receiver using **BER vs SNR**.

## Pipeline
| Stage | File | What it does |
|---|---|---|
| 1. Data generation | `src/data_generation.py`, `modulation.py`, `channel.py` | random bits -> 16-QAM (I,Q) -> channel -> X features, y labels |
| 2. Classical baseline | `src/classical_baseline.py` | MMSE equaliser + minimum-distance demapper |
| 3. AI training | `src/model.py`, `src/train.py` | Dense NN, sigmoid outputs, binary cross-entropy |
| 4. Evaluation | `src/evaluate.py` | BER vs SNR table (CSV) + plot |

Optional: `src/sionna_generator.py` builds the same dataset with **NVIDIA Sionna**
(`pip install sionna`, then `python -m src.sionna_generator`).

## Run
```bash
pip install -r requirements.txt
python main.py impaired     # fading + hardware impairments  (AI wins clearly)
python main.py rayleigh     # fading + imperfect channel estimate
python main.py awgn         # noise only
```
Outputs go to `results/` (model, `ber_results_*.csv`, `ber_vs_snr_*.png`).
Defaults (dataset size, epochs, SNR range) live in `src/config.py`.
A full run takes a few minutes on CPU.

## Data shapes (Data Science view)
- X: `(N, 5)` = [Re(y), Im(y), Re(h_hat), Im(h_hat), scaled SNR]
- y: `(N, 4)` = the 4 bits of each symbol, each 0/1
- Loss: binary cross-entropy; metric: bit accuracy -> BER

## What to expect (be honest in your viva)
- **AWGN:** the classical min-distance demapper is already near-optimal, so the AI
  can only *match* it. This is a correct and expected result.
- **Rayleigh / impaired:** the classical receiver assumes a linear channel and a
  perfect model. The AI learns the amplifier compression, IQ imbalance, phase
  noise and channel-estimate error from data, giving lower BER at medium/high SNR.
  See `results/example_ber_vs_snr_impaired.png` (from a short test run).
- At very low SNR (0-4 dB) noise dominates, so both methods are poor and the gap is small.

## Key terms
I/Q data, QAM, SNR, BER, Sionna: see your project brief.
