# Zero-day intrusion detection on NSL-KDD: VAE vs. unsupervised and supervised baselines

Code and results for the manuscript *"Generative Anomaly Detection for Zero-Day Network Intrusions: An Empirical Comparison of a Variational Autoencoder with Unsupervised and Supervised Baselines on NSL-KDD"* (Ali Sahib Radhi).

## Protocol (summary)
* **Data:** NSL-KDD `KDDTrain+.txt` and `KDDTest+.txt` (place them in `data/`). The 17 attack types that occur only in `KDDTest+` (3,750 records) are treated as zero-day attacks.
* **Split:** `KDDTrain+` → train 80% / validation 20%, stratified by label (`random_state=42`).
* **Features (120):** 37 numeric (`log1p`) + 83 one-hot (protocol_type, service, flag; fitted on the train partition); `num_outbound_cmds` dropped; min–max scaling fitted on normal training records only; clipping to [−1, 2].
* **Detectors:** VAE and deterministic AE (256-128-64, latent 16), Isolation Forest, One-Class SVM (unsupervised, trained on normal records only); RBF-SVM and Random Forest (supervised).
* **Threshold:** 95th percentile of scores on normal validation records (no attack data used).
* **Seeds:** 0–4 for VAE, AE, Isolation Forest and Random Forest; one run for the One-Class SVM and supervised SVM.

## Reproduce
```bash
pip install -r requirements.txt
python run_all.py data      # trains and scores every detector; writes runs/
python analyse.py           # tables, DeLong tests, per-type rates, cost, figures -> results/
```
CPU only; about 45 minutes on two cores.

## Files
* `zd_lib.py` – data preparation, models, metrics
* `run_all.py` – experiment runner (resumable)
* `analyse.py` – aggregation, statistics and figures
* `runs/` – per-run metrics (JSON) and validation-loss histories
* `results/` – summary tables, statistical tests and figures used in the paper

License: MIT.
