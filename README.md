# Radar dataset generator (safe proxies)

This repository contains a safe, modular Python implementation of an LFM radar signal generator, feature extraction, and a dataset pipeline that produces labeled CSV files for ML training using non-actionable anomaly proxies.

Usage
-----

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the example to generate a tiny dataset:

```bash
python run_example.py
```

3. Generate a larger dataset:

```bash
python -c "from radar_dataset import generate_dataset_csv; generate_dataset_csv('radar_dataset.csv', n_per_class=200)"
```

Notes
-----
- The code intentionally uses non-actionable anomaly proxies instead of real electronic-warfare attack implementations.
- Features include time/frequency statistics, spectral entropy, cross-correlation, and an SNR proxy.
