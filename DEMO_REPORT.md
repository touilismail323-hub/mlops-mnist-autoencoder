# MNIST Autoencoder MLOps - Demo Summary

## 1. Runs History
| Tag | lr | latent_dim | batch_size | val_loss | recon_mse | acc |
| --- | --- | --- | --- | --- | --- | --- |
| baseline-prev | 0.00427 | 53 | 128 | 0.094432 | - | 0.8 |
| exp1-lat32-lr005 | 0.05 | 32 | 64 | 0.171079 | 0.173448 | 0.9333 |
| exp2-lat16-lr008 | 0.08 | 16 | 32 | 0.118287 | 0.118911 | 0.8133 |

## 2. Local Artifacts
comparison_latest.json, confusion.json, model.json, processed.npz, raw_data.npz, run_summary.json

## 3. MinIO Objects (mlpipeline)
- latest (6): comparison_latest.json, confusion.json, model.json, processed.npz, raw_data.npz, run_summary.json
- exp1-lat32-lr005 (6): comparison_latest.json, confusion.json, model.json, processed.npz, raw_data.npz, run_summary.json
- exp2-lat16-lr008 (6): comparison_latest.json, confusion.json, model.json, processed.npz, raw_data.npz, run_summary.json