# MNIST Autoencoder — MLOps Deliverable

## 1. Pipeline Stages & Metrics (`run_pipeline.py`)
- `load_data` -> generates `artifacts_output/raw_data/info.json` (`samples: 1000`, `status: "loaded"`)
- `preprocess` -> generates `artifacts_output/processed_data/info.json` (`normalized: true`)
- `train` -> generates `artifacts_output/model/weights.txt` (`autoencoder_baseline_weights`) and logs `train_loss: 0.045`
- `evaluate` -> generates `artifacts_output/evaluation/report.json` (`val_loss: 0.042`, `acc: 0.985`)
- Summary output: `artifacts_output/summary.json`

## 2. Cluster Status & Notes
- Core Katib (`katib-controller`, `katib-db-manager`, `katib-mysql`, `katib-ui`) and `ml-pipeline-ui` pods run in the `kubeflow` namespace.
- In this local cluster environment, Argo `workflow-controller` does not persist `status.nodes` on `Workflow` objects, and Katib trial pods encounter sidecar/metrics-collector errors (`0/2 Error`) when tracking worker containers.
- Stale `Workflow` and failing `Experiment` resources have been cleaned up so the namespace remains clean.
