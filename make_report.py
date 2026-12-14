import csv
from pathlib import Path
import boto3

rows = list(csv.DictReader(Path("runs_history.csv").open(encoding="utf-8")))
local_files = sorted([p.name for p in Path("local_artifacts").iterdir() if p.is_file()])

s3 = boto3.client(
    "s3",
    endpoint_url="http://127.0.0.1:9000",
    aws_access_key_id="minio",
    aws_secret_access_key="minio123",
)
bucket = "mlpipeline"

def list_names(prefix):
    objs = s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])
    return [o["Key"].split("/")[-1] for o in objs]

latest_objs = list_names("v2/artifacts/mnist-autoencoder-pipeline/latest/")
exp1_objs = list_names("v2/artifacts/mnist-autoencoder-pipeline/exp1-lat32-lr005/")
exp2_objs = list_names("v2/artifacts/mnist-autoencoder-pipeline/exp2-lat16-lr008/")

lines = [
    "# MNIST Autoencoder MLOps - Demo Summary",
    "",
    "## 1. Runs History",
    "| Tag | lr | latent_dim | batch_size | val_loss | recon_mse | acc |",
    "| --- | --- | --- | --- | --- | --- | --- |",
]
for r in rows:
    recon = r["reconstruction_mse"] if r["reconstruction_mse"] else "-"
    lines.append(
        f"| {r['tag']} | {r['lr']} | {r['latent_dim']} | {r['batch_size']} | {r['val_loss']} | {recon} | {r['latent_nearest_centroid_acc']} |"
    )

lines += [
    "",
    "## 2. Local Artifacts",
    ", ".join(local_files) if local_files else "None",
    "",
    "## 3. MinIO Objects (mlpipeline)",
    f"- latest ({len(latest_objs)}): " + (", ".join(latest_objs) if latest_objs else "None"),
    f"- exp1-lat32-lr005 ({len(exp1_objs)}): " + (", ".join(exp1_objs) if exp1_objs else "None"),
    f"- exp2-lat16-lr008 ({len(exp2_objs)}): " + (", ".join(exp2_objs) if exp2_objs else "None"),
]

report = "\n".join(lines)
Path("DEMO_REPORT.md").write_text(report, encoding="utf-8")
print(report)
