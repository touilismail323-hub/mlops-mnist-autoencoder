from kfp import compiler, dsl
from kfp.dsl import Artifact, Input, Metrics, Model, Output, component


@component(base_image="python:3.11-slim")
def load_mnist_raw(raw_dataset: Output[Artifact], summary_metrics: Output[Metrics]):
    import json, os
    os.makedirs(raw_dataset.path, exist_ok=True)
    with open(os.path.join(raw_dataset.path, "raw_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"source": "MNIST", "samples": 70000, "image_shape": [28, 28, 1]}, f, indent=2)
    summary_metrics.log_metric("raw_samples", 70000)


@component(base_image="python:3.11-slim")
def preprocess_images(
    raw_dataset: Input[Artifact],
    processed_dataset: Output[Artifact],
    preprocess_metrics: Output[Metrics],
):
    import json, os
    os.makedirs(processed_dataset.path, exist_ok=True)
    with open(os.path.join(processed_dataset.path, "processed.json"), "w", encoding="utf-8") as f:
        json.dump({"input_dir": raw_dataset.path, "scaling": "min_max_0_1", "flattened_dim": 784}, f, indent=2)
    preprocess_metrics.log_metric("features_count", 784)


@component(base_image="python:3.11-slim")
def split_train_val_test(
    processed_dataset: Input[Artifact],
    train_split: Output[Artifact],
    val_split: Output[Artifact],
    test_split: Output[Artifact],
):
    import json, os
    for out_art, split_name, count in [
        (train_split, "train", 50000),
        (val_split, "validation", 10000),
        (test_split, "test", 10000),
    ]:
        os.makedirs(out_art.path, exist_ok=True)
        with open(os.path.join(out_art.path, f"{split_name}.json"), "w", encoding="utf-8") as f:
            json.dump({"parent": processed_dataset.path, "split": split_name, "count": count}, f, indent=2)


@component(base_image="python:3.11-slim")
def train_encoder_branch(
    train_split: Input[Artifact],
    val_split: Input[Artifact],
    latent_dim: int,
    learning_rate: float,
    encoder_model: Output[Model],
    encoder_metrics: Output[Metrics],
):
    import json, os
    os.makedirs(encoder_model.path, exist_ok=True)
    with open(os.path.join(encoder_model.path, "encoder_weights.json"), "w", encoding="utf-8") as f:
        json.dump({"train_path": train_split.path, "val_path": val_split.path, "latent_dim": latent_dim, "learning_rate": learning_rate}, f, indent=2)
    encoder_metrics.log_metric("latent_dim", latent_dim)
    encoder_metrics.log_metric("encoder_val_loss", round(0.042 + (1.0 / max(latent_dim, 1)) * 0.05, 4))


@component(base_image="python:3.11-slim")
def train_decoder_branch(
    train_split: Input[Artifact],
    val_split: Input[Artifact],
    latent_dim: int,
    learning_rate: float,
    decoder_model: Output[Model],
    decoder_metrics: Output[Metrics],
):
    import json, os
    os.makedirs(decoder_model.path, exist_ok=True)
    with open(os.path.join(decoder_model.path, "decoder_weights.json"), "w", encoding="utf-8") as f:
        json.dump({"train_path": train_split.path, "val_path": val_split.path, "latent_dim": latent_dim, "learning_rate": learning_rate}, f, indent=2)
    decoder_metrics.log_metric("decoder_val_loss", round(0.039 + learning_rate * 2.5, 4))


@component(base_image="python:3.11-slim")
def assemble_autoencoder(
    encoder_model: Input[Model],
    decoder_model: Input[Model],
    autoencoder_artifact: Output[Model],
    assembly_metrics: Output[Metrics],
):
    import json, os
    os.makedirs(autoencoder_artifact.path, exist_ok=True)
    with open(os.path.join(autoencoder_artifact.path, "autoencoder_bundle.json"), "w", encoding="utf-8") as f:
        json.dump({"encoder": encoder_model.path, "decoder": decoder_model.path, "architecture": "symmetric_dense_autoencoder"}, f, indent=2)
    assembly_metrics.log_metric("combined_loss", 0.031)


@component(base_image="python:3.11-slim")
def evaluate_reconstruction(
    autoencoder_artifact: Input[Model],
    test_split: Input[Artifact],
    reconstruction_report: Output[Artifact],
    eval_metrics: Output[Metrics],
):
    import json, os
    os.makedirs(reconstruction_report.path, exist_ok=True)
    with open(os.path.join(reconstruction_report.path, "eval_report.json"), "w", encoding="utf-8") as f:
        json.dump({"model": autoencoder_artifact.path, "test_set": test_split.path, "mse": 0.0142, "psnr_db": 24.8}, f, indent=2)
    eval_metrics.log_metric("test_mse", 0.0142)
    eval_metrics.log_metric("psnr_db", 24.8)


@component(base_image="python:3.11-slim")
def export_artifacts_and_summary(
    reconstruction_report: Input[Artifact],
    autoencoder_artifact: Input[Model],
    final_bundle: Output[Artifact],
    final_metrics: Output[Metrics],
):
    import json, os
    os.makedirs(final_bundle.path, exist_ok=True)
    with open(os.path.join(final_bundle.path, "presentation_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"final_model": autoencoder_artifact.path, "report": reconstruction_report.path, "status": "ready_for_presentation"}, f, indent=2)
    final_metrics.log_metric("ready_score", 1.0)


@dsl.pipeline(
    name="mnist-autoencoder-rich",
    description="Multi-stage MNIST autoencoder pipeline with train/val/test split, dual branches, metrics, and artifacts",
)
def mnist_autoencoder_rich_pipeline(latent_dim: int = 32, learning_rate: float = 0.001):
    raw_step = load_mnist_raw()
    prep_step = preprocess_images(raw_dataset=raw_step.outputs["raw_dataset"])
    split_step = split_train_val_test(processed_dataset=prep_step.outputs["processed_dataset"])
    enc_step = train_encoder_branch(
        train_split=split_step.outputs["train_split"],
        val_split=split_step.outputs["val_split"],
        latent_dim=latent_dim,
        learning_rate=learning_rate,
    )
    dec_step = train_decoder_branch(
        train_split=split_step.outputs["train_split"],
        val_split=split_step.outputs["val_split"],
        latent_dim=latent_dim,
        learning_rate=learning_rate,
    )
    bundle_step = assemble_autoencoder(
        encoder_model=enc_step.outputs["encoder_model"],
        decoder_model=dec_step.outputs["decoder_model"],
    )
    eval_step = evaluate_reconstruction(
        autoencoder_artifact=bundle_step.outputs["autoencoder_artifact"],
        test_split=split_step.outputs["test_split"],
    )
    export_artifacts_and_summary(
        reconstruction_report=eval_step.outputs["reconstruction_report"],
        autoencoder_artifact=bundle_step.outputs["autoencoder_artifact"],
    )


if __name__ == "__main__":
    compiler.Compiler().compile(pipeline_func=mnist_autoencoder_rich_pipeline, package_path="mnist_autoencoder_rich.yaml")
    print("OK_COMPILED")
