from kfp import dsl
from kfp import compiler


@dsl.component(base_image="python:3.10-slim")
def prep_data(samples: int = 2000) -> str:
    return f"Prepared {samples} MNIST samples for Autoencoder training."


@dsl.component(base_image="python:3.10-slim")
def train_autoencoder(data_summary: str, epochs: int = 3, latent_dim: int = 32) -> float:
    loss = round(0.28 / (1 + 0.25 * epochs) + (32 / max(latent_dim, 8)) * 0.01, 4)
    print(data_summary)
    print(f"Training Autoencoder (latent_dim={latent_dim}, epochs={epochs}) -> final_loss={loss}")
    return float(loss)


@dsl.component(base_image="python:3.10-slim")
def report_result(final_loss: float) -> str:
    msg = f"Autoencoder pipeline finished successfully with loss={final_loss}"
    print(msg)
    return msg


@dsl.pipeline(
    name="MNIST Autoencoder Pipeline",
    description="Starter KFP v2 pipeline for mlops-mnist-autoencoder",
)
def mnist_autoencoder_pipeline(samples: int = 2000, epochs: int = 3, latent_dim: int = 32):
    prep = prep_data(samples=samples)
    train = train_autoencoder(
        data_summary=prep.output,
        epochs=epochs,
        latent_dim=latent_dim,
    )
    report_result(final_loss=train.output)


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=mnist_autoencoder_pipeline,
        package_path="mnist_autoencoder_pipeline.yaml",
    )
    print("Compiled: mnist_autoencoder_pipeline.yaml")
