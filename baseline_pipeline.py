from kfp import dsl
from kfp.dsl import component, Input, Output, Dataset, Model, Metrics

@component(base_image="python:3.11-slim")
def load_data(raw_data: Output[Dataset]):
    import json, os
    os.makedirs(raw_data.path, exist_ok=True)
    with open(f"{raw_data.path}/info.json", "w") as f:
        json.dump({"samples": 1000, "status": "loaded"}, f)

@component(base_image="python:3.11-slim")
def preprocess(raw_data: Input[Dataset], processed_data: Output[Dataset]):
    import json, os
    os.makedirs(processed_data.path, exist_ok=True)
    with open(f"{raw_data.path}/info.json") as src:
        data = json.load(src)
    data["normalized"] = True
    with open(f"{processed_data.path}/info.json", "w") as dst:
        json.dump(data, dst)

@component(base_image="python:3.11-slim")
def train(
    processed_data: Input[Dataset],
    model: Output[Model],
    train_metrics: Output[Metrics],
):
    import json, os
    os.makedirs(model.path, exist_ok=True)
    with open(f"{model.path}/weights.txt", "w") as f:
        f.write("autoencoder_baseline_weights")
    train_metrics.log_metric("train_loss", 0.045)

@component(base_image="python:3.11-slim")
def evaluate(
    processed_data: Input[Dataset],
    model: Input[Model],
    train_metrics: Input[Metrics],
    evaluation: Output[Dataset],
    metrics: Output[Metrics],
):
    import json, os
    os.makedirs(evaluation.path, exist_ok=True)
    with open(f"{evaluation.path}/report.json", "w") as f:
        json.dump({"val_loss": 0.042, "acc": 0.985}, f)
    metrics.log_metric("val_loss", 0.042)
    metrics.log_metric("acc", 0.985)

@dsl.pipeline(name="mnist-autoencoder-baseline")
def baseline_pipeline():
    step1 = load_data()
    step2 = preprocess(raw_data=step1.outputs["raw_data"])
    step3 = train(processed_data=step2.outputs["processed_data"])
    step4 = evaluate(
        processed_data=step2.outputs["processed_data"],
        model=step3.outputs["model"],
        train_metrics=step3.outputs["train_metrics"],
    )

if __name__ == "__main__":
    from kfp import compiler
    compiler.Compiler().compile(
        pipeline_func=baseline_pipeline,
        package_path="baseline_pipeline.yaml",
    )
    print("DONE: baseline_pipeline.yaml created")
