import tempfile
import json
import mlflow
from iris_pipeline import load_and_preprocess, train_model, evaluate_model

MLFLOW_URI = "http://localhost:5000"
EXPERIMENT_NAME = "iris-kubeflow-pipeline-exp"

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

prep_fn = load_and_preprocess.python_func
train_fn = train_model.python_func
eval_fn = evaluate_model.python_func

with tempfile.TemporaryDirectory() as tmpdir, mlflow.start_run(run_name="iris-rf-run-1") as run:
    x_train_p = f"{tmpdir}/x_train.npy"
    x_test_p = f"{tmpdir}/x_test.npy"
    y_train_p = f"{tmpdir}/y_train.npy"
    y_test_p = f"{tmpdir}/y_test.npy"
    model_p = f"{tmpdir}/model.joblib"
    metrics_p = f"{tmpdir}/metrics.json"

    test_size = 0.2
    random_state = 42
    n_estimators = 100

    mlflow.log_params({
        "test_size": test_size,
        "random_state": random_state,
        "n_estimators": n_estimators,
        "pipeline_spec": "iris_pipeline.yaml",
    })

    prep_fn(
        test_size=test_size,
        random_state=random_state,
        x_train_path=x_train_p,
        x_test_path=x_test_p,
        y_train_path=y_train_p,
        y_test_path=y_test_p,
    )

    train_fn(
        n_estimators=n_estimators,
        random_state=random_state,
        x_train_path=x_train_p,
        y_train_path=y_train_p,
        model_path=model_p,
    )

    acc = eval_fn(
        x_test_path=x_test_p,
        y_test_path=y_test_p,
        model_path=model_p,
        metrics_path=metrics_p,
    )

    with open(metrics_p) as f:
        metrics = json.load(f)

    mlflow.log_metrics(metrics)
    mlflow.log_artifact("iris_pipeline.yaml", artifact_path="pipeline")
    mlflow.log_artifact(model_p, artifact_path="model")
    mlflow.log_artifact(metrics_p, artifact_path="metrics")

    print(f"Logged run_id={run.info.run_id} to experiment '{EXPERIMENT_NAME}' with accuracy={acc:.4f}")
