import json
import tempfile
import joblib
import mlflow
from sklearn.datasets import load_iris
from iris_pipeline import load_and_preprocess, train_model, evaluate_model

MLFLOW_URI = "http://localhost:5000"
EXPERIMENT_NAME = "iris-kubeflow-pipeline-exp-v2"
REGISTERED_MODEL_NAME = "iris-random-forest"

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

prep_fn = load_and_preprocess.python_func
train_fn = train_model.python_func
eval_fn = evaluate_model.python_func

with tempfile.TemporaryDirectory() as tmpdir, mlflow.start_run(run_name="iris-rf-registered") as run:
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
    })

    prep_fn(test_size, random_state, x_train_p, x_test_p, y_train_p, y_test_p)
    train_fn(n_estimators, random_state, x_train_p, y_train_p, model_p)
    acc = eval_fn(
        x_test_path=x_test_p,
        y_test_path=y_test_p,
        model_path=model_p,
        metrics_path=metrics_p,
    )

    with open(metrics_p) as f:
        metrics = json.load(f)
    mlflow.log_metrics(metrics)

    # Log model artifact under run artifacts
    mlflow.log_artifact(model_p, artifact_path="model")
    mlflow.log_artifact(metrics_p, artifact_path="metrics")

    model_uri = f"runs:/{run.info.run_id}/model/model.joblib"
    mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)

    print(
        f"Registered model '{mv.name}' version {mv.version} "
        f"from run {run.info.run_id} with accuracy={acc:.4f}"
    )
