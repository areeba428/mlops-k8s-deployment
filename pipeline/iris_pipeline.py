import os
import json
import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from kfp import dsl
from kfp import compiler


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["scikit-learn", "numpy", "joblib"],
)
def load_and_preprocess(
    test_size: float,
    random_state: int,
    x_train_path: dsl.OutputPath(str),
    x_test_path: dsl.OutputPath(str),
    y_train_path: dsl.OutputPath(str),
    y_test_path: dsl.OutputPath(str),
):
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=test_size,
        random_state=random_state,
        stratify=iris.target,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    for path, arr in [
        (x_train_path, X_train_scaled),
        (x_test_path, X_test_scaled),
        (y_train_path, y_train),
        (y_test_path, y_test),
    ]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, arr)

    print(f"Preprocessed Iris data: train={X_train_scaled.shape}, test={X_test_scaled.shape}")


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["scikit-learn", "numpy", "joblib"],
)
def train_model(
    n_estimators: int,
    random_state: int,
    x_train_path: dsl.InputPath(str),
    y_train_path: dsl.InputPath(str),
    model_path: dsl.OutputPath(str),
):
    X_train = np.load(x_train_path)
    y_train = np.load(y_train_path)

    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf.fit(X_train, y_train)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(clf, model_path)
    print(f"Trained RandomForestClassifier (n_estimators={n_estimators}) -> {model_path}")


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["scikit-learn", "numpy", "joblib"],
)
def evaluate_model(
    x_test_path: dsl.InputPath(str),
    y_test_path: dsl.InputPath(str),
    model_path: dsl.InputPath(str),
    metrics_path: dsl.OutputPath(str),
) -> float:
    X_test = np.load(x_test_path)
    y_test = np.load(y_test_path)
    model = joblib.load(model_path)

    preds = model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="weighted"))

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump({"accuracy": acc, "f1_weighted": f1}, f, indent=2)

    print(f"Evaluation complete -> accuracy={acc:.4f}, f1_weighted={f1:.4f}")
    return acc


@dsl.pipeline(
    name="iris-classification-pipeline",
    description="Load & preprocess Iris data, train RandomForest model, and evaluate accuracy.",
)
def iris_pipeline(
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
):
    prep_task = load_and_preprocess(
        test_size=test_size,
        random_state=random_state,
    )

    train_task = train_model(
        n_estimators=n_estimators,
        random_state=random_state,
        x_train_path=prep_task.outputs["x_train_path"],
        y_train_path=prep_task.outputs["y_train_path"],
    )

    eval_task = evaluate_model(
        x_test_path=prep_task.outputs["x_test_path"],
        y_test_path=prep_task.outputs["y_test_path"],
        model_path=train_task.outputs["model_path"],
    )


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=iris_pipeline,
        package_path="iris_pipeline.yaml",
    )
    print("Compiled iris_pipeline.yaml successfully.")
