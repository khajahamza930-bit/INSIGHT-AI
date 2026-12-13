from io import BytesIO
import json
import zipfile

import pandas as pd
import pytest

from backend.app.services import dataset_service, ml_service


def upload_dataframe(authenticated_client, dataframe):
    buffer = BytesIO()
    dataframe.to_csv(buffer, index=False)

    response = authenticated_client.post(
        "/datasets/upload",
        files={"file": ("training.csv", buffer.getvalue(), "text/csv")},
    )

    assert response.status_code == 200
    return response.json()["dataset_id"]


def test_classification_training(authenticated_client, tmp_path, monkeypatch):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    dataframe = pd.DataFrame({
        "age": list(range(20)),
        "city": ["Hyderabad", "Delhi"] * 10,
        "purchased": ["yes", "no"] * 10,
    })

    dataset_id = upload_dataframe(authenticated_client, dataframe)

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "purchased", "task": "classification"},
    )

    assert response.status_code == 200
    result = response.json()

    assert result["task"] == "classification"
    assert result["target_column"] == "purchased"
    assert "accuracy" in result["metrics"]
    assert "f1_weighted" in result["metrics"]
    evaluation = result["evaluation"]
    assert evaluation["evaluation_rows"] == result["testing_rows"]
    assert evaluation["sample_size"] in {"limited", "small", "larger"}
    assert 0 <= evaluation["evaluation_coverage"] <= 100
    assert 0 <= evaluation["baseline_value"] <= 1
    assert isinstance(evaluation["beats_baseline"], bool)
    assert len(evaluation["class_distribution"]) == 2
    assert sum(item["count"] for item in evaluation["class_distribution"]) == result["testing_rows"]
    assert result["training_rows"] + result["testing_rows"] == 20
    assert (ml_service.MODEL_DIR / f"{result['model_id']}.joblib").is_file()


def test_regression_training(authenticated_client, tmp_path, monkeypatch):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    dataframe = pd.DataFrame({
        "experience": list(range(20)),
        "department": ["AI", "Data"] * 10,
        "salary": [30000 + value * 2500 for value in range(20)],
    })

    dataset_id = upload_dataframe(authenticated_client, dataframe)

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "salary", "task": "regression"},
    )

    assert response.status_code == 200
    result = response.json()

    assert result["task"] == "regression"
    assert "mae" in result["metrics"]
    assert "rmse" in result["metrics"]
    assert "r2" in result["metrics"]
    evaluation = result["evaluation"]
    assert evaluation["evaluation_rows"] == result["testing_rows"]
    assert evaluation["baseline_name"] == "training_mean"
    assert evaluation["baseline_value"] >= 0
    assert evaluation["model_value"] >= 0
    assert isinstance(evaluation["beats_baseline"], bool)


def test_auto_detects_classification(authenticated_client, tmp_path, monkeypatch):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })

    dataset_id = upload_dataframe(authenticated_client, dataframe)

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "auto"},
    )

    assert response.status_code == 200
    assert response.json()["task"] == "classification"


def test_training_rejects_unknown_target(authenticated_client):
    dataframe = pd.DataFrame({
        "hours": list(range(10)),
        "passed": [0, 1] * 5,
    })

    dataset_id = upload_dataframe(authenticated_client, dataframe)

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "unknown", "task": "auto"},
    )

    assert response.status_code == 400


def test_training_rejects_invalid_task(authenticated_client):
    dataframe = pd.DataFrame({
        "hours": list(range(10)),
        "passed": [0, 1] * 5,
    })

    dataset_id = upload_dataframe(authenticated_client, dataframe)

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "clustering"},
    )

    assert response.status_code == 422

def _prepare_prediction_test(
    authenticated_client,
    monkeypatch,
    tmp_path,
    dataframe,
):
    monkeypatch.setattr(dataset_service, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    dataset_id = upload_dataframe(authenticated_client, dataframe)
    return dataset_id


def test_saved_classifier_returns_predictions(authenticated_client, monkeypatch, tmp_path):
    import pandas as pd

    dataframe = pd.DataFrame({
    "hours": list(range(20)),
    "passed": [0, 1] * 10,
    })
    dataset_id = _prepare_prediction_test(
    authenticated_client, monkeypatch, tmp_path, dataframe
    )
    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert training.status_code == 200, training.text
    model_id = training.json()["model_id"]

    response = authenticated_client.post(
        f"/models/{model_id}/predict",
        json={"rows": [{"hours": 3}, {"hours": 12}]},
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["model_id"] == model_id
    assert result["task"] == "classification"
    assert result["count"] == 2
    assert len(result["predictions"]) == 2


def test_prediction_rejects_missing_features(authenticated_client, monkeypatch, tmp_path):
    import pandas as pd

    dataframe = pd.DataFrame({
    "hours": list(range(20)),
    "passed": [0, 1] * 10,
    })
    dataset_id = _prepare_prediction_test(
    authenticated_client, monkeypatch, tmp_path, dataframe
    )
    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert training.status_code == 200, training.text
    model_id = training.json()["model_id"]

    response = authenticated_client.post(
        f"/models/{model_id}/predict",
        json={"rows": [{"other_column": 5}]},
    )

    assert response.status_code == 400
    assert "Missing required feature columns" in response.json()["detail"]

def test_prediction_rejects_empty_rows(authenticated_client):
    response = authenticated_client.post(
        "/models/00000000-0000-0000-0000-000000000001/predict",
        json={"rows": []},
    )

    assert response.status_code == 422


def test_prediction_rejects_more_than_1000_rows(authenticated_client):
    response = authenticated_client.post(
        "/models/00000000-0000-0000-0000-000000000001/predict",
        json={"rows": [{"hours": 1}] * 1001},
    )

    assert response.status_code == 422


def test_account_cannot_predict_with_another_users_model(
    authenticated_client,
    other_authenticated_client,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })
    dataset_id = upload_dataframe(authenticated_client, dataframe)

    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert training.status_code == 200, training.text

    model_id = training.json()["model_id"]

    response = other_authenticated_client.post(
        f"/models/{model_id}/predict",
        json={"rows": [{"hours": 5}, {"hours": 12}]},
    )

    assert response.status_code == 404


def test_prediction_returns_server_error_for_corrupt_artifact(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    import pandas as pd

    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert training.status_code == 200, training.text

    model_id = training.json()["model_id"]
    artifact_path = ml_service.MODEL_DIR / f"{model_id}.joblib"
    artifact_path.write_bytes(b"corrupted model artifact")

    try:
        response = authenticated_client.post(
            f"/models/{model_id}/predict",
            json={"rows": [{"hours": 5}]},
        )
    except Exception as exc:
        raise AssertionError(
            "Corrupted model artifacts must return a controlled HTTP response."
        ) from exc

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Saved model artifact is unavailable or invalid."
    )


def test_prediction_returns_server_error_for_malformed_artifact(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    import pandas as pd

    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert training.status_code == 200, training.text

    model_id = training.json()["model_id"]

    monkeypatch.setattr(
        ml_service.joblib,
        "load",
        lambda path: {"feature_columns": ["hours"]},
    )

    try:
        response = authenticated_client.post(
            f"/models/{model_id}/predict",
            json={"rows": [{"hours": 5}]},
        )
    except Exception as exc:
        raise AssertionError(
            "Malformed model artifacts must return a controlled HTTP response."
        ) from exc

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Saved model artifact is unavailable or invalid."
    )


def test_prediction_rejects_tampered_artifact_metadata(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    import copy
    import pandas as pd

    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert training.status_code == 200, training.text

    model_id = training.json()["model_id"]
    artifact_path = ml_service.MODEL_DIR / f"{model_id}.joblib"

    original_load = ml_service.joblib.load
    original_artifact = original_load(artifact_path)

    assert isinstance(original_artifact, dict)

    invalid_artifacts = []

    wrong_model_id = copy.deepcopy(original_artifact)
    wrong_model_id["model_id"] = "00000000-0000-0000-0000-000000000001"
    invalid_artifacts.append(wrong_model_id)

    wrong_dataset_id = copy.deepcopy(original_artifact)
    wrong_dataset_id["dataset_id"] = "00000000-0000-0000-0000-000000000002"
    invalid_artifacts.append(wrong_dataset_id)

    wrong_task = copy.deepcopy(original_artifact)
    wrong_task["task"] = "regression"
    invalid_artifacts.append(wrong_task)

    duplicate_features = copy.deepcopy(original_artifact)
    duplicate_features["feature_columns"] = ["hours", "hours"]
    invalid_artifacts.append(duplicate_features)

    for invalid_artifact in invalid_artifacts:
        monkeypatch.setattr(
            ml_service.joblib,
            "load",
            lambda path, artifact=invalid_artifact: artifact,
        )

        try:
            response = authenticated_client.post(
                f"/models/{model_id}/predict",
                json={"rows": [{"hours": 5}]},
            )
        except Exception as exc:
            raise AssertionError(
                "Tampered model metadata must return a controlled HTTP response."
            ) from exc

        assert response.status_code == 500, response.text
        assert response.json()["detail"] == (
            "Saved model artifact is unavailable or invalid."
        )


def test_prediction_returns_controlled_error_when_inference_fails(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    import pandas as pd

    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert training.status_code == 200, training.text

    model_id = training.json()["model_id"]
    artifact_path = ml_service.MODEL_DIR / f"{model_id}.joblib"

    artifact = ml_service.joblib.load(artifact_path)

    class BrokenPredictor:
        def predict(self, features):
            raise RuntimeError("Simulated estimator failure")

    artifact["model"] = BrokenPredictor()

    monkeypatch.setattr(
        ml_service.joblib,
        "load",
        lambda path: artifact,
    )

    try:
        response = authenticated_client.post(
            f"/models/{model_id}/predict",
            json={"rows": [{"hours": 5}]},
        )
    except Exception as exc:
        raise AssertionError(
            "Inference failures must return a controlled HTTP response."
        ) from exc

    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction could not be generated."


def test_prediction_rejects_invalid_prediction_shapes(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    import numpy as np
    import pandas as pd

    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert training.status_code == 200, training.text

    model_id = training.json()["model_id"]
    artifact_path = ml_service.MODEL_DIR / f"{model_id}.joblib"
    original_artifact = ml_service.joblib.load(artifact_path)

    invalid_outputs = [
        np.array([1]),
        np.array([0, 1, 0]),
        np.array([[0], [1]]),
    ]

    class FixedOutputPredictor:
        def __init__(self, output):
            self.output = output

        def predict(self, features):
            return self.output

    for invalid_output in invalid_outputs:
        artifact = dict(original_artifact)
        artifact["model"] = FixedOutputPredictor(invalid_output)

        monkeypatch.setattr(
            ml_service.joblib,
            "load",
            lambda path, saved_artifact=artifact: saved_artifact,
        )

        try:
            response = authenticated_client.post(
                f"/models/{model_id}/predict",
                json={"rows": [{"hours": 5}, {"hours": 6}]},
            )
        except Exception as exc:
            raise AssertionError(
                "Invalid prediction output must return a controlled HTTP response."
            ) from exc

        assert response.status_code == 500, response.text
        assert response.json()["detail"] == (
            "Prediction could not be generated."
        )


def test_regression_training_filters_infinite_targets(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    dataframe = pd.DataFrame({
        "experience": list(range(24)),
        "salary": [
            float("inf") if index == 2
            else float("-inf") if index == 7
            else 30000 + index * 2500
            for index in range(24)
        ],
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "salary", "task": "regression"},
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["training_rows"] + result["testing_rows"] == 22


def test_training_handles_infinite_numeric_features(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    dataframe = pd.DataFrame({
        "sensor": [
            float("inf") if index == 3
            else float("-inf") if index == 8
            else float(index)
            for index in range(24)
        ],
        "salary": [30000 + index * 2500 for index in range(24)],
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "salary", "task": "regression"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["task"] == "regression"


def test_prediction_handles_infinite_numeric_features(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    dataframe = pd.DataFrame({
        "hours": list(range(24)),
        "passed": [0, 1] * 12,
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert training.status_code == 200, training.text

    model_id = training.json()["model_id"]

    response = authenticated_client.post(
        f"/models/{model_id}/predict",
        content='{"rows":[{"hours":1e309},{"hours":-1e309}]}',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["count"] == 2


def test_classification_handles_missing_and_constant_features(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    dataframe = pd.DataFrame({
        "age": [
            float("nan") if index % 5 == 0 else 20 + index
            for index in range(24)
        ],
        "city": [
            None if index % 4 == 0
            else ["Hyderabad", "Delhi"][index % 2]
            for index in range(24)
        ],
        "constant_number": [7] * 24,
        "constant_category": ["fixed"] * 24,
        "empty_feature": [None] * 24,
        "purchased": ["yes", "no"] * 12,
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "purchased", "task": "classification"},
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["task"] == "classification"
    assert result["training_rows"] + result["testing_rows"] == 24


def test_regression_handles_missing_and_constant_features(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    dataframe = pd.DataFrame({
        "experience": [
            float("nan") if index % 6 == 0 else index
            for index in range(24)
        ],
        "department": [
            None if index % 5 == 0
            else ["AI", "Data"][index % 2]
            for index in range(24)
        ],
        "constant_number": [10] * 24,
        "constant_category": ["fixed"] * 24,
        "empty_feature": [None] * 24,
        "salary": [30000 + index * 2500 for index in range(24)],
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "salary", "task": "regression"},
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["task"] == "regression"
    assert result["training_rows"] + result["testing_rows"] == 24
def test_classification_returns_confusion_matrix(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    dataframe = pd.DataFrame({
        "age": list(range(24)),
        "purchased": ["yes", "no"] * 12,
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "purchased", "task": "classification"},
    )

    assert response.status_code == 200, response.text

    result = response.json()
    evaluation = result["evaluation"]
    matrix_data = evaluation["confusion_matrix"]

    assert matrix_data["labels"] == ["no", "yes"]

    matrix = matrix_data["matrix"]
    assert len(matrix) == 2
    assert all(len(row) == 2 for row in matrix)

    assert sum(sum(row) for row in matrix) == result["testing_rows"]

    class_counts = {
        item["label"]: item["count"]
        for item in evaluation["class_distribution"]
    }

    for index, label in enumerate(matrix_data["labels"]):
        assert sum(matrix[index]) == class_counts[label]

    per_class = evaluation["per_class_metrics"]
    assert [item["label"] for item in per_class] == matrix_data["labels"]
    assert len(per_class) == len(matrix_data["labels"])

    for index, item in enumerate(per_class):
        true_positives = matrix[index][index]
        actual_count = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)

        expected_recall = (
            true_positives / actual_count if actual_count else 0
        )
        expected_precision = (
            true_positives / predicted_count if predicted_count else 0
        )

        assert item["support"] == actual_count
        assert item["precision"] == round(expected_precision, 4)
        assert item["recall"] == round(expected_recall, 4)
        assert 0 <= item["f1_score"] <= 1
        assert 0 <= item["precision"] <= 1
        assert 0 <= item["recall"] <= 1


def test_model_list_requires_authentication(client):
    response = client.get("/models")

    assert response.status_code == 401


def test_model_list_is_empty_for_new_account(authenticated_client):
    response = authenticated_client.get("/models")

    assert response.status_code == 200
    assert response.json() == {"models": []}


def test_model_list_returns_safe_metadata(
    authenticated_client, tmp_path, monkeypatch
):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    dataframe = pd.DataFrame(
        {
            "feature": list(range(30)),
            "target": ["yes", "no"] * 15,
        }
    )
    dataset_id = upload_dataframe(authenticated_client, dataframe)

    training_response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "target", "task": "classification"},
    )
    assert training_response.status_code == 200, training_response.text

    response = authenticated_client.get("/models")
    assert response.status_code == 200

    models = response.json()["models"]
    assert len(models) == 1

    model = models[0]
    assert model["model_id"] == training_response.json()["model_id"]
    assert model["dataset_id"] == dataset_id
    assert model["dataset_filename"]
    assert model["task"] == "classification"
    assert model["target_column"] == "target"
    assert isinstance(model["metrics"], dict)

    assert "storage_key" not in model
    assert "path" not in model
    assert "artifact_path" not in model


def test_model_list_is_isolated_between_accounts(
    authenticated_client, other_authenticated_client, tmp_path, monkeypatch
):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    dataframe = pd.DataFrame(
        {
            "feature": list(range(30)),
            "target": ["yes", "no"] * 15,
        }
    )
    dataset_id = upload_dataframe(authenticated_client, dataframe)

    training_response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "target", "task": "classification"},
    )
    assert training_response.status_code == 200, training_response.text

    owner_response = authenticated_client.get("/models")
    other_response = other_authenticated_client.get("/models")

    assert owner_response.status_code == 200
    assert len(owner_response.json()["models"]) == 1

    assert other_response.status_code == 200
    assert other_response.json() == {"models": []}



def _create_comparable_models(client, monkeypatch, model_dir):
    monkeypatch.setattr(ml_service, "MODEL_DIR", model_dir)
    dataframe = pd.DataFrame(
        {
            "feature": list(range(40)),
            "target": ["yes", "no"] * 20,
            "other_target": ["no", "yes"] * 20,
        }
    )
    dataset_id = upload_dataframe(client, dataframe)

    first = client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "target", "task": "classification"},
    )
    second = client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "target", "task": "classification"},
    )
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    return dataset_id, first.json()["model_id"], second.json()["model_id"]


def test_model_comparison_requires_authentication(client):
    response = client.post(
        "/models/compare",
        json={"model_ids": ["00000000-0000-4000-8000-000000000001",
                            "00000000-0000-4000-8000-000000000002"]},
    )
    assert response.status_code == 401


def test_model_comparison_returns_metrics_for_compatible_models(
    authenticated_client, tmp_path, monkeypatch
):
    dataset_id, first_id, second_id = _create_comparable_models(
        authenticated_client, monkeypatch, tmp_path / "models"
    )

    response = authenticated_client.post(
        "/models/compare",
        json={"model_ids": [first_id, second_id]},
    )
    assert response.status_code == 200, response.text

    result = response.json()
    assert result["dataset_id"] == dataset_id
    assert result["target_column"] == "target"
    assert result["task"] == "classification"
    assert [model["model_id"] for model in result["models"]] == [
        first_id, second_id
    ]
    for model in result["models"]:
        assert set(model["metrics"]) == {"accuracy", "f1_weighted"}
        assert "storage_key" not in model
        assert "path" not in model


def test_model_comparison_rejects_duplicate_ids(
    authenticated_client, tmp_path, monkeypatch
):
    _, first_id, _ = _create_comparable_models(
        authenticated_client, monkeypatch, tmp_path / "models"
    )
    response = authenticated_client.post(
        "/models/compare",
        json={"model_ids": [first_id, first_id]},
    )
    assert response.status_code == 400


def test_model_comparison_rejects_different_targets(
    authenticated_client, tmp_path, monkeypatch
):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")
    dataframe = pd.DataFrame(
        {
            "feature": list(range(40)),
            "target": ["yes", "no"] * 20,
            "other_target": ["no", "yes"] * 20,
        }
    )
    dataset_id = upload_dataframe(authenticated_client, dataframe)

    first = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "target", "task": "classification"},
    )
    second = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "other_target", "task": "classification"},
    )
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text

    response = authenticated_client.post(
        "/models/compare",
        json={
            "model_ids": [
                first.json()["model_id"],
                second.json()["model_id"],
            ]
        },
    )
    assert response.status_code == 400
    assert "same dataset, target column and task" in response.json()["detail"]


def test_model_comparison_isolated_between_accounts(
    authenticated_client, other_authenticated_client, tmp_path, monkeypatch
):
    _, first_id, second_id = _create_comparable_models(
        authenticated_client, monkeypatch, tmp_path / "models"
    )

    response = other_authenticated_client.post(
        "/models/compare",
        json={"model_ids": [first_id, second_id]},
    )
    assert response.status_code == 400
    assert "unavailable" in response.json()["detail"]
def test_prediction_handles_missing_feature_values(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    dataframe = pd.DataFrame({
        "experience": [
            float("nan") if index % 6 == 0 else index
            for index in range(30)
        ],
        "department": [
            None if index % 5 == 0
            else ["AI", "Data"][index % 2]
            for index in range(30)
        ],
        "salary": [30000 + index * 1500 for index in range(30)],
    })

    dataset_id = _prepare_prediction_test(
        authenticated_client, monkeypatch, tmp_path, dataframe
    )

    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "salary", "task": "regression"},
    )
    assert training.status_code == 200, training.text

    model_id = training.json()["model_id"]

    response = authenticated_client.post(
        f"/models/{model_id}/predict",
        json={"rows": [{"experience": None, "department": None}]},
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["count"] == 1
    assert len(result["predictions"]) == 1
    assert result["predictions"][0] is not None



@pytest.mark.parametrize(
    ("task", "algorithm"),
    [
        ("classification", "random_forest"),
        ("classification", "decision_tree"),
        ("classification", "logistic_regression"),
        ("regression", "random_forest"),
        ("regression", "decision_tree"),
        ("regression", "linear_regression"),
    ],
)
def test_feature_importance_for_supported_algorithms(
    authenticated_client,
    tmp_path,
    monkeypatch,
    task,
    algorithm,
):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    ages = list(range(40))
    cities = ["Hyderabad", "Delhi"] * 20

    if task == "classification":
        dataframe = pd.DataFrame({
            "age": ages,
            "city": cities,
            "purchased": ["yes" if age >= 20 else "no" for age in ages],
        })
        target_column = "purchased"
    else:
        dataframe = pd.DataFrame({
            "age": ages,
            "city": cities,
            "salary": [
                30000 + age * 1500 + (5000 if city == "Hyderabad" else 0)
                for age, city in zip(ages, cities)
            ],
        })
        target_column = "salary"

    dataset_id = upload_dataframe(authenticated_client, dataframe)

    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={
            "target_column": target_column,
            "task": task,
            "algorithm": algorithm,
        },
    )

    assert response.status_code == 200
    result = response.json()
    importance = result["feature_importance"]

    assert isinstance(importance, list)
    assert 1 <= len(importance) <= 15

    percentages = []
    scores = []

    for item in importance:
        assert set(item) == {"feature", "importance", "percentage"}
        assert isinstance(item["feature"], str)
        assert item["feature"]
        assert item["importance"] >= 0
        assert item["percentage"] >= 0
        assert pd.notna(item["importance"])
        assert pd.notna(item["percentage"])
        scores.append(item["importance"])
        percentages.append(item["percentage"])

    assert scores == sorted(scores, reverse=True)
    assert any(item["feature"].startswith("numeric__age") for item in importance)
    assert any(item["feature"].startswith("categorical__city_") for item in importance)
    assert sum(percentages) <= 100.1

def _train_model_for_export(
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })
    dataset_id = _prepare_prediction_test(
        authenticated_client,
        monkeypatch,
        tmp_path,
        dataframe,
    )
    response = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert response.status_code == 200, response.text
    return response.json()["model_id"]


def test_saved_model_artifact_download(authenticated_client, monkeypatch, tmp_path):
    model_id = _train_model_for_export(
        authenticated_client, monkeypatch, tmp_path
    )
    artifact_files = list(ml_service.MODEL_DIR.glob("*.joblib"))
    assert len(artifact_files) == 1

    response = authenticated_client.get(f"/models/{model_id}/download")

    assert response.status_code == 200
    assert response.content == artifact_files[0].read_bytes()
    assert response.headers["content-disposition"].endswith(
        f'model-{model_id}.joblib"'
    )


def test_saved_model_metadata_export(authenticated_client, monkeypatch, tmp_path):
    model_id = _train_model_for_export(
        authenticated_client, monkeypatch, tmp_path
    )

    response = authenticated_client.get(f"/models/{model_id}/export")

    assert response.status_code == 200
    metadata = response.json()
    assert metadata["model_id"] == model_id
    assert metadata["task"] == "classification"
    assert metadata["target_column"] == "passed"
    assert metadata["artifact_format"] == "joblib"
    assert isinstance(metadata["metrics"], dict)
    assert response.headers["content-disposition"].endswith(
        f'model-{model_id}.json"'
    )


def test_metadata_export_works_when_model_artifact_is_missing(
    authenticated_client, monkeypatch, tmp_path
):
    model_id = _train_model_for_export(
        authenticated_client, monkeypatch, tmp_path
    )
    artifact_files = list(ml_service.MODEL_DIR.glob("*.joblib"))
    assert len(artifact_files) == 1
    artifact_files[0].unlink()

    metadata_response = authenticated_client.get(
        f"/models/{model_id}/export"
    )
    download_response = authenticated_client.get(
        f"/models/{model_id}/download"
    )

    assert metadata_response.status_code == 200
    assert metadata_response.json()["model_id"] == model_id
    assert download_response.status_code == 404


def test_another_account_cannot_download_or_export_model(
    authenticated_client,
    other_authenticated_client,
    monkeypatch,
    tmp_path,
):
    model_id = _train_model_for_export(
        authenticated_client, monkeypatch, tmp_path
    )

    download_response = other_authenticated_client.get(
        f"/models/{model_id}/download"
    )
    export_response = other_authenticated_client.get(
        f"/models/{model_id}/export"
    )

    assert download_response.status_code == 404
    assert export_response.status_code == 404


def test_model_download_rejects_invalid_id(authenticated_client):
    response = authenticated_client.get("/models/not-a-valid-uuid/download")
    assert response.status_code == 400

def _configure_model_package_key(monkeypatch):
    monkeypatch.setenv(
        "INSIGHT_AI_MODEL_SIGNING_KEY",
        "test-model-package-signing-key-32-bytes-minimum",
    )


def test_signed_model_package_round_trip(
    authenticated_client, monkeypatch, tmp_path
):
    _configure_model_package_key(monkeypatch)
    original_model_id = _train_model_for_export(
        authenticated_client, monkeypatch, tmp_path
    )

    export_response = authenticated_client.get(
        f"/models/{original_model_id}/package"
    )
    assert export_response.status_code == 200, export_response.text
    assert export_response.content
    assert export_response.headers["content-disposition"].endswith(
        f'model-{original_model_id}.insightmodel"'
    )

    import_response = authenticated_client.post(
        "/models/import",
        files={
            "file": (
                "restored.insightmodel",
                export_response.content,
                "application/octet-stream",
            )
        },
    )
    assert import_response.status_code == 200, import_response.text

    imported = import_response.json()
    assert imported["model_id"] != original_model_id
    assert imported["dataset_id"] is None
    assert imported["algorithm"] == "RandomForestClassifier"
    assert imported["task"] == "classification"
    assert imported["target_column"] == "passed"
    assert imported["dataset_filename"]
    assert imported["feature_columns"]

    models_response = authenticated_client.get("/models")
    assert models_response.status_code == 200
    model_ids = {
        item["model_id"] for item in models_response.json()["models"]
    }
    assert original_model_id in model_ids
    assert imported["model_id"] in model_ids


def test_model_package_import_rejects_joblib_upload(authenticated_client):
    response = authenticated_client.post(
        "/models/import",
        files={
            "file": (
                "model.joblib",
                b"not-a-valid-model",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400
    assert ".insightmodel" in response.json()["detail"]


def test_tampered_model_package_is_rejected_before_deserialization(
    authenticated_client, monkeypatch, tmp_path
):
    _configure_model_package_key(monkeypatch)
    model_id = _train_model_for_export(
        authenticated_client, monkeypatch, tmp_path
    )

    export_response = authenticated_client.get(
        f"/models/{model_id}/package"
    )
    assert export_response.status_code == 200, export_response.text

    source_entries = {}
    with zipfile.ZipFile(BytesIO(export_response.content), "r") as archive:
        for name in archive.namelist():
            source_entries[name] = archive.read(name)

    model_bytes = bytearray(source_entries["model.joblib"])
    assert model_bytes
    model_bytes[0] ^= 0x01
    source_entries["model.joblib"] = bytes(model_bytes)

    tampered_buffer = BytesIO()
    with zipfile.ZipFile(tampered_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in source_entries.items():
            archive.writestr(name, content)

    def fail_if_deserialized(*args, **kwargs):
        raise AssertionError("joblib.load must not run for a tampered package")

    monkeypatch.setattr(ml_service.joblib, "load", fail_if_deserialized)

    response = authenticated_client.post(
        "/models/import",
        files={
            "file": (
                "tampered.insightmodel",
                tampered_buffer.getvalue(),
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400
    assert "integrity" in response.json()["detail"].lower()


def test_another_account_can_import_package_without_access_to_original(
    authenticated_client,
    other_authenticated_client,
    monkeypatch,
    tmp_path,
):
    _configure_model_package_key(monkeypatch)
    original_model_id = _train_model_for_export(
        authenticated_client, monkeypatch, tmp_path
    )

    export_response = authenticated_client.get(
        f"/models/{original_model_id}/package"
    )
    assert export_response.status_code == 200, export_response.text

    import_response = other_authenticated_client.post(
        "/models/import",
        files={
            "file": (
                "shared-model.insightmodel",
                export_response.content,
                "application/octet-stream",
            )
        },
    )
    assert import_response.status_code == 200, import_response.text
    imported_model_id = import_response.json()["model_id"]

    other_models = other_authenticated_client.get("/models").json()["models"]
    assert imported_model_id in {
        item["model_id"] for item in other_models
    }
    assert original_model_id not in {
        item["model_id"] for item in other_models
    }

    original_access = other_authenticated_client.get(
        f"/models/{original_model_id}/package"
    )
    assert original_access.status_code == 404

    imported_access = authenticated_client.get(
        f"/models/{imported_model_id}/package"
    )
    assert imported_access.status_code == 404
