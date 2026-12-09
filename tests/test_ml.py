from io import BytesIO

import pandas as pd

from backend.app.services import ml_service


def upload_dataframe(client, dataframe):
    buffer = BytesIO()
    dataframe.to_csv(buffer, index=False)

    response = client.post(
        "/datasets/upload",
        files={"file": ("training.csv", buffer.getvalue(), "text/csv")},
    )

    assert response.status_code == 200
    return response.json()["dataset_id"]


def test_classification_training(client, tmp_path, monkeypatch):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    dataframe = pd.DataFrame({
        "age": list(range(20)),
        "city": ["Hyderabad", "Delhi"] * 10,
        "purchased": ["yes", "no"] * 10,
    })

    dataset_id = upload_dataframe(client, dataframe)

    response = client.post(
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


def test_regression_training(client, tmp_path, monkeypatch):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    dataframe = pd.DataFrame({
        "experience": list(range(20)),
        "department": ["AI", "Data"] * 10,
        "salary": [30000 + value * 2500 for value in range(20)],
    })

    dataset_id = upload_dataframe(client, dataframe)

    response = client.post(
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


def test_auto_detects_classification(client, tmp_path, monkeypatch):
    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")

    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })

    dataset_id = upload_dataframe(client, dataframe)

    response = client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "auto"},
    )

    assert response.status_code == 200
    assert response.json()["task"] == "classification"


def test_training_rejects_unknown_target(client):
    dataframe = pd.DataFrame({
        "hours": list(range(10)),
        "passed": [0, 1] * 5,
    })

    dataset_id = upload_dataframe(client, dataframe)

    response = client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "unknown", "task": "auto"},
    )

    assert response.status_code == 400


def test_training_rejects_invalid_task(client):
    dataframe = pd.DataFrame({
        "hours": list(range(10)),
        "passed": [0, 1] * 5,
    })

    dataset_id = upload_dataframe(client, dataframe)

    response = client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "clustering"},
    )

    assert response.status_code == 422

def _prepare_prediction_test(monkeypatch, tmp_path, dataframe):
    from io import BytesIO
    from fastapi.testclient import TestClient

    from backend.app.main import app
    from backend.app.services import dataset_service, ml_service

    dataset_service.UPLOAD_DIR = tmp_path / "uploads"
    ml_service.MODEL_DIR = tmp_path / "models"

    buffer = BytesIO()
    dataframe.to_csv(buffer, index=False)

    client = TestClient(app)
    upload = client.post(
        "/datasets/upload",
        files={
            "file": (
                "prediction-training.csv",
                buffer.getvalue(),
                "text/csv",
            )
        },
    )

    assert upload.status_code == 200, upload.text
    return client, upload.json()["dataset_id"]


def test_saved_classifier_returns_predictions(monkeypatch, tmp_path):
    import pandas as pd

    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })
    client, dataset_id = _prepare_prediction_test(
        monkeypatch, tmp_path, dataframe
    )

    with client:
        training = client.post(
            f"/datasets/{dataset_id}/train",
            json={"target_column": "passed", "task": "classification"},
        )
        assert training.status_code == 200, training.text
        model_id = training.json()["model_id"]

        response = client.post(
            f"/models/{model_id}/predict",
            json={"rows": [{"hours": 3}, {"hours": 12}]},
        )

        assert response.status_code == 200, response.text
        result = response.json()
        assert result["model_id"] == model_id
        assert result["task"] == "classification"
        assert result["count"] == 2
        assert len(result["predictions"]) == 2


def test_prediction_rejects_missing_features(monkeypatch, tmp_path):
    import pandas as pd

    dataframe = pd.DataFrame({
        "hours": list(range(20)),
        "passed": [0, 1] * 10,
    })
    client, dataset_id = _prepare_prediction_test(
        monkeypatch, tmp_path, dataframe
    )

    with client:
        training = client.post(
            f"/datasets/{dataset_id}/train",
            json={"target_column": "passed", "task": "classification"},
        )
        assert training.status_code == 200, training.text
        model_id = training.json()["model_id"]

        response = client.post(
            f"/models/{model_id}/predict",
            json={"rows": [{"other_column": 5}]},
        )

        assert response.status_code == 400
        assert "Missing required feature columns" in response.json()["detail"]

