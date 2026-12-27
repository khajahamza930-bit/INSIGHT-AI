from contextlib import contextmanager
from io import BytesIO

import pandas as pd
import pytest

from backend.app import database
from backend.app.services import dataset_service, ml_service, storage_service
from backend.app.services.auth_service import create_user


@pytest.fixture
def r2_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("INSIGHT_AI_STORAGE_BACKEND", "r2")
    monkeypatch.setenv("CLOUDFLARE_R2_ACCOUNT_ID", "test-account")
    monkeypatch.setenv("CLOUDFLARE_R2_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("CLOUDFLARE_R2_SECRET_ACCESS_KEY", "test-secret-key")
    monkeypatch.setenv("CLOUDFLARE_R2_BUCKET", "test-bucket")
    monkeypatch.setattr(dataset_service, "UPLOAD_DIR", tmp_path)

    objects = {}
    calls = {"put": [], "delete": []}

    def put_object(key, content, content_type=None):
        objects[key] = content
        calls["put"].append((key, content_type))

    def get_object(key):
        if key not in objects:
            raise FileNotFoundError(key)
        return objects[key]

    def object_exists(key):
        return key in objects

    def delete_object(key):
        calls["delete"].append(key)
        objects.pop(key, None)

    monkeypatch.setattr(storage_service, "put_object", put_object)
    monkeypatch.setattr(storage_service, "get_object", get_object)
    monkeypatch.setattr(storage_service, "object_exists", object_exists)
    monkeypatch.setattr(storage_service, "delete_object", delete_object)

    return objects, calls


def test_r2_dataset_upload_list_load_download_and_owner_isolation(
    r2_environment,
):
    objects, calls = r2_environment
    database.initialize_database()

    owner = create_user(
        "r2.owner.test@example.com",
        "Strong-R2-Owner-Password-2026",
    )
    other_owner = create_user(
        "r2.other.test@example.com",
        "Strong-R2-Other-Password-2026",
    )

    content = b"name,age\nAsha,21\nRahul,22\n"
    saved = dataset_service.save_dataset(
        "students.csv",
        content,
        owner_id=owner["id"],
    )

    dataset_id = saved["dataset_id"]
    expected_key = f"datasets/{owner['id']}/{dataset_id}.csv"

    assert expected_key in objects
    assert objects[expected_key] == content
    assert calls["put"] == [(expected_key, "text/csv")]
    remaining_files = [
        item.name
        for item in dataset_service.UPLOAD_DIR.iterdir()
        if item.name != database.DATABASE_PATH.name
    ]
    assert remaining_files == []

    listed = dataset_service.list_datasets(owner["id"])
    assert [item["dataset_id"] for item in listed] == [dataset_id]

    assert dataset_service.list_datasets(other_owner["id"]) == []

    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        dataset_service.get_dataset_record(dataset_id, other_owner["id"])

    loaded = dataset_service.load_dataset(dataset_id, owner["id"])
    assert loaded.to_dict(orient="records") == [
        {"name": "Asha", "age": 21},
        {"name": "Rahul", "age": 22},
    ]

    download = dataset_service.get_dataset_download(dataset_id, owner["id"])
    assert download["content"] == content
    assert download["filename"] == f"dataset_{dataset_id}.csv"
    assert download["media_type"] == "text/csv"


def test_r2_object_is_deleted_when_database_insert_fails(
    r2_environment,
    monkeypatch,
):
    objects, calls = r2_environment
    database.initialize_database()

    owner = create_user(
        "r2.rollback.test@example.com",
        "Strong-R2-Rollback-Password-2026",
    )

    @contextmanager
    def failing_database_connection():
        class FailingConnection:
            def execute(self, *args, **kwargs):
                raise RuntimeError("Simulated database insert failure")

        yield FailingConnection()

    monkeypatch.setattr(
        dataset_service,
        "database_connection",
        failing_database_connection,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated database insert failure",
    ):
        dataset_service.save_dataset(
            "rollback.csv",
            b"name,age\nAsha,21\n",
            owner_id=owner["id"],
        )

    assert len(calls["put"]) == 1
    uploaded_key = calls["put"][0][0]
    assert uploaded_key not in objects
    assert calls["delete"] == [uploaded_key]

def test_r2_model_training_prediction_download_and_signed_package_round_trip(
    r2_environment,
    authenticated_client,
    monkeypatch,
    tmp_path,
):
    objects, calls = r2_environment

    monkeypatch.setattr(ml_service, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setenv(
        "INSIGHT_AI_MODEL_SIGNING_KEY",
        "test-model-package-signing-key-32-bytes-minimum",
    )

    dataframe = pd.DataFrame({
        "hours": list(range(30)),
        "passed": [0, 1] * 15,
    })

    buffer = BytesIO()
    dataframe.to_csv(buffer, index=False)

    upload = authenticated_client.post(
        "/datasets/upload",
        files={
            "file": (
                "r2-model-training.csv",
                buffer.getvalue(),
                "text/csv",
            )
        },
    )
    assert upload.status_code == 200, upload.text
    dataset_id = upload.json()["dataset_id"]

    training = authenticated_client.post(
        f"/datasets/{dataset_id}/train",
        json={"target_column": "passed", "task": "classification"},
    )
    assert training.status_code == 200, training.text
    model_id = training.json()["model_id"]

    with ml_service.database_connection() as connection:
        record = connection.execute(
            "SELECT owner_id, storage_key FROM models WHERE id = ?",
            (model_id,),
        ).fetchone()

    assert record is not None
    expected_key = f"models/{record['owner_id']}/{model_id}.joblib"

    assert record["storage_key"] == expected_key
    assert expected_key in objects
    assert objects[expected_key]
    assert (expected_key, "application/octet-stream") in calls["put"]

    assert not (
        ml_service.MODEL_DIR.exists()
        and list(ml_service.MODEL_DIR.glob("*.joblib"))
    )

    prediction = authenticated_client.post(
        f"/models/{model_id}/predict",
        json={"rows": [{"hours": 3}, {"hours": 12}]},
    )
    assert prediction.status_code == 200, prediction.text
    assert prediction.json()["count"] == 2

    download = authenticated_client.get(
        f"/models/{model_id}/download"
    )
    assert download.status_code == 200, download.text
    assert download.content == objects[expected_key]
    assert download.headers["content-disposition"].endswith(
        f'model-{model_id}.joblib"'
    )

    package = authenticated_client.get(
        f"/models/{model_id}/package"
    )
    assert package.status_code == 200, package.text
    assert package.content

    imported_response = authenticated_client.post(
        "/models/import",
        files={
            "file": (
                "restored.insightmodel",
                package.content,
                "application/octet-stream",
            )
        },
    )
    assert imported_response.status_code == 200, imported_response.text

    imported_id = imported_response.json()["model_id"]
    assert imported_id != model_id

    with ml_service.database_connection() as connection:
        imported_record = connection.execute(
            "SELECT owner_id, storage_key FROM models WHERE id = ?",
            (imported_id,),
        ).fetchone()

    assert imported_record is not None

    imported_key = (
        f"models/{imported_record['owner_id']}/{imported_id}.joblib"
    )

    assert imported_record["storage_key"] == imported_key
    assert imported_key in objects
    assert objects[imported_key]

    imported_prediction = authenticated_client.post(
        f"/models/{imported_id}/predict",
        json={"rows": [{"hours": 5}, {"hours": 18}]},
    )
    assert imported_prediction.status_code == 200, imported_prediction.text
    assert imported_prediction.json()["count"] == 2
