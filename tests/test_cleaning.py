import pandas as pd
import pytest


def upload_dataset(client, content=b"age,city,active\n20,Delhi,true\n,Delhi,false\n30,,true\n20,Delhi,true\n"):
    response = client.post(
        "/datasets/upload",
        files={"file": ("people.csv", content, "text/csv")},
    )
    assert response.status_code == 200
    return response.json()


def test_clean_preview_does_not_modify_original(client):
    uploaded = upload_dataset(client)

    response = client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "missing_values": [
                {"column": "age", "strategy": "median"},
                {"column": "city", "strategy": "mode"},
            ],
            "drop_duplicates": True,
            "type_conversions": [],
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["before"]["rows"] == 4
    assert result["after"]["rows"] == 3
    assert result["after"]["missing_values"] == 0

    original = client.get(
        f"/datasets/{uploaded['dataset_id']}/preview?limit=10"
    ).json()
    assert original["total_rows"] == 4
    assert original["rows"][1]["age"] is None


def test_cleaned_dataset_is_saved_separately_and_downloadable(client):
    uploaded = upload_dataset(client)

    response = client.post(
        f"/datasets/{uploaded['dataset_id']}/clean",
        json={
            "missing_values": [
                {"column": "age", "strategy": "mean"},
                {"column": "city", "strategy": "constant", "value": "Unknown"},
            ],
            "drop_duplicates": True,
            "type_conversions": [],
        },
    )

    assert response.status_code == 200
    cleaned = response.json()
    assert cleaned["dataset_id"] != uploaded["dataset_id"]
    assert cleaned["rows"] == 3
    assert cleaned["download_url"].endswith("/download")

    original = client.get(
        f"/datasets/{uploaded['dataset_id']}/preview?limit=10"
    ).json()
    assert original["total_rows"] == 4

    download = client.get(cleaned["download_url"])
    assert download.status_code == 200
    assert b"age,city,active" in download.content


def test_cleaning_supports_row_removal_and_type_conversion(client):
    uploaded = upload_dataset(
        client,
        b"age,active\n20,true\n,0\n30,false\n",
    )

    response = client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "missing_values": [
                {"column": "age", "strategy": "drop_rows"},
            ],
            "drop_duplicates": False,
            "type_conversions": [
                {"column": "age", "dtype": "integer"},
                {"column": "active", "dtype": "boolean"},
            ],
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["after"]["rows"] == 2
    assert result["preview"]["rows"][0]["age"] == 20
    assert result["preview"]["rows"][0]["active"] is True


def test_cleaning_rejects_mean_for_categorical_column(client):
    uploaded = upload_dataset(client)

    response = client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "missing_values": [
                {"column": "city", "strategy": "mean"},
            ],
        },
    )

    assert response.status_code == 400
    assert "numeric" in response.json()["detail"].lower()


def test_cleaning_rejects_invalid_column(client):
    uploaded = upload_dataset(client)

    response = client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "type_conversions": [
                {"column": "unknown", "dtype": "float"},
            ],
        },
    )

    assert response.status_code == 400
    assert "does not exist" in response.json()["detail"]


def test_cleaning_rejects_operations_that_remove_every_row(client):
    uploaded = upload_dataset(
        client,
        b"age,city\n,\n,\n",
    )

    response = client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "missing_values": [
                {"column": "age", "strategy": "drop_rows"},
            ],
        },
    )

    assert response.status_code == 400
    assert "no rows" in response.json()["detail"].lower()


def test_download_rejects_invalid_dataset_id(client):
    response = client.get("/datasets/not-a-uuid/download")
    assert response.status_code == 400


def test_cleaning_rejects_invalid_type_conversion(client):
    uploaded = upload_dataset(client)

    response = client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "type_conversions": [
                {"column": "city", "dtype": "integer"},
            ],
        },
    )

    assert response.status_code == 400
    assert "could not convert" in response.json()["detail"].lower()
