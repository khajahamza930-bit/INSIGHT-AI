import pandas as pd
import pytest


def upload_dataset(authenticated_client, content=b"age,city,active\n20,Delhi,true\n,Delhi,false\n30,,true\n20,Delhi,true\n"):
    response = authenticated_client.post(
        "/datasets/upload",
        files={"file": ("people.csv", content, "text/csv")},
    )
    assert response.status_code == 200
    return response.json()


def test_clean_preview_does_not_modify_original(authenticated_client):
    uploaded = upload_dataset(authenticated_client)

    response = authenticated_client.post(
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

    original = authenticated_client.get(
        f"/datasets/{uploaded['dataset_id']}/preview?limit=10"
    ).json()
    assert original["total_rows"] == 4
    assert original["rows"][1]["age"] is None


def test_cleaned_dataset_is_saved_separately_and_downloadable(authenticated_client):
    uploaded = upload_dataset(authenticated_client)

    response = authenticated_client.post(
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

    original = authenticated_client.get(
        f"/datasets/{uploaded['dataset_id']}/preview?limit=10"
    ).json()
    assert original["total_rows"] == 4

    download = authenticated_client.get(cleaned["download_url"])
    assert download.status_code == 200
    assert b"age,city,active" in download.content


def test_cleaning_supports_row_removal_and_type_conversion(authenticated_client):
    uploaded = upload_dataset(
        authenticated_client,
        b"age,active\n20,true\n,0\n30,false\n",
    )

    response = authenticated_client.post(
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


def test_cleaning_rejects_mean_for_categorical_column(authenticated_client):
    uploaded = upload_dataset(authenticated_client)

    response = authenticated_client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "missing_values": [
                {"column": "city", "strategy": "mean"},
            ],
        },
    )

    assert response.status_code == 400
    assert "numeric" in response.json()["detail"].lower()


def test_cleaning_rejects_invalid_column(authenticated_client):
    uploaded = upload_dataset(authenticated_client)

    response = authenticated_client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "type_conversions": [
                {"column": "unknown", "dtype": "float"},
            ],
        },
    )

    assert response.status_code == 400
    assert "does not exist" in response.json()["detail"]


def test_cleaning_rejects_operations_that_remove_every_row(authenticated_client):
    uploaded = upload_dataset(
        authenticated_client,
        b"age,city\n,\n,\n",
    )

    response = authenticated_client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "missing_values": [
                {"column": "age", "strategy": "drop_rows"},
            ],
        },
    )

    assert response.status_code == 400
    assert "no rows" in response.json()["detail"].lower()


def test_download_rejects_invalid_dataset_id(authenticated_client):
    response = authenticated_client.get("/datasets/not-a-uuid/download")
    assert response.status_code == 400


def test_cleaning_rejects_invalid_type_conversion(authenticated_client):
    uploaded = upload_dataset(authenticated_client)

    response = authenticated_client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "type_conversions": [
                {"column": "city", "dtype": "integer"},
            ],
        },
    )

    assert response.status_code == 400
    assert "could not convert" in response.json()["detail"].lower()



def test_cleaning_caps_numeric_outliers(authenticated_client):
    uploaded = upload_dataset(
        authenticated_client,
        b"score,group\n10,A\n11,A\n12,B\n13,B\n14,A\n1000,B\n",
    )

    response = authenticated_client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={"outlier_operations": [{"column": "score", "strategy": "cap"}]},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["before"]["outlier_values"] == 1
    assert result["after"]["outlier_values"] == 0
    assert result["preview"]["rows"][-1]["score"] < 1000


def test_cleaning_can_remove_outlier_rows(authenticated_client):
    uploaded = upload_dataset(
        authenticated_client,
        b"score,group\n10,A\n11,A\n12,B\n13,B\n14,A\n1000,B\n",
    )

    response = authenticated_client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "outlier_operations": [
                {"column": "score", "strategy": "remove_rows"}
            ]
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["before"]["rows"] == 6
    assert result["after"]["rows"] == 5


def test_cleaning_can_drop_selected_columns(authenticated_client):
    uploaded = upload_dataset(authenticated_client)

    response = authenticated_client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={"drop_columns": ["active"]},
    )

    assert response.status_code == 200
    assert "active" not in response.json()["preview"]["columns"]
    assert response.json()["after"]["columns"] == 2


def test_cleaning_rejects_removing_all_columns(authenticated_client):
    uploaded = upload_dataset(authenticated_client)

    response = authenticated_client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={"drop_columns": ["age", "city", "active"]},
    )

    assert response.status_code == 400
    assert "at least one column" in response.json()["detail"].lower()


def test_cleaning_rejects_outlier_handling_for_categorical_column(authenticated_client):
    uploaded = upload_dataset(authenticated_client)

    response = authenticated_client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "outlier_operations": [
                {"column": "city", "strategy": "cap"}
            ]
        },
    )

    assert response.status_code == 400
    assert "numeric" in response.json()["detail"].lower()


def test_cleaning_suggestions_recommend_column_strategies(authenticated_client):
    uploaded = upload_dataset(
        authenticated_client,
        b"age,city,empty\n10,A,\n20,A,\n30,,\n40,B,\n",
    )

    response = authenticated_client.get(
        f"/datasets/{uploaded['dataset_id']}/clean/suggestions"
    )

    assert response.status_code == 200
    suggestions = {
        item["column"]: item
        for item in response.json()["suggestions"]
    }
    assert suggestions["age"]["suggested_missing_strategy"] == "none"
    assert suggestions["city"]["suggested_missing_strategy"] == "mode"
    assert suggestions["empty"]["suggested_missing_strategy"] == "drop_column"


def test_outlier_row_removal_cannot_remove_every_row(authenticated_client):
    uploaded = upload_dataset(
        authenticated_client,
        b"score\n1\n1\n1\n1\n1\n1\n",
    )

    response = authenticated_client.post(
        f"/datasets/{uploaded['dataset_id']}/clean/preview",
        json={
            "outlier_operations": [
                {"column": "score", "strategy": "remove_rows"}
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["after"]["rows"] == 6
