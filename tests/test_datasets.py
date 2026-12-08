from io import BytesIO

import pandas as pd

from backend.app.services.dataset_service import MAX_UPLOAD_BYTES


def upload_csv(client, content=None, filename="students.csv"):
    if content is None:
        content = b"name,age,score\nAsha,21,90\nRahul,,80\nAsha,21,90\n"

    return client.post(
        "/datasets/upload",
        files={"file": (filename, content, "text/csv")},
    )


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_csv_upload_and_summary(client):
    response = upload_csv(client)

    assert response.status_code == 200

    dataset_id = response.json()["dataset_id"]

    summary = client.get(f"/datasets/{dataset_id}/summary")

    assert summary.status_code == 200
    assert summary.json()["rows"] == 3
    assert summary.json()["columns"] == 3
    assert summary.json()["total_missing_values"] == 1
    assert summary.json()["duplicate_rows"] == 1
    assert "age" in summary.json()["numeric_columns"]


def test_preview_returns_json_array(client):
    upload = upload_csv(client)
    dataset_id = upload.json()["dataset_id"]

    response = client.get(f"/datasets/{dataset_id}/preview?limit=2")

    assert response.status_code == 200
    assert isinstance(response.json()["rows"], list)
    assert len(response.json()["rows"]) == 2
    assert response.json()["rows"][0]["name"] == "Asha"


def test_excel_upload_and_preview(client):
    buffer = BytesIO()

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({
            "product": ["Laptop", "Phone"],
            "price": [50000, 20000],
        }).to_excel(writer, index=False)

    response = client.post(
        "/datasets/upload",
        files={"file": ("products.xlsx", buffer.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )

    assert response.status_code == 200

    dataset_id = response.json()["dataset_id"]
    preview = client.get(f"/datasets/{dataset_id}/preview")

    assert preview.status_code == 200
    assert isinstance(preview.json()["rows"], list)
    assert preview.json()["preview_count"] == 2


def test_unsupported_file_rejected(client):
    response = client.post(
        "/datasets/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400


def test_empty_file_rejected(client):
    response = upload_csv(client, b"", "empty.csv")

    assert response.status_code == 400


def test_invalid_csv_rejected(client):
    response = upload_csv(client, b'"unfinished quote', "broken.csv")

    assert response.status_code == 400


def test_upload_size_limit(client):
    response = upload_csv(
        client,
        b"x" * (MAX_UPLOAD_BYTES + 1),
        "large.csv",
    )

    assert response.status_code == 400


def test_invalid_dataset_id_rejected(client):
    response = client.get("/datasets/not-a-uuid/summary")

    assert response.status_code == 400


def test_missing_dataset_returns_404(client):
    response = client.get(
        "/datasets/00000000-0000-0000-0000-000000000000/summary"
    )

    assert response.status_code == 404


def test_preview_limit_validation(client):
    upload = upload_csv(client)
    dataset_id = upload.json()["dataset_id"]

    response = client.get(
        f"/datasets/{dataset_id}/preview?limit=101"
    )

    assert response.status_code == 422
