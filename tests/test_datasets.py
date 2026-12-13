from io import BytesIO
import zipfile

import pandas as pd
import pytest

from backend.app import database
from backend.app.services import dataset_service
from backend.app.services.auth_service import create_user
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


def test_health_endpoint_includes_security_headers(client):
    response = client.get("/health")

    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == (
        "strict-origin-when-cross-origin"
    )


def test_untrusted_host_is_rejected(client):
    response = client.get(
        "/health",
        headers={"Host": "untrusted.example"},
    )

    assert response.status_code == 400


def test_csv_upload_and_summary(authenticated_client):
    response = upload_csv(authenticated_client)

    assert response.status_code == 200

    dataset_id = response.json()["dataset_id"]

    summary = authenticated_client.get(f"/datasets/{dataset_id}/summary")

    assert summary.status_code == 200
    assert summary.json()["rows"] == 3
    assert summary.json()["columns"] == 3
    assert summary.json()["total_missing_values"] == 1
    assert summary.json()["duplicate_rows"] == 1
    assert "age" in summary.json()["numeric_columns"]


def test_preview_returns_json_array(authenticated_client):
    upload = upload_csv(authenticated_client)
    dataset_id = upload.json()["dataset_id"]

    response = authenticated_client.get(f"/datasets/{dataset_id}/preview?limit=2")

    assert response.status_code == 200
    assert isinstance(response.json()["rows"], list)
    assert len(response.json()["rows"]) == 2
    assert response.json()["rows"][0]["name"] == "Asha"


def test_preview_supports_offset_pagination(authenticated_client):
    rows = ["name,score"] + [
        f"Student{i},{i * 10}" for i in range(1, 46)
    ]
    upload = upload_csv(authenticated_client, "\n".join(rows).encode("utf-8"))
    dataset_id = upload.json()["dataset_id"]

    first_page = authenticated_client.get(
        f"/datasets/{dataset_id}/preview?limit=20&offset=0"
    )
    second_page = authenticated_client.get(
        f"/datasets/{dataset_id}/preview?limit=20&offset=20"
    )
    final_page = authenticated_client.get(
        f"/datasets/{dataset_id}/preview?limit=20&offset=40"
    )

    assert first_page.status_code == 200
    assert first_page.json()["total_rows"] == 45
    assert first_page.json()["offset"] == 0
    assert first_page.json()["preview_count"] == 20
    assert first_page.json()["rows"][0]["name"] == "Student1"

    assert second_page.status_code == 200
    assert second_page.json()["offset"] == 20
    assert second_page.json()["preview_count"] == 20
    assert second_page.json()["rows"][0]["name"] == "Student21"

    assert final_page.status_code == 200
    assert final_page.json()["preview_count"] == 5
    assert final_page.json()["rows"][0]["name"] == "Student41"
    assert final_page.json()["rows"][-1]["name"] == "Student45"


def test_preview_offset_beyond_dataset_returns_empty_page(authenticated_client):
    upload = upload_csv(authenticated_client)
    dataset_id = upload.json()["dataset_id"]

    response = authenticated_client.get(
        f"/datasets/{dataset_id}/preview?limit=20&offset=100"
    )

    assert response.status_code == 200
    assert response.json()["rows"] == []
    assert response.json()["preview_count"] == 0
    assert response.json()["total_rows"] == 3


def test_preview_negative_offset_is_rejected(authenticated_client):
    upload = upload_csv(authenticated_client)
    dataset_id = upload.json()["dataset_id"]

    response = authenticated_client.get(
        f"/datasets/{dataset_id}/preview?offset=-1"
    )

    assert response.status_code == 422


def test_excel_upload_and_preview(authenticated_client):
    buffer = BytesIO()

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({
            "product": ["Laptop", "Phone"],
            "price": [50000, 20000],
        }).to_excel(writer, index=False)

    response = authenticated_client.post(
        "/datasets/upload",
        files={"file": ("products.xlsx", buffer.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )

    assert response.status_code == 200

    dataset_id = response.json()["dataset_id"]
    preview = authenticated_client.get(f"/datasets/{dataset_id}/preview")

    assert preview.status_code == 200
    assert isinstance(preview.json()["rows"], list)
    assert preview.json()["preview_count"] == 2


def test_xlsx_uncompressed_size_limit(monkeypatch):
    buffer = BytesIO()

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        with archive.open("xl/large.xml", "w") as entry:
            chunk = b"0" * (1024 * 1024)
            for _ in range(201):
                entry.write(chunk)

    monkeypatch.setattr(
        dataset_service.pd,
        "read_excel",
        lambda *args, **kwargs: pd.DataFrame({"value": [1]}),
    )

    with pytest.raises(ValueError, match="uncompressed size"):
        dataset_service._read_dataframe(buffer.getvalue(), ".xlsx")


def test_xlsx_archive_entry_limit(monkeypatch):
    buffer = BytesIO()

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for index in range(10001):
            archive.writestr(f"xl/entry-{index}.xml", b"")

    monkeypatch.setattr(
        dataset_service.pd,
        "read_excel",
        lambda *args, **kwargs: pd.DataFrame({"value": [1]}),
    )

    with pytest.raises(ValueError, match="too many entries"):
        dataset_service._read_dataframe(buffer.getvalue(), ".xlsx")


def test_unsupported_file_rejected(authenticated_client):
    response = authenticated_client.post(
        "/datasets/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400


def test_empty_file_rejected(authenticated_client):
    response = upload_csv(authenticated_client, b"", "empty.csv")

    assert response.status_code == 400


def test_invalid_csv_rejected(authenticated_client):
    response = upload_csv(authenticated_client, b'"unfinished quote', "broken.csv")

    assert response.status_code == 400


def test_upload_size_limit(authenticated_client):
    response = upload_csv(
        authenticated_client,
        b"x" * (MAX_UPLOAD_BYTES + 1),
        "large.csv",
    )

    assert response.status_code == 400


def test_invalid_dataset_id_rejected(authenticated_client):
    response = authenticated_client.get("/datasets/not-a-uuid/summary")

    assert response.status_code == 400


def test_missing_dataset_returns_404(authenticated_client):
    response = authenticated_client.get(
        "/datasets/00000000-0000-0000-0000-000000000000/summary"
    )

    assert response.status_code == 404


def test_preview_limit_validation(authenticated_client):
    upload = upload_csv(authenticated_client)
    dataset_id = upload.json()["dataset_id"]

    response = authenticated_client.get(
        f"/datasets/{dataset_id}/preview?limit=101"
    )

    assert response.status_code == 422


def test_cp1252_csv_upload_and_preview(authenticated_client):
    content = "name,city\nAndré,Café\n".encode("cp1252")
    response = upload_csv(authenticated_client, content, "international.csv")

    assert response.status_code == 200

    dataset_id = response.json()["dataset_id"]
    preview = authenticated_client.get(f"/datasets/{dataset_id}/preview")

    assert preview.status_code == 200
    assert preview.json()["rows"][0]["name"] == "André"
    assert preview.json()["rows"][0]["city"] == "Café"


def test_header_only_csv_rejected(authenticated_client):
    response = upload_csv(authenticated_client, b"name,age\n", "headers-only.csv")

    assert response.status_code == 400


def test_blank_csv_rejected(authenticated_client):
    response = upload_csv(authenticated_client, b"\n\n", "blank.csv")

    assert response.status_code == 400


def test_corrupted_excel_rejected(authenticated_client):
    response = authenticated_client.post(
        "/datasets/upload",
        files={
            "file": (
                "corrupted.xlsx",
                b"this is not a valid Excel workbook",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )

    assert response.status_code == 400


def test_failed_upload_write_removes_partial_file(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_service, "UPLOAD_DIR", tmp_path)

    original_write_bytes = dataset_service.Path.write_bytes

    def write_partial_then_fail(path, content):
        original_write_bytes(path, content)
        raise OSError("Simulated disk write failure")

    monkeypatch.setattr(
        dataset_service.Path,
        "write_bytes",
        write_partial_then_fail,
    )

    database.initialize_database()
    content = b"name,age\nAsha,21\n"
    owner = create_user(
        "dataset.service.test@example.com",
        "Strong-Service-Password-2026",
    )

    with pytest.raises(OSError, match="Simulated disk write failure"):
        dataset_service.save_dataset(
            "students.csv",
            content,
            owner_id=owner["id"],
        )

    remaining_files = [
        item for item in tmp_path.iterdir()
        if item.name != "insight-test.db"
    ]
    assert remaining_files == []


def test_dataset_library_lists_owned_uploads(authenticated_client):
    first = upload_csv(authenticated_client, filename="first.csv")
    second = upload_csv(
        authenticated_client,
        b"product,price\nLaptop,50000\nPhone,20000\n",
        filename="second.csv",
    )

    assert first.status_code == 200
    assert second.status_code == 200

    response = authenticated_client.get("/datasets")

    assert response.status_code == 200
    result = response.json()
    assert "datasets" in result
    assert len(result["datasets"]) == 2

    listed = {item["filename"]: item for item in result["datasets"]}
    assert set(listed) == {"first.csv", "second.csv"}

    first_item = listed["first.csv"]
    assert first_item["dataset_id"] == first.json()["dataset_id"]
    assert first_item["rows"] == 3
    assert first_item["columns"] == 3
    assert first_item["file_type"] == "csv"
    assert first_item["size_bytes"] > 0
    assert first_item["created_at"]


def test_dataset_library_requires_authentication(client):
    response = client.get("/datasets")

    assert response.status_code == 401

def test_account_cannot_access_another_users_dataset(
    authenticated_client,
    other_authenticated_client,
):
    upload = upload_csv(authenticated_client)
    assert upload.status_code == 200, upload.text
    dataset_id = upload.json()["dataset_id"]

    other_datasets = other_authenticated_client.get("/datasets")
    assert other_datasets.status_code == 200
    assert dataset_id not in other_datasets.text

    dataset_url = f"/datasets/{dataset_id}"

    protected_requests = [
        other_authenticated_client.get(f"{dataset_url}/preview"),
        other_authenticated_client.get(f"{dataset_url}/distribution?column=score"),
        other_authenticated_client.get(f"{dataset_url}/summary"),
        other_authenticated_client.get(f"{dataset_url}/eda"),
        other_authenticated_client.get(f"{dataset_url}/clean/suggestions"),
        other_authenticated_client.post(
            f"{dataset_url}/clean/preview",
            json={
                "missing_values": [],
                "drop_duplicates": False,
                "type_conversions": [],
            },
        ),
        other_authenticated_client.post(
            f"{dataset_url}/clean",
            json={
                "missing_values": [],
                "drop_duplicates": False,
                "type_conversions": [],
            },
        ),
        other_authenticated_client.get(f"{dataset_url}/download"),
        other_authenticated_client.post(
            f"{dataset_url}/train",
            json={"target_column": "score", "task": "regression"},
        ),
    ]

    assert [response.status_code for response in protected_requests] == [
        404
    ] * len(protected_requests)
