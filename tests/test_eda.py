def upload_eda_csv(client, content):
    return client.post(
        "/datasets/upload",
        files={"file": ("eda.csv", content, "text/csv")},
    )


def test_eda_report_returns_overview_and_column_statistics(client):
    upload = upload_eda_csv(
        client,
        b"name,age,score\nAsha,21,90\nRahul,,80\nAsha,21,90\n",
    )
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = client.get(f"/datasets/{dataset_id}/eda")

    assert response.status_code == 200
    report = response.json()

    assert report["overview"]["rows"] == 3
    assert report["overview"]["columns"] == 3
    assert report["overview"]["total_missing_values"] == 1
    assert report["overview"]["duplicate_rows"] == 1

    columns = {item["name"]: item for item in report["columns"]}
    assert columns["age"]["missing_count"] == 1
    assert abs(columns["score"]["numeric"]["mean"] - 86.6666666667) < 1e-8
    assert columns["name"]["categorical"]["top_values"][0]["value"] == "Asha"


def test_eda_detects_outliers_and_strong_correlations(client):
    upload = upload_eda_csv(
        client,
        b"x,y\n1,2\n2,4\n3,6\n4,8\n100,200\n",
    )
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = client.get(f"/datasets/{dataset_id}/eda")

    assert response.status_code == 200
    report = response.json()

    columns = {item["name"]: item for item in report["columns"]}
    assert columns["x"]["numeric"]["outlier_count"] == 1
    assert report["overview"]["total_outliers"] == 2
    assert any(
        item["column_a"] == "x"
        and item["column_b"] == "y"
        and item["correlation"] == 1.0
        for item in report["correlations"]
    )


def test_eda_handles_constant_numeric_columns(client):
    upload = upload_eda_csv(
        client,
        b"category,value\na,5\nb,5\nc,5\n",
    )
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = client.get(f"/datasets/{dataset_id}/eda")

    assert response.status_code == 200
    report = response.json()
    columns = {item["name"]: item for item in report["columns"]}

    assert columns["value"]["numeric"]["outlier_count"] == 0
    assert report["correlations"] == []


def test_eda_rejects_invalid_dataset_id(client):
    response = client.get("/datasets/not-a-uuid/eda")
    assert response.status_code == 400


def test_eda_returns_404_for_missing_dataset(client):
    response = client.get(
        "/datasets/00000000-0000-0000-0000-000000000000/eda"
    )
    assert response.status_code == 404
