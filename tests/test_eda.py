def upload_eda_csv(authenticated_client, content):
    return authenticated_client.post(
        "/datasets/upload",
        files={"file": ("eda.csv", content, "text/csv")},
    )


def test_eda_report_returns_overview_and_column_statistics(authenticated_client):
    upload = upload_eda_csv(
        authenticated_client,
        b"name,age,score\nAsha,21,90\nRahul,,80\nAsha,21,90\n",
    )
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = authenticated_client.get(f"/datasets/{dataset_id}/eda")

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


def test_eda_treats_boolean_columns_as_categorical(authenticated_client):
    upload = upload_eda_csv(
        authenticated_client,
        b"age,city,active\n20,Delhi,true\n23,Delhi,false\n30,Unknown,true\n",
    )
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = authenticated_client.get(f"/datasets/{dataset_id}/eda")

    assert response.status_code == 200
    report = response.json()
    columns = {item["name"]: item for item in report["columns"]}

    assert "numeric" in columns["age"]
    assert "categorical" in columns["city"]
    assert columns["active"]["dtype"] == "bool"
    assert "numeric" not in columns["active"]
    assert set(
        item["value"]
        for item in columns["active"]["categorical"]["top_values"]
    ) == {"True", "False"}

def test_eda_detects_outliers_and_strong_correlations(authenticated_client):
    upload = upload_eda_csv(
        authenticated_client,
        b"x,y\n1,2\n2,4\n3,6\n4,8\n100,200\n",
    )
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = authenticated_client.get(f"/datasets/{dataset_id}/eda")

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


def test_eda_handles_constant_numeric_columns(authenticated_client):
    upload = upload_eda_csv(
        authenticated_client,
        b"category,value\na,5\nb,5\nc,5\n",
    )
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = authenticated_client.get(f"/datasets/{dataset_id}/eda")

    assert response.status_code == 200
    report = response.json()
    columns = {item["name"]: item for item in report["columns"]}

    assert columns["value"]["numeric"]["outlier_count"] == 0
    assert report["correlations"] == []


def test_eda_rejects_invalid_dataset_id(authenticated_client):
    response = authenticated_client.get("/datasets/not-a-uuid/eda")
    assert response.status_code == 400


def test_eda_returns_404_for_missing_dataset(authenticated_client):
    response = authenticated_client.get(
        "/datasets/00000000-0000-0000-0000-000000000000/eda"
    )
    assert response.status_code == 404

def test_distribution_uses_all_rows_and_returns_histogram_counts(authenticated_client):
    rows = ["value"] + [str(number) for number in range(1, 51)]
    upload = upload_eda_csv(authenticated_client, "\n".join(rows).encode("utf-8"))
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = authenticated_client.get(
        f"/datasets/{dataset_id}/distribution?column=value&bins=5"
    )

    assert response.status_code == 200
    result = response.json()
    assert result["total_rows"] == 50
    assert result["valid_count"] == 50
    assert result["missing_count"] == 0
    assert len(result["bins"]) == 5
    assert sum(item["count"] for item in result["bins"]) == 50


def test_distribution_handles_missing_and_constant_values(authenticated_client):
    upload = upload_eda_csv(
        authenticated_client,
        b"value,other\n5,a\n5,b\n,c\n5,d\n",
    )
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = authenticated_client.get(
        f"/datasets/{dataset_id}/distribution?column=value&bins=8"
    )

    assert response.status_code == 200
    result = response.json()
    assert result["valid_count"] == 3
    assert result["missing_count"] == 1
    assert result["minimum"] == 5
    assert result["maximum"] == 5
    assert sum(item["count"] for item in result["bins"]) == 3


def test_distribution_rejects_unknown_and_non_numeric_columns(authenticated_client):
    upload = upload_eda_csv(authenticated_client, b"name,score\nAsha,90\nRahul,80\n")
    dataset_id = upload.json()["dataset_id"]

    unknown = authenticated_client.get(
        f"/datasets/{dataset_id}/distribution?column=missing"
    )
    non_numeric = authenticated_client.get(
        f"/datasets/{dataset_id}/distribution?column=name"
    )

    assert unknown.status_code == 400
    assert non_numeric.status_code == 400


def test_distribution_validates_bin_count(authenticated_client):
    upload = upload_eda_csv(authenticated_client, b"value\n1\n2\n3\n")
    dataset_id = upload.json()["dataset_id"]

    response = authenticated_client.get(
        f"/datasets/{dataset_id}/distribution?column=value&bins=2"
    )
    assert response.status_code == 422


def test_distribution_rejects_invalid_dataset_id(authenticated_client):
    response = authenticated_client.get(
        "/datasets/not-a-uuid/distribution?column=value"
    )
    assert response.status_code == 400

def test_eda_reports_quality_score_and_low_information_columns(authenticated_client):
    upload = upload_eda_csv(
        authenticated_client,
        b"name,constant,empty,value\n"
        b"A,5,,1\n"
        b"A,5,,1\n"
        b"B,5,,2\n",
    )
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = authenticated_client.get(f"/datasets/{dataset_id}/eda")

    assert response.status_code == 200
    report = response.json()
    quality = report["quality"]

    assert quality["score"] == 67
    assert quality["grade"] == "Fair"
    assert quality["components"]["completeness"] == 75.0
    assert quality["components"]["duplicate_free"] == 66.67
    assert quality["components"]["column_usability"] == 50.0

    assert quality["constant_columns"] == ["constant"]
    assert quality["all_missing_columns"] == ["empty"]

    recommendation_types = {
        item["type"] for item in quality["recommendations"]
    }
    assert {
        "missing_values",
        "duplicate_rows",
        "constant_columns",
        "empty_columns",
    }.issubset(recommendation_types)


def test_eda_quality_score_is_perfect_for_clean_data(authenticated_client):
    upload = upload_eda_csv(
        authenticated_client,
        b"name,score\nAsha,90\nRahul,80\nZoya,85\n",
    )
    assert upload.status_code == 200

    dataset_id = upload.json()["dataset_id"]
    response = authenticated_client.get(f"/datasets/{dataset_id}/eda")

    assert response.status_code == 200
    quality = response.json()["quality"]

    assert quality["score"] == 100
    assert quality["grade"] == "Excellent"
    assert quality["components"] == {
        "completeness": 100.0,
        "duplicate_free": 100.0,
        "column_usability": 100.0,
    }
    assert quality["constant_columns"] == []
    assert quality["all_missing_columns"] == []
    assert quality["recommendations"] == []
