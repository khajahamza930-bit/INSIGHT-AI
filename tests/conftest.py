import pytest
from fastapi.testclient import TestClient

from backend.app import database
from backend.app.main import app
from backend.app.services import dataset_service


@pytest.fixture(autouse=True)
def isolate_database(tmp_path, monkeypatch):
    test_database = tmp_path / "insight-test.db"
    monkeypatch.setattr(database, "DATABASE_PATH", test_database)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_service, "UPLOAD_DIR", tmp_path)

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def authenticated_client(client):
    response = client.post(
        "/auth/register",
        json={
            "email": "hamza.api.test@example.com",
            "password": "Strong-Authentication-Password-2026",
        },
    )

    assert response.status_code == 201, response.text

    csrf_token = client.cookies.get("insight_csrf")
    assert csrf_token, "Registration did not provide a CSRF cookie."

    client.headers.update({"X-CSRF-Token": csrf_token})
    return client

@pytest.fixture
def other_authenticated_client(client):
    with TestClient(app) as second_client:
        response = second_client.post(
            "/auth/register",
            json={
                "email": "other.api.test@example.com",
                "password": "Another-Strong-Password-2026",
            },
        )

        assert response.status_code == 201, response.text

        csrf_token = second_client.cookies.get("insight_csrf")
        assert csrf_token, "Second account did not receive a CSRF cookie."

        second_client.headers.update({"X-CSRF-Token": csrf_token})
        yield second_client
