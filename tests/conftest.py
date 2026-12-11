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
