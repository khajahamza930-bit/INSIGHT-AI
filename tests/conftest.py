import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services import dataset_service


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_service, "UPLOAD_DIR", tmp_path)

    with TestClient(app) as test_client:
        yield test_client
