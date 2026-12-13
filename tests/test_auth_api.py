from fastapi import status


VALID_EMAIL = "hamza.api.test@example.com"
VALID_PASSWORD = "Strong-Authentication-Password-2026"


def register_user(client, email=VALID_EMAIL, password=VALID_PASSWORD):
    return client.post(
        "/auth/register",
        json={"email": email, "password": password},
    )


def login_user(client, email=VALID_EMAIL, password=VALID_PASSWORD):
    return client.post(
        "/auth/login",
        json={"email": email, "password": password},
    )


def test_registration_creates_user_and_authentication_cookies(client):
    response = register_user(client)

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json()["user"]["email"] == VALID_EMAIL
    assert "password_hash" not in response.json()["user"]

    session_cookie = response.headers.get("set-cookie", "")
    assert "insight_session=" in session_cookie
    assert "HttpOnly" in session_cookie
    assert "SameSite=lax" in session_cookie
    assert "insight_csrf=" in session_cookie
    assert response.headers["cache-control"] == "no-store"

    assert client.cookies.get("insight_session")
    assert client.cookies.get("insight_csrf")


def test_registration_normalizes_email(client):
    response = register_user(
        client,
        email="  HAMZA.API.TEST@EXAMPLE.COM  ",
    )

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json()["user"]["email"] == VALID_EMAIL


def test_duplicate_registration_is_rejected(client):
    first = register_user(client)
    second = register_user(client)

    assert first.status_code == status.HTTP_201_CREATED
    assert second.status_code == status.HTTP_409_CONFLICT


def test_registration_rejects_short_password(client):
    response = register_user(
        client,
        password="short",
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST


def test_registration_rejects_invalid_email(client):
    response = register_user(
        client,
        email="not-an-email",
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST


def test_login_accepts_valid_credentials(client):
    register_user(client)

    client.cookies.clear()
    response = login_user(client)

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["user"]["email"] == VALID_EMAIL
    assert client.cookies.get("insight_session")
    assert client.cookies.get("insight_csrf")


def test_login_rejects_incorrect_password(client):
    register_user(client)
    client.cookies.clear()

    response = login_user(
        client,
        password="Wrong-Authentication-Password-2026",
    )

    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    assert response.json()["detail"] == "Invalid email or password."


def test_login_rejects_unknown_user(client):
    response = login_user(
        client,
        email="unknown@example.com",
    )

    assert response.status_code == status.HTTP_401_UNAUTHORIZED


def test_current_user_requires_authentication(client):
    response = client.get("/auth/me")

    assert response.status_code == status.HTTP_401_UNAUTHORIZED


def test_current_user_returns_safe_user_details(client):
    register_user(client)

    response = client.get("/auth/me")

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["user"]["email"] == VALID_EMAIL
    assert "session_id" not in response.json()["user"]
    assert "password_hash" not in response.json()["user"]


def test_logout_rejects_missing_csrf_header(client):
    register_user(client)

    response = client.post("/auth/logout")

    assert response.status_code == status.HTTP_403_FORBIDDEN
    assert client.get("/auth/me").status_code == status.HTTP_200_OK


def test_logout_rejects_incorrect_csrf_token(client):
    register_user(client)

    response = client.post(
        "/auth/logout",
        headers={"X-CSRF-Token": "incorrect-token"},
    )

    assert response.status_code == status.HTTP_403_FORBIDDEN
    assert client.get("/auth/me").status_code == status.HTTP_200_OK


def test_logout_revokes_session_and_clears_cookies(client):
    register_user(client)
    csrf_token = client.cookies.get("insight_csrf")

    response = client.post(
        "/auth/logout",
        headers={"X-CSRF-Token": csrf_token},
    )

    assert response.status_code == status.HTTP_204_NO_CONTENT
    assert "insight_session=" in response.headers.get("set-cookie", "")
    assert client.get("/auth/me").status_code == status.HTTP_401_UNAUTHORIZED


def test_cors_allows_configured_local_frontend_origin(client):
    response = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.headers["access-control-allow-origin"] == (
        "http://localhost:5173"
    )
    assert response.headers["access-control-allow-credentials"] == "true"


def test_cors_rejects_untrusted_frontend_origin(client):
    response = client.options(
        "/health",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "access-control-allow-origin" not in response.headers
