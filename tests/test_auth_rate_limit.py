from backend.app.services.auth_rate_limit_service import consume_auth_attempt


def test_login_limit_blocks_excess_attempts(client):
    for _ in range(10):
        response = client.post(
            "/auth/login",
            json={
                "email": "unknown@example.com",
                "password": "Wrong-Authentication-Password-2026",
            },
        )
        assert response.status_code == 401

    blocked = client.post(
        "/auth/login",
        json={
            "email": "unknown@example.com",
            "password": "Wrong-Authentication-Password-2026",
        },
    )

    assert blocked.status_code == 429
    assert blocked.json()["detail"] == (
        "Too many authentication attempts. Please try again later."
    )
    assert 1 <= int(blocked.headers["Retry-After"]) <= 900


def test_registration_limit_blocks_excess_attempts(client):
    for _ in range(5):
        response = client.post(
            "/auth/register",
            json={
                "email": "same@example.com",
                "password": "Strong-Authentication-Password-2026",
            },
        )
        assert response.status_code in (201, 409)

    blocked = client.post(
        "/auth/register",
        json={
            "email": "another@example.com",
            "password": "Strong-Authentication-Password-2026",
        },
    )

    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["Retry-After"]) <= 3600


def test_login_and_registration_limits_are_independent(client):
    for _ in range(10):
        response = client.post(
            "/auth/login",
            json={
                "email": "unknown@example.com",
                "password": "Wrong-Authentication-Password-2026",
            },
        )
        assert response.status_code == 401

    registration = client.post(
        "/auth/register",
        json={
            "email": "independent@example.com",
            "password": "Strong-Authentication-Password-2026",
        },
    )

    assert registration.status_code == 201

    blocked_login = client.post(
        "/auth/login",
        json={
            "email": "unknown@example.com",
            "password": "Wrong-Authentication-Password-2026",
        },
    )
    assert blocked_login.status_code == 429


def test_rate_limit_is_independent_per_client_ip(client):
    assert consume_auth_attempt(
        "login", "192.0.2.10", now=100, limit=1, window_seconds=60
    ) is None

    assert consume_auth_attempt(
        "login", "192.0.2.10", now=101, limit=1, window_seconds=60
    ) == 59

    assert consume_auth_attempt(
        "login", "192.0.2.11", now=101, limit=1, window_seconds=60
    ) is None


def test_rate_limit_window_expiration_resets_counter(client):
    assert consume_auth_attempt(
        "login", "192.0.2.20", now=100, limit=2, window_seconds=60
    ) is None
    assert consume_auth_attempt(
        "login", "192.0.2.20", now=101, limit=2, window_seconds=60
    ) is None
    assert consume_auth_attempt(
        "login", "192.0.2.20", now=102, limit=2, window_seconds=60
    ) == 58

    assert consume_auth_attempt(
        "login", "192.0.2.20", now=160, limit=2, window_seconds=60
    ) is None


def test_rate_limit_stores_hashed_client_key(client):
    consume_auth_attempt(
        "login", "192.0.2.30", now=100, limit=5, window_seconds=60
    )

    from backend.app.database import database_connection

    with database_connection() as connection:
        row = connection.execute(
            "SELECT client_key FROM auth_rate_limits WHERE scope = 'login'"
        ).fetchone()

    assert row is not None
    assert row["client_key"] != "192.0.2.30"
    assert len(row["client_key"]) == 64


def test_forwarded_ip_header_cannot_bypass_login_limit(client):
    for index in range(10):
        response = client.post(
            "/auth/login",
            headers={"X-Forwarded-For": f"192.0.2.{index + 1}"},
            json={
                "email": "unknown@example.com",
                "password": "Wrong-Authentication-Password-2026",
            },
        )
        assert response.status_code == 401

    blocked = client.post(
        "/auth/login",
        headers={"X-Forwarded-For": "203.0.113.99"},
        json={
            "email": "unknown@example.com",
            "password": "Wrong-Authentication-Password-2026",
        },
    )

    assert blocked.status_code == 429


def test_expired_rate_limit_records_are_cleaned_up(client):
    import hashlib
    import time

    from backend.app.database import database_connection

    now = int(time.time())
    stale_ip = "192.0.2.40"
    active_ip = "192.0.2.41"

    assert consume_auth_attempt(
        "login", stale_ip, now=now - 10000, limit=5, window_seconds=60
    ) is None

    assert consume_auth_attempt(
        "register", active_ip, now=now - 100, limit=5, window_seconds=60
    ) is None

    stale_key = hashlib.sha256(
        f"insight-ai-auth:{stale_ip}".encode("utf-8")
    ).hexdigest()
    active_key = hashlib.sha256(
        f"insight-ai-auth:{active_ip}".encode("utf-8")
    ).hexdigest()

    assert consume_auth_attempt(
        "login", "192.0.2.42", now=now, limit=5, window_seconds=60
    ) is None

    with database_connection() as connection:
        stale_row = connection.execute(
            "SELECT 1 FROM auth_rate_limits WHERE client_key = ?",
            (stale_key,),
        ).fetchone()
        active_row = connection.execute(
            "SELECT 1 FROM auth_rate_limits WHERE client_key = ?",
            (active_key,),
        ).fetchone()

    assert stale_row is None
    assert active_row is not None
