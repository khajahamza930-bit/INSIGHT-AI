from datetime import timedelta

import pytest

from backend.app.database import database_connection, initialize_database
from backend.app.services.auth_service import (
    authenticate_user,
    create_session,
    create_user,
    get_session_user,
    hash_password,
    normalize_email,
    revoke_session,
    verify_password,
    verify_csrf_token,
)


@pytest.fixture
def auth_db(tmp_path):
    database_path = tmp_path / "auth-test.db"
    initialize_database(database_path)
    return database_path


def test_password_hashing_and_verification():
    password = "Strong-Authentication-Password-2026"
    password_hash = hash_password(password)

    assert password_hash.startswith("$argon2id$")
    assert password_hash != password
    assert verify_password(password, password_hash)
    assert not verify_password("Wrong-Password-2026", password_hash)


def test_password_hashes_are_salted():
    password = "Strong-Authentication-Password-2026"

    first_hash = hash_password(password)
    second_hash = hash_password(password)

    assert first_hash != second_hash
    assert verify_password(password, first_hash)
    assert verify_password(password, second_hash)


def test_short_password_is_rejected():
    with pytest.raises(ValueError, match="at least"):
        hash_password("short")


def test_email_is_normalized():
    assert normalize_email("  USER@Example.COM  ") == "user@example.com"


def test_invalid_email_is_rejected():
    with pytest.raises(ValueError, match="valid email"):
        normalize_email("not-an-email")


def test_user_registration_stores_hash_only(auth_db):
    user = create_user(
        "  USER@example.test ",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    assert user["email"] == "user@example.test"
    assert "password_hash" not in user

    with database_connection(auth_db) as connection:
        stored = connection.execute(
            "SELECT password_hash FROM users WHERE id = ?",
            (user["id"],),
        ).fetchone()

    assert stored["password_hash"].startswith("$argon2id$")
    assert stored["password_hash"] != "Strong-Authentication-Password-2026"


def test_duplicate_email_is_rejected_case_insensitively(auth_db):
    create_user(
        "user@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    with pytest.raises(ValueError, match="already exists"):
        create_user(
            "USER@EXAMPLE.TEST",
            "Another-Strong-Password-2026",
            auth_db,
        )


def test_authentication_accepts_correct_credentials(auth_db):
    create_user(
        "user@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    user = authenticate_user(
        "USER@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    assert user is not None
    assert user["email"] == "user@example.test"
    assert "password_hash" not in user


def test_authentication_rejects_wrong_password(auth_db):
    create_user(
        "user@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    assert authenticate_user(
        "user@example.test",
        "Incorrect-Password-2026",
        auth_db,
    ) is None


def test_inactive_user_cannot_authenticate(auth_db):
    user = create_user(
        "inactive@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    with database_connection(auth_db) as connection:
        connection.execute(
            "UPDATE users SET is_active = 0 WHERE id = ?",
            (user["id"],),
        )

    assert authenticate_user(
        "inactive@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    ) is None


def test_session_stores_only_token_hash(auth_db):
    user = create_user(
        "user@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    session = create_session(user["id"], db_path=auth_db)

    assert len(session["token"]) >= 40

    with database_connection(auth_db) as connection:
        stored = connection.execute(
            "SELECT token_hash FROM sessions WHERE id = ?",
            (session["session_id"],),
        ).fetchone()

    assert stored["token_hash"] != session["token"]
    assert len(stored["token_hash"]) == 64


def test_session_resolves_to_user(auth_db):
    user = create_user(
        "user@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    session = create_session(user["id"], db_path=auth_db)
    resolved = get_session_user(session["token"], auth_db)

    assert resolved is not None
    assert resolved["id"] == user["id"]
    assert resolved["session_id"] == session["session_id"]


def test_session_can_be_revoked(auth_db):
    user = create_user(
        "user@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    session = create_session(user["id"], db_path=auth_db)

    assert revoke_session(session["token"], auth_db)
    assert get_session_user(session["token"], auth_db) is None
    assert not revoke_session(session["token"], auth_db)


def test_expired_session_is_rejected(auth_db):
    user = create_user(
        "user@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    session = create_session(user["id"], db_path=auth_db)

    with database_connection(auth_db) as connection:
        connection.execute(
            """
            UPDATE sessions
            SET expires_at = ?
            WHERE id = ?
            """,
            ("2000-01-01T00:00:00Z", session["session_id"]),
        )

    assert get_session_user(session["token"], auth_db) is None


def test_session_duration_cannot_exceed_limit(auth_db):
    user = create_user(
        "user@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    with pytest.raises(ValueError, match="between 0 and 30 days"):
        create_session(
            user["id"],
            duration=timedelta(days=31),
            db_path=auth_db,
        )

def test_session_creation_rejects_inactive_user(auth_db):
    user = create_user(
        "inactive-session@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    with database_connection(auth_db) as connection:
        connection.execute(
            "UPDATE users SET is_active = 0 WHERE id = ?",
            (user["id"],),
        )

    with pytest.raises(ValueError, match="active user"):
        create_session(user["id"], db_path=auth_db)


def test_session_creation_rejects_missing_user(auth_db):
    with pytest.raises(ValueError, match="active user"):
        create_session("missing-user-id", db_path=auth_db)


def test_session_duration_must_be_at_least_one_second(auth_db):
    user = create_user(
        "short-session@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    with pytest.raises(ValueError, match="at least one second"):
        create_session(
            user["id"],
            duration=timedelta(milliseconds=500),
            db_path=auth_db,
        )


def test_invalid_session_tokens_are_rejected(auth_db):
    assert get_session_user("") is None
    assert get_session_user(None) is None
    assert not revoke_session("")
    assert not revoke_session(None)

def test_session_stores_only_csrf_token_hash(auth_db):
    user = create_user(
        "csrf-storage@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    session = create_session(user["id"], db_path=auth_db)

    assert isinstance(session["csrf_token"], str)
    assert len(session["csrf_token"]) >= 40

    with database_connection(auth_db) as connection:
        stored = connection.execute(
            """
            SELECT csrf_token_hash
            FROM sessions
            WHERE id = ?
            """,
            (session["session_id"],),
        ).fetchone()

    assert stored["csrf_token_hash"] is not None
    assert len(stored["csrf_token_hash"]) == 64
    assert stored["csrf_token_hash"] != session["csrf_token"]
    assert stored["csrf_token_hash"] != session["token"]


def test_csrf_token_validation_accepts_correct_token(auth_db):
    user = create_user(
        "csrf-valid@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    session = create_session(user["id"], db_path=auth_db)

    assert verify_csrf_token(
        session["session_id"],
        session["csrf_token"],
        auth_db,
    )


def test_csrf_token_validation_rejects_incorrect_token(auth_db):
    user = create_user(
        "csrf-invalid@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    session = create_session(user["id"], db_path=auth_db)

    assert not verify_csrf_token(
        session["session_id"],
        "incorrect-csrf-token",
        auth_db,
    )


def test_csrf_token_validation_rejects_invalid_inputs(auth_db):
    assert not verify_csrf_token("", "some-token", auth_db)
    assert not verify_csrf_token(None, "some-token", auth_db)
    assert not verify_csrf_token("some-session", "", auth_db)
    assert not verify_csrf_token("some-session", None, auth_db)
    assert not verify_csrf_token("missing-session", "some-token", auth_db)


def test_csrf_token_validation_rejects_revoked_session(auth_db):
    user = create_user(
        "csrf-revoked@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    session = create_session(user["id"], db_path=auth_db)
    assert revoke_session(session["token"], auth_db)

    assert not verify_csrf_token(
        session["session_id"],
        session["csrf_token"],
        auth_db,
    )


def test_csrf_token_validation_rejects_expired_session(auth_db):
    user = create_user(
        "csrf-expired@example.test",
        "Strong-Authentication-Password-2026",
        auth_db,
    )

    session = create_session(user["id"], db_path=auth_db)

    with database_connection(auth_db) as connection:
        connection.execute(
            """
            UPDATE sessions
            SET expires_at = ?
            WHERE id = ?
            """,
            ("2000-01-01T00:00:00Z", session["session_id"]),
        )

    assert not verify_csrf_token(
        session["session_id"],
        session["csrf_token"],
        auth_db,
    )

