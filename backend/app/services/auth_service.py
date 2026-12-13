"""Authentication and server-side session services."""

import hashlib
import hmac
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from argon2 import PasswordHasher
from psycopg.errors import UniqueViolation
from argon2.exceptions import (
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)

from backend.app.database import database_connection


PASSWORD_HASHER = PasswordHasher()

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 128
MAX_PASSWORD_BYTES = 1024

DEFAULT_SESSION_DURATION = timedelta(days=7)
MAX_SESSION_DURATION = timedelta(days=30)


def _utc_now() -> datetime:
    """Return the current UTC time."""
    return datetime.now(timezone.utc)


def _format_timestamp(value: datetime) -> str:
    """Format a UTC timestamp consistently for SQLite."""
    return value.astimezone(timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")


def normalize_email(email: str) -> str:
    """Normalize and validate an email address."""
    if not isinstance(email, str):
        raise ValueError("Email must be a string.")

    normalized = email.strip().lower()

    if len(normalized) > 254 or not EMAIL_PATTERN.fullmatch(normalized):
        raise ValueError("Enter a valid email address.")

    return normalized


def validate_password(password: str) -> None:
    """Validate password length and encoding size."""
    if not isinstance(password, str):
        raise ValueError("Password must be a string.")

    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must contain at least {MIN_PASSWORD_LENGTH} characters."
        )

    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must not exceed {MAX_PASSWORD_LENGTH} characters."
        )

    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise ValueError("Password is too large.")


def hash_password(password: str) -> str:
    """Hash a password using Argon2id."""
    validate_password(password)
    return PASSWORD_HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a password without exposing hash verification errors."""
    if not isinstance(password, str) or not isinstance(password_hash, str):
        return False

    try:
        return PASSWORD_HASHER.verify(password_hash, password)
    except (
        VerifyMismatchError,
        VerificationError,
        InvalidHashError,
        TypeError,
        ValueError,
    ):
        return False


def _public_user(user: sqlite3.Row) -> dict:
    """Return safe user fields without the password hash."""
    return {
        "id": user["id"],
        "email": user["email"],
        "role": user["role"],
        "is_active": bool(user["is_active"]),
        "created_at": user["created_at"],
    }


def create_user(
    email: str,
    password: str,
    db_path=None,
) -> dict:
    """Register a user with a normalized email and Argon2id hash."""
    normalized_email = normalize_email(email)
    password_hash = hash_password(password)
    user_id = str(uuid4())

    try:
        with database_connection(db_path) as connection:
            connection.execute(
                """
                INSERT INTO users (id, email, password_hash)
                VALUES (?, ?, ?)
                """,
                (user_id, normalized_email, password_hash),
            )

            user = connection.execute(
                """
                SELECT id, email, role, is_active, created_at
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()

    except (sqlite3.IntegrityError, UniqueViolation) as exc:
        is_email_conflict = (
            "users.email" in str(exc).lower()
            or (
                isinstance(exc, UniqueViolation)
                and getattr(
                    getattr(exc, "diag", None),
                    "constraint_name",
                    None,
                ) == "users_email_key"
            )
        )
        if is_email_conflict:
            raise ValueError(
                "An account with this email already exists."
            ) from exc
        raise

    return _public_user(user)


def authenticate_user(
    email: str,
    password: str,
    db_path=None,
) -> dict | None:
    """Verify login credentials and return a safe user record."""
    try:
        normalized_email = normalize_email(email)
    except ValueError:
        return None

    if not isinstance(password, str):
        return None

    with database_connection(db_path) as connection:
        user = connection.execute(
            """
            SELECT id, email, password_hash, role, is_active, created_at
            FROM users
            WHERE email = ?
            """,
            (normalized_email,),
        ).fetchone()

        if user is None or not user["is_active"]:
            return None

        if not verify_password(password, user["password_hash"]):
            return None

        if PASSWORD_HASHER.check_needs_rehash(user["password_hash"]):
            replacement_hash = hash_password(password)

            connection.execute(
                """
                UPDATE users
                SET password_hash = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    replacement_hash,
                    _format_timestamp(_utc_now()),
                    user["id"],
                ),
            )

        return _public_user(user)


def create_session(
    user_id: str,
    duration: timedelta = DEFAULT_SESSION_DURATION,
    db_path=None,
) -> dict:
    """Create a random session token and store only its SHA-256 hash."""
    if not isinstance(duration, timedelta):
        raise ValueError("Session duration must be a timedelta.")

    if duration <= timedelta(0) or duration > MAX_SESSION_DURATION:
        raise ValueError("Session duration must be between 0 and 30 days.")

    if duration < timedelta(seconds=1):
        raise ValueError("Session duration must be at least one second.")

    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A valid user ID is required.")

    session_id = str(uuid4())
    session_token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(
        session_token.encode("utf-8")
    ).hexdigest()

    csrf_token = secrets.token_urlsafe(32)
    csrf_token_hash = hashlib.sha256(
        csrf_token.encode("utf-8")
    ).hexdigest()

    expires_at = _format_timestamp(_utc_now() + duration)

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO sessions (
                id, user_id, token_hash, expires_at, csrf_token_hash
            )
            SELECT ?, id, ?, ?, ?
            FROM users
            WHERE id = ?
              AND is_active = 1
            """,
            (
                session_id,
                token_hash,
                expires_at,
                csrf_token_hash,
                user_id,
            ),
        )

        if cursor.rowcount != 1:
            raise ValueError("An existing active user is required to create a session.")

    return {
        "session_id": session_id,
        "token": session_token,
        "csrf_token": csrf_token,
        "expires_at": expires_at,
    }


def get_session_user(
    session_token: str,
    db_path=None,
) -> dict | None:
    """Resolve a valid, non-revoked session to its active user."""
    if not isinstance(session_token, str) or not session_token:
        return None

    token_hash = hashlib.sha256(
        session_token.encode("utf-8")
    ).hexdigest()

    now = _format_timestamp(_utc_now())

    with database_connection(db_path) as connection:
        result = connection.execute(
            """
            SELECT
                users.id,
                users.email,
                users.role,
                users.is_active,
                users.created_at,
                sessions.id AS session_id
            FROM sessions
            JOIN users ON users.id = sessions.user_id
            WHERE sessions.token_hash = ?
              AND sessions.revoked_at IS NULL
              AND sessions.expires_at > ?
              AND users.is_active = 1
            """,
            (token_hash, now),
        ).fetchone()

    if result is None:
        return None

    user = _public_user(result)
    user["session_id"] = result["session_id"]
    return user


def revoke_session(
    session_token: str,
    db_path=None,
) -> bool:
    """Revoke a session using its raw token."""
    if not isinstance(session_token, str) or not session_token:
        return False

    token_hash = hashlib.sha256(
        session_token.encode("utf-8")
    ).hexdigest()

    revoked_at = _format_timestamp(_utc_now())

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE sessions
            SET revoked_at = ?
            WHERE token_hash = ?
              AND revoked_at IS NULL
            """,
            (revoked_at, token_hash),
        )

    return cursor.rowcount == 1

def verify_csrf_token(
    session_id: str,
    csrf_token: str,
    db_path=None,
) -> bool:
    """Verify a CSRF token against an active session."""
    if (
        not isinstance(session_id, str)
        or not session_id.strip()
        or not isinstance(csrf_token, str)
        or not csrf_token
    ):
        return False

    supplied_hash = hashlib.sha256(
        csrf_token.encode("utf-8")
    ).hexdigest()

    now = _format_timestamp(_utc_now())

    with database_connection(db_path) as connection:
        result = connection.execute(
            """
            SELECT sessions.csrf_token_hash
            FROM sessions
            JOIN users ON users.id = sessions.user_id
            WHERE sessions.id = ?
              AND sessions.revoked_at IS NULL
              AND sessions.expires_at > ?
              AND users.is_active = 1
            """,
            (session_id, now),
        ).fetchone()

    if result is None:
        return False

    stored_hash = result["csrf_token_hash"]

    if not isinstance(stored_hash, str) or not stored_hash:
        return False

    return hmac.compare_digest(stored_hash, supplied_hash)
