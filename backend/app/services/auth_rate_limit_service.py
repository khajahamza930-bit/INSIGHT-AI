"""SQLite-backed rate limiting for authentication endpoints."""

import hashlib
import os
import time

from backend.app.database import database_connection


def _positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a positive integer.") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be a positive integer.")
    return value


LOGIN_LIMIT = _positive_int_env("INSIGHT_AI_AUTH_LOGIN_LIMIT", 10)
LOGIN_WINDOW_SECONDS = _positive_int_env(
    "INSIGHT_AI_AUTH_LOGIN_WINDOW_SECONDS", 900
)
REGISTER_LIMIT = _positive_int_env("INSIGHT_AI_AUTH_REGISTER_LIMIT", 5)
REGISTER_WINDOW_SECONDS = _positive_int_env(
    "INSIGHT_AI_AUTH_REGISTER_WINDOW_SECONDS", 3600
)

_LIMITS = {
    "login": (LOGIN_LIMIT, LOGIN_WINDOW_SECONDS),
    "register": (REGISTER_LIMIT, REGISTER_WINDOW_SECONDS),
}


def consume_auth_attempt(
    scope: str,
    client_ip: str,
    *,
    now: int | None = None,
    limit: int | None = None,
    window_seconds: int | None = None,
) -> int | None:
    """Count one attempt; return retry-after seconds when blocked."""
    if scope not in _LIMITS:
        raise ValueError("Unsupported authentication rate-limit scope.")

    configured_limit, configured_window = _LIMITS[scope]
    limit = configured_limit if limit is None else limit
    window_seconds = (
        configured_window if window_seconds is None else window_seconds
    )
    if limit <= 0 or window_seconds <= 0:
        raise ValueError("Rate-limit values must be positive.")

    current_time = int(time.time()) if now is None else int(now)
    client_key = hashlib.sha256(
        f"insight-ai-auth:{client_ip}".encode("utf-8")
    ).hexdigest()

    with database_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")

        # Remove records whose configured rate-limit windows have expired.
        connection.execute(
            """
            DELETE FROM auth_rate_limits
            WHERE (scope = 'login' AND window_start <= ?)
               OR (scope = 'register' AND window_start <= ?)
            """,
            (
                current_time - LOGIN_WINDOW_SECONDS,
                current_time - REGISTER_WINDOW_SECONDS,
            ),
        )

        row = connection.execute(
            """
            SELECT window_start, request_count
            FROM auth_rate_limits
            WHERE scope = ? AND client_key = ?
            """,
            (scope, client_key),
        ).fetchone()

        if row is None or current_time - row["window_start"] >= window_seconds:
            connection.execute(
                """
                INSERT INTO auth_rate_limits
                    (scope, client_key, window_start, request_count)
                VALUES (?, ?, ?, 1)
                ON CONFLICT(scope, client_key) DO UPDATE SET
                    window_start = excluded.window_start,
                    request_count = 1
                """,
                (scope, client_key, current_time),
            )
            return None

        if row["request_count"] >= limit:
            return max(
                1,
                row["window_start"] + window_seconds - current_time,
            )

        connection.execute(
            """
            UPDATE auth_rate_limits
            SET request_count = request_count + 1
            WHERE scope = ? AND client_key = ?
            """,
            (scope, client_key),
        )

    return None
