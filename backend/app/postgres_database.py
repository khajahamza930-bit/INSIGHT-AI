"""PostgreSQL connection and schema foundation for INSIGHT-AI."""

import os
from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg.rows import dict_row


POSTGRES_SCHEMA_VERSION = 4


class PostgresConnection:
    """Small compatibility wrapper for the application's SQL interface."""

    def __init__(self, connection):
        self._connection = connection

    @staticmethod
    def _convert_placeholders(query: str) -> str:
        """Convert unquoted SQLite-style ? placeholders to PostgreSQL %s."""
        result = []
        index = 0
        quote = None

        while index < len(query):
            char = query[index]

            if quote:
                result.append(char)

                if char == quote:
                    if index + 1 < len(query) and query[index + 1] == quote:
                        result.append(query[index + 1])
                        index += 1
                    else:
                        quote = None

            elif char in ("'", '"'):
                quote = char
                result.append(char)

            elif char == "?":
                result.append("%s")

            else:
                result.append(char)

            index += 1

        return "".join(result)

    def execute(self, query: str, params=None):
        converted = self._convert_placeholders(query)
        return self._connection.execute(converted, params or ())

    def commit(self):
        self._connection.commit()

    def rollback(self):
        self._connection.rollback()

    def close(self):
        self._connection.close()


POSTGRES_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS schema_info (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        version INTEGER NOT NULL,
        updated_at TEXT NOT NULL DEFAULT
            to_char(clock_timestamp() AT TIME ZONE 'UTC',
                    'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"')
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        email TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'user'
            CHECK (role IN ('user', 'admin')),
        is_active SMALLINT NOT NULL DEFAULT 1
            CHECK (is_active IN (0, 1)),
        created_at TEXT NOT NULL DEFAULT
            to_char(clock_timestamp() AT TIME ZONE 'UTC',
                    'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"'),
        updated_at TEXT NOT NULL DEFAULT
            to_char(clock_timestamp() AT TIME ZONE 'UTC',
                    'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"')
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        token_hash TEXT NOT NULL UNIQUE,
        expires_at TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT
            to_char(clock_timestamp() AT TIME ZONE 'UTC',
                    'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"'),
        revoked_at TEXT,
        csrf_token_hash TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS datasets (
        id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
        original_filename TEXT NOT NULL,
        storage_key TEXT NOT NULL,
        file_type TEXT NOT NULL CHECK (file_type IN ('csv', 'xlsx')),
        size_bytes BIGINT NOT NULL CHECK (size_bytes >= 0),
        row_count BIGINT CHECK (row_count IS NULL OR row_count >= 0),
        column_count BIGINT CHECK (
            column_count IS NULL OR column_count >= 0
        ),
        created_at TEXT NOT NULL DEFAULT
            to_char(clock_timestamp() AT TIME ZONE 'UTC',
                    'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"'),
        updated_at TEXT NOT NULL DEFAULT
            to_char(clock_timestamp() AT TIME ZONE 'UTC',
                    'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"'),
        UNIQUE (id, owner_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS models (
        id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
        dataset_id TEXT,
        storage_key TEXT NOT NULL,
        algorithm TEXT,
        task TEXT NOT NULL CHECK (task IN ('classification', 'regression')),
        target_column TEXT,
        metrics_json TEXT,
        created_at TEXT NOT NULL DEFAULT
            to_char(clock_timestamp() AT TIME ZONE 'UTC',
                    'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"'),
        FOREIGN KEY (dataset_id, owner_id)
            REFERENCES datasets(id, owner_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS auth_rate_limits (
        scope TEXT NOT NULL CHECK (scope IN ('login', 'register')),
        client_key TEXT NOT NULL,
        window_start BIGINT NOT NULL,
        request_count BIGINT NOT NULL CHECK (request_count >= 0),
        PRIMARY KEY (scope, client_key)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_auth_rate_limits_window_start ON auth_rate_limits(window_start)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_datasets_owner_id ON datasets(owner_id)",
    "CREATE INDEX IF NOT EXISTS idx_models_owner_id ON models(owner_id)",
    "CREATE INDEX IF NOT EXISTS idx_models_dataset_id ON models(dataset_id)",
)


def get_database_url() -> str:
    """Return the configured PostgreSQL URL."""
    value = os.environ.get("INSIGHT_AI_DATABASE_URL", "").strip()

    if not value:
        raise RuntimeError(
            "INSIGHT_AI_DATABASE_URL is required for PostgreSQL."
        )

    if not value.startswith(("postgresql://", "postgres://")):
        raise RuntimeError(
            "INSIGHT_AI_DATABASE_URL must be a PostgreSQL connection URL."
        )

    return value


def open_postgres_connection(database_url: str | None = None):
    """Open a PostgreSQL connection with dictionary-style rows."""
    url = database_url or get_database_url()

    connection = psycopg.connect(
        url,
        row_factory=dict_row,
        connect_timeout=10,
    )
    return PostgresConnection(connection)


@contextmanager
def postgres_connection(
    database_url: str | None = None,
) -> Iterator[PostgresConnection]:
    """Provide a PostgreSQL connection with transaction management."""
    connection = open_postgres_connection(database_url)

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_postgres_database(
    database_url: str | None = None,
) -> None:
    """Create a fresh PostgreSQL schema or validate its version."""
    with postgres_connection(database_url) as connection:
        existing = connection.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = current_schema()
              AND table_type = 'BASE TABLE'
            """
        ).fetchall()

        existing_tables = {row["table_name"] for row in existing}

        if "schema_info" not in existing_tables and existing_tables:
            raise RuntimeError(
                "PostgreSQL database contains unrecognized tables. "
                "Refusing to modify it."
            )

        if "schema_info" in existing_tables:
            version_row = connection.execute(
                "SELECT version FROM schema_info WHERE id = 1"
            ).fetchone()

            if version_row is None:
                raise RuntimeError(
                    "PostgreSQL schema metadata is incomplete."
                )

            version = version_row["version"]

            if version != POSTGRES_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Unsupported PostgreSQL schema version: {version}. "
                    f"Expected {POSTGRES_SCHEMA_VERSION}."
                )

        for statement in POSTGRES_SCHEMA_STATEMENTS:
            connection.execute(statement)

        connection.execute(
            """
            INSERT INTO schema_info (id, version)
            VALUES (1, ?)
            ON CONFLICT (id) DO NOTHING
            """,
            (POSTGRES_SCHEMA_VERSION,),
        )