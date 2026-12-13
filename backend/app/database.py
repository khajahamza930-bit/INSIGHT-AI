"""SQLite database foundation for INSIGHT-AI."""

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(
    os.environ.get(
        "INSIGHT_AI_DATA_DIR",
        str(PROJECT_ROOT / "data"),
    )
).expanduser()
DATABASE_PATH = Path(
    os.environ.get(
        "INSIGHT_AI_DB_PATH",
        str(DATA_DIR / "insight.db"),
    )
).expanduser()

SCHEMA_VERSION = 4


SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS schema_info (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        version INTEGER NOT NULL,
        updated_at TEXT NOT NULL DEFAULT (
            strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        email TEXT NOT NULL UNIQUE COLLATE NOCASE,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'user'
            CHECK (role IN ('user', 'admin')),
        is_active INTEGER NOT NULL DEFAULT 1
            CHECK (is_active IN (0, 1)),
        created_at TEXT NOT NULL DEFAULT (
            strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        ),
        updated_at TEXT NOT NULL DEFAULT (
            strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        token_hash TEXT NOT NULL UNIQUE,
        expires_at TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT (
            strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        ),
        revoked_at TEXT,
        csrf_token_hash TEXT,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS datasets (
        id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        original_filename TEXT NOT NULL,
        storage_key TEXT NOT NULL,
        file_type TEXT NOT NULL
            CHECK (file_type IN ('csv', 'xlsx')),
        size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
        row_count INTEGER CHECK (row_count IS NULL OR row_count >= 0),
        column_count INTEGER CHECK (
            column_count IS NULL OR column_count >= 0
        ),
        created_at TEXT NOT NULL DEFAULT (
            strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        ),
        updated_at TEXT NOT NULL DEFAULT (
            strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        ),
        UNIQUE (id, owner_id),
        FOREIGN KEY (owner_id) REFERENCES users(id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS models (
        id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        dataset_id TEXT,
        storage_key TEXT NOT NULL,
        algorithm TEXT,
        task TEXT NOT NULL
            CHECK (task IN ('classification', 'regression')),
        target_column TEXT,
        metrics_json TEXT,
        created_at TEXT NOT NULL DEFAULT (
            strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        ),
        FOREIGN KEY (owner_id) REFERENCES users(id) ON DELETE RESTRICT,
        FOREIGN KEY (dataset_id, owner_id)
            REFERENCES datasets(id, owner_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS auth_rate_limits (
        scope TEXT NOT NULL
            CHECK (scope IN ('login', 'register')),
        client_key TEXT NOT NULL,
        window_start INTEGER NOT NULL,
        request_count INTEGER NOT NULL
            CHECK (request_count >= 0),
        PRIMARY KEY (scope, client_key)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_auth_rate_limits_window_start
    ON auth_rate_limits(window_start)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sessions_user_id
    ON sessions(user_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sessions_expires_at
    ON sessions(expires_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_datasets_owner_id
    ON datasets(owner_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_models_owner_id
    ON models(owner_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_models_dataset_id
    ON models(dataset_id)
    """,
)


def get_database_path(
    db_path: str | Path | None = None,
) -> Path:
    """Return the configured database path."""
    if db_path is None:
        return DATABASE_PATH
    return Path(db_path).expanduser()


def _open_connection(db_path: Path) -> sqlite3.Connection:
    """Open a configured SQLite connection."""
    connection = sqlite3.connect(
        str(db_path),
        timeout=10,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 10000")
    return connection


@contextmanager
def database_connection(
    db_path: str | Path | None = None,
) -> Iterator[Any]:
    """Provide a connection to the explicitly selected database backend."""
    if db_path is None and os.environ.get("INSIGHT_AI_DATABASE_URL", "").strip():
        from backend.app.postgres_database import postgres_connection

        with postgres_connection() as connection:
            yield connection
        return

    path = get_database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = _open_connection(path)

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _create_database_backup(
    connection: sqlite3.Connection,
    database_path: Path,
) -> Path:
    """Create and verify a timestamped SQLite backup."""
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d-%H%M%S-%f"
    )
    backup_path = database_path.with_name(
        f"{database_path.name}.backup-{timestamp}"
    )

    backup_connection = sqlite3.connect(str(backup_path))

    try:
        connection.backup(backup_connection)
        integrity = backup_connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        if integrity != "ok":
            raise RuntimeError(
                f"Database backup integrity check failed: {integrity}"
            )
    except Exception:
        backup_connection.close()
        if backup_path.exists():
            backup_path.unlink()
        raise
    else:
        backup_connection.close()

    return backup_path


def _migrate_v1_to_v2(
    connection: sqlite3.Connection,
    database_path: Path,
) -> None:
    """Rebuild dataset and model tables with ownership-safe constraints."""
    _create_database_backup(connection, database_path)

    connection.execute("PRAGMA foreign_keys = OFF")

    try:
        connection.execute("BEGIN IMMEDIATE")

        temporary_tables = {
            row["name"]
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                  AND name IN ('datasets_v2', 'models_v2')
                """
            ).fetchall()
        }

        if temporary_tables:
            raise RuntimeError(
                "Migration temporary tables already exist. "
                "Refusing to overwrite them."
            )

        connection.execute(
            """
            CREATE TABLE datasets_v2 (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                storage_key TEXT NOT NULL,
                file_type TEXT NOT NULL
                    CHECK (file_type IN ('csv', 'xlsx')),
                size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
                row_count INTEGER CHECK (
                    row_count IS NULL OR row_count >= 0
                ),
                column_count INTEGER CHECK (
                    column_count IS NULL OR column_count >= 0
                ),
                created_at TEXT NOT NULL DEFAULT (
                    strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                ),
                updated_at TEXT NOT NULL DEFAULT (
                    strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                ),
                UNIQUE (id, owner_id),
                FOREIGN KEY (owner_id)
                    REFERENCES users(id) ON DELETE RESTRICT
            )
            """
        )

        connection.execute(
            """
            INSERT INTO datasets_v2 (
                id, owner_id, original_filename, storage_key,
                file_type, size_bytes, row_count, column_count,
                created_at, updated_at
            )
            SELECT
                id, owner_id, original_filename, storage_key,
                file_type, size_bytes, row_count, column_count,
                created_at, updated_at
            FROM datasets
            """
        )

        connection.execute(
            """
            CREATE TABLE models_v2 (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                dataset_id TEXT,
                storage_key TEXT NOT NULL,
                algorithm TEXT,
                task TEXT NOT NULL
                    CHECK (task IN ('classification', 'regression')),
                target_column TEXT,
                metrics_json TEXT,
                created_at TEXT NOT NULL DEFAULT (
                    strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                ),
                FOREIGN KEY (owner_id)
                    REFERENCES users(id) ON DELETE RESTRICT,
                FOREIGN KEY (dataset_id, owner_id)
                    REFERENCES datasets_v2(id, owner_id)
                    ON DELETE RESTRICT
            )
            """
        )

        connection.execute(
            """
            INSERT INTO models_v2 (
                id, owner_id, dataset_id, storage_key, algorithm,
                task, target_column, metrics_json, created_at
            )
            SELECT
                id, owner_id, dataset_id, storage_key, algorithm,
                task, target_column, metrics_json, created_at
            FROM models
            """
        )

        connection.execute("DROP TABLE models")
        connection.execute("DROP TABLE datasets")
        connection.execute(
            "ALTER TABLE datasets_v2 RENAME TO datasets"
        )
        connection.execute(
            "ALTER TABLE models_v2 RENAME TO models"
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_datasets_owner_id
            ON datasets(owner_id)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_models_owner_id
            ON models(owner_id)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_models_dataset_id
            ON models(dataset_id)
            """
        )

        connection.execute(
            """
            UPDATE schema_info
            SET version = ?, updated_at = (
                strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            )
            WHERE id = 1
            """,
            (2,),
        )

        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if violations:
            raise RuntimeError(
                "Database migration produced foreign-key violations. "
                "The migration has been rolled back."
            )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.execute("PRAGMA foreign_keys = ON")

    violations = connection.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    if violations:
        raise RuntimeError(
            "Foreign-key verification failed after migration."
        )



def _migrate_v2_to_v3(
    connection: sqlite3.Connection,
    database_path: Path,
) -> None:
    """Add per-session CSRF token hash storage."""
    columns = {
        row["name"]
        for row in connection.execute(
            "PRAGMA table_info(sessions)"
        ).fetchall()
    }

    if "csrf_token_hash" in columns:
        raise RuntimeError(
            "The CSRF session column already exists. "
            "Refusing to modify an inconsistent schema."
        )

    if "sessions" not in {
        row["name"]
        for row in connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()
    }:
        raise RuntimeError(
            "The sessions table is missing. Refusing migration."
        )

    _create_database_backup(connection, database_path)

    try:
        connection.execute("BEGIN IMMEDIATE")

        connection.execute(
            "ALTER TABLE sessions ADD COLUMN csrf_token_hash TEXT"
        )

        connection.execute(
            """
            UPDATE schema_info
            SET version = 3,
                updated_at = (
                    strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                )
            WHERE id = 1
            """
        )

        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if violations:
            raise RuntimeError(
                "Database migration produced foreign-key violations. "
                "The migration has been rolled back."
            )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    violations = connection.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    if violations:
        raise RuntimeError(
            "Foreign-key verification failed after migration."
        )


def _migrate_v3_to_v4(
    connection: sqlite3.Connection,
    database_path: Path,
) -> None:
    """Add persistent authentication rate-limit storage."""
    existing_tables = {
        row["name"]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }

    if "auth_rate_limits" in existing_tables:
        raise RuntimeError(
            "The authentication rate-limit table already exists. "
            "Refusing to modify an inconsistent schema."
        )

    _create_database_backup(connection, database_path)

    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            CREATE TABLE auth_rate_limits (
                scope TEXT NOT NULL
                    CHECK (scope IN ('login', 'register')),
                client_key TEXT NOT NULL,
                window_start INTEGER NOT NULL,
                request_count INTEGER NOT NULL
                    CHECK (request_count >= 0),
                PRIMARY KEY (scope, client_key)
            )
            """
        )
        connection.execute(
            """
            UPDATE schema_info
            SET version = 4,
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            WHERE id = 1
            """
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise

def initialize_database(
    db_path: str | Path | None = None,
) -> Path | None:
    """Initialize the explicitly selected database backend."""
    if db_path is None and os.environ.get("INSIGHT_AI_DATABASE_URL", "").strip():
        from backend.app.postgres_database import initialize_postgres_database

        initialize_postgres_database()
        return None

    path = get_database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = _open_connection(path)

    try:
        existing_tables = {
            row["name"]
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                  AND name NOT LIKE 'sqlite_%'
                """
            ).fetchall()
        }

        if "schema_info" not in existing_tables and existing_tables:
            raise RuntimeError(
                "Database contains existing tables but no recognized "
                "schema metadata. Refusing to modify it."
            )

        if "schema_info" in existing_tables:
            version_row = connection.execute(
                "SELECT version FROM schema_info WHERE id = 1"
            ).fetchone()

            if version_row is None:
                raise RuntimeError(
                    "Database schema metadata is incomplete."
                )

            current_version = version_row["version"]

            if current_version == 1:
                _migrate_v1_to_v2(connection, path)
                _migrate_v2_to_v3(connection, path)
                _migrate_v3_to_v4(connection, path)
            elif current_version == 2:
                _migrate_v2_to_v3(connection, path)
                _migrate_v3_to_v4(connection, path)
            elif current_version == 3:
                _migrate_v3_to_v4(connection, path)
            elif current_version != SCHEMA_VERSION:
                raise RuntimeError(
                    f"Unsupported database schema version: "
                    f"{current_version}. Expected {SCHEMA_VERSION}."
                )

        connection.execute("BEGIN IMMEDIATE")

        for statement in SCHEMA_STATEMENTS:
            connection.execute(statement)

        connection.execute(
            """
            INSERT OR IGNORE INTO schema_info (id, version)
            VALUES (1, ?)
            """,
            (SCHEMA_VERSION,),
        )

        connection.commit()
        return path

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()