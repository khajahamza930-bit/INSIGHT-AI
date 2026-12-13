import sqlite3

import pytest

from backend.app.database import (
    SCHEMA_VERSION,
    _migrate_v1_to_v2,
    _open_connection,
    database_connection,
    initialize_database,
)


def create_user(connection, user_id, email):
    connection.execute(
        """
        INSERT INTO users (id, email, password_hash)
        VALUES (?, ?, ?)
        """,
        (user_id, email, "test-password-hash"),
    )


def create_v1_database(database_path, cross_owner_model=False):
    """Create the original version-1 schema for migration tests."""
    connection = sqlite3.connect(database_path)

    connection.executescript(
        """
        CREATE TABLE schema_info (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            version INTEGER NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (
                strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            )
        );

        INSERT INTO schema_info (id, version) VALUES (1, 1);

        CREATE TABLE users (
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
        );

        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            token_hash TEXT NOT NULL UNIQUE,
            expires_at TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (
                strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            ),
            revoked_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE datasets (
            id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            storage_key TEXT NOT NULL,
            file_type TEXT NOT NULL CHECK (file_type IN ('csv', 'xlsx')),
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
            FOREIGN KEY (owner_id) REFERENCES users(id) ON DELETE RESTRICT
        );

        CREATE TABLE models (
            id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            dataset_id TEXT,
            storage_key TEXT NOT NULL,
            algorithm TEXT,
            task TEXT NOT NULL CHECK (task IN ('classification', 'regression')),
            target_column TEXT,
            metrics_json TEXT,
            created_at TEXT NOT NULL DEFAULT (
                strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            ),
            FOREIGN KEY (owner_id) REFERENCES users(id) ON DELETE RESTRICT,
            FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE SET NULL
        );

        CREATE INDEX idx_sessions_user_id ON sessions(user_id);
        CREATE INDEX idx_sessions_expires_at ON sessions(expires_at);
        CREATE INDEX idx_datasets_owner_id ON datasets(owner_id);
        CREATE INDEX idx_models_owner_id ON models(owner_id);
        CREATE INDEX idx_models_dataset_id ON models(dataset_id);
        """
    )

    create_user(connection, "user-1", "first@example.test")
    create_user(connection, "user-2", "second@example.test")

    connection.execute(
        """
        INSERT INTO sessions (id, user_id, token_hash, expires_at)
        VALUES (?, ?, ?, ?)
        """,
        ("session-1", "user-1", "token-hash-1", "2030-01-01T00:00:00Z"),
    )

    connection.execute(
        """
        INSERT INTO datasets (
            id, owner_id, original_filename, storage_key,
            file_type, size_bytes, row_count, column_count
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "dataset-1",
            "user-1",
            "data.csv",
            "user-1/data.csv",
            "csv",
            100,
            10,
            2,
        ),
    )

    model_owner = "user-2" if cross_owner_model else "user-1"

    connection.execute(
        """
        INSERT INTO models (
            id, owner_id, dataset_id, storage_key,
            algorithm, task, target_column, metrics_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "model-1",
            model_owner,
            "dataset-1",
            f"{model_owner}/model-1.joblib",
            "random_forest",
            "classification",
            "target",
            '{"accuracy": 0.95}',
        ),
    )

    connection.commit()
    connection.close()


def test_initialize_database_creates_all_tables(tmp_path):
    database_path = tmp_path / "insight.db"

    result = initialize_database(database_path)

    assert result == database_path
    assert database_path.exists()

    with database_connection(database_path) as connection:
        tables = {
            row["name"]
            for row in connection.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type = 'table'
                """
            )
        }

        assert {
            "schema_info",
            "users",
            "sessions",
            "datasets",
            "models",
        }.issubset(tables)

        version = connection.execute(
            "SELECT version FROM schema_info WHERE id = 1"
        ).fetchone()

        assert version["version"] == SCHEMA_VERSION


def test_database_initialization_is_idempotent(tmp_path):
    database_path = tmp_path / "insight.db"

    initialize_database(database_path)

    with database_connection(database_path) as connection:
        create_user(connection, "user-1", "hamza@example.test")

    initialize_database(database_path)

    with database_connection(database_path) as connection:
        user = connection.execute(
            "SELECT email FROM users WHERE id = ?",
            ("user-1",),
        ).fetchone()

        assert user["email"] == "hamza@example.test"


def test_email_is_unique_case_insensitively(tmp_path):
    database_path = tmp_path / "insight.db"
    initialize_database(database_path)

    with database_connection(database_path) as connection:
        create_user(connection, "user-1", "person@example.test")

        with pytest.raises(sqlite3.IntegrityError):
            create_user(connection, "user-2", "PERSON@example.test")


def test_sessions_require_an_existing_user(tmp_path):
    database_path = tmp_path / "insight.db"
    initialize_database(database_path)

    with database_connection(database_path) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO sessions (
                    id, user_id, token_hash, expires_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    "session-1",
                    "missing-user",
                    "hashed-token",
                    "2030-01-01T00:00:00Z",
                ),
            )


def test_deleting_user_cascades_to_sessions(tmp_path):
    database_path = tmp_path / "insight.db"
    initialize_database(database_path)

    with database_connection(database_path) as connection:
        create_user(connection, "user-1", "person@example.test")

        connection.execute(
            """
            INSERT INTO sessions (
                id, user_id, token_hash, expires_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                "session-1",
                "user-1",
                "hashed-token",
                "2030-01-01T00:00:00Z",
            ),
        )

        connection.execute(
            "DELETE FROM users WHERE id = ?",
            ("user-1",),
        )

        remaining = connection.execute(
            "SELECT COUNT(*) AS total FROM sessions"
        ).fetchone()["total"]

        assert remaining == 0


def test_unknown_existing_database_is_not_modified(tmp_path):
    database_path = tmp_path / "existing.db"

    connection = sqlite3.connect(database_path)
    connection.execute("CREATE TABLE unrelated (value TEXT)")
    connection.execute(
        "INSERT INTO unrelated (value) VALUES (?)",
        ("preserve-me",),
    )
    connection.commit()
    connection.close()

    with pytest.raises(RuntimeError, match="Refusing to modify"):
        initialize_database(database_path)

    connection = sqlite3.connect(database_path)
    value = connection.execute(
        "SELECT value FROM unrelated"
    ).fetchone()[0]
    connection.close()

    assert value == "preserve-me"


def test_models_cannot_reference_another_users_dataset(tmp_path):
    database_path = tmp_path / "insight.db"
    initialize_database(database_path)

    with database_connection(database_path) as connection:
        create_user(connection, "user-1", "first@example.test")
        create_user(connection, "user-2", "second@example.test")

        connection.execute(
            """
            INSERT INTO datasets (
                id, owner_id, original_filename, storage_key,
                file_type, size_bytes
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("dataset-1", "user-1", "data.csv", "user-1/data.csv", "csv", 100),
        )

        connection.execute(
            """
            INSERT INTO models (
                id, owner_id, dataset_id, storage_key, task
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            ("model-1", "user-1", "dataset-1", "user-1/model-1.joblib", "classification"),
        )

        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO models (
                    id, owner_id, dataset_id, storage_key, task
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                ("model-2", "user-2", "dataset-1", "user-2/model-2.joblib", "classification"),
            )

        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "DELETE FROM datasets WHERE id = ?",
                ("dataset-1",),
            )


def test_v1_migration_preserves_existing_records_and_creates_backup(tmp_path):
    database_path = tmp_path / "insight.db"
    create_v1_database(database_path)

    initialize_database(database_path)

    with database_connection(database_path) as connection:
        version = connection.execute(
            "SELECT version FROM schema_info WHERE id = 1"
        ).fetchone()["version"]

        assert version == 4

        assert connection.execute(
            "SELECT email FROM users WHERE id = 'user-1'"
        ).fetchone()["email"] == "first@example.test"

        assert connection.execute(
            "SELECT token_hash FROM sessions WHERE id = 'session-1'"
        ).fetchone()["token_hash"] == "token-hash-1"

        dataset = connection.execute(
            "SELECT owner_id, row_count FROM datasets WHERE id = 'dataset-1'"
        ).fetchone()

        assert dataset["owner_id"] == "user-1"
        assert dataset["row_count"] == 10

        model = connection.execute(
            """
            SELECT owner_id, dataset_id, algorithm, metrics_json
            FROM models WHERE id = 'model-1'
            """
        ).fetchone()

        assert model["owner_id"] == "user-1"
        assert model["dataset_id"] == "dataset-1"
        assert model["algorithm"] == "random_forest"
        assert model["metrics_json"] == '{"accuracy": 0.95}'

        assert connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall() == []

    backups = sorted(tmp_path.glob("insight.db.backup-*"))
    assert len(backups) == 3

    backup_versions = set()

    for backup_path in backups:
        backup_connection = sqlite3.connect(backup_path)
        backup_version = backup_connection.execute(
            "SELECT version FROM schema_info WHERE id = 1"
        ).fetchone()[0]
        backup_integrity = backup_connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]
        backup_connection.close()

        assert backup_integrity == "ok"
        backup_versions.add(backup_version)

    assert backup_versions == {1, 2, 3}


def test_v1_migration_rejects_cross_owner_model_and_rolls_back(tmp_path):
    database_path = tmp_path / "insight.db"
    create_v1_database(database_path, cross_owner_model=True)

    with pytest.raises(RuntimeError, match="foreign-key violations"):
        initialize_database(database_path)

    connection = sqlite3.connect(database_path)

    version = connection.execute(
        "SELECT version FROM schema_info WHERE id = 1"
    ).fetchone()[0]

    model_owner = connection.execute(
        "SELECT owner_id FROM models WHERE id = 'model-1'"
    ).fetchone()[0]

    dataset_owner = connection.execute(
        "SELECT owner_id FROM datasets WHERE id = 'dataset-1'"
    ).fetchone()[0]

    connection.close()

    assert version == 1
    assert model_owner == "user-2"
    assert dataset_owner == "user-1"
    assert list(tmp_path.glob("insight.db.backup-*"))


def test_v1_migration_preserves_models_without_dataset(tmp_path):
    database_path = tmp_path / "insight.db"
    create_v1_database(database_path)

    connection = sqlite3.connect(database_path)
    connection.execute(
        "UPDATE models SET dataset_id = NULL WHERE id = 'model-1'"
    )
    connection.commit()
    connection.close()

    initialize_database(database_path)

    with database_connection(database_path) as connection:
        model = connection.execute(
            "SELECT dataset_id FROM models WHERE id = 'model-1'"
        ).fetchone()

        assert model["dataset_id"] is None
        assert connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall() == []


def test_future_schema_version_is_rejected(tmp_path):
    database_path = tmp_path / "insight.db"
    initialize_database(database_path)

    with database_connection(database_path) as connection:
        connection.execute(
            "UPDATE schema_info SET version = ? WHERE id = 1",
            (SCHEMA_VERSION + 1,),
        )

    with pytest.raises(RuntimeError, match="Unsupported database schema version"):
        initialize_database(database_path)

def create_v2_database(database_path):
    """Create a genuine version-2 database for migration tests."""
    create_v1_database(database_path)

    connection = _open_connection(database_path)
    try:
        _migrate_v1_to_v2(connection, database_path)
    finally:
        connection.close()


def test_v2_migration_preserves_records_and_creates_backup(tmp_path):
    database_path = tmp_path / "insight.db"
    create_v2_database(database_path)

    initialize_database(database_path)

    with database_connection(database_path) as connection:
        version = connection.execute(
            "SELECT version FROM schema_info WHERE id = 1"
        ).fetchone()["version"]

        assert version == 4

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(sessions)"
            ).fetchall()
        }
        assert "csrf_token_hash" in columns

        session = connection.execute(
            """
            SELECT user_id, token_hash, csrf_token_hash
            FROM sessions
            WHERE id = 'session-1'
            """
        ).fetchone()

        assert session["user_id"] == "user-1"
        assert session["token_hash"] == "token-hash-1"
        assert session["csrf_token_hash"] is None

        assert connection.execute(
            "SELECT COUNT(*) FROM datasets"
        ).fetchone()[0] == 1

        assert connection.execute(
            "SELECT COUNT(*) FROM models"
        ).fetchone()[0] == 1

        assert connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall() == []

    backups = sorted(tmp_path.glob("insight.db.backup-*"))
    assert len(backups) == 3

    backup_versions = []
    for backup_path in backups:
        backup_connection = sqlite3.connect(backup_path)
        backup_versions.append(
            backup_connection.execute(
                "SELECT version FROM schema_info WHERE id = 1"
            ).fetchone()[0]
        )
        assert backup_connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok"
        backup_connection.close()

    assert set(backup_versions) == {1, 2, 3}


def test_v2_migration_refuses_existing_csrf_column(tmp_path):
    database_path = tmp_path / "insight.db"
    create_v2_database(database_path)

    with database_connection(database_path) as connection:
        connection.execute(
            "ALTER TABLE sessions ADD COLUMN csrf_token_hash TEXT"
        )

    with pytest.raises(RuntimeError, match="already exists"):
        initialize_database(database_path)

    with database_connection(database_path) as connection:
        version = connection.execute(
            "SELECT version FROM schema_info WHERE id = 1"
        ).fetchone()["version"]

        assert version == 2
        assert connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok"

def test_v3_migration_adds_rate_limit_table_and_creates_backup(tmp_path):
    database_path = tmp_path / "insight.db"
    initialize_database(database_path)

    with database_connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO users (id, email, password_hash)
            VALUES (?, ?, ?)
            """,
            ("user-v3", "v3@example.test", "test-password-hash"),
        )
        connection.execute("DROP TABLE auth_rate_limits")
        connection.execute(
            "UPDATE schema_info SET version = 3 WHERE id = 1"
        )

    initialize_database(database_path)

    with database_connection(database_path) as connection:
        version = connection.execute(
            "SELECT version FROM schema_info WHERE id = 1"
        ).fetchone()["version"]

        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

        user = connection.execute(
            "SELECT email FROM users WHERE id = 'user-v3'"
        ).fetchone()

        assert version == 4
        assert "auth_rate_limits" in tables
        assert user["email"] == "v3@example.test"
        assert connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok"
        assert connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall() == []

    backups = list(tmp_path.glob("insight.db.backup-*"))
    assert len(backups) == 1

    backup_connection = sqlite3.connect(backups[0])
    try:
        assert backup_connection.execute(
            "SELECT version FROM schema_info WHERE id = 1"
        ).fetchone()[0] == 3
        assert backup_connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok"
    finally:
        backup_connection.close()

def test_fresh_database_includes_csrf_session_column(tmp_path):
    database_path = tmp_path / "fresh.db"

    initialize_database(database_path)

    with database_connection(database_path) as connection:
        version = connection.execute(
            "SELECT version FROM schema_info WHERE id = 1"
        ).fetchone()["version"]

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(sessions)"
            ).fetchall()
        }

        assert version == SCHEMA_VERSION == 4
        assert "csrf_token_hash" in columns
        assert connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok"
        assert connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall() == []
