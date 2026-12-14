import hashlib
import hmac
import io
import json
import math
import os
import secrets
import stat
import zipfile
from pathlib import Path
from uuid import UUID, uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from backend.app.database import DATA_DIR, database_connection
from backend.app.services.dataset_service import load_dataset
from backend.app.services import storage_service


MODEL_DIR = DATA_DIR / "models"


class ModelArtifactError(RuntimeError):
    """Raised when a saved model artifact cannot be safely used."""


class ModelPredictionError(RuntimeError):
    """Raised when a saved model fails during prediction."""


def _model_storage_key(owner_id: str, model_id: str) -> str:
    """Build the only permitted storage key for a model."""
    filename = f"{model_id}.joblib"
    if storage_service.is_r2_enabled():
        return f"models/{owner_id}/{filename}"
    return filename


def _validate_model_storage_key(
    storage_key: str,
    owner_id: str,
    model_id: str,
) -> str:
    expected = _model_storage_key(owner_id, model_id)
    if not isinstance(storage_key, str) or storage_key != expected:
        raise FileNotFoundError("Model storage record is invalid.")
    return expected


def _save_model_artifact(
    artifact: dict,
    owner_id: str,
    model_id: str,
) -> str:
    """Save a model locally or as an R2 object and return its storage key."""
    storage_key = _model_storage_key(owner_id, model_id)

    if storage_service.is_r2_enabled():
        output = io.BytesIO()
        joblib.dump(artifact, output)
        storage_service.put_object(
            storage_key,
            output.getvalue(),
            "application/octet-stream",
        )
    else:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, MODEL_DIR / storage_key)

    return storage_key


def _load_model_artifact(
    storage_key: str,
    owner_id: str,
    model_id: str,
):
    """Load an owned model artifact without permitting arbitrary paths."""
    storage_key = _validate_model_storage_key(
        storage_key,
        owner_id,
        model_id,
    )

    if storage_service.is_r2_enabled():
        try:
            content = storage_service.get_object(storage_key)
        except Exception as exc:
            raise FileNotFoundError("Trained model was not found.") from exc
        if not content:
            raise FileNotFoundError("Trained model was not found.")
        return joblib.load(io.BytesIO(content))

    artifact_path = MODEL_DIR / storage_key
    try:
        artifact_path.resolve().relative_to(MODEL_DIR.resolve())
    except (ValueError, OSError, RuntimeError) as exc:
        raise FileNotFoundError("Model storage record is invalid.") from exc

    if not artifact_path.is_file():
        raise FileNotFoundError("Trained model was not found.")

    return joblib.load(artifact_path)


def _read_model_artifact_bytes(
    storage_key: str,
    owner_id: str,
    model_id: str,
) -> bytes:
    """Read an owned model artifact as bytes for downloads and packages."""
    storage_key = _validate_model_storage_key(
        storage_key,
        owner_id,
        model_id,
    )

    if storage_service.is_r2_enabled():
        try:
            content = storage_service.get_object(storage_key)
        except Exception as exc:
            raise FileNotFoundError("Trained model was not found.") from exc
        if not content:
            raise FileNotFoundError("Trained model was not found.")
        return content

    artifact_path = MODEL_DIR / storage_key
    try:
        artifact_path.resolve().relative_to(MODEL_DIR.resolve())
    except (ValueError, OSError, RuntimeError) as exc:
        raise FileNotFoundError("Model storage record is invalid.") from exc

    if not artifact_path.is_file():
        raise FileNotFoundError("Trained model was not found.")
    return artifact_path.read_bytes()


def _delete_model_artifact(storage_key: str) -> None:
    """Best-effort cleanup after a failed database insert."""
    try:
        if storage_service.is_r2_enabled():
            storage_service.delete_object(storage_key)
        else:
            (MODEL_DIR / storage_key).unlink(missing_ok=True)
    except Exception:
        pass


def _detect_task(target: pd.Series) -> str:
    if (
        not pd.api.types.is_numeric_dtype(target)
        or pd.api.types.is_bool_dtype(target)
    ):
        return "classification"

    if (
        pd.api.types.is_integer_dtype(target)
        and target.nunique() <= 10
    ):
        return "classification"

    return "regression"


def _extract_feature_importance(pipeline: Pipeline, limit: int = 15) -> list[dict]:
    """Return normalized importance scores for transformed model features."""
    estimator = pipeline.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        scores = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_, dtype=float)
        scores = (
            np.abs(coefficients)
            if coefficients.ndim == 1
            else np.mean(np.abs(coefficients), axis=0)
        )
    else:
        return []

    try:
        feature_names = (
            pipeline.named_steps["preprocessing"].get_feature_names_out()
        )
    except (AttributeError, ValueError):
        return []

    if len(feature_names) != len(scores):
        return []

    scores = np.abs(scores)
    if not np.isfinite(scores).all():
        return []

    total = float(scores.sum())
    if total <= 0:
        return []

    ranked = sorted(
        zip(feature_names, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:limit]

    return [
        {
            "feature": str(name),
            "importance": round(float(score), 6),
            "percentage": round(float(score) / total * 100, 2),
        }
        for name, score in ranked
    ]


def train_model(
    dataset_id: str,
    target_column: str,
    owner_id: str,
    task: str = "auto",
    algorithm: str = "random_forest",
) -> dict:
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("A valid model owner is required.")

    dataframe = load_dataset(dataset_id, owner_id)

    if not target_column or target_column not in dataframe.columns:
        raise ValueError("The selected target column does not exist.")

    if dataframe.columns.duplicated().any():
        raise ValueError("Duplicate column names must be resolved before training.")

    dataframe = dataframe.dropna(subset=[target_column]).copy()

    if dataframe.empty:
        raise ValueError("The selected target column contains no usable values.")

    selected_task = _detect_task(dataframe[target_column]) if task == "auto" else task

    if selected_task not in {"classification", "regression"}:
        raise ValueError("Task must be auto, classification, or regression.")

    supported_algorithms = {
        "classification": {
            "random_forest",
            "decision_tree",
            "logistic_regression",
        },
        "regression": {
            "random_forest",
            "decision_tree",
            "linear_regression",
        },
    }

    if algorithm not in supported_algorithms[selected_task]:
        raise ValueError(
            f"Algorithm '{algorithm}' is not supported for {selected_task}."
        )

    if selected_task == "regression":
        numeric_target = pd.to_numeric(
            dataframe[target_column],
            errors="coerce",
        )
        valid_rows = np.isfinite(numeric_target.to_numpy(dtype=float))
        dataframe = dataframe.loc[valid_rows].copy()
        y = numeric_target.loc[valid_rows].astype(float)
    else:
        y = dataframe[target_column].astype(str)

    if len(dataframe) < 5:
        raise ValueError("At least 5 usable rows are required for training.")

    features = dataframe.drop(columns=[target_column])
    features = features.dropna(axis=1, how="all")

    if features.empty:
        raise ValueError("At least one usable feature column is required.")

    for column in features.columns:
        if (
            pd.api.types.is_object_dtype(features[column])
            or isinstance(features[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(features[column])
            or pd.api.types.is_datetime64_any_dtype(features[column])
        ):
            features[column] = features[column].map(
                lambda value: str(value) if pd.notna(value) else np.nan
            )

    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.dropna(axis=1, how="all")

    if features.empty:
        raise ValueError("At least one usable feature column is required.")

    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = [
        column for column in features.columns
        if column not in numeric_columns
    ]

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessing = ColumnTransformer(transformers=transformers)

    if selected_task == "classification":
        class_counts = y.value_counts()

        if len(class_counts) < 2:
            raise ValueError("Classification requires at least two target classes.")

        if class_counts.min() < 2:
            raise ValueError(
                "Every target class must contain at least two rows."
            )

        test_count = max(
            2,
            len(class_counts),
            math.ceil(len(features) * 0.2),
        )

        if test_count > len(features) - len(class_counts):
            raise ValueError(
                "Not enough rows to create a stratified training and test split."
            )

        if algorithm == "random_forest":
            estimator = RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight=None,
                n_jobs=-1,
            )
        elif algorithm == "decision_tree":
            estimator = DecisionTreeClassifier(random_state=42)
        else:
            estimator = LogisticRegression(
                max_iter=1000,
                random_state=42,
            )

        stratify = y

    else:
        if y.nunique() < 2:
            raise ValueError("Regression requires at least two distinct target values.")

        test_count = max(2, math.ceil(len(features) * 0.2))

        if test_count > len(features) - 2:
            raise ValueError("Not enough rows for a training and test split.")

        if algorithm == "random_forest":
            estimator = RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            )
        elif algorithm == "decision_tree":
            estimator = DecisionTreeRegressor(random_state=42)
        else:
            estimator = LinearRegression()

        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        y,
        test_size=test_count,
        random_state=42,
        stratify=stratify,
    )

    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("model", estimator),
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    feature_importance = _extract_feature_importance(pipeline)

    evaluation = {
        "sample_size": (
            "limited" if len(y_test) < 10
            else "small" if len(y_test) < 30
            else "larger"
        ),
        "evaluation_rows": int(len(y_test)),
        "evaluation_coverage": round(
            len(y_test) / len(dataframe) * 100,
            1,
        ),
    }
    if selected_task == "classification":
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "f1_weighted": round(
                float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
                4,
            ),
        }
        test_class_counts = y_test.value_counts()
        majority_class = y_train.value_counts().idxmax()
        baseline_predictions = np.full(len(y_test), majority_class)
        baseline_accuracy = float(
            accuracy_score(y_test, baseline_predictions)
        )
        model_accuracy = float(accuracy_score(y_test, predictions))
        minority_class_share = (
            float(test_class_counts.min()) / len(y_test) * 100
        )

        class_labels = pipeline.named_steps["model"].classes_
        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=class_labels,
        ).tolist()

        precision, recall, class_f1, support = precision_recall_fscore_support(
            y_test,
            predictions,
            labels=class_labels,
            zero_division=0,
        )
        per_class_metrics = [
            {
                "label": str(label),
                "precision": round(float(class_precision), 4),
                "recall": round(float(class_recall), 4),
                "f1_score": round(float(class_score), 4),
                "support": int(class_support),
            }
            for label, class_precision, class_recall, class_score, class_support
            in zip(class_labels, precision, recall, class_f1, support)
        ]

        evaluation.update({
            "baseline_name": "majority_class",
            "baseline_value": round(baseline_accuracy, 4),
            "model_value": round(model_accuracy, 4),
            "beats_baseline": bool(model_accuracy > baseline_accuracy),
            "class_distribution": [
                {
                    "label": str(label),
                    "count": int(count),
                    "percentage": round(float(count) / len(y_test) * 100, 1),
                }
                for label, count in test_class_counts.items()
            ],
            "minority_class_share": round(minority_class_share, 1),
            "class_imbalance_warning": minority_class_share < 10,
            "confusion_matrix": {
                "labels": [str(value) for value in class_labels],
                "matrix": matrix,
            },
            "per_class_metrics": per_class_metrics,
        })
        classes = [str(value) for value in pipeline.named_steps["model"].classes_]
    else:
        metrics = {
            "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
            "rmse": round(
                float(np.sqrt(mean_squared_error(y_test, predictions))),
                4,
            ),
            "r2": round(float(r2_score(y_test, predictions)), 4),
        }
        baseline_prediction = float(y_train.mean())
        baseline_predictions = np.full(
            len(y_test),
            baseline_prediction,
            dtype=float,
        )
        baseline_mae = float(
            mean_absolute_error(y_test, baseline_predictions)
        )
        model_mae = float(mean_absolute_error(y_test, predictions))

        evaluation.update({
            "baseline_name": "training_mean",
            "baseline_value": round(baseline_mae, 4),
            "model_value": round(model_mae, 4),
            "beats_baseline": bool(model_mae < baseline_mae),
        })
        classes = []

    model_id = str(uuid4())

    artifact = {
        "model": pipeline,
        "model_id": model_id,
        "dataset_id": dataset_id,
        "target_column": target_column,
        "task": selected_task,
        "feature_columns": features.columns.tolist(),
        "classes": classes,
    }

    storage_key = _model_storage_key(owner_id, model_id)
    artifact_created = False
    try:
        storage_key = _save_model_artifact(
            artifact,
            owner_id,
            model_id,
        )
        artifact_created = True

        with database_connection() as connection:
            connection.execute(
                """
                INSERT INTO models (
                    id, owner_id, dataset_id, storage_key,
                    algorithm, task, target_column, metrics_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_id,
                    owner_id,
                    dataset_id,
                    storage_key,
                    type(estimator).__name__,
                    selected_task,
                    target_column,
                    json.dumps(metrics),
                ),
            )
    except Exception:
        if artifact_created:
            _delete_model_artifact(storage_key)
        raise

    return {
        "model_id": model_id,
        "dataset_id": dataset_id,
        "target_column": target_column,
        "task": selected_task,
        "algorithm": algorithm,
        "feature_columns": features.columns.tolist(),
        "feature_importance": feature_importance,
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "metrics": metrics,
        "evaluation": evaluation,
        "classes": classes,
    }

def predict_model(
    model_id: str,
    rows: list[dict],
    owner_id: str,
) -> dict:
    """Generate predictions using a model owned by the current user."""
    try:
        normalized_id = str(UUID(model_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid model ID.") from exc

    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("A valid model owner is required.")

    with database_connection() as connection:
        record = connection.execute(
            """
            SELECT storage_key, dataset_id, task, target_column
            FROM models
            WHERE id = ? AND owner_id = ?
            """,
            (normalized_id, owner_id),
        ).fetchone()

    if record is None:
        raise FileNotFoundError("Trained model was not found.")

    storage_key = record["storage_key"]
    _validate_model_storage_key(
        storage_key,
        owner_id,
        normalized_id,
    )

    if not rows:
        raise ValueError("At least one prediction row is required.")

    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Each prediction row must be an object.")

    try:
        artifact = _load_model_artifact(
            storage_key,
            owner_id,
            normalized_id,
        )
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ModelArtifactError(
            "Saved model artifact is unavailable or invalid."
        ) from exc

    if not isinstance(artifact, dict):
        raise ModelArtifactError(
            "Saved model artifact is unavailable or invalid."
        )

    feature_columns = artifact.get("feature_columns")
    model = artifact.get("model")
    artifact_task = artifact.get("task")
    artifact_target = artifact.get("target_column")

    if (
        artifact.get("model_id") != normalized_id
        or not isinstance(artifact_task, str)
        or artifact_task not in {"classification", "regression"}
        or artifact_task != record["task"]
        or (
            record["dataset_id"] is not None
            and artifact.get("dataset_id") != record["dataset_id"]
        )
        or (
            record["target_column"] is not None
            and artifact_target != record["target_column"]
        )
        or not isinstance(artifact_target, str)
        or not artifact_target.strip()
        or not isinstance(feature_columns, list)
        or not feature_columns
        or any(
            not isinstance(column, str) or not column.strip()
            for column in feature_columns
        )
        or len(feature_columns) != len(set(feature_columns))
        or not callable(getattr(model, "predict", None))
    ):
        raise ModelArtifactError(
            "Saved model artifact is unavailable or invalid."
        )

    features = pd.DataFrame(rows)
    missing_columns = [
        column for column in feature_columns
        if column not in features.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required feature columns: "
            + ", ".join(missing_columns)
        )

    # Ignore extra input fields and preserve the training feature order.
    features = features.loc[:, feature_columns]
    features = features.replace([np.inf, -np.inf], np.nan)
    try:
        prediction_values = np.asarray(model.predict(features))

        if (
            prediction_values.ndim != 1
            or len(prediction_values) != len(rows)
        ):
            raise ValueError("Model returned an invalid prediction shape.")

        predictions = prediction_values.tolist()
    except Exception as exc:
        raise ModelPredictionError(
            "Prediction could not be generated."
        ) from exc
    return {
        "model_id": normalized_id,
        "task": artifact["task"],
        "count": len(predictions),
        "predictions": predictions,
        "classes": artifact.get("classes", []),
    }



def get_model_metadata(owner_id: str, model_id: str) -> dict:
    """Return saved model metadata belonging to the authenticated owner."""
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("A valid model owner is required.")

    try:
        normalized_id = str(UUID(model_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid model ID.") from exc

    with database_connection() as connection:
        record = connection.execute(
            """
            SELECT
                m.id AS model_id,
                m.dataset_id,
                d.original_filename AS dataset_filename,
                m.storage_key,
                m.algorithm,
                m.task,
                m.target_column,
                m.metrics_json,
                m.created_at
            FROM models AS m
            LEFT JOIN datasets AS d
                ON d.id = m.dataset_id
                AND d.owner_id = m.owner_id
            WHERE m.id = ? AND m.owner_id = ?
            """,
            (normalized_id, owner_id),
        ).fetchone()

    if record is None:
        raise FileNotFoundError("Trained model was not found.")

    try:
        metrics = (
            json.loads(record["metrics_json"])
            if record["metrics_json"]
            else None
        )
    except (TypeError, ValueError):
        metrics = None

    return {
        "model_id": record["model_id"],
        "dataset_id": record["dataset_id"],
        "dataset_filename": record["dataset_filename"],
        "algorithm": record["algorithm"],
        "task": record["task"],
        "target_column": record["target_column"],
        "metrics": metrics,
        "created_at": record["created_at"],
        "artifact_format": "joblib",
    }


def get_model_export(owner_id: str, model_id: str) -> dict:
    """Resolve an owned model artifact safely for downloading."""
    metadata = get_model_metadata(owner_id, model_id)

    with database_connection() as connection:
        record = connection.execute(
            """
            SELECT storage_key
            FROM models
            WHERE id = ? AND owner_id = ?
            """,
            (metadata["model_id"], owner_id),
        ).fetchone()

    if record is None:
        raise FileNotFoundError("Trained model was not found.")

    storage_key = _validate_model_storage_key(
        record["storage_key"],
        owner_id,
        metadata["model_id"],
    )

    if storage_service.is_r2_enabled():
        content = _read_model_artifact_bytes(
            storage_key,
            owner_id,
            metadata["model_id"],
        )
        return {
            "content": content,
            "filename": f"model-{metadata['model_id']}.joblib",
            "metadata": metadata,
        }

    artifact_path = MODEL_DIR / storage_key
    try:
        artifact_path.resolve().relative_to(MODEL_DIR.resolve())
    except (ValueError, OSError, RuntimeError) as exc:
        raise FileNotFoundError("Model storage record is invalid.") from exc

    if not artifact_path.is_file():
        raise FileNotFoundError("Trained model was not found.")

    return {
        "path": artifact_path,
        "filename": f"model-{metadata['model_id']}.joblib",
        "metadata": metadata,
    }


def list_models(owner_id: str) -> list[dict]:
    """Return saved model metadata belonging only to one account."""
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("A valid model owner is required.")

    with database_connection() as connection:
        records = connection.execute(
            """
            SELECT
                m.id AS model_id,
                m.dataset_id,
                d.original_filename AS dataset_filename,
                m.algorithm,
                m.task,
                m.target_column,
                m.metrics_json,
                m.created_at
            FROM models AS m
            LEFT JOIN datasets AS d
                ON d.id = m.dataset_id
                AND d.owner_id = m.owner_id
            WHERE m.owner_id = ?
            ORDER BY m.created_at DESC, m.id DESC
            """,
            (owner_id,),
        ).fetchall()

    models = []
    for record in records:
        try:
            metrics = (
                json.loads(record["metrics_json"])
                if record["metrics_json"]
                else None
            )
        except (TypeError, ValueError):
            metrics = None

        models.append(
            {
                "model_id": record["model_id"],
                "dataset_id": record["dataset_id"],
                "dataset_filename": record["dataset_filename"],
                "algorithm": record["algorithm"],
                "task": record["task"],
                "target_column": record["target_column"],
                "metrics": metrics,
                "created_at": record["created_at"],
            }
        )

    return models



def compare_models(owner_id: str, model_ids: list[str]) -> dict:
    """Compare compatible saved models owned by one account."""
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("A valid model owner is required.")

    if not isinstance(model_ids, list) or not 2 <= len(model_ids) <= 4:
        raise ValueError("Select between 2 and 4 models to compare.")

    try:
        normalized_ids = [str(UUID(model_id)) for model_id in model_ids]
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("One or more selected model IDs are invalid.") from exc

    if len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("Choose each model only once.")

    placeholders = ",".join("?" for _ in normalized_ids)
    with database_connection() as connection:
        records = connection.execute(
            f"""
            SELECT
                m.id AS model_id,
                m.dataset_id,
                d.original_filename AS dataset_filename,
                m.algorithm,
                m.task,
                m.target_column,
                m.metrics_json,
                m.created_at
            FROM models AS m
            LEFT JOIN datasets AS d
                ON d.id = m.dataset_id
                AND d.owner_id = m.owner_id
            WHERE m.owner_id = ?
                AND m.id IN ({placeholders})
            """,
            [owner_id, *normalized_ids],
        ).fetchall()

    if len(records) != len(normalized_ids):
        raise ValueError("One or more selected models are unavailable.")

    by_id = {record["model_id"]: record for record in records}
    ordered_records = [by_id[model_id] for model_id in normalized_ids]

    first = ordered_records[0]
    compatibility = (
        first["dataset_id"],
        first["target_column"],
        first["task"],
    )

    if not first["dataset_id"] or first["task"] not in {
        "classification",
        "regression",
    }:
        raise ValueError("These models do not have comparable evaluation data.")

    required_metrics = (
        ("accuracy", "f1_weighted")
        if first["task"] == "classification"
        else ("mae", "rmse", "r2")
    )

    compared = []
    for record in ordered_records:
        if (
            record["dataset_id"],
            record["target_column"],
            record["task"],
        ) != compatibility:
            raise ValueError(
                "Models must use the same dataset, target column and task."
            )

        try:
            metrics = json.loads(record["metrics_json"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "A selected model has invalid evaluation metrics."
            ) from exc

        if not isinstance(metrics, dict):
            raise ValueError("A selected model has invalid evaluation metrics.")

        safe_metrics = {}
        for metric in required_metrics:
            value = metrics.get(metric)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    "A selected model has incomplete or invalid metrics."
                )
            safe_metrics[metric] = value

        compared.append(
            {
                "model_id": record["model_id"],
                "algorithm": record["algorithm"],
                "created_at": record["created_at"],
                "metrics": safe_metrics,
            }
        )

    return {
        "dataset_id": first["dataset_id"],
        "dataset_filename": first["dataset_filename"],
        "target_column": first["target_column"],
        "task": first["task"],
        "models": compared,
    }


# Signed model-package format. Only packages signed with this deployment's
# dedicated key are accepted; joblib/pickle is never treated as universally safe.
MODEL_PACKAGE_VERSION = 1
MODEL_PACKAGE_MAX_BYTES = 100 * 1024 * 1024
MODEL_PACKAGE_MAX_RATIO = 100
MODEL_PACKAGE_FILES = {
    "metadata.json",
    "model.joblib",
    "signature.json",
}
MODEL_PACKAGE_ALGORITHMS = {
    "classification": {
        "RandomForestClassifier",
        "DecisionTreeClassifier",
        "LogisticRegression",
    },
    "regression": {
        "RandomForestRegressor",
        "DecisionTreeRegressor",
        "LinearRegression",
    },
}


def _get_model_package_signing_key() -> bytes:
    """Return a stable, dedicated signing key for model packages."""
    configured = os.environ.get("INSIGHT_AI_MODEL_SIGNING_KEY")
    if configured:
        key = configured.encode("utf-8")
        if len(key) < 32:
            raise ValueError(
                "INSIGHT_AI_MODEL_SIGNING_KEY must contain at least 32 bytes."
            )
        return key

    key_path = DATA_DIR / "model_signing.key"
    key_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        descriptor = os.open(
            key_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        pass
    else:
        try:
            with os.fdopen(descriptor, "wb") as key_file:
                key_file.write(secrets.token_bytes(32))
        except Exception:
            key_path.unlink(missing_ok=True)
            raise

    try:
        key = key_path.read_bytes()
    except OSError as exc:
        raise ValueError("Model package signing key is unavailable.") from exc

    if len(key) != 32:
        raise ValueError("Model package signing key is invalid.")

    if os.name != "nt":
        try:
            key_path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass

    return key


def _canonical_package_metadata(metadata: dict) -> bytes:
    return json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _package_signature(metadata: dict, key: bytes) -> str:
    payload = _canonical_package_metadata(metadata)
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def export_model_package(owner_id: str, model_id: str) -> dict:
    """Build a signed .insightmodel ZIP package for an owned saved model."""
    export = get_model_export(owner_id=owner_id, model_id=model_id)
    model_bytes = (
        export["content"]
        if "content" in export
        else Path(export["path"]).read_bytes()
    )

    if len(model_bytes) > MODEL_PACKAGE_MAX_BYTES:
        raise ValueError("Model artifact is too large to export.")

    metadata = {
        "package_version": MODEL_PACKAGE_VERSION,
        "model_id": export["metadata"]["model_id"],
        "algorithm": export["metadata"]["algorithm"],
        "task": export["metadata"]["task"],
        "target_column": export["metadata"]["target_column"],
        "dataset_filename": export["metadata"].get("dataset_filename"),
        "metrics": export["metadata"].get("metrics", {}),
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
    }

    signature = {
        "algorithm": "HMAC-SHA256",
        "value": _package_signature(
            metadata,
            _get_model_package_signing_key(),
        ),
    }

    output = io.BytesIO()
    with zipfile.ZipFile(
        output,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        archive.writestr(
            "metadata.json",
            _canonical_package_metadata(metadata),
        )
        archive.writestr("model.joblib", model_bytes)
        archive.writestr(
            "signature.json",
            json.dumps(signature, sort_keys=True, separators=(",", ":")),
        )

    return {
        "content": output.getvalue(),
        "filename": f"insight-ai-model-{metadata['model_id']}.insightmodel",
        "metadata": metadata,
    }


def _read_model_package(package_bytes: bytes) -> tuple[dict, bytes]:
    """Validate ZIP structure, bounded sizes, digest, and signature."""
    if not isinstance(package_bytes, bytes) or not package_bytes:
        raise ValueError("A valid .insightmodel package is required.")

    if len(package_bytes) > MODEL_PACKAGE_MAX_BYTES:
        raise ValueError("Model package exceeds the 100 MB upload limit.")

    try:
        archive_buffer = io.BytesIO(package_bytes)
        with zipfile.ZipFile(archive_buffer, "r") as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]

            if (
                len(entries) != 3
                or len(names) != len(set(names))
                or set(names) != MODEL_PACKAGE_FILES
            ):
                raise ValueError("Model package contains an invalid file layout.")

            for entry in entries:
                mode = entry.external_attr >> 16
                if (
                    entry.is_dir()
                    or bool(entry.flag_bits & 0x1)
                    or (stat.S_ISLNK(mode))
                    or entry.file_size > MODEL_PACKAGE_MAX_BYTES
                    or entry.compress_size > MODEL_PACKAGE_MAX_BYTES
                    or (
                        entry.file_size > 0
                        and (
                            entry.compress_size == 0
                            or entry.file_size / entry.compress_size
                            > MODEL_PACKAGE_MAX_RATIO
                        )
                    )
                ):
                    raise ValueError("Model package contains an unsafe archive entry.")

            total_size = sum(entry.file_size for entry in entries)
            if total_size > MODEL_PACKAGE_MAX_BYTES:
                raise ValueError("Model package expands beyond the allowed size.")

            bad_file = archive.testzip()
            if bad_file is not None:
                raise ValueError("Model package failed its ZIP integrity check.")

            metadata_bytes = archive.read("metadata.json")
            model_bytes = archive.read("model.joblib")
            signature_bytes = archive.read("signature.json")

    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        raise ValueError("The uploaded file is not a valid model package.") from exc

    try:
        metadata = json.loads(
            metadata_bytes.decode("utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError("Invalid JSON numeric value.")
            ),
        )
        signature = json.loads(signature_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("Model package metadata or signature is invalid.") from exc

    if not isinstance(metadata, dict) or not isinstance(signature, dict):
        raise ValueError("Model package metadata or signature is invalid.")

    expected_keys = {
        "package_version",
        "model_id",
        "algorithm",
        "task",
        "target_column",
        "dataset_filename",
        "metrics",
        "model_sha256",
    }
    if set(metadata) != expected_keys:
        raise ValueError("Model package metadata fields are invalid.")

    if (
        set(signature) != {"algorithm", "value"}
        or metadata["package_version"] != MODEL_PACKAGE_VERSION
        or not isinstance(metadata["task"], str)
        or metadata["task"] not in {"classification", "regression"}
        or not isinstance(metadata["model_id"], str)
        or not isinstance(metadata["algorithm"], str)
        or metadata["algorithm"] not in MODEL_PACKAGE_ALGORITHMS.get(
            metadata["task"], set()
        )
        or not isinstance(metadata["target_column"], str)
        or not metadata["target_column"].strip()
        or (
            metadata["dataset_filename"] is not None
            and not isinstance(metadata["dataset_filename"], str)
        )
        or not isinstance(metadata["metrics"], dict)
        or not isinstance(metadata["model_sha256"], str)
        or len(metadata["model_sha256"]) != 64
        or signature.get("algorithm") != "HMAC-SHA256"
        or not isinstance(signature.get("value"), str)
    ):
        raise ValueError("Model package metadata fields are invalid.")

    try:
        UUID(metadata["model_id"])
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Model package model ID is invalid.") from exc

    try:
        json.dumps(metadata["metrics"], allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Model package metrics are invalid.") from exc

    actual_digest = hashlib.sha256(model_bytes).hexdigest()
    if not hmac.compare_digest(actual_digest, metadata["model_sha256"]):
        raise ValueError("Model package artifact integrity check failed.")

    expected_signature = _package_signature(
        metadata,
        _get_model_package_signing_key(),
    )
    if not hmac.compare_digest(expected_signature, signature["value"]):
        raise ValueError("Model package signature is invalid or untrusted.")

    return metadata, model_bytes


def import_model_package(owner_id: str, package_bytes: bytes) -> dict:
    """Verify and import a trusted package into the current user's account."""
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("A valid model owner is required.")

    metadata, model_bytes = _read_model_package(package_bytes)

    # Critical trust boundary: never deserialize before digest and HMAC checks.
    try:
        artifact = joblib.load(io.BytesIO(model_bytes))
    except Exception as exc:
        raise ValueError("The signed model artifact could not be loaded.") from exc

    if not isinstance(artifact, dict):
        raise ValueError("The signed model artifact is invalid.")

    feature_columns = artifact.get("feature_columns")
    model = artifact.get("model")

    if (
        artifact.get("model_id") != metadata["model_id"]
        or artifact.get("task") != metadata["task"]
        or artifact.get("target_column") != metadata["target_column"]
        or not isinstance(feature_columns, list)
        or not feature_columns
        or any(
            not isinstance(column, str) or not column.strip()
            for column in feature_columns
        )
        or len(feature_columns) != len(set(feature_columns))
        or not callable(getattr(model, "predict", None))
        or not isinstance(artifact.get("classes", []), list)
    ):
        raise ValueError("The signed model artifact does not match its metadata.")

    imported_id = str(uuid4())
    artifact["model_id"] = imported_id
    artifact["dataset_id"] = None

    storage_key = _model_storage_key(owner_id, imported_id)
    artifact_created = False

    try:
        storage_key = _save_model_artifact(
            artifact,
            owner_id,
            imported_id,
        )
        artifact_created = True

        with database_connection() as connection:
            connection.execute(
                """
                INSERT INTO models (
                    id, owner_id, dataset_id, storage_key,
                    algorithm, task, target_column, metrics_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    imported_id,
                    owner_id,
                    None,
                    storage_key,
                    metadata["algorithm"],
                    metadata["task"],
                    metadata["target_column"],
                    json.dumps(metadata["metrics"], allow_nan=False),
                ),
            )
    except Exception:
        if artifact_created:
            _delete_model_artifact(storage_key)
        raise

    return {
        "model_id": imported_id,
        "dataset_id": None,
        "algorithm": metadata["algorithm"],
        "task": metadata["task"],
        "target_column": metadata["target_column"],
        "dataset_filename": metadata["dataset_filename"],
        "metrics": metadata["metrics"],
        "feature_columns": feature_columns,
    }
