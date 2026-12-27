import json
import os
import zipfile
from io import BytesIO
from pathlib import Path
from uuid import UUID, uuid4

import pandas as pd

from backend.app.database import DATA_DIR, database_connection
from backend.app.services import storage_service


UPLOAD_DIR = DATA_DIR / "uploads"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_XLSX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
MAX_XLSX_ARCHIVE_ENTRIES = 10_000
ALLOWED_EXTENSIONS = {".csv", ".xlsx"}


def _read_dataframe(content: bytes, extension: str) -> pd.DataFrame:
    if extension == ".csv":
        try:
            return pd.read_csv(BytesIO(content), encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(BytesIO(content), encoding="cp1252")

    with zipfile.ZipFile(BytesIO(content)) as archive:
        entries = archive.infolist()

        if len(entries) > MAX_XLSX_ARCHIVE_ENTRIES:
            raise ValueError("Excel workbook contains too many entries.")

        uncompressed_size = sum(entry.file_size for entry in entries)
        if uncompressed_size > MAX_XLSX_UNCOMPRESSED_BYTES:
            raise ValueError(
                "Excel workbook exceeds the 200 MB uncompressed size limit."
            )

    return pd.read_excel(BytesIO(content), engine="openpyxl")


def _persist_dataset(
    filename: str,
    content: bytes,
    dataframe: pd.DataFrame,
    owner_id: str,
) -> dict:
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("A valid dataset owner is required.")

    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Only CSV and XLSX files are supported.")

    if not content:
        raise ValueError("The uploaded file is empty.")

    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("File size exceeds the 20 MB upload limit.")

    if dataframe.empty or len(dataframe.columns) == 0:
        raise ValueError("The dataset contains no usable rows or columns.")

    dataset_id = str(uuid4())
    stored_filename = f"{dataset_id}{extension}"
    use_r2 = storage_service.is_r2_enabled()
    storage_key = (
        f"datasets/{owner_id}/{stored_filename}"
        if use_r2
        else stored_filename
    )
    destination = UPLOAD_DIR / stored_filename
    temporary = UPLOAD_DIR / f".{stored_filename}.tmp"

    destination_created = False
    object_created = False

    try:
        if use_r2:
            content_type = (
                "text/csv"
                if extension == ".csv"
                else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
            storage_service.put_object(storage_key, content, content_type)
            object_created = True
        else:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            temporary.write_bytes(content)
            os.replace(temporary, destination)
            destination_created = True

        with database_connection() as connection:
            connection.execute(
                """
                INSERT INTO datasets (
                    id, owner_id, original_filename, storage_key,
                    file_type, size_bytes, row_count, column_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    owner_id,
                    Path(filename).name,
                    storage_key,
                    extension.lstrip("."),
                    len(content),
                    int(dataframe.shape[0]),
                    int(dataframe.shape[1]),
                ),
            )
    except Exception:
        if destination_created:
            destination.unlink(missing_ok=True)
        if object_created:
            try:
                storage_service.delete_object(storage_key)
            except Exception:
                pass
        raise
    finally:
        if not use_r2:
            temporary.unlink(missing_ok=True)

    return {
        "dataset_id": dataset_id,
        "filename": Path(filename).name,
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "column_names": [str(column) for column in dataframe.columns],
    }


def save_dataset(filename: str, content: bytes, owner_id: str) -> dict:
    if not filename:
        raise ValueError("A filename is required.")

    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Only CSV and XLSX files are supported.")

    if not content:
        raise ValueError("The uploaded file is empty.")

    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("File size exceeds the 20 MB upload limit.")

    try:
        dataframe = _read_dataframe(content, extension)
    except Exception as exc:
        raise ValueError(f"Could not read the dataset: {exc}") from exc

    return _persist_dataset(filename, content, dataframe, owner_id)


def save_dataframe(
    filename: str,
    dataframe: pd.DataFrame,
    owner_id: str,
) -> dict:
    """Save a generated dataframe as a new dataset owned by the same user."""
    if not filename:
        raise ValueError("A filename is required.")

    extension = Path(filename).suffix.lower()

    if extension == ".csv":
        content = dataframe.to_csv(index=False).encode("utf-8-sig")
    elif extension == ".xlsx":
        buffer = BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            dataframe.to_excel(writer, index=False)
        content = buffer.getvalue()
    else:
        raise ValueError("Only CSV and XLSX files are supported.")

    result = _persist_dataset(filename, content, dataframe, owner_id)
    result["download_url"] = f"/datasets/{result['dataset_id']}/download"
    return result


def list_datasets(owner_id: str) -> list[dict]:
    """Return available datasets belonging only to the supplied owner."""
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("A valid dataset owner is required.")

    with database_connection() as connection:
        records = connection.execute(
            """
            SELECT id, original_filename, storage_key, file_type,
                   size_bytes, row_count, column_count, created_at
            FROM datasets
            WHERE owner_id = ?
            ORDER BY created_at DESC, id DESC
            """,
            (owner_id,),
        ).fetchall()

    available = []
    use_r2 = storage_service.is_r2_enabled()
    upload_root = UPLOAD_DIR.resolve()

    for record in records:
        storage_key = record["storage_key"]

        if not isinstance(storage_key, str):
            continue

        if use_r2:
            expected_prefix = f"datasets/{owner_id}/"
            if (
                not storage_key.startswith(expected_prefix)
                or "\\" in storage_key
                or any(part in {"", ".", ".."} for part in storage_key.split("/"))
                or Path(storage_key).suffix.lower() not in ALLOWED_EXTENSIONS
            ):
                continue
            try:
                if not storage_service.object_exists(storage_key):
                    continue
            except Exception:
                continue
        else:
            if (
                Path(storage_key).name != storage_key
                or Path(storage_key).suffix.lower() not in ALLOWED_EXTENSIONS
            ):
                continue

            path = UPLOAD_DIR / storage_key

            try:
                path.resolve().relative_to(upload_root)
            except (ValueError, OSError, RuntimeError):
                continue

            if not path.is_file():
                continue

        available.append({
            "dataset_id": record["id"],
            "filename": record["original_filename"],
            "rows": record["row_count"],
            "columns": record["column_count"],
            "file_type": record["file_type"],
            "size_bytes": record["size_bytes"],
            "created_at": record["created_at"],
        })

    return available


def get_dataset_record(dataset_id: str, owner_id: str) -> dict:
    try:
        safe_id = str(UUID(dataset_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid dataset ID.") from exc

    if not isinstance(owner_id, str) or not owner_id.strip():
        raise ValueError("A valid dataset owner is required.")

    with database_connection() as connection:
        record = connection.execute(
            """
            SELECT id, owner_id, original_filename, storage_key, file_type,
                   size_bytes, row_count, column_count, created_at
            FROM datasets
            WHERE id = ? AND owner_id = ?
            """,
            (safe_id, owner_id),
        ).fetchone()

    if record is None:
        raise FileNotFoundError("Dataset not found.")

    result = dict(record)
    storage_key = result["storage_key"]
    extension = Path(result["original_filename"]).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise FileNotFoundError("Dataset storage record is invalid.")

    if storage_service.is_r2_enabled():
        expected_prefix = f"datasets/{owner_id}/"
        if (
            not isinstance(storage_key, str)
            or not storage_key.startswith(expected_prefix)
            or "\\" in storage_key
            or any(part in {"", ".", ".."} for part in storage_key.split("/"))
            or Path(storage_key).suffix.lower() != extension
        ):
            raise FileNotFoundError("Dataset storage record is invalid.")
    elif (
        not isinstance(storage_key, str)
        or Path(storage_key).name != storage_key
        or Path(storage_key).suffix.lower() != extension
    ):
        raise FileNotFoundError("Dataset storage record is invalid.")

    return result


def get_dataset_path(dataset_id: str, owner_id: str) -> Path:
    if storage_service.is_r2_enabled():
        raise ValueError(
            "A local filesystem path is unavailable for cloud-stored datasets."
        )

    record = get_dataset_record(dataset_id, owner_id)
    path = UPLOAD_DIR / record["storage_key"]

    try:
        path.resolve().relative_to(UPLOAD_DIR.resolve())
    except (ValueError, OSError, RuntimeError) as exc:
        raise FileNotFoundError("Dataset storage record is invalid.") from exc

    if not path.is_file():
        raise FileNotFoundError("Dataset file not found.")

    return path


def get_dataset_content(dataset_id: str, owner_id: str) -> bytes:
    record = get_dataset_record(dataset_id, owner_id)

    try:
        if storage_service.is_r2_enabled():
            content = storage_service.get_object(record["storage_key"])
        else:
            content = get_dataset_path(dataset_id, owner_id).read_bytes()
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise FileNotFoundError("Dataset file not found.") from exc

    if not content:
        raise ValueError("Stored dataset is empty.")

    return content


def load_dataset(dataset_id: str, owner_id: str) -> pd.DataFrame:
    record = get_dataset_record(dataset_id, owner_id)
    extension = Path(record["original_filename"]).suffix.lower()

    try:
        return _read_dataframe(
            get_dataset_content(dataset_id, owner_id),
            extension,
        )
    except Exception as exc:
        raise ValueError(f"Could not read the stored dataset: {exc}") from exc


def get_dataset_download(dataset_id: str, owner_id: str) -> dict:
    record = get_dataset_record(dataset_id, owner_id)
    extension = Path(record["original_filename"]).suffix.lower()
    media_type = (
        "text/csv"
        if extension == ".csv"
        else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    return {
        "content": get_dataset_content(dataset_id, owner_id),
        "filename": f"dataset_{record['id']}{extension}",
        "media_type": media_type,
    }



def get_preview(
    dataset_id: str,
    owner_id: str,
    limit: int = 10,
    offset: int = 0,
) -> dict:
    dataframe = load_dataset(dataset_id, owner_id)
    preview_dataframe = dataframe.iloc[offset:offset + limit]

    return {
        "dataset_id": dataset_id,
        "columns": [str(column) for column in dataframe.columns],
        "rows": json.loads(
            preview_dataframe.to_json(
                orient="records",
                date_format="iso",
            )
        ),
        "preview_count": len(preview_dataframe),
        "total_rows": len(dataframe),
        "limit": limit,
        "offset": offset,
    }



def get_eda_report(dataset_id: str, owner_id: str) -> dict:
    """Generate descriptive statistics and automated dataset insights."""
    import math

    dataframe = load_dataset(dataset_id, owner_id)
    row_count, column_count = dataframe.shape

    total_cells = row_count * column_count
    missing_total = int(dataframe.isna().sum().sum())
    duplicate_total = int(dataframe.duplicated().sum())

    def safe_number(value):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    column_reports = []
    outlier_total = 0
    numeric_frame = dataframe.select_dtypes(include="number")
    numeric_names = [str(column) for column in numeric_frame.columns]

    for column in dataframe.columns:
        series = dataframe[column]
        missing_count = int(series.isna().sum())

        report = {
            "name": str(column),
            "dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_percentage": round(
                missing_count / row_count * 100, 2
            ) if row_count else 0.0,
            "unique_values": int(series.nunique(dropna=True)),
            "all_missing": bool(missing_count == row_count),
            "constant": bool(
                missing_count < row_count
                and series.nunique(dropna=True) <= 1
            ),
        }

        if (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        ):
            values = pd.to_numeric(series, errors="coerce")
            values = values[values.map(math.isfinite)]

            q1 = values.quantile(0.25) if not values.empty else None
            median = values.median() if not values.empty else None
            q3 = values.quantile(0.75) if not values.empty else None
            iqr = q3 - q1 if q1 is not None and q3 is not None else None

            outlier_count = 0
            if iqr is not None and iqr > 0:
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outlier_count = int(
                    ((values < lower_bound) | (values > upper_bound)).sum()
                )

            outlier_total += outlier_count

            report["numeric"] = {
                "mean": safe_number(values.mean()) if not values.empty else None,
                "median": safe_number(median),
                "standard_deviation": safe_number(values.std()),
                "minimum": safe_number(values.min()) if not values.empty else None,
                "maximum": safe_number(values.max()) if not values.empty else None,
                "q1": safe_number(q1),
                "q3": safe_number(q3),
                "iqr": safe_number(iqr),
                "outlier_count": outlier_count,
                "outlier_percentage": round(
                    outlier_count / len(values) * 100, 2
                ) if len(values) else 0.0,
            }
        else:
            top_values = series.value_counts(dropna=True).head(5)
            report["categorical"] = {
                "top_values": [
                    {"value": str(value), "count": int(count)}
                    for value, count in top_values.items()
                ]
            }

        column_reports.append(report)


    constant_columns = [
        item["name"] for item in column_reports if item["constant"]
    ]
    all_missing_columns = [
        item["name"] for item in column_reports if item["all_missing"]
    ]
    low_information_columns = set(constant_columns + all_missing_columns)

    completeness_score = (
        100 * (1 - missing_total / total_cells)
        if total_cells else 0.0
    )
    duplicate_free_score = (
        100 * (1 - duplicate_total / row_count)
        if row_count else 0.0
    )
    column_usability_score = (
        100 * (1 - len(low_information_columns) / column_count)
        if column_count else 0.0
    )

    quality_score = round(
        completeness_score * 0.50
        + duplicate_free_score * 0.25
        + column_usability_score * 0.25
    )

    if quality_score >= 90:
        quality_grade = "Excellent"
    elif quality_score >= 75:
        quality_grade = "Good"
    elif quality_score >= 60:
        quality_grade = "Fair"
    else:
        quality_grade = "Needs attention"

    recommendations = []

    if missing_total:
        recommendations.append({
            "type": "missing_values",
            "title": "Review missing values",
            "description": (
                f"{missing_total} cells are missing. Review affected "
                "columns and choose an appropriate imputation or "
                "removal strategy."
            ),
        })

    if duplicate_total:
        recommendations.append({
            "type": "duplicate_rows",
            "title": "Review duplicate records",
            "description": (
                f"{duplicate_total} duplicate rows were found. "
                "Check whether they represent repeated records "
                "before removing them."
            ),
        })

    if constant_columns:
        recommendations.append({
            "type": "constant_columns",
            "title": "Review constant columns",
            "description": (
                "These columns contain only one distinct "
                f"non-missing value: {', '.join(constant_columns)}."
            ),
        })

    if all_missing_columns:
        recommendations.append({
            "type": "empty_columns",
            "title": "Review entirely empty columns",
            "description": (
                "These columns contain no usable values: "
                f"{', '.join(all_missing_columns)}."
            ),
        })

    if outlier_total:
        recommendations.append({
            "type": "outliers",
            "title": "Investigate potential outliers",
            "description": (
                f"{outlier_total} potential outlier values were found. "
                "Verify whether they are valid observations before "
                "changing or removing them."
            ),
        })
    correlations = []

    if len(numeric_names) >= 2:
        correlation_matrix = numeric_frame.corr()

        for first_index, first_column in enumerate(numeric_names):
            for second_column in numeric_names[first_index + 1:]:
                value = safe_number(
                    correlation_matrix.loc[first_column, second_column]
                )

                if value is not None and abs(value) >= 0.7:
                    correlations.append({
                        "column_a": first_column,
                        "column_b": second_column,
                        "correlation": round(value, 4),
                        "strength": "strong",
                    })

    insights = []

    if missing_total:
        insights.append({
            "type": "data_quality",
            "title": "Missing values detected",
            "description": (
                f"The dataset contains {missing_total} missing cells. "
                "Consider reviewing how these values should be handled."
            ),
        })

    if duplicate_total:
        insights.append({
            "type": "data_quality",
            "title": "Duplicate rows detected",
            "description": (
                f"The dataset contains {duplicate_total} duplicate rows."
            ),
        })

    if outlier_total:
        insights.append({
            "type": "outlier",
            "title": "Potential outliers detected",
            "description": (
                f"The IQR method identified {outlier_total} potential "
                "outlier values across numeric columns."
            ),
        })

    for item in correlations:
        direction = "positive" if item["correlation"] > 0 else "negative"
        insights.append({
            "type": "correlation",
            "title": "Strong correlation found",
            "description": (
                f"{item['column_a']} and {item['column_b']} have a "
                f"strong {direction} correlation ({item['correlation']})."
            ),
        })

    if not insights:
        insights.append({
            "type": "info",
            "title": "No major issues detected",
            "description": (
                "The automated checks did not identify missing values, "
                "duplicate rows, outliers, or strong correlations."
            ),
        })

    return {
        "dataset_id": dataset_id,
        "overview": {
            "rows": int(row_count),
            "columns": int(column_count),
            "total_cells": int(total_cells),
            "total_missing_values": missing_total,
            "missing_percentage": round(
                missing_total / total_cells * 100, 2
            ) if total_cells else 0.0,
            "duplicate_rows": duplicate_total,
            "duplicate_percentage": round(
                duplicate_total / row_count * 100, 2
            ) if row_count else 0.0,
            "numeric_columns": len(numeric_names),
            "categorical_columns": column_count - len(numeric_names),
            "total_outliers": outlier_total,
        },
        "quality": {
            "score": quality_score,
            "grade": quality_grade,
            "components": {
                "completeness": round(completeness_score, 2),
                "duplicate_free": round(duplicate_free_score, 2),
                "column_usability": round(column_usability_score, 2),
            },
            "constant_columns": constant_columns,
            "all_missing_columns": all_missing_columns,
            "recommendations": recommendations,
        },
        "columns": column_reports,
        "correlations": correlations,
        "insights": insights,
    }


def get_summary(dataset_id: str, owner_id: str) -> dict:
    dataframe = load_dataset(dataset_id, owner_id)

    missing_values = {
        str(column): int(count)
        for column, count in dataframe.isna().sum().items()
    }

    return {
        "dataset_id": dataset_id,
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "column_names": [str(column) for column in dataframe.columns],
        "missing_values": missing_values,
        "total_missing_values": int(dataframe.isna().sum().sum()),
        "duplicate_rows": int(dataframe.duplicated().sum()),
        "numeric_columns": [
            str(column)
            for column in dataframe.select_dtypes(include="number").columns
        ],
    }

def get_column_distribution(
    dataset_id: str,
    owner_id: str,
    column: str,
    bins: int = 10,
) -> dict:
    """Build a histogram from every usable value in a numeric column."""
    import math
    import numpy as np

    if not 5 <= bins <= 50:
        raise ValueError("Histogram bins must be between 5 and 50.")

    dataframe = load_dataset(dataset_id, owner_id)

    if column not in dataframe.columns:
        raise ValueError("The selected column does not exist.")

    series = dataframe[column]
    if (
        not pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
    ):
        raise ValueError("A numeric column must be selected.")

    values = pd.to_numeric(series, errors="coerce").dropna()
    values = values[np.isfinite(values.to_numpy(dtype=float))]

    missing_count = int(series.isna().sum())
    valid_count = int(len(values))
    excluded_count = int(len(series) - missing_count - valid_count)

    histogram_bins = []
    minimum = None
    maximum = None

    if valid_count:
        minimum = float(values.min())
        maximum = float(values.max())
        range_min, range_max = minimum, maximum

        if math.isclose(range_min, range_max):
            padding = max(abs(range_min) * 0.05, 0.5)
            range_min -= padding
            range_max += padding

        counts, edges = np.histogram(
            values.to_numpy(dtype=float),
            bins=bins,
            range=(range_min, range_max),
        )

        histogram_bins = [
            {
                "label": f"{edges[i]:.4g} - {edges[i + 1]:.4g}",
                "lower_bound": float(edges[i]),
                "upper_bound": float(edges[i + 1]),
                "count": int(counts[i]),
            }
            for i in range(len(counts))
        ]

    return {
        "dataset_id": dataset_id,
        "column": column,
        "total_rows": int(len(dataframe)),
        "valid_count": valid_count,
        "missing_count": missing_count,
        "excluded_count": excluded_count,
        "minimum": minimum,
        "maximum": maximum,
        "bins": histogram_bins,
    }
