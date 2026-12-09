import json
import os
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pandas as pd

from backend.app.services.dataset_service import (
    MAX_UPLOAD_BYTES,
    get_dataset_path,
    load_dataset,
)


def _count_iqr_outliers(series: pd.Series) -> int:
    if (
        not pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
    ):
        return 0

    values = (
        pd.to_numeric(series, errors="coerce")
        .dropna()
        .astype("float64")
    )
    if values.empty:
        return 0

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    if pd.isna(iqr) or iqr <= 0:
        return 0

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return int(((values < lower_bound) | (values > upper_bound)).sum())

def _metrics(dataframe: pd.DataFrame) -> dict:
    return {
        "rows": int(len(dataframe)),
        "columns": int(len(dataframe.columns)),
        "missing_values": int(dataframe.isna().sum().sum()),
        "duplicate_rows": int(dataframe.duplicated().sum()),
        "outlier_values": int(
            sum(
                _count_iqr_outliers(dataframe[column])
                for column in dataframe.columns
            )
        ),
    }


def _convert_boolean(series: pd.Series) -> pd.Series:
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
        "y": True,
        "n": False,
    }

    def convert(value):
        if pd.isna(value):
            return pd.NA
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().lower()
        if normalized not in mapping:
            raise ValueError(
                f"Cannot convert value {value!r} to boolean. "
                "Use true/false, yes/no, y/n, or 1/0."
            )
        return mapping[normalized]

    return series.map(convert).astype("boolean")


def _apply_operations(
    dataframe: pd.DataFrame,
    operations: dict,
) -> pd.DataFrame:
    result = dataframe.copy()

    if result.columns.duplicated().any():
        raise ValueError(
            "Cleaning requires unique column names. "
            "Rename duplicate columns before cleaning."
        )

    conversions = operations.get("type_conversions", [])
    missing_operations = operations.get("missing_values", [])
    outlier_operations = operations.get("outlier_operations", [])
    drop_columns = operations.get("drop_columns", [])

    for operation in conversions:
        column = operation["column"]
        dtype = operation["dtype"]

        if column not in result.columns:
            raise ValueError(f"Column '{column}' does not exist.")

        try:
            if dtype == "string":
                result[column] = result[column].astype("string")
            elif dtype == "integer":
                numeric = pd.to_numeric(result[column], errors="raise")
                non_missing = numeric.dropna()
                if not non_missing.empty and not (
                    non_missing % 1 == 0
                ).all():
                    raise ValueError("contains decimal values")
                result[column] = numeric.astype("Int64")
            elif dtype == "float":
                result[column] = pd.to_numeric(
                    result[column], errors="raise"
                ).astype("float64")
            elif dtype == "datetime":
                result[column] = pd.to_datetime(
                    result[column], errors="raise"
                )
            elif dtype == "boolean":
                result[column] = _convert_boolean(result[column])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Could not convert column '{column}' to {dtype}: {exc}"
            ) from exc

    for operation in missing_operations:
        column = operation["column"]
        strategy = operation["strategy"]

        if column not in result.columns:
            raise ValueError(f"Column '{column}' does not exist.")

        missing_mask = result[column].isna()
        if not missing_mask.any():
            continue

        if strategy == "drop_rows":
            result = result.loc[~missing_mask].copy()
        elif strategy == "mean":
            if not pd.api.types.is_numeric_dtype(result[column]):
                raise ValueError(
                    f"Mean can only be used with numeric column '{column}'."
                )
            fill_value = result[column].mean()
            if pd.isna(fill_value):
                raise ValueError(
                    f"Column '{column}' has no values available for mean."
                )
            result[column] = result[column].fillna(fill_value)
        elif strategy == "median":
            if not pd.api.types.is_numeric_dtype(result[column]):
                raise ValueError(
                    f"Median can only be used with numeric column '{column}'."
                )
            fill_value = result[column].median()
            if pd.isna(fill_value):
                raise ValueError(
                    f"Column '{column}' has no values available for median."
                )
            result[column] = result[column].fillna(fill_value)
        elif strategy == "mode":
            modes = result[column].mode(dropna=True)
            if modes.empty:
                raise ValueError(
                    f"Column '{column}' has no values available for mode."
                )
            result[column] = result[column].fillna(modes.iloc[0])
        elif strategy == "constant":
            if operation.get("value") is None:
                raise ValueError(
                    f"A non-null custom value is required for '{column}'."
                )
            result[column] = result[column].fillna(operation["value"])

    for operation in outlier_operations:
        column = operation["column"]
        strategy = operation["strategy"]

        if column not in result.columns:
            raise ValueError(f"Column '{column}' does not exist.")
        if (
            not pd.api.types.is_numeric_dtype(result[column])
            or pd.api.types.is_bool_dtype(result[column])
        ):
            raise ValueError(
                f"Outlier handling requires a numeric non-boolean column '{column}'."
            )

        values = pd.to_numeric(result[column], errors="coerce")
        valid_values = values.dropna()
        if valid_values.empty:
            continue

        q1 = valid_values.quantile(0.25)
        q3 = valid_values.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr <= 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = values.notna() & (
            (values < lower_bound) | (values > upper_bound)
        )

        if strategy == "cap":
            result[column] = values.clip(lower_bound, upper_bound)
        elif strategy == "remove_rows":
            result = result.loc[~outlier_mask].copy()

    if operations.get("drop_duplicates", False):
        result = result.drop_duplicates(keep="first").copy()

    if drop_columns:
        if len(drop_columns) != len(set(drop_columns)):
            raise ValueError(
                "A column cannot be selected for removal more than once."
            )

        unknown_columns = [
            column for column in drop_columns if column not in result.columns
        ]
        if unknown_columns:
            raise ValueError(
                f"Column '{unknown_columns[0]}' does not exist."
            )
        if len(drop_columns) >= len(result.columns):
            raise ValueError(
                "At least one column must remain in the cleaned dataset."
            )
        result = result.drop(columns=drop_columns)

    if result.empty:
        raise ValueError(
            "These cleaning operations would leave no rows. "
            "Change the operations and try again."
        )

    if len(result.columns) == 0:
        raise ValueError("The cleaned dataset has no columns.")

    return result.reset_index(drop=True)


def get_cleaning_suggestions(dataset_id: str) -> dict:
    dataframe = load_dataset(dataset_id)
    suggestions = []

    for column in dataframe.columns:
        series = dataframe[column]
        missing_count = int(series.isna().sum())
        numeric = (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        )
        outlier_count = _count_iqr_outliers(series) if numeric else 0

        if missing_count == 0:
            missing_strategy = "none"
            reason = "No missing values were found."
        elif not series.notna().any():
            missing_strategy = "drop_column"
            reason = (
                "Every value is missing; filling this column "
                "would require guessing."
            )
        elif numeric:
            skew = series.dropna().skew()
            if pd.notna(skew) and abs(float(skew)) > 1:
                missing_strategy = "median"
                reason = (
                    "The numeric values are strongly skewed, "
                    "so the median is less sensitive to extreme values."
                )
            else:
                missing_strategy = "mean"
                reason = (
                    "The numeric values are not strongly skewed, "
                    "so the mean is a reasonable starting point."
                )
        else:
            missing_strategy = "mode"
            reason = (
                "The most frequent existing category is a practical "
                "default for missing categorical values."
            )

        suggestions.append({
            "column": str(column),
            "dtype": str(series.dtype),
            "missing_values": missing_count,
            "suggested_missing_strategy": missing_strategy,
            "reason": reason,
            "outlier_count": outlier_count,
            "suggested_outlier_strategy": "cap" if outlier_count else "none",
        })

    return {
        "dataset_id": dataset_id,
        "total_missing_values": int(dataframe.isna().sum().sum()),
        "suggestions": suggestions,
    }


def _build_result(
    source_id: str,
    original: pd.DataFrame,
    cleaned: pd.DataFrame,
) -> dict:
    sample = json.loads(
        cleaned.head(10).to_json(
            orient="records",
            date_format="iso",
        )
    )
    return {
        "source_dataset_id": source_id,
        "before": _metrics(original),
        "after": _metrics(cleaned),
        "preview": {
            "columns": [str(column) for column in cleaned.columns],
            "rows": sample,
            "preview_count": len(sample),
            "total_rows": len(cleaned),
        },
    }


def preview_cleaning(dataset_id: str, operations: dict) -> dict:
    original = load_dataset(dataset_id)
    cleaned = _apply_operations(original, operations)
    return _build_result(dataset_id, original, cleaned)


def clean_dataset(dataset_id: str, operations: dict) -> dict:
    original = load_dataset(dataset_id)
    cleaned = _apply_operations(original, operations)

    source_path = get_dataset_path(dataset_id)
    extension = source_path.suffix.lower()

    if extension == ".csv":
        content = cleaned.to_csv(index=False).encode("utf-8-sig")
    else:
        buffer = BytesIO()
        cleaned.to_excel(buffer, index=False, engine="openpyxl")
        content = buffer.getvalue()

    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(
            "The cleaned file exceeds the 20 MB storage limit."
        )

    cleaned_id = str(uuid4())
    output_dir = source_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{cleaned_id}{extension}"
    temporary = output_dir / f".{cleaned_id}{extension}.tmp"

    try:
        temporary.write_bytes(content)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

    result = _build_result(dataset_id, original, cleaned)
    result.update({
        "dataset_id": cleaned_id,
        "filename": f"cleaned_{source_path.stem}{extension}",
        "rows": int(len(cleaned)),
        "columns": int(len(cleaned.columns)),
        "column_names": [str(column) for column in cleaned.columns],
        "download_url": f"/datasets/{cleaned_id}/download",
    })
    return result


def get_download_path(dataset_id: str) -> Path:
    return get_dataset_path(dataset_id)
