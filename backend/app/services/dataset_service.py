import json
from io import BytesIO
from pathlib import Path
from uuid import UUID, uuid4

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".xlsx"}


def _read_dataframe(content: bytes, extension: str) -> pd.DataFrame:
    if extension == ".csv":
        try:
            return pd.read_csv(BytesIO(content), encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(BytesIO(content), encoding="cp1252")

    return pd.read_excel(BytesIO(content), engine="openpyxl")


def save_dataset(filename: str, content: bytes) -> dict:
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

    if dataframe.empty or len(dataframe.columns) == 0:
        raise ValueError("The dataset contains no usable rows or columns.")

    dataset_id = str(uuid4())
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / f"{dataset_id}{extension}"
    destination.write_bytes(content)

    return {
        "dataset_id": dataset_id,
        "filename": Path(filename).name,
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "column_names": [str(column) for column in dataframe.columns],
    }


def get_dataset_path(dataset_id: str) -> Path:
    try:
        safe_id = str(UUID(dataset_id))
    except ValueError as exc:
        raise ValueError("Invalid dataset ID.") from exc

    for extension in ALLOWED_EXTENSIONS:
        path = UPLOAD_DIR / f"{safe_id}{extension}"
        if path.is_file():
            return path

    raise FileNotFoundError("Dataset not found.")


def load_dataset(dataset_id: str) -> pd.DataFrame:
    path = get_dataset_path(dataset_id)

    try:
        return _read_dataframe(path.read_bytes(), path.suffix.lower())
    except Exception as exc:
        raise ValueError(f"Could not read the stored dataset: {exc}") from exc


def get_preview(dataset_id: str, limit: int = 10) -> dict:
    dataframe = load_dataset(dataset_id)

    return {
        "dataset_id": dataset_id,
        "columns": [str(column) for column in dataframe.columns],
        "rows": json.loads(
            dataframe.head(limit).to_json(
                orient="records",
                date_format="iso",
            )
        ),
        "preview_count": min(limit, len(dataframe)),
    }


def get_summary(dataset_id: str) -> dict:
    dataframe = load_dataset(dataset_id)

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