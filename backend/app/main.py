from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.app.services.dataset_service import (
    MAX_UPLOAD_BYTES,
    get_column_distribution,
    get_eda_report,
    get_preview,
    get_summary,
    save_dataset,
)
from backend.app.services.cleaning_service import (
    clean_dataset,
    get_cleaning_suggestions,
    get_download_path,
    preview_cleaning,
)
from backend.app.services.ml_service import predict_model, train_model


class TrainingRequest(BaseModel):
    target_column: str
    task: Literal["auto", "classification", "regression"] = "auto"


class PredictionRequest(BaseModel):
    rows: list[dict]


class MissingValueOperation(BaseModel):
    column: str
    strategy: Literal["mean", "median", "mode", "constant", "drop_rows"]
    value: str | int | float | bool | None = None


class TypeConversionOperation(BaseModel):
    column: str
    dtype: Literal["string", "integer", "float", "datetime", "boolean"]


class OutlierOperation(BaseModel):
    column: str
    strategy: Literal["cap", "remove_rows"]


class CleaningRequest(BaseModel):
    missing_values: list[MissingValueOperation] = Field(default_factory=list)
    drop_duplicates: bool = False
    type_conversions: list[TypeConversionOperation] = Field(default_factory=list)
    outlier_operations: list[OutlierOperation] = Field(default_factory=list)
    drop_columns: list[str] = Field(default_factory=list)


app = FastAPI(
    title="INSIGHT AI",
    description="Intelligent Data Analysis and Prediction Platform",
    version="0.1.0",
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "INSIGHT AI",
        "version": "0.1.0",
    }


@app.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    content = await file.read(MAX_UPLOAD_BYTES + 1)

    try:
        return save_dataset(file.filename or "", content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()


@app.get("/datasets/{dataset_id}/preview")
def preview_dataset(
    dataset_id: str,
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    try:
        return get_preview(dataset_id, limit, offset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_id}/distribution")
def dataset_column_distribution(
    dataset_id: str,
    column: str = Query(..., min_length=1),
    bins: int = Query(default=10, ge=5, le=50),
):
    try:
        return get_column_distribution(dataset_id, column, bins)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_id}/summary")
def summarize_dataset(dataset_id: str):
    try:
        return get_summary(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_id}/eda")
def analyze_dataset(dataset_id: str):
    try:
        return get_eda_report(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_id}/clean/suggestions")
def cleaning_suggestions(dataset_id: str):
    try:
        return get_cleaning_suggestions(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/datasets/{dataset_id}/clean/preview")
def preview_dataset_cleaning(
    dataset_id: str,
    request: CleaningRequest,
):
    try:
        return preview_cleaning(
            dataset_id,
            request.model_dump(),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/datasets/{dataset_id}/clean")
def apply_dataset_cleaning(
    dataset_id: str,
    request: CleaningRequest,
):
    try:
        return clean_dataset(
            dataset_id,
            request.model_dump(),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_id}/download")
def download_dataset(dataset_id: str):
    try:
        path = get_download_path(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    media_type = (
        "text/csv"
        if path.suffix.lower() == ".csv"
        else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    return FileResponse(
        path,
        media_type=media_type,
        filename=f"dataset_{dataset_id}{path.suffix.lower()}",
    )


@app.post("/datasets/{dataset_id}/train")
def train_dataset_model(dataset_id: str, request: TrainingRequest):
    try:
        return train_model(
            dataset_id=dataset_id,
            target_column=request.target_column,
            task=request.task,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/models/{model_id}/predict")
def predict_with_model(model_id: str, request: PredictionRequest):
    try:
        return predict_model(
            model_id=model_id,
            rows=request.rows,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
