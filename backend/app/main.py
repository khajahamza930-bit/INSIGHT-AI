from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from backend.app.services.dataset_service import (
    MAX_UPLOAD_BYTES,
    get_preview,
    get_summary,
    save_dataset,
)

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
):
    try:
        return get_preview(dataset_id, limit)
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
