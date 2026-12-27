import hmac
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from backend.app.database import initialize_database
from backend.app.services.auth_rate_limit_service import consume_auth_attempt
from backend.app.services.auth_service import (
    DEFAULT_SESSION_DURATION,
    authenticate_user,
    create_session,
    create_user,
    get_session_user,
    revoke_session,
    verify_csrf_token,
)

from backend.app.services.dataset_service import (
    MAX_UPLOAD_BYTES,
    get_column_distribution,
    get_dataset_download,
    get_eda_report,
    get_preview,
    list_datasets,
    get_summary,
    save_dataset,
)
from backend.app.services.cleaning_service import (
    clean_dataset,
    get_cleaning_suggestions,
    preview_cleaning,
)
from backend.app.services.ml_service import (
    MODEL_PACKAGE_MAX_BYTES,
    ModelArtifactError,
    ModelPredictionError,
    compare_models,
    export_model_package,
    get_model_export,
    get_model_metadata,
    import_model_package,
    list_models,
    predict_model,
    train_model,
)


class AuthRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class TrainingRequest(BaseModel):
    target_column: str
    task: Literal["auto", "classification", "regression"] = "auto"
    algorithm: Literal[
        "random_forest",
        "decision_tree",
        "logistic_regression",
        "linear_regression",
    ] = "random_forest"


class PredictionRequest(BaseModel):
    rows: list[dict] = Field(min_length=1, max_length=1000)


class ModelComparisonRequest(BaseModel):
    model_ids: list[str] = Field(min_length=2, max_length=4)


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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_database()
    yield


COOKIE_SECURE = os.environ.get(
    "INSIGHT_AI_COOKIE_SECURE",
    "false",
).strip().lower() in {"1", "true", "yes"}

COOKIE_SAMESITE = os.environ.get(
    "INSIGHT_AI_COOKIE_SAMESITE",
    "lax",
).strip().lower()

if COOKIE_SAMESITE not in {"lax", "strict", "none"}:
    raise RuntimeError(
        "INSIGHT_AI_COOKIE_SAMESITE must be lax, strict, or none."
    )

if COOKIE_SAMESITE == "none" and not COOKIE_SECURE:
    raise RuntimeError(
        "SameSite=None requires INSIGHT_AI_COOKIE_SECURE=true."
    )

_default_origins = (
    "http://localhost:5173,http://127.0.0.1:5173"
)
CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.environ.get(
        "INSIGHT_AI_CORS_ORIGINS",
        _default_origins,
    ).split(",")
    if origin.strip()
]

for origin in CORS_ORIGINS:
    parsed = urlsplit(origin)
    if (
        origin == "*"
        or parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise RuntimeError(
            f"Invalid INSIGHT_AI_CORS_ORIGINS entry: {origin!r}"
        )

_default_allowed_hosts = "localhost,127.0.0.1,testserver"
ALLOWED_HOSTS = [
    host.strip().lower()
    for host in os.environ.get(
        "INSIGHT_AI_ALLOWED_HOSTS",
        _default_allowed_hosts,
    ).split(",")
    if host.strip()
]

if not ALLOWED_HOSTS:
    raise RuntimeError(
        "INSIGHT_AI_ALLOWED_HOSTS must contain at least one hostname."
    )

_hostname_pattern = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$"
)

for host in ALLOWED_HOSTS:
    if host == "*" or not _hostname_pattern.fullmatch(host):
        raise RuntimeError(
            f"Invalid INSIGHT_AI_ALLOWED_HOSTS entry: {host!r}. "
            "Use exact hostnames without schemes, paths, ports, or wildcards."
        )

SESSION_COOKIE_NAME = "insight_session"
CSRF_COOKIE_NAME = "insight_csrf"


app = FastAPI(
    title="INSIGHT AI",
    description="Intelligent Data Analysis and Prediction Platform",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Accept", "Content-Type", "X-CSRF-Token"],
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=ALLOWED_HOSTS,
)


def _set_auth_cookies(response: Response, session: dict) -> None:
    max_age = int(DEFAULT_SESSION_DURATION.total_seconds())

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session["token"],
        max_age=max_age,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite=COOKIE_SAMESITE,
        path="/",
    )

    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=session["csrf_token"],
        max_age=max_age,
        httponly=False,
        secure=COOKIE_SECURE,
        samesite=COOKIE_SAMESITE,
        path="/",
    )

    response.headers["Cache-Control"] = "no-store"


def _clear_auth_cookies(response: Response) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        secure=COOKIE_SECURE,
        httponly=True,
        samesite=COOKIE_SAMESITE,
    )
    response.delete_cookie(
        key=CSRF_COOKIE_NAME,
        path="/",
        secure=COOKIE_SECURE,
        httponly=False,
        samesite=COOKIE_SAMESITE,
    )
    response.headers["Cache-Control"] = "no-store"


def get_current_user(request: Request) -> dict:
    session_token = request.cookies.get(SESSION_COOKIE_NAME)

    if not session_token:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
        )

    user = get_session_user(session_token)

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session.",
        )

    return user


def _require_csrf(request: Request, user: dict) -> None:
    csrf_cookie = request.cookies.get(CSRF_COOKIE_NAME)
    csrf_header = request.headers.get("X-CSRF-Token")

    if (
        not csrf_cookie
        or not csrf_header
        or not hmac.compare_digest(csrf_cookie, csrf_header)
        or not verify_csrf_token(user["session_id"], csrf_header)
    ):
        raise HTTPException(
            status_code=403,
            detail="CSRF validation failed.",
        )




def _enforce_auth_rate_limit(scope: str, http_request: Request) -> None:
    client_ip = (
        http_request.client.host
        if http_request.client is not None
        else "unknown"
    )
    retry_after = consume_auth_attempt(scope, client_ip)
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many authentication attempts. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


@app.post("/auth/register", status_code=201)
def register(
    request: AuthRequest,
    response: Response,
    http_request: Request,
):
    _enforce_auth_rate_limit("register", http_request)
    try:
        user = create_user(
            email=request.email,
            password=request.password,
        )
    except ValueError as exc:
        message = str(exc)
        status_code = (
            409
            if "already" in message.lower()
            or "exist" in message.lower()
            else 400
        )
        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from exc

    session = create_session(user["id"])
    _set_auth_cookies(response, session)

    return {"user": user}


@app.post("/auth/login")
def login(
    request: AuthRequest,
    response: Response,
    http_request: Request,
):
    _enforce_auth_rate_limit("login", http_request)
    try:
        user = authenticate_user(
            email=request.email,
            password=request.password,
        )
    except ValueError:
        user = None

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
        )

    session = create_session(user["id"])
    _set_auth_cookies(response, session)

    return {"user": user}


@app.get("/auth/me")
def current_user(user: dict = Depends(get_current_user)):
    return {
        "user": {
            key: value
            for key, value in user.items()
            if key != "session_id"
        }
    }


@app.post("/auth/logout", status_code=204)
def logout(
    request: Request,
    user: dict = Depends(get_current_user),
):
    _require_csrf(request, user)

    session_token = request.cookies.get(SESSION_COOKIE_NAME)

    if not session_token or not revoke_session(session_token):
        raise HTTPException(
            status_code=401,
            detail="Session could not be revoked.",
        )

    response = Response(status_code=204)
    _clear_auth_cookies(response)
    return response


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault(
        "Referrer-Policy",
        "strict-origin-when-cross-origin",
    )
    return response


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "INSIGHT AI",
        "version": "0.1.0",
    }


@app.get("/datasets")
def get_datasets(user: dict = Depends(get_current_user)):
    return {"datasets": list_datasets(owner_id=user["id"])}


@app.post("/datasets/upload")
async def upload_dataset(
    http_request: Request,
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
):
    _require_csrf(http_request, user)
    content = await file.read(MAX_UPLOAD_BYTES + 1)

    try:
        return save_dataset(
            file.filename or "",
            content,
            owner_id=user["id"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()


@app.get("/datasets/{dataset_id}/preview")
def preview_dataset(
    dataset_id: str,
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: dict = Depends(get_current_user),
):
    try:
        return get_preview(
            dataset_id=dataset_id,
            owner_id=user["id"],
            limit=limit,
            offset=offset,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_id}/distribution")
def dataset_column_distribution(
    dataset_id: str,
    column: str = Query(..., min_length=1),
    bins: int = Query(default=10, ge=5, le=50),
    user: dict = Depends(get_current_user),
):
    try:
        return get_column_distribution(
            dataset_id=dataset_id,
            owner_id=user["id"],
            column=column,
            bins=bins,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_id}/summary")
def summarize_dataset(
    dataset_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        return get_summary(dataset_id, owner_id=user["id"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_id}/eda")
def analyze_dataset(
    dataset_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        return get_eda_report(dataset_id, owner_id=user["id"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_id}/clean/suggestions")
def cleaning_suggestions(
    dataset_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        return get_cleaning_suggestions(
            dataset_id,
            owner_id=user["id"],
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/datasets/{dataset_id}/clean/preview")
def preview_dataset_cleaning(
    http_request: Request,
    dataset_id: str,
    request: CleaningRequest,
    user: dict = Depends(get_current_user),
):
    _require_csrf(http_request, user)

    try:
        return preview_cleaning(
            dataset_id,
            request.model_dump(),
            owner_id=user["id"],
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/datasets/{dataset_id}/clean")
def apply_dataset_cleaning(
    http_request: Request,
    dataset_id: str,
    request: CleaningRequest,
    user: dict = Depends(get_current_user),
):
    _require_csrf(http_request, user)

    try:
        return clean_dataset(
            dataset_id,
            request.model_dump(),
            owner_id=user["id"],
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_id}/download")
def download_dataset(
    dataset_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        download = get_dataset_download(
            dataset_id,
            owner_id=user["id"],
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=download["content"],
        media_type=download["media_type"],
        headers={
            "Content-Disposition": (
                f'attachment; filename="{download["filename"]}"'
            )
        },
    )


@app.post("/datasets/{dataset_id}/train")
def train_dataset_model(
    http_request: Request,
    dataset_id: str,
    request: TrainingRequest,
    user: dict = Depends(get_current_user),
):
    _require_csrf(http_request, user)

    try:
        return train_model(
            dataset_id=dataset_id,
            target_column=request.target_column,
            owner_id=user["id"],
            task=request.task,
            algorithm=request.algorithm,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/models")
def get_saved_models(user: dict = Depends(get_current_user)):
    return {"models": list_models(owner_id=user["id"])}


@app.get("/models/{model_id}/download")
def download_saved_model(
    model_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        export = get_model_export(
            owner_id=user["id"],
            model_id=model_id,
        )
        if "content" in export:
            return Response(
                content=export["content"],
                media_type="application/octet-stream",
                headers={
                    "Content-Disposition": (
                        f'attachment; filename="{export["filename"]}"'
                    )
                },
            )
        return FileResponse(
            path=export["path"],
            media_type="application/octet-stream",
            filename=export["filename"],
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/models/{model_id}/export")
def export_saved_model_metadata(
    model_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        metadata = get_model_metadata(
            owner_id=user["id"],
            model_id=model_id,
        )
        return JSONResponse(
            content=metadata,
            headers={
                "Content-Disposition": (
                    f'attachment; filename="model-{metadata["model_id"]}.json"'
                )
            },
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/models/{model_id}/package")
def download_model_package(
    model_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        package = export_model_package(
            owner_id=user["id"],
            model_id=model_id,
        )
        return Response(
            content=package["content"],
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{package["filename"]}"'
                )
            },
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/models/import")
async def import_saved_model(
    http_request: Request,
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
):
    try:
        _require_csrf(http_request, user)

        if not (file.filename or "").lower().endswith(".insightmodel"):
            raise HTTPException(
                status_code=400,
                detail="Only .insightmodel files are accepted.",
            )

        content = await file.read(MODEL_PACKAGE_MAX_BYTES + 1)
        if len(content) > MODEL_PACKAGE_MAX_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Model package exceeds the 100 MB upload limit.",
            )

        try:
            return import_model_package(
                owner_id=user["id"],
                package_bytes=content,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()


@app.post("/models/compare")
def compare_saved_models(
    http_request: Request,
    request: ModelComparisonRequest,
    user: dict = Depends(get_current_user),
):
    _require_csrf(http_request, user)

    try:
        return compare_models(
            owner_id=user["id"],
            model_ids=request.model_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/models/{model_id}/predict")
def predict_with_model(
    http_request: Request,
    model_id: str,
    request: PredictionRequest,
    user: dict = Depends(get_current_user),
):
    _require_csrf(http_request, user)

    try:
        return predict_model(
            model_id=model_id,
            rows=request.rows,
            owner_id=user["id"],
        )
    except ModelPredictionError as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction could not be generated.",
        ) from exc
    except ModelArtifactError as exc:
        raise HTTPException(
            status_code=500,
            detail="Saved model artifact is unavailable or invalid.",
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
