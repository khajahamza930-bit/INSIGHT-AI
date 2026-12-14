import os
from functools import lru_cache

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


def is_r2_enabled() -> bool:
    backend = os.environ.get("INSIGHT_AI_STORAGE_BACKEND", "local").strip().lower()

    if backend not in {"local", "r2"}:
        raise RuntimeError("INSIGHT_AI_STORAGE_BACKEND must be 'local' or 'r2'.")

    return backend == "r2"


def _validate_object_key(key: str) -> str:
    if (
        not isinstance(key, str)
        or not key
        or key.startswith("/")
        or "\\" in key
        or any(part in {"", ".", ".."} for part in key.split("/"))
    ):
        raise ValueError("Invalid object storage key.")

    return key


def _get_r2_configuration() -> tuple[str, str, str, str]:
    account_id = os.environ.get("CLOUDFLARE_R2_ACCOUNT_ID", "").strip()
    access_key = os.environ.get("CLOUDFLARE_R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("CLOUDFLARE_R2_SECRET_ACCESS_KEY", "")
    bucket = os.environ.get("CLOUDFLARE_R2_BUCKET", "").strip()

    if not all((account_id, access_key, secret_key, bucket)):
        raise RuntimeError(
            "Cloudflare R2 is enabled but its required environment "
            "configuration is incomplete."
        )

    endpoint = f"https://{account_id}.r2.cloudflarestorage.com"
    return endpoint, access_key, secret_key, bucket


@lru_cache(maxsize=1)
def _get_r2_client():
    endpoint, access_key, secret_key, _ = _get_r2_configuration()

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 3, "mode": "standard"},
        ),
    )


def put_object(key: str, content: bytes, content_type: str | None = None) -> None:
    key = _validate_object_key(key)

    if not isinstance(content, bytes) or not content:
        raise ValueError("Object content must be non-empty bytes.")

    _, _, _, bucket = _get_r2_configuration()
    arguments = {
        "Bucket": bucket,
        "Key": key,
        "Body": content,
    }

    if content_type:
        arguments["ContentType"] = content_type

    _get_r2_client().put_object(**arguments)


def get_object(key: str) -> bytes:
    key = _validate_object_key(key)
    _, _, _, bucket = _get_r2_configuration()

    response = _get_r2_client().get_object(Bucket=bucket, Key=key)
    body = response["Body"]

    try:
        return body.read()
    finally:
        body.close()


def object_exists(key: str) -> bool:
    key = _validate_object_key(key)
    _, _, _, bucket = _get_r2_configuration()

    try:
        _get_r2_client().head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")

        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            return False

        raise


def delete_object(key: str) -> None:
    key = _validate_object_key(key)
    _, _, _, bucket = _get_r2_configuration()

    _get_r2_client().delete_object(Bucket=bucket, Key=key)