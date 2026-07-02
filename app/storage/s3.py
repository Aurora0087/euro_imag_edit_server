import logging
from io import BytesIO

import boto3
from botocore.exceptions import ClientError

from app.config import settings

logger = logging.getLogger(__name__)


class S3Storage:
    def __init__(self):
        self.client = boto3.client(
            "s3",
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            region_name=settings.aws_region,
        )
        self.bucket = settings.s3_bucket

    def ensure_bucket(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
            logger.info("S3 bucket %s is accessible", self.bucket)
        except ClientError as exc:
            code = exc.response["Error"]["Code"]
            if code in ("404", "NoSuchBucket"):
                raise RuntimeError(
                    f"S3 bucket '{self.bucket}' does not exist. "
                    "Create it in the AWS console before starting the server."
                ) from exc
            raise

    def upload(self, object_name: str, data: BytesIO, content_type: str) -> None:
        data.seek(0)
        self.client.upload_fileobj(
            data,
            self.bucket,
            object_name,
            ExtraArgs={"ContentType": content_type},
        )

    def delete(self, *object_names: str) -> None:
        if not object_names:
            return
        self.client.delete_objects(
            Bucket=self.bucket,
            Delete={"Objects": [{"Key": name} for name in object_names], "Quiet": True},
        )

    def stream(self, object_name: str):
        """Return the S3 streaming body for the given object."""
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=object_name)
            return resp["Body"], resp.get("ContentType", "image/jpeg")
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None, None
            raise


storage = S3Storage()
