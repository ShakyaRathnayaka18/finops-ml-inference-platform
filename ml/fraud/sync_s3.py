"""Sync Track B fraud datasets and ONNX artifacts to S3 (LocalStack locally or AWS S3)."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


@dataclass(frozen=True)
class S3UploadTarget:
    local_path: Path
    bucket: str
    key: str


def build_s3_client() -> boto3.client:
    endpoint_url = os.getenv("AWS_ENDPOINT_URL") or None
    region = os.getenv("AWS_REGION", "us-east-1")
    return boto3.client(
        "s3",
        region_name=region,
        endpoint_url=endpoint_url,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "test"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "test"),
    )


def ensure_bucket_exists(client: boto3.client, bucket: str, region: str) -> None:
    try:
        client.head_bucket(Bucket=bucket)
    except ClientError:
        if region == "us-east-1":
            client.create_bucket(Bucket=bucket)
        else:
            client.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )


def collect_fraud_sync_targets(
    version: str = "v1",
    dataset_bucket: str | None = None,
    artifact_bucket: str | None = None,
) -> list[S3UploadTarget]:
    ds_bucket = dataset_bucket or os.getenv("AWS_S3_DATASET_BUCKET", "finops-ml-datasets")
    art_bucket = artifact_bucket or os.getenv("AWS_S3_ARTIFACT_BUCKET", "finops-mlflow-artifacts")

    targets: list[S3UploadTarget] = []
    fraud_data_dir = ROOT_DIR / "data" / "processed" / "fraud"
    for name in ("train.csv", "val.csv", "test.csv", "drifted_batch.csv"):
        path = fraud_data_dir / name
        if path.exists():
            targets.append(S3UploadTarget(path, ds_bucket, f"fraud/{version}/{name}"))

    fraud_art_dir = ROOT_DIR / "artifacts" / "fraud"
    for name in (
        "fraud_model.onnx",
        "model_metadata.json",
        "reference_stats.json",
        "leaderboard.json",
    ):
        path = fraud_art_dir / name
        if path.exists():
            targets.append(S3UploadTarget(path, art_bucket, f"fraud/{version}/{name}"))

    return targets


def sync_targets_to_s3(targets: list[S3UploadTarget], dry_run: bool = False) -> list[str]:
    if not targets:
        return []

    if dry_run:
        return [f"[DRY-RUN] s3://{t.bucket}/{t.key} <- {t.local_path}" for t in targets]

    client = build_s3_client()
    region = os.getenv("AWS_REGION", "us-east-1")
    seen_buckets: set[str] = set()
    uploaded_uris: list[str] = []

    for target in targets:
        if target.bucket not in seen_buckets:
            ensure_bucket_exists(client, target.bucket, region)
            seen_buckets.add(target.bucket)
        client.upload_file(str(target.local_path), target.bucket, target.key)
        uploaded_uris.append(f"s3://{target.bucket}/{target.key}")

    return uploaded_uris


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Track B datasets & ONNX artifacts to S3.")
    parser.add_argument("--version", default="v1", help="Artifact/dataset version prefix in S3.")
    parser.add_argument("--dry-run", action="store_true", help="Print upload targets without calling S3.")
    args = parser.parse_args()

    targets = collect_fraud_sync_targets(version=args.version)
    if not targets:
        print("No Track B datasets or artifacts found to sync.", file=sys.stderr)
        sys.exit(1)

    try:
        results = sync_targets_to_s3(targets, dry_run=args.dry_run)
        for line in results:
            print(f"Synced: {line}")
    except (BotoCoreError, ClientError) as exc:
        print(f"S3 sync failed (is LocalStack/AWS reachable?): {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
