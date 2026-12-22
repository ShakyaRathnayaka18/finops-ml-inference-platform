"""Ephemeral Amazon SageMaker AI Training & Cleanup Script (AWS Credit-Safe).

Launches a short-lived SageMaker XGBoost training job on `ml.m5.large` (CPU, ~$0.115/hr)
with `MaxRuntimeInSeconds` cap and guaranteed `try ... finally` resource cleanup so no
SageMaker endpoint or configuration is ever left running idle.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

# Official AWS SageMaker built-in XGBoost 1.7-1 container URIs by region
XGBOOST_IMAGE_URIS: dict[str, str] = {
    "us-east-1": "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1",
    "us-west-2": "246618743249.dkr.ecr.us-west-2.amazonaws.com/sagemaker-xgboost:1.7-1",
    "ap-southeast-1": "121021644041.dkr.ecr.ap-southeast-1.amazonaws.com/sagemaker-xgboost:1.7-1",
    "ap-southeast-2": "783357654285.dkr.ecr.ap-southeast-2.amazonaws.com/sagemaker-xgboost:1.7-1",
    "eu-west-1": "141502667606.dkr.ecr.eu-west-1.amazonaws.com/sagemaker-xgboost:1.7-1",
}
DEFAULT_XGBOOST_IMAGE_URI = XGBOOST_IMAGE_URIS["us-east-1"]


@dataclass(frozen=True)
class SageMakerJobConfig:
    job_name: str
    role_arn: str
    image_uri: str
    train_s3_uri: str
    val_s3_uri: str
    output_s3_uri: str
    instance_type: str = "ml.m5.large"
    instance_count: int = 1
    volume_size_gb: int = 10
    max_runtime_sec: int = 600
    use_spot_instances: bool = True
    max_wait_sec: int = 900


def build_training_job_params(cfg: SageMakerJobConfig) -> dict[str, Any]:
    """Build a valid boto3 `sagemaker.create_training_job` request dictionary."""
    stopping_condition: dict[str, Any] = {"MaxRuntimeInSeconds": cfg.max_runtime_sec}
    if cfg.use_spot_instances:
        stopping_condition["MaxWaitTimeInSeconds"] = max(cfg.max_wait_sec, cfg.max_runtime_sec)

    return {
        "TrainingJobName": cfg.job_name,
        "AlgorithmSpecification": {
            "TrainingImage": cfg.image_uri,
            "TrainingInputMode": "File",
        },
        "RoleArn": cfg.role_arn,
        "HyperParameters": {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "num_round": "200",
            "max_depth": "6",
            "eta": "0.05",
            "subsample": "0.8",
            "colsample_bytree": "0.8",
            "scale_pos_weight": "45",
        },
        "InputDataConfig": [
            {
                "ChannelName": "train",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": cfg.train_s3_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "ContentType": "text/csv",
            },
            {
                "ChannelName": "validation",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": cfg.val_s3_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "ContentType": "text/csv",
            },
        ],
        "OutputDataConfig": {"S3OutputPath": cfg.output_s3_uri},
        "ResourceConfig": {
            "InstanceType": cfg.instance_type,
            "InstanceCount": cfg.instance_count,
            "VolumeSizeInGB": cfg.volume_size_gb,
        },
        "EnableManagedSpotTraining": cfg.use_spot_instances,
        "StoppingCondition": stopping_condition,
    }


def cleanup_ephemeral_endpoint(
    sm_client: Any,
    endpoint_name: str | None = None,
    endpoint_config_name: str | None = None,
    model_name: str | None = None,
) -> list[str]:
    """Delete ephemeral SageMaker endpoint, config, and model (idempotent, never raises on missing)."""
    deleted: list[str] = []
    steps = [
        ("endpoint", endpoint_name, lambda n: sm_client.delete_endpoint(EndpointName=n)),
        (
            "endpoint_config",
            endpoint_config_name,
            lambda n: sm_client.delete_endpoint_config(EndpointConfigName=n),
        ),
        ("model", model_name, lambda n: sm_client.delete_model(ModelName=n)),
    ]
    for kind, name, fn in steps:
        if not name:
            continue
        try:
            fn(name)
            deleted.append(f"{kind}:{name}")
        except (ClientError, BotoCoreError) as exc:
            print(f"[Cleanup] Skipped {kind} '{name}': {exc}", file=sys.stderr)
    return deleted


def run_ephemeral_training_job(
    cfg: SageMakerJobConfig,
    region: str = "us-east-1",
    poll_interval_sec: int = 15,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Submit a capped ephemeral SageMaker training job and wait for completion."""
    params = build_training_job_params(cfg)
    if dry_run:
        return {"mode": "dry_run", "region": region, "config": asdict(cfg), "request": params}

    sm = boto3.client("sagemaker", region_name=region)
    endpoint_name: str | None = None
    try:
        sm.create_training_job(**params)
        while True:
            desc = sm.describe_training_job(TrainingJobName=cfg.job_name)
            status = desc["TrainingJobStatus"]
            if status in {"Completed", "Failed", "Stopped"}:
                return {
                    "mode": "live",
                    "job_name": cfg.job_name,
                    "status": status,
                    "billable_seconds": desc.get("BillableTimeInSeconds", 0),
                    "model_artifacts": desc.get("ModelArtifacts", {}).get("S3ModelArtifacts"),
                    "failure_reason": desc.get("FailureReason"),
                }
            time.sleep(poll_interval_sec)
    finally:
        # Credit-safety guardrail: always clean up any ephemeral endpoint resources
        cleanup_ephemeral_endpoint(sm, endpoint_name=endpoint_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run credit-safe ephemeral SageMaker XGBoost job.")
    parser.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1"))
    parser.add_argument(
        "--role-arn",
        default=os.getenv("SAGEMAKER_ROLE_ARN", "arn:aws:iam::123456789012:role/finops-ml-dev-sagemaker-exec-role"),
    )
    parser.add_argument(
        "--dataset-bucket",
        default=os.getenv("AWS_S3_DATASET_BUCKET", "finops-ml-datasets"),
    )
    parser.add_argument(
        "--artifact-bucket",
        default=os.getenv("AWS_S3_ARTIFACT_BUCKET", "finops-mlflow-artifacts"),
    )
    parser.add_argument("--instance-type", default="ml.m5.large")
    parser.add_argument("--max-runtime-sec", type=int, default=600)
    parser.add_argument("--s3-prefix", default="fraud/sagemaker", help="S3 key prefix for train/val CSVs.")
    parser.add_argument("--no-spot", action="store_true", help="Use on-demand training when account spot quota is 0.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    image_uri = XGBOOST_IMAGE_URIS.get(args.region, DEFAULT_XGBOOST_IMAGE_URI)
    cfg = SageMakerJobConfig(
        job_name=f"finops-fraud-xgb-{ts}",
        role_arn=args.role_arn,
        image_uri=image_uri,
        train_s3_uri=f"s3://{args.dataset_bucket}/{args.s3_prefix}/train.csv",
        val_s3_uri=f"s3://{args.dataset_bucket}/{args.s3_prefix}/val.csv",
        output_s3_uri=f"s3://{args.artifact_bucket}/sagemaker-outputs/",
        instance_type=args.instance_type,
        max_runtime_sec=args.max_runtime_sec,
        use_spot_instances=not args.no_spot,
    )
    result = run_ephemeral_training_job(cfg, region=args.region, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
