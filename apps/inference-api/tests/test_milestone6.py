"""Milestone 6 Tests: AWS Terraform Guardrails, Ephemeral SageMaker Cleanup & CI Workflow."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import yaml
from infra.sagemaker.run_ephemeral_job import (
    DEFAULT_XGBOOST_IMAGE_URI,
    SageMakerJobConfig,
    build_training_job_params,
    cleanup_ephemeral_endpoint,
    run_ephemeral_training_job,
)

ROOT_DIR = Path(__file__).resolve().parents[3]


def test_sagemaker_dry_run_and_spot_cap_guardrails() -> None:
    cfg = SageMakerJobConfig(
        job_name="finops-fraud-xgb-test",
        role_arn="arn:aws:iam::123456789012:role/finops-ml-dev-sagemaker-exec-role",
        image_uri=DEFAULT_XGBOOST_IMAGE_URI,
        train_s3_uri="s3://finops-ml-datasets/fraud/v1/train.csv",
        val_s3_uri="s3://finops-ml-datasets/fraud/v1/val.csv",
        output_s3_uri="s3://finops-mlflow-artifacts/sagemaker-outputs/",
        max_runtime_sec=600,
        use_spot_instances=True,
    )
    params = build_training_job_params(cfg)
    assert params["EnableManagedSpotTraining"] is True
    assert params["StoppingCondition"]["MaxRuntimeInSeconds"] == 600
    assert params["ResourceConfig"]["InstanceType"] == "ml.m5.large"

    dry = run_ephemeral_training_job(cfg, dry_run=True)
    assert dry["mode"] == "dry_run"
    assert dry["request"]["TrainingJobName"] == "finops-fraud-xgb-test"


def test_sagemaker_cleanup_deletes_endpoint_config_and_model() -> None:
    mock_sm = MagicMock()
    deleted = cleanup_ephemeral_endpoint(
        mock_sm,
        endpoint_name="ep-temp",
        endpoint_config_name="ep-cfg-temp",
        model_name="model-temp",
    )
    assert deleted == ["endpoint:ep-temp", "endpoint_config:ep-cfg-temp", "model:model-temp"]
    mock_sm.delete_endpoint.assert_called_once_with(EndpointName="ep-temp")
    mock_sm.delete_endpoint_config.assert_called_once_with(EndpointConfigName="ep-cfg-temp")
    mock_sm.delete_model.assert_called_once_with(ModelName="model-temp")


def test_terraform_files_exist_and_enforce_zero_nat_gateway_guardrail() -> None:
    tf_dir = ROOT_DIR / "infra" / "terraform"
    expected_files = [
        "versions.tf",
        "variables.tf",
        "s3_iam.tf",
        "ecs_fargate.tf",
        "cloudwatch.tf",
        "outputs.tf",
        "terraform.tfvars.example",
    ]
    combined_tf = ""
    for fname in expected_files:
        fpath = tf_dir / fname
        assert fpath.exists(), f"Missing Terraform file: {fname}"
        combined_tf += "\n" + fpath.read_text(encoding="utf-8")

    # Credit-safety guardrail: zero NAT Gateways, zero EKS clusters
    assert "aws_nat_gateway" not in combined_tf
    assert "aws_eks_cluster" not in combined_tf
    assert "aws_s3_bucket_public_access_block" in combined_tf
    assert "aws_cloudwatch_metric_alarm" in combined_tf


def test_github_actions_ci_workflow_is_valid_yaml() -> None:
    ci_path = ROOT_DIR / ".github" / "workflows" / "ci.yml"
    assert ci_path.exists()
    workflow = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert "jobs" in workflow
    assert "lint-and-test" in workflow["jobs"]
    assert "terraform-validate" in workflow["jobs"]
