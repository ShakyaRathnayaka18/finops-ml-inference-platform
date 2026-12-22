#!/usr/bin/env bash
set -euo pipefail

echo "[LocalStack Init] Creating S3 buckets for datasets and MLflow artifacts..."
awslocal s3 mb s3://finops-ml-datasets --region us-east-1 >/dev/null 2>&1 || true
awslocal s3 mb s3://finops-mlflow-artifacts --region us-east-1 >/dev/null 2>&1 || true
echo "[LocalStack Init] Ready: s3://finops-ml-datasets & s3://finops-mlflow-artifacts"
