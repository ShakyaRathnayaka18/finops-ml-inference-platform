# AWS Terraform IaC (`infra/terraform`)

Cost-safe, Free-Tier / \$200-credit-friendly AWS deployment for the FinOps ML & SLM Inference Platform:
- **Zero NAT Gateways & Zero EKS** — deploys ECS Fargate tasks in default VPC public subnets with `assign_public_ip = true`.
- **Private Versioned S3 Buckets (`s3_iam.tf`)** — encrypted (`AES256`) buckets for versioned datasets and MLflow/ONNX artifacts with 30-day noncurrent lifecycle cleanup.
- **Least-Privilege IAM Roles (`s3_iam.tf`)** — `ecs_task_execution`, `ecs_task` (S3 read + CloudWatch `FinOpsMLPlatform` metrics), and `sagemaker_execution` with `aws:SourceAccount` trust conditions.
- **Amazon ECR + ECS Fargate (`ecs_fargate.tf`)** — `0.25 vCPU / 512 MB` CPU Fargate task serving `<50ms` p95 ONNX fraud inference (scale `desired_count = 0` when idle).
- **CloudWatch Alarms (`cloudwatch.tf`)** — alarms for p95 latency (`> 50ms`), critical PSI feature drift (`> 0.25`), and ECS CPU (`> 80%`).
- **Ephemeral SageMaker AI (`../sagemaker/run_ephemeral_job.py`)** — spot-enabled `ml.m5.large` training job capped at 600s with automatic `try ... finally` endpoint cleanup.

## Usage

```powershell
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars

# Validate locally (no AWS credentials needed)
terraform fmt -check
terraform init -backend=false
terraform validate

# Deploy / Tear down on AWS
terraform init
terraform plan
terraform apply
terraform destroy
```
