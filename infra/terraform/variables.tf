variable "project_name" {
  description = "Short prefix for all FinOps ML Platform AWS resources"
  type        = string
  default     = "finops-ml"
}

variable "environment" {
  description = "Deployment environment (dev, staging, prod)"
  type        = string
  default     = "dev"
}

variable "aws_region" {
  description = "AWS region for deployment"
  type        = string
  default     = "us-east-1"
}

variable "container_image_tag" {
  description = "ECR image tag for the FastAPI ONNX inference service"
  type        = string
  default     = "latest"
}

variable "desired_count" {
  description = "Number of ECS Fargate tasks (set to 0 when idle to save credits)"
  type        = number
  default     = 1
}

variable "ecs_cpu" {
  description = "Fargate task CPU units (256 = 0.25 vCPU, sufficient for <50ms ONNX inference)"
  type        = number
  default     = 256
}

variable "ecs_memory" {
  description = "Fargate task memory in MiB"
  type        = number
  default     = 512
}

variable "fraud_threshold" {
  description = "Decision threshold for fraud classification"
  type        = string
  default     = "0.705"
}

variable "drift_psi_critical" {
  description = "Critical Population Stability Index (PSI) alert threshold"
  type        = number
  default     = 0.25
}
