output "datasets_bucket_name" {
  description = "S3 bucket storing versioned Track A & Track B datasets"
  value       = aws_s3_bucket.datasets.bucket
}

output "mlflow_artifacts_bucket_name" {
  description = "S3 bucket storing MLflow runs, ONNX models, and drift baselines"
  value       = aws_s3_bucket.mlflow_artifacts.bucket
}

output "ecr_repository_url" {
  description = "Amazon ECR repository URL for finops-inference-api"
  value       = aws_ecr_repository.inference_api.repository_url
}

output "ecs_cluster_name" {
  description = "ECS Fargate cluster name"
  value       = aws_ecs_cluster.main.name
}

output "ecs_service_name" {
  description = "ECS Fargate service name"
  value       = aws_ecs_service.inference_api.name
}

output "sagemaker_execution_role_arn" {
  description = "Least-privilege IAM role ARN for ephemeral SageMaker training/benchmark jobs"
  value       = aws_iam_role.sagemaker_execution.arn
}
