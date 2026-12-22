# -----------------------------------------------------------------------------
# Cost-Safe Networking (Default VPC Public Subnets — ZERO NAT Gateways)
# -----------------------------------------------------------------------------
data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

# -----------------------------------------------------------------------------
# Amazon ECR Repository for FastAPI + ONNX Inference Container
# -----------------------------------------------------------------------------
resource "aws_ecr_repository" "inference_api" {
  name                 = "${local.name_prefix}-inference-api"
  image_tag_mutability = "MUTABLE"
  force_delete         = var.environment == "dev"

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "inference_api" {
  repository = aws_ecr_repository.inference_api.name
  policy = jsonencode({
    rules = [
      {
        rulePriority = 1
        description  = "Keep only the last 5 container images to minimize ECR storage cost"
        selection = {
          tagStatus   = "any"
          countType   = "imageCountMoreThan"
          countNumber = 5
        }
        action = {
          type = "expire"
        }
      }
    ]
  })
}

# -----------------------------------------------------------------------------
# Amazon ECS Fargate Service (CPU ONNX Serving — <50ms p95, No Idle GPU Cost)
# -----------------------------------------------------------------------------
resource "aws_cloudwatch_log_group" "inference_api" {
  name              = "/ecs/${local.name_prefix}-inference-api"
  retention_in_days = 7
}

resource "aws_security_group" "inference_api" {
  name        = "${local.name_prefix}-inference-api-sg"
  description = "Allow HTTP 8000 access to FastAPI ONNX Inference Service"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "FastAPI HTTP"
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description = "Outbound HTTPS and S3/ECR access"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_ecs_cluster" "main" {
  name = "${local.name_prefix}-cluster"
}

resource "aws_ecs_task_definition" "inference_api" {
  family                   = "${local.name_prefix}-inference-api"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = tostring(var.ecs_cpu)
  memory                   = tostring(var.ecs_memory)
  execution_role_arn       = aws_iam_role.ecs_task_execution.arn
  task_role_arn            = aws_iam_role.ecs_task.arn

  container_definitions = jsonencode([
    {
      name      = "inference-api"
      image     = "${aws_ecr_repository.inference_api.repository_url}:${var.container_image_tag}"
      essential = true
      portMappings = [
        {
          containerPort = 8000
          protocol      = "tcp"
        }
      ]
      environment = [
        { name = "API_PORT", value = "8000" },
        { name = "AWS_REGION", value = var.aws_region },
        { name = "AWS_S3_DATASET_BUCKET", value = aws_s3_bucket.datasets.bucket },
        { name = "AWS_S3_ARTIFACT_BUCKET", value = aws_s3_bucket.mlflow_artifacts.bucket },
        { name = "FRAUD_THRESHOLD", value = var.fraud_threshold },
        { name = "SLM_BACKEND", value = "mock" }
      ]
      healthCheck = {
        command     = ["CMD-SHELL", "curl -sf http://localhost:8000/health || exit 1"]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 15
      }
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.inference_api.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "ecs"
        }
      }
    }
  ])
}

resource "aws_ecs_service" "inference_api" {
  name            = "${local.name_prefix}-inference-api"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.inference_api.arn
  desired_count   = var.desired_count
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.inference_api.id]
    assign_public_ip = true
  }
}
