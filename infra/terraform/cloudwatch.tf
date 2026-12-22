# -----------------------------------------------------------------------------
# Amazon CloudWatch Alarms (Latency SLO, Feature Drift PSI, ECS CPU)
# -----------------------------------------------------------------------------
resource "aws_cloudwatch_metric_alarm" "fraud_p95_latency" {
  alarm_name          = "${local.name_prefix}-fraud-p95-latency-breach"
  alarm_description   = "Triggers when Track B ONNX fraud inference p95 latency exceeds 50ms SLO."
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  metric_name         = "FraudInferenceP95LatencyMs"
  namespace           = "FinOpsMLPlatform"
  period              = 60
  statistic           = "Average"
  threshold           = 50
  treat_missing_data  = "notBreaching"
}

resource "aws_cloudwatch_metric_alarm" "feature_drift_psi_critical" {
  alarm_name          = "${local.name_prefix}-feature-drift-psi-critical"
  alarm_description   = "Triggers when max Population Stability Index (PSI) exceeds critical threshold (0.25)."
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "FeatureDriftMaxPSI"
  namespace           = "FinOpsMLPlatform"
  period              = 60
  statistic           = "Maximum"
  threshold           = var.drift_psi_critical
  treat_missing_data  = "notBreaching"
}

resource "aws_cloudwatch_metric_alarm" "ecs_high_cpu" {
  alarm_name          = "${local.name_prefix}-ecs-high-cpu"
  alarm_description   = "Triggers when ECS Fargate ONNX inference service CPU exceeds 80%."
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 3
  metric_name         = "CPUUtilization"
  namespace           = "AWS/ECS"
  period              = 60
  statistic           = "Average"
  threshold           = 80
  treat_missing_data  = "notBreaching"

  dimensions = {
    ClusterName = aws_ecs_cluster.main.name
    ServiceName = aws_ecs_service.inference_api.name
  }
}
