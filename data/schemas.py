"""Shared Pydantic v2 schemas for Track A (SLM Extraction) and Track B (Fraud ONNX)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


# -----------------------------------------------------------------------------
# Track A: Structured Invoice Extraction Schema
# -----------------------------------------------------------------------------
class InvoiceLineItem(BaseModel):
    description: str = Field(..., min_length=1, max_length=200)
    quantity: int = Field(..., ge=1, le=100_000)
    unit_price_cents: int = Field(..., ge=0)
    line_total_cents: int = Field(..., ge=0)

    @model_validator(mode="after")
    def verify_line_total(self) -> InvoiceLineItem:
        expected = self.quantity * self.unit_price_cents
        if self.line_total_cents != expected:
            raise ValueError(
                f"line_total_cents ({self.line_total_cents}) != quantity * unit_price_cents ({expected})"
            )
        return self


class InvoiceExtraction(BaseModel):
    invoice_number: str = Field(..., min_length=3, max_length=64)
    vendor_name: str = Field(..., min_length=2, max_length=120)
    invoice_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    due_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    currency: Literal["USD", "EUR", "GBP", "LKR"] = "USD"
    subtotal_cents: int = Field(..., ge=0)
    tax_cents: int = Field(..., ge=0)
    total_cents: int = Field(..., ge=0)
    line_items: list[InvoiceLineItem] = Field(..., min_length=1)
    risk_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def verify_totals(self) -> InvoiceExtraction:
        items_sum = sum(item.line_total_cents for item in self.line_items)
        if self.subtotal_cents != items_sum:
            raise ValueError(
                f"subtotal_cents ({self.subtotal_cents}) != sum(line_items) ({items_sum})"
            )
        if self.subtotal_cents + self.tax_cents != self.total_cents:
            raise ValueError(
                f"subtotal_cents + tax_cents ({self.subtotal_cents + self.tax_cents}) != total_cents ({self.total_cents})"
            )
        return self


# -----------------------------------------------------------------------------
# Track B: Payment Fraud / Anomaly Feature Contract
# -----------------------------------------------------------------------------
FRAUD_FEATURE_NAMES: tuple[str, ...] = (
    "amount",
    "hour_of_day",
    "tx_velocity_1h",
    "geo_distance_km",
    "device_trust_score",
    "account_age_days",
    "card_present",
    "is_international",
    "merchant_risk_score",
)


class FraudTransaction(BaseModel):
    transaction_id: str | None = None
    amount: float = Field(..., ge=0.01, le=1_000_000.0)
    hour_of_day: int = Field(..., ge=0, le=23)
    tx_velocity_1h: int = Field(..., ge=0, le=500)
    geo_distance_km: float = Field(..., ge=0.0, le=25_000.0)
    device_trust_score: float = Field(..., ge=0.0, le=1.0)
    account_age_days: int = Field(..., ge=0, le=36_500)
    card_present: int = Field(..., ge=0, le=1)
    is_international: int = Field(..., ge=0, le=1)
    merchant_risk_score: float = Field(..., ge=0.0, le=1.0)

    def to_feature_vector(self) -> list[float]:
        return [float(getattr(self, col)) for col in FRAUD_FEATURE_NAMES]
