"""Pydantic schemas for the REST API."""
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config import V_FEATURES

# One required, finite number per feature. Strings, nulls, NaN and inf are rejected.
_fields = {name: (float, Field(strict=True, allow_inf_nan=False)) for name in V_FEATURES}
_fields["Amount"] = (float, Field(strict=True, allow_inf_nan=False, ge=0))

Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),  # unknown fields are rejected
    transaction_id=(Optional[str], None),
    **_fields,
)


class PredictionResponse(BaseModel):
    transaction_id: Optional[str] = None
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_version: str
    model_used: str            # "lightgbm" or "logistic_regression_fallback"
    fallback_used: bool
    warnings: List[str] = []   # e.g. values outside the training range


class HealthResponse(BaseModel):
    status: str
    model_version: str
    models_loaded: List[str]
    requests: int
    errors: int
    fallbacks: int
