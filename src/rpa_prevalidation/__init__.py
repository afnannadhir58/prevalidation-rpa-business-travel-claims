"""
Subpaket RPA Pre-Validation (Tahap 4 — Prefix 1 Causal-Only):
Orkestrator real-time yang menghubungkan Rule-Based SOP Check -> XGBoost Causal-Only (Prefix 1)
-> SHAP TreeExplainer -> LLM / Offline SHAP-Grounded Reasoning.
"""

from src.rpa_prevalidation.prevalidation_gate import (
    CausalSOPPrevalidationService,
    build_causal_prefix1_row,
)

__all__ = [
    "CausalSOPPrevalidationService",
    "build_causal_prefix1_row",
]
