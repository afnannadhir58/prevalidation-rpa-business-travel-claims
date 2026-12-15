"""
Layanan RPA Pre-Validation Gate (Tahap 4 — Explainable RPA Pre-Validation, Prefix 1 Causal-Only).

Alur Eksekusi Real-Time:
1. Pegawai mengajukan deklarasi perjalanan dinas (Event 1 / Prefix 1).
2. Pemeriksaan kelengkapan dokumen & aturan SOP (rule-based).
3. Model XGBoost Causal-Only (Prefix 1, Strict Temporal Cutoff) memprediksi probabilitas
   potensi deviasi terhadap varian SOP ideal (`sop_deviation`) dengan threshold terkunci
   dari Validation Set.
4. Cabang Keputusan:
   - Terindikasi potensi deviasi SOP / catatan aturan SOP -> Berikan feedback non-kausal
     berbasis SHAP (+ LLM/offline reasoner) & arahkan untuk pemeriksaan admin.
   - Tidak terindikasi deviasi -> Lanjutkan ke approval admin.
5. Keputusan akhir persetujuan TETAP berada pada proses approval yang berwenang.
"""

from pathlib import Path
import pickle
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CASE_ID_COL, MODELS_DIR
from src.explainability.llm_reasoner import LLMReasoningEngine
from src.explainability.shap_explainer import SHAPXGBoostExplainer
from src.modeling.xgboost_pipeline import _compute_batch_wait_hours


def build_causal_prefix1_row(
    case_id: str,
    amount: float,
    activity_1: str = "Declaration SUBMITTED by EMPLOYEE",
    role_1: str = "EMPLOYEE",
    resource_1: str = "STAFF MEMBER",
    submit_dayofweek: int = 1,
    submit_hour: int = 10,
    submit_month: int = 11,
    causal_history: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Membangun DataFrame 1 baris untuk inferensi Model XGBoost Causal-Only (Prefix 1 Event)
    saat pegawai pertama kali mengajukan deklarasi perjalanan dinas.
    """
    base_monday = pd.Timestamp(
        year=2026,
        month=max(1, min(12, int(submit_month))),
        day=1,
        hour=max(0, min(23, int(submit_hour))),
    )
    days_to_dow = (int(submit_dayofweek) - int(base_monday.dayofweek)) % 7
    ts_start = base_monday + pd.Timedelta(days=days_to_dow)
    b1_hours, b2_hours = _compute_batch_wait_hours(ts_start)

    clean_amt = np.nan if (amount is None or float(amount) <= 0.0) else float(amount)
    clean_log_amt = np.nan if pd.isna(clean_amt) else float(np.log1p(clean_amt))

    hist = causal_history or {}
    row = {
        CASE_ID_COL: str(case_id),
        "activity_1": str(activity_1),
        "role_1": str(role_1),
        "resource_1": str(resource_1),
        "submit_dow_cat": f"DOW_{int(submit_dayofweek)}",
        "submit_month_cat": f"M_{int(submit_month)}",
        "amount": clean_amt,
        "log_amount": clean_log_amt,
        "submit_hour": int(submit_hour),
        "submit_dayofweek": int(submit_dayofweek),
        "submit_month": int(submit_month),
        "is_fri_wknd_submit": 1 if int(submit_dayofweek) >= 4 else 0,
        "hours_to_next_batch1": float(b1_hours),
        "hours_to_next_batch2": float(b2_hours),
        "hist_sub_count_7d": float(hist.get("hist_sub_count_7d", 140.0)),
        "hist_sub_count_30d": float(hist.get("hist_sub_count_30d", 620.0)),
        "hist_active_wip_count": float(hist.get("hist_active_wip_count", 240.0)),
        "hist_amount_ratio_30d": (
            float(clean_amt / max(float(hist.get("ref_median_amount_30d", 55.0)), 1.0))
            if (not pd.isna(clean_amt) and "hist_amount_ratio_30d" not in hist)
            else float(hist.get("hist_amount_ratio_30d", 1.0))
        ),
        "hist_past_dev_rate_30d": float(hist.get("hist_past_dev_rate_30d", 0.14)),
        "hist_past_dev_rate_90d": float(hist.get("hist_past_dev_rate_90d", 0.16)),
    }
    return pd.DataFrame([row])


class CausalSOPPrevalidationService:
    """
    Layanan RPA Pre-Validation berbasis Model XGBoost Causal-Only (Prefix 1, Strict Cutoff).

    Batasan Konseptual & Alur RPA:
    1. Employee submits declaration
    2. RPA Pre-Validation:
       a. Pemeriksaan kelengkapan dokumen & aturan SOP (rule-based)
       b. XGBoost Causal-Only -> Prediksi potensi deviasi terhadap varian SOP ideal (`sop_deviation`)
          menggunakan threshold terkunci dari Validation Set.
    3. Cabang Keputusan:
       - Potensi deviasi / catatan SOP -> Berikan feedback SHAP (non-kausal) & arahkan untuk pemeriksaan admin.
       - Tidak terindikasi deviasi     -> Lanjutkan ke approval admin.
    4. Keputusan akhir TETAP berada pada proses approval yang berwenang.
    """

    def __init__(self, model_bundle_path: Optional[Path] = None):
        self.bundle_path = model_bundle_path or (
            MODELS_DIR / "xgboost_model_prefix_1_historical_chronological.pkl"
        )
        if not self.bundle_path.exists():
            raise FileNotFoundError(
                f"Artefak Causal-Only tidak ditemukan di {self.bundle_path}. "
                "Jalankan `python src/main.py` atau `notebooks/04_xgboost_model.ipynb` terlebih dahulu."
            )
        with open(self.bundle_path, "rb") as f:
            self.bundle = pickle.load(f)

        self.model = self.bundle["model"]
        self.preprocessor = self.bundle["preprocessor"]
        self.feature_cols: List[str] = list(self.bundle["feature_cols"])
        self.locked_thresholds: Dict[str, float] = dict(
            self.bundle.get(
                "locked_thresholds",
                {"default_050": 0.50, "val_recall_60": float(self.bundle.get("optimal_threshold", 0.12))},
            )
        )
        self.recommended_threshold: float = float(
            self.bundle.get("rpa_recommended_threshold", self.bundle.get("optimal_threshold", 0.12))
        )
        self.strict_threshold: float = float(
            self.bundle.get("rpa_strict_threshold", self.locked_thresholds.get("val_recall_70", 0.10))
        )
        self.causal_history_defaults: Dict[str, float] = dict(
            self.bundle.get("causal_history_defaults", {})
        )
        self.validity_audit: Dict[str, Any] = dict(
            self.bundle.get("chronological_validity_audit", {})
        )

        self.shap_explainer = SHAPXGBoostExplainer(
            model=self.model,
            preprocessor=self.preprocessor,
            feature_cols=self.feature_cols,
        )

    def evaluate_submission(
        self,
        prefix1_row_df: pd.DataFrame,
        rule_check_issues: Optional[List[str]] = None,
        threshold: Optional[float] = None,
        llm_provider: str = "offline_smart",
        llm_api_key: Optional[str] = None,
        llm_model_name: Optional[str] = None,
        llm_base_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        th = float(threshold) if threshold is not None else self.recommended_threshold
        issues = list(rule_check_issues or [])

        X_row = prefix1_row_df[self.feature_cols].iloc[[0]]
        X_enc = self.preprocessor.transform(X_row)
        dev_prob = float(self.model.predict_proba(X_enc)[0, 1])

        model_flagged = bool(dev_prob >= th)
        rule_flagged = bool(len(issues) > 0)
        is_flagged = bool(model_flagged or rule_flagged)

        if is_flagged:
            rpa_decision = "Terindikasi Potensi Deviasi SOP — Arahkan untuk Pemeriksaan Admin"
            rpa_route_code = "FLAGGED_FOR_ADMIN_REVIEW"
        else:
            rpa_decision = "Tidak Terindikasi Deviasi SOP — Lanjutkan ke Approval Admin"
            rpa_route_code = "PROCEED_TO_ADMIN_APPROVAL"

        row_obj = prefix1_row_df.iloc[0]
        amt_val = row_obj.get("amount", np.nan)
        amt_display = "Tidak Diketahui" if pd.isna(amt_val) else f"{float(amt_val):.2f} EUR"

        prediction_summary = {
            "is_blocked_by_rpa": is_flagged,
            "is_flagged_for_admin_review": is_flagged,
            "model_flagged": model_flagged,
            "rule_flagged": rule_flagged,
            "rule_check_issues": issues,
            "rpa_route_code": rpa_route_code,
            "rpa_decision": rpa_decision,
            "error_probability": round(dev_prob, 4),
            "sop_deviation_probability": round(dev_prob, 4),
            "threshold_used": round(th, 4),
            "locked_thresholds": self.locked_thresholds,
            "current_station": "Pra-Validasi Awal (Prefix 1)",
            "predicted_pathway_label": (
                "Potensi Deviasi Varian SOP" if model_flagged else "Sesuai Varian SOP Ideal"
            ),
            "predicted_risk_label": (
                "Diarahkan ke Pemeriksaan Admin" if is_flagged else "Lanjut Approval Admin"
            ),
            "pm_bottleneck_severity_score": round(dev_prob * 100.0, 1),
            "pm_station_rejection_rate": 0.0,
            "pm_station_error_risk_index": round(dev_prob * 100.0, 1),
            "authority_note": "Keputusan akhir persetujuan tetap berada pada proses approval yang berwenang.",
        }

        case_input_meta = {
            "case_id": str(row_obj.get(CASE_ID_COL, "DECL_NEW")),
            "prefix_length": 1,
            "activity_1": str(row_obj.get("activity_1", "Declaration SUBMITTED by EMPLOYEE")),
            "activity_2": "-",
            "activity_3": "-",
            "amount_display": amt_display,
            "prefix_elapsed_hours": 0.0,
        }

        shap_explanation = self.shap_explainer.explain_single_instance(
            prefix1_row_df, top_k=6
        )
        reasoner = LLMReasoningEngine(
            provider=llm_provider,
            api_key=llm_api_key,
            model_name=llm_model_name,
            base_url=llm_base_url,
        )
        llm_output = reasoner.generate_reasoning(
            case_input=case_input_meta,
            prediction_summary=prediction_summary,
            shap_explanation=shap_explanation,
        )

        return {
            "enriched_row_df": prefix1_row_df,
            "case_input": case_input_meta,
            "prediction": prediction_summary,
            "shap_explanation": shap_explanation,
            "llm_reasoning": llm_output,
        }
