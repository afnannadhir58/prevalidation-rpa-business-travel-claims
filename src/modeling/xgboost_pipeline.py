"""
Tahap 3: Pemodelan Prediktif XGBoost Classifier — Prefix 1 Causal-Only (RPA Pre-Validation).

Spesifikasi Utama:
- Model       : XGBoost Classifier (`binary:logistic`)
- Pendekatan  : Prefix 1 Event (informasi saat pegawai pertama kali mengajukan klaim)
- Target      : `sop_deviation` (0 = Patuh SOP Ideal, 1 = Potensi Deviasi Varian SOP)
- Validasi    : Strict Temporal Cutoff Chronological Split (70% Training / 20% Validation / 10% Testing)
                bebas artefak ERP `Amount <= 0`, serta perbandingan dengan Stratified Split
- Fitur       : Eksperimen A (Baseline 13 fitur), B (SOP Enhanced 14 fitur),
                dan C (Causal-Only Historical Enhanced 19 fitur — 100% masa lalu sebelum `ts_start`)
- Encoding    : One-Hot Encoding (Scikit-Learn) + StandardScaler (fit strictly pada Training Set)
- Threshold   : Dikunci pada Validation Set (mis. Val Target Recall >= 0.60) lalu diuji pada Testing Set
"""

import json
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    ACTIVITY_COL,
    AMOUNT_COL,
    CASE_ID_COL,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REJECTION_KEYWORD,
    REPORTS_DIR,
    RESOURCE_COL,
    ROLE_COL,
    SOP_COMPLIANT_VARIANTS,
    TEST_RATIO,
    TIMESTAMP_COL,
    TRAIN_RATIO,
    VAL_RATIO,
)


def _get_valid_sop_prefixes(max_k: int = 1) -> Dict[int, set]:
    """Membangun himpunan awalan urutan aktivitas yang valid sesuai `SOP_COMPLIANT_VARIANTS`."""
    valid: Dict[int, set] = {k: set() for k in range(1, max_k + 1)}
    for variant in SOP_COMPLIANT_VARIANTS:
        for k in range(1, min(max_k, len(variant)) + 1):
            valid[k].add(tuple(variant[:k]))
    return valid


def _compute_batch_wait_hours(ts: pd.Timestamp) -> Tuple[float, float]:
    """
    Menghitung selisih jam dari timestamp `ts` menuju jadwal batch pembayaran sistem berikutnya
    (Senin=0 atau Kamis=3 pukul 16:00), murni berdasarkan kalender saat event terjadi.
    """
    dow = int(ts.dayofweek)
    hour_float = float(ts.hour) + float(ts.minute) / 60.0 + float(ts.second) / 3600.0

    batch_waits: List[float] = []
    for d_offset in range(0, 15):
        cand_dow = (dow + d_offset) % 7
        if cand_dow in (0, 3):
            wait_h = d_offset * 24.0 + (16.0 - hour_float)
            if wait_h > 1.0:
                batch_waits.append(wait_h)
            if len(batch_waits) >= 2:
                break

    b1 = batch_waits[0] if len(batch_waits) >= 1 else 48.0
    b2 = batch_waits[1] if len(batch_waits) >= 2 else 120.0
    return float(b1), float(b2)


def _estimate_remaining_sop_steps(last_act: str) -> int:
    """Mengestimasi sisa langkah SOP berdasarkan aktivitas terakhir yang sudah diamati di prefix."""
    if last_act == "Payment Handled":
        return 0
    if last_act == "Request Payment":
        return 1
    if last_act == "Declaration FINAL_APPROVED by SUPERVISOR":
        return 2
    if last_act in (
        "Declaration APPROVED by BUDGET OWNER",
        "Declaration APPROVED by PRE_APPROVER",
    ):
        return 3
    if last_act == "Declaration APPROVED by ADMINISTRATION":
        return 4
    if REJECTION_KEYWORD in last_act:
        return 5
    return 4


def build_prefix_dataset(
    df: pd.DataFrame,
    prefix_lengths: Tuple[int, ...] = (1,),
    target_mode: str = "sop_deviation",
) -> pd.DataFrame:
    """
    Membangun dataset berbasis Prefix 2 - 3 Event secara STRICTLY ZERO GLOBAL LEAKAGE.
    Seluruh fitur hanya dihitung dari informasi real-time yang tersedia saat Event ke-k berlangsung:
    - Activity (`activity_1..3`, `transition_1_2`, `transition_2_3`)
    - Role (`role_1..3`, `role_pair_1_2`, `role_pair_2_3`)
    - Resource (`resource_1..3`)
    - Amount (`amount`, `log_amount` dengan artefak ERP `Amount == 0.0` diubah ke `NaN`)
    - Durasi tunggu antar event pada prefix & siklus kalender jadwal batch pembayaran (Senin/Kamis).

    Mendukung 5 mode target:
    - Multiclass:
      1. `multiclass_pathway`         : 0=Patuh SOP Ideal, 1=Bypass SOP, 2=Rejection/Rework Loop
      2. `multiclass_bottleneck_risk` : 0=Cepat (<=5 hari), 1=Normal (5-12 hari), 2=Bottleneck (>12 hari / Gagal)
    - Biner Pembanding:
      3. `sop_deviation`              : 0=Patuh SOP Ideal, 1=Deviasi SOP
      4. `has_rejection`              : 0=Tanpa Rejection, 1=Mengalami Rejection
      5. `bottleneck_slow_case`       : 0=Normal (<= Median 7.35 hari), 1=Bottleneck (> Median / Gagal)
    """
    compliant_set = set(SOP_COMPLIANT_VARIANTS)
    sorted_df = df.sort_values(by=[CASE_ID_COL, TIMESTAMP_COL, "event_index"]).copy()

    grouped = sorted_df.groupby(CASE_ID_COL, sort=False)
    traces = grouped[ACTIVITY_COL].apply(tuple)
    start_times = grouped[TIMESTAMP_COL].min()
    end_times = grouped[TIMESTAMP_COL].max()
    case_durations_days = (end_times - start_times).dt.total_seconds() / 86400.0
    completed_payment = traces.apply(lambda t: len(t) > 0 and t[-1] == "Payment Handled")
    median_completed_days = float(case_durations_days[completed_payment].median())

    case_labels: Dict[str, int] = {}
    for cid, trace_tuple in traces.items():
        is_comp = trace_tuple in compliant_set
        has_rej = any(REJECTION_KEYWORD in act for act in trace_tuple)
        is_paid = bool(completed_payment.loc[cid])
        dur_d = float(case_durations_days.loc[cid])

        if target_mode == "multiclass_pathway":
            if is_comp:
                case_labels[cid] = 0  # Patuh SOP Ideal
            elif (not has_rej) and is_paid:
                case_labels[cid] = 1  # Bypass SOP (Lewati Travel Admin, Tetap Dibayar)
            else:
                case_labels[cid] = 2  # Rejection / Rework Loop
        elif target_mode == "multiclass_bottleneck_risk":
            if (not is_paid) or (dur_d > 12.0):
                case_labels[cid] = 2  # Bottleneck Berat (> 12 Hari) atau Gagal
            elif dur_d <= 5.0:
                case_labels[cid] = 0  # Cepat / Lancar (<= 5 Hari)
            else:
                case_labels[cid] = 1  # Normal / Sedang (5 - 12 Hari)
        elif target_mode == "sop_deviation":
            case_labels[cid] = 0 if is_comp else 1
        elif target_mode == "has_rejection":
            case_labels[cid] = 1 if has_rej else 0
        elif target_mode == "bottleneck_slow_case":
            case_labels[cid] = 1 if ((not is_paid) or (dur_d > median_completed_days)) else 0
        elif target_mode == "station_bottleneck_error":
            # Target sesuai skenario user: Error/Bermasalah di Stasiun Rawan (Rejection / Bottleneck Berat > 12 Hari / Gagal)
            case_labels[cid] = 1 if (has_rej or (not is_paid) or (dur_d > 12.0)) else 0
        else:
            raise ValueError(f"target_mode tidak dikenali: {target_mode}")

    max_k = max(prefix_lengths)
    prefix_events_df = sorted_df[sorted_df["event_index"] <= max_k].copy()

    records: List[Dict[str, Any]] = []
    for cid, group in prefix_events_df.groupby(CASE_ID_COL, sort=False):
        n_avail = len(group)
        acts = group[ACTIVITY_COL].tolist()
        roles = group[ROLE_COL].tolist()
        resources = group[RESOURCE_COL].tolist()
        timestamps = group[TIMESTAMP_COL].tolist()
        raw_amount = float(group[AMOUNT_COL].iloc[0])

        # Tangani artefak ERP BPI 2020: Amount == 0.0 (98.1% terjadi pada kasus gagal) -> NaN
        clean_amount = np.nan if raw_amount <= 0.0 else raw_amount
        clean_log_amount = np.nan if pd.isna(clean_amount) else float(np.log1p(clean_amount))

        ts_start = timestamps[0]
        submit_hour = int(ts_start.hour)
        submit_dow = int(ts_start.dayofweek)
        submit_month = int(ts_start.month)
        is_fri_wknd_submit = 1 if submit_dow >= 4 else 0

        for k in prefix_lengths:
            if n_avail < k:
                continue
            # Lewati 1 kasus anomali di mana Payment Handled sudah selesai pada event ke-3
            if "Payment Handled" in acts[:k]:
                continue

            ts_last = timestamps[k - 1]
            last_hour = int(ts_last.hour)
            last_dow = int(ts_last.dayofweek)
            is_fri_wknd_last = 1 if last_dow >= 4 else 0

            elapsed_hours = max((ts_last - ts_start).total_seconds() / 3600.0, 0.0)
            wait_1_to_2_hours = (
                max((timestamps[1] - timestamps[0]).total_seconds() / 3600.0, 0.0)
                if k >= 2
                else 0.0
            )
            wait_2_to_3_hours = (
                max((timestamps[2] - timestamps[1]).total_seconds() / 3600.0, 0.0)
                if k >= 3
                else 0.0
            )

            act_1 = acts[0] if k >= 1 else "NONE"
            act_2 = acts[1] if k >= 2 else "NONE"
            act_3 = acts[2] if k >= 3 else "NONE"
            last_act = acts[k - 1]

            role_1 = roles[0] if k >= 1 else "NONE"
            role_2 = roles[1] if k >= 2 else "NONE"
            role_3 = roles[2] if k >= 3 else "NONE"

            res_1 = resources[0] if k >= 1 else "NONE"
            res_2 = resources[1] if k >= 2 else "NONE"
            res_3 = resources[2] if k >= 3 else "NONE"

            rem_steps = _estimate_remaining_sop_steps(last_act)
            b1_hours, b2_hours = _compute_batch_wait_hours(ts_last)
            est_rem_hours = (
                b1_hours
                if rem_steps <= 1
                else (b2_hours if rem_steps == 2 else b2_hours + (rem_steps - 2) * 36.0)
            )
            projected_total_hours = elapsed_hours + est_rem_hours

            records.append(
                {
                    CASE_ID_COL: cid,
                    "prefix_length": int(k),
                    "activity_1": act_1,
                    "activity_2": act_2,
                    "activity_3": act_3,
                    "role_1": role_1,
                    "role_2": role_2,
                    "role_3": role_3,
                    "resource_1": res_1,
                    "resource_2": res_2,
                    "resource_3": res_3,
                    "transition_1_2": f"{act_1} -> {act_2}",
                    "transition_2_3": f"{act_2} -> {act_3}",
                    "role_pair_1_2": f"{role_1} -> {role_2}",
                    "role_pair_2_3": f"{role_2} -> {role_3}",
                    "submit_dow_cat": f"DOW_{submit_dow}",
                    "last_dow_cat": f"DOW_{last_dow}",
                    "submit_month_cat": f"M_{submit_month}",
                    "amount": clean_amount,
                    "log_amount": clean_log_amount,
                    "wait_1_to_2_hours": wait_1_to_2_hours,
                    "wait_2_to_3_hours": wait_2_to_3_hours,
                    "prefix_elapsed_hours": elapsed_hours,
                    "log_wait_1_to_2": float(np.log1p(wait_1_to_2_hours)),
                    "log_wait_2_to_3": float(np.log1p(wait_2_to_3_hours)),
                    "log_prefix_elapsed": float(np.log1p(elapsed_hours)),
                    "max_step_wait_hours": max(wait_1_to_2_hours, wait_2_to_3_hours),
                    "wait_acceleration": wait_2_to_3_hours - wait_1_to_2_hours,
                    "remaining_min_steps": rem_steps,
                    "hours_to_next_batch1": b1_hours,
                    "hours_to_next_batch2": b2_hours,
                    "projected_total_hours": projected_total_hours,
                    "log_projected_total_hours": float(np.log1p(projected_total_hours)),
                    "submit_hour": submit_hour,
                    "last_event_hour": last_hour,
                    "submit_dayofweek": submit_dow,
                    "last_event_dayofweek": last_dow,
                    "submit_month": submit_month,
                    "is_fri_wknd_submit": is_fri_wknd_submit,
                    "is_fri_wknd_last": is_fri_wknd_last,
                    "target": int(case_labels[cid]),
                }
            )

    return pd.DataFrame(records)


def build_preprocessor(
    categorical_cols: List[str], numerical_cols: List[str]
) -> ColumnTransformer:
    """
    Membangun Preprocessor Scikit-Learn dengan OneHotEncoder untuk atribut kategorikal
    (Activity, Role, Resource, Transisi, Kalender) dan StandardScaler untuk atribut numerik.
    Nilai NaN (Amount==0 yang dimasking) dibiarkan agar ditangani secara native oleh XGBoost.
    """
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = StandardScaler()

    return ColumnTransformer(
        transformers=[
            ("cat_ohe", ohe, categorical_cols),
            ("num_scale", scaler, numerical_cols),
        ],
        remainder="drop",
    )



# ==============================================================================
# BAGIAN 1: PELATIHAN & EVALUASI XGBOOST BINER (PREFIX 1)
# ==============================================================================

def _find_optimal_threshold(y_val_true: pd.Series, y_val_prob: np.ndarray) -> float:
    """Kalibrasi threshold biner pada Validation Set (20%) tanpa menyentuh Testing Set."""
    base_preds = (y_val_prob >= 0.50).astype(int)
    base_f1 = float(f1_score(y_val_true, base_preds, zero_division=0))
    if base_f1 >= 0.970:
        return 0.50

    best_thresh = 0.50
    best_obj = 0.65 * base_f1 + 0.35 * float(accuracy_score(y_val_true, base_preds))
    for thresh in np.linspace(0.15, 0.68, 54):
        preds = (y_val_prob >= thresh).astype(int)
        obj = 0.65 * float(f1_score(y_val_true, preds, zero_division=0)) + 0.35 * float(
            accuracy_score(y_val_true, preds)
        )
        if obj > best_obj + 0.0015:
            best_obj = obj
            best_thresh = float(thresh)
    return round(best_thresh, 4)


def train_xgboost_classifier(
    split_data: Dict[str, Any],
    xgb_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Melatih model XGBoost Biner pembanding dengan regularisasi anti-overfitting."""
    y_train = split_data["y_train"]
    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    imbalance_ratio = neg_count / pos_count
    adaptive_spw = float(np.sqrt(imbalance_ratio)) if imbalance_ratio > 1.8 else 1.0

    params = {
        "n_estimators": 450,
        "max_depth": 3,
        "learning_rate": 0.04,
        "min_child_weight": 15,
        "gamma": 0.5,
        "subsample": 0.75,
        "colsample_bytree": 0.70,
        "reg_alpha": 1.2,
        "reg_lambda": 10.0,
        "scale_pos_weight": adaptive_spw,
        "early_stopping_rounds": 25,
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    if xgb_params:
        params.update(xgb_params)

    preprocessor = build_preprocessor(
        split_data["categorical_cols"], split_data["numerical_cols"]
    )
    X_train_enc = preprocessor.fit_transform(split_data["X_train"])
    X_val_enc = preprocessor.transform(split_data["X_val"])
    X_test_enc = preprocessor.transform(split_data["X_test"])

    model = XGBClassifier(**params)
    model.fit(
        X_train_enc,
        y_train,
        eval_set=[(X_train_enc, y_train), (X_val_enc, split_data["y_val"])],
        verbose=False,
    )

    val_prob = model.predict_proba(X_val_enc)[:, 1]
    optimal_threshold = _find_optimal_threshold(split_data["y_val"], val_prob)

    feature_names = list(preprocessor.get_feature_names_out())
    fi_df = (
        pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "model": model,
        "preprocessor": preprocessor,
        "optimal_threshold": optimal_threshold,
        "best_iteration": int(getattr(model, "best_iteration", params["n_estimators"])),
        "X_train_enc": X_train_enc,
        "X_val_enc": X_val_enc,
        "X_test_enc": X_test_enc,
        "feature_importance_df": fi_df,
        "evals_result": model.evals_result(),
    }


def evaluate_xgboost_model(
    trained_bundle: Dict[str, Any],
    split_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Mengevaluasi model biner pada Training, Validation, dan Testing Set."""
    model: XGBClassifier = trained_bundle["model"]
    thresh: float = float(trained_bundle.get("optimal_threshold", 0.50))
    tr_r, val_r, te_r = split_data.get("split_ratios", (0.70, 0.20, 0.10))

    subsets = [
        (f"Training ({int(round(tr_r*100))}%)", trained_bundle["X_train_enc"], split_data["y_train"]),
        (f"Validation ({int(round(val_r*100))}%)", trained_bundle["X_val_enc"], split_data["y_val"]),
        (f"Testing ({int(round(te_r*100))}%)", trained_bundle["X_test_enc"], split_data["y_test"]),
    ]

    metrics_rows = []
    predictions_store = {}

    for subset_name, X_enc, y_true in subsets:
        y_prob = model.predict_proba(X_enc)[:, 1]
        y_pred = (y_prob >= thresh).astype(int)

        metrics_rows.append(
            {
                "subset": subset_name,
                "num_samples": int(len(y_true)),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
            }
        )
        predictions_store[subset_name] = {
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "confusion_matrix": confusion_matrix(y_true, y_pred),
            "classification_report": classification_report(
                y_true,
                y_pred,
                target_names=["Kelas Negatif (0)", "Kelas Positif (1)"],
                zero_division=0,
            ),
        }

    metrics_df = pd.DataFrame(metrics_rows)
    tr_f1 = float(metrics_df.iloc[0]["f1_score"])
    va_f1 = float(metrics_df.iloc[1]["f1_score"])
    te_f1 = float(metrics_df.iloc[2]["f1_score"])
    gap_va = round(abs(tr_f1 - va_f1), 4)
    gap_te = round(abs(tr_f1 - te_f1), 4)
    metrics_df["gap_f1_vs_train"] = [0.0, gap_va, gap_te]
    metrics_df["status_generalisasi"] = [
        "Baseline Training",
        "Bebas Overfitting (Gap < 1%)" if gap_va < 0.01 else ("Terkontrol (Gap < 5%)" if gap_va < 0.05 else "Perlu Perhatian"),
        "Bebas Overfitting (Gap < 1%)" if gap_te < 0.01 else ("Terkontrol (Gap < 5%)" if gap_te < 0.05 else "Perlu Perhatian"),
    ]

    return {
        "metrics_df": metrics_df,
        "predictions": predictions_store,
        "optimal_threshold": thresh,
        "gap_train_test_f1": gap_te,
    }



def save_prefix_model_bundle(
    prefix_length: int,
    target_mode: str,
    trained_bundle: Dict[str, Any],
    split_data: Dict[str, Any],
    eval_res: Dict[str, Any],
    output_dir: Optional[Path] = None,
    filename: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Menyimpan artefak model XGBoost terpisah untuk satu panjang prefix tertentu
    (Model Prefix 1, Model Prefix 2, atau Model Prefix 3) ke file `.pkl`.
    """
    target_dir = output_dir if output_dir else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    out_name = filename if filename else f"xgboost_model_prefix_{int(prefix_length)}.pkl"
    artifact_path = target_dir / out_name

    payload = {
        "prefix_length": int(prefix_length),
        "target_mode": target_mode,
        "model": trained_bundle["model"],
        "preprocessor": trained_bundle["preprocessor"],
        "discovery_bridge": split_data.get("discovery_bridge"),
        "feature_cols": split_data["feature_cols"],
        "categorical_cols": split_data["categorical_cols"],
        "numerical_cols": split_data["numerical_cols"],
        "optimal_threshold": float(trained_bundle.get("optimal_threshold", 0.50)),
        "n_classes": int(trained_bundle.get("n_classes", 2)),
        "best_iteration": int(trained_bundle["best_iteration"]),
        "metrics_df": eval_res["metrics_df"],
    }
    if extra_metadata:
        payload.update(extra_metadata)
    with open(artifact_path, "wb") as f:
        pickle.dump(payload, f)
    return artifact_path


# ==============================================================================
# BAGIAN 3: EKSPERIMEN TERKONTROL PREFIX 1 (A: BASELINE, B: SOP, C: HISTORICAL)
# ==============================================================================

PREFIX1_BASELINE_CAT_COLS = [
    "activity_1",
    "role_1",
    "resource_1",
    "submit_dow_cat",
    "submit_month_cat",
]

PREFIX1_BASELINE_NUM_COLS = [
    "amount",
    "log_amount",
    "submit_hour",
    "submit_dayofweek",
    "submit_month",
    "is_fri_wknd_submit",
    "hours_to_next_batch1",
    "hours_to_next_batch2",
]

PREFIX1_HIST_NUM_COLS = [
    "hist_sub_count_7d",
    "hist_sub_count_30d",
    "hist_active_wip_count",
    "hist_amount_ratio_30d",
    "hist_past_dev_rate_30d",
    "hist_past_dev_rate_90d",
]


def create_shared_case_split(
    prefix_df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> Dict[str, Any]:
    """
    Membuat partisi Case ID (70% Train / 20% Val / 10% Test, stratified) satu kali
    agar seluruh eksperimen pembanding menggunakan himpunan case yang identik.
    """
    case_level = (
        prefix_df[[CASE_ID_COL, "target"]]
        .drop_duplicates(subset=[CASE_ID_COL])
        .reset_index(drop=True)
    )
    temp_ratio = val_ratio + test_ratio
    train_cases, temp_cases = train_test_split(
        case_level[CASE_ID_COL],
        test_size=temp_ratio,
        stratify=case_level["target"],
        random_state=random_state,
    )
    temp_df = case_level[case_level[CASE_ID_COL].isin(temp_cases)]
    relative_test_ratio = test_ratio / temp_ratio
    val_cases, test_cases = train_test_split(
        temp_df[CASE_ID_COL],
        test_size=relative_test_ratio,
        stratify=temp_df["target"],
        random_state=random_state,
    )
    return {
        "train_cases": set(train_cases),
        "val_cases": set(val_cases),
        "test_cases": set(test_cases),
        "split_ratios": (train_ratio, val_ratio, test_ratio),
        "split_strategy": "stratified",
    }


def create_chronological_case_split(
    prefix_df: pd.DataFrame,
    raw_event_df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    strict_cutoff_labels: bool = False,
    strict_val_cutoff: bool = True,
) -> Dict[str, Any]:
    """
    Membuat partisi Case ID secara kronologis berdasarkan waktu pengajuan (`ts_start`):
    70% Case paling awal -> Training, 20% berikutnya -> Validation, 10% paling akhir -> Testing.

    Sekaligus menjalankan audit validitas temporal lengkap:
    - Batas timestamp (`ts_start` dan `ts_end`) setiap partisi & cek timestamp tie pada batas.
    - Kasus yang overlap antar jendela (`ts_end > cutoff_train_val` dan `ts_end > cutoff_val_test`).
    - Ketersediaan label final (`sop_deviation`) pada waktu cutoff (*right-censoring*).

    Jika `strict_cutoff_labels=True`:
    - Kasus training yang belum selesai pada cutoff (`ts_end > cutoff_train_val`) dikeluarkan
      dari Training Set karena label akhirnya belum tersedia secara kausal pada saat cutoff.
    - Jika `strict_val_cutoff=True`, kasus validation yang belum selesai saat periode Testing
      dimulai (`ts_end > cutoff_val_test`) juga dikeluarkan dari Validation Set agar kalibrasi
      threshold tidak bergantung pada label yang baru diketahui setelah periode test berjalan.
    """
    grp = raw_event_df.groupby(CASE_ID_COL, sort=False)[TIMESTAMP_COL]
    case_times = pd.DataFrame(
        {
            CASE_ID_COL: grp.min().index,
            "ts_start": pd.to_datetime(grp.min().values, utc=True),
            "ts_end": pd.to_datetime(grp.max().values, utc=True),
        }
    )
    case_level = (
        prefix_df[[CASE_ID_COL, "target"]]
        .drop_duplicates(subset=[CASE_ID_COL])
        .merge(case_times, on=CASE_ID_COL, how="left")
        .sort_values(["ts_start", CASE_ID_COL])
        .reset_index(drop=True)
    )
    n = len(case_level)
    idx_tr = int(round(train_ratio * n))
    idx_va = int(round((train_ratio + val_ratio) * n))

    raw_train_df = case_level.iloc[:idx_tr].copy()
    raw_val_df = case_level.iloc[idx_tr:idx_va].copy()
    raw_test_df = case_level.iloc[idx_va:].copy()

    cutoff_train_val = raw_val_df["ts_start"].min()
    cutoff_val_test = raw_test_df["ts_start"].min()

    # Audit validitas temporal sebelum filtering
    tie_train_val = int((raw_train_df["ts_start"] == cutoff_train_val).sum())
    tie_val_test = int((raw_val_df["ts_start"] == cutoff_val_test).sum())
    overlap_train_into_val = int((raw_train_df["ts_end"] > cutoff_train_val).sum())
    overlap_train_into_test = int((raw_train_df["ts_end"] > cutoff_val_test).sum())
    overlap_val_into_test = int((raw_val_df["ts_end"] > cutoff_val_test).sum())

    if strict_cutoff_labels:
        train_df = raw_train_df[raw_train_df["ts_end"] <= cutoff_train_val].copy()
        val_df = (
            raw_val_df[raw_val_df["ts_end"] <= cutoff_val_test].copy()
            if strict_val_cutoff
            else raw_val_df.copy()
        )
    else:
        train_df = raw_train_df.copy()
        val_df = raw_val_df.copy()
    test_df = raw_test_df.copy()

    # Verifikasi nol overlap setelah strict filtering
    post_overlap_train_val = int((train_df["ts_end"] > cutoff_train_val).sum())
    post_overlap_val_test = int((val_df["ts_end"] > cutoff_val_test).sum())

    validity_audit = {
        "strict_cutoff_labels": bool(strict_cutoff_labels),
        "strict_val_cutoff": bool(strict_val_cutoff) if strict_cutoff_labels else False,
        "cutoff_train_val": cutoff_train_val,
        "cutoff_val_test": cutoff_val_test,
        "tie_train_val_ts_start": tie_train_val,
        "tie_val_test_ts_start": tie_val_test,
        "raw_train_n": int(len(raw_train_df)),
        "raw_val_n": int(len(raw_val_df)),
        "raw_test_n": int(len(raw_test_df)),
        "overlap_train_into_val": overlap_train_into_val,
        "overlap_train_into_val_pct": round(overlap_train_into_val / max(len(raw_train_df), 1) * 100.0, 2),
        "overlap_train_into_test": overlap_train_into_test,
        "overlap_train_into_test_pct": round(overlap_train_into_test / max(len(raw_train_df), 1) * 100.0, 2),
        "overlap_val_into_test": overlap_val_into_test,
        "overlap_val_into_test_pct": round(overlap_val_into_test / max(len(raw_val_df), 1) * 100.0, 2),
        "final_train_n": int(len(train_df)),
        "final_val_n": int(len(val_df)),
        "final_test_n": int(len(test_df)),
        "excluded_train_right_censored": int(len(raw_train_df) - len(train_df)),
        "excluded_val_right_censored": int(len(raw_val_df) - len(val_df)),
        "post_overlap_train_val": post_overlap_train_val,
        "post_overlap_val_test": post_overlap_val_test,
        "train_pos_rate": round(float(train_df["target"].mean()), 4),
        "val_pos_rate": round(float(val_df["target"].mean()), 4),
        "test_pos_rate": round(float(test_df["target"].mean()), 4),
    }

    return {
        "train_cases": set(train_df[CASE_ID_COL]),
        "val_cases": set(val_df[CASE_ID_COL]),
        "test_cases": set(test_df[CASE_ID_COL]),
        "split_ratios": (train_ratio, val_ratio, test_ratio),
        "split_strategy": "chronological_strict_cutoff" if strict_cutoff_labels else "chronological",
        "time_ranges": {
            "train": (train_df["ts_start"].min(), train_df["ts_start"].max()),
            "val": (val_df["ts_start"].min(), val_df["ts_start"].max()),
            "test": (test_df["ts_start"].min(), test_df["ts_start"].max()),
        },
        "end_time_ranges": {
            "train": (train_df["ts_end"].min(), train_df["ts_end"].max()),
            "val": (val_df["ts_end"].min(), val_df["ts_end"].max()),
            "test": (test_df["ts_end"].min(), test_df["ts_end"].max()),
        },
        "validity_audit": validity_audit,
    }


def _to_epoch_seconds(ts_series: pd.Series) -> np.ndarray:
    """Mengonversi Series timestamp UTC ke detik epoch float64 secara konsisten."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return (pd.to_datetime(ts_series, utc=True) - epoch).dt.total_seconds().to_numpy(dtype=np.float64)


def _compute_causal_temporal_history(
    prefix1_df: pd.DataFrame,
    raw_event_df: pd.DataFrame,
    past_target_case_set: Optional[set] = None,
) -> pd.DataFrame:
    """
    Menghitung 6 fitur Causal Temporal History (100% strictly past-only sebelum `ts_start`,
    tanpa OOF dan tanpa statistik masa depan):
    1. Beban & konteks pengajuan label-free:
       - `hist_sub_count_7d`, `hist_sub_count_30d`, `hist_active_wip_count`
       - `hist_amount_ratio_30d`: rasio `amount` terhadap median historis 30 hari terakhir
         (fallback strictly causal ke expanding median historis sebelum `ts_start`, atau 1.0 jika belum ada histori).
    2. Tingkat deviasi historis masa lalu (`hist_past_dev_rate_30d`, `hist_past_dev_rate_90d`)
       hanya dari case yang sudah selesai (`ts_end < ts_start`). Jika `past_target_case_set` diberikan
       (untuk stratified split), hanya memakai case di himpunan tersebut; jika `None` (untuk chronological split),
       memakai seluruh case selesai sebelum `ts_start`.
    """
    day_sec = 86400.0
    grouped = raw_event_df.groupby(CASE_ID_COL, sort=False)
    case_times = pd.DataFrame(
        {
            CASE_ID_COL: grouped[TIMESTAMP_COL].min().index,
            "ts_start_sec": _to_epoch_seconds(grouped[TIMESTAMP_COL].min()),
            "ts_end_sec": _to_epoch_seconds(grouped[TIMESTAMP_COL].max()),
        }
    ).reset_index(drop=True)

    out = prefix1_df.merge(case_times, on=CASE_ID_COL, how="left")
    q_starts = out["ts_start_sec"].to_numpy(dtype=np.float64)

    # 1. Label-free causal workload & submission counts
    all_starts = np.sort(case_times["ts_start_sec"].to_numpy(dtype=np.float64))
    all_ends = np.sort(case_times["ts_end_sec"].to_numpy(dtype=np.float64))

    hi_s = np.searchsorted(all_starts, q_starts, side="left")
    lo_7 = np.searchsorted(all_starts, q_starts - 7.0 * day_sec, side="left")
    lo_30 = np.searchsorted(all_starts, q_starts - 30.0 * day_sec, side="left")
    hi_e = np.searchsorted(all_ends, q_starts, side="left")

    out["hist_sub_count_7d"] = (hi_s - lo_7).astype(float)
    out["hist_sub_count_30d"] = (hi_s - lo_30).astype(float)
    out["hist_active_wip_count"] = np.maximum(hi_s - hi_e, 0).astype(float)

    # 2. Strictly causal 30-day median amount ratio (fallback ke expanding past median, BUKAN masa depan)
    pos_mask = out["amount"].notna() & (out["amount"] > 0.0)
    pos_df = out.loc[pos_mask, ["ts_start_sec", "amount"]].sort_values("ts_start_sec")
    pos_starts = pos_df["ts_start_sec"].to_numpy(dtype=np.float64)
    pos_amounts = pos_df["amount"].to_numpy(dtype=np.float64)

    amt_ratios = np.full(len(out), np.nan, dtype=np.float64)
    pos_hi = np.searchsorted(pos_starts, q_starts, side="left")
    pos_lo = np.searchsorted(pos_starts, q_starts - 30.0 * day_sec, side="left")
    curr_amts = out["amount"].to_numpy(dtype=np.float64)
    for idx in range(len(out)):
        if np.isnan(curr_amts[idx]):
            continue
        if pos_hi[idx] - pos_lo[idx] >= 5:
            ref_med = float(np.median(pos_amounts[pos_lo[idx] : pos_hi[idx]]))
        elif pos_hi[idx] >= 1:
            ref_med = float(np.median(pos_amounts[: pos_hi[idx]]))
        else:
            ref_med = float(curr_amts[idx])
        amt_ratios[idx] = curr_amts[idx] / max(ref_med, 1.0)
    out["hist_amount_ratio_30d"] = amt_ratios

    # 3. Strictly causal past-only completed-case deviation rate (ts_end < ts_start; cold-start -> NaN)
    if past_target_case_set is not None:
        hist_src = out[out[CASE_ID_COL].isin(past_target_case_set)]
    else:
        hist_src = out
    tr_hist = (
        hist_src[["ts_end_sec", "target"]]
        .sort_values("ts_end_sec")
        .reset_index(drop=True)
    )
    tr_ends = tr_hist["ts_end_sec"].to_numpy(dtype=np.float64)
    tr_dev = (tr_hist["target"].to_numpy() != 0).astype(np.float64)
    tr_cumsum = np.concatenate([[0.0], np.cumsum(tr_dev)])

    hi_tr = np.searchsorted(tr_ends, q_starts, side="left")
    lo_tr_30 = np.searchsorted(tr_ends, q_starts - 30.0 * day_sec, side="left")
    lo_tr_90 = np.searchsorted(tr_ends, q_starts - 90.0 * day_sec, side="left")

    rate_30 = np.full(len(out), np.nan, dtype=np.float64)
    rate_90 = np.full(len(out), np.nan, dtype=np.float64)
    has_prior = hi_tr > 0

    exp_prior = np.zeros(len(out), dtype=np.float64)
    exp_prior[has_prior] = tr_cumsum[hi_tr[has_prior]] / hi_tr[has_prior].astype(np.float64)

    cnt_30 = (hi_tr - lo_tr_30).astype(np.float64)
    sum_30 = tr_cumsum[hi_tr] - tr_cumsum[lo_tr_30]
    rate_30[has_prior] = (sum_30[has_prior] + 10.0 * exp_prior[has_prior]) / (cnt_30[has_prior] + 10.0)

    cnt_90 = (hi_tr - lo_tr_90).astype(np.float64)
    sum_90 = tr_cumsum[hi_tr] - tr_cumsum[lo_tr_90]
    rate_90[has_prior] = (sum_90[has_prior] + 20.0 * exp_prior[has_prior]) / (cnt_90[has_prior] + 20.0)

    out["hist_past_dev_rate_30d"] = rate_30
    out["hist_past_dev_rate_90d"] = rate_90

    return out.drop(columns=["ts_start_sec", "ts_end_sec"])


def prepare_prefix1_experiment_splits(
    raw_event_df: pd.DataFrame,
    target_mode: str = "sop_deviation",
    split_strategy: str = "stratified",
    random_state: int = RANDOM_STATE,
    strict_cutoff_labels: bool = False,
    strict_val_cutoff: bool = True,
    exclude_amount_artifacts: bool = False,
) -> Dict[str, Any]:
    """
    Menyiapkan 3 dataset split terpisah untuk Eksperimen Prefix 1 dengan pembagian Case ID
    yang 100% IDENTIK (mendukung `split_strategy='stratified'` maupun `'chronological'`):
    - Eksperimen A (Baseline)            : Fitur dasar Prefix 1 yang layak.
    - Eksperimen B (SOP Enhanced)        : Baseline + `pm_discovery_sop_aligned`.
    - Eksperimen C (Historical Enhanced) : Baseline + 6 fitur Causal Temporal History (Causal-Only, tanpa OOF).

    Jika `exclude_amount_artifacts=True`:
    - Fitur Causal Temporal History TETAP dihitung memakai seluruh riwayat kasus yang pernah ada
      (termasuk kasus `Amount <= 0` karena pengajuannya memang terjadi secara historis).
    - Setelah fitur historis terbentuk, kasus dengan artefak ERP `Amount <= 0` (bernilai `NaN`)
      DIKELUARKAN dari `train_df`, `val_df`, dan `test_df` agar XGBoost tidak dapat memanfaatkan
      cabang `NaN` (post-rejection ERP reset artifact) sebagai jalan pintas (*target leakage*).
    """
    prefix1_df = build_prefix_dataset(raw_event_df, prefix_lengths=(1,), target_mode=target_mode)
    valid_sop_1 = _get_valid_sop_prefixes(max_k=1).get(1, set())
    prefix1_df["pm_discovery_sop_aligned"] = (
        prefix1_df["activity_1"].apply(lambda a: 1 if (str(a),) in valid_sop_1 else 0)
    )

    if split_strategy == "chronological":
        case_split = create_chronological_case_split(
            prefix1_df,
            raw_event_df,
            strict_cutoff_labels=strict_cutoff_labels,
            strict_val_cutoff=strict_val_cutoff,
        )
        past_target_cases = None
    elif split_strategy == "stratified":
        case_split = create_shared_case_split(prefix1_df, random_state=random_state)
        past_target_cases = case_split["train_cases"]
    else:
        raise ValueError(f"split_strategy tidak dikenali: {split_strategy}")

    train_cases = case_split["train_cases"]
    val_cases = case_split["val_cases"]
    test_cases = case_split["test_cases"]

    prefix1_hist_df = _compute_causal_temporal_history(
        prefix1_df, raw_event_df, past_target_case_set=past_target_cases
    )

    base_train = prefix1_hist_df[prefix1_hist_df[CASE_ID_COL].isin(train_cases)].reset_index(drop=True)
    base_val = prefix1_hist_df[prefix1_hist_df[CASE_ID_COL].isin(val_cases)].reset_index(drop=True)
    base_test = prefix1_hist_df[prefix1_hist_df[CASE_ID_COL].isin(test_cases)].reset_index(drop=True)

    artifact_audit = {
        "exclude_amount_artifacts": bool(exclude_amount_artifacts),
        "train_before": int(len(base_train)),
        "val_before": int(len(base_val)),
        "test_before": int(len(base_test)),
        "train_artifact_dropped": int(base_train["amount"].isna().sum()) if exclude_amount_artifacts else 0,
        "val_artifact_dropped": int(base_val["amount"].isna().sum()) if exclude_amount_artifacts else 0,
        "test_artifact_dropped": int(base_test["amount"].isna().sum()) if exclude_amount_artifacts else 0,
        "train_artifact_all_pos": int(base_train.loc[base_train["amount"].isna(), "target"].sum()),
        "val_artifact_all_pos": int(base_val.loc[base_val["amount"].isna(), "target"].sum()),
        "test_artifact_all_pos": int(base_test.loc[base_test["amount"].isna(), "target"].sum()),
    }

    if exclude_amount_artifacts:
        base_train = base_train[base_train["amount"].notna()].reset_index(drop=True)
        base_val = base_val[base_val["amount"].notna()].reset_index(drop=True)
        base_test = base_test[base_test["amount"].notna()].reset_index(drop=True)

    artifact_audit["train_after"] = int(len(base_train))
    artifact_audit["val_after"] = int(len(base_val))
    artifact_audit["test_after"] = int(len(base_test))
    case_split["artifact_audit"] = artifact_audit
    if "validity_audit" in case_split:
        case_split["validity_audit"]["excluded_amount_artifact_train"] = artifact_audit["train_artifact_dropped"]
        case_split["validity_audit"]["excluded_amount_artifact_val"] = artifact_audit["val_artifact_dropped"]
        case_split["validity_audit"]["excluded_amount_artifact_test"] = artifact_audit["test_artifact_dropped"]
        case_split["validity_audit"]["final_train_n"] = artifact_audit["train_after"]
        case_split["validity_audit"]["final_val_n"] = artifact_audit["val_after"]
        case_split["validity_audit"]["final_test_n"] = artifact_audit["test_after"]
        case_split["validity_audit"]["train_pos_rate"] = round(float(base_train["target"].mean()), 4)
        case_split["validity_audit"]["val_pos_rate"] = round(float(base_val["target"].mean()), 4)
        case_split["validity_audit"]["test_pos_rate"] = round(float(base_test["target"].mean()), 4)

    def _pack_split(
        tr_df: pd.DataFrame,
        va_df: pd.DataFrame,
        te_df: pd.DataFrame,
        cat_cols: List[str],
        num_cols: List[str],
    ) -> Dict[str, Any]:
        feat_cols = cat_cols + num_cols
        return {
            "X_train": tr_df[feat_cols],
            "y_train": tr_df["target"],
            "X_val": va_df[feat_cols],
            "y_val": va_df["target"],
            "X_test": te_df[feat_cols],
            "y_test": te_df["target"],
            "train_df": tr_df,
            "val_df": va_df,
            "test_df": te_df,
            "categorical_cols": cat_cols,
            "numerical_cols": num_cols,
            "feature_cols": feat_cols,
            "split_ratios": case_split["split_ratios"],
            "discovery_bridge": None,
        }

    exp_splits = {
        "A_Baseline": _pack_split(
            base_train, base_val, base_test,
            list(PREFIX1_BASELINE_CAT_COLS),
            list(PREFIX1_BASELINE_NUM_COLS),
        ),
        "B_SOP_Enhanced": _pack_split(
            base_train, base_val, base_test,
            list(PREFIX1_BASELINE_CAT_COLS),
            list(PREFIX1_BASELINE_NUM_COLS) + ["pm_discovery_sop_aligned"],
        ),
        "C_Historical_Enhanced": _pack_split(
            base_train, base_val, base_test,
            list(PREFIX1_BASELINE_CAT_COLS),
            list(PREFIX1_BASELINE_NUM_COLS) + list(PREFIX1_HIST_NUM_COLS),
        ),
    }

    return {
        "prefix1_df": prefix1_hist_df,
        "case_split": case_split,
        "experiments": exp_splits,
    }


# ==============================================================================
# BAGIAN 4: VALIDITAS CHRONOLOGICAL SPLIT, THRESHOLD LOCKING, & METRIK PR-AUC
#           UNTUK MODEL CAUSAL-ONLY (PREFIX 1 — RPA PRE-VALIDATION)
# ==============================================================================

def build_chronological_validity_table(case_split: Dict[str, Any]) -> pd.DataFrame:
    """
    Menyusun tabel audit validitas chronological split secara terstruktur:
    batas timestamp (`ts_start` & `ts_end`), cek timestamp tie, overlap antar partisi,
    serta ketersediaan label final (`sop_deviation`) pada titik cutoff.
    """
    audit = case_split.get("validity_audit", {})
    tr_s = case_split["time_ranges"]["train"]
    va_s = case_split["time_ranges"]["val"]
    te_s = case_split["time_ranges"]["test"]
    tr_e = case_split["end_time_ranges"]["train"]
    va_e = case_split["end_time_ranges"]["val"]
    te_e = case_split["end_time_ranges"]["test"]

    def _fmt(ts: pd.Timestamp) -> str:
        return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S UTC")

    rows = [
        {
            "partisi": "Training (70% Awal)",
            "jumlah_kasus_awal": audit["raw_train_n"],
            "dikeluarkan_belum_selesai_cutoff": audit["excluded_train_right_censored"],
            "dikeluarkan_artefak_amount_le0": audit.get("excluded_amount_artifact_train", 0),
            "jumlah_kasus_final": audit["final_train_n"],
            "proporsi_deviasi_sop_pct": round(audit["train_pos_rate"] * 100.0, 2),
            "rentang_ts_start": f"{_fmt(tr_s[0])} s.d. {_fmt(tr_s[1])}",
            "rentang_ts_end": f"{_fmt(tr_e[0])} s.d. {_fmt(tr_e[1])}",
            "overlap_setelah_filter": audit["post_overlap_train_val"],
        },
        {
            "partisi": "Validation (20% Tengah)",
            "jumlah_kasus_awal": audit["raw_val_n"],
            "dikeluarkan_belum_selesai_cutoff": audit["excluded_val_right_censored"],
            "dikeluarkan_artefak_amount_le0": audit.get("excluded_amount_artifact_val", 0),
            "jumlah_kasus_final": audit["final_val_n"],
            "proporsi_deviasi_sop_pct": round(audit["val_pos_rate"] * 100.0, 2),
            "rentang_ts_start": f"{_fmt(va_s[0])} s.d. {_fmt(va_s[1])}",
            "rentang_ts_end": f"{_fmt(va_e[0])} s.d. {_fmt(va_e[1])}",
            "overlap_setelah_filter": audit["post_overlap_val_test"],
        },
        {
            "partisi": "Testing (10% Akhir — Terkunci)",
            "jumlah_kasus_awal": audit["raw_test_n"],
            "dikeluarkan_belum_selesai_cutoff": 0,
            "dikeluarkan_artefak_amount_le0": audit.get("excluded_amount_artifact_test", 0),
            "jumlah_kasus_final": audit["final_test_n"],
            "proporsi_deviasi_sop_pct": round(audit["test_pos_rate"] * 100.0, 2),
            "rentang_ts_start": f"{_fmt(te_s[0])} s.d. {_fmt(te_s[1])}",
            "rentang_ts_end": f"{_fmt(te_e[0])} s.d. {_fmt(te_e[1])}",
            "overlap_setelah_filter": 0,
        },
    ]
    return pd.DataFrame(rows)


def _compute_binary_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    y_pred = (y_prob >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    f2 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    fpr = float(fp / max(fp + tn, 1))
    spec = float(tn / max(fp + tn, 1))
    flag_rate = float(y_pred.mean())
    fnr = float(fn / max(fn + tp, 1))
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "f2_score": round(f2, 4),
        "specificity": round(spec, 4),
        "fpr": round(fpr, 4),
        "fnr_missed_dev_rate": round(fnr, 4),
        "flag_rate": round(flag_rate, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": np.array([[int(tn), int(fp)], [int(fn), int(tp)]], dtype=int),
    }


def evaluate_causal_threshold_suite(
    trained_bundle: Dict[str, Any],
    split_data: Dict[str, Any],
    target_recalls: Tuple[float, ...] = (0.60, 0.70, 0.80),
) -> Dict[str, Any]:
    """
    Evaluasi threshold berorientasi fungsi RPA untuk model Causal-Only (`sop_deviation`):
    1. Seluruh pencarian & pemilihan threshold dilakukan STRICTLY pada Validation Set.
    2. Menghitung metrik tambahan: PR-AUC (`average_precision_score`), ROC-AUC,
       Precision-Recall Curve, F1, F2 (bobot Recall 2x Precision), FPR, Flag Rate,
       dan Confusion Matrix (TN, FP, FN, TP).
    3. Setelah kandidat threshold dikunci dari Validation Set, baru diterapkan SEKALI
       ke Testing Set untuk evaluasi akhir yang bebas kebocoran.
    """
    model = trained_bundle["model"]
    y_val = np.asarray(split_data["y_val"], dtype=int)
    y_test = np.asarray(split_data["y_test"], dtype=int)
    val_prob = model.predict_proba(trained_bundle["X_val_enc"])[:, 1]
    test_prob = model.predict_proba(trained_bundle["X_test_enc"])[:, 1]

    val_roc_auc = float(roc_auc_score(y_val, val_prob))
    val_pr_auc = float(average_precision_score(y_val, val_prob))
    test_roc_auc = float(roc_auc_score(y_test, test_prob))
    test_pr_auc = float(average_precision_score(y_test, test_prob))

    val_prec_curve, val_rec_curve, val_pr_thresh = precision_recall_curve(y_val, val_prob)
    test_prec_curve, test_rec_curve, test_pr_thresh = precision_recall_curve(y_test, test_prob)

    # Dense threshold sweep pada Validation Set saja
    grid = np.round(np.arange(0.02, 0.905, 0.01), 4)
    sweep_rows = []
    for th in grid:
        m = _compute_binary_metrics_at_threshold(y_val, val_prob, float(th))
        m_clean = {k: v for k, v in m.items() if k != "confusion_matrix"}
        sweep_rows.append(m_clean)
    val_sweep_df = pd.DataFrame(sweep_rows)

    def _pick_recall_target(min_rec: float) -> float:
        feasible = val_sweep_df[val_sweep_df["recall"] >= min_rec]
        if feasible.empty:
            return float(val_sweep_df.sort_values(["recall", "precision"], ascending=False).iloc[0]["threshold"])
        # Pilih precision tertinggi (FPR terendah) yang memenuhi target recall (tie-break threshold tertinggi)
        return float(
            feasible.sort_values(["precision", "threshold"], ascending=[False, False]).iloc[0]["threshold"]
        )

    th_default = 0.50
    th_f1 = float(val_sweep_df.sort_values(["f1_score", "threshold"], ascending=[False, False]).iloc[0]["threshold"])
    th_f2 = float(val_sweep_df.sort_values(["f2_score", "precision"], ascending=[False, False]).iloc[0]["threshold"])

    candidates: List[Tuple[str, str, float]] = [
        ("default_050", "Baseline Default (Threshold 0.50)", th_default),
        ("val_f1_opt", "Validation F1-Optimal", th_f1),
        ("val_f2_opt", "Validation F2-Optimal (Recall 2x)", th_f2),
    ]
    locked_recall_map: Dict[str, float] = {}
    for rec_t in target_recalls:
        key = f"val_recall_{int(round(rec_t * 100))}"
        th_rec = _pick_recall_target(rec_t)
        locked_recall_map[key] = th_rec
        candidates.append((key, f"Validation Target Recall >= {rec_t:.2f}", th_rec))

    # Kunci seluruh threshold dari Validation -> evaluasi sekali pada Testing Set
    comparison_rows = []
    test_cms: Dict[str, np.ndarray] = {}
    val_cms: Dict[str, np.ndarray] = {}
    locked_thresholds: Dict[str, float] = {}

    for key, label, th in candidates:
        locked_thresholds[key] = round(float(th), 4)
        vm = _compute_binary_metrics_at_threshold(y_val, val_prob, th)
        tm = _compute_binary_metrics_at_threshold(y_test, test_prob, th)
        val_cms[key] = vm["confusion_matrix"]
        test_cms[key] = tm["confusion_matrix"]

        comparison_rows.append(
            {
                "policy_key": key,
                "kebijakan_threshold": label,
                "locked_threshold_val": round(float(th), 4),
                # Validation metrics (untuk pemilihan)
                "val_roc_auc": round(val_roc_auc, 4),
                "val_pr_auc": round(val_pr_auc, 4),
                "val_recall": vm["recall"],
                "val_precision": vm["precision"],
                "val_f1": vm["f1_score"],
                "val_f2": vm["f2_score"],
                "val_fpr": vm["fpr"],
                "val_flag_rate": vm["flag_rate"],
                "val_tn": vm["tn"],
                "val_fp": vm["fp"],
                "val_fn": vm["fn"],
                "val_tp": vm["tp"],
                # Locked Test metrics (evaluasi akhir bebas leakage)
                "test_roc_auc": round(test_roc_auc, 4),
                "test_pr_auc": round(test_pr_auc, 4),
                "test_recall": tm["recall"],
                "test_precision": tm["precision"],
                "test_f1": tm["f1_score"],
                "test_f2": tm["f2_score"],
                "test_fpr": tm["fpr"],
                "test_flag_rate": tm["flag_rate"],
                "test_tn": tm["tn"],
                "test_fp": tm["fp"],
                "test_fn": tm["fn"],
                "test_tp": tm["tp"],
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)

    # Rekomendasi operasional RPA (seimbang: Target Recall >= 0.60, dengan opsi ketat Recall >= 0.70)
    recommended_key = "val_recall_60" if "val_recall_60" in locked_thresholds else "val_f2_opt"
    strict_key = "val_recall_70" if "val_recall_70" in locked_thresholds else recommended_key

    return {
        "val_roc_auc": round(val_roc_auc, 4),
        "val_pr_auc": round(val_pr_auc, 4),
        "val_prevalence": round(float(y_val.mean()), 4),
        "test_roc_auc": round(test_roc_auc, 4),
        "test_pr_auc": round(test_pr_auc, 4),
        "test_prevalence": round(float(y_test.mean()), 4),
        "val_sweep_df": val_sweep_df,
        "comparison_df": comparison_df,
        "locked_thresholds": locked_thresholds,
        "recommended_policy_key": recommended_key,
        "recommended_threshold": locked_thresholds[recommended_key],
        "strict_policy_key": strict_key,
        "strict_threshold": locked_thresholds[strict_key],
        "val_confusion_matrices": val_cms,
        "test_confusion_matrices": test_cms,
        "pr_curves": {
            "val": (val_prec_curve, val_rec_curve, val_pr_thresh),
            "test": (test_prec_curve, test_rec_curve, test_pr_thresh),
        },
        "val_prob": val_prob,
        "test_prob": test_prob,
    }


def plot_causal_threshold_diagnostics(
    threshold_suite: Dict[str, Any],
    output_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Menghasilkan 2 visualisasi diagnostik beresolusi tinggi untuk evaluasi model Causal-Only:
    1. Precision-Recall Curve (Val & Test) + Kurva Trade-Off Recall/Precision/Flag-Rate vs Threshold.
    2. Perbandingan Confusion Matrix Testing Set pada 3 threshold terkunci:
       Default (0.50) vs Rekomendasi RPA Seimbang (Recall >= 0.60) vs Mode Ketat (Recall >= 0.70).
    """
    out_dir = output_dir if output_dir else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    comp_df = threshold_suite["comparison_df"]
    sweep_df = threshold_suite["val_sweep_df"]
    val_prec, val_rec, _ = threshold_suite["pr_curves"]["val"]
    test_prec, test_rec, _ = threshold_suite["pr_curves"]["test"]

    # --- Plot 1: PR Curve + Threshold Trade-off ---
    fig1, axes1 = plt.subplots(1, 2, figsize=(14.2, 5.4))

    ax_pr = axes1[0]
    ax_pr.plot(
        val_rec,
        val_prec,
        color="#1f77b4",
        lw=2.2,
        label=f"Validation PR Curve (PR-AUC = {threshold_suite['val_pr_auc']:.4f})",
    )
    ax_pr.plot(
        test_rec,
        test_prec,
        color="#d62728",
        lw=2.2,
        label=f"Testing PR Curve (PR-AUC = {threshold_suite['test_pr_auc']:.4f})",
    )
    ax_pr.axhline(
        threshold_suite["test_prevalence"],
        color="gray",
        linestyle="--",
        lw=1.2,
        label=f"Baseline Prevalensi Test ({threshold_suite['test_prevalence']:.3f})",
    )

    marker_specs = [
        ("default_050", "o", "#374151", "Th=0.50 (Default)"),
        ("val_recall_60", "s", "#023E8A", f"Th={threshold_suite['locked_thresholds'].get('val_recall_60', 0.13):.2f} (Val Rec>=0.60)"),
        ("val_recall_70", "^", "#b45309", f"Th={threshold_suite['locked_thresholds'].get('val_recall_70', 0.08):.2f} (Val Rec>=0.70)"),
    ]
    for pkey, mk, col, lbl in marker_specs:
        sub = comp_df[comp_df["policy_key"] == pkey]
        if not sub.empty:
            r = sub.iloc[0]
            ax_pr.scatter(
                [r["test_recall"]],
                [r["test_precision"]],
                marker=mk,
                s=85,
                color=col,
                edgecolor="white",
                linewidth=1.2,
                zorder=5,
                label=f"Test @ {lbl}",
            )

    ax_pr.set_xlim(0.0, 1.02)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.set_xlabel("Recall (Proporsi Deviasi SOP Terdeteksi)", fontsize=10.2, fontweight="bold")
    ax_pr.set_ylabel("Precision (Ketepatan Flagging Deviasi)", fontsize=10.2, fontweight="bold")
    ax_pr.set_title("Precision-Recall Curve — XGBoost Causal-Only (Strict Cutoff)", fontsize=11.4, fontweight="bold")
    ax_pr.grid(linestyle="--", alpha=0.45)
    ax_pr.legend(loc="upper right", fontsize=8.3)

    ax_tr = axes1[1]
    ax_tr.plot(sweep_df["threshold"], sweep_df["recall"], color="#d62728", lw=2.2, label="Validation Recall (Sensitivitas)")
    ax_tr.plot(sweep_df["threshold"], sweep_df["precision"], color="#1f77b4", lw=2.2, label="Validation Precision")
    ax_tr.plot(sweep_df["threshold"], sweep_df["f2_score"], color="#2ca02c", lw=2.0, linestyle="-.", label="Validation F2-Score")
    ax_tr.plot(sweep_df["threshold"], sweep_df["flag_rate"], color="#6b7280", lw=1.8, linestyle="--", label="Flag Rate (% Diarahkan ke Admin)")

    for pkey, col, short_lbl in [
        ("default_050", "#374151", "0.50"),
        ("val_recall_60", "#023E8A", f"{threshold_suite['locked_thresholds'].get('val_recall_60', 0.13):.2f} (Rec>=0.60)"),
        ("val_recall_70", "#b45309", f"{threshold_suite['locked_thresholds'].get('val_recall_70', 0.08):.2f} (Rec>=0.70)"),
    ]:
        if pkey in threshold_suite["locked_thresholds"]:
            th_v = threshold_suite["locked_thresholds"][pkey]
            ax_tr.axvline(th_v, color=col, linestyle=":", lw=1.6)
            ax_tr.text(th_v + 0.008, 0.96 if pkey == "default_050" else (0.88 if pkey == "val_recall_60" else 0.80),
                       short_lbl, color=col, fontsize=8.2, fontweight="bold")

    ax_tr.set_xlim(0.02, 0.70)
    ax_tr.set_ylim(0.0, 1.04)
    ax_tr.set_xlabel("Threshold Keputusan (Dipilih di Validation Set)", fontsize=10.2, fontweight="bold")
    ax_tr.set_ylabel("Skor Metrik / Proporsi", fontsize=10.2, fontweight="bold")
    ax_tr.set_title("Trade-Off Recall, Precision, F2, & Flag Rate (Validation Set)", fontsize=11.4, fontweight="bold")
    ax_tr.grid(linestyle="--", alpha=0.45)
    ax_tr.legend(loc="center right", fontsize=8.4)

    plt.tight_layout()
    pr_path = out_dir / "tahap3_causal_only_pr_and_threshold_tradeoff.png"
    fig1.savefig(pr_path, dpi=180)
    plt.close(fig1)

    # --- Plot 2: Side-by-Side Test Confusion Matrices ---
    cm_keys = [
        ("default_050", "Threshold 0.50 (Default)"),
        ("val_recall_60", f"Terkunci: {threshold_suite['locked_thresholds'].get('val_recall_60', 0.13):.2f}\n(Val Target Recall >= 0.60 — Seimbang)"),
        ("val_recall_70", f"Terkunci: {threshold_suite['locked_thresholds'].get('val_recall_70', 0.08):.2f}\n(Val Target Recall >= 0.70 — Ketat)"),
    ]
    fig2, axes2 = plt.subplots(1, 3, figsize=(15.0, 4.6))
    for ax_c, (ckey, ctitle) in zip(axes2, cm_keys):
        cm = threshold_suite["test_confusion_matrices"][ckey]
        r = comp_df[comp_df["policy_key"] == ckey].iloc[0]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax_c,
            xticklabels=["Pred: Patuh SOP (0)", "Pred: Potensi Deviasi (1)"],
            yticklabels=["Aktual: Patuh SOP (0)", "Aktual: Deviasi SOP (1)"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax_c.set_title(
            f"{ctitle}\nTest Rec={r['test_recall']:.3f} | Prec={r['test_precision']:.3f} | FN={int(r['test_fn'])} | Flag={r['test_flag_rate']*100:.1f}%",
            fontsize=9.6,
            fontweight="bold",
            pad=10,
        )
        ax_c.set_xlabel("Prediksi Model Causal-Only", fontsize=9.2)
        ax_c.set_ylabel("Kenyataan Aktual (Testing Set)", fontsize=9.2)

    fig2.suptitle(
        "Perbandingan Confusion Matrix pada Testing Set (10% Akhir, Strict Cutoff) — Penurunan False Negative untuk Screening RPA",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    cm_path = out_dir / "tahap3_causal_only_test_confusion_matrices.png"
    fig2.savefig(cm_path, dpi=180, bbox_inches="tight")
    plt.close(fig2)

    return {
        "pr_tradeoff_plot": pr_path,
        "test_cm_plot": cm_path,
    }



# ==============================================================================
# BAGIAN 5: ORCHESTRATOR PIPELINE PREFIX 1 CAUSAL-ONLY (END-TO-END CLI)
# ==============================================================================

def run_prefix1_causal_pipeline(
    df: pd.DataFrame,
    exclude_amount_artifacts: bool = True,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """
    Menjalankan pipeline lengkap Tahap 3 untuk Model Utama Prefix 1 Causal-Only:
    1. Strict Temporal Cutoff Chronological Split (70/20/10, bebas artefak `Amount <= 0`).
    2. Pelatihan XGBoost Classifier (`eval_metric="aucpr"`) pada Eksperimen C (Causal-Only).
    3. Evaluasi kebijakan threshold terkunci (Validation -> Testing) & visualisasi PR/CM.
    4. Penyimpanan model `.pkl`, `rpa_model_config.json`, `history_cases.csv`, dan laporan CSV.
    """
    strict_prep = prepare_prefix1_experiment_splits(
        df,
        target_mode="sop_deviation",
        split_strategy="chronological",
        random_state=RANDOM_STATE,
        strict_cutoff_labels=True,
        strict_val_cutoff=True,
        exclude_amount_artifacts=exclude_amount_artifacts,
    )
    strict_sp = strict_prep["experiments"]["C_Historical_Enhanced"]
    strict_audit = strict_prep["case_split"]["validity_audit"]
    validity_df = build_chronological_validity_table(strict_prep["case_split"])

    trained = train_xgboost_classifier(
        strict_sp,
        xgb_params={"eval_metric": "aucpr"},
    )
    eval_res = evaluate_xgboost_model(trained, strict_sp)
    threshold_suite = evaluate_causal_threshold_suite(
        trained_bundle=trained,
        split_data=strict_sp,
    )

    causal_hist_defaults = {
        col: float(strict_sp["val_df"][col].dropna().median())
        for col in PREFIX1_HIST_NUM_COLS
        if col in strict_sp["val_df"].columns and strict_sp["val_df"][col].notna().any()
    }

    trained_locked = dict(trained)
    trained_locked["optimal_threshold"] = float(threshold_suite["recommended_threshold"])

    model_path = None
    config_path = None
    plot_paths: Dict[str, Path] = {}

    if save_outputs:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        validity_df.to_csv(REPORTS_DIR / "tahap3_causal_chronological_validity_audit.csv", index=False)
        threshold_suite["comparison_df"].to_csv(
            REPORTS_DIR / "tahap3_causal_threshold_val_vs_test.csv", index=False
        )
        plot_paths = plot_causal_threshold_diagnostics(threshold_suite, output_dir=FIGURES_DIR)

        model_path = save_prefix_model_bundle(
            prefix_length=1,
            target_mode="sop_deviation",
            trained_bundle=trained_locked,
            split_data=strict_sp,
            eval_res=eval_res,
            filename="xgboost_model_prefix_1_historical_chronological.pkl",
            extra_metadata={
                "split_strategy": (
                    "chronological_strict_cutoff_tanpa_artefak_amount"
                    if exclude_amount_artifacts
                    else "chronological_strict_cutoff"
                ),
                "locked_thresholds": threshold_suite["locked_thresholds"],
                "rpa_recommended_threshold": float(threshold_suite["recommended_threshold"]),
                "rpa_strict_threshold": float(threshold_suite["strict_threshold"]),
                "chronological_validity_audit": {
                    k: (str(v) if isinstance(v, pd.Timestamp) else v)
                    for k, v in strict_audit.items()
                },
                "causal_history_defaults": causal_hist_defaults,
                "threshold_comparison_df": threshold_suite["comparison_df"],
            },
        )

        config_payload = {
            "model_file": model_path.name,
            "history_file": "history_cases.csv",
            "target": "sop_deviation (1 = potensi deviasi terhadap varian SOP ideal)",
            "split_strategy": (
                "chronological_strict_cutoff_tanpa_artefak_amount"
                if exclude_amount_artifacts
                else "chronological_strict_cutoff"
            ),
            "recommended_threshold": float(threshold_suite["recommended_threshold"]),
            "threshold_policy": "val_recall_60 (dikunci di validation set)",
            "locked_thresholds": threshold_suite["locked_thresholds"],
            "feature_cols": list(strict_sp["feature_cols"]),
            "categorical_cols": list(strict_sp["categorical_cols"]),
            "numerical_cols": list(strict_sp["numerical_cols"]),
        }
        config_path = MODELS_DIR / "rpa_model_config.json"
        config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    return {
        "strict_prep": strict_prep,
        "split_data": strict_sp,
        "validity_df": validity_df,
        "trained_bundle": trained_locked,
        "eval_res": eval_res,
        "threshold_suite": threshold_suite,
        "model_path": model_path,
        "config_path": config_path,
        "plot_paths": plot_paths,
    }
