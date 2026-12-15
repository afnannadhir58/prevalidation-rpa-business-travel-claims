"""
Titik masuk utama (Entry Point CLI) untuk menjalankan seluruh alur kerja proyek
Process Mining & RPA Pre-Validation (Prefix 1 Causal-Only):

1. Pemuatan Dataset BPI Challenge 2020 (`data/domestic_declarations_clean.csv`)
2. Tahap 1: Process Discovery (Inductive Mining vs Heuristic Mining & Perbandingan dengan SOP Ideal)
3. Tahap 2: Bottleneck Analysis (Performance DFG Berbobot Durasi: Waiting Time & Frekuensi Loop Rejection)
4. Tahap 3: Pemodelan XGBoost Classifier — Prefix 1 Causal-Only (Strict Temporal Cutoff, Bebas Artefak Amount<=0)
5. Tahap 4: Explainability SHAP TreeExplainer (Global & Local) untuk Gerbang Pra-Validasi RPA
"""

from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLEAN_CSV_PATH, FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from src.data.load_event_log import get_log_statistics, load_xes_to_dataframe
from src.explainability.shap_explainer import SHAPXGBoostExplainer
from src.modeling.xgboost_pipeline import run_prefix1_causal_pipeline
from src.process_mining.bottleneck_analysis import run_full_bottleneck_analysis
from src.process_mining.discovery import run_full_process_discovery


def main() -> None:
    start_ts = time.time()
    print("=" * 85)
    print("  PROCESS MINING & RPA PRE-VALIDATION (PREFIX 1 CAUSAL-ONLY — BPI CHALLENGE 2020)")
    print("=" * 85)

    # ------------------------------------------------------------------
    # 0. PEMUATAN DATASET (BPI 2020 - domestic_declarations_clean.csv)
    # ------------------------------------------------------------------
    print(f"\n[0/4] Memuat dataset Event Log dari: {CLEAN_CSV_PATH} ...")
    df = load_xes_to_dataframe(CLEAN_CSV_PATH, use_cache=True)
    stats = get_log_statistics(df)

    print(f"  -> Total Event           : {stats['total_events']:,}")
    print(f"  -> Total Case (Deklarasi): {stats['total_cases']:,}")
    print(f"  -> Total Varian Alur     : {stats['total_variants']:,}")
    print(f"  -> Aktivitas Unik        : {stats['total_unique_activities']}")
    print(f"  -> Role Unik             : {stats['total_unique_roles']}")
    print(f"  -> Resource Unik         : {stats['total_unique_resources']}")
    print(
        f"  -> Case Patuh SOP Ideal  : {stats['sop_compliant_cases']:,} ({stats['sop_compliant_pct']:.2f}%)"
    )
    print(
        f"  -> Case Mengalami Reject : {stats['cases_with_rejection']:,} ({stats['cases_with_rejection_pct']:.2f}%)"
    )

    # ------------------------------------------------------------------
    # 1. TAHAP 1: PROCESS DISCOVERY
    # ------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("[1/4] TAHAP 1: PROCESS DISCOVERY (INDUCTIVE MINING VS HEURISTIC MINING)")
    print("-" * 85)
    disc_res = run_full_process_discovery(df)
    print("\nHasil Perbandingan terhadap SOP Ideal:")
    print(disc_res["comparison_df"].to_string(index=False))
    print(f"\n>> Model Terbaik Dibandingkan SOP Ideal: {disc_res['best_model_name']}")

    # ------------------------------------------------------------------
    # 2. TAHAP 2: BOTTLENECK ANALYSIS
    # ------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("[2/4] TAHAP 2: BOTTLENECK ANALYSIS (PERFORMANCE DFG BERBOBOT DURASI)")
    print("-" * 85)
    bn_res = run_full_bottleneck_analysis(df)
    top_bn = bn_res["ranking_df"].head(8)[
        [
            "bottleneck_rank",
            "transition_name",
            "transition_count",
            "mean_waiting_hours",
            "total_waiting_days",
            "bottleneck_severity_score",
        ]
    ]
    print("\nTop 8 Peringkat Tahap Bottleneck:")
    print(top_bn.to_string(index=False))

    print("\nRingkasan Frekuensi Loop Rejection per Aktivitas:")
    print(bn_res["rejection_info"]["rejection_by_activity_df"].to_string(index=False))

    # ------------------------------------------------------------------
    # 3. TAHAP 3: XGBOOST CLASSIFIER (PREFIX 1 CAUSAL-ONLY, STRICT CUTOFF)
    # ------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("[3/4] TAHAP 3: XGBOOST CLASSIFIER (PREFIX 1 CAUSAL-ONLY — STRICT CHRONOLOGICAL)")
    print("-" * 85)
    p1_res = run_prefix1_causal_pipeline(df, exclude_amount_artifacts=True, save_outputs=True)

    print("\nAudit Validitas Chronological Split (Strict Cutoff, Bebas Artefak Amount<=0):")
    print(p1_res["validity_df"].to_string(index=False))

    print("\nEvaluasi Threshold Terkunci (Validation -> Testing):")
    th_cols = [
        "kebijakan_threshold",
        "locked_threshold_val",
        "val_recall",
        "val_precision",
        "test_recall",
        "test_precision",
        "test_f1",
        "test_f2",
        "test_flag_rate",
    ]
    print(p1_res["threshold_suite"]["comparison_df"][th_cols].to_string(index=False))

    # ------------------------------------------------------------------
    # 4. TAHAP 4: GLOBAL SHAP EXPLAINABILITY (PREFIX 1 CAUSAL-ONLY)
    # ------------------------------------------------------------------
    print("\n" + "-" * 85)
    print("[4/4] TAHAP 4: SHAP TREEEXPLAINER (PREFIX 1 CAUSAL-ONLY)")
    print("-" * 85)
    explainer = SHAPXGBoostExplainer(
        model=p1_res["trained_bundle"]["model"],
        preprocessor=p1_res["trained_bundle"]["preprocessor"],
        feature_cols=p1_res["split_data"]["feature_cols"],
    )
    shap_plot = explainer.generate_global_shap_summary_plot(
        p1_res["split_data"]["test_df"],
        max_display=14,
        output_path=FIGURES_DIR / "tahap4_causal_only_shap_global.png",
    )
    print(f"  -> Global SHAP Summary disimpan di: {shap_plot}")

    elapsed = time.time() - start_ts
    print("\n" + "=" * 85)
    print(f"SELESAI DALAM {elapsed:.2f} DETIK!")
    print(f"  - Laporan Tabel CSV : {REPORTS_DIR}")
    print(f"  - Grafik Visualisasi: {FIGURES_DIR}")
    print(f"  - Model Tersimpan   : {MODELS_DIR}")
    print(f"  - Portal Web RPA    : jalankan `python web_server.py` lalu buka http://localhost:8000")
    print("=" * 85)


if __name__ == "__main__":
    main()
