"""
Tahap 2: Bottleneck Analysis (Sesuai Flowchart).
Mengimplementasikan:
1. Metode: Performance DFG Berbobot Durasi (menggunakan PM4Py & Pandas).
2. Analisis 1: Waiting Time antar Transisi (mean, median, P90, max, total jam/hari).
3. Analisis 2: Frekuensi Loop Rejection (analisis event REJECTED, transisi rework/loop, dan dampak keterlambatan).
4. Output Akhir: Peringkat Tahap Bottleneck (gabungan skor dampak durasi tunggu dan frekuensi loop rejection).
"""

from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pm4py

from src.config import (
    ACTIVITY_COL,
    CASE_ID_COL,
    FIGURES_DIR,
    REJECTION_KEYWORD,
    REPORTS_DIR,
    RESOURCE_COL,
    ROLE_COL,
    TIMESTAMP_COL,
)


def discover_performance_dfg_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menjalankan metode Performance DFG Berbobot Durasi menggunakan PM4Py (`pm4py.discover_performance_dfg`)
    serta menggabungkannya dengan frekuensi DFG (`pm4py.discover_dfg`).
    Mengembalikan DataFrame berisi metrik durasi (mean, median, max, min, sum) antar pasangan aktivitas.
    """
    pm_df = pm4py.format_dataframe(
        df.copy(),
        case_id=CASE_ID_COL,
        activity_key=ACTIVITY_COL,
        timestamp_key=TIMESTAMP_COL,
    )

    perf_dfg, start_activities, end_activities = pm4py.discover_performance_dfg(
        pm_df,
        activity_key=ACTIVITY_COL,
        case_id_key=CASE_ID_COL,
        timestamp_key=TIMESTAMP_COL,
    )
    freq_dfg, _, _ = pm4py.discover_dfg(
        pm_df,
        activity_key=ACTIVITY_COL,
        case_id_key=CASE_ID_COL,
        timestamp_key=TIMESTAMP_COL,
    )

    rows = []
    for (src_act, tgt_act), perf_stats in perf_dfg.items():
        freq = int(freq_dfg.get((src_act, tgt_act), 0))
        mean_sec = float(perf_stats.get("mean", 0.0))
        median_sec = float(perf_stats.get("median", 0.0))
        max_sec = float(perf_stats.get("max", 0.0))
        min_sec = float(perf_stats.get("min", 0.0))
        sum_sec = float(perf_stats.get("sum", 0.0))

        rows.append(
            {
                "source_activity": src_act,
                "target_activity": tgt_act,
                "transition_name": f"{src_act} -> {tgt_act}",
                "dfg_frequency": freq,
                "mean_waiting_hours": mean_sec / 3600.0,
                "median_waiting_hours": median_sec / 3600.0,
                "mean_waiting_days": mean_sec / 86400.0,
                "median_waiting_days": median_sec / 86400.0,
                "max_waiting_days": max_sec / 86400.0,
                "min_waiting_seconds": min_sec,
                "total_waiting_days": sum_sec / 86400.0,
            }
        )

    perf_df = pd.DataFrame(rows).sort_values(
        by="mean_waiting_hours", ascending=False
    ).reset_index(drop=True)
    return perf_df


def extract_transitions_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mengekstrak setiap pasangan transisi berurutan (Event ke-i -> Event ke-(i+1))
    di dalam masing-masing Case menggunakan Pandas.
    """
    sorted_df = df.sort_values(by=[CASE_ID_COL, TIMESTAMP_COL, "event_index"]).copy()

    sorted_df["next_case_id"] = sorted_df[CASE_ID_COL].shift(-1)
    sorted_df["target_activity"] = sorted_df[ACTIVITY_COL].shift(-1)
    sorted_df["target_timestamp"] = sorted_df[TIMESTAMP_COL].shift(-1)
    sorted_df["target_role"] = sorted_df[ROLE_COL].shift(-1)
    sorted_df["target_resource"] = sorted_df[RESOURCE_COL].shift(-1)

    # Filter hanya transisi yang masih berada pada Case ID yang sama
    valid_mask = sorted_df[CASE_ID_COL] == sorted_df["next_case_id"]
    trans_df = sorted_df[valid_mask].copy()

    trans_df = trans_df.rename(
        columns={
            ACTIVITY_COL: "source_activity",
            TIMESTAMP_COL: "source_timestamp",
            ROLE_COL: "source_role",
            RESOURCE_COL: "source_resource",
        }
    )

    trans_df["transition_name"] = (
        trans_df["source_activity"] + " -> " + trans_df["target_activity"]
    )
    trans_df["waiting_seconds"] = (
        trans_df["target_timestamp"] - trans_df["source_timestamp"]
    ).dt.total_seconds()
    trans_df["waiting_hours"] = trans_df["waiting_seconds"] / 3600.0
    trans_df["waiting_days"] = trans_df["waiting_seconds"] / 86400.0

    # Tandai apakah transisi ini melibatkan aktivitas REJECTED atau pengulangan (Loop)
    trans_df["is_rejection_transition"] = trans_df["source_activity"].str.contains(
        REJECTION_KEYWORD, case=False, na=False
    ) | trans_df["target_activity"].str.contains(
        REJECTION_KEYWORD, case=False, na=False
    )
    trans_df["is_rework_resubmission"] = trans_df["source_activity"].str.contains(
        REJECTION_KEYWORD, case=False, na=False
    ) & trans_df["target_activity"].str.contains("SUBMITTED", case=False, na=False)

    return trans_df


def analyze_transition_waiting_times(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analisis Cabang 1 pada Flowchart Tahap 2: Waiting Time antar Transisi.
    Menghitung statistik lengkap waktu tunggu untuk setiap transisi antar aktivitas.
    """
    trans_df = extract_transitions_dataframe(df)

    grouped = trans_df.groupby(
        ["source_activity", "target_activity", "transition_name"], as_index=False
    ).agg(
        transition_count=("waiting_hours", "count"),
        affected_cases=(CASE_ID_COL, "nunique"),
        mean_waiting_hours=("waiting_hours", "mean"),
        median_waiting_hours=("waiting_hours", "median"),
        std_waiting_hours=("waiting_hours", "std"),
        p90_waiting_hours=("waiting_hours", lambda s: float(np.percentile(s, 90))),
        max_waiting_hours=("waiting_hours", "max"),
        total_waiting_hours=("waiting_hours", "sum"),
        mean_waiting_days=("waiting_days", "mean"),
        median_waiting_days=("waiting_days", "median"),
        total_waiting_days=("waiting_days", "sum"),
        is_rejection_related=("is_rejection_transition", "any"),
    )

    grouped["std_waiting_hours"] = grouped["std_waiting_hours"].fillna(0.0)
    grouped = grouped.sort_values(
        by="mean_waiting_hours", ascending=False
    ).reset_index(drop=True)
    return grouped


def analyze_rejection_loops(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analisis Cabang 2 pada Flowchart Tahap 2: Frekuensi Loop Rejection.
    Menganalisis:
    1. Frekuensi setiap aktivitas penolakan (Declaration REJECTED by ...).
    2. Frekuensi transisi loop pengajuan ulang (Rework Loop pasca Rejection).
    3. Perbandingan durasi total penyelesaian antara Case Normal vs Case yang mengalami Loop Rejection.
    """
    total_cases = df[CASE_ID_COL].nunique()

    # 1. Statistik per jenis aktivitas REJECTED
    rej_events = df[
        df[ACTIVITY_COL].str.contains(REJECTION_KEYWORD, case=False, na=False)
    ].copy()

    rej_by_activity = (
        rej_events.groupby([ACTIVITY_COL, ROLE_COL], as_index=False)
        .agg(
            rejection_event_count=("event_index", "count"),
            unique_cases_rejected=(CASE_ID_COL, "nunique"),
        )
        .sort_values(by="rejection_event_count", ascending=False)
        .reset_index(drop=True)
    )
    rej_by_activity["pct_of_all_cases"] = (
        rej_by_activity["unique_cases_rejected"] / total_cases
    ) * 100.0

    # 2. Statistik transisi yang melibatkan Rejection / Loop
    trans_df = extract_transitions_dataframe(df)
    rej_transitions = (
        trans_df[trans_df["is_rejection_transition"]]
        .groupby(
            ["source_activity", "target_activity", "transition_name"], as_index=False
        )
        .agg(
            loop_transition_count=("waiting_hours", "count"),
            unique_cases=(CASE_ID_COL, "nunique"),
            mean_waiting_hours=("waiting_hours", "mean"),
            median_waiting_hours=("waiting_hours", "median"),
            total_waiting_days=("waiting_days", "sum"),
        )
        .sort_values(by="loop_transition_count", ascending=False)
        .reset_index(drop=True)
    )

    # 3. Dampak terhadap durasi level Case
    case_times = df.groupby(CASE_ID_COL, sort=False).agg(
        start_time=(TIMESTAMP_COL, "min"),
        end_time=(TIMESTAMP_COL, "max"),
        num_events=(ACTIVITY_COL, "count"),
        unique_acts=(ACTIVITY_COL, "nunique"),
    )
    case_times["duration_days"] = (
        case_times["end_time"] - case_times["start_time"]
    ).dt.total_seconds() / 86400.0
    rejected_case_ids = set(rej_events[CASE_ID_COL].unique())
    case_times["has_rejection_loop"] = case_times.index.isin(rejected_case_ids) | (
        case_times["num_events"] > case_times["unique_acts"]
    )

    impact_summary = (
        case_times.groupby("has_rejection_loop", as_index=False)
        .agg(
            case_count=("duration_days", "count"),
            mean_duration_days=("duration_days", "mean"),
            median_duration_days=("duration_days", "median"),
            mean_num_events=("num_events", "mean"),
        )
    )

    return {
        "rejection_by_activity_df": rej_by_activity,
        "rejection_transitions_df": rej_transitions,
        "case_impact_summary_df": impact_summary,
    }


def build_bottleneck_ranking(
    waiting_df: pd.DataFrame,
    min_transition_count: int = 20,
) -> pd.DataFrame:
    """
    Membangun Output Akhir Tahap 2: Peringkat Tahap Bottleneck.
    Menggabungkan:
    - Skor Rata-Rata Waktu Tunggu (Normalized Mean Waiting Time)
    - Skor Total Beban Waktu Tunggu Kumulatif (Normalized Total Waiting Days = Mean x Frequency)
    - Skor Penalti Loop / Rejection (Apakah transisi merupakan bagian dari loop penolakan/rework)
    """
    filtered = waiting_df[waiting_df["transition_count"] >= min_transition_count].copy()
    if filtered.empty:
        filtered = waiting_df.copy()

    max_mean = max(filtered["mean_waiting_hours"].max(), 1e-6)
    max_total = max(filtered["total_waiting_days"].max(), 1e-6)
    max_p90 = max(filtered["p90_waiting_hours"].max(), 1e-6)

    filtered["norm_mean_wait"] = filtered["mean_waiting_hours"] / max_mean
    filtered["norm_total_wait"] = filtered["total_waiting_days"] / max_total
    filtered["norm_p90_wait"] = filtered["p90_waiting_hours"] / max_p90
    filtered["rejection_loop_bonus"] = filtered["is_rejection_related"].astype(float) * 0.15

    # Skor indeks bottleneck komposit (0 - 100)
    filtered["bottleneck_severity_score"] = (
        0.40 * filtered["norm_mean_wait"]
        + 0.35 * filtered["norm_total_wait"]
        + 0.15 * filtered["norm_p90_wait"]
        + filtered["rejection_loop_bonus"]
    ) * 100.0

    filtered = filtered.sort_values(
        by="bottleneck_severity_score", ascending=False
    ).reset_index(drop=True)
    filtered["bottleneck_rank"] = np.arange(1, len(filtered) + 1)

    def categorize_bottleneck(row) -> str:
        if row["is_rejection_related"]:
            return "Rework / Rejection Loop Bottleneck"
        if "Request Payment -> Payment Handled" in row["transition_name"]:
            return "Payment Processing Bottleneck"
        if "SUPERVISOR -> Request Payment" in row["transition_name"]:
            return "Post-Approval to Payment Bottleneck"
        if "ADMINISTRATION" in row["transition_name"]:
            return "Administrative / Approval Bottleneck"
        return "Approval Handover Bottleneck"

    filtered["bottleneck_category"] = filtered.apply(categorize_bottleneck, axis=1)

    cols_order = [
        "bottleneck_rank",
        "transition_name",
        "bottleneck_category",
        "bottleneck_severity_score",
        "transition_count",
        "affected_cases",
        "mean_waiting_hours",
        "median_waiting_hours",
        "p90_waiting_hours",
        "mean_waiting_days",
        "total_waiting_days",
        "is_rejection_related",
        "source_activity",
        "target_activity",
    ]
    return filtered[cols_order]


def plot_bottleneck_visualizations(
    ranking_df: pd.DataFrame,
    rej_by_activity_df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Membuat dan menyimpan grafik visualisasi Tahap 2 (Bottleneck Analysis):
    1. Top 10 Transisi dengan Rata-Rata Waiting Time Tertinggi.
    2. Frekuensi Loop Rejection per Aktivitas & Role.
    3. Peringkat Tahap Bottleneck Berdasarkan Skor Keparahan Komposit.
    """
    target_dir = output_dir if output_dir else FIGURES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = {}

    # 1. Plot Top 10 Waiting Time antar Transisi
    top_wait = (
        ranking_df.sort_values(by="mean_waiting_hours", ascending=False)
        .head(10)
        .iloc[::-1]
    )
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    bars1 = ax1.barh(
        top_wait["transition_name"],
        top_wait["mean_waiting_hours"],
        color="#e6550d",
        edgecolor="black",
        alpha=0.88,
    )
    for bar, days in zip(bars1, top_wait["mean_waiting_days"]):
        w = bar.get_width()
        ax1.annotate(
            f" {w:.1f} jam ({days:.2f} hari)",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )
    ax1.set_xlim(0, top_wait["mean_waiting_hours"].max() * 1.28)
    ax1.set_xlabel("Rata-Rata Waktu Tunggu (Jam)", fontsize=11, fontweight="bold")
    ax1.set_title(
        "Tahap 2: Top 10 Waiting Time antar Transisi (Performance DFG Berbobot Durasi)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    p1 = target_dir / "tahap2_top10_waiting_time_transisi.png"
    plt.savefig(p1, dpi=180)
    plt.close(fig1)
    saved_paths["waiting_time_plot"] = p1

    # 2. Plot Frekuensi Loop Rejection
    rej_plot_df = rej_by_activity_df.iloc[::-1]
    fig2, ax2 = plt.subplots(figsize=(11, 5.2))
    bars2 = ax2.barh(
        rej_plot_df[ACTIVITY_COL],
        rej_plot_df["rejection_event_count"],
        color="#d62728",
        edgecolor="black",
        alpha=0.88,
    )
    for bar, pct in zip(bars2, rej_plot_df["pct_of_all_cases"]):
        w = bar.get_width()
        ax2.annotate(
            f" {int(w):,} events ({pct:.2f}% cases)",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_xlim(0, rej_plot_df["rejection_event_count"].max() * 1.3)
    ax2.set_xlabel("Frekuensi Kejadian Rejection", fontsize=11, fontweight="bold")
    ax2.set_title(
        "Tahap 2: Frekuensi Loop Rejection Berdasarkan Aktivitas Penolakan",
        fontsize=12.5,
        fontweight="bold",
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    p2 = target_dir / "tahap2_frekuensi_loop_rejection.png"
    plt.savefig(p2, dpi=180)
    plt.close(fig2)
    saved_paths["rejection_loop_plot"] = p2

    # 3. Plot Peringkat Tahap Bottleneck (Top 10 Severity Score)
    top_rank = ranking_df.head(10).iloc[::-1]
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    colors3 = [
        "#9467bd" if is_rej else "#1f77b4"
        for is_rej in top_rank["is_rejection_related"]
    ]
    bars3 = ax3.barh(
        top_rank["transition_name"],
        top_rank["bottleneck_severity_score"],
        color=colors3,
        edgecolor="black",
        alpha=0.9,
    )
    for bar, rank_num, tot_days in zip(
        bars3, top_rank["bottleneck_rank"], top_rank["total_waiting_days"]
    ):
        w = bar.get_width()
        ax3.annotate(
            f" Rank #{rank_num} | Skor: {w:.1f} (Total: {tot_days:,.0f} hari)",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )
    ax3.set_xlim(0, top_rank["bottleneck_severity_score"].max() * 1.38)
    ax3.set_xlabel("Skor Keparahan Bottleneck (0 - 100)", fontsize=11, fontweight="bold")
    ax3.set_title(
        "Tahap 2 (Output): Peringkat Tahap Bottleneck Terparah pada Proses Deklarasi",
        fontsize=12.5,
        fontweight="bold",
    )
    ax3.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    p3 = target_dir / "tahap2_peringkat_tahap_bottleneck.png"
    plt.savefig(p3, dpi=180)
    plt.close(fig3)
    saved_paths["bottleneck_ranking_plot"] = p3

    # 4. Plot Matriks Heatmap Performance DFG Berbobot Durasi (Rata-Rata Jam Tunggu)
    import seaborn as sns

    pivot_df = ranking_df.pivot(
        index="source_activity",
        columns="target_activity",
        values="mean_waiting_hours",
    ).fillna(0.0)
    fig4, ax4 = plt.subplots(figsize=(13, 8.5))
    sns.heatmap(
        pivot_df,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={"label": "Rata-Rata Waktu Tunggu (Jam)"},
        annot_kws={"size": 8},
        ax=ax4,
    )
    ax4.set_title(
        "Tahap 2: Matriks Performance DFG Berbobot Durasi (Rata-Rata Jam Tunggu antar Aktivitas)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax4.set_xlabel("Target Activity (Aktivitas Tujuan)", fontsize=10.5, fontweight="bold")
    ax4.set_ylabel("Source Activity (Aktivitas Asal)", fontsize=10.5, fontweight="bold")
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.yticks(fontsize=8.5)
    plt.tight_layout()
    p4 = target_dir / "tahap2_heatmap_performance_dfg.png"
    plt.savefig(p4, dpi=180)
    plt.close(fig4)
    saved_paths["performance_dfg_heatmap"] = p4

    return saved_paths


def run_full_bottleneck_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Menjalankan keseluruhan alur Tahap 2 (Bottleneck Analysis) dari awal hingga akhir:
    - Performance DFG Berbobot Durasi (PM4Py)
    - Waiting Time antar Transisi (Pandas)
    - Frekuensi Loop Rejection
    - Peringkat Tahap Bottleneck & Penyimpanan Laporan/Visualisasi
    """
    perf_dfg_df = discover_performance_dfg_metrics(df)
    waiting_df = analyze_transition_waiting_times(df)
    rejection_info = analyze_rejection_loops(df)
    ranking_df = build_bottleneck_ranking(waiting_df, min_transition_count=20)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    perf_dfg_df.to_csv(REPORTS_DIR / "tahap2_performance_dfg_pm4py.csv", index=False)
    waiting_df.to_csv(REPORTS_DIR / "tahap2_waiting_time_transisi.csv", index=False)
    rejection_info["rejection_by_activity_df"].to_csv(
        REPORTS_DIR / "tahap2_frekuensi_rejection_per_aktivitas.csv", index=False
    )
    rejection_info["rejection_transitions_df"].to_csv(
        REPORTS_DIR / "tahap2_transisi_loop_rejection.csv", index=False
    )
    ranking_df.to_csv(
        REPORTS_DIR / "tahap2_peringkat_tahap_bottleneck.csv", index=False
    )

    plot_paths = plot_bottleneck_visualizations(
        ranking_df, rejection_info["rejection_by_activity_df"]
    )

    return {
        "perf_dfg_df": perf_dfg_df,
        "waiting_df": waiting_df,
        "rejection_info": rejection_info,
        "ranking_df": ranking_df,
        "plot_paths": plot_paths,
    }
