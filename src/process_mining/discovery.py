"""
Tahap 1: Process Discovery (Sesuai Flowchart).
Mengimplementasikan:
1. Penemuan model proses menggunakan Inductive Mining (PM4Py).
2. Penemuan model proses menggunakan Heuristic Mining (PM4Py).
3. Evaluasi dan perbandingan kedua hasil terhadap SOP Ideal:
   Submission -> Approval by Travel Administration -> Forward to Budget Owner
   -> Supervisor (1 langkah jika Budget Owner == SPV) -> Director (In Some Case)
   -> Payment Requested and Made.
4. Pemilihan model dengan performa terbaik jika dibandingkan dengan SOP Ideal.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pm4py
import seaborn as sns

from src.config import (
    ACTIVITY_COL,
    CASE_ID_COL,
    FIGURES_DIR,
    REPORTS_DIR,
    SOP_COMPLIANT_VARIANTS,
    SOP_IDEAL_STEPS,
    TIMESTAMP_COL,
)


def prepare_pm4py_df(df: pd.DataFrame) -> pd.DataFrame:
    """Memastikan DataFrame terformat sesuai standar PM4Py."""
    return pm4py.format_dataframe(
        df.copy(),
        case_id=CASE_ID_COL,
        activity_key=ACTIVITY_COL,
        timestamp_key=TIMESTAMP_COL,
    )


def build_sop_ideal_reference_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Membangun Event Log referensi yang hanya berisi case-case yang mematuhi SOP Ideal.
    Digunakan sebagai benchmark 'SOP Ideal' saat melakukan Conformance Checking
    antara hasil Inductive Mining dan Heuristic Mining.
    """
    compliant_set = set(SOP_COMPLIANT_VARIANTS)
    traces = df.groupby(CASE_ID_COL, sort=False)[ACTIVITY_COL].apply(tuple)
    compliant_cases = traces[traces.isin(compliant_set)].index

    sop_df = df[df[CASE_ID_COL].isin(compliant_cases)].copy()
    return prepare_pm4py_df(sop_df)


def discover_inductive_model(
    df: pd.DataFrame, noise_threshold: float = 0.10
) -> Dict[str, Any]:
    """
    Menjalankan algoritma Inductive Miner pada Event Log (default noise_threshold=0.10
    hasil optimasi untuk menyaring noise varian langka dan mencegah flower model).
    Menghasilkan Process Tree dan Petri Net (net, initial_marking, final_marking).
    """
    pm_df = prepare_pm4py_df(df)
    process_tree = pm4py.discover_process_tree_inductive(
        pm_df,
        noise_threshold=noise_threshold,
        activity_key=ACTIVITY_COL,
        case_id_key=CASE_ID_COL,
        timestamp_key=TIMESTAMP_COL,
    )
    net, im, fm = pm4py.convert_to_petri_net(process_tree)
    return {
        "name": f"Inductive Mining (nt={noise_threshold})",
        "noise_threshold": noise_threshold,
        "process_tree": process_tree,
        "net": net,
        "initial_marking": im,
        "final_marking": fm,
        "num_places": len(net.places),
        "num_transitions": len(net.transitions),
        "num_arcs": len(net.arcs),
    }


def discover_heuristic_model(
    df: pd.DataFrame,
    dependency_threshold: float = 0.99,
    and_threshold: float = 0.80,
    loop_two_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Menjalankan algoritma Heuristic Miner pada Event Log (default dependency_threshold=0.99
    dan and_threshold=0.80 hasil optimasi presisi & simplisitas Petri Net).
    Menghasilkan Heuristics Net dan Petri Net (net, initial_marking, final_marking).
    """
    pm_df = prepare_pm4py_df(df)
    heu_net = pm4py.discover_heuristics_net(
        pm_df,
        dependency_threshold=dependency_threshold,
        and_threshold=and_threshold,
        loop_two_threshold=loop_two_threshold,
        activity_key=ACTIVITY_COL,
        case_id_key=CASE_ID_COL,
        timestamp_key=TIMESTAMP_COL,
    )
    net, im, fm = pm4py.discover_petri_net_heuristics(
        pm_df,
        dependency_threshold=dependency_threshold,
        and_threshold=and_threshold,
        loop_two_threshold=loop_two_threshold,
        activity_key=ACTIVITY_COL,
        case_id_key=CASE_ID_COL,
        timestamp_key=TIMESTAMP_COL,
    )
    return {
        "name": f"Heuristic Mining (dt={dependency_threshold})",
        "dependency_threshold": dependency_threshold,
        "heuristics_net": heu_net,
        "net": net,
        "initial_marking": im,
        "final_marking": fm,
        "num_places": len(net.places),
        "num_transitions": len(net.transitions),
        "num_arcs": len(net.arcs),
    }


def evaluate_petri_net(
    net,
    im,
    fm,
    full_df: pd.DataFrame,
    sop_df: pd.DataFrame,
    model_name: str,
) -> Dict[str, Any]:
    """
    Mengevaluasi Petri Net hasil Process Discovery terhadap:
    1. Event Log Aktual (Full Dataset BPI 2020)
    2. Event Log Referensi SOP Ideal (Sesuai Flowchart)

    Metrik yang dihitung:
    - Fitness (Token-Based Replay) terhadap SOP Ideal & Full Log
    - Precision (Token-Based Replay) terhadap SOP Ideal & Full Log
    - Generalization & Simplicity
    - F1-Score terhadap SOP Ideal (Harmonic Mean dari SOP Fitness & SOP Precision)
    - Skor Gabungan (Composite Score) untuk penentuan pemenang model terbaik
    """
    # 1. Conformance terhadap Log SOP Ideal
    fit_sop_res = pm4py.fitness_token_based_replay(
        sop_df,
        net,
        im,
        fm,
        activity_key=ACTIVITY_COL,
        case_id_key=CASE_ID_COL,
        timestamp_key=TIMESTAMP_COL,
    )
    fitness_sop = float(
        fit_sop_res.get("average_trace_fitness", fit_sop_res.get("log_fitness", 0.0))
    )

    prec_sop = float(
        pm4py.precision_token_based_replay(
            sop_df,
            net,
            im,
            fm,
            activity_key=ACTIVITY_COL,
            case_id_key=CASE_ID_COL,
            timestamp_key=TIMESTAMP_COL,
        )
    )

    # 2. Conformance terhadap Full Event Log
    fit_full_res = pm4py.fitness_token_based_replay(
        full_df,
        net,
        im,
        fm,
        activity_key=ACTIVITY_COL,
        case_id_key=CASE_ID_COL,
        timestamp_key=TIMESTAMP_COL,
    )
    fitness_full = float(
        fit_full_res.get("average_trace_fitness", fit_full_res.get("log_fitness", 0.0))
    )

    prec_full = float(
        pm4py.precision_token_based_replay(
            full_df,
            net,
            im,
            fm,
            activity_key=ACTIVITY_COL,
            case_id_key=CASE_ID_COL,
            timestamp_key=TIMESTAMP_COL,
        )
    )

    # 3. Generalization & Simplicity menggunakan fungsi evaluasi bawaan PM4Py
    from pm4py.algo.evaluation.generalization import algorithm as generalization_evaluator
    from pm4py.algo.evaluation.simplicity import algorithm as simplicity_evaluator

    generalization = float(generalization_evaluator.apply(full_df, net, im, fm))
    simplicity = float(simplicity_evaluator.apply(net))

    # 4. F1-Score terhadap SOP Ideal & Composite Score
    f1_sop = (
        (2 * fitness_sop * prec_sop) / (fitness_sop + prec_sop)
        if (fitness_sop + prec_sop) > 0
        else 0.0
    )
    composite_score = (
        0.35 * fitness_sop
        + 0.35 * prec_sop
        + 0.15 * fitness_full
        + 0.15 * simplicity
    )

    return {
        "model_name": model_name,
        "sop_fitness": round(fitness_sop, 4),
        "sop_precision": round(prec_sop, 4),
        "sop_f1_score": round(f1_sop, 4),
        "full_log_fitness": round(fitness_full, 4),
        "full_log_precision": round(prec_full, 4),
        "generalization": round(generalization, 4),
        "simplicity": round(simplicity, 4),
        "composite_sop_score": round(composite_score, 4),
        "num_places": len(net.places),
        "num_transitions": len(net.transitions),
        "num_arcs": len(net.arcs),
    }


def analyze_sop_compliance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menganalisis distribusi varian proses pada dataset dibandingkan dengan SOP Ideal:
    Mengklasifikasikan setiap varian ke dalam kategori kepatuhan SOP:
    1. 'SOP Ideal - Budget Owner & SPV Sama (5 Langkah)'
    2. 'SOP Ideal - Budget Owner & SPV Terpisah (6 Langkah)'
    3. 'SOP Ideal - Melibatkan Director / Pre-Approver'
    4. 'Deviasi SOP - Tanpa Approval Travel Administration (Langsung SPV)'
    5. 'Deviasi SOP - Mengalami Rejection / Rework Loop'
    6. 'Deviasi SOP - Kasus Tidak Selesai / Lainnya'
    """
    traces = df.groupby(CASE_ID_COL, sort=False)[ACTIVITY_COL].apply(tuple)
    variant_counts = traces.value_counts().reset_index()
    variant_counts.columns = ["trace_tuple", "case_count"]
    total_cases = len(traces)
    variant_counts["percentage"] = (variant_counts["case_count"] / total_cases) * 100.0
    variant_counts["variant_str"] = variant_counts["trace_tuple"].apply(
        lambda t: " -> ".join(t)
    )

    def classify_trace(t: Tuple[str, ...]) -> str:
        if t == SOP_COMPLIANT_VARIANTS[0]:
            return "SOP Ideal (Budget Owner == SPV)"
        if t == SOP_COMPLIANT_VARIANTS[1]:
            return "SOP Ideal (Budget Owner -> SPV)"
        if t in (SOP_COMPLIANT_VARIANTS[2], SOP_COMPLIANT_VARIANTS[3]):
            return "SOP Ideal (Dengan Pre-Approver/Director)"
        if any("REJECTED" in act for act in t):
            return "Deviasi: Mengalami Rejection / Loop"
        if (
            len(t) >= 4
            and t[0] == "Declaration SUBMITTED by EMPLOYEE"
            and "Declaration APPROVED by ADMINISTRATION" not in t
            and t[-1] == "Payment Handled"
        ):
            return "Deviasi: Melewati Travel Administration"
        if len(t) > 0 and t[-1] != "Payment Handled":
            return "Deviasi: Proses Belum Mencapai Payment Handled"
        return "Deviasi: Urutan Non-Standar Lainnya"

    variant_counts["sop_category"] = variant_counts["trace_tuple"].apply(classify_trace)
    variant_counts["is_sop_ideal"] = variant_counts["trace_tuple"].isin(
        set(SOP_COMPLIANT_VARIANTS)
    )
    return variant_counts


def compare_models_with_sop_ideal(
    df: pd.DataFrame,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any], str]:
    """
    Menjalankan Inductive Mining dan Heuristic Mining (baik konfigurasi Baseline
    maupun konfigurasi Upgraded/Tuned), membandingkan semuanya dengan SOP Ideal,
    menentukan model terbaik, dan menyimpan laporan hasil.
    """
    pm_df = prepare_pm4py_df(df)
    sop_df = build_sop_ideal_reference_df(pm_df)

    # 1. Konfigurasi Upgraded (Noise-Filtered / Tuned Threshold)
    inductive_res = discover_inductive_model(pm_df, noise_threshold=0.10)
    heuristic_res = discover_heuristic_model(
        pm_df, dependency_threshold=0.99, and_threshold=0.80
    )

    # 2. Konfigurasi Baseline (Default Parameter sebelum Upgrade)
    inductive_base = discover_inductive_model(pm_df, noise_threshold=0.0)
    heuristic_base = discover_heuristic_model(
        pm_df, dependency_threshold=0.50, and_threshold=0.65
    )

    eval_rows = [
        evaluate_petri_net(
            inductive_res["net"],
            inductive_res["initial_marking"],
            inductive_res["final_marking"],
            pm_df,
            sop_df,
            model_name="Inductive Mining (Upgraded nt=0.10)",
        ),
        evaluate_petri_net(
            heuristic_res["net"],
            heuristic_res["initial_marking"],
            heuristic_res["final_marking"],
            pm_df,
            sop_df,
            model_name="Heuristic Mining (Upgraded dt=0.99)",
        ),
        evaluate_petri_net(
            heuristic_base["net"],
            heuristic_base["initial_marking"],
            heuristic_base["final_marking"],
            pm_df,
            sop_df,
            model_name="Heuristic Mining (Baseline dt=0.50)",
        ),
        evaluate_petri_net(
            inductive_base["net"],
            inductive_base["initial_marking"],
            inductive_base["final_marking"],
            pm_df,
            sop_df,
            model_name="Inductive Mining (Baseline nt=0.00)",
        ),
    ]

    comparison_df = pd.DataFrame(eval_rows)
    comparison_df = comparison_df.sort_values(
        by="composite_sop_score", ascending=False
    ).reset_index(drop=True)

    best_model_name = str(comparison_df.loc[0, "model_name"])

    if save_outputs:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(
            REPORTS_DIR / "tahap1_perbandingan_model_discovery.csv", index=False
        )
        _plot_discovery_comparison(
            comparison_df, FIGURES_DIR / "tahap1_perbandingan_inductive_vs_heuristic.png"
        )

    return comparison_df, inductive_res, heuristic_res, best_model_name


def _plot_discovery_comparison(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Membuat grafik perbandingan metrik Inductive Mining vs Heuristic Mining (Baseline vs Upgraded)."""
    metrics = [
        "sop_fitness",
        "sop_precision",
        "sop_f1_score",
        "full_log_fitness",
        "full_log_precision",
        "generalization",
        "simplicity",
        "composite_sop_score",
    ]
    labels = [
        "SOP Fitness",
        "SOP Precision",
        "SOP F1-Score",
        "Full Log Fitness",
        "Full Log Precision",
        "Generalization",
        "Simplicity",
        "Composite Score",
    ]

    x = np.arange(len(metrics))
    models = comparison_df["model_name"].tolist()
    n_models = len(models)
    width = 0.8 / max(n_models, 1)

    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    for idx, model_name in enumerate(models):
        row = comparison_df[comparison_df["model_name"] == model_name].iloc[0]
        values = [float(row[m]) for m in metrics]
        offset = (idx - (n_models - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=model_name,
            color=colors[idx % len(colors)],
            edgecolor="black",
            alpha=0.9,
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Skor Metrik (0.0 - 1.0)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Tahap 1: Perbandingan Performa Process Discovery (Baseline vs Upgraded) terhadap SOP Ideal",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(fontsize=9.5, loc="upper right", ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_sop_compliance_distribution(
    variant_df: pd.DataFrame, output_path: Optional[Path] = None
) -> Path:
    """Membuat visualisasi proporsi kepatuhan SOP Ideal vs Deviasi pada dataset BPI 2020."""
    target_path = (
        output_path
        if output_path
        else FIGURES_DIR / "tahap1_distribusi_kepatuhan_sop.png"
    )
    cat_summary = (
        variant_df.groupby("sop_category", as_index=False)["case_count"]
        .sum()
        .sort_values(by="case_count", ascending=True)
    )
    total = cat_summary["case_count"].sum()
    cat_summary["pct"] = (cat_summary["case_count"] / total) * 100.0

    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = [
        "#2ca02c" if "SOP Ideal" in cat else "#d62728"
        for cat in cat_summary["sop_category"]
    ]
    bars = ax.barh(
        cat_summary["sop_category"],
        cat_summary["case_count"],
        color=colors,
        edgecolor="black",
        alpha=0.88,
    )

    for bar, pct in zip(bars, cat_summary["pct"]):
        w = bar.get_width()
        ax.annotate(
            f" {int(w):,} cases ({pct:.1f}%)",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_xlim(0, cat_summary["case_count"].max() * 1.25)
    ax.set_xlabel("Jumlah Case (Deklarasi Perjalanan Dinas)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Distribusi Case Berdasarkan Kepatuhan terhadap SOP Ideal (BPI 2020)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(target_path, dpi=180)
    plt.close(fig)
    return target_path


def plot_petri_net_comparison_diagram(
    inductive_res: Dict[str, Any],
    heuristic_res: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> Path:
    """
    Membuat visualisasi graf struktur Petri Net hasil Inductive Mining dan Heuristic Mining
    menggunakan NetworkX & Matplotlib (bebas ketergantungan Graphviz binary eksternal).
    """
    import networkx as nx

    target_path = (
        output_path
        if output_path
        else FIGURES_DIR / "tahap1_struktur_petri_net_discovery.png"
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    models = [
        ("Inductive Mining (Petri Net)", inductive_res["net"], axes[0], "#1f77b4"),
        ("Heuristic Mining (Petri Net)", heuristic_res["net"], axes[1], "#ff7f0e"),
    ]

    for title, net, ax, trans_color in models:
        G = nx.DiGraph()
        place_nodes = []
        vis_trans_nodes = []
        tau_trans_nodes = []
        labels = {}

        for p in net.places:
            pid = f"P_{p.name}"
            G.add_node(pid)
            place_nodes.append(pid)
            labels[pid] = ""

        for t in net.transitions:
            tid = f"T_{t.name}"
            G.add_node(tid)
            if t.label is not None:
                vis_trans_nodes.append(tid)
                short_lbl = (
                    t.label.replace("Declaration ", "")
                    .replace(" by ", "\nby ")
                )
                labels[tid] = short_lbl
            else:
                tau_trans_nodes.append(tid)
                labels[tid] = "τ"

        for arc in net.arcs:
            src_prefix = "P_" if arc.source in net.places else "T_"
            tgt_prefix = "P_" if arc.target in net.places else "T_"
            G.add_edge(f"{src_prefix}{arc.source.name}", f"{tgt_prefix}{arc.target.name}")

        pos = nx.kamada_kawai_layout(G)
        nx.draw_networkx_nodes(
            G, pos, nodelist=place_nodes, node_color="#d9d9d9", node_shape="o",
            node_size=220, edgecolors="black", ax=ax, label="Place"
        )
        nx.draw_networkx_nodes(
            G, pos, nodelist=tau_trans_nodes, node_color="#555555", node_shape="s",
            node_size=180, edgecolors="black", ax=ax, label="Silent Transition (τ)"
        )
        nx.draw_networkx_nodes(
            G, pos, nodelist=vis_trans_nodes, node_color=trans_color, node_shape="s",
            node_size=650, edgecolors="black", alpha=0.9, ax=ax, label="Activity Transition"
        )
        nx.draw_networkx_edges(
            G, pos, ax=ax, edge_color="#666666", arrows=True, arrowsize=11, alpha=0.65
        )
        nx.draw_networkx_labels(
            G, pos, labels=labels, font_size=6.5, font_weight="bold", ax=ax
        )
        ax.set_title(
            f"{title}\n({len(net.places)} Places, {len(net.transitions)} Transitions, {len(net.arcs)} Arcs)",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.axis("off")

    plt.suptitle(
        "Tahap 1: Visualisasi Struktur Petri Net — Inductive Mining vs Heuristic Mining",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    plt.savefig(target_path, dpi=180)
    plt.close(fig)
    return target_path


def run_full_process_discovery(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Menjalankan keseluruhan alur Tahap 1 (Process Discovery) dari awal hingga akhir:
    - Analisis kepatuhan SOP Ideal
    - Inductive Mining & Heuristic Mining
    - Perbandingan metrik & pemilihan model terbaik
    - Penyimpanan tabel laporan dan grafik ke direktori `outputs/`
    """
    variant_df = analyze_sop_compliance(df)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    variant_df.drop(columns=["trace_tuple"]).to_csv(
        REPORTS_DIR / "tahap1_analisis_varian_sop.csv", index=False
    )
    plot_sop_compliance_distribution(variant_df)

    comparison_df, inductive_res, heuristic_res, best_model_name = (
        compare_models_with_sop_ideal(df, save_outputs=True)
    )
    plot_petri_net_comparison_diagram(inductive_res, heuristic_res)

    return {
        "comparison_df": comparison_df,
        "variant_df": variant_df,
        "inductive_model": inductive_res,
        "heuristic_model": heuristic_res,
        "best_model_name": best_model_name,
    }
