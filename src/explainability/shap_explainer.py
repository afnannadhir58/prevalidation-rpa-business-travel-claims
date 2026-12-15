"""
Modul SHAP Explainable AI (`shap.TreeExplainer`) untuk Model XGBoost Classifier (Tahap 4A).

Fungsi Utama:
1. Menghitung Local SHAP Values untuk setiap satu dokumen deklarasi yang ditolak / berisiko
   error pada gerbang RPA Pre-Validation.
2. Menerjemahkan nama fitur teknis hasil One-Hot Encoding dan Bridge Tahap 1-2 menjadi
   deskripsi bisnis berbahasa Indonesia yang mudah dipahami oleh user dan LLM.
3. Menghasilkan grafik Local SHAP Explanation (untuk ditampilkan di Frontend & Paper)
   serta Global SHAP Summary Plot (untuk analisis interpretabilitas global di Paper).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import FIGURES_DIR


def translate_feature_to_human_label(raw_feature_name: str, raw_val: Any = None) -> Tuple[str, str]:
    """
    Mengubah nama fitur teknis dari ColumnTransformer (`cat_ohe__...`, `num_scale__...`)
    menjadi (nama_ringkas_id, penjelasan_konteks_id).
    """
    clean = (
        raw_feature_name.replace("cat_ohe__", "")
        .replace("num_scale__", "")
    )

    # Pemetaan fitur pengetahuan Process Mining (Tahap 1 & Tahap 2)
    pm_map = {
        "pm_discovery_sop_aligned": (
            "Kesesuaian Awalan SOP Ideal (Tahap 1)",
            "Menunjukkan apakah urutan langkah awal deklarasi sesuai SOP Ideal (1=Patuh, 0=Menyimpang/Bypass).",
        ),
        "pm_discovery_transition_support": (
            "Dukungan Jalur pada Process Discovery (Tahap 1)",
            "Frekuensi dukungan transisi aktivitas pada model proses normal (nilai sangat kecil menandakan jalur anomali/jarang).",
        ),
        "pm_station_rejection_rate": (
            "Tingkat Penolakan di Stasiun Saat Ini (Tahap 1 & 2)",
            "Persentase historis dokumen ditolak pada stasiun/role yang sedang memeriksa deklarasi ini.",
        ),
        "pm_next_station_error_prob": (
            "Risiko Penolakan di Stasiun Berikutnya (Tahap 1 & 2)",
            "Probabilitas historis terjadinya rejection pada tahapan persetujuan tepat setelah aktivitas saat ini.",
        ),
        "pm_bottleneck_severity_score": (
            "Skor Keparahan Bottleneck Stasiun (Tahap 2)",
            "Skor tingkat kemacetan (0–100) dari Peringkat Tahap Bottleneck Performance DFG pada transisi yang dilalui.",
        ),
        "pm_is_in_bottleneck_station": (
            "Masuk Zona Stasiun Top Bottleneck (Tahap 2)",
            "Menandakan apakah deklarasi telah memasuki salah satu transisi bottleneck/penolakan terparah.",
        ),
        "pm_wait_ratio_vs_dfg_mean": (
            "Rasio Waktu Tunggu vs Rata-Rata DFG (Tahap 2)",
            "Perbandingan durasi tunggu aktual dokumen ini terhadap rata-rata Performance DFG pada transisi yang sama.",
        ),
        "pm_station_error_risk_index": (
            "Indeks Risiko Error Stasiun Gabungan (Tahap 1 + 2)",
            "Skor komposit (0–100) yang menggabungkan skor bottleneck, tingkat penolakan stasiun, dan deviasi SOP.",
        ),
        "amount": (
            "Nominal Klaim Deklarasi (Amount EUR)",
            "Besaran dana perjalanan dinas yang diajukan oleh pegawai.",
        ),
        "log_amount": (
            "Skala Logaritmik Nominal Klaim (Amount)",
            "Representasi skala besaran biaya klaim perjalanan dinas.",
        ),
        "wait_1_to_2_hours": (
            "Waktu Tunggu Event 1 -> Event 2 (Jam)",
            "Lama antrean tunggu antara pengajuan awal dan pemeriksaan tahap kedua.",
        ),
        "wait_2_to_3_hours": (
            "Waktu Tunggu Event 2 -> Event 3 (Jam)",
            "Lama antrean tunggu antara pemeriksaan tahap kedua dan tahap ketiga.",
        ),
        "prefix_elapsed_hours": (
            "Total Durasi Berjalan di Prefix (Jam)",
            "Akumulasi waktu yang sudah terpakai sejak deklarasi pertama kali diajukan.",
        ),
        "log_wait_1_to_2": (
            "Durasi Tunggu Tahap 1->2 (Skala Log)",
            "Lama jeda waktu antara pengajuan awal dan tahapan verifikasi pertama.",
        ),
        "log_wait_2_to_3": (
            "Durasi Tunggu Tahap 2->3 (Skala Log)",
            "Lama jeda waktu antara verifikasi kedua dan ketiga.",
        ),
        "log_prefix_elapsed": (
            "Total Durasi Berjalan Prefix (Skala Log)",
            "Akumulasi waktu proses sejak pengajuan awal.",
        ),
        "max_step_wait_hours": (
            "Waktu Tunggu Maksimum antar Langkah (Jam)",
            "Durasi antrean terpanjang di antara langkah-langkah yang telah dilalui.",
        ),
        "wait_acceleration": (
            "Percepatan/Perlambatan Waktu Tunggu",
            "Selisih waktu tunggu langkah 2->3 dibanding langkah 1->2 (positif berarti antrean makin lambat).",
        ),
        "remaining_min_steps": (
            "Estimasi Sisa Langkah SOP Menuju Pembayaran",
            "Jumlah tahapan persetujuan minimum yang masih harus dilalui hingga Payment Handled.",
        ),
        "hours_to_next_batch1": (
            "Sisa Jam ke Jadwal Batch Pembayaran 1 (Senin/Kamis)",
            "Jarak waktu menuju siklus pencairan dana sistem terdekat (Senin/Kamis pukul 16:00).",
        ),
        "hours_to_next_batch2": (
            "Sisa Jam ke Jadwal Batch Pembayaran 2",
            "Jarak waktu menuju siklus batch pembayaran kedua berikutnya.",
        ),
        "projected_total_hours": (
            "Proyeksi Total Durasi Penyelesaian (Jam)",
            "Estimasi total durasi proses berdasarkan durasi berjalan + sisa langkah + jadwal batch pembayaran.",
        ),
        "log_projected_total_hours": (
            "Proyeksi Total Durasi Penyelesaian (Skala Log)",
            "Estimasi skala total waktu penyelesaian hingga pencairan dana.",
        ),
        "submit_hour": (
            "Jam Pengajuan Awal (Submit Hour)",
            "Waktu jam saat pegawai mengirimkan dokumen deklarasi.",
        ),
        "last_event_hour": (
            "Jam Kejadian Terakhir",
            "Waktu jam saat aktivitas terakhir di prefix selesai diproses.",
        ),
        "submit_dayofweek": (
            "Hari Pengajuan Awal",
            "Hari kerja saat dokumen pertama kali diajukan (0=Senin s/d 6=Minggu).",
        ),
        "last_event_dayofweek": (
            "Hari Aktivitas Terakhir",
            "Hari kerja saat aktivitas terakhir di prefix terjadi.",
        ),
        "submit_month": (
            "Bulan Pengajuan",
            "Bulan kalender saat pengajuan deklarasi dilakukan.",
        ),
        "is_fri_wknd_submit": (
            "Pengajuan pada Hari Jumat / Akhir Pekan",
            "Pengajuan menjelang akhir pekan berisiko tertahan lebih lama sebelum diperiksa.",
        ),
        "is_fri_wknd_last": (
            "Aktivitas Terakhir pada Jumat / Akhir Pekan",
            "Aktivitas di akhir pekan cenderung menunggu jadwal batch Senin sore.",
        ),
        "prefix_length": (
            "Jumlah Tahapan Berjalan (Panjang Prefix)",
            "Apakah evaluasi dilakukan pada event ke-1, ke-2, atau ke-3.",
        ),
        "hist_sub_count_7d": (
            "Volume Pengajuan 7 Hari Terakhir (Historis Kausal)",
            "Jumlah deklarasi masuk dalam 7 hari sebelum waktu pengajuan; mencerminkan kepadatan beban kerja jangka pendek.",
        ),
        "hist_sub_count_30d": (
            "Volume Pengajuan 30 Hari Terakhir (Historis Kausal)",
            "Jumlah deklarasi masuk dalam 30 hari sebelum waktu pengajuan; mencerminkan intensitas aktivitas bulanan.",
        ),
        "hist_active_wip_count": (
            "Jumlah Kasus Aktif / WIP Saat Pengajuan (Historis Kausal)",
            "Jumlah deklarasi yang sedang berjalan dan belum selesai pada saat pengajuan baru masuk.",
        ),
        "hist_amount_ratio_30d": (
            "Rasio Nominal Klaim vs Median 30 Hari Terakhir",
            "Perbandingan nominal klaim terhadap median nominal historis 30 hari sebelumnya (strictly causal).",
        ),
        "hist_past_dev_rate_30d": (
            "Tingkat Deviasi SOP Historis 30 Hari Terakhir",
            "Proporsi kasus selesai dalam 30 hari terakhir (ts_end < ts_start) yang mengalami deviasi SOP.",
        ),
        "hist_past_dev_rate_90d": (
            "Tingkat Deviasi SOP Historis 90 Hari Terakhir",
            "Proporsi kasus selesai dalam 90 hari terakhir (ts_end < ts_start) yang mengalami deviasi SOP.",
        ),
    }

    if clean in pm_map:
        return pm_map[clean]

    # Pemetaan fitur kategorikal One-Hot Encoding
    prefixes = [
        ("transition_1_2_", "Transisi Awal (Event 1 -> 2)"),
        ("transition_2_3_", "Transisi Lanjutan (Event 2 -> 3)"),
        ("role_pair_1_2_", "Perpindahan Stasiun/Role (1 -> 2)"),
        ("role_pair_2_3_", "Perpindahan Stasiun/Role (2 -> 3)"),
        ("activity_1_", "Aktivitas ke-1"),
        ("activity_2_", "Aktivitas ke-2"),
        ("activity_3_", "Aktivitas ke-3"),
        ("role_1_", "Stasiun/Role ke-1"),
        ("role_2_", "Stasiun/Role ke-2"),
        ("role_3_", "Stasiun/Role ke-3"),
        ("resource_1_", "Pelaksana/Resource ke-1"),
        ("resource_2_", "Pelaksana/Resource ke-2"),
        ("resource_3_", "Pelaksana/Resource ke-3"),
        ("submit_dow_cat_", "Kategori Hari Pengajuan"),
        ("last_dow_cat_", "Kategori Hari Event Terakhir"),
        ("submit_month_cat_", "Kategori Bulan Pengajuan"),
    ]
    for pref, label_prefix in prefixes:
        if clean.startswith(pref):
            val_part = clean[len(pref):].replace("Declaration ", "")
            return (
                f"{label_prefix}: {val_part}",
                f"Indikator One-Hot Encoding apakah {label_prefix.lower()} bernilai '{val_part}'.",
            )

    return clean, f"Fitur '{clean}' pada model XGBoost."


class SHAPXGBoostExplainer:
    """
    Wrapper `shap.TreeExplainer` untuk model XGBoost Classifier (Biner Station Error Detector
    maupun Multiclass Pathway/Risk) dengan pemetaan fitur ke bahasa manusia.
    """

    def __init__(self, model, preprocessor, feature_cols: List[str]):
        self.model = model
        self.preprocessor = preprocessor
        self.feature_cols = feature_cols
        self.encoded_feature_names = list(preprocessor.get_feature_names_out())
        self.explainer = shap.TreeExplainer(model)

    def explain_single_instance(
        self,
        single_row_df: pd.DataFrame,
        target_class_idx: Optional[int] = None,
        top_k: int = 6,
    ) -> Dict[str, Any]:
        """
        Menghitung Local SHAP Values untuk 1 baris dokumen (Prefix 2 atau 3 Event).
        Mengembalikan:
        - `base_value`: nilai baseline prediksi (log-odds)
        - `shap_sum`: total kontribusi SHAP
        - `top_risk_drivers`: Top fitur pendorong ERROR/PENOLAKAN (SHAP > 0)
        - `top_protective_drivers`: Top fitur penahan/pelolos dokumen (SHAP < 0)
        - `all_contributions_df`: tabel lengkap kontribusi SHAP terurut berdasarkan |SHAP|
        """
        X_sub = single_row_df[self.feature_cols].iloc[[0]]
        X_enc = self.preprocessor.transform(X_sub)
        raw_shap = self.explainer.shap_values(X_enc)
        expected_val = self.explainer.expected_value

        # Normalisasi bentuk array SHAP untuk Biner maupun Multiclass (SHAP v0.45+)
        if isinstance(raw_shap, list):
            cls_i = target_class_idx if target_class_idx is not None else (len(raw_shap) - 1)
            shap_vec = np.asarray(raw_shap[cls_i]).reshape(-1)
            base_val = float(expected_val[cls_i]) if isinstance(expected_val, (list, np.ndarray)) else float(expected_val)
        elif raw_shap.ndim == 3:
            cls_i = target_class_idx if target_class_idx is not None else (raw_shap.shape[2] - 1)
            shap_vec = np.asarray(raw_shap[0, :, cls_i]).reshape(-1)
            base_val = float(expected_val[cls_i]) if isinstance(expected_val, (list, np.ndarray)) else float(expected_val)
        else:
            shap_vec = np.asarray(raw_shap[0]).reshape(-1)
            base_val = float(expected_val[0]) if isinstance(expected_val, (list, np.ndarray)) else float(expected_val)

        # Ekstrak nilai asli fitur sebelum scaling/encoding agar mudah dibaca user
        raw_dict = X_sub.iloc[0].to_dict()
        records = []
        for idx, (fname, sval) in enumerate(zip(self.encoded_feature_names, shap_vec)):
            human_lbl, desc = translate_feature_to_human_label(fname)
            enc_val = float(X_enc[0, idx]) if not pd.isna(X_enc[0, idx]) else np.nan

            # Ambil nilai aktual yang mudah dipahami
            clean_key = fname.replace("num_scale__", "").replace("cat_ohe__", "")
            if clean_key in raw_dict:
                actual_val = raw_dict[clean_key]
                if isinstance(actual_val, (float, np.floating)):
                    actual_display = "Tidak Diketahui (NaN)" if pd.isna(actual_val) else f"{float(actual_val):.2f}"
                else:
                    actual_display = str(actual_val)
            else:
                # Fitur One-Hot Encoding: 1.0 berarti 'Aktif / Ya', 0.0 berarti 'Tidak Aktif'
                actual_display = "Aktif (Ya)" if (not pd.isna(enc_val) and enc_val >= 0.5) else "Tidak Aktif (Tidak)"

            records.append(
                {
                    "feature_raw": fname,
                    "fitur_bahasa_manusia": human_lbl,
                    "nilai_pada_dokumen": actual_display,
                    "shap_value": round(float(sval), 4),
                    "abs_shap": abs(float(sval)),
                    "arah_dampak": (
                        "Berkontribusi meningkatkan skor prediksi deviasi SOP (+)"
                        if float(sval) > 0
                        else "Berkontribusi menurunkan skor prediksi deviasi SOP (-)"
                    ),
                    "deskripsi": desc,
                }
            )

        contrib_df = (
            pd.DataFrame(records)
            .sort_values(by="abs_shap", ascending=False)
            .reset_index(drop=True)
        )

        # Filter driver signifikan (tidak menampilkan fitur 0.0)
        risk_drivers = (
            contrib_df[contrib_df["shap_value"] > 0.005]
            .sort_values(by="shap_value", ascending=False)
            .head(top_k)
            .to_dict(orient="records")
        )
        protective_drivers = (
            contrib_df[contrib_df["shap_value"] < -0.005]
            .sort_values(by="shap_value", ascending=True)
            .head(min(top_k, 4))
            .to_dict(orient="records")
        )

        return {
            "base_value": round(base_val, 4),
            "shap_sum": round(float(shap_vec.sum()), 4),
            "top_risk_drivers": risk_drivers,
            "top_protective_drivers": protective_drivers,
            "all_contributions_df": contrib_df,
        }

    def create_local_shap_figure(
        self,
        explanation_dict: Dict[str, Any],
        case_label: str = "Dokumen Pengajuan",
        top_n: int = 10,
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Membuat grafik horizontal Local SHAP Explanation (merah = pemicu error/penolakan,
        hijau = faktor pelolos/aman) yang mudah dipahami user maupun ditampilkan di paper.
        """
        df_plot = (
            explanation_dict["all_contributions_df"]
            .head(top_n)
            .iloc[::-1]
            .copy()
        )

        fig, ax = plt.subplots(figsize=(10.5, 5.2))
        colors = ["#d62728" if v > 0 else "#2ca02c" for v in df_plot["shap_value"]]

        y_labels = [
            f"{row.fitur_bahasa_manusia}\n[Nilai: {row.nilai_pada_dokumen}]"
            for row in df_plot.itertuples(index=False)
        ]
        bars = ax.barh(y_labels, df_plot["shap_value"], color=colors, edgecolor="black", alpha=0.88)

        max_abs = max(df_plot["abs_shap"].max(), 0.1)
        ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)
        ax.axvline(0.0, color="black", linewidth=1.1)

        for bar, val in zip(bars, df_plot["shap_value"]):
            offset_x = 4 if val >= 0 else -4
            ha = "left" if val >= 0 else "right"
            ax.annotate(
                f"{val:+.3f}",
                xy=(val, bar.get_y() + bar.get_height() / 2),
                xytext=(offset_x, 0),
                textcoords="offset points",
                va="center",
                ha=ha,
                fontsize=8.5,
                fontweight="bold",
                color="#8b0000" if val > 0 else "#145a32",
            )

        ax.set_xlabel(
            "Nilai SHAP (Kontribusi Log-Odds terhadap Prediksi Deviasi Model: Merah = Meningkatkan, Hijau = Menurunkan)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_title(
            f"Penjelasan Lokal SHAP — Kontribusi Fitur terhadap Prediksi Deviasi SOP pada {case_label}",
            fontsize=11.3,
            fontweight="bold",
            pad=10,
        )
        ax.tick_params(axis="y", labelsize=8.2)
        ax.grid(axis="x", linestyle="--", alpha=0.45)
        plt.tight_layout()

        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=180)
        return fig

    def generate_global_shap_summary_plot(
        self,
        X_sample_df: pd.DataFrame,
        max_display: int = 15,
        output_path: Optional[Path] = None,
    ) -> Path:
        """
        Membuat dan menyimpan Global SHAP Feature Importance Plot (Mean |SHAP Value|)
        pada sampel Testing Set untuk dimasukkan ke Bab Hasil & Pembahasan Paper dan Dashboard.
        """
        target_path = (
            output_path if output_path else FIGURES_DIR / "tahap4_shap_global_summary.png"
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)

        X_sub = X_sample_df[self.feature_cols].head(500)
        X_enc = self.preprocessor.transform(X_sub)
        raw_shap = self.explainer.shap_values(X_enc)

        if isinstance(raw_shap, list):
            mean_abs = np.mean([np.abs(s).mean(axis=0) for s in raw_shap], axis=0)
        elif raw_shap.ndim == 3:
            mean_abs = np.abs(raw_shap).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(raw_shap).mean(axis=0)

        human_names = [translate_feature_to_human_label(f)[0] for f in self.encoded_feature_names]
        global_df = (
            pd.DataFrame({"fitur": human_names, "mean_abs_shap": mean_abs})
            .sort_values(by="mean_abs_shap", ascending=False)
            .head(max_display)
            .iloc[::-1]
        )

        fig, ax = plt.subplots(figsize=(11.5, 6.2))
        bars = ax.barh(
            global_df["fitur"],
            global_df["mean_abs_shap"],
            color="#1f77b4",
            edgecolor="black",
            alpha=0.9,
        )
        for bar in bars:
            w = bar.get_width()
            ax.annotate(
                f" {w:.4f}",
                xy=(w, bar.get_y() + bar.get_height() / 2),
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold",
            )
        ax.set_xlim(0, global_df["mean_abs_shap"].max() * 1.22)
        ax.set_xlabel("Rata-Rata Dampak Global (Mean |SHAP Value|)", fontsize=10.5, fontweight="bold")
        ax.set_title(
            "Tahap 4: Global SHAP Summary — 15 Fitur Paling Mempengaruhi Keputusan RPA Pre-Validation",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        ax.grid(axis="x", linestyle="--", alpha=0.45)
        plt.tight_layout()
        fig.savefig(target_path, dpi=180)
        plt.close(fig)
        return target_path
