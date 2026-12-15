"""
Modul LLM Reasoning Engine (Tahap 4B — SHAP-Grounded Prompting).

Menerima output matematis lokal dari `SHAPXGBoostExplainer` + konteks stasiun bottleneck
Tahap 1 & Tahap 2 + aturan SOP Ideal, lalu menerjemahkannya menjadi penjelasan bahasa
manusia (Bahasa Indonesia) dan langkah perbaikan konkret (actionable checklist) bagi user.

Mendukung 3 Mode Eksekusi:
1. `gemini`         : Google Gemini API (`google-genai`, model `gemini-2.5-flash` / `gemini-2.0-flash`)
2. `openai_compat`  : OpenAI API atau Local LLM (Ollama / LM Studio di `http://localhost:11434/v1`)
3. `offline_smart`  : SHAP-Grounded Rule & Narrative Synthesizer (100% jalan lokal tanpa API Key,
                      tetap terikat secara presisi pada Top-K SHAP Values kasus yang ditolak!)
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import requests


SOP_IDEAL_TEXT = (
    "Urutan SOP Ideal Deklarasi Perjalanan Dinas:\n"
    "1. Submission oleh Pegawai (Declaration SUBMITTED by EMPLOYEE)\n"
    "2. Verifikasi & Persetujuan Travel Administration (Declaration APPROVED by ADMINISTRATION)\n"
    "3. Persetujuan Budget Owner (Declaration APPROVED by BUDGET OWNER — dilewati jika Budget Owner == Supervisor)\n"
    "4. Persetujuan Akhir Supervisor (Declaration FINAL_APPROVED by SUPERVISOR)\n"
    "5. Persetujuan Director/Pre-Approver pada kasus tertentu (Declaration APPROVED by PRE_APPROVER)\n"
    "6. Pencairan Pembayaran oleh Sistem (Request Payment -> Payment Handled; batch setiap Senin & Kamis pukul 15:00-16:00)."
)


def build_shap_grounded_prompt(
    case_input: Dict[str, Any],
    prediction_summary: Dict[str, Any],
    shap_explanation: Dict[str, Any],
) -> str:
    """
    Menyusun prompt terstruktur berbasis SHAP (SHAP-Grounded Prompting) agar LLM
    tidak berhalusinasi dan seluruh alasannya terikat pada fitur pemicu error XGBoost.
    """
    top_risks = shap_explanation.get("top_risk_drivers", [])[:5]
    top_prot = shap_explanation.get("top_protective_drivers", [])[:3]

    payload_json = {
        "dokumen_pengajuan": {
            "case_id": case_input.get("case_id", "NEW_SUBMISSION"),
            "stasiun_terakhir": prediction_summary.get("current_station", "-"),
            "aktivitas_prefix": [
                case_input.get("activity_1", "-"),
                case_input.get("activity_2", "-"),
                case_input.get("activity_3", "-"),
            ],
            "nominal_klaim_eur": case_input.get("amount_display", "-"),
            "waktu_tunggu_prefix_jam": round(float(case_input.get("prefix_elapsed_hours", 0.0)), 2),
        },
        "hasil_deteksi_xgboost_dan_process_mining": {
            "keputusan_rpa": prediction_summary.get("rpa_decision", "-"),
            "probabilitas_error_pct": round(float(prediction_summary.get("error_probability", 0.0)) * 100.0, 2),
            "prediksi_jalur_proses": prediction_summary.get("predicted_pathway_label", "-"),
            "prediksi_risiko_durasi": prediction_summary.get("predicted_risk_label", "-"),
            "skor_bottleneck_stasiun_tahap2": prediction_summary.get("pm_bottleneck_severity_score", 0.0),
            "tingkat_penolakan_stasiun_pct": round(float(prediction_summary.get("pm_station_rejection_rate", 0.0)) * 100.0, 2),
            "indeks_risiko_stasiun_tahap1_2": prediction_summary.get("pm_station_error_risk_index", 0.0),
        },
        "bukti_shap_pemicu_penolakan_teratas": [
            {
                "fitur": r["fitur_bahasa_manusia"],
                "nilai_dokumen": r["nilai_pada_dokumen"],
                "kontribusi_shap": r["shap_value"],
            }
            for r in top_risks
        ],
        "bukti_shap_faktor_pendukung_aman": [
            {
                "fitur": p["fitur_bahasa_manusia"],
                "nilai_dokumen": p["nilai_pada_dokumen"],
                "kontribusi_shap": p["shap_value"],
            }
            for p in top_prot
        ],
    }

    prompt = (
        "Anda adalah Asisten Pra-Validasi RPA (Robotic Process Automation) yang objektif, jelas, dan akurat "
        "untuk sistem Deklarasi Perjalanan Dinas (BPI Challenge 2020).\n\n"
        f"{SOP_IDEAL_TEXT}\n\n"
        "BATASAN KONSEPTUAL PENTING (WAJIB DIPATUHI):\n"
        "- Target model `sop_deviation` mengklasifikasikan potensi deviasi terhadap varian SOP ideal, "
        "BUKAN secara langsung memprediksi apakah admin akan menolak pengajuan.\n"
        "- JANGAN pernah menyampaikan bahwa suatu atribut 'menyebabkan penolakan'. "
        "Sampaikan secara tepat bahwa atribut tersebut 'berkontribusi terhadap prediksi potensi deviasi SOP oleh model'.\n"
        "- Keputusan akhir persetujuan atau penolakan TETAP berada pada proses approval admin/pejabat yang berwenang.\n\n"
        "Berikut adalah hasil pemeriksaan RPA dan kontribusi fitur lokal SHAP untuk satu pengajuan:\n"
        f"```json\n{json.dumps(payload_json, indent=2, ensure_ascii=False)}\n```\n\n"
        "TUGAS ANDA:\n"
        "Berikan penjelasan dalam Bahasa Indonesia yang ringkas, sopan, dan 100% berlandaskan data JSON/SHAP di atas. Susun dalam 3 bagian:\n"
        "1. **Ringkasan Status Pra-Validasi RPA**: Jelaskan apakah pengajuan terindikasi potensi deviasi SOP (diarahkan untuk pemeriksaan admin) atau tidak terindikasi deviasi (dilanjutkan ke approval admin), beserta skor probabilitas dan ambang batasnya.\n"
        "2. **Kontribusi Fitur terhadap Prediksi Model (SHAP)**: Jelaskan 2–4 atribut teratas yang berkontribusi meningkatkan atau menurunkan skor prediksi deviasi model secara non-kausal.\n"
        "3. **Saran Tindak Lanjut**: Berikan langkah pengecekan konkret bagi pemohon/admin, sambil menegaskan bahwa keputusan akhir tetap berada pada proses approval yang berwenang."
    )
    return prompt


def _build_action_from_shap_driver(driver: Dict[str, Any], case_input: Dict[str, Any]) -> Tuple[str, str]:
    """
    Menghasilkan pasangan (alasan_user_friendly, aksi_perbaikan_konkret) secara dinamis
    berdasarkan fitur spesifik yang muncul di Top SHAP Drivers dokumen tersebut.
    """
    fname = driver["feature_raw"].lower()
    val = driver["nilai_pada_dokumen"]
    sval = driver["shap_value"]

    if "rejected" in fname and "missing" in fname:
        return (
            f"Dokumen terdeteksi memasuki stasiun **REJECTED by MISSING** (SHAP `+{sval:.3f}`), yang merupakan **Peringkat #1 Bottleneck** dengan tingkat error historis 100% dan rata-rata keterlambatan 11,03 hari.",
            "Lengkapi seluruh dokumen lampiran wajib (bukti kuitansi asli, surat tugas, dan nomor anggaran/BudgetNumber) yang masih kosong sebelum mengajukan ulang.",
        )
    if "rejected" in fname and "administration" in fname:
        return (
            f"Terdeteksi pola penolakan pada stasiun **Travel Administration** (SHAP `+{sval:.3f}`), yang merupakan hotspot penolakan terbesar (936 kejadian; 10,43% rate penolakan).",
            "Periksa ulang kesesuaian rincian biaya perjalanan, kategori deklarasi, dan bukti transaksi sesuai panduan Travel Administration agar tidak memicu pengajuan ulang berulang.",
        )
    if "rejected" in fname and ("supervisor" in fname or "budget owner" in fname or "pre_approver" in fname):
        return (
            f"Terdeteksi risiko penolakan pada tahap persetujuan pejabat berwenang (**{driver['fitur_bahasa_manusia']}**, SHAP `+{sval:.3f}`).",
            "Tambahkan justifikasi tujuan perjalanan dinas dan pastikan otorisasi kode anggaran sudah disetujui atasan terkait sebelum submit ulang.",
        )
    if "rejected" in fname and "employee" in fname:
        return (
            f"Dokumen berada dalam siklus pengembalian/revisi pegawai (**REJECTED by EMPLOYEE**, SHAP `+{sval:.3f}`), yang secara historis menunda proses rata-rata 5,23 hari per siklus.",
            "Segera selesaikan revisi dokumen sesuai catatan penolakan sebelumnya agar kasus tidak menggantung tanpa pencairan dana.",
        )
    if "pm_discovery_sop_aligned" in fname or "bypass" in fname or ("activity_2_" in fname and "supervisor" in fname):
        return (
            f"Urutan alur pengajuan **menyimpang dari SOP Ideal** (nilai: `{val}`, SHAP `+{sval:.3f}`), karena tidak melalui gerbang verifikasi **Travel Administration** terlebih dahulu.",
            "Arahkan rute pengajuan kembali ke jalur baku SOP Ideal: `Submission -> Travel Administration -> Budget Owner/Supervisor -> Payment`.",
        )
    if "pm_bottleneck_severity_score" in fname or "pm_is_in_bottleneck_station" in fname or "pm_station_error_risk_index" in fname:
        return (
            f"Dokumen telah memasuki **zona stasiun Bottleneck / Risiko Tinggi** berdasarkan pemetaan Tahap 1 & Tahap 2 (`{driver['fitur_bahasa_manusia']} = {val}`, SHAP `+{sval:.3f}`).",
            "Lakukan verifikasi pra-kirim ekstra ketat dan pantau status antrean secara proaktif agar dokumen tidak tertahan melebihi SLA 12 hari.",
        )
    if "wait" in fname or "elapsed" in fname or "projected_total_hours" in fname or "batch" in fname:
        return (
            f"Durasi antrean dan proyeksi waktu penyelesaian sudah tinggi (**{driver['fitur_bahasa_manusia']} = {val}**, SHAP `+{sval:.3f}`), berisiko meleset dari jadwal batch pembayaran terdekat.",
            "Ajukan revisi sebelum hari Senin atau Kamis pukul 14:00 agar dokumen dapat masuk ke siklus batch pencairan dana pukul 15:00–16:00 dan tidak tertahan melewati akhir pekan.",
        )
    if "hist_past_dev_rate" in fname:
        return (
            f"Atribut **{driver['fitur_bahasa_manusia']}** (nilai: `{val}`) berkontribusi terhadap kenaikan skor prediksi deviasi SOP model sebesar **SHAP `+{sval:.3f}`**, mencerminkan tren deviasi historis pada periode sebelumnya.",
            "Lakukan verifikasi awal bersama admin terhadap kesesuaian urutan persetujuan dengan varian SOP ideal.",
        )
    if "hist_active_wip_count" in fname or "hist_sub_count" in fname:
        return (
            f"Atribut **{driver['fitur_bahasa_manusia']}** (nilai: `{val}`) berkontribusi terhadap kenaikan skor prediksi deviasi model sebesar **SHAP `+{sval:.3f}`** pada kondisi beban antrean saat pengajuan.",
            "Pastikan seluruh dokumen pendukung lengkap sejak awal agar proses pemeriksaan admin berjalan lancar di tengah antrean aktif.",
        )
    if "hist_amount_ratio_30d" in fname or "amount" in fname:
        return (
            f"Atribut **{driver['fitur_bahasa_manusia']}** (nilai: `{val}`) berkontribusi terhadap kenaikan skor prediksi deviasi SOP model sebesar **SHAP `+{sval:.3f}`**.",
            "Sertakan rincian biaya dan bukti pembayaran yang lengkap untuk memudahkan pemeriksaan admin pada tahap verifikasi.",
        )
    if "submit_hour" in fname or "submit_dow" in fname or "submit_month" in fname or "fri_wknd" in fname or "batch" in fname:
        return (
            f"Atribut waktu pengajuan **{driver['fitur_bahasa_manusia']}** (nilai: `{val}`) berkontribusi terhadap skor prediksi deviasi SOP model sebesar **SHAP `+{sval:.3f}`**.",
            "Perhatikan jadwal pemeriksaan admin dan siklus batch pembayaran (Senin & Kamis pukul 15:00–16:00) saat mengajukan revisi atau tindak lanjut.",
        )
    if "activity_1" in fname and "saved" in fname:
        return (
            f"Atribut **{driver['fitur_bahasa_manusia']}** (`{val}`) berkontribusi besar terhadap prediksi deviasi SOP model sebesar **SHAP `+{sval:.3f}`**, karena dokumen masih berstatus *SAVED* dan belum disubmit penuh.",
            "Selesaikan pengisian deklarasi dan lakukan submit resmi agar dokumen dapat masuk alur approval Travel Administration.",
        )

    return (
        f"Atribut **{driver['fitur_bahasa_manusia']}** (nilai pada pengajuan: `{val}`) berkontribusi terhadap kenaikan skor prediksi deviasi SOP model sebesar **SHAP `+{sval:.3f}`**.",
        f"Tinjau kembali kelengkapan data terkait `{driver['fitur_bahasa_manusia']}` sebagai bahan pertimbangan saat pemeriksaan admin.",
    )


class LLMReasoningEngine:
    """
    Mesin penalaran LLM berbasis bukti lokal SHAP (`SHAP-Grounded LLM Reasoning`).
    Mendukung Google Gemini API, OpenAI-Compatible/Ollama API, serta mode Offline Smart Reasoner.
    """

    def __init__(
        self,
        provider: str = "offline_smart",
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.provider = provider
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        self.model_name = model_name
        self.base_url = base_url or "http://localhost:11434/v1"

    def generate_reasoning(
        self,
        case_input: Dict[str, Any],
        prediction_summary: Dict[str, Any],
        shap_explanation: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Menghasilkan penjelasan reasoning & checklist perbaikan untuk user.
        Jika API eksternal gagal atau API key belum diisi, otomatis fallback ke `offline_smart`
        dengan menyertakan status transparansi provider.
        """
        prompt = build_shap_grounded_prompt(case_input, prediction_summary, shap_explanation)

        if self.provider == "gemini" and self.api_key.strip():
            try:
                text = self._call_gemini(prompt)
                return {
                    "provider_used": f"Google Gemini ({self.model_name or 'gemini-2.5-flash'})",
                    "is_live_llm": True,
                    "reasoning_markdown": text,
                    "prompt_used": prompt,
                }
            except Exception as exc:
                fallback_md = self._generate_offline_shap_reasoning(
                    case_input, prediction_summary, shap_explanation
                )
                return {
                    "provider_used": f"Offline SHAP-Grounded Reasoner (Fallback — Gemini error: {exc})",
                    "is_live_llm": False,
                    "reasoning_markdown": fallback_md,
                    "prompt_used": prompt,
                }

        if self.provider == "openai_compat":
            try:
                text = self._call_openai_compatible(prompt)
                return {
                    "provider_used": f"OpenAI-Compatible / Ollama ({self.model_name or 'llama3'})",
                    "is_live_llm": True,
                    "reasoning_markdown": text,
                    "prompt_used": prompt,
                }
            except Exception as exc:
                fallback_md = self._generate_offline_shap_reasoning(
                    case_input, prediction_summary, shap_explanation
                )
                return {
                    "provider_used": f"Offline SHAP-Grounded Reasoner (Fallback — Endpoint error: {exc})",
                    "is_live_llm": False,
                    "reasoning_markdown": fallback_md,
                    "prompt_used": prompt,
                }

        # Mode Default Instan: Offline SHAP-Grounded Reasoner (100% deterministik & bebas biaya)
        md = self._generate_offline_shap_reasoning(case_input, prediction_summary, shap_explanation)
        return {
            "provider_used": "SHAP-Grounded Local Reasoner (Mode Instan Offline)",
            "is_live_llm": False,
            "reasoning_markdown": md,
            "prompt_used": prompt,
        }

    def _call_gemini(self, prompt: str) -> str:
        from google import genai

        client = genai.Client(api_key=self.api_key.strip())
        target_model = self.model_name or "gemini-2.5-flash"
        resp = client.models.generate_content(
            model=target_model,
            contents=prompt,
        )
        return str(resp.text).strip()

    def _call_openai_compatible(self, prompt: str) -> str:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key.strip():
            headers["Authorization"] = f"Bearer {self.api_key.strip()}"

        payload = {
            "model": self.model_name or "llama3",
            "messages": [
                {
                    "role": "system",
                    "content": "Anda adalah asisten RPA Pre-Validation yang menjelaskan bukti SHAP secara akurat dalam Bahasa Indonesia.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()

    def _generate_offline_shap_reasoning(
        self,
        case_input: Dict[str, Any],
        prediction_summary: Dict[str, Any],
        shap_explanation: Dict[str, Any],
    ) -> str:
        """
        Synthesizer penalaran berbasis bukti lokal SHAP yang merangkai penjelasan ramah user
        dan checklist perbaikan konkret langsung dari Top-K SHAP Drivers dokumen tersebut.
        """
        is_flagged = bool(prediction_summary.get("is_blocked_by_rpa", True))
        prob_pct = float(prediction_summary.get("error_probability", 0.0)) * 100.0
        thresh_pct = float(prediction_summary.get("threshold_used", 0.50)) * 100.0
        rule_issues = prediction_summary.get("rule_check_issues", [])
        top_risks = shap_explanation.get("top_risk_drivers", [])[:4]
        top_prot = shap_explanation.get("top_protective_drivers", [])[:3]

        if not is_flagged:
            prot_bullets = "\n".join(
                f"- Atribut **{p['fitur_bahasa_manusia']}** (`{p['nilai_pada_dokumen']}`) berkontribusi menurunkan skor prediksi deviasi model sebesar **SHAP `{p['shap_value']:+.3f}`**."
                for p in top_prot
            ) or "- Profil fitur awal pengajuan sejalan dengan pola varian SOP ideal pada data historis."
            return (
                f"### 1. Ringkasan Pra-Validasi RPA: Tidak Terindikasi Deviasi SOP\n"
                f"Kelengkapan dokumen dan aturan SOP terpenuhi, serta model **XGBoost Causal-Only** menghasilkan "
                f"skor potensi deviasi SOP sebesar **{prob_pct:.1f}%** (di bawah ambang batas **{thresh_pct:.0f}%**).\n\n"
                f"### 2. Kontribusi Fitur terhadap Prediksi Model (SHAP)\n"
                f"{prot_bullets}\n\n"
                f"### 3. Tindak Lanjut\n"
                f"- Pengajuan **dilanjutkan ke proses approval admin** sesuai alur SOP.\n"
                f"- Keputusan akhir persetujuan tetap berada pada pejabat/admin yang berwenang."
            )

        reasons: List[str] = []
        actions: List[str] = []
        seen_actions = set()
        for issue in rule_issues:
            reasons.append(f"- **Pemeriksaan Aturan SOP / Kelengkapan:** {issue}.")
        for drv in top_risks:
            r_txt, a_txt = _build_action_from_shap_driver(drv, case_input)
            reasons.append(f"- {r_txt}")
            if a_txt not in seen_actions:
                actions.append(f"{len(actions) + 1}. {a_txt}")
                seen_actions.add(a_txt)

        if not reasons:
            reasons.append(
                f"- Kombinasi profil fitur pengajuan menghasilkan skor prediksi potensi deviasi SOP sebesar **{prob_pct:.1f}%** (melebihi ambang batas **{thresh_pct:.0f}%**)."
            )
        if not actions:
            actions.append(
                "1. Periksa kelengkapan lampiran dokumen dan kesesuaian jalur pengajuan terhadap varian SOP ideal sebelum pemeriksaan admin."
            )

        reasons_block = "\n".join(reasons)
        actions_block = "\n".join(actions)

        return (
            f"### 1. Ringkasan Pra-Validasi RPA: Terindikasi Potensi Deviasi SOP\n"
            f"Model **XGBoost Causal-Only** memperkirakan skor potensi deviasi terhadap varian SOP ideal sebesar "
            f"**{prob_pct:.1f}%** (ambang batas screening RPA: **{thresh_pct:.0f}%**). Pengajuan diberikan catatan "
            f"feedback dan **diarahkan untuk pemeriksaan admin**.\n\n"
            f"### 2. Atribut yang Berkontribusi terhadap Prediksi Deviasi Model (SHAP)\n"
            f"{reasons_block}\n\n"
            f"### 3. Saran Pengecekan & Tindak Lanjut\n"
            f"{actions_block}\n\n"
            f"### 4. Batasan Konseptual\n"
            f"- Prediksi ini mengidentifikasi potensi deviasi terhadap varian SOP ideal, **bukan** keputusan penolakan otomatis.\n"
            f"- Nilai SHAP menjelaskan kontribusi fitur terhadap prediksi model, bukan hubungan sebab-akibat langsung atas penolakan admin.\n"
            f"- **Keputusan akhir tetap berada pada proses approval yang berwenang.**"
        )
