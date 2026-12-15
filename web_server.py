"""
Backend Web Server + REST API untuk Portal Deklarasi Perjalanan Dinas & Monitor RPA
Berbasis Model XGBoost Causal-Only (Prefix 1, Strict Cutoff Chronological, target: `sop_deviation`).

Alur RPA Pre-Validation:
1. Employee submits declaration
2. Pemeriksaan kelengkapan dokumen & aturan SOP (rule-based)
3. XGBoost Causal-Only -> Prediksi potensi deviasi terhadap varian SOP ideal
4. Cabang:
   - Potensi deviasi -> Berikan feedback berbasis SHAP (non-kausal) & arahkan untuk pemeriksaan admin
   - Tidak terindikasi deviasi -> Lanjutkan ke approval admin
5. Keputusan akhir tetap berada pada proses approval yang berwenang.

Mendukung CORS penuh (dapat diakses lewat http://localhost:8000 maupun Live Server 127.0.0.1:5500).
"""

from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CASE_ID_COL, RANDOM_STATE
from src.data.load_event_log import load_xes_to_dataframe
from src.modeling.xgboost_pipeline import prepare_prefix1_experiment_splits
from src.rpa_prevalidation.prevalidation_gate import (
    CausalSOPPrevalidationService,
    build_causal_prefix1_row,
)


print("Memuat model XGBoost Causal-Only (Prefix 1, Strict Cutoff) & SHAP TreeExplainer...")
RPA_SERVICE = CausalSOPPrevalidationService()
TEST_SAMPLES_DF: pd.DataFrame = pd.DataFrame()
ADMIN_MONITOR_QUEUE: List[Dict[str, Any]] = []


def get_test_samples_df() -> pd.DataFrame:
    """Mengambil 25 sampel representatif dari Chronological Testing Set (10% akhir, Strict Cutoff)."""
    global TEST_SAMPLES_DF
    if TEST_SAMPLES_DF.empty:
        df = load_xes_to_dataframe(use_cache=True)
        prep = prepare_prefix1_experiment_splits(
            df,
            target_mode="sop_deviation",
            split_strategy="chronological",
            random_state=RANDOM_STATE,
            strict_cutoff_labels=True,
            strict_val_cutoff=True,
            exclude_amount_artifacts=True,
        )
        test_df = prep["experiments"]["C_Historical_Enhanced"]["test_df"].copy().reset_index(drop=True)
        dev_part = test_df[test_df["target"] == 1].head(15)
        ok_part = test_df[test_df["target"] == 0].head(10)
        TEST_SAMPLES_DF = pd.concat([dev_part, ok_part], ignore_index=True)
    return TEST_SAMPLES_DF


def _run_rule_based_sop_check(body: Dict[str, Any]) -> Dict[str, Any]:
    """
    Langkah 2 RPA Pre-Validation:
    Pemeriksaan kelengkapan dokumen dan aturan SOP (rule-based) sebelum inferensi XGBoost Causal-Only.
    """
    budget_num = str(body.get("budget_number", "")).strip()
    approval_route = str(body.get("approval_route", "sop_admin"))
    has_receipts = bool(body.get("has_receipts", True))
    has_letter = bool(body.get("has_assignment_letter", True))

    issues: List[str] = []
    if not has_receipts:
        issues.append("Bukti kuitansi / nota perjalanan asli belum terlampir")
    if not has_letter:
        issues.append("Surat tugas perjalanan dinas belum terlampir")
    if not budget_num:
        issues.append("Kode anggaran (Budget Number) belum diisi")
    if approval_route == "direct_spv":
        issues.append("Rute persetujuan melewati Travel Administration (berpotensi menyimpang dari varian SOP ideal)")

    # Jika semua dokumen wajib kosong, status awal mencerminkan draft belum lengkap (SAVED)
    activity_1 = (
        "Declaration SAVED by EMPLOYEE"
        if (not budget_num and not has_receipts)
        else "Declaration SUBMITTED by EMPLOYEE"
    )
    return {
        "rule_issues": issues,
        "rule_passed": len(issues) == 0,
        "activity_1": activity_1,
    }


def _build_friendly_user_feedback(
    res: Dict[str, Any],
    applicant_name: str,
    trip_purpose: str,
    rule_issues: List[str],
) -> Dict[str, Any]:
    """
    Notifikasi pemohon yang selaras dengan batasan konseptual RPA:
    - Tidak mengklaim penolakan otomatis oleh RPA.
    - Jika terindikasi potensi deviasi SOP -> berikan feedback & arahkan untuk pemeriksaan admin.
    - Jika tidak terindikasi deviasi -> lanjutkan ke approval admin.
    - Keputusan akhir tetap berada pada proses approval yang berwenang.
    """
    pred = res["prediction"]
    is_flagged = bool(pred["is_flagged_for_admin_review"])

    if not is_flagged:
        return {
            "status_code": "PROCEED_TO_ADMIN_APPROVAL",
            "headline": "Tidak Terindikasi Deviasi SOP — Dilanjutkan ke Approval Admin",
            "message": (
                f"Halo {applicant_name}, pengajuan perjalanan dinas \"{trip_purpose}\" telah lolos "
                "pemeriksaan kelengkapan awal dan tidak terindikasi potensi deviasi SOP oleh model."
            ),
            "next_step": "Pengajuan dilanjutkan ke proses approval admin. Keputusan akhir tetap berada pada pejabat/admin yang berwenang.",
            "fix_checklist": [],
        }

    checklist = list(rule_issues)
    if not checklist:
        checklist.append(
            "Lakukan pengecekan ulang kesesuaian nominal klaim dan kelengkapan berkas sebagai bahan pemeriksaan admin."
        )

    return {
        "status_code": "FLAGGED_FOR_ADMIN_REVIEW",
        "headline": "Terindikasi Potensi Deviasi SOP — Diarahkan untuk Pemeriksaan Admin",
        "message": (
            f"Halo {applicant_name}, pra-validasi RPA mendeteksi potensi deviasi terhadap varian SOP ideal "
            f"untuk pengajuan \"{trip_purpose}\". Catatan berikut diberikan sebagai feedback sebelum pemeriksaan admin:"
        ),
        "next_step": (
            "Anda dapat melengkapi poin di atas terlebih dahulu atau meneruskannya untuk pemeriksaan admin. "
            "Keputusan akhir persetujuan tetap berada pada proses approval yang berwenang."
        ),
        "fix_checklist": checklist,
    }


def _serialize_full_response(
    res: Dict[str, Any],
    user_feedback: Dict[str, Any],
    rpa_trace_steps: List[Dict[str, str]],
) -> Dict[str, Any]:
    top_drivers = res["shap_explanation"]["all_contributions_df"].head(7)[
        ["fitur_bahasa_manusia", "nilai_pada_dokumen", "shap_value", "arah_dampak"]
    ].to_dict(orient="records")

    return {
        "case_input": res["case_input"],
        "user_view": user_feedback,
        "prediction": res["prediction"],
        "llm_reasoning": {
            "provider_used": res["llm_reasoning"]["provider_used"],
            "is_live_llm": res["llm_reasoning"]["is_live_llm"],
            "reasoning_markdown": res["llm_reasoning"]["reasoning_markdown"],
        },
        "top_shap_drivers": top_drivers,
        "process_trace": rpa_trace_steps,
        "admin_queue": ADMIN_MONITOR_QUEUE[:10],
    }


class PreCheckRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def _add_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._add_cors_headers()
        self.end_headers()

    def _send_json(self, payload: Dict[str, Any], status_code: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self._add_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._send_json(
                {
                    "status": "ok",
                    "service": "RPA Pre-Validation (XGBoost Causal-Only + SHAP)",
                    "recommended_threshold": RPA_SERVICE.recommended_threshold,
                    "strict_threshold": RPA_SERVICE.strict_threshold,
                    "locked_thresholds": RPA_SERVICE.locked_thresholds,
                }
            )
            return

        if self.path == "/api/admin-queue":
            self._send_json({"admin_queue": ADMIN_MONITOR_QUEUE[:15]})
            return

        if self.path == "/api/sample-cases":
            try:
                sdf = get_test_samples_df()
                cases_out = []
                for idx, r in sdf.iterrows():
                    amt_val = r["amount"]
                    amt_str = "N/A" if pd.isna(amt_val) else f"{float(amt_val):.2f} EUR"
                    a1 = str(r["activity_1"]).replace("Declaration ", "")
                    cases_out.append(
                        {
                            "row_index": int(idx),
                            "case_id": str(r[CASE_ID_COL]),
                            "station": str(r["role_1"]),
                            "transition_short": f"Prefix 1: {a1} (WIP={int(r['hist_active_wip_count'])})",
                            "amount_display": amt_str,
                            "actual_target": int(r["target"]),
                        }
                    )
                self._send_json({"cases": cases_out})
            except Exception as exc:
                self._send_json({"error": str(exc)}, status_code=500)
            return

        super().do_GET()

    def do_POST(self) -> None:
        content_len = int(self.headers.get("Content-Length", "0"))
        body_bytes = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            body = json.loads(body_bytes.decode("utf-8"))
        except Exception:
            self._send_json({"error": "Body JSON tidak valid."}, status_code=400)
            return

        if self.path == "/api/validate":
            try:
                applicant_name = str(body.get("applicant_name", "Pegawai")).strip() or "Pegawai"
                trip_purpose = str(body.get("trip_purpose", "Perjalanan Dinas")).strip() or "Perjalanan Dinas"
                case_id = str(body.get("case_id", f"DECL-{datetime.now().strftime('%H%M%S')}")).strip()
                amount = float(body.get("amount", 85.0))
                req_th = body.get("threshold")
                threshold = float(req_th) if req_th is not None else RPA_SERVICE.recommended_threshold

                rule_res = _run_rule_based_sop_check(body)
                now = datetime.now()
                row_df = build_causal_prefix1_row(
                    case_id=case_id,
                    amount=amount,
                    activity_1=rule_res["activity_1"],
                    role_1="EMPLOYEE",
                    resource_1="STAFF MEMBER",
                    submit_dayofweek=int(body.get("submit_dow", now.weekday())),
                    submit_hour=int(body.get("submit_hour", 10)),
                    submit_month=int(body.get("submit_month", 11)),
                    causal_history=RPA_SERVICE.causal_history_defaults,
                )

                res = RPA_SERVICE.evaluate_submission(
                    prefix1_row_df=row_df,
                    rule_check_issues=rule_res["rule_issues"],
                    threshold=threshold,
                    llm_provider=str(body.get("llm_provider", "offline_smart")),
                    llm_api_key=str(body.get("llm_api_key", "")),
                    llm_model_name=body.get("llm_model_name") or None,
                    llm_base_url=body.get("llm_base_url") or None,
                )

                pred = res["prediction"]
                is_flagged = bool(pred["is_flagged_for_admin_review"])
                prob_pct = round(pred["sop_deviation_probability"] * 100.0, 1)
                th_pct = round(pred["threshold_used"] * 100.0, 0)

                trace_steps = [
                    {
                        "step": "1. Employee Submits Declaration",
                        "status": "done",
                        "detail": f"{applicant_name} mengirim {case_id} ({amount:.0f} EUR) — {trip_purpose}",
                    },
                    {
                        "step": "2. Pemeriksaan Kelengkapan Dokumen & Aturan SOP",
                        "status": "done" if rule_res["rule_passed"] else "warn",
                        "detail": (
                            "Kelengkapan dokumen & jalur SOP terpenuhi."
                            if rule_res["rule_passed"]
                            else f"Ditemukan {len(rule_res['rule_issues'])} catatan kelengkapan/aturan SOP."
                        ),
                    },
                    {
                        "step": "3. XGBoost Causal-Only (Prediksi Potensi Deviasi SOP)",
                        "status": "blocked" if pred["model_flagged"] else "done",
                        "detail": (
                            f"Skor potensi deviasi SOP: {prob_pct}% (threshold terkunci {th_pct:.0f}%) "
                            f"→ {'Terindikasi potensi deviasi' if pred['model_flagged'] else 'Di bawah ambang batas'}"
                        ),
                    },
                    {
                        "step": "4. Feedback SHAP & Routing ke Approval Admin",
                        "status": "warn" if is_flagged else "done",
                        "detail": (
                            "Feedback kontribusi fitur SHAP diberikan & pengajuan diarahkan untuk pemeriksaan admin (keputusan akhir tetap pada approval berwenang)."
                            if is_flagged
                            else "Tidak terindikasi deviasi SOP — dilanjutkan ke approval admin yang berwenang."
                        ),
                    },
                ]

                ADMIN_MONITOR_QUEUE.insert(
                    0,
                    {
                        "waktu": now.strftime("%H:%M:%S"),
                        "case_id": case_id,
                        "pemohon": applicant_name,
                        "biaya": f"{amount:.0f} EUR",
                        "stasiun": "Prefix 1 (Causal)",
                        "prob_error": f"{prob_pct}%",
                        "status_rpa": (
                            "Pemeriksaan Admin (Potensi Deviasi)"
                            if is_flagged
                            else "Lanjut Approval Admin"
                        ),
                        "is_blocked": is_flagged,
                    },
                )
                del ADMIN_MONITOR_QUEUE[20:]

                user_fb = _build_friendly_user_feedback(
                    res, applicant_name, trip_purpose, rule_res["rule_issues"]
                )
                self._send_json(_serialize_full_response(res, user_fb, trace_steps))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status_code=500)
            return

        if self.path == "/api/validate-real-case":
            try:
                sdf = get_test_samples_df()
                idx = int(body.get("row_index", 0))
                sel_row = sdf.iloc[[idx]]
                actual_t = int(sel_row["target"].iloc[0])
                req_th = body.get("threshold")
                threshold = float(req_th) if req_th is not None else RPA_SERVICE.recommended_threshold

                res = RPA_SERVICE.evaluate_submission(
                    prefix1_row_df=sel_row,
                    rule_check_issues=[],
                    threshold=threshold,
                    llm_provider=str(body.get("llm_provider", "offline_smart")),
                    llm_api_key=str(body.get("llm_api_key", "")),
                    llm_model_name=body.get("llm_model_name") or None,
                    llm_base_url=body.get("llm_base_url") or None,
                )
                pred = res["prediction"]
                is_flagged = bool(pred["is_flagged_for_admin_review"])
                prob_pct = round(pred["sop_deviation_probability"] * 100.0, 1)

                trace_steps = [
                    {"step": "1. Sampel Chronological Test (Prefix 1)", "status": "done", "detail": f"Case {res['case_input']['case_id']}"},
                    {"step": "2. XGBoost Causal-Only", "status": "blocked" if is_flagged else "done", "detail": f"Skor Deviasi SOP {prob_pct}% vs Threshold {pred['threshold_used']*100:.0f}%"},
                    {"step": "3. Feedback SHAP Non-Kausal", "status": "done", "detail": "Kontribusi fitur terhadap prediksi model dihitung."},
                ]
                user_fb = _build_friendly_user_feedback(res, "Pemohon BPI 2020", res["case_input"]["case_id"], [])
                out = _serialize_full_response(res, user_fb, trace_steps)
                out["actual_target"] = actual_t
                out["actual_label"] = (
                    "Aktual: Deviasi SOP (1)" if actual_t == 1 else "Aktual: Patuh SOP Ideal (0)"
                )
                self._send_json(out)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status_code=500)
            return

        self._send_json({"error": "Endpoint tidak ditemukan."}, status_code=404)


def run_server(port: int = 8000) -> None:
    server = ThreadingHTTPServer(("0.0.0.0", port), PreCheckRequestHandler)
    print("===========================================================")
    print(f"  RPA Pre-Validation (XGBoost Causal-Only + SHAP) aktif di:")
    print(f"  -> http://localhost:{port}")
    print(f"  Locked Threshold Rekomendasi (Val Rec>=0.60): {RPA_SERVICE.recommended_threshold:.2f}")
    print(f"  Locked Threshold Ketat       (Val Rec>=0.70): {RPA_SERVICE.strict_threshold:.2f}")
    print("===========================================================")
    server.serve_forever()


if __name__ == "__main__":
    run_server(port=8000)
