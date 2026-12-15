"""
Modul untuk memuat dan memproses file Event Log BPI Challenge 2020 (DomesticDeclarations.xes).
Mendukung pembacaan langsung melalui PM4Py, caching ke CSV untuk efisiensi,
pembersihan tipe data (Amount, Timestamp, Role, Resource), serta pembuatan ringkasan level Case.
"""

from pathlib import Path
from typing import Any, Dict, Optional
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pm4py

from src.config import (
    ACTIVITY_COL,
    AMOUNT_COL,
    BUDGET_COL,
    CASE_ID_COL,
    CLEAN_CSV_PATH,
    DATA_DIR,
    DECLARATION_NUM_COL,
    RAW_XES_PATH,
    REJECTION_KEYWORD,
    RESOURCE_COL,
    ROLE_COL,
    SOP_COMPLIANT_VARIANTS,
    TIMESTAMP_COL,
)


def _parse_xes_fast(xes_path: Path) -> pd.DataFrame:
    """
    Parser XML cepat untuk file XES berukuran besar.
    Mengekstrak atribut level trace dan event secara akurat sesuai standar PM4Py DataFrame.
    """
    rows = []
    current_trace_attrs: Dict[str, Any] = {}
    in_trace = False
    in_event = False

    for event_type, elem in ET.iterparse(str(xes_path), events=("start", "end")):
        tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag

        if event_type == "start":
            if tag == "trace":
                in_trace = True
                current_trace_attrs = {}
            elif tag == "event":
                in_event = True
        elif event_type == "end":
            if tag in ("string", "int", "float", "date") and in_trace and not in_event:
                k = elem.attrib.get("key")
                v = elem.attrib.get("value")
                if k in ("concept:name", "variant", "variant-index"):
                    current_trace_attrs[k] = v
            elif tag == "event":
                event_data = {
                    CASE_ID_COL: current_trace_attrs.get("concept:name"),
                    "case:variant": current_trace_attrs.get("variant"),
                    "case:variant-index": current_trace_attrs.get("variant-index"),
                }
                for child in elem:
                    k = child.attrib.get("key")
                    v = child.attrib.get("value")
                    if k:
                        event_data[k] = v
                if not event_data.get(CASE_ID_COL) and "(case)_id" in event_data:
                    event_data[CASE_ID_COL] = event_data["(case)_id"]
                rows.append(event_data)
                in_event = False
                elem.clear()
            elif tag == "trace":
                in_trace = False
                elem.clear()

    return pd.DataFrame(rows)


def clean_event_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Membersihkan dan menstandarisasi tipe data pada DataFrame Event Log:
    - Mengonversi kolom timestamp menjadi datetime UTC dan mengurutkan event secara kronologis.
    - Mengonversi kolom (case)_Amount menjadi numerik (float).
    - Mengisi nilai kosong pada kolom Role dan Resource.
    - Memformat DataFrame agar kompatibel penuh dengan fungsi-fungsi PM4Py.
    """
    df = df.copy()

    # Pastikan kolom case_id tersedia
    if CASE_ID_COL not in df.columns and "(case)_id" in df.columns:
        df[CASE_ID_COL] = df["(case)_id"].astype(str)

    # Konversi timestamp ke datetime UTC
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], utc=True, format="ISO8601")

    # Konversi Amount ke float
    if AMOUNT_COL in df.columns:
        df[AMOUNT_COL] = pd.to_numeric(df[AMOUNT_COL], errors="coerce").fillna(0.0)
    else:
        df[AMOUNT_COL] = 0.0

    # Standarisasi Role dan Resource
    if ROLE_COL not in df.columns:
        df[ROLE_COL] = "UNDEFINED"
    else:
        df[ROLE_COL] = df[ROLE_COL].fillna("UNDEFINED").astype(str)

    if RESOURCE_COL not in df.columns:
        df[RESOURCE_COL] = "UNKNOWN"
    else:
        df[RESOURCE_COL] = df[RESOURCE_COL].fillna("UNKNOWN").astype(str)

    # Urutkan berdasarkan Case ID dan Timestamp (pertahankan urutan asli jika timestamp identik)
    df["_event_order"] = np.arange(len(df))
    df = df.sort_values(
        by=[CASE_ID_COL, TIMESTAMP_COL, "_event_order"],
        ascending=[True, True, True],
    ).drop(columns=["_event_order"]).reset_index(drop=True)

    # Tambahkan nomor urut event di dalam masing-masing case (1, 2, 3, ...)
    df["event_index"] = df.groupby(CASE_ID_COL).cumcount() + 1

    return df


def load_xes_to_dataframe(
    xes_path: Optional[Path] = None,
    use_cache: bool = True,
    force_pm4py_reader: bool = False,
) -> pd.DataFrame:
    """
    Memuat dataset Event Log BPI Challenge 2020 menjadi Pandas DataFrame yang sudah dibersihkan.
    Secara default langsung membaca `data/domestic_declarations_clean.csv` (lebih ringan & cepat),
    dan tetap mendukung pembacaan file `.xes` jika path `.xes` diberikan secara eksplisit.
    """
    cache_csv_path = CLEAN_CSV_PATH

    if xes_path is not None and Path(xes_path).suffix.lower() == ".csv":
        csv_path = Path(xes_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"File CSV tidak ditemukan di: {csv_path}")
        df = pd.read_csv(csv_path)
        return clean_event_dataframe(df)

    if use_cache and cache_csv_path.exists():
        df = pd.read_csv(cache_csv_path)
        return clean_event_dataframe(df)

    target_path = Path(xes_path) if xes_path else RAW_XES_PATH
    if not target_path.exists():
        if cache_csv_path.exists():
            df = pd.read_csv(cache_csv_path)
            return clean_event_dataframe(df)
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {cache_csv_path} maupun {target_path}"
        )

    if force_pm4py_reader:
        raw_log = pm4py.read_xes(str(target_path))
        df = pm4py.convert_to_dataframe(raw_log)
    else:
        try:
            df = _parse_xes_fast(target_path)
        except Exception:
            raw_log = pm4py.read_xes(str(target_path))
            df = pm4py.convert_to_dataframe(raw_log)

    df = clean_event_dataframe(df)

    if use_cache:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_csv_path, index=False)

    return df


def load_xes_to_event_log(xes_path: Optional[Path] = None, use_cache: bool = True):
    """
    Memuat data XES dan mengembalikannya sebagai objek EventLog / DataFrame terformat PM4Py.
    """
    df = load_xes_to_dataframe(xes_path=xes_path, use_cache=use_cache)
    formatted_df = pm4py.format_dataframe(
        df,
        case_id=CASE_ID_COL,
        activity_key=ACTIVITY_COL,
        timestamp_key=TIMESTAMP_COL,
    )
    return formatted_df


def get_case_summary_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Membangun tabel ringkasan pada level Case (1 baris = 1 deklarasi perjalanan dinas).
    Menghitung:
    - Urutan aktivitas (trace tuple & variant string)
    - Jumlah event (trace_length)
    - Durasi total penyelesaian case (dalam jam dan hari)
    - Nilai klaim (Amount)
    - Apakah mengalami Rejection (has_rejection & rejection_count)
    - Apakah mengalami Loop / pengulangan aktivitas (has_loop)
    - Apakah sesuai dengan SOP Ideal pada flowchart (is_sop_compliant)
    """
    compliant_set = set(SOP_COMPLIANT_VARIANTS)

    # Agregasi per case
    grouped = df.groupby(CASE_ID_COL, sort=False)

    traces = grouped[ACTIVITY_COL].apply(tuple)
    num_events = grouped[ACTIVITY_COL].count()
    unique_activities = grouped[ACTIVITY_COL].nunique()
    start_times = grouped[TIMESTAMP_COL].min()
    end_times = grouped[TIMESTAMP_COL].max()
    amounts = grouped[AMOUNT_COL].first()

    # Hitung berapa kali event REJECTED muncul di setiap case
    df_rej = df[ACTIVITY_COL].str.contains(REJECTION_KEYWORD, case=False, na=False)
    rejection_counts = df_rej.groupby(df[CASE_ID_COL], sort=False).sum()

    summary_df = pd.DataFrame(
        {
            CASE_ID_COL: traces.index,
            "trace_tuple": traces.values,
            "trace_variant": traces.apply(lambda t: " -> ".join(t)).values,
            "num_events": num_events.values,
            "unique_activities": unique_activities.values,
            "start_time": start_times.values,
            "end_time": end_times.values,
            "amount": amounts.values,
            "rejection_count": rejection_counts.reindex(traces.index).fillna(0).astype(int).values,
        }
    )

    # Durasi case
    duration_seconds = (summary_df["end_time"] - summary_df["start_time"]).dt.total_seconds()
    summary_df["duration_hours"] = duration_seconds / 3600.0
    summary_df["duration_days"] = duration_seconds / 86400.0

    # Indikator Rejection, Loop, dan Kepatuhan SOP Ideal
    summary_df["has_rejection"] = summary_df["rejection_count"] > 0
    summary_df["has_loop"] = summary_df["num_events"] > summary_df["unique_activities"]
    summary_df["is_sop_compliant"] = summary_df["trace_tuple"].isin(compliant_set)
    summary_df["is_completed_payment"] = summary_df["trace_tuple"].apply(
        lambda t: len(t) > 0 and t[-1] == "Payment Handled"
    )

    return summary_df


def get_log_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Menghasilkan dictionary statistik deskriptif menyeluruh dari Event Log.
    """
    case_summary = get_case_summary_df(df)

    stats = {
        "total_events": int(len(df)),
        "total_cases": int(len(case_summary)),
        "total_variants": int(case_summary["trace_variant"].nunique()),
        "total_unique_activities": int(df[ACTIVITY_COL].nunique()),
        "total_unique_roles": int(df[ROLE_COL].nunique()),
        "total_unique_resources": int(df[RESOURCE_COL].nunique()),
        "date_range_start": str(df[TIMESTAMP_COL].min()),
        "date_range_end": str(df[TIMESTAMP_COL].max()),
        "avg_events_per_case": float(case_summary["num_events"].mean()),
        "median_case_duration_days": float(case_summary["duration_days"].median()),
        "mean_case_duration_days": float(case_summary["duration_days"].mean()),
        "avg_amount": float(case_summary["amount"].mean()),
        "median_amount": float(case_summary["amount"].median()),
        "sop_compliant_cases": int(case_summary["is_sop_compliant"].sum()),
        "sop_compliant_pct": float(case_summary["is_sop_compliant"].mean() * 100.0),
        "cases_with_rejection": int(case_summary["has_rejection"].sum()),
        "cases_with_rejection_pct": float(case_summary["has_rejection"].mean() * 100.0),
        "cases_with_loop": int(case_summary["has_loop"].sum()),
        "cases_with_loop_pct": float(case_summary["has_loop"].mean() * 100.0),
    }
    return stats
