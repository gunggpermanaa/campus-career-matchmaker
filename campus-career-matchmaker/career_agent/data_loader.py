"""Pengambilan dan pemrosesan dataset lowongan kerja (Kalibrr, remote API, Jooble)."""

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from career_agent.config import (
    MIN_LOWONGAN_AKTIF,
    POLA_BUKAN_IT,
    POLA_IT,
    TANGGAL_SNAPSHOT_LABEL,
    URL_DATA_KALIBRR,
)
from career_agent.nlp import bersihkan_html, ekstrak_skill, preprocess


def _url_kalibrr(baris: pd.Series) -> str:
    company = baris.get("company")
    kode = company.get("code", "") if isinstance(company, dict) else ""
    return f"https://www.kalibrr.com/c/{kode}/jobs/{baris.get('id', '')}/{baris.get('slug', '')}"


def _ekstrak_kota(lokasi: object) -> str:
    try:
        return str(lokasi["address_components"].get("city", ""))
    except (TypeError, KeyError, AttributeError):
        return ""


def muat_kalibrr(timeout: int = 120) -> Tuple[pd.DataFrame, int]:
    """Mengunduh snapshot lowongan Kalibrr Indonesia dan menyaring bidang IT."""
    resp = requests.get(URL_DATA_KALIBRR, timeout=timeout)
    resp.raise_for_status()
    raw = pd.DataFrame(resp.json())
    total_semua_bidang = len(raw)

    nama_series = raw["name"].fillna("").astype(str)
    judul_it = nama_series.str.contains(POLA_IT, case=False, regex=True)
    bukan_it = nama_series.str.contains(POLA_BUKAN_IT, case=False, regex=True)
    it = raw[(raw["function"] == "IT and Software") | (judul_it & ~bukan_it)].copy()

    deskripsi_gabung = (
        it["description"].map(bersihkan_html) + " " + it["qualifications"].map(bersihkan_html)
    ).str.strip()

    jobs = pd.DataFrame(
        {
            "judul": it["name"].fillna("").astype(str),
            "perusahaan": it["company_name"].fillna("Tidak diketahui").astype(str),
            "kota": it["google_location"].map(_ekstrak_kota),
            "skema": np.where(
                it["is_work_from_home"] == True,  # noqa: E712
                "WFH",
                np.where(it["is_hybrid"] == True, "Hybrid", "Onsite"),  # noqa: E712
            ),
            "level": pd.to_numeric(it["work_experience"], errors="coerce"),
            "pendidikan": pd.to_numeric(it["education_level"], errors="coerce"),
            "fresh_grad": it["is_open_to_fresh_grads"].fillna(False).astype(bool),
            "batas": pd.to_datetime(
                it["application_end_date"], utc=True, format="ISO8601", errors="coerce"
            ),
            "deskripsi": deskripsi_gabung,
            "url": it.apply(_url_kalibrr, axis=1),
            "sumber": f"Kalibrr ({TANGGAL_SNAPSHOT_LABEL})",
        }
    )
    jobs = jobs.drop_duplicates(["judul", "perusahaan", "deskripsi"]).reset_index(drop=True)
    return jobs, total_semua_bidang


def ambil_remote() -> Tuple[pd.DataFrame, List[str]]:
    """Mengambil lowongan remote terbaru dari API publik Jobicy dan Himalayas."""
    rows: List[Dict] = []
    peringatan: List[str] = []

    def tambah(judul, perusahaan, desk, url, sumber):
        if judul and url:
            rows.append(
                dict(
                    judul=str(judul),
                    perusahaan=str(perusahaan or "Tidak diketahui"),
                    kota="Remote",
                    skema="WFH",
                    level=np.nan,
                    pendidikan=np.nan,
                    fresh_grad=False,
                    batas=pd.NaT,
                    deskripsi=bersihkan_html(desk),
                    url=str(url),
                    sumber=sumber,
                )
            )

    for kata in ["developer", "data", "devops"]:
        try:
            r = requests.get(
                "https://jobicy.com/api/v2/remote-jobs",
                params={"count": 50, "tag": kata},
                timeout=30,
            )
            r.raise_for_status()
            for j in r.json().get("jobs", []):
                tambah(
                    j.get("jobTitle"),
                    j.get("companyName"),
                    j.get("jobDescription"),
                    j.get("url"),
                    "Jobicy",
                )
        except Exception as exc:
            peringatan.append(f"Jobicy ({kata}) gagal dimuat: {type(exc).__name__}")

        try:
            r = requests.get(
                "https://himalayas.app/jobs/api/search",
                params={"q": kata, "country": "ID", "sort": "recent"},
                timeout=30,
            )
            r.raise_for_status()
            for j in r.json().get("jobs", []):
                tambah(
                    j.get("title"),
                    j.get("companyName"),
                    j.get("description"),
                    j.get("applicationLink"),
                    "Himalayas",
                )
        except Exception as exc:
            peringatan.append(f"Himalayas ({kata}) gagal dimuat: {type(exc).__name__}")

    if not rows:
        return pd.DataFrame(), peringatan
    return pd.DataFrame(rows).drop_duplicates("url").reset_index(drop=True), peringatan


def ambil_jooble(api_key: Optional[str]) -> Tuple[pd.DataFrame, List[str]]:
    """Mengambil tambahan lowongan Indonesia dari Jooble API jika API key tersedia."""
    if not api_key:
        return pd.DataFrame(), ["Jooble dilewati: secret JOOBLE_KEY belum dikonfigurasi."]

    rows: List[Dict] = []
    peringatan: List[str] = []
    tanggal_label = datetime.now(timezone.utc).strftime("%d-%m-%Y")

    try:
        for kata in [
            "developer",
            "data analyst",
            "network engineer",
            "quality assurance",
            "IT support",
        ]:
            res = requests.post(
                f"https://id.jooble.org/api/{api_key}",
                json={"keywords": kata, "location": "Indonesia"},
                timeout=30,
            )
            if res.status_code != 200:
                peringatan.append(f"Jooble mengembalikan kode HTTP {res.status_code}.")
                break
            for j in res.json().get("jobs", []):
                url = j.get("link")
                if not url:
                    continue
                rows.append(
                    dict(
                        judul=bersihkan_html(j.get("title")),
                        perusahaan=str(j.get("company") or "Tidak diketahui"),
                        kota=str(j.get("location") or ""),
                        skema="Tidak diketahui",
                        level=np.nan,
                        pendidikan=np.nan,
                        fresh_grad=False,
                        batas=pd.NaT,
                        deskripsi=bersihkan_html(j.get("snippet")),
                        url=str(url),
                        sumber=f"Jooble ({tanggal_label})",
                    )
                )
    except Exception as exc:
        # Sengaja tidak mencetak pesan exception lengkap karena URL memuat API key.
        peringatan.append(f"Jooble dilewati: {type(exc).__name__}")

    if not rows:
        return pd.DataFrame(), peringatan
    return pd.DataFrame(rows).drop_duplicates("url").reset_index(drop=True), peringatan


def siapkan_dataset(
    pakai_remote: bool = False,
    pakai_jooble: bool = False,
    jooble_key: Optional[str] = None,
    hanya_aktif: bool = True,
) -> Tuple[pd.DataFrame, Dict]:
    """Memuat, menggabungkan, menyaring, dan mengekstrak fitur teks dataset lowongan."""
    jobs, total_semua = muat_kalibrr()
    catatan: List[str] = []
    jumlah_remote = 0
    jumlah_jooble = 0

    if pakai_remote:
        remote_df, warn_remote = ambil_remote()
        catatan.extend(warn_remote)
        if not remote_df.empty:
            jumlah_remote = len(remote_df)
            jobs = pd.concat([jobs, remote_df], ignore_index=True)

    if pakai_jooble:
        jooble_df, warn_jooble = ambil_jooble(jooble_key)
        catatan.extend(warn_jooble)
        if not jooble_df.empty:
            jumlah_jooble = len(jooble_df)
            jobs = pd.concat([jobs, jooble_df], ignore_index=True)

    total_gabungan = len(jobs)
    hari_ini = pd.Timestamp.now(tz="UTC")
    jobs["masih_buka"] = jobs["batas"].isna() | (jobs["batas"] >= hari_ini)
    jumlah_aktif = int(jobs["masih_buka"].sum())

    mode_historis = False
    if hanya_aktif:
        if jumlah_aktif >= MIN_LOWONGAN_AKTIF:
            jobs = jobs[jobs["masih_buka"]].reset_index(drop=True)
        else:
            mode_historis = True
            catatan.append(
                f"Lowongan aktif hanya {jumlah_aktif} (< {MIN_LOWONGAN_AKTIF}), "
                "sehingga semua data dipakai sebagai data historis."
            )

    jobs["skills"] = (jobs["judul"] + " " + jobs["deskripsi"]).map(ekstrak_skill)
    jobs["teks"] = jobs["judul"] + ". " + jobs["deskripsi"]
    jobs["teks_bersih"] = jobs["teks"].map(preprocess)

    info = {
        "total_semua_bidang": total_semua,
        "total_gabungan": total_gabungan,
        "total_aktif": jumlah_aktif,
        "total_digunakan": len(jobs),
        "jumlah_remote": jumlah_remote,
        "jumlah_jooble": jumlah_jooble,
        "mode_historis": mode_historis,
        "tanggal_cek": hari_ini.strftime("%d %b %Y"),
        "catatan": catatan,
    }
    return jobs, info
