"""Mesin embedding (SBERT & TF-IDF), job matching, skill gap, roadmap, dan evaluasi."""

import re
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from career_agent.config import SOFT_SKILLS, UJI_EVALUASI
from career_agent.nlp import preprocess

KOLOM_REKOMENDASI = [
    "skor",
    "judul",
    "perusahaan",
    "kota",
    "skema",
    "sumber",
    "S",
    "E",
    "A",
    "P",
    "cocok",
    "kurang",
    "alasan",
    "url",
]


def embed_chunked(model, daftar_teks: Iterable[str], n: int = 80, maks: int = 5) -> np.ndarray:
    """Memecah teks panjang menjadi potongan kata lalu merata-ratakan vektor embedding."""
    hasil = []
    for teks in daftar_teks:
        kata = str(teks or "").split()
        potongan = [" ".join(kata[i : i + n]) for i in range(0, max(len(kata), 1), n)][:maks]
        vektor = np.asarray(model.encode(potongan, normalize_embeddings=True)).mean(axis=0)
        vektor = vektor / (np.linalg.norm(vektor) + 1e-9)
        hasil.append(vektor)
    return np.vstack(hasil)


def bangun_indeks_tfidf(teks_bersih: Iterable[str]) -> Tuple[TfidfVectorizer, object]:
    """Membangun vectorizer dan matriks TF-IDF untuk seluruh lowongan."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=20000)
    matriks = vectorizer.fit_transform(teks_bersih)
    return vectorizer, matriks


def hitung_kemiripan_sbert(teks_kueri: str, model, matriks_job: np.ndarray) -> np.ndarray:
    """Menghitung cosine similarity berbasis embedding SBERT (rentang 0..1)."""
    vektor_kueri = embed_chunked(model, [teks_kueri])[0]
    return np.clip(matriks_job @ vektor_kueri, 0.0, 1.0)


def hitung_kemiripan_tfidf(teks_kueri: str, vectorizer: TfidfVectorizer, matriks_tfidf) -> np.ndarray:
    """Menghitung cosine similarity berbasis TF-IDF."""
    return cosine_similarity(vectorizer.transform([preprocess(teks_kueri)]), matriks_tfidf)[0]


def teks_profil(profil: Dict) -> str:
    """Menggabungkan profil kandidat menjadi satu kalimat representasi."""
    return (
        f"{profil['minat']}. Skill: {', '.join(profil['skills'])}. "
        f"{profil['pengalaman']} {profil['mata_kuliah']}"
    )


def rekomendasi(
    jobs: pd.DataFrame,
    profil: Dict,
    model_sbert,
    matriks_sbert: np.ndarray,
    top: int = 10,
    filter_judul: Optional[str] = None,
) -> pd.DataFrame:
    """Menghitung skor kecocokan 0.4*S + 0.3*E + 0.2*A + 0.1*P beserta penjelasan."""
    punya = set(profil["skills"])
    if not punya or jobs.empty:
        return pd.DataFrame(columns=KOLOM_REKOMENDASI)

    sem = hitung_kemiripan_sbert(teks_profil(profil), model_sbert, matriks_sbert)
    akademik = hitung_kemiripan_sbert(
        f"{profil['mata_kuliah']}. {profil['pengalaman']}", model_sbert, matriks_sbert
    )

    baris: List[Dict] = []
    pola_filter = filter_judul.strip() if filter_judul else None
    for i, j in jobs.iterrows():
        if pola_filter:
            try:
                if not re.search(pola_filter, str(j["judul"]), re.IGNORECASE):
                    continue
            except re.error:
                if pola_filter.lower() not in str(j["judul"]).lower():
                    continue

        butuh = set(j["skills"])
        teknis = butuh - SOFT_SKILLS
        if not (punya & teknis):
            continue

        cocok = sorted(punya & butuh)
        kurang = sorted(butuh - punya)
        cakupan = len(cocok) / max(len(butuh), 3)
        S = float(0.5 * cakupan + 0.5 * float(sem[i]))

        selisih = 0.0 if pd.isna(j["level"]) else max(0.0, (float(j["level"]) - profil["level"]) / 100.0)
        E = max(0.0, 1.0 - 0.5 * selisih)

        edu_ok = (
            1
            if pd.isna(j["pendidikan"]) or profil["pendidikan"] >= float(j["pendidikan"])
            else 0
        )
        A = float(0.5 * edu_ok + 0.5 * float(akademik[i]))

        kota_pref = [k for k in profil.get("kota", []) if k.strip()]
        kota_ok = (
            j["skema"] == "WFH"
            or not kota_pref
            or any(k.lower() in str(j["kota"]).lower() for k in kota_pref)
        )
        skema_pref = profil.get("skema", ["Onsite", "Hybrid", "WFH"])
        skema_ok = j["skema"] in skema_pref
        P = float((int(kota_ok) + int(skema_ok)) / 2.0)

        skor = 0.4 * S + 0.3 * E + 0.2 * A + 0.1 * P

        bagian_alasan = [
            f"Skill cocok: {', '.join(cocok) or 'belum ada'}.",
            f"Belum dimiliki: {', '.join(kurang) or 'tidak ada yang terdeteksi'}.",
        ]
        if selisih > 0:
            bagian_alasan.append("Level yang diminta lebih tinggi.")
        if not edu_ok:
            bagian_alasan.append("Pendidikan minimal belum terpenuhi.")
        if not kota_ok:
            bagian_alasan.append("Lokasi di luar preferensi.")
        if not skema_ok:
            bagian_alasan.append("Skema kerja di luar preferensi.")

        baris.append(
            dict(
                skor=round(float(100.0 * skor), 1),
                judul=j["judul"],
                perusahaan=j["perusahaan"],
                kota=j["kota"] or "-",
                skema=j["skema"],
                sumber=j["sumber"],
                S=round(S, 2),
                E=round(E, 2),
                A=round(A, 2),
                P=round(P, 2),
                cocok=cocok,
                kurang=kurang,
                alasan=" ".join(bagian_alasan),
                url=j["url"],
            )
        )

    if not baris:
        return pd.DataFrame(columns=KOLOM_REKOMENDASI)

    return pd.DataFrame(baris).sort_values("skor", ascending=False).head(top).reset_index(drop=True)


def skill_gap(hasil: pd.DataFrame, n: int = 5) -> pd.Series:
    """Menghitung frekuensi skill teknis yang belum dimiliki pada n lowongan teratas."""
    if hasil.empty:
        return pd.Series(dtype=int)
    seri = hasil.head(n).explode("kurang")["kurang"].dropna()
    if seri.empty:
        return pd.Series(dtype=int)
    hitung = seri.value_counts()
    return hitung[~hitung.index.isin(SOFT_SKILLS)]


def roadmap_belajar(hasil: pd.DataFrame, n: int = 5) -> str:
    """Menyusun teks prioritas belajar dari hasil analisis skill gap."""
    gap = skill_gap(hasil, n=n)
    if gap.empty:
        return f"Tidak ada gap teknis yang terdeteksi pada {n} lowongan teratas."
    baris = [f"Prioritas belajar (dari {min(n, len(hasil))} lowongan teratas):"]
    for idx, (skill, jumlah) in enumerate(gap.head(5).items(), 1):
        baris.append(
            f"{idx}. {skill} (diminta {jumlah} lowongan): pelajari dasarnya, "
            "lalu buat 1 proyek kecil untuk portofolio."
        )
    return "\n".join(baris)


def evaluasi_precision_at_k(
    jobs: pd.DataFrame,
    tfidf_vec: TfidfVectorizer,
    m_tfidf,
    model_utama,
    m_utama: np.ndarray,
    model_pembanding,
    m_pembanding: np.ndarray,
    k: int = 5,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Mengevaluasi Precision@k pada snapshot Kalibrr untuk 3 metode."""
    mask_kalibrr = jobs["sumber"].str.startswith("Kalibrr").values
    if not mask_kalibrr.any():
        return pd.DataFrame(), pd.Series(dtype=float)

    baris = []
    for kueri, pola in UJI_EVALUASI:
        rel = jobs["judul"].str.contains(pola, case=False, regex=True).values[mask_kalibrr]
        skor_tfidf = hitung_kemiripan_tfidf(kueri, tfidf_vec, m_tfidf)[mask_kalibrr]
        skor_sbert = hitung_kemiripan_sbert(kueri, model_utama, m_utama)[mask_kalibrr]
        skor_en = hitung_kemiripan_sbert(kueri, model_pembanding, m_pembanding)[mask_kalibrr]

        bagian = kueri.split()
        baris.append(
            {
                "profil_uji": f"{bagian[0]} {bagian[1]}",
                "jumlah_relevan": int(rel.sum()),
                "TF-IDF": round(float(rel[np.argsort(-skor_tfidf)[:k]].mean()), 3),
                "SBERT multilingual": round(float(rel[np.argsort(-skor_sbert)[:k]].mean()), 3),
                "all-MiniLM-L6-v2": round(float(rel[np.argsort(-skor_en)[:k]].mean()), 3),
            }
        )

    df_eval = pd.DataFrame(baris)
    rata_rata = df_eval[["TF-IDF", "SBERT multilingual", "all-MiniLM-L6-v2"]].mean().round(3)
    return df_eval, rata_rata
