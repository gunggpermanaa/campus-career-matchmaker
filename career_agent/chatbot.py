"""Career chatbot (TF-IDF + Cosine Similarity) dan rule-based agent."""

import re
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from career_agent.config import FAQ_KARIER
from career_agent.matcher import rekomendasi, roadmap_belajar

_VEC_FAQ = TfidfVectorizer(ngram_range=(1, 2))
_MATRIKS_FAQ = _VEC_FAQ.fit_transform([q for q, _ in FAQ_KARIER])

_POLA_PERAN = [
    ("back", r"back|java|golang|software eng|full"),
    ("front", r"front|web|react|full"),
    ("data", r"data|bi developer"),
    (r"mobile|android", r"mobile|android|flutter|ios"),
    (r"network|jaringan", r"network|infra|jaringan"),
    (r"qa|test", r"qa|quality|test"),
]


def tips_lamaran(
    profil: Dict,
    hasil_teratas: Optional[pd.DataFrame] = None,
    jobs: Optional[pd.DataFrame] = None,
    model_sbert=None,
    matriks_sbert: Optional[np.ndarray] = None,
) -> str:
    """Menyusun tips penulisan surat lamaran berdasarkan lowongan paling cocok."""
    if hasil_teratas is None:
        if jobs is None or model_sbert is None or matriks_sbert is None:
            return "Data lowongan belum siap untuk menyusun tips surat lamaran."
        hasil_teratas = rekomendasi(jobs, profil, model_sbert, matriks_sbert, top=1)

    if hasil_teratas.empty:
        return "Belum ada lowongan yang cocok, jadi tips surat lamaran belum bisa dibuat."

    r = hasil_teratas.iloc[0]
    cocok = ", ".join(r["cocok"]) or profil.get("minat", "bidang terkait")
    baris = [
        f"Tips surat lamaran untuk **{r['judul']}** di **{r['perusahaan']}**:",
        "1. Sebut posisi yang dilamar di kalimat pembuka.",
        f"2. Tonjolkan skill yang cocok: {cocok}.",
        "3. Beri satu contoh proyek yang memakai skill tersebut beserta hasilnya.",
    ]
    if r["kurang"]:
        kurang_contoh = ", ".join(r["kurang"][:3])
        baris.append(
            f"4. Jangan mengaku menguasai {kurang_contoh}; tulis hanya jika memang sedang dipelajari."
        )
    return "\n".join(baris)


def jawab_agent(
    pertanyaan: str,
    profil: Dict,
    jobs: pd.DataFrame,
    model_sbert,
    matriks_sbert: np.ndarray,
) -> str:
    """Memilih alat berdasarkan niat pertanyaan: tips lamaran, cari lowongan, skill gap, atau FAQ."""
    teks = (pertanyaan or "").strip().lower()
    if not teks:
        return "Silakan tulis pertanyaan seputar karier, CV, wawancara, lowongan, atau skill gap."

    if re.search(r"surat lamaran|cover letter|tips lamaran", teks):
        return tips_lamaran(
            profil, jobs=jobs, model_sbert=model_sbert, matriks_sbert=matriks_sbert
        )

    if re.search(r"rekomendasi|lowongan|cocok|cari (kerja|magang)", teks):
        peran = next(
            (pola for kunci, pola in _POLA_PERAN if re.search(kunci, teks)),
            None,
        )
        hasil = rekomendasi(
            jobs,
            {**profil, "minat": pertanyaan},
            model_sbert,
            matriks_sbert,
            top=5,
            filter_judul=peran,
        )
        if hasil.empty:
            return "Belum ada lowongan yang cocok dengan skill di profilmu."
        baris = []
        for r in hasil.itertuples():
            baris.append(
                f"- **{r.skor}** | **{r.judul}** — {r.perusahaan}\n"
                f"  {r.alasan}\n"
                f"  [Lihat lowongan]({r.url})"
            )
        return "\n".join(baris)

    if re.search(r"gap|roadmap|kurang|harus (belajar|dipelajari)", teks):
        hasil = rekomendasi(jobs, profil, model_sbert, matriks_sbert, top=10)
        return roadmap_belajar(hasil)

    kemiripan = cosine_similarity(_VEC_FAQ.transform([teks]), _MATRIKS_FAQ)[0]
    if float(kemiripan.max()) < 0.2:
        return (
            "Maaf, saya belum punya jawabannya. Coba tanya soal **CV**, **wawancara**, "
            "**portofolio**, **lowongan**, **tips surat lamaran**, atau **skill gap**."
        )
    return FAQ_KARIER[int(kemiripan.argmax())][1]
