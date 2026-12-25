"""Fungsi pembersihan teks, ekstraksi skill berbasis kamus, dan pembacaan PDF."""

import html
import re
from typing import List, Tuple

import pymupdf

from career_agent.config import KAMUS_SKILL

POLA_SKILL = {
    nama: re.compile(r"(?<![a-z0-9])(?:" + "|".join(alias) + r")(?![a-z0-9+#])", re.IGNORECASE)
    for nama, alias in KAMUS_SKILL.items()
}


def bersihkan_html(teks: object) -> str:
    """Menghapus tag HTML, mendekode entitas, dan merapikan spasi."""
    if not isinstance(teks, str):
        return ""
    tanpa_tag = re.sub(r"<[^>]+>", " ", teks)
    return re.sub(r"\s+", " ", html.unescape(tanpa_tag)).strip()


def ekstrak_skill(teks: str) -> List[str]:
    """Mengembalikan daftar skill terurut yang cocok dengan kamus alias."""
    sumber = teks or ""
    return sorted(nama for nama, pola in POLA_SKILL.items() if pola.search(sumber))


def preprocess(teks: str) -> str:
    """Normalisasi teks untuk vektorisasi TF-IDF."""
    hasil = re.sub(r"[^a-z0-9+#./ ]", " ", (teks or "").lower())
    return re.sub(r"\s+", " ", hasil).strip()


def baca_pdf_bytes(data: bytes) -> Tuple[str, str]:
    """Membaca teks PDF langsung di memori tanpa menyimpan file ke disk.

    Mengembalikan tuple (teks, pesan_peringatan).
    """
    if not data:
        return "", "File PDF kosong."
    try:
        with pymupdf.open(stream=data, filetype="pdf") as dokumen:
            halaman_teks = [halaman.get_text() for halaman in dokumen]
        teks = " ".join(halaman_teks).strip()
        if not teks:
            return (
                "",
                "Teks pada PDF tidak terbaca (kemungkinan berupa hasil scan/gambar tanpa OCR).",
            )
        return teks, ""
    except Exception as exc:
        return "", f"Gagal membaca file PDF: {type(exc).__name__}"
