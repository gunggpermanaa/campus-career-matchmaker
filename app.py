"""Aplikasi Streamlit: Campus Career & Internship Matchmaker Agent."""

import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

from career_agent.chatbot import jawab_agent, tips_lamaran
from career_agent.config import (
    HASIL_ACUAN_NOTEBOOK,
    LEVEL_MAP,
    MODEL_PEMBANDING,
    MODEL_UTAMA,
    PENDIDIKAN_MAP,
    PROFIL_DEFAULT,
    SKEMA_OPSI,
    TANGGAL_SNAPSHOT_LABEL,
)
from career_agent.data_loader import siapkan_dataset
from career_agent.matcher import (
    bangun_indeks_tfidf,
    embed_chunked,
    evaluasi_precision_at_k,
    rekomendasi,
    roadmap_belajar,
    skill_gap,
)
from career_agent.nlp import baca_pdf_bytes, ekstrak_skill

st.set_page_config(
    page_title="Campus Career & Internship Matchmaker Agent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def ambil_jooble_key() -> Optional[str]:
    """Membaca JOOBLE_KEY dari Streamlit Secrets atau environment variable secara aman."""
    try:
        key = st.secrets.get("JOOBLE_KEY")
        if key:
            return str(key)
    except Exception:
        pass
    env_key = os.environ.get("JOOBLE_KEY")
    return str(env_key) if env_key else None


@st.cache_resource(show_spinner="Memuat model SBERT multilingual...")
def muat_model_utama() -> SentenceTransformer:
    return SentenceTransformer(MODEL_UTAMA)


@st.cache_resource(show_spinner="Memuat model pembanding all-MiniLM-L6-v2...")
def muat_model_pembanding() -> SentenceTransformer:
    return SentenceTransformer(MODEL_PEMBANDING)


@st.cache_data(ttl=3600, show_spinner="Memuat dataset lowongan IT...")
def muat_dataset(
    pakai_remote: bool,
    pakai_jooble: bool,
    hanya_aktif: bool,
) -> Tuple[pd.DataFrame, Dict]:
    jooble_key = ambil_jooble_key() if pakai_jooble else None
    return siapkan_dataset(
        pakai_remote=pakai_remote,
        pakai_jooble=pakai_jooble,
        jooble_key=jooble_key,
        hanya_aktif=hanya_aktif,
    )


@st.cache_data(show_spinner="Menghitung embedding lowongan (SBERT multilingual)...")
def hitung_matriks_sbert(teks_tuple: Tuple[str, ...], _model: SentenceTransformer) -> np.ndarray:
    return embed_chunked(_model, teks_tuple)


@st.cache_data(show_spinner="Menghitung embedding pembanding (all-MiniLM-L6-v2)...")
def hitung_matriks_pembanding(
    teks_tuple: Tuple[str, ...], _model: SentenceTransformer
) -> np.ndarray:
    return embed_chunked(_model, teks_tuple)


def buat_profil(
    skill_teks: str,
    pengalaman: str,
    mata_kuliah: str,
    minat: str,
    level_label: str,
    pendidikan_label: str,
    kota_teks: str,
    skema_pilihan: List[str],
    teks_cv: str = "",
) -> Dict:
    skills = set(ekstrak_skill(skill_teks))
    if teks_cv:
        skills |= set(ekstrak_skill(teks_cv))
        pengalaman = f"{pengalaman} {' '.join(teks_cv.split()[:300])}".strip()

    return {
        "nama": PROFIL_DEFAULT["nama"],
        "skills": sorted(skills),
        "pengalaman": pengalaman,
        "mata_kuliah": mata_kuliah,
        "minat": minat,
        "level": LEVEL_MAP[level_label],
        "pendidikan": PENDIDIKAN_MAP[pendidikan_label],
        "kota": [k.strip() for k in kota_teks.split(",") if k.strip()],
        "skema": skema_pilihan if skema_pilihan else list(SKEMA_OPSI),
    }


def main() -> None:
    st.title("🎓 Campus Career & Internship Matchmaker Agent")
    st.caption(
        "Pencocokan profil mahasiswa dengan lowongan IT yang dapat dijelaskan "
        "(**SBERT multilingual**), analisis **skill gap & roadmap belajar**, "
        "ekstraksi **CV PDF**, serta **career chatbot**."
    )

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.header("⚙️ Pengaturan Dataset")
        hanya_aktif = st.checkbox(
            "Saring hanya lowongan yang masih dibuka",
            value=True,
            help=(
                "Menyaring lowongan berdasarkan batas akhir pendaftaran terhadap tanggal hari ini. "
                "Jika tersisa kurang dari 20 lowongan, semua data dipakai sebagai data historis."
            ),
        )
        pakai_remote = st.checkbox(
            "Tambah lowongan remote (Jobicy & Himalayas)",
            value=False,
            help="Mengambil lowongan remote terbaru berbahasa Inggris. Cek syarat lokasi masing-masing.",
        )

        jooble_tersedia = bool(ambil_jooble_key())
        pakai_jooble = st.checkbox(
            "Tambah lowongan Jooble API",
            value=jooble_tersedia,
            disabled=not jooble_tersedia,
            help=(
                "Memerlukan secret JOOBLE_KEY di Streamlit Secrets atau .streamlit/secrets.toml."
                if not jooble_tersedia
                else "Secret JOOBLE_KEY terdeteksi."
            ),
        )
        if not jooble_tersedia:
            st.info(
                "💡 `JOOBLE_KEY` belum diatur, sehingga data Jooble dilewati. "
                "Lihat `.streamlit/secrets.toml.example` untuk mengaktifkannya."
            )

        if st.button("🔄 Muat ulang dataset & cache", use_container_width=True):
            muat_dataset.clear()
            hitung_matriks_sbert.clear()
            hitung_matriks_pembanding.clear()
            st.session_state.pop("hasil_rekomendasi", None)
            st.session_state.pop("hasil_evaluasi", None)
            st.rerun()

        st.divider()
        st.markdown("### ℹ️ Tentang Model & Skor")
        st.markdown(
            f"- **Model utama:** `{MODEL_UTAMA.split('/')[-1]}`\n"
            f"- **Pembanding:** `{MODEL_PEMBANDING.split('/')[-1]}` & TF-IDF\n"
            "- **Rumus skor:** `0.4·S + 0.3·E + 0.2·A + 0.1·P`\n"
            "  - `S`: Skill (cakupan + semantik)\n"
            "  - `E`: Pengalaman / level\n"
            "  - `A`: Akademik (jenjang + matkul/proyek)\n"
            "  - `P`: Preferensi (kota + skema)"
        )
        st.divider()
        st.caption(
            f"Sumber utama: snapshot Kalibrr Indonesia ({TANGGAL_SNAPSHOT_LABEL}) dari repositori "
            "[patrichmoratti/it-job-mining](https://github.com/patrichmoratti/it-job-mining). "
            "Digunakan untuk keperluan akademik; bukan data real-time."
        )

    # ---------------- LOAD DATA & PRIMARY MODEL ----------------
    try:
        jobs, info_data = muat_dataset(pakai_remote, pakai_jooble, hanya_aktif)
    except Exception as exc:
        st.error(
            f"Gagal mengunduh dataset lowongan Kalibrr ({type(exc).__name__}). "
            "Pastikan koneksi internet aktif dan URL dataset dapat diakses."
        )
        st.stop()

    if jobs.empty:
        st.warning("Dataset lowongan kosong. Coba ubah pengaturan filter di sidebar.")
        st.stop()

    for catatan in info_data["catatan"]:
        st.warning(catatan)

    model_sbert = muat_model_utama()
    matriks_sbert = hitung_matriks_sbert(tuple(jobs["teks"].tolist()), model_sbert)

    # ---------------- TABS ----------------
    tab_rek, tab_chat, tab_eda, tab_eval = st.tabs(
        [
            "🎯 Rekomendasi & Roadmap",
            "💬 Chatbot Karier",
            "📊 Eksplorasi Dataset",
            "🧪 Evaluasi Model",
        ]
    )

    # ==========================================================
    # TAB 1: REKOMENDASI & ROADMAP
    # ==========================================================
    with tab_rek:
        st.subheader("Profil Mahasiswa / Kandidat")
        st.caption(
            "Ubah contoh profil fiktif di bawah ini atau unggah CV/transkrip PDF untuk "
            "mendeteksi skill secara otomatis. **File PDF diproses di memori dan tidak disimpan ke disk.**"
        )

        col1, col2 = st.columns(2)
        with col1:
            skill_input = st.text_area(
                "Skill (pisahkan dengan koma)",
                value=", ".join(PROFIL_DEFAULT["skills"]),
                height=80,
            )
            pengalaman_input = st.text_area(
                "Pengalaman / Proyek",
                value=PROFIL_DEFAULT["pengalaman"],
                height=90,
            )
            matkul_input = st.text_area(
                "Mata kuliah relevan",
                value=PROFIL_DEFAULT["mata_kuliah"],
                height=75,
            )
        with col2:
            minat_input = st.text_input(
                "Minat karier",
                value=PROFIL_DEFAULT["minat"],
            )
            sub1, sub2 = st.columns(2)
            with sub1:
                level_input = st.selectbox(
                    "Level pengalaman",
                    options=list(LEVEL_MAP.keys()),
                    index=0,
                )
            with sub2:
                pendidikan_input = st.selectbox(
                    "Jenjang pendidikan",
                    options=list(PENDIDIKAN_MAP.keys()),
                    index=3,
                )
            kota_input = st.text_input(
                "Kota preferensi (pisahkan dengan koma)",
                value=", ".join(PROFIL_DEFAULT["kota"]),
            )
            skema_input = st.multiselect(
                "Skema kerja",
                options=SKEMA_OPSI,
                default=list(PROFIL_DEFAULT["skema"]),
            )
            uploaded_cv = st.file_uploader(
                "Upload CV / transkrip / portofolio (PDF, opsional)",
                type=["pdf"],
            )

        teks_cv = ""
        if uploaded_cv is not None:
            teks_cv, peringatan_cv = baca_pdf_bytes(uploaded_cv.getvalue())
            if peringatan_cv:
                st.warning(peringatan_cv)
            else:
                skill_dari_cv = ekstrak_skill(teks_cv)
                if skill_dari_cv:
                    st.success(
                        f"Skill terdeteksi dari CV ({len(skill_dari_cv)}): "
                        + ", ".join(skill_dari_cv)
                    )
                else:
                    st.info("Teks CV terbaca, namun belum ada skill dari kamus yang terdeteksi.")

        ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1])
        with ctrl1:
            filter_judul = st.text_input(
                "Filter judul lowongan (opsional, mendukung kata kunci/regex)",
                placeholder="Contoh: frontend | react | data",
            )
        with ctrl2:
            top_n = st.slider("Jumlah rekomendasi", min_value=3, max_value=20, value=8)
        with ctrl3:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            cari_btn = st.button("🔎 Cari Lowongan", type="primary", use_container_width=True)

        profil_aktif = buat_profil(
            skill_input,
            pengalaman_input,
            matkul_input,
            minat_input,
            level_input,
            pendidikan_input,
            kota_input,
            skema_input,
            teks_cv=teks_cv,
        )
        st.session_state["profil_aktif"] = profil_aktif

        with st.expander("Lihat skill yang dikenali sistem dari profilmu"):
            if profil_aktif["skills"]:
                st.write(", ".join(f"`{s}`" for s in profil_aktif["skills"]))
            else:
                st.warning(
                    "Belum ada skill dari kamus yang dikenali. Tambahkan kata kunci seperti "
                    "`Python`, `JavaScript`, `React`, `SQL`, `Laravel`, dll."
                )

        if cari_btn or "hasil_rekomendasi" not in st.session_state:
            hasil = rekomendasi(
                jobs,
                profil_aktif,
                model_sbert,
                matriks_sbert,
                top=top_n,
                filter_judul=filter_judul or None,
            )
            st.session_state["hasil_rekomendasi"] = hasil
        else:
            hasil = st.session_state["hasil_rekomendasi"]

        st.divider()
        st.subheader("Hasil Rekomendasi Lowongan")
        st.caption(
            "Skor adalah **indeks pengurutan (0–100)**, bukan peluang diterima. "
            "Bobot skor merupakan asumsi awal yang masih dapat diuji."
        )

        if hasil.empty:
            st.warning(
                "Belum ada lowongan yang cocok dengan minimal satu skill teknis di profilmu "
                "(atau filter judul terlalu spesifik). Coba tambah skill atau kosongkan filter."
            )
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Lowongan cocok", len(hasil))
            m2.metric("Skor tertinggi", f"{hasil['skor'].max():.1f}")
            m3.metric("Rata-rata skor", f"{hasil['skor'].mean():.1f}")
            m4.metric("Total data diindeks", info_data["total_digunakan"])

            kolom_tampil = ["skor", "judul", "perusahaan", "kota", "skema", "sumber", "alasan", "url"]
            st.dataframe(
                hasil[kolom_tampil],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "skor": st.column_config.ProgressColumn(
                        "Skor", format="%.1f", min_value=0, max_value=100
                    ),
                    "judul": "Judul Posisi",
                    "perusahaan": "Perusahaan",
                    "kota": "Kota",
                    "skema": "Skema",
                    "sumber": "Sumber",
                    "alasan": "Penjelasan",
                    "url": st.column_config.LinkColumn("Tautan", display_text="Buka ↗"),
                },
            )

            csv_bytes = hasil[kolom_tampil].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ Unduh hasil rekomendasi (CSV)",
                data=csv_bytes,
                file_name="rekomendasi_lowongan.csv",
                mime="text/csv",
            )

            st.markdown("#### Rincian Penjelasan Skor per Lowongan")
            for idx, r in hasil.iterrows():
                with st.expander(
                    f"#{idx + 1} · [{r['skor']:.1f}] {r['judul']} — {r['perusahaan']} ({r['kota']} | {r['skema']})"
                ):
                    c_a, c_b, c_c, c_d = st.columns(4)
                    c_a.metric("Skill (S · 40%)", f"{r['S']:.2f}")
                    c_b.metric("Pengalaman (E · 30%)", f"{r['E']:.2f}")
                    c_c.metric("Akademik (A · 20%)", f"{r['A']:.2f}")
                    c_d.metric("Preferensi (P · 10%)", f"{r['P']:.2f}")

                    st.write(f"**Skill cocok:** {', '.join(r['cocok']) or 'belum ada'}")
                    st.write(
                        f"**Skill belum dimiliki:** {', '.join(r['kurang']) or 'tidak ada yang terdeteksi'}"
                    )
                    st.caption(f"Sumber: {r['sumber']} · {r['alasan']}")
                    st.link_button("Buka lowongan", r["url"])

            # ---------------- SKILL GAP & ROADMAP ----------------
            st.divider()
            col_gap, col_tips = st.columns(2)
            with col_gap:
                st.subheader("🧭 Skill Gap & Roadmap Belajar")
                st.text(roadmap_belajar(hasil, n=5))
                gap_series = skill_gap(hasil, n=5)
                if not gap_series.empty:
                    fig, ax = plt.subplots(figsize=(6, 3.2))
                    gap_series.head(8).sort_values().plot.barh(ax=ax, color="#2563EB")
                    ax.set_title("Skill paling sering kurang (5 lowongan teratas)")
                    ax.set_xlabel("Jumlah lowongan")
                    ax.xaxis.get_major_locator().set_params(integer=True)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

            with col_tips:
                st.subheader("✉️ Tips Surat Lamaran")
                st.markdown(tips_lamaran(profil_aktif, hasil_teratas=hasil.head(1)))

    # ==========================================================
    # TAB 2: CHATBOT KARIER
    # ==========================================================
    with tab_chat:
        st.subheader("💬 Chatbot Karier (TF-IDF + Rule-Based Agent)")
        st.caption(
            "Agent memilih alat berdasarkan niat pertanyaan: mencari lowongan, cek skill gap, "
            "memberi tips surat lamaran, atau menjawab FAQ karier (bukan LLM). "
            "Chatbot memakai profil aktif dari tab **Rekomendasi & Roadmap**."
        )

        if "chat_messages" not in st.session_state:
            st.session_state["chat_messages"] = [
                {
                    "role": "assistant",
                    "content": (
                        "Halo! Saya **Career Matchmaker Agent**. Kamu bisa bertanya soal "
                        "rekomendasi lowongan, skill gap & roadmap, tips surat lamaran, CV, "
                        "wawancara, atau portofolio."
                    ),
                }
            ]

        contoh_tanya = [
            "Tips wawancara kerja?",
            "Carikan lowongan backend developer",
            "Skill apa yang kurang dan harus saya pelajari?",
            "Tips surat lamaran",
            "Bagaimana cara membuat CV yang baik?",
        ]
        st.write("**Contoh pertanyaan cepat:**")
        q_cols = st.columns(len(contoh_tanya))
        pertanyaan_cepat = None
        for idx, q_text in enumerate(contoh_tanya):
            if q_cols[idx].button(q_text, key=f"quick_q_{idx}", use_container_width=True):
                pertanyaan_cepat = q_text

        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_prompt = st.chat_input("Tulis pertanyaan karier kamu di sini...")
        prompt_aktif = pertanyaan_cepat or user_prompt
        if prompt_aktif:
            st.session_state["chat_messages"].append({"role": "user", "content": prompt_aktif})
            with st.chat_message("user"):
                st.markdown(prompt_aktif)

            jawaban = jawab_agent(
                prompt_aktif,
                st.session_state["profil_aktif"],
                jobs,
                model_sbert,
                matriks_sbert,
            )
            st.session_state["chat_messages"].append({"role": "assistant", "content": jawaban})
            with st.chat_message("assistant"):
                st.markdown(jawaban)

        if st.button("🗑️ Hapus riwayat chat"):
            st.session_state.pop("chat_messages", None)
            st.rerun()

    # ==========================================================
    # TAB 3: EKSPLORASI DATASET
    # ==========================================================
    with tab_eda:
        st.subheader("📊 Ringkasan & Eksplorasi Dataset Lowongan IT")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Lowongan semua bidang (Kalibrr)", info_data["total_semua_bidang"])
        k2.metric("Lowongan IT dipakai", info_data["total_digunakan"])
        k3.metric("Perusahaan unik", jobs["perusahaan"].nunique())
        k4.metric("Kota unik", jobs["kota"].replace("", pd.NA).dropna().nunique())

        g1, g2 = st.columns([1.3, 1])
        with g1:
            st.markdown("#### 15 Skill Paling Banyak Diminta")
            top_skills = jobs.explode("skills")["skills"].dropna().value_counts().head(15)
            if not top_skills.empty:
                fig, ax = plt.subplots(figsize=(7, 4.6))
                top_skills.sort_values().plot.barh(ax=ax, color="#0F766E")
                ax.set_xlabel("Jumlah lowongan")
                ax.set_title("15 Skill Paling Banyak Diminta")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Tidak ada data skill untuk ditampilkan.")

        with g2:
            st.markdown("#### Distribusi Skema Kerja")
            skema_cnt = jobs["skema"].value_counts()
            fig2, ax2 = plt.subplots(figsize=(5, 2.3))
            skema_cnt.plot.bar(ax=ax2, color="#6366F1", rot=0)
            ax2.set_ylabel("Jumlah")
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

            st.markdown("#### 10 Kota Terbanyak")
            kota_cnt = jobs["kota"].replace("", "Tidak diketahui").value_counts().head(10)
            fig3, ax3 = plt.subplots(figsize=(5, 2.9))
            kota_cnt.sort_values().plot.barh(ax=ax3, color="#D97706")
            ax3.set_xlabel("Jumlah")
            fig3.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

        st.divider()
        st.markdown("#### Daftar Lowongan")
        f1, f2, f3 = st.columns(3)
        with f1:
            cari_kata = st.text_input("Cari judul / perusahaan", placeholder="Contoh: Python")
        with f2:
            pilih_sumber = st.multiselect(
                "Filter sumber",
                options=sorted(jobs["sumber"].unique().tolist()),
                default=sorted(jobs["sumber"].unique().tolist()),
            )
        with f3:
            pilih_skema = st.multiselect(
                "Filter skema",
                options=sorted(jobs["skema"].unique().tolist()),
                default=sorted(jobs["skema"].unique().tolist()),
            )

        df_lihat = jobs[jobs["sumber"].isin(pilih_sumber) & jobs["skema"].isin(pilih_skema)].copy()
        if cari_kata.strip():
            mask = df_lihat["judul"].str.contains(
                cari_kata.strip(), case=False, regex=False
            ) | df_lihat["perusahaan"].str.contains(cari_kata.strip(), case=False, regex=False)
            df_lihat = df_lihat[mask]

        df_lihat["skills_str"] = df_lihat["skills"].map(lambda x: ", ".join(x))
        st.caption(f"Menampilkan {len(df_lihat)} dari {len(jobs)} lowongan.")
        st.dataframe(
            df_lihat[["judul", "perusahaan", "kota", "skema", "skills_str", "sumber", "url"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "judul": "Judul",
                "perusahaan": "Perusahaan",
                "kota": "Kota",
                "skema": "Skema",
                "skills_str": "Skill Terdeteksi",
                "sumber": "Sumber",
                "url": st.column_config.LinkColumn("Tautan", display_text="Buka ↗"),
            },
        )

    # ==========================================================
    # TAB 4: EVALUASI MODEL
    # ==========================================================
    with tab_eval:
        st.subheader("🧪 Evaluasi Model: Precision@5")
        st.markdown(
            "Lowongan dianggap relevan jika **judulnya** cocok dengan pola peran yang dicari "
            "(7 profil uji otomatis). Evaluasi hanya dijalankan pada **snapshot Kalibrr** agar "
            "konsisten dengan rancangan di notebook."
        )

        st.markdown(f"#### Hasil Acuan dari Notebook ({HASIL_ACUAN_NOTEBOOK['tanggal']})")
        df_acuan = pd.DataFrame(
            list(HASIL_ACUAN_NOTEBOOK["rata_rata"].items()),
            columns=["Model", "Rata-rata Precision@5"],
        )
        st.table(df_acuan)
        for poin in HASIL_ACUAN_NOTEBOOK["catatan"]:
            st.markdown(f"- {poin}")
        st.warning(f"**Keterbatasan:** {HASIL_ACUAN_NOTEBOOK['keterbatasan']}")

        st.divider()
        st.markdown("#### Jalankan Evaluasi Langsung")
        st.caption(
            "Model pembanding `all-MiniLM-L6-v2` dimuat hanya saat tombol di bawah ditekan "
            "agar pemakaian RAM awal tetap ringan di Streamlit Community Cloud."
        )
        if st.button("▶️ Jalankan Evaluasi Precision@5 Sekarang", type="primary"):
            tfidf_vec, m_tfidf = bangun_indeks_tfidf(jobs["teks_bersih"].tolist())
            model_en = muat_model_pembanding()
            m_en = hitung_matriks_pembanding(tuple(jobs["teks"].tolist()), model_en)
            df_ev, rata_ev = evaluasi_precision_at_k(
                jobs,
                tfidf_vec,
                m_tfidf,
                model_sbert,
                matriks_sbert,
                model_en,
                m_en,
                k=5,
            )
            contoh_kalimat = "Saya mencari magang sebagai frontend developer"
            tok_info = {
                MODEL_UTAMA.split("/")[-1]: model_sbert.tokenizer.tokenize(contoh_kalimat),
                MODEL_PEMBANDING.split("/")[-1]: model_en.tokenizer.tokenize(contoh_kalimat),
            }
            st.session_state["hasil_evaluasi"] = (df_ev, rata_ev, tok_info, contoh_kalimat)

        if "hasil_evaluasi" in st.session_state:
            df_ev, rata_ev, tok_info, contoh_kalimat = st.session_state["hasil_evaluasi"]
            if df_ev.empty:
                st.warning("Tidak ada lowongan Kalibrr pada dataset saat ini untuk dievaluasi.")
            else:
                st.dataframe(df_ev, use_container_width=True, hide_index=True)

                e1, e2, e3 = st.columns(3)
                e1.metric("TF-IDF", f"{rata_ev['TF-IDF']:.3f}")
                e2.metric("SBERT multilingual", f"{rata_ev['SBERT multilingual']:.3f}")
                e3.metric("all-MiniLM-L6-v2", f"{rata_ev['all-MiniLM-L6-v2']:.3f}")

                fig_ev, ax_ev = plt.subplots(figsize=(6.5, 3.6))
                rata_ev.plot.bar(
                    ax=ax_ev,
                    title="Rata-rata Precision@5",
                    ylim=(0, 1),
                    rot=0,
                    color=["#64748B", "#2563EB", "#F59E0B"],
                )
                for p in ax_ev.patches:
                    ax_ev.annotate(
                        f"{p.get_height():.3f}",
                        (p.get_x() + p.get_width() / 2.0, p.get_height()),
                        ha="center",
                        va="bottom",
                        fontsize=10,
                    )
                fig_ev.tight_layout()
                st.pyplot(fig_ev)
                plt.close(fig_ev)

                st.markdown("#### Contoh Tokenisasi Model Pre-trained")
                st.caption(f"Kalimat uji: *\"{contoh_kalimat}\"*")
                for nama_model, tokens in tok_info.items():
                    st.write(f"**{nama_model}**")
                    st.code(str(tokens), language="python")


if __name__ == "__main__":
    main()
