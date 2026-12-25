# Campus Career & Internship Matchmaker Agent 🎓

**Campus Career & Internship Matchmaker Agent** adalah aplikasi web interaktif berbasis **Streamlit** dan **Natural Language Processing (NLP)** yang membantu mahasiswa maupun *fresh graduate* di bidang IT menemukan rekomendasi lowongan kerja dan magang yang paling relevan dengan profil mereka—lengkap dengan **penjelasan alasan skor**, **analisis skill gap & roadmap belajar**, **ekstraksi CV PDF**, serta **chatbot karier**.

Proyek ini dikonversi dari notebook Google Colab `UAS_agung_permana_1237050093_FIX_FINAL.ipynb` menjadi web app modular yang siap disimpan di GitHub dan di-deploy ke **Streamlit Community Cloud**.

---

## 📌 Tentang Proyek & Web App

### Latar Belakang & Masalah yang Dipecahkan
Mahasiswa sering kesulitan memilih lowongan magang atau kerja IT yang benar-benar sesuai dengan kemampuan saat ini. Banyak portal kerja hanya mencocokkan kata kunci sederhana tanpa menjelaskan:
- *mengapa* suatu lowongan direkomendasikan,
- *skill apa saja* yang sudah cocok maupun yang masih kurang,
- *apa prioritas skill* yang sebaiknya dipelajari lebih dulu untuk meningkatkan kesiapan melamar.

### Solusi yang Ditawarkan
Web app ini menggabungkan **ekstraksi skill berbasis kamus (55 skill IT & *soft skill* beserta aliasnya)** dengan **kemiripan semantik lintas bahasa (`Sentence-BERT multilingual`)** untuk mencocokkan profil mahasiswa (skill, pengalaman, mata kuliah, minat, level, jenjang pendidikan, kota, skema kerja, hingga isi CV PDF) terhadap lowongan IT di Indonesia.

Setiap hasil rekomendasi bersifat ***explainable*** (dapat dijelaskan) melalui rincian komponen skor, daftar skill yang cocok/kurang, catatan kesenjangan level atau lokasi, roadmap belajar dari 5 lowongan teratas, serta tips menulis surat lamaran.

### Target Pengguna
- **Mahasiswa tingkat akhir / pencari magang** yang ingin memetakan kecocokan profil kuliah dengan kebutuhan industri.
- **Fresh graduate IT** yang ingin mengidentifikasi *skill gap* dan menyusun strategi lamaran kerja.
- **Penguji / reviewer akademik** yang ingin mencoba demo interaktif, melihat eksplorasi dataset, dan memeriksa evaluasi model `Precision@5`.

---

## 🏗️ Arsitektur & Cara Kerja Sistem

```mermaid
flowchart LR
    A["Input Pengguna<br/>(Form Profil + CV PDF Opsional)"] --> B["Preprocessing &<br/>Ekstraksi Skill (55 Kamus)"]
    C["Dataset Lowongan<br/>(Kalibrr Snapshot + Opsional Remote/Jooble)"] --> B
    B --> D["Embedding Semantik<br/>(SBERT Multilingual)"]
    B --> E["Pencocokan Aturan<br/>(Skill, Level, Pendidikan, Kota, Skema)"]
    D --> F["Scoring Explainable<br/>0.4S + 0.3E + 0.2A + 0.1P"]
    E --> F
    F --> G["Rekomendasi + Penjelasan + CSV"]
    F --> H["Skill Gap, Roadmap & Tips Lamaran"]
    F --> I["Career Chatbot<br/>(Rule-Based + TF-IDF FAQ)"]
```

### Rumus Skor Kecocokan
$$Score = 0.4S + 0.3E + 0.2A + 0.1P$$

| Komponen | Bobot | Arti | Cara Perhitungan |
|---|---|---|---|
| **S** (Skill) | 40% | Kecocokan kemampuan teknis & semantik | 50% cakupan skill + 50% *cosine similarity* SBERT |
| **E** (Pengalaman) | 30% | Kesesuaian level pengalaman | `1.0` jika cukup; berkurang `0.5` per tingkat kekurangan |
| **A** (Akademik) | 20% | Kesesuaian pendidikan & latar kuliah | 50% syarat pendidikan + 50% kemiripan mata kuliah & pengalaman |
| **P** (Preferensi) | 10% | Kecocokan lokasi & pola kerja | Rata-rata kecocokan kota/WFH dan skema (`Onsite`/`Hybrid`/`WFH`) |

> **Penting:** Skor (`0–100`) adalah **indeks untuk mengurutkan rekomendasi**, bukan peluang diterima kerja. Bobot komponen di atas merupakan asumsi awal yang masih dapat diuji dan disesuaikan.

---

## 🖥️ Panduan Tampilan & Fitur Web App

Aplikasi memiliki **Sidebar Pengaturan** dan **4 Tab Utama**:

### Sidebar: Pengaturan Dataset & Info Model
- Filter untuk menampilkan hanya lowongan yang masih dibuka (dengan *fallback* otomatis ke data historis jika lowongan aktif kurang dari 20).
- Opsi mengaktifkan tambahan lowongan *remote* terbaru dari **Jobicy** & **Himalayas**.
- Opsi mengaktifkan tambahan lowongan Indonesia dari **Jooble API** (otomatis aktif jika `JOOBLE_KEY` tersedia di Streamlit Secrets / environment variable).
- Tombol **Muat ulang dataset & cache** untuk menyegarkan data.
- Ringkasan model, rumus skor, dan tautan sumber dataset.

### Tab 1 — 🎯 Rekomendasi & Roadmap
- **Form profil kandidat** (skill, pengalaman/proyek, mata kuliah, minat karier, level, jenjang pendidikan, kota preferensi, skema kerja) dan **filter judul/regex opsional**.
- **Upload CV / Transkrip / Portofolio (PDF):** diproses langsung di memori dengan `pymupdf` tanpa menyimpan file ke disk. Sistem otomatis mendeteksi skill tambahan dari PDF dan memberi peringatan jika PDF merupakan hasil *scan* tanpa teks.
- **Tabel rekomendasi interaktif** dengan progress bar skor, tautan langsung ke lowongan, dan tombol **Unduh CSV**.
- **Rincian penjelasan per lowongan** (*expander*): menampilkan nilai `S`, `E`, `A`, `P`, skill cocok, skill yang belum dimiliki, serta alasan tertulis.
- **Skill Gap & Roadmap Belajar:** grafik batang horizontal dan daftar prioritas skill teknis yang paling sering kurang dari 5 lowongan teratas.
- **Tips Surat Lamaran:** saran penulisan surat lamaran yang disesuaikan dengan lowongan skor tertinggi.

### Tab 2 — 💬 Chatbot Karier
- Menggunakan **agent berbasis aturan** + **TF-IDF & Cosine Similarity** (bukan LLM) yang otomatis terhubung dengan profil aktif dan CV pada Tab 1.
- Mampu merespons tiga jenis alat + FAQ:
  - **Tips surat lamaran** (*"Tips surat lamaran"*)
  - **Pencarian lowongan** berdasarkan peran (*"Carikan lowongan backend developer"*)
  - **Analisis skill gap & roadmap** (*"Skill apa yang kurang dan harus saya pelajari?"*)
  - **FAQ karier** (CV, wawancara, portofolio, magang tanpa pengalaman, frontend vs backend, skill data analyst, email lamaran)
- Dilengkapi **tombol pertanyaan cepat** dan tombol **hapus riwayat chat**.

### Tab 3 — 📊 Eksplorasi Dataset
- Ringkasan metrik: total lowongan semua bidang, lowongan IT yang dipakai, jumlah perusahaan unik, dan kota unik.
- Visualisasi **15 skill paling banyak diminta**, **distribusi skema kerja**, dan **10 kota terbanyak**.
- Tabel lowongan lengkap yang dapat dicari dan difilter berdasarkan judul/perusahaan, sumber data, dan skema kerja.

### Tab 4 — 🧪 Evaluasi Model
- Menampilkan **hasil acuan dari notebook** (25 Desember 2026) beserta analisis dan keterbatasannya.
- Tombol **Jalankan Evaluasi Precision@5 Sekarang** yang membandingkan `TF-IDF`, `SBERT multilingual`, dan `all-MiniLM-L6-v2` pada snapshot Kalibrr. Model pembanding dimuat secara *lazy* (hanya saat tombol ditekan) agar hemat RAM di Streamlit Community Cloud.
- Menampilkan **contoh tokenisasi** kedua model *pre-trained* pada kalimat bahasa Indonesia untuk memperlihatkan perbedaan pemecahan subkata (*subword*).

---

## 🛠️ Teknologi yang Digunakan

| Kategori | Pustaka / Teknologi | Kegunaan |
|---|---|---|
| **Web App / UI** | `streamlit` | Antarmuka web interaktif, caching, secrets, dan deployment |
| **NLP & Embedding** | `sentence-transformers`, `torch` (CPU) | Model `paraphrase-multilingual-MiniLM-L12-v2` & `all-MiniLM-L6-v2` |
| **Baseline & Chatbot** | `scikit-learn` | `TfidfVectorizer` dan `cosine_similarity` |
| **Data & Visualisasi** | `pandas`, `numpy`, `matplotlib` | Pengolahan dataset lowongan dan grafik analitik |
| **PDF Parsing** | `pymupdf` | Ekstraksi teks CV/transkrip PDF langsung di memori |
| **HTTP Client** | `requests` | Pengambilan dataset Kalibrr serta API opsional |

---

## 📁 Struktur Folder

```text
campus-career-matchmaker/
├── app.py                              # Entry point aplikasi Streamlit (UI & alur utama)
├── career_agent/
│   ├── __init__.py
│   ├── config.py                       # Konstanta, URL dataset, kamus 55 skill, FAQ, profil default, data uji
│   ├── data_loader.py                  # Loader snapshot Kalibrr, remote API (Jobicy/Himalayas), Jooble API
│   ├── nlp.py                          # Pembersihan HTML, preprocessing, ekstraksi skill, parser PDF
│   ├── matcher.py                      # Embedding SBERT/TF-IDF, matching, skill gap, roadmap, evaluasi
│   └── chatbot.py                      # Tips surat lamaran & chatbot berbasis aturan + TF-IDF
├── notebooks/
│   └── UAS_agung_permana_1237050093_FIX_FINAL.ipynb   # Notebook Google Colab asli
├── .streamlit/
│   ├── config.toml                     # Tema & konfigurasi Streamlit
│   └── secrets.toml.example            # Contoh file secret untuk JOOBLE_KEY
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📊 Sumber Data & Catatan Lisensi

- **Sumber utama:** snapshot lowongan **Kalibrr Indonesia (30 November 2026)** dari repositori [patrichmoratti/it-job-mining](https://github.com/patrichmoratti/it-job-mining).
  - Data **tidak** disertakan di repositori ini karena repositori sumber tidak mencantumkan lisensi; aplikasi mengambilnya langsung dari URL sumber saat dijalankan dan menyimpannya di cache sementara.
  - Digunakan untuk keperluan akademik dengan selalu mencantumkan sumber.
  - Karena berupa *snapshot*, tautan lowongan dapat menjadi tidak aktif seiring waktu.
- **Sumber tambahan (opsional):**
  - Lowongan *remote* terbaru dari API publik **Jobicy** dan **Himalayas** (sebagian besar berbahasa Inggris; cek syarat lokasi pelamar).
  - **Jooble API Indonesia** (memerlukan API key `JOOBLE_KEY` dari https://id.jooble.org/api/about). Jooble hanya menyediakan cuplikan deskripsi tanpa info level/pendidikan.

---

## 🧪 Ringkasan Evaluasi (Notebook · 25 Desember 2026)

| Model | Rata-rata Precision@5 |
|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` (utama) | **0,800** |
| TF-IDF (baseline) | 0,714 |
| `all-MiniLM-L6-v2` (pembanding) | 0,714 |

**Analisis singkat:**
- **SBERT multilingual** meraih rata-rata tertinggi sehingga dipakai sebagai model utama. Dibanding TF-IDF, skornya lebih tinggi pada *Backend*, *Data analyst*, *Mobile*, dan *Network*; sama pada *Frontend* dan *QA*; serta lebih rendah pada *IT support*.
- **`all-MiniLM-L6-v2`** setara dengan TF-IDF, terutama karena skor *Network engineer* hanya `0,2` (dugaan: model ini terutama dilatih untuk bahasa Inggris).
- ***IT support*** masih rendah pada ketiga model (`0,2–0,4`), dan ***Mobile developer*** hanya memiliki 4 lowongan relevan pada snapshot sehingga `Precision@5` maksimalnya `0,8`.

**Keterbatasan:** evaluasi memakai 7 kueri uji dengan label relevansi otomatis berdasarkan judul lowongan (bukan penilaian manusia); bobot skor `0.4/0.3/0.2/0.1` belum diuji secara empiris; sebagian lowongan non-programmer masih masuk kategori IT; dan chatbot bersifat *rule-based* + FAQ TF-IDF (bukan LLM generatif).

---

## 💻 Menjalankan Secara Lokal

1. **Clone repositori ini**
   ```bash
   git clone https://github.com/<username>/<nama-repo>.git
   cd <nama-repo>
   ```
2. **Buat dan aktifkan virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. **Install dependensi**
   ```bash
   pip install -r requirements.txt
   ```
   > `requirements.txt` menggunakan build **PyTorch CPU** agar instalasi lebih ringan dan cepat. Jika Anda memiliki GPU NVIDIA lokal, hapus baris `--extra-index-url` di bagian atas `requirements.txt`.
4. **(Opsional) Konfigurasi Jooble API key**
   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```
   Lalu isi nilai `JOOBLE_KEY` pada file `.streamlit/secrets.toml`.
5. **Jalankan aplikasi Streamlit**
   ```bash
   streamlit run app.py
   ```

---

## 🚀 Deploy ke Streamlit Community Cloud

1. **Push folder ini ke GitHub repository** (pastikan `.streamlit/secrets.toml` tidak ikut ter-commit karena sudah masuk `.gitignore`):
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Streamlit Campus Career Matchmaker"
   git branch -M main
   git remote add origin https://github.com/<username>/<nama-repo>.git
   git push -u origin main
   ```
2. Buka **[share.streamlit.io](https://share.streamlit.io)** dan login dengan akun GitHub.
3. Klik **Create app** → pilih repositori Anda, branch `main`, dan **Main file path**: `app.py`.
4. *(Opsional)* Untuk mengaktifkan **Jooble API**, buka **App Settings → Secrets**, lalu tambahkan:
   ```toml
   JOOBLE_KEY = "api_key_jooble_anda"
   ```
5. Klik **Deploy!** — pada proses awal, Streamlit akan mengunduh dependensi serta model Hugging Face (`paraphrase-multilingual-MiniLM-L12-v2`, ~471 MB). Model pembanding (`all-MiniLM-L6-v2`) hanya dimuat saat evaluasi dijalankan di Tab 4 agar RAM awal tetap ringan.

---

## 👨‍💻 Pembuat

- **Agung Permana** — NIM `1237050093`
