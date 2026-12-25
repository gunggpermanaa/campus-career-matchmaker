# Campus Career & Internship Matchmaker Agent 🎓

Aplikasi **Streamlit** untuk membantu mahasiswa mencocokkan profil akademik, skill, pengalaman, dan CV (PDF) dengan lowongan IT di Indonesia secara *explainable* (dapat dijelaskan), dilengkapi analisis **skill gap & roadmap belajar**, **career chatbot**, **eksplorasi dataset**, serta **evaluasi Precision@5**.

Proyek ini dikonversi dari notebook Google Colab `UAS_agung_permana_1237050093_FIX_FINAL.ipynb` agar siap di-push ke GitHub dan di-deploy di **Streamlit Community Cloud**.

---

## ✨ Fitur Utama

1. **Rekomendasi Lowongan yang Dapat Dijelaskan (`Score = 0.4·S + 0.3·E + 0.2·A + 0.1·P`)**
   - **`S` (Skill · 40%)**: 50% cakupan skill berbasis kamus + 50% kemiripan semantik (`paraphrase-multilingual-MiniLM-L12-v2`).
   - **`E` (Pengalaman · 30%)**: bernilai `1.0` jika level kandidat mencukupi, turun `0.5` per tingkat kekurangan.
   - **`A` (Akademik · 20%)**: 50% kecocokan jenjang pendidikan + 50% kemiripan semantik mata kuliah & pengalaman.
   - **`P` (Preferensi · 10%)**: rata-rata kecocokan kota/WFH dan skema kerja (`Onsite`, `Hybrid`, `WFH`).
   - Hasil dapat diunduh sebagai file **CSV**.
2. **Upload CV / Transkrip / Portofolio (PDF)**
   - Mengekstrak teks PDF langsung di memori menggunakan `pymupdf` (tidak menyimpan file ke disk) dan mendeteksi skill otomatis.
   - Mendeteksi PDF hasil scan (tanpa lapisan teks) dan menampilkan peringatan.
3. **Skill Gap & Roadmap Belajar + Tips Surat Lamaran**
   - Menampilkan skill teknis yang paling sering belum dimiliki pada 5 lowongan teratas beserta grafik dan saran belajar.
   - Membuat tips surat lamaran yang dipersonalisasi untuk lowongan dengan skor tertinggi.
4. **Chatbot Karier (TF-IDF + Rule-Based Agent)**
   - Menjawab pertanyaan seputar rekomendasi lowongan, skill gap, tips surat lamaran, serta FAQ karier (CV, wawancara, portofolio, magang, frontend vs backend, data analyst, email lamaran).
5. **Eksplorasi Dataset & Evaluasi Model (Precision@5)**
   - Visualisasi 15 skill paling banyak diminta, distribusi skema kerja, dan 10 kota terbanyak.
   - Perbandingan **Precision@5** antara `SBERT multilingual`, `TF-IDF`, dan `all-MiniLM-L6-v2` (*lazy-loaded* agar hemat RAM saat startup di Streamlit Cloud).

---

## 📁 Struktur Folder

```text
campus-career-matchmaker/
├── app.py                              # Entry point aplikasi Streamlit
├── career_agent/
│   ├── __init__.py
│   ├── config.py                       # Konstanta, URL dataset, kamus skill, FAQ, profil default, data uji
│   ├── data_loader.py                  # Loader snapshot Kalibrr, remote API (Jobicy/Himalayas), Jooble API
│   ├── nlp.py                          # Pembersihan HTML, preprocessing, ekstraksi skill, parser PDF
│   ├── matcher.py                      # Embedding SBERT/TF-IDF, matching, skill gap, roadmap, evaluasi
│   └── chatbot.py                      # Tips surat lamaran & chatbot berbasis aturan + TF-IDF
├── notebooks/
│   └── UAS_agung_permana_1237050093_FIX_FINAL.ipynb   # Notebook Colab asli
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
  - Data **tidak** disertakan di repositori ini karena repositori sumber tidak mencantumkan lisensi; aplikasi mengambilnya langsung dari URL sumber saat dijalankan (dan di-cache di memori).
  - Gunakan untuk keperluan akademik dan selalu cantumkan sumbernya.
  - Karena berupa *snapshot*, tautan lowongan dapat menjadi tidak aktif seiring waktu.
- **Sumber tambahan (opsional):**
  - Lowongan *remote* terbaru dari API publik **Jobicy** dan **Himalayas** (dapat diaktifkan dari sidebar).
  - **Jooble API Indonesia** (memerlukan API key `JOOBLE_KEY` dari https://id.jooble.org/api/about).

---

## 🧪 Ringkasan Evaluasi (Notebook · 25 Desember 2026)

| Model | Rata-rata Precision@5 |
|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` (utama) | **0,800** |
| TF-IDF (baseline) | 0,714 |
| `all-MiniLM-L6-v2` (pembanding) | 0,714 |

**Keterbatasan:** evaluasi memakai 7 kueri uji dengan label relevansi otomatis berdasarkan judul lowongan (bukan penilaian manusia); bobot skor `0.4/0.3/0.2/0.1` merupakan asumsi awal yang belum diuji secara empiris; skor adalah indeks pengurutan dan bukan peluang diterima kerja.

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
   > `requirements.txt` menggunakan build **PyTorch CPU** agar instalasi lebih ringan dan cepat. Jika Anda memiliki GPU NVIDIA lokal, Anda dapat menghapus baris `--extra-index-url` di bagian atas `requirements.txt`.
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
4. *(Opsional)* Jika ingin mengaktifkan **Jooble API**, buka **App Settings → Secrets**, lalu tambahkan:
   ```toml
   JOOBLE_KEY = "api_key_jooble_anda"
   ```
5. Klik **Deploy!** — saat pertama kali dijalankan, Streamlit akan mengunduh dependensi dan model Hugging Face (`paraphrase-multilingual-MiniLM-L12-v2`, ~471 MB). Model pembanding (`all-MiniLM-L6-v2`) hanya dimuat saat Anda menekan tombol evaluasi di tab **Evaluasi Model** agar RAM tetap ringan.

---

## 👨‍💻 Pembuat

- **Agung Permana** — NIM `1237050093`
