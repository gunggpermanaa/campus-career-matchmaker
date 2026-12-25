"""Konstanta, URL dataset, kamus skill, FAQ, dan data uji evaluasi."""

URL_DATA_KALIBRR = (
    "https://raw.githubusercontent.com/patrichmoratti/it-job-mining/"
    "3abd76e505d80841ad3adc66586d73acff132ee7/data/raw/kalibrr_20261130.json"
)

TANGGAL_SNAPSHOT_LABEL = "30 Nov 2026"
MIN_LOWONGAN_AKTIF = 20

MODEL_UTAMA = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_PEMBANDING = "sentence-transformers/all-MiniLM-L6-v2"

POLA_IT = (
    r"\b(?:developer|programmer|software|backend|back[- ]end|frontend|front[- ]end|full[- ]?stack|"
    r"data (?:analyst|engineer|scientist)|machine learning|ai engineer|devops|cyber ?security|"
    r"network engineer|system analyst|it support|ui/ux|android|ios|qa engineer|database)\b"
)

POLA_BUKAN_IT = r"\b(?:admin|sales|marketing|teacher|guru|pengajar)\b"

PENDIDIKAN = {
    200: "SMA/SMK",
    350: "Vokasi",
    450: "D3",
    550: "S1",
    650: "S2",
}

LEVEL_MAP = {
    "Magang": 100,
    "Entry/Junior": 200,
    "Associate": 300,
}

PENDIDIKAN_MAP = {
    "SMA/SMK": 200,
    "Vokasi": 350,
    "D3": 450,
    "S1": 550,
    "S2": 650,
}

SKEMA_OPSI = ["Onsite", "Hybrid", "WFH"]

SOFT_SKILLS = {"Komunikasi", "Kerja Tim", "Problem Solving"}

KAMUS_SKILL = {
    "Python": ["python"],
    "Java": ["java"],
    "JavaScript": ["javascript"],
    "TypeScript": ["typescript"],
    "PHP": ["php"],
    "Golang": ["golang"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift"],
    "C#": ["c#"],
    "C++": [r"c\+\+"],
    "Dart/Flutter": ["flutter", "dart"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "React": ["react", r"react\.?js"],
    "Vue": ["vue", r"vue\.?js"],
    "Angular": ["angular"],
    "Node.js": [r"node\.?js"],
    "Laravel": ["laravel"],
    "Spring Boot": ["spring ?boot"],
    ".NET": [r"\.net", r"asp\.net"],
    "Django": ["django"],
    "REST API": ["rest ?api", "restful"],
    "SQL": ["sql"],
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb"],
    "Oracle": ["oracle"],
    "Git": ["git", "github", "gitlab"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes"],
    "CI/CD": ["ci/cd", "jenkins"],
    "Linux": ["linux"],
    "AWS": ["aws", "amazon web services"],
    "GCP": ["gcp", "google cloud"],
    "Azure": ["azure"],
    "Jaringan": ["networking", "jaringan komputer", "ccna", "mikrotik", "tcp/ip"],
    "Keamanan Siber": [
        "cyber ?security",
        "keamanan siber",
        "network security",
        r"penetration test\w*",
    ],
    "Machine Learning": ["machine learning"],
    "NLP": ["nlp", "natural language processing"],
    "LLM": ["llm", "generative ai", "gen ?ai"],
    "Analisis Data": [r"data analy\w+", "analisis data", "analisa data"],
    "Excel": ["excel"],
    "Power BI": ["power ?bi"],
    "Tableau": ["tableau"],
    "ETL": ["etl"],
    "UI/UX": ["ui/ux", "figma"],
    "Android": ["android"],
    "iOS": ["ios"],
    "Testing/QA": ["quality assurance", r"software test\w*", "selenium", "qa"],
    "SAP": ["sap"],
    "Odoo": ["odoo"],
    "Agile/Scrum": ["agile", "scrum"],
    "Komunikasi": ["communication", "komunikasi", "komunikatif"],
    "Kerja Tim": ["teamwork", "kerja ?sama", "team player"],
    "Problem Solving": ["problem[- ]solving", "pemecahan masalah"],
}

PROFIL_DEFAULT = {
    "nama": "Contoh Mahasiswa",
    "skills": ["JavaScript", "React", "HTML", "CSS", "Laravel", "Spring Boot", "MySQL", "Git"],
    "pengalaman": "Membuat aplikasi web dan mobile untuk tugas kuliah, pengurus himpunan mahasiswa.",
    "mata_kuliah": "Pemrograman Web, Basis Data, Rekayasa Perangkat Lunak, Pemrograman Mobile",
    "minat": "Frontend atau Full Stack Developer",
    "level": 100,
    "pendidikan": 550,
    "kota": ["Jakarta", "Bandung", "Yogyakarta"],
    "skema": ["Onsite", "Hybrid", "WFH"],
}

FAQ_KARIER = [
    (
        "bagaimana cara membuat cv yang baik",
        "Buat CV 1-2 halaman, mudah dibaca ATS, tonjolkan proyek, teknologi, dan hasil yang terukur.",
    ),
    (
        "tips persiapan wawancara interview kerja",
        "Pelajari perusahaan, latih menjelaskan proyek dengan metode STAR, dan ulangi dasar teknis sesuai posisi.",
    ),
    (
        "apa isi portofolio programmer",
        "Tampilkan 2-4 proyek terbaik di GitHub dengan README, tangkapan layar, dan tautan demo.",
    ),
    (
        "bagaimana mencari magang tanpa pengalaman",
        "Andalkan proyek kuliah, organisasi, dan proyek pribadi. Lamar posisi yang terbuka untuk mahasiswa atau fresh graduate.",
    ),
    (
        "apa beda frontend dan backend",
        "Frontend mengurus tampilan yang dipakai pengguna. Backend mengurus logika server, API, dan basis data.",
    ),
    (
        "skill apa untuk data analyst",
        "Umumnya SQL, Excel, Python, visualisasi (Power BI atau Tableau), dan statistik dasar.",
    ),
    (
        "bagaimana menulis email lamaran kerja",
        "Tulis subjek yang jelas, sebut posisi, jelaskan singkat kecocokanmu, lalu lampirkan CV.",
    ),
]

UJI_EVALUASI = [
    ("Frontend developer React JavaScript HTML CSS", r"front|react|web|full"),
    (
        "Backend developer Java Spring Boot Golang REST API database",
        r"back|java|golang|go developer|full|software eng",
    ),
    (
        "Data analyst SQL Python Excel Power BI dashboard",
        r"data|bi developer|business intelligence",
    ),
    ("Mobile developer Android Kotlin Flutter", r"android|mobile|flutter|ios"),
    (
        "Network engineer jaringan Cisco Mikrotik server Linux",
        r"network|infra|system eng|jaringan",
    ),
    ("Quality assurance software testing automation", r"qa|quality|test"),
    ("IT support troubleshooting hardware software", r"support|technician|helpdesk|it staff"),
]

HASIL_ACUAN_NOTEBOOK = {
    "tanggal": "25 Desember 2026",
    "rata_rata": {
        "SBERT multilingual": 0.800,
        "TF-IDF": 0.714,
        "all-MiniLM-L6-v2": 0.714,
    },
    "catatan": [
        "**SBERT multilingual memperoleh rata-rata tertinggi (0,800)** sehingga dipakai sebagai model utama. Dibanding TF-IDF, skornya lebih tinggi pada Backend, Data analyst, Mobile, dan Network; sama pada Frontend dan QA; serta lebih rendah pada IT support.",
        "**all-MiniLM-L6-v2** setara TF-IDF (0,714), terutama karena skor Network engineer hanya 0,2. Salah satu dugaan penyebabnya, model ini terutama dilatih untuk bahasa Inggris.",
        "**IT support** masih rendah pada ketiga model (0,2 sampai 0,4).",
        "**Mobile developer** hanya memiliki 4 lowongan relevan pada snapshot Kalibrr, sehingga Precision@5 maksimalnya adalah 0,8.",
    ],
    "keterbatasan": (
        "Hanya menggunakan 7 kueri uji; label relevansi otomatis dari judul (bukan penilaian manusia); "
        "bobot skor belum diuji secara empiris; data berupa snapshot sehingga tautan bisa tidak aktif "
        "dan angka dapat berubah bila dijalankan pada tanggal berbeda; sebagian lowongan non-programmer "
        "masih masuk kategori IT."
    ),
}
