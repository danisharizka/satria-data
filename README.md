# PROCURE-GRAPH — Panduan Menjalankan Kode

## Struktur Folder

```
procuregraph/
├── data/
│   └── year-2026_part-00001.csv     ← taruh dataset di sini
├── output/                          ← semua output dibuat otomatis
│   ├── 01_eda/
│   ├── 02_normalisasi/
│   ├── 03_validasi_manual/
│   ├── 04_knowledge_graph/
│   ├── 05_analisis_teks/
│   └── 06_risk_final/
├── 01_eda_kualitas.py
├── 02_normalisasi_risiko.py
├── 03_validasi_manual.py
├── 04_knowledge_graph.py
├── 05_analisis_teks.py
├── 06_risk_final_cards.py
└── README.md
```

## Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn networkx openpyxl
```

## Cara Menjalankan (Urutan Wajib)

```bash
# Step 1: EDA & kualitas data
python 01_eda_kualitas.py

# Step 2: Normalisasi risiko per satker/lembaga/lokasi
python 02_normalisasi_risiko.py

# Step 3: Buat spreadsheet validasi manual
python 03_validasi_manual.py
# → Buka output/03_validasi_manual/sampel_validasi_manual.xlsx
# → Isi kolom: VALIDASI_MANUAL, CATATAN_VALIDATOR, SETUJU_NEMESIS
# → Simpan, lalu jalankan fungsi analisis_hasil_validasi() di skrip

# Step 4: Knowledge graph & network analysis (paling lama ~5-10 menit)
python 04_knowledge_graph.py

# Step 5: Analisis teks nama paket (TF-IDF)
python 05_analisis_teks.py

# Step 6: Skor final & explainable risk cards
python 06_risk_final_cards.py
```

## Output Penting untuk Esai

| File | Digunakan untuk |
|------|----------------|
| `01_eda/distribusi_label_nemesis.png` | Gambar distribusi label Nemesis di pendahuluan |
| `02_normalisasi/perbandingan_ranking_lembaga.png` | Bukti novelty: ranking absolut vs ternormalisasi |
| `03_validasi_manual/sampel_validasi_manual.xlsx` | Human-in-the-loop, isi manual |
| `04_knowledge_graph/knowledge_graph_subgraph.png` | Visualisasi knowledge graph |
| `04_knowledge_graph/scatter_centrality_risk.png` | Analisis jaringan |
| `05_analisis_teks/sinyal_merah.png` | Kata kunci berisiko |
| `06_risk_final/dashboard_prioritas_audit.png` | Hasil akhir untuk esai |
| `06_risk_final/explainable_risk_cards.xlsx` | Risk card per lembaga |

## Catatan Penting

- Kolom `tags.isInappropriate` dan `potensiPemborosan` adalah label dari Nemesis.
  Kode ini **tidak menjadikannya output final** — melainkan sebagai salah satu
  komponen sinyal awal yang kemudian divalidasi dan digabungkan dengan skor lain.
- Step 3 (validasi manual) adalah inti pembeda: kamu mengaudit Nemesis, bukan
  sekadar menggunakan outputnya.
- Step 4 (knowledge graph) bisa dibuka di Gephi menggunakan file .gexf untuk
  visualisasi yang lebih interaktif.
