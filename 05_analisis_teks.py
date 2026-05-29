"""
PROCURE-GRAPH - Step 5: Analisis Teks Nama Paket
=================================================
Tujuan:
- Ekstrak kata kunci dari kolom 'paket' dan 'uraianPekerjaan'
- Bandingkan kata kunci di paket berisiko vs tidak berisiko (TF-IDF)
- Temukan frasa/kata yang jadi 'sinyal merah' dalam nama paket
- Ini menambah dimensi teks yang tidak dimanfaatkan Nemesis secara eksplisit
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import os
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_PATH = "data/year-2026_merged.csv"
OUT_DIR   = "output/05_analisis_teks"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# ─── Preprocessing teks ───────────────────────────────────────────────────────
STOPWORDS_ID = {
    "dan", "atau", "untuk", "yang", "dari", "dalam", "dengan", "pada", "ke",
    "di", "oleh", "jasa", "barang", "belanja", "pengadaan", "kegiatan",
    "unit", "kerja", "serta", "atas", "adalah", "ini", "itu", "tidak",
    "akan", "bagi", "juga", "dapat", "telah", "sudah", "lebih", "per",
    "tahun", "anggaran", "the", "of", "and", "for", "paket", "no",
    "nomor", "sebagai", "pekerjaan", "tersebut", "secara", "pelaksanaan",
}

def preprocess(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS_ID and len(t) > 2]
    return " ".join(tokens)

df["paket_clean"] = df["paket"].apply(preprocess)
df["uraian_clean"] = df["uraianPekerjaan"].apply(preprocess)
df["text_gabung"] = df["paket_clean"] + " " + df["uraian_clean"]

# Split: berisiko vs tidak
df["is_risiko"] = df["tags.isInappropriate"].isin({"med", "high", "absurd"})
df_risiko    = df[df["is_risiko"]]
df_tidak     = df[~df["is_risiko"]]

print(f"Paket berisiko  : {len(df_risiko):,}")
print(f"Paket tidak risiko: {len(df_tidak):,}")

# ─── TF-IDF: Temukan kata khas di paket berisiko ─────────────────────────────
print("\nMenghitung TF-IDF...")

# Dua corpus: berisiko vs tidak
corpus_risiko = df_risiko["text_gabung"].tolist()
corpus_tidak  = df_tidak["text_gabung"].sample(
    n=min(len(df_risiko) * 3, len(df_tidak)), random_state=42
).tolist()

# TF-IDF per grup
def top_tfidf(corpus, top_n=30):
    tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X = tfidf.fit_transform(corpus)
    mean_scores = np.asarray(X.mean(axis=0)).flatten()
    terms = tfidf.get_feature_names_out()
    df_t = pd.DataFrame({"kata": terms, "skor": mean_scores})
    return df_t.nlargest(top_n, "skor")

tfidf_risiko = top_tfidf(corpus_risiko)
tfidf_tidak  = top_tfidf(corpus_tidak)

# Kata yang UNIK di paket berisiko (tidak muncul di top-30 tidak-risiko)
kata_tidak_set = set(tfidf_tidak["kata"])
sinyal_merah = tfidf_risiko[~tfidf_risiko["kata"].isin(kata_tidak_set)]

print("\nTop 20 'sinyal merah' — kata khas di paket berisiko:")
print(sinyal_merah.head(20).to_string(index=False))

# Simpan
sinyal_merah.to_csv(f"{OUT_DIR}/sinyal_merah_keywords.csv", index=False)
tfidf_risiko.to_csv(f"{OUT_DIR}/tfidf_paket_berisiko.csv", index=False)
tfidf_tidak.to_csv(f"{OUT_DIR}/tfidf_paket_tidak_risiko.csv", index=False)

# ─── Visualisasi: Side-by-side bar chart ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Kiri: Top kata di paket berisiko
top15_risiko = tfidf_risiko.head(15)
axes[0].barh(top15_risiko["kata"][::-1], top15_risiko["skor"][::-1], color="#E05C2A")
axes[0].set_title("Top Kata/Frasa\ndi Paket BERISIKO", fontweight="bold")
axes[0].set_xlabel("Skor TF-IDF rata-rata")

# Kanan: Top kata di paket tidak berisiko
top15_tidak = tfidf_tidak.head(15)
axes[1].barh(top15_tidak["kata"][::-1], top15_tidak["skor"][::-1], color="#2E5FA3")
axes[1].set_title("Top Kata/Frasa\ndi Paket TIDAK BERISIKO", fontweight="bold")
axes[1].set_xlabel("Skor TF-IDF rata-rata")

plt.suptitle("Perbandingan Kata Kunci: Paket Berisiko vs Tidak Berisiko\n"
             "Kata dengan skor tinggi = karakteristik khas grup tersebut",
             fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/tfidf_perbandingan.png", dpi=150)
plt.close()
print(f"\n  → Tersimpan: {OUT_DIR}/tfidf_perbandingan.png")

# ─── Visualisasi: Sinyal Merah ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
sm = sinyal_merah.head(20)
bars = ax.barh(sm["kata"][::-1], sm["skor"][::-1], color="#8B0000")
ax.set_title("'Sinyal Merah': Kata Khas Eksklusif di Paket Berisiko\n"
             "(tidak ditemukan di top-30 kata paket wajar)",
             fontweight="bold")
ax.set_xlabel("Skor TF-IDF")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/sinyal_merah.png", dpi=150)
plt.close()
print(f"  → Tersimpan: {OUT_DIR}/sinyal_merah.png")

# ─── Analisis per kategori risiko ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("KATA KHAS PER LEVEL RISIKO")
print("=" * 50)
for level in ["med", "high", "absurd"]:
    corpus = df[df["tags.isInappropriate"] == level]["text_gabung"].tolist()
    if len(corpus) < 5:
        continue
    try:
        top = top_tfidf(corpus, top_n=10)
        print(f"\n[{level.upper()}] Top 10 kata:")
        print(top["kata"].tolist())
    except Exception as e:
        print(f"  Skipped {level}: {e}")

print("\n✓ Step 5 selesai. Output di folder:", OUT_DIR)
