"""
PROCURE-GRAPH - Step 1: EDA & Kualitas Data
============================================
Tujuan:
- Kenali struktur dataset
- Cek kualitas data (null, duplikat, outlier pagu)
- Distribusi dasar: metode, jenis, ownerType, sumberDana
- Distribusi label Nemesis (tags.isInappropriate) — diperlakukan sebagai SINYAL AWAL, bukan kebenaran final
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

# ─── Config ─────────────────────────────────────────────────────────────────
DATA_PATH = "data/year-2026_merged.csv"
OUT_DIR   = "output/01_eda"
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="Blues_r")

# ─── Load ────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"Dataset: {df.shape[0]:,} baris × {df.shape[1]} kolom\n")

# ─── 1. Kualitas Data ────────────────────────────────────────────────────────
print("=" * 50)
print("1. KUALITAS DATA")
print("=" * 50)

# Null
null_counts = df.isnull().sum()
null_pct    = (null_counts / len(df) * 100).round(2)
quality = pd.DataFrame({"null_count": null_counts, "null_pct": null_pct})
quality = quality[quality["null_count"] > 0]
print("\nKolom dengan nilai null:")
print(quality.to_string())

# Duplikat paket
dup_paket = df.duplicated(subset=["paket"]).sum()
print(f"\nDuplikat nama paket : {dup_paket:,} ({dup_paket/len(df)*100:.1f}%)")

# Pagu anomali
pagu_zero = (df["pagu"] == 0).sum()
pagu_neg  = (df["pagu"] < 0).sum()
pagu_tiny = (df["pagu"] < 1_000).sum()
print(f"Pagu = 0            : {pagu_zero:,}")
print(f"Pagu < 0            : {pagu_neg:,}")
print(f"Pagu < Rp1.000      : {pagu_tiny:,}")

# ─── 2. Statistik Pagu ───────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("2. DISTRIBUSI PAGU ANGGARAN")
print("=" * 50)
print(df["pagu"].describe().apply(lambda x: f"Rp {x:,.0f}"))

# Histogram pagu (log scale)
fig, ax = plt.subplots(figsize=(9, 4))
log_pagu = np.log10(df[df["pagu"] > 0]["pagu"])
ax.hist(log_pagu, bins=60, color="#2E5FA3", edgecolor="white", linewidth=0.4)
ax.set_xlabel("log₁₀(Pagu Anggaran)")
ax.set_ylabel("Jumlah Paket")
ax.set_title("Distribusi Pagu Anggaran (log scale)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f"Rp{10**x:,.0f}"))
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/distribusi_pagu.png", dpi=150)
plt.close()
print(f"  → Tersimpan: {OUT_DIR}/distribusi_pagu.png")

# ─── 3. Distribusi Variabel Kategorik ────────────────────────────────────────
print("\n" + "=" * 50)
print("3. DISTRIBUSI VARIABEL KATEGORIK")
print("=" * 50)

cat_cols = {
    "metode"        : "Metode Pengadaan",
    "jenisPengadaan": "Jenis Pengadaan",
    "ownerType"     : "Tipe Pemilik",
    "sumberDana"    : "Sumber Dana",
}

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()
for i, (col, label) in enumerate(cat_cols.items()):
    vc = df[col].value_counts().head(10)
    axes[i].barh(vc.index[::-1], vc.values[::-1], color="#2E5FA3")
    axes[i].set_title(label, fontsize=11, fontweight="bold")
    axes[i].set_xlabel("Jumlah Paket")
    for j, v in enumerate(vc.values[::-1]):
        axes[i].text(v + 50, j, f"{v:,}", va="center", fontsize=8)
plt.suptitle("Distribusi Variabel Kategorik Dataset Pengadaan 2026",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/distribusi_kategorik.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  → Tersimpan: {OUT_DIR}/distribusi_kategorik.png")

# ─── 4. Distribusi Label Nemesis (Sinyal Awal) ───────────────────────────────
print("\n" + "=" * 50)
print("4. DISTRIBUSI LABEL NEMESIS (SINYAL AWAL)")
print("=" * 50)

RISK_ORDER  = ["low", "med", "high", "absurd"]
RISK_COLORS = {"low": "#A8C8E8", "med": "#F5A623", "high": "#E05C2A", "absurd": "#8B0000"}

vc_risk = df["tags.isInappropriate"].value_counts().reindex(RISK_ORDER, fill_value=0)
print(vc_risk.to_string())
print(f"\nTotal non-low (med+high+absurd): {vc_risk[['med','high','absurd']].sum():,} "
      f"({vc_risk[['med','high','absurd']].sum()/len(df)*100:.1f}%)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Bar chart
bars = ax1.bar(RISK_ORDER,
               [vc_risk[r] for r in RISK_ORDER],
               color=[RISK_COLORS[r] for r in RISK_ORDER],
               edgecolor="white", linewidth=0.5)
for bar, r in zip(bars, RISK_ORDER):
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 50,
             f"{vc_risk[r]:,}", ha="center", va="bottom", fontsize=9)
ax1.set_title("Distribusi Label Risiko Nemesis", fontweight="bold")
ax1.set_ylabel("Jumlah Paket")

# Pie chart
wedge_sizes = [vc_risk[r] for r in RISK_ORDER]
wedge_colors = [RISK_COLORS[r] for r in RISK_ORDER]
ax2.pie(wedge_sizes, labels=RISK_ORDER, colors=wedge_colors,
        autopct="%1.1f%%", startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 1})
ax2.set_title("Proporsi Label Risiko", fontweight="bold")

plt.suptitle("Label Risiko Nemesis sebagai Sinyal Awal\n"
             "(bukan kebenaran final — akan divalidasi di tahap berikutnya)",
             fontsize=10, style="italic")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/distribusi_label_nemesis.png", dpi=150)
plt.close()
print(f"  → Tersimpan: {OUT_DIR}/distribusi_label_nemesis.png")

# ─── 5. Top Lembaga & Lokasi ─────────────────────────────────────────────────
print("\n" + "=" * 50)
print("5. TOP LEMBAGA & LOKASI")
print("=" * 50)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

top_lembaga = df["lembaga"].value_counts().head(12)
ax1.barh(top_lembaga.index[::-1], top_lembaga.values[::-1], color="#2E5FA3")
ax1.set_title("Top 12 Lembaga (jumlah paket)", fontweight="bold")
ax1.set_xlabel("Jumlah Paket")

top_lokasi = df["lokasi"].value_counts().head(12)
ax2.barh(top_lokasi.index[::-1], top_lokasi.values[::-1], color="#5B9BD5")
ax2.set_title("Top 12 Lokasi (jumlah paket)", fontweight="bold")
ax2.set_xlabel("Jumlah Paket")

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/top_lembaga_lokasi.png", dpi=150)
plt.close()
print(f"  → Tersimpan: {OUT_DIR}/top_lembaga_lokasi.png")

print("\n✓ Step 1 selesai. Output di folder:", OUT_DIR)
