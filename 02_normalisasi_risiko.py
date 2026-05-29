"""
PROCURE-GRAPH - Step 2: Normalisasi Risiko
==========================================
Tujuan:
- Hitung rasio risiko per satker & lembaga (bukan angka absolut)
- Ini yang membedakan PROCURE-GRAPH dari Nemesis:
  Nemesis memberi label per PAKET → kita beri SKOR per ENTITAS (satker/lembaga/lokasi)
  yang sudah dinormalisasi agar adil antar entitas besar & kecil

Metrik yang dihitung:
  - rasio_risiko      = (paket med+high+absurd) / total paket
  - rasio_pagu_risiko = (pagu paket risiko) / total pagu
  - rasio_absurd      = (paket absurd) / total paket
  - total_pagu        = nominal total pagu (untuk konteks)
  - risk_score        = rata-rata tertimbang ketiga rasio (bisa dikustomisasi)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATA_PATH = "data/year-2026_merged.csv"
OUT_DIR   = "output/02_normalisasi"
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA_PATH)

# Buat flag risiko
RISK_HIGH = {"med", "high", "absurd"}
df["is_risiko"]  = df["tags.isInappropriate"].isin(RISK_HIGH).astype(int)
df["is_absurd"]  = (df["tags.isInappropriate"] == "absurd").astype(int)
df["is_high"]    = (df["tags.isInappropriate"] == "high").astype(int)

# ─── Fungsi normalisasi per entitas ──────────────────────────────────────────
def normalize_risk(group_col, label, min_paket=5):
    """
    Hitung skor risiko per entitas (satker/lembaga/lokasi).
    min_paket: filter entitas yang terlalu sedikit data (kurang kredibel)
    """
    g = df.groupby(group_col).agg(
        total_paket     = ("id",          "count"),
        total_pagu      = ("pagu",         "sum"),
        paket_risiko    = ("is_risiko",    "sum"),
        paket_absurd    = ("is_absurd",    "sum"),
        paket_high      = ("is_high",      "sum"),
        pagu_risiko     = ("pagu",         lambda x: x[df.loc[x.index, "is_risiko"] == 1].sum()),
    ).reset_index()

    g = g[g["total_paket"] >= min_paket].copy()

    g["rasio_risiko"]      = g["paket_risiko"]  / g["total_paket"]
    g["rasio_pagu_risiko"] = g["pagu_risiko"]   / g["total_pagu"].replace(0, np.nan)
    g["rasio_absurd"]      = g["paket_absurd"]  / g["total_paket"]

    # Risk score: rata-rata tertimbang (bobot bisa diubah sesuai kebijakan)
    w1, w2, w3 = 0.4, 0.4, 0.2
    g["risk_score"] = (
        w1 * g["rasio_risiko"] +
        w2 * g["rasio_pagu_risiko"].fillna(0) +
        w3 * g["rasio_absurd"]
    )

    g = g.sort_values("risk_score", ascending=False)
    g["rank_" + group_col] = range(1, len(g) + 1)

    print(f"\nTop 10 {label} berdasarkan risk_score:")
    print(g[[group_col, "total_paket", "paket_risiko", "rasio_risiko",
              "total_pagu", "rasio_pagu_risiko", "risk_score"]].head(10).to_string(index=False))

    return g

# ─── Per satker ───────────────────────────────────────────────────────────────
print("=" * 60)
print("NORMALISASI RISIKO PER SATKER")
print("=" * 60)
df_satker = normalize_risk("satker", "Satker")
df_satker.to_csv(f"{OUT_DIR}/risk_score_satker.csv", index=False)

# ─── Per lembaga ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("NORMALISASI RISIKO PER LEMBAGA")
print("=" * 60)
df_lembaga = normalize_risk("lembaga", "Lembaga", min_paket=10)
df_lembaga.to_csv(f"{OUT_DIR}/risk_score_lembaga.csv", index=False)

# ─── Per lokasi ───────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("NORMALISASI RISIKO PER LOKASI")
print("=" * 60)
df_lokasi = normalize_risk("lokasi", "Lokasi", min_paket=10)
df_lokasi.to_csv(f"{OUT_DIR}/risk_score_lokasi.csv", index=False)

# ─── Visualisasi: Lembaga ─────────────────────────────────────────────────────
top20_lembaga = df_lembaga.head(20)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Kiri: ranking berdasarkan total paket absolut (cara lama / Nemesis-like)
top20_abs = df_lembaga.nlargest(20, "paket_risiko")
axes[0].barh(top20_abs["lembaga"].str[:35][::-1],
             top20_abs["paket_risiko"][::-1], color="#E05C2A")
axes[0].set_title("Ranking Berdasarkan\nJumlah Paket Berisiko (Absolut)\n[cara lama]",
                  fontweight="bold", fontsize=10)
axes[0].set_xlabel("Jumlah Paket Berisiko")

# Kanan: ranking berdasarkan risk_score (ternormalisasi)
axes[1].barh(top20_lembaga["lembaga"].str[:35][::-1],
             top20_lembaga["risk_score"][::-1], color="#2E5FA3")
axes[1].set_title("Ranking Berdasarkan\nRisk Score Ternormalisasi\n[PROCURE-GRAPH]",
                  fontweight="bold", fontsize=10)
axes[1].set_xlabel("Risk Score (0–1)")

plt.suptitle("Perbandingan: Ranking Absolut vs Risk Score Ternormalisasi\n"
             "Lembaga yang paling berisiko bisa BERBEDA tergantung metode pengukuran",
             fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/perbandingan_ranking_lembaga.png", dpi=150)
plt.close()
print(f"\n  → Tersimpan: {OUT_DIR}/perbandingan_ranking_lembaga.png")

# ─── Scatter: total pagu vs risk_score ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
sc = ax.scatter(
    np.log10(df_lembaga["total_pagu"].clip(lower=1)),
    df_lembaga["risk_score"],
    c=df_lembaga["paket_absurd"],
    cmap="Reds", s=50, alpha=0.7, edgecolors="grey", linewidth=0.3
)
plt.colorbar(sc, label="Jumlah Paket Absurd")
ax.set_xlabel("log₁₀(Total Pagu)")
ax.set_ylabel("Risk Score Ternormalisasi")
ax.set_title("Pagu Besar ≠ Risiko Tinggi\n"
             "Titik merah = banyak paket absurd", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/scatter_pagu_vs_riskscore.png", dpi=150)
plt.close()
print(f"  → Tersimpan: {OUT_DIR}/scatter_pagu_vs_riskscore.png")

print("\n✓ Step 2 selesai. Output di folder:", OUT_DIR)
