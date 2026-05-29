"""
PROCURE-GRAPH - Step 6: Risk Scoring Final & Explainable Risk Card
==================================================================
Tujuan:
- Gabungkan semua skor: normalisasi + network centrality + sinyal teks
- Hasilkan indeks prioritas audit final per lembaga
- Buat 'Explainable Risk Card' — penjelasan MILIK KITA sendiri, bukan dari Nemesis

PENTING — pemisahan sumber penjelasan:
  [PROCURE-GRAPH] faktor_risiko     → dari rasio, network, pagu (analisis kita)
  [PROCURE-GRAPH] sinyal_teks       → dari TF-IDF nama paket (analisis kita)
  [REFERENSI]     catatan_nemesis   → apa yang Nemesis tandai, untuk dikonfirmasi validator
                                      BUKAN alasan kita, hanya bahan validasi
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import os

OUT_DIR         = "output/06_risk_final"
RISK_LEMBAGA    = "output/02_normalisasi/risk_score_lembaga.csv"
NETWORK_METRICS = "output/04_knowledge_graph/network_metrics.csv"
SINYAL_MERAH    = "output/05_analisis_teks/sinyal_merah_keywords.csv"
DATA_PATH       = "data/processed/year-2026_merged.csv"
os.makedirs(OUT_DIR, exist_ok=True)

df        = pd.read_csv(DATA_PATH)
df_risk   = pd.read_csv(RISK_LEMBAGA)
df_net    = pd.read_csv(NETWORK_METRICS)   if os.path.exists(NETWORK_METRICS) else None
df_sinyal = pd.read_csv(SINYAL_MERAH)      if os.path.exists(SINYAL_MERAH)    else None

# Daftar sinyal merah dari Step 5
SINYAL_KATA = set(df_sinyal["kata"].tolist()) if df_sinyal is not None else set()

def normalize_col(s):
    mn, mx = s.min(), s.max()
    return (s - mn) / (mx - mn + 1e-9)

# ─── Bangun DataFrame induk ───────────────────────────────────────────────────
df_final = df_risk.copy()

if df_net is not None:
    df_net_lembaga = df_net[df_net["node_type"] == "lembaga"][
        ["node", "degree_cent", "betweenness_cent"]
    ].rename(columns={"node": "lembaga"})
    df_final = df_final.merge(df_net_lembaga, on="lembaga", how="left")
else:
    df_final["degree_cent"]      = 0
    df_final["betweenness_cent"] = 0

df_final["degree_cent"]      = df_final["degree_cent"].fillna(0)
df_final["betweenness_cent"] = df_final["betweenness_cent"].fillna(0)

# ─── Normalisasi semua dimensi ────────────────────────────────────────────────
df_final["norm_risk_score"]  = normalize_col(df_final["risk_score"])
df_final["norm_degree"]      = normalize_col(df_final["degree_cent"])
df_final["norm_betweenness"] = normalize_col(df_final["betweenness_cent"])
df_final["norm_pagu"]        = normalize_col(df_final["total_pagu"])

# ─── Indeks Prioritas Audit Final ─────────────────────────────────────────────
W_RISK   = 0.40
W_DEGREE = 0.20
W_BETW   = 0.25
W_PAGU   = 0.15

df_final["audit_priority_index"] = (
    W_RISK   * df_final["norm_risk_score"] +
    W_DEGREE * df_final["norm_degree"] +
    W_BETW   * df_final["norm_betweenness"] +
    W_PAGU   * df_final["norm_pagu"]
)

df_final = df_final.sort_values("audit_priority_index", ascending=False)
df_final["rank_final"] = range(1, len(df_final) + 1)
df_final.to_csv(f"{OUT_DIR}/audit_priority_index.csv", index=False)


# ─── Fungsi deteksi sinyal teks dari nama paket ───────────────────────────────
def deteksi_sinyal_teks(paket_lembaga):
    """
    Temukan kata sinyal merah (hasil TF-IDF kita) yang muncul
    di nama paket lembaga ini. Ini penjelasan MILIK KITA.
    """
    if not SINYAL_KATA:
        return "tidak tersedia (jalankan Step 5 dulu)"

    teks_gabung = " ".join(
        paket_lembaga["paket"].fillna("").str.lower().tolist() +
        paket_lembaga["uraianPekerjaan"].fillna("").str.lower().tolist()
    )
    # Bersihkan teks
    teks_gabung = re.sub(r"[^a-z\s]", " ", teks_gabung)

    ditemukan = []
    for kata in SINYAL_KATA:
        if kata in teks_gabung:
            # Hitung berapa paket mengandung kata ini
            n = paket_lembaga["paket"].fillna("").str.lower().str.contains(
                re.escape(kata), na=False
            ).sum()
            if n > 0:
                ditemukan.append(f"{kata} ({n} paket)")

    return ", ".join(ditemukan[:8]) if ditemukan else "tidak ada sinyal merah terdeteksi"


# ─── Fungsi alasan dari analisis kita sendiri ────────────────────────────────
def susun_faktor_procuregraph(row, paket_lembaga):
    """
    Susun alasan MILIK PROCURE-GRAPH:
    - Dari rasio normalisasi (Step 2)
    - Dari posisi jaringan (Step 4)
    - Dari sinyal teks (Step 5)
    Sama sekali tidak mengambil teks dari Nemesis.
    """
    faktor = []

    # Faktor 1: rasio risiko
    if row["rasio_risiko"] > 0.30:
        faktor.append(
            f"Lebih dari {row['rasio_risiko']*100:.0f}% paket di lembaga ini "
            f"memiliki pola yang menyimpang dari distribusi normal — "
            f"jauh di atas rata-rata dataset ({df_final['rasio_risiko'].mean()*100:.1f}%)"
        )
    elif row["rasio_risiko"] > 0.15:
        faktor.append(
            f"Rasio paket dengan pola tidak wajar mencapai {row['rasio_risiko']*100:.1f}%, "
            f"di atas rata-rata dataset"
        )

    # Faktor 2: rasio pagu berisiko
    if row["rasio_pagu_risiko"] > 0.30:
        faktor.append(
            f"Lebih dari {row['rasio_pagu_risiko']*100:.0f}% dari total anggaran lembaga ini "
            f"(Rp {row['pagu_risiko']:,.0f}) berasal dari paket-paket yang terindikasi tidak wajar"
        )
    elif row["rasio_pagu_risiko"] > 0.10:
        faktor.append(
            f"Proporsi anggaran dari paket terindikasi mencapai "
            f"{row['rasio_pagu_risiko']*100:.1f}% dari total pagu"
        )

    # Faktor 3: paket absurd
    if row.get("paket_absurd", 0) >= 3:
        faktor.append(
            f"Terdapat {int(row['paket_absurd'])} paket dengan karakteristik ekstrem "
            f"(outlier pagu atau pola pengadaan sangat tidak lazim)"
        )
    elif row.get("paket_absurd", 0) > 0:
        faktor.append(
            f"Terdapat {int(row['paket_absurd'])} paket dengan karakteristik outlier ekstrem"
        )

    # Faktor 4: posisi jaringan
    if row.get("norm_betweenness", 0) > 0.6:
        faktor.append(
            "Lembaga ini menempati posisi penghubung kritis dalam jaringan pengadaan: "
            "banyak relasi antara lokasi, jenis pengadaan, dan metode melewati entitas ini, "
            "menunjukkan konsentrasi alur pengadaan yang tidak biasa"
        )
    elif row.get("norm_betweenness", 0) > 0.3:
        faktor.append(
            "Lembaga ini memiliki peran penghubung yang cukup signifikan "
            "dalam jaringan relasi pengadaan"
        )

    # Faktor 5: metode dominan
    metode_counts = paket_lembaga["metode"].value_counts()
    if len(metode_counts) > 0:
        metode_dom  = metode_counts.index[0]
        metode_pct  = metode_counts.iloc[0] / len(paket_lembaga) * 100
        if metode_dom == "Pengadaan Langsung" and metode_pct > 60:
            faktor.append(
                f"{metode_pct:.0f}% paket menggunakan metode Pengadaan Langsung — "
                f"dominasi metode ini berpotensi mengurangi transparansi proses seleksi"
            )
        elif metode_dom == "Penunjukan Langsung" and metode_pct > 20:
            faktor.append(
                f"{metode_pct:.0f}% paket menggunakan Penunjukan Langsung — "
                f"proporsi di atas ambang yang patut dicermati"
            )

    # Faktor 6: konsentrasi lokasi
    lokasi_counts = paket_lembaga["lokasi"].value_counts()
    if len(lokasi_counts) > 0 and lokasi_counts.iloc[0] / len(paket_lembaga) > 0.80:
        faktor.append(
            f"Seluruh paket ({lokasi_counts.iloc[0]}) terkonsentrasi di satu lokasi "
            f"({lokasi_counts.index[0]}) — pola ini tidak umum untuk lembaga seukuran ini"
        )

    if not faktor:
        faktor.append(
            "Kombinasi skor normalisasi risiko dan posisi dalam jaringan pengadaan "
            "menempatkan lembaga ini dalam kelompok yang memerlukan perhatian lebih lanjut"
        )

    return faktor


# ─── Buat Explainable Risk Card ───────────────────────────────────────────────
def buat_risk_card(row, df_paket):
    lembaga       = row["lembaga"]
    paket_lembaga = df_paket[df_paket["lembaga"] == lembaga]

    metode_dom = paket_lembaga["metode"].value_counts().index[0] \
        if len(paket_lembaga) > 0 else "N/A"
    jenis_dom  = paket_lembaga["jenisPengadaan"].value_counts().index[0] \
        if len(paket_lembaga) > 0 else "N/A"
    lokasi_set = paket_lembaga["lokasi"].unique()
    lokasi_str = ", ".join(lokasi_set[:3]) + ("..." if len(lokasi_set) > 3 else "")

    # Penjelasan MILIK PROCURE-GRAPH
    faktor_list   = susun_faktor_procuregraph(row, paket_lembaga)
    sinyal_teks   = deteksi_sinyal_teks(paket_lembaga)

    # Referensi Nemesis — ditampilkan terpisah, bukan sebagai alasan kita
    # Hanya diambil jumlah dan jenisnya, BUKAN teks naratifnya
    n_med    = (paket_lembaga["tags.isInappropriate"] == "med").sum()
    n_high   = (paket_lembaga["tags.isInappropriate"] == "high").sum()
    n_absurd = (paket_lembaga["tags.isInappropriate"] == "absurd").sum()
    ref_nemesis = (
        f"med={n_med}, high={n_high}, absurd={n_absurd} "
        f"(distribusi label — perlu dikonfirmasi validator)"
    )

    # Tingkat prioritas
    if row["audit_priority_index"] > 0.5:
        rekomendasi = "PRIORITAS TINGGI — Rekomendasikan untuk audit mendalam"
        tingkat     = "TINGGI"
    elif row["audit_priority_index"] > 0.25:
        rekomendasi = "PRIORITAS SEDANG — Masukkan dalam pemantauan reguler"
        tingkat     = "SEDANG"
    else:
        rekomendasi = "PRIORITAS RENDAH — Monitor berkala"
        tingkat     = "RENDAH"

    return {
        # ── Identitas
        "lembaga"                    : lembaga,
        "rank_prioritas_audit"       : int(row["rank_final"]),
        "tingkat_prioritas"          : tingkat,
        "audit_priority_index"       : round(row["audit_priority_index"], 4),

        # ── Skala
        "total_paket"                : int(row["total_paket"]),
        "paket_terindikasi"          : int(row["paket_risiko"]),
        "rasio_risiko"               : f"{row['rasio_risiko']*100:.1f}%",
        "total_pagu"                 : f"Rp {row['total_pagu']:,.0f}",
        "pagu_terindikasi"           : f"Rp {row['pagu_risiko']:,.0f}",
        "rasio_pagu_terindikasi"     : f"{row['rasio_pagu_risiko']*100:.1f}%",

        # ── Profil pengadaan
        "metode_dominan"             : metode_dom,
        "jenis_dominan"              : jenis_dom,
        "sebaran_lokasi"             : lokasi_str,

        # ── PENJELASAN MILIK PROCURE-GRAPH ──────────────────────────────────
        "[PG] faktor_risiko_1"       : faktor_list[0] if len(faktor_list) > 0 else "-",
        "[PG] faktor_risiko_2"       : faktor_list[1] if len(faktor_list) > 1 else "-",
        "[PG] faktor_risiko_3"       : faktor_list[2] if len(faktor_list) > 2 else "-",
        "[PG] sinyal_teks_paket"     : sinyal_teks,
        "[PG] skor_network"          : f"degree={row['degree_cent']:.4f}, "
                                       f"betweenness={row['betweenness_cent']:.4f}",

        # ── REFERENSI NEMESIS (untuk validator, bukan alasan kita) ──────────
        "[REF] distribusi_label_nemesis" : ref_nemesis,
        "[REF] catatan"              : "Label di atas adalah output Nemesis yang belum "
                                       "divalidasi — gunakan sebagai bahan konfirmasi, "
                                       "bukan sebagai dasar kesimpulan",

        # ── Rekomendasi
        "rekomendasi"                : rekomendasi,
    }


print("Membuat Explainable Risk Cards untuk Top 15 Lembaga...")
cards = []
for _, row in df_final.head(15).iterrows():
    card = buat_risk_card(row, df)
    cards.append(card)

df_cards = pd.DataFrame(cards)
df_cards.to_csv(f"{OUT_DIR}/explainable_risk_cards.csv", index=False)
df_cards.to_excel(f"{OUT_DIR}/explainable_risk_cards.xlsx", index=False)

print("\nSAMPLE RISK CARD #1:")
print("=" * 65)
for k, v in df_cards.iloc[0].items():
    prefix = "  ★ " if k.startswith("[PG]") else \
             "  ⚠  " if k.startswith("[REF]") else \
             "  ·  "
    print(f"{prefix}{k:<40}: {str(v)[:80]}")

print("\nSAMPLE RISK CARD #2 (lembaga kecil, rasio tinggi):")
print("=" * 65)
for k, v in df_cards.iloc[1].items():
    prefix = "  ★ " if k.startswith("[PG]") else \
             "  ⚠  " if k.startswith("[REF]") else \
             "  ·  "
    print(f"{prefix}{k:<40}: {str(v)[:80]}")

# ─── Visualisasi Dashboard ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

top15 = df_final.head(15)

# 1. Top 15 audit priority
axes[0, 0].barh(
    top15["lembaga"].str[:30][::-1],
    top15["audit_priority_index"][::-1],
    color=plt.cm.Reds(np.linspace(0.4, 0.9, 15))[::-1]
)
axes[0, 0].set_title("Top 15 Prioritas Audit\n(Indeks Gabungan PROCURE-GRAPH)", fontweight="bold")
axes[0, 0].set_xlabel("Audit Priority Index")

# 2. Dekomposisi skor — transparan
top10 = df_final.head(10)
x = np.arange(len(top10))
axes[0, 1].bar(x, top10["norm_risk_score"]  * W_RISK,
               label=f"Rasio Risiko Ternorm. (bobot {W_RISK})",  color="#E05C2A")
axes[0, 1].bar(x, top10["norm_betweenness"] * W_BETW,
               label=f"Betweenness Centrality (bobot {W_BETW})", color="#2E5FA3",
               bottom=top10["norm_risk_score"] * W_RISK)
axes[0, 1].bar(x, top10["norm_degree"]      * W_DEGREE,
               label=f"Degree Centrality (bobot {W_DEGREE})",    color="#27AE60",
               bottom=top10["norm_risk_score"] * W_RISK + top10["norm_betweenness"] * W_BETW)
axes[0, 1].bar(x, top10["norm_pagu"]        * W_PAGU,
               label=f"Skala Pagu (bobot {W_PAGU})",             color="#F5A623",
               bottom=top10["norm_risk_score"] * W_RISK +
                      top10["norm_betweenness"] * W_BETW +
                      top10["norm_degree"] * W_DEGREE)
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(top10["lembaga"].str[:15], rotation=45, ha="right", fontsize=7)
axes[0, 1].set_title("Dekomposisi Skor per Komponen\n(semua dari analisis PROCURE-GRAPH)",
                      fontweight="bold")
axes[0, 1].legend(fontsize=7)

# 3. Scatter: rasio risiko vs rasio pagu berisiko
axes[1, 0].scatter(
    df_final["rasio_risiko"],
    df_final["rasio_pagu_risiko"],
    s=df_final["paket_absurd"] * 40 + 15,
    c=df_final["audit_priority_index"], cmap="Reds",
    alpha=0.65, edgecolors="grey", linewidth=0.3
)
# Anotasi top 8
for _, row in df_final.head(8).iterrows():
    axes[1, 0].annotate(
        row["lembaga"][:20],
        (row["rasio_risiko"], row["rasio_pagu_risiko"]),
        fontsize=6, alpha=0.85,
        xytext=(4, 3), textcoords="offset points"
    )
axes[1, 0].set_xlabel("Rasio Paket Terindikasi / Total Paket")
axes[1, 0].set_ylabel("Rasio Pagu Terindikasi / Total Pagu")
axes[1, 0].set_title("Dua Dimensi Risiko (keduanya dari analisis kita)\n"
                      "Bubble = jumlah paket outlier ekstrem", fontweight="bold")
axes[1, 0].axhline(y=df_final["rasio_pagu_risiko"].mean(), color="grey",
                   linestyle="--", linewidth=0.8, alpha=0.6, label="rata-rata")
axes[1, 0].axvline(x=df_final["rasio_risiko"].mean(), color="grey",
                   linestyle="--", linewidth=0.8, alpha=0.6)
axes[1, 0].legend(fontsize=8)

# 4. Distribusi audit priority
axes[1, 1].hist(df_final["audit_priority_index"], bins=40,
                color="#2E5FA3", edgecolor="white", alpha=0.85)
axes[1, 1].axvline(x=0.50, color="#E05C2A", linestyle="--",
                   linewidth=1.5, label="Threshold prioritas tinggi (0.50)")
axes[1, 1].axvline(x=0.25, color="#F5A623", linestyle="--",
                   linewidth=1.5, label="Threshold prioritas sedang (0.25)")
axes[1, 1].set_xlabel("Audit Priority Index")
axes[1, 1].set_ylabel("Jumlah Lembaga")
axes[1, 1].set_title("Distribusi Indeks Prioritas Audit\n(seluruh lembaga)", fontweight="bold")
axes[1, 1].legend(fontsize=8)

plt.suptitle(
    "PROCURE-GRAPH — Dashboard Prioritas Audit\n"
    "Semua skor berasal dari analisis sendiri: normalisasi rasio + jaringan + skala pagu",
    fontsize=12, fontweight="bold"
)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/dashboard_prioritas_audit.png", dpi=150)
plt.close()
print(f"\n  → Tersimpan: {OUT_DIR}/dashboard_prioritas_audit.png")

print("\n" + "=" * 60)
print("✓ Step 6 selesai — Risk Card sudah pakai penjelasan sendiri")
print("  [PG] = analisis PROCURE-GRAPH")
print("  [REF] = referensi Nemesis untuk validator, bukan alasan kita")
print("=" * 60)
