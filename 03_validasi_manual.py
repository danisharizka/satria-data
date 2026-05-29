"""
PROCURE-GRAPH - Step 3: Validasi Manual Label Nemesis
=====================================================
Tujuan:
- Ambil sampel stratifikasi dari paket yang dilabeli non-low oleh Nemesis
- Buat spreadsheet kerja untuk validasi manual (human-in-the-loop)
- Setelah validasi diisi, hitung agreement rate & identifikasi false positive

Ini adalah INTI pembeda dari Nemesis:
- Nemesis menghasilkan label → kita MENGAUDIT label tersebut
- Output: spreadsheet yang siap diisi oleh validator manusia (auditor/peneliti)
"""

import pandas as pd
import numpy as np
import os

DATA_PATH = "data/year-2026_merged.csv"
OUT_DIR   = "output/03_validasi_manual"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# ─── Stratifikasi sampel ──────────────────────────────────────────────────────
# Ambil sampel proporsional dari tiap level risiko non-low
# Tujuan: 150 sampel total (bisa diubah)
TARGET_TOTAL = 150

strata = {
    "absurd": df[df["tags.isInappropriate"] == "absurd"],
    "high"  : df[df["tags.isInappropriate"] == "high"],
    "med"   : df[df["tags.isInappropriate"] == "med"],
}

# Proporsional terhadap ukuran strata, minimum 10 per strata
total_nonlow = sum(len(v) for v in strata.values())
samples = {}
for label, grp in strata.items():
    n = max(10, int(TARGET_TOTAL * len(grp) / total_nonlow))
    n = min(n, len(grp))
    samples[label] = grp.sample(n=n, random_state=42)
    print(f"Sampel '{label}': {n} dari {len(grp)} paket")

df_sample = pd.concat(samples.values()).reset_index(drop=True)

# ─── Buat spreadsheet validasi ────────────────────────────────────────────────
# Kolom isian untuk validator manusia
df_sample["VALIDASI_MANUAL"] = ""          # diisi: wajar / perlu_klarifikasi / berisiko / sangat_janggal
df_sample["CATATAN_VALIDATOR"] = ""        # diisi: alasan singkat
df_sample["SETUJU_NEMESIS"] = ""           # diisi: ya / tidak / sebagian

# Kolom yang relevan untuk dibaca validator
cols_tampil = [
    "id", "paket", "uraianPekerjaan", "jenisPengadaan", "metode",
    "lembaga", "satker", "lokasi", "pagu", "ownerType",
    "tags.isInappropriate", "tags.inappropriateReason", "potensiPemborosan",
    "VALIDASI_MANUAL", "CATATAN_VALIDATOR", "SETUJU_NEMESIS"
]

df_validasi = df_sample[cols_tampil].copy()
df_validasi.to_csv(f"{OUT_DIR}/sampel_validasi_manual.csv", index=False)
df_validasi.to_excel(f"{OUT_DIR}/sampel_validasi_manual.xlsx", index=False)

print(f"\n✓ Spreadsheet validasi tersimpan:")
print(f"  CSV  : {OUT_DIR}/sampel_validasi_manual.csv")
print(f"  Excel: {OUT_DIR}/sampel_validasi_manual.xlsx")
print(f"\nTotal sampel: {len(df_validasi)} paket")
print("\nPetunjuk pengisian kolom VALIDASI_MANUAL:")
print("  wajar           = paket jelas tidak bermasalah")
print("  perlu_klarifikasi = perlu informasi tambahan")
print("  berisiko        = ada indikasi tidak wajar")
print("  sangat_janggal  = jelas tidak sesuai / potensial penyimpangan")

# ─── Fungsi analisis hasil (jalankan setelah validasi diisi) ─────────────────
def analisis_hasil_validasi(path_validasi):
    """
    Jalankan fungsi ini setelah kolom VALIDASI_MANUAL sudah diisi.
    Input: path ke file CSV yang sudah divalidasi
    """
    df_v = pd.read_csv(path_validasi)
    df_v = df_v[df_v["VALIDASI_MANUAL"].notna() & (df_v["VALIDASI_MANUAL"] != "")]

    if len(df_v) == 0:
        print("Belum ada data validasi yang diisi.")
        return

    print("\n" + "=" * 50)
    print("HASIL ANALISIS VALIDASI MANUAL")
    print("=" * 50)

    # Agreement rate
    setuju = (df_v["SETUJU_NEMESIS"].str.lower() == "ya").sum()
    tidak  = (df_v["SETUJU_NEMESIS"].str.lower() == "tidak").sum()
    total_valid = len(df_v)

    print(f"\nTotal divalidasi : {total_valid}")
    print(f"Setuju Nemesis   : {setuju} ({setuju/total_valid*100:.1f}%)")
    print(f"Tidak setuju     : {tidak} ({tidak/total_valid*100:.1f}%)")

    # Distribusi label manual
    print("\nDistribusi label manual:")
    print(df_v["VALIDASI_MANUAL"].value_counts().to_string())

    # Cross-tab Nemesis vs Manual
    print("\nCross-tab Nemesis vs Validasi Manual:")
    ct = pd.crosstab(df_v["tags.isInappropriate"],
                     df_v["VALIDASI_MANUAL"],
                     margins=True)
    print(ct.to_string())

    # False positive: Nemesis bilang high/absurd tapi manual bilang wajar
    fp = df_v[
        (df_v["tags.isInappropriate"].isin(["high", "absurd"])) &
        (df_v["VALIDASI_MANUAL"] == "wajar")
    ]
    print(f"\nPotensi false positive (high/absurd tapi dinilai wajar): {len(fp)}")
    if len(fp) > 0:
        print(fp[["paket", "tags.isInappropriate", "CATATAN_VALIDATOR"]].to_string(index=False))

    return df_v

print("\n─────────────────────────────────────────────────────")
print("Setelah mengisi spreadsheet, jalankan:")
print("  analisis_hasil_validasi('output/03_validasi_manual/sampel_validasi_manual.csv')")
print("─────────────────────────────────────────────────────")
