"""
PROCURE-GRAPH - Step 4: Knowledge Graph & Network Analysis
==========================================================
Tujuan:
- Bentuk graph dari relasi: paket → satker → lembaga → lokasi → jenisPengadaan
- Hitung metrik jaringan: degree centrality, betweenness centrality
- Deteksi komunitas
- Overlay skor risiko ke node → temukan entitas SENTRAL + BERISIKO TINGGI

Ini yang tidak dilakukan Nemesis: membaca DATA sebagai JARINGAN
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import json

DATA_PATH       = "data/year-2026_merged.csv"
RISK_SCORE_PATH = "output/02_normalisasi/risk_score_lembaga.csv"
OUT_DIR         = "output/04_knowledge_graph"
os.makedirs(OUT_DIR, exist_ok=True)

df       = pd.read_csv(DATA_PATH)
df_risk  = pd.read_csv(RISK_SCORE_PATH) if os.path.exists(RISK_SCORE_PATH) else None

# Flag risiko
df["is_risiko"] = df["tags.isInappropriate"].isin({"med", "high", "absurd"}).astype(int)

# ─── Bangun Graph ─────────────────────────────────────────────────────────────
# Node types: lembaga (L), lokasi (G), jenisPengadaan (J), metode (M)
# Edge: lembaga ↔ lokasi, lembaga ↔ jenisPengadaan, lembaga ↔ metode
# Bobot edge = jumlah paket yang menghubungkan keduanya

print("Membangun Knowledge Graph...")
G = nx.Graph()

# Tambah node dengan atribut tipe
for lembaga in df["lembaga"].unique():
    G.add_node(lembaga, node_type="lembaga")
for lokasi in df["lokasi"].unique():
    G.add_node(lokasi, node_type="lokasi")
for jenis in df["jenisPengadaan"].unique():
    G.add_node(jenis, node_type="jenis")
for metode in df["metode"].unique():
    G.add_node(metode, node_type="metode")

# Tambah edge dengan bobot
print("Membangun edges...")
for _, row in df.iterrows():
    # lembaga — lokasi
    G.add_edge(row["lembaga"], row["lokasi"],
               weight=G.get_edge_data(row["lembaga"], row["lokasi"], {}).get("weight", 0) + 1,
               edge_type="lembaga_lokasi")
    # lembaga — jenisPengadaan
    G.add_edge(row["lembaga"], row["jenisPengadaan"],
               weight=G.get_edge_data(row["lembaga"], row["jenisPengadaan"], {}).get("weight", 0) + 1,
               edge_type="lembaga_jenis")
    # lembaga — metode
    G.add_edge(row["lembaga"], row["metode"],
               weight=G.get_edge_data(row["lembaga"], row["metode"], {}).get("weight", 0) + 1,
               edge_type="lembaga_metode")

print(f"Graph: {G.number_of_nodes():,} node, {G.number_of_edges():,} edges")

# ─── Metrik Jaringan ──────────────────────────────────────────────────────────
print("\nMenghitung metrik jaringan...")

# Degree centrality
degree_cent = nx.degree_centrality(G)

# Betweenness centrality (sampling untuk efisiensi pada graf besar)
print("  → Betweenness centrality (sampling k=500)...")
between_cent = nx.betweenness_centrality(G, k=min(500, G.number_of_nodes()),
                                          normalized=True, seed=42)

# Simpan metrik ke DataFrame
df_metrics = pd.DataFrame({
    "node"           : list(degree_cent.keys()),
    "node_type"      : [G.nodes[n].get("node_type", "unknown") for n in degree_cent.keys()],
    "degree_cent"    : list(degree_cent.values()),
    "betweenness_cent": [between_cent.get(n, 0) for n in degree_cent.keys()],
    "degree"         : [G.degree(n) for n in degree_cent.keys()],
})

# ─── Overlay Risk Score ke Node Lembaga ────────────────────────────────────────
if df_risk is not None:
    risk_dict = dict(zip(df_risk["lembaga"], df_risk["risk_score"]))
    df_metrics["risk_score"] = df_metrics.apply(
        lambda r: risk_dict.get(r["node"], 0) if r["node_type"] == "lembaga" else 0,
        axis=1
    )
    # Skor gabungan: central + berisiko = prioritas audit tertinggi
    df_metrics["audit_priority"] = (
        0.4 * df_metrics["degree_cent"] +
        0.4 * df_metrics["betweenness_cent"] +
        0.2 * df_metrics["risk_score"]
    )
else:
    df_metrics["risk_score"] = 0
    df_metrics["audit_priority"] = (
        0.5 * df_metrics["degree_cent"] +
        0.5 * df_metrics["betweenness_cent"]
    )

df_metrics = df_metrics.sort_values("audit_priority", ascending=False)
df_metrics.to_csv(f"{OUT_DIR}/network_metrics.csv", index=False)

print("\nTop 20 Node berdasarkan Audit Priority Score:")
top20 = df_metrics[df_metrics["node_type"] == "lembaga"].head(20)
print(top20[["node", "degree", "degree_cent", "betweenness_cent",
             "risk_score", "audit_priority"]].to_string(index=False))

# ─── Visualisasi: Subgraph Top Lembaga ────────────────────────────────────────
print("\nMembuat visualisasi subgraph...")

# Ambil 15 lembaga teratas + semua tetangganya
top_lembaga = df_metrics[df_metrics["node_type"] == "lembaga"]["node"].head(15).tolist()
subgraph_nodes = set(top_lembaga)
for n in top_lembaga:
    subgraph_nodes.update(list(G.neighbors(n))[:5])  # max 5 tetangga per lembaga

SG = G.subgraph(subgraph_nodes)

# Warna per tipe node
color_map = {
    "lembaga": "#E05C2A",
    "lokasi" : "#2E5FA3",
    "jenis"  : "#27AE60",
    "metode" : "#8E44AD",
    "unknown": "#95A5A6",
}

node_colors = [color_map.get(SG.nodes[n].get("node_type", "unknown"), "#95A5A6")
               for n in SG.nodes()]

# Ukuran node: lembaga lebih besar
node_sizes = [
    600 if SG.nodes[n].get("node_type") == "lembaga" else 200
    for n in SG.nodes()
]

fig, ax = plt.subplots(figsize=(14, 10))
pos = nx.spring_layout(SG, k=2.5, seed=42)

nx.draw_networkx_nodes(SG, pos, node_color=node_colors,
                       node_size=node_sizes, alpha=0.85, ax=ax)
nx.draw_networkx_edges(SG, pos, alpha=0.25, edge_color="#AAAAAA",
                       width=0.7, ax=ax)
# Label hanya untuk lembaga
labels = {n: n[:20] for n in SG.nodes()
          if SG.nodes[n].get("node_type") == "lembaga"}
nx.draw_networkx_labels(SG, pos, labels=labels, font_size=6, ax=ax)

legend_patches = [mpatches.Patch(color=c, label=t.capitalize())
                  for t, c in color_map.items() if t != "unknown"]
ax.legend(handles=legend_patches, loc="upper left", fontsize=9)
ax.set_title("Knowledge Graph Pengadaan Publik\n"
             "Top 15 Lembaga + Relasi ke Lokasi, Jenis, dan Metode",
             fontweight="bold")
ax.axis("off")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/knowledge_graph_subgraph.png", dpi=150)
plt.close()
print(f"  → Tersimpan: {OUT_DIR}/knowledge_graph_subgraph.png")

# ─── Visualisasi: Degree vs Betweenness (bubble = risk score) ─────────────────
df_viz = df_metrics[df_metrics["node_type"] == "lembaga"].copy()

fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(
    df_viz["degree_cent"],
    df_viz["betweenness_cent"],
    s=df_viz["risk_score"] * 3000 + 30,
    c=df_viz["audit_priority"],
    cmap="Reds", alpha=0.7, edgecolors="grey", linewidth=0.4
)
plt.colorbar(scatter, label="Audit Priority Score")

# Label top 10
for _, row in df_viz.head(10).iterrows():
    ax.annotate(row["node"][:25],
                (row["degree_cent"], row["betweenness_cent"]),
                fontsize=6, alpha=0.8,
                xytext=(5, 3), textcoords="offset points")

ax.set_xlabel("Degree Centrality (seberapa banyak koneksi)")
ax.set_ylabel("Betweenness Centrality (seberapa sering jadi 'jembatan')")
ax.set_title("Peta Lembaga: Sentralitas vs Risiko\n"
             "Ukuran bubble = Risk Score | Warna = Audit Priority",
             fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/scatter_centrality_risk.png", dpi=150)
plt.close()
print(f"  → Tersimpan: {OUT_DIR}/scatter_centrality_risk.png")

# ─── Simpan graph ─────────────────────────────────────────────────────────────
nx.write_gexf(G, f"{OUT_DIR}/procuregraph.gexf")  # bisa dibuka di Gephi
print(f"  → Graph tersimpan: {OUT_DIR}/procuregraph.gexf (bisa dibuka di Gephi)")

print("\n✓ Step 4 selesai. Output di folder:", OUT_DIR)
