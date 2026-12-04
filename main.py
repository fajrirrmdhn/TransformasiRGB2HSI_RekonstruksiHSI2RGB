import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# 1. FUNGSI TRANSFORMASI RGB <-> HSI
def rgb_to_hsi(rgb):
    r, g, b = rgb[..., 0] / 255.0, rgb[..., 1] / 255.0, rgb[..., 2] / 255.0
    I = (r + g + b) / 3.0

    min_rgb = np.minimum(np.minimum(r, g), b)
    sum_rgb = r + g + b
    S = np.where(sum_rgb == 0, 0.0, 1.0 - (3.0 / np.where(sum_rgb == 0, 1.0, sum_rgb)) * min_rgb)

    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt((r - g) ** 2 + (r - b) * (g - b))
    cos_theta = np.where(den == 0, 1.0, num / np.where(den == 0, 1.0, den))
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.degrees(np.arccos(cos_theta))
    H = np.where(den == 0, 0.0, np.where(b <= g, theta, 360.0 - theta))
    return H, S, I

def hsi_to_rgb(H, S, I, mode_pembulatan="round"):
    r = np.zeros_like(I)
    g = np.zeros_like(I)
    b = np.zeros_like(I)

    # Sektor RG: 0 <= H < 120
    m1 = (H >= 0) & (H < 120)
    h1 = np.radians(H[m1])
    b[m1] = I[m1] * (1 - S[m1])
    r[m1] = I[m1] * (1 + (S[m1] * np.cos(h1)) / np.cos(np.radians(60) - h1))
    g[m1] = 3 * I[m1] - (r[m1] + b[m1])

    # Sektor GB: 120 <= H < 240
    m2 = (H >= 120) & (H < 240)
    h2 = np.radians(H[m2] - 120)
    r[m2] = I[m2] * (1 - S[m2])
    g[m2] = I[m2] * (1 + (S[m2] * np.cos(h2)) / np.cos(np.radians(60) - h2))
    b[m2] = 3 * I[m2] - (r[m2] + g[m2])

    # Sektor BR: 240 <= H <= 360
    m3 = (H >= 240) & (H <= 360)
    h3 = np.radians(H[m3] - 240)
    g[m3] = I[m3] * (1 - S[m3])
    b[m3] = I[m3] * (1 + (S[m3] * np.cos(h3)) / np.cos(np.radians(60) - h3))
    r[m3] = 3 * I[m3] - (g[m3] + b[m3])

    rgb_rec = np.stack([r, g, b], axis=-1) * 255.0
    if mode_pembulatan == "floor":
        return np.clip(np.floor(rgb_rec), 0, 255).astype(np.uint8)
    return np.clip(np.round(rgb_rec), 0, 255).astype(np.uint8)

# 2. PENGUJIAN 10 CITRA & 30 SAMPEL PIKSEL PER CITRA
daftar_citra = [f"CITRA{i}.jpeg" for i in range(1, 11)]
semua_piksel = []
rekap_mae = []
data_visual_citra = []

for idx_citra, nama_file in enumerate(daftar_citra, start=1):
    if not os.path.exists(nama_file):
        raise FileNotFoundError(f"File {nama_file} tidak ditemukan di folder ini!")

    img = np.array(Image.open(nama_file).convert("RGB"))
    h, w, _ = img.shape

    # Grid 6x5 = 30 koordinat sampel merata di dalam citra
    ys = np.linspace(int(h * 0.1), int(h * 0.9), 6, dtype=int)
    xs = np.linspace(int(w * 0.1), int(w * 0.9), 5, dtype=int)
    coords = [(x, y) for y in ys for x in xs]

    sampel = np.array([img[y, x] for (x, y) in coords], dtype=np.float64)
    data_visual_citra.append((nama_file, img, coords))

    # Transformasi Maju
    H, S, I = rgb_to_hsi(sampel)

    # Skenario 1: Presisi Penuh (Float64 + Round)
    rec_s1 = hsi_to_rgb(H, S, I, "round").astype(np.float64)
    diff_s1 = np.abs(sampel - rec_s1)

    # Skenario 2: Pembulatan HSI 2 Desimal + Round
    H2, S2, I2 = np.round(H, 2), np.round(S, 2), np.round(I, 2)
    rec_s2 = hsi_to_rgb(H2, S2, I2, "round").astype(np.float64)
    diff_s2 = np.abs(sampel - rec_s2)

    # Skenario 3: Presisi Penuh + Pemotongan Floor (Tanpa Round)
    rec_s3 = hsi_to_rgb(H, S, I, "floor").astype(np.float64)
    diff_s3 = np.abs(sampel - rec_s3)

    for i, (x, y) in enumerate(coords):
        semua_piksel.append({
            "Citra": f"CITRA{idx_citra}",
            "No_Sampel": i + 1,
            "Koordinat_X": x, "Koordinat_Y": y,
            "R_Awal": int(sampel[i, 0]), "G_Awal": int(sampel[i, 1]), "B_Awal": int(sampel[i, 2]),
            "H_Derajat": round(H[i], 4), "S": round(S[i], 4), "I": round(I[i], 4),
            "R_S1_Float": int(rec_s1[i, 0]), "G_S1_Float": int(rec_s1[i, 1]), "B_S1_Float": int(rec_s1[i, 2]),
            "MAE_S1": round(np.mean(diff_s1[i]), 4),
            "R_S2_2Des": int(rec_s2[i, 0]), "G_S2_2Des": int(rec_s2[i, 1]), "B_S2_2Des": int(rec_s2[i, 2]),
            "dR_S2": int(diff_s2[i, 0]), "dG_S2": int(diff_s2[i, 1]), "dB_S2": int(diff_s2[i, 2]),
            "MAE_S2": round(np.mean(diff_s2[i]), 4),
            "R_S3_Floor": int(rec_s3[i, 0]), "G_S3_Floor": int(rec_s3[i, 1]), "B_S3_Floor": int(rec_s3[i, 2]),
            "MAE_S3": round(np.mean(diff_s3[i]), 4),
        })

    rekap_mae.append({
        "Citra": f"CITRA{idx_citra}",
        "Resolusi": f"{w}x{h}",
        "MAE_S1_Float64": round(np.mean(diff_s1), 4),
        "MAE_R_S2": round(np.mean(diff_s2[:, 0]), 4),
        "MAE_G_S2": round(np.mean(diff_s2[:, 1]), 4),
        "MAE_B_S2": round(np.mean(diff_s2[:, 2]), 4),
        "MAE_S2_2Desimal": round(np.mean(diff_s2), 4),
        "MAE_S3_Floor": round(np.mean(diff_s3), 4),
    })

df_piksel = pd.DataFrame(semua_piksel)
df_rekap = pd.DataFrame(rekap_mae)

# Simpan ke Excel (fallback ke CSV jika openpyxl belum terinstal)
try:
    with pd.ExcelWriter("Hasil_Eksperimen_RGB_HSI.xlsx") as writer:
        df_rekap.to_excel(writer, sheet_name="Rekap_MAE_10_Citra", index=False)
        df_piksel.to_excel(writer, sheet_name="300_Sampel_Piksel", index=False)
    print("Berhasil menyimpan: Hasil_Eksperimen_RGB_HSI.xlsx")
except Exception:
    df_rekap.to_csv("Rekap_MAE_10_Citra.csv", index=False)
    df_piksel.to_csv("300_Sampel_Piksel.csv", index=False)
    print("Berhasil menyimpan: Rekap_MAE_10_Citra.csv & 300_Sampel_Piksel.csv")

# 3. MEMBUAT 5 VISUALISASI UNTUK LAPORAN
# Visualisasi 1: Kolase 10 Citra & Titik 30 Sampel Piksel
fig, axes = plt.subplots(2, 5, figsize=(16, 7))
for ax, (nama, img, coords) in zip(axes.flat, data_visual_citra):
    ax.imshow(img)
    xs, ys = zip(*coords)
    ax.scatter(xs, ys, c="yellow", edgecolors="black", s=25, linewidths=0.8)
    ax.set_title(nama.replace(".jpeg", ""), fontsize=10, fontweight="bold")
    ax.axis("off")
plt.suptitle("Visualisasi 1: Dataset 10 Citra dan Lokasi 30 Titik Sampel Piksel", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("Visualisasi_1_Dataset_Sampel.png", dpi=200)
plt.close()

# Visualisasi 2: Citra Asli vs Rekonstruksi Skenario 2 & Difference Map (CITRA1 & CITRA6)
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for row_idx, target_idx in enumerate([0, 5]):  # CITRA1 dan CITRA6
    nama, img, _ = data_visual_citra[target_idx]
    H_full, S_full, I_full = rgb_to_hsi(img.astype(np.float64))
    rec_full = hsi_to_rgb(np.round(H_full, 2), np.round(S_full, 2), np.round(I_full, 2), "round")
    diff_map = np.clip(np.abs(img.astype(np.int16) - rec_full.astype(np.int16)) * 50, 0, 255).astype(np.uint8)

    axes[row_idx, 0].imshow(img)
    axes[row_idx, 0].set_title(f"{nama} - Asli")
    axes[row_idx, 1].imshow(rec_full)
    axes[row_idx, 1].set_title(f"{nama} - Rekonstruksi (2-Des)")
    axes[row_idx, 2].imshow(diff_map)
    axes[row_idx, 2].set_title(f"{nama} - Difference Map (50x)")
    for c in range(3):
        axes[row_idx, c].axis("off")
plt.suptitle("Visualisasi 2: Perbandingan Visual Citra Asli, Rekonstruksi, dan Peta Selisih", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("Visualisasi_2_Rekonstruksi_DiffMap.png", dpi=200)
plt.close()

# Visualisasi 3: Grafik Batang MAE Total per Citra (Skenario 2)
plt.figure(figsize=(10, 5))
bars = plt.bar(df_rekap["Citra"], df_rekap["MAE_S2_2Desimal"], color="#2b5c8f")
plt.axhline(df_rekap["MAE_S2_2Desimal"].mean(), color="red", linestyle="--", label=f"Rata-rata MAE = {df_rekap['MAE_S2_2Desimal'].mean():.4f}")
for b in bars:
    plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", fontsize=8)
plt.ylabel("Mean Absolute Error (MAE)")
plt.title("Visualisasi 3: Nilai MAE Rekonstruksi per Citra (Skenario 2: HSI 2 Desimal)", fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig("Visualisasi_3_MAE_Per_Citra.png", dpi=200)
plt.close()

# Visualisasi 4: Perbandingan MAE per Kanal (R, G, B)
x = np.arange(len(df_rekap))
w_bar = 0.26
plt.figure(figsize=(11, 5))
plt.bar(x - w_bar, df_rekap["MAE_R_S2"], width=w_bar, label="MAE Kanal R", color="#d9534f")
plt.bar(x, df_rekap["MAE_G_S2"], width=w_bar, label="MAE Kanal G", color="#5cb85c")
plt.bar(x + w_bar, df_rekap["MAE_B_S2"], width=w_bar, label="MAE Kanal B", color="#428bca")
plt.xticks(x, df_rekap["Citra"])
plt.ylabel("MAE per Kanal")
plt.title("Visualisasi 4: Perbandingan Kesalahan Rekonstruksi Antar Kanal RGB", fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig("Visualisasi_4_MAE_Per_Kanal.png", dpi=200)
plt.close()

# Visualisasi 5: Perbandingan Rata-rata MAE Antar 3 Skenario
skenario_labels = ["Skenario 1\n(Float64 + Round)", "Skenario 2\n(HSI 2-Desimal + Round)", "Skenario 3\n(Float64 + Floor/Int)"]
skenario_vals = [
    df_rekap["MAE_S1_Float64"].mean(),
    df_rekap["MAE_S2_2Desimal"].mean(),
    df_rekap["MAE_S3_Floor"].mean()
]
plt.figure(figsize=(8, 5))
bars = plt.bar(skenario_labels, skenario_vals, color=["#2ca02c", "#ff7f0e", "#d62728"], width=0.5)
for b in bars:
    plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.4f}", ha="center", fontweight="bold")
plt.ylabel("Rata-rata MAE Keseluruhan (300 Sampel)")
plt.title("Visualisasi 5: Perbandingan Akurasi Antar Skenario Komputasi", fontweight="bold")
plt.tight_layout()
plt.savefig("Visualisasi_5_Perbandingan_Skenario.png", dpi=200)
plt.close()
print("Selesai! 5 file gambar visualisasi telah dibuat.")
