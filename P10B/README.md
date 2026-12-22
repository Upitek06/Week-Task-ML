# Tugas P10B: Program Fraud Detection (MLP dari Nol)

- **Nama:** Lutfian Fallah
- **NIM:** 251552010027
- **Mata Kuliah:** MITI.302 Machine Learning (Kelas TI-25)

## Konfigurasi (Lembar Parameter NIM `251552010027`)

| Parameter | Nilai |
| :--- | :--- |
| Arsitektur Jaringan | `19 - 16 - 16 - 1` (609 parameter) |
| Hidden Layer | `16 - 16` |
| Aktivasi Hidden Layer | `tanh` |
| Aktivasi Output | `sigmoid` (1 neuron) |
| Inisialisasi Bobot | Xavier Uniform (`bias = 0`) |
| Loss Function | Weighted Binary Cross-Entropy (BCE) |
| Optimizer | SGD + Momentum ($v \leftarrow \beta v + g,\ \theta \leftarrow \theta - \eta v$) |
| Learning Rate ($\eta$) | `0,08` |
| Momentum ($\beta$) | `0,8` (pembanding: `0,0`) |
| Mini-batch / Max Epoch | `64` / `100` (*early stopping* `patience = 10` pada *val loss*) |
| Pembagian Data | Stratified `70%` latih (`7000`) / `15%` validasi (`1500`) / `15%` uji (`1500`), `seed = 42` |

## Cara Menjalankan (Satu Perintah)

Pastikan dataset `transaksi_fraud.csv` sudah berada di `data/transaksi_fraud.csv` (tidak ikut di-commit).

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python main.py
```

Seluruh artefak hasil akan otomatis tersimpan di folder `hasil/`.

## Struktur Repositori

- `nn_scratch.py` — implementasi murni NumPy: aktivasi (`tanh`, `sigmoid`), BCE loss, kelas `MLP` (Xavier init, *forward*, *backprop*, SGD + Momentum), dan *gradient checking*.
- `main.py` — alur satu perintah: praproses (`log1p(amount_idr)`, *one-hot*, *standard scaling* fit di data latih), pelatihan $\beta=0{,}8$ & $\beta=0$, pemilihan ambang di data validasi, evaluasi data uji sekali jalan, serta penyimpanan grafik dan `metrik.json`.
- `requirements.txt` — daftar pustaka Python (`numpy`, `pandas`, `scikit-learn`, `matplotlib`).
- `hasil/` — berisi `metrik.json`, `loss_latih_validasi.png`, dan `perbandingan_momentum.png`.

## Penanganan Data Tidak Seimbang

Dataset memiliki sekitar `5,23%` transaksi *fraud*. Model menangani ketimpangan kelas dengan **balanced class weight** langsung pada fungsi *loss* BCE yang dihitung hanya dari data latih:

$$w_0 = \frac{N}{2 N_0} = 0{,}5276, \qquad w_1 = \frac{N}{2 N_1} = 9{,}5628$$

*Class weight* dipilih dibanding *oversampling* karena tidak menduplikasi baris minoritas di memori (ukuran epoch tetap `7.000` baris), menjaga rata-rata bobot sampel bernilai `1,0` sehingga skala efektif $\eta = 0{,}08$ tidak membesar liar, dan langsung memberi penalti sekitar `18,1x` lebih besar ketika model salah mengklasifikasikan transaksi *fraud*.

## Hasil Eksperimen

- **Gradient Checking Numerik (jaringan kecil `[4, 3, 2, 1]`):** `rel_error = 2.846e-09` (**LOLOS**, jauh di bawah batas `< 1e-5`).

### Perbandingan pada Data Uji (Sekali Jalan)

| Model | Epoch Terbaik / Jalan | Ambang (Val) | Val F1 | TN | FP | FN | TP | Precision | Recall | F1 (Uji) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **β = 0,8 (Momentum)** | `4 / 14` | `0,895` | `0,7368` | `1393` | `29` | `25` | `53` | `0,6463` | `0,6795` | **`0,6625`** | `0,6959` |
| **β = 0,0 (Tanpa Momentum)** | `7 / 17` | `0,940` | `0,7297` | `1399` | `23` | `28` | `50` | `0,6849` | `0,6410` | **`0,6623`** | `0,6887` |

![Kurva Loss Latih vs Validasi](hasil/loss_latih_validasi.png)

![Perbandingan Momentum](hasil/perbandingan_momentum.png)

### Contoh Transaksi False Negative (`β = 0,8`, Total `25` FN)

| ID | Nominal (Rp) | Jam | Kategori | Channel | Jarak (km) | Foreign | New Dev | Fail PIN | `prob_fraud` |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `TX007577` | `357.300` | `12` | `groceries` | `online` | `4,8` | `0` | `0` | `0` | `0,0194` |
| `TX001607` | `83.200` | `4` | `groceries` | `online` | `4,5` | `0` | `0` | `0` | `0,2587` |
| `TX007952` | `680.800` | `20` | `fashion` | `online` | `0,4` | `0` | `0` | `0` | `0,2963` |
| `TX006213` | `768.200` | `18` | `travel` | `online` | `10,0` | `0` | `0` | `0` | `0,3352` |
| `TX000282` | `611.000` | `0` | `online_gaming` | `pos` | `0,6` | `0` | `0` | `0` | `0,3444` |

## Analisis

### 1. Pengaruh Momentum ($\beta = 0{,}8$ vs $\beta = 0{,}0$)
Penggunaan momentum $\beta = 0{,}8$ mempercepat penurunan *loss* di awal pelatihan secara nyata. Model dengan momentum mencapai *loss* validasi terendah pada **epoch ke-4** (`0,2521`), sedangkan SGD polos ($\beta = 0{,}0$) baru mencapainya pada **epoch ke-7** (`0,2563`). Pada epoch ke-4, *train loss* model momentum sudah turun ke `0,1592`, jauh lebih rendah dibanding `0,1840` pada model tanpa momentum.

Namun, karena $\eta = 0{,}08$ dipadukan dengan momentum `0,8`, *loss* validasi berosilasi lebih lebar setelah melewati titik minimum (melonjak hingga `0,3095` di epoch ke-8 dan `0,3054` di epoch ke-11), sementara kurva tanpa momentum cenderung lebih landai. Dari sisi metrik data uji, kedua model menghasilkan F1 yang hampir identik (`0,6625` vs `0,6623`), tetapi momentum memberikan **PR-AUC lebih baik** (`0,6959` vs `0,6887`) dan **Recall lebih tinggi** (`0,6795` vs `0,6410`, menangkap `3` *fraud* lebih banyak), dengan kompromi *Precision* sedikit lebih rendah (`0,6463` vs `0,6849`). Pada kasus deteksi *fraud*, ambang optimal dari data validasi berada tinggi (`0,895` dan `0,940`) sebagai dampak wajar dari *class weight* `w1 = 9,5628` yang menggeser probabilitas keluaran ke atas.

### 2. Pengaruh Arsitektur `16-16` dan Aktivasi `tanh`
Arsitektur `19-16-16-1` memiliki `609` parameter (`320 + 272 + 17`), yang cukup proporsional terhadap `7.000` baris data latih ($\approx 11{,}5$ sampel per parameter). Kapasitas ini memungkinkan model belajar cepat, tetapi tetap rentan mengalami *overfitting* apabila dibiarkan berjalan tanpa *early stopping*—terlihat dari *train loss* yang terus turun hingga `0,1227–0,1290` pada epoch 13–14, sementara *val loss* justru naik di kisaran `0,28–0,31`.

Pemilihan aktivasi `tanh` yang *zero-centered* berpasangan baik dengan input hasil `StandardScaler` (berpusat di `0`) dan inisialisasi Xavier, sehingga gradien awal mengalir seimbang dan tidak langsung jenuh. Hal ini terlihat dari *gradient checking* yang sangat presisi (`2.846e-09`) dan konvergensi yang cepat dalam 4–7 epoch.

### 3. Kesalahan Model yang Paling Sering (*False Negative*)
Dari `78` kasus *fraud* di data uji, model momentum melewatkan `25` transaksi (*false negative*). Kelima contoh dengan skor `prob_fraud` terendah memperlihatkan pola yang sangat konsisten: **seluruhnya adalah transaksi yang tidak memiliki sinyal risiko klasik**.
- `is_foreign = 0`, `new_device = 0`, dan `failed_pin_24h = 0` pada kelima contoh tersebut.
- `distance_from_home_km` sangat dekat (`0,4` km hingga `10,0` km).
- Nominal transaksi tergolong kecil hingga menengah (`Rp 83.200` sampai `Rp 768.200`), bahkan kategori belanja harian (`groceries`) pada `TX007577` dan `TX001607` hanya mendapat skor `0,0194` dan `0,2587`.

Artinya, model sangat mengandalkan indikator anomali ekstrem (luar negeri, perangkat baru, salah PIN, jarak jauh). Transaksi *fraud* yang menyamar menyerupai perilaku belanja normal pemilik kartu menjadi kelemahan utama model saat ini.