# 🧪 Sugar Predictor
### Sistem Klasifikasi Kadar Gula Minuman Berpemanis Berbasis Web

> Implementasi Algoritma Random Forest · Framework Streamlit · Python

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)

---

## 🚀 Cara Menjalankan Secara Lokal

```bash
# 1. Clone / download folder ini

# 2. Install library
pip install -r requirements.txt

# 3. Latih model (WAJIB dilakukan pertama kali)
python train_model.py

# 4. Jalankan aplikasi
streamlit run app.py
```

Buka browser di: **http://localhost:8501**

---

## 📁 Struktur File

```
sugar-predictor/
├── app.py              ← Aplikasi web Streamlit (UTAMA)
├── train_model.py      ← Script training model AI
├── drinks.csv          ← Dataset 99 minuman berpemanis
├── requirements.txt    ← Daftar library Python
├── README.md           ← Panduan ini
└── model/              ← Folder model (dibuat otomatis)
    ├── model.pkl
    ├── scaler.pkl
    ├── label_encoder.pkl
    ├── features.pkl
    └── meta.json
```

---

## ✨ Fitur Aplikasi

| Tab | Fitur |
|---|---|
| 📝 Prediksi Manual | Input data nutrisi kemasan → klasifikasi AI + rekomendasi kesehatan |
| 🔍 Cari Database | Telusuri 99 minuman, lihat detail nutrisi, simpan ke riwayat |
| 📊 Grafik Perbandingan | Visualisasi 4 jenis grafik perbandingan antar minuman |
| 📅 Riwayat Harian | Pantau asupan gula harian, tren 7 hari, export CSV |

---

## 🤖 Model AI

- **Algoritma**: Random Forest (scikit-learn)
- **Dibandingkan dengan**: KNN, Decision Tree
- **Akurasi**: ~95%
- **Fitur input**: kalori, gula total, karbohidrat, ukuran sajian

---

## 🌐 Deploy ke Streamlit Cloud (Gratis)

1. Upload semua file ini ke **GitHub** (public repository)
2. Buka [share.streamlit.io](https://share.streamlit.io)
3. Login dengan akun GitHub
4. Pilih repository → pilih `app.py` → klik **Deploy**
5. ✅ Aplikasi online dan bisa diakses siapa saja!

> ⚠️ **Penting**: Folder `model/` harus ikut di-upload ke GitHub agar tidak perlu training ulang.

---

## 📚 Penelitian

**Judul Skripsi:**
Implementasi Algoritma Random Forest untuk Klasifikasi Kadar Gula pada Minuman Berpemanis Berbasis Web Menggunakan Streamlit

**Klasifikasi Kadar Gula (per sajian):**
- 🟢 **Rendah**: 0–15 gram
- 🟡 **Sedang**: 16–30 gram  
- 🔴 **Tinggi**: > 30 gram

*Mengacu pada rekomendasi WHO: batas gula harian 50g, ideal < 25g*
