"""
app.py — Sugar Predictor v2.0
Sistem Klasifikasi Kadar Gula Minuman Berpemanis Berbasis Web
Algoritma: Random Forest | Framework: Streamlit
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import os
from datetime import date, datetime
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Sugar Predictor 🧪",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "Sugar Predictor v2.0 — Sistem Klasifikasi Kadar Gula Minuman Berpemanis\nDibuat dengan Python & Streamlit | Algoritma Random Forest"
    }
)

# ══════════════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
  .main { padding-top: 0.5rem; }
  .result-box { padding:18px 22px; border-radius:12px; margin:14px 0; font-size:14px; line-height:1.7; }
  .rendah { background:#f0fdf4; border-left:5px solid #22c55e; color:#14532d; }
  .sedang { background:#fffbeb; border-left:5px solid #f59e0b; color:#78350f; }
  .tinggi { background:#fef2f2; border-left:5px solid #ef4444; color:#7f1d1d; }
  .hero-box {
    background: linear-gradient(135deg,#0d9488 0%,#0f766e 60%,#134e4a 100%);
    color:white; padding:28px 24px; border-radius:16px;
    text-align:center; margin-bottom:20px;
  }
  .riwayat-row { background:#f9fafb; border-radius:10px; padding:10px 14px;
    margin-bottom:6px; border-left:4px solid #e5e7eb; }
  .info-card { background:#f0fdfa; border:1px solid #ccfbf1; border-radius:10px;
    padding:14px 18px; margin:10px 0; font-size:14px; color:#134e4a; }
  div[data-testid="metric-container"] { background:#f8fafc; border:1px solid #e2e8f0;
    border-radius:10px; padding:12px; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# KONSTANTA
# ══════════════════════════════════════════════════════════════════════════════
WHO_LIMIT    = 50
WHO_IDEAL    = 25
RIWAYAT_FILE = "riwayat_konsumsi.json"
COLOR_MAP    = {"rendah":"#22c55e","sedang":"#f59e0b","tinggi":"#ef4444"}
EMOJI_MAP    = {"rendah":"🟢","sedang":"🟡","tinggi":"🔴"}
LABEL_MAP    = {"rendah":"RENDAH","sedang":"SEDANG","tinggi":"TINGGI"}

# ══════════════════════════════════════════════════════════════════════════════
# RIWAYAT HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def load_riwayat():
    if os.path.exists(RIWAYAT_FILE):
        with open(RIWAYAT_FILE,"r") as f: return json.load(f)
    return []

def save_riwayat(data):
    with open(RIWAYAT_FILE,"w") as f: json.dump(data,f,indent=2,ensure_ascii=False)

def tambah_riwayat(nama, gula, kalori, label):
    data = load_riwayat()
    data.append({"tanggal":date.today().isoformat(),"waktu":datetime.now().strftime("%H:%M"),
                  "nama":nama,"gula_g":round(gula,1),"kalori":kalori,"label":label})
    save_riwayat(data)

def hapus_hari_ini():
    data = load_riwayat()
    data = [d for d in data if d["tanggal"] != date.today().isoformat()]
    save_riwayat(data)

# ══════════════════════════════════════════════════════════════════════════════
# LOAD MODEL
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    model    = joblib.load("model/model.pkl")
    scaler   = joblib.load("model/scaler.pkl")
    le       = joblib.load("model/label_encoder.pkl")
    features = joblib.load("model/features.pkl")
    with open("model/meta.json") as f: meta = json.load(f)
    return model, scaler, le, features, meta

model_ready = os.path.exists("model/model.pkl")

# ══════════════════════════════════════════════════════════════════════════════
# HERO HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-box">
  <div style="font-size:36px;margin-bottom:8px">🧪</div>
  <h1 style="margin:0;font-size:24px;font-weight:800;letter-spacing:-.02em">
    Sugar Predictor
  </h1>
  <p style="margin:6px 0 0;opacity:.85;font-size:13px">
    Sistem Klasifikasi Kadar Gula Minuman Berpemanis · Algoritma Random Forest · Berbasis Web
  </p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧪 Sugar Predictor")
    st.caption("Sistem Klasifikasi Kadar Gula Minuman Berpemanis")
    st.divider()

    # Status model
    if model_ready:
        try:
            _,_,_,_,meta = load_model()
            st.success("✅ Model AI Aktif")
            col1,col2 = st.columns(2)
            col1.metric("Algoritma", meta["model_name"].split()[0])
            col2.metric("Akurasi",   f"{meta['accuracy']:.1%}")
            st.caption(f"Dilatih dari {meta['n_train']} data minuman")
        except: st.warning("Model ada tapi tidak bisa dibaca")
    else:
        st.error("⚠️ Model belum ada")
        st.code("python train_model.py", language="bash")

    st.divider()

    # Panduan WHO
    st.markdown("### 📏 Panduan WHO")
    st.markdown("""
    | Kategori | Gula/Sajian |
    |---|---|
    | 🟢 **Rendah** | 0 – 15 g |
    | 🟡 **Sedang** | 16 – 30 g |
    | 🔴 **Tinggi** | > 30 g |
    """)
    st.info(f"Batas harian WHO: **{WHO_LIMIT}g**\nIdeal: < **{WHO_IDEAL}g**/hari")

    st.divider()

    # Dataset explorer
    st.markdown("### 🔎 Dataset Explorer")
    if os.path.exists("drinks.csv"):
        df_ref = pd.read_csv("drinks.csv")
        cat_f  = st.selectbox("Filter",["Semua","rendah","sedang","tinggi"])
        df_s   = df_ref if cat_f=="Semua" else df_ref[df_ref["sugar_label"]==cat_f]
        st.dataframe(
            df_s[["name","total_sugar_g","sugar_label"]].rename(
                columns={"name":"Minuman","total_sugar_g":"Gula(g)","sugar_label":"Label"}),
            use_container_width=True, hide_index=True, height=240
        )
        st.caption(f"{len(df_s)} minuman ditampilkan")
    else:
        st.warning("drinks.csv tidak ditemukan")

    st.divider()
    st.caption("Sugar Predictor v2.0 · Python & Streamlit\nSkripsi: Implementasi Random Forest\nuntuk Klasifikasi Kadar Gula Minuman")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "📝 Prediksi Manual",
    "🔍 Cari Database",
    "📊 Grafik Perbandingan",
    "📅 Riwayat Harian",
])

# ─── TAB 1: PREDIKSI MANUAL ─────────────────────────────────────────────────
with tab1:
    if not model_ready:
        st.error("⚠️ Model belum tersedia. Jalankan `python train_model.py` terlebih dahulu.")
        st.stop()

    model, scaler, le, features, meta = load_model()

    st.markdown("#### 📋 Masukkan Data Nutrisi dari Label Kemasan")
    st.markdown('<div class="info-card">💡 Baca label kemasan minuman, lalu isi form di bawah. '
                'Semua data tersedia di bagian <b>Informasi Nilai Gizi</b> pada kemasan.</div>',
                unsafe_allow_html=True)

    with st.form("form_prediksi", clear_on_submit=False):
        drink_name = st.text_input("🏷️ Nama Minuman", placeholder="Contoh: Teh Pucuk 350ml (opsional)")
        c1,c2 = st.columns(2)
        with c1:
            calories    = st.number_input("🔥 Kalori (kkal)",     0,   1000,  130, help="'Energi Total' di label kemasan")
            total_sugar = st.number_input("🍬 Gula Total (g)",    0.0, 200.0, 32.0, step=0.5, help="'Gula' pada tabel nilai gizi")
        with c2:
            carbs       = st.number_input("🌾 Karbohidrat (g)",   0.0, 200.0, 33.0, step=0.5, help="'Karbohidrat Total' di label")
            serving_ml  = st.number_input("📦 Ukuran Sajian (ml)", 50,  2000,  350,  help="Volume isi kemasan/sajian")

        b1,b2 = st.columns([3,1])
        with b1: predict_btn = st.form_submit_button("🔍 Prediksi Kadar Gula", use_container_width=True, type="primary")
        with b2: simpan_btn  = st.form_submit_button("➕ & Simpan",             use_container_width=True)

    if predict_btn or simpan_btn:
        gula           = total_sugar if total_sugar > 0 else carbs * 0.7
        per100         = (gula / (serving_ml+0.01)) * 100
        ratio          = gula / (carbs+0.01)
        density        = calories / (serving_ml+0.01)

        X_in    = np.array([[calories, gula, carbs, serving_ml, per100, ratio, density]])
        X_sc    = scaler.transform(X_in)
        pred    = model.predict(X_sc)[0]
        label   = le.inverse_transform([pred])[0]
        proba   = model.predict_proba(X_sc)[0]
        conf    = max(proba) * 100
        nm      = drink_name if drink_name else "Minuman ini"

        if simpan_btn:
            tambah_riwayat(nm, gula, calories, label)
            st.success(f"✅ **{nm}** berhasil disimpan ke riwayat harian!")

        st.divider()
        st.markdown(f"#### Hasil Analisis: **{nm}**")

        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Kategori Gula",    f"{EMOJI_MAP[label]} {LABEL_MAP[label]}")
        m2.metric("Estimasi Gula",    f"{gula:.1f} g")
        m3.metric("Kalori",           f"{calories} kkal")
        m4.metric("Keyakinan Model",  f"{conf:.0f}%")

        who_pct = min(gula/WHO_LIMIT, 1.0)
        st.caption(f"📏 {gula:.1f}g dari {WHO_LIMIT}g batas harian WHO ({who_pct*100:.0f}%)")
        st.progress(who_pct)

        # Probabilitas detail
        with st.expander("📊 Detail probabilitas tiap kategori"):
            for cls, prob in zip(le.classes_, proba):
                st.write(f"**{EMOJI_MAP[cls]} {cls.upper()}** — {prob:.1%}")
                st.progress(float(prob))

        # Rekomendasi
        REKOM = {
            "rendah": ("✅ Aman Dikonsumsi",
                "Kadar gula tergolong rendah. Aman dikonsumsi secara rutin dalam porsi wajar.",
                ["Tetap imbangi dengan air putih minimal 8 gelas/hari",
                 "Perhatikan total gula dari semua sumber makanan",
                 "Pertahankan pola konsumsi sehat ini"]),
            "sedang": ("⚠️ Konsumsi Secukupnya",
                "Kadar gula cukup signifikan. Boleh dikonsumsi, namun batasi frekuensinya.",
                ["Maksimal 1x per hari","Hindari minuman manis lain di hari yang sama",
                 "Pertimbangkan versi 'less sugar' dari produk serupa",
                 "Ganti sebagian dengan air putih atau teh tanpa gula"]),
            "tinggi": ("🚫 Batasi atau Hindari",
                "Kandungan gula sangat tinggi — satu sajian sudah mendekati atau melampaui "
                "batas harian WHO. Konsumsi rutin meningkatkan risiko diabetes, obesitas, dan kerusakan gigi.",
                ["Kurangi menjadi maksimal 2–3x per minggu",
                 "Pilih ukuran sajian yang lebih kecil",
                 "Alternatif lebih sehat: teh hijau, infused water, air kelapa muda",
                 "Konsumsi setelah makan besar, bukan saat perut kosong"]),
        }
        judul, pesan, tips = REKOM[label]
        st.markdown(f'<div class="result-box {label}"><strong style="font-size:15px">{judul}</strong>'
                    f'<br><br>{pesan}</div>', unsafe_allow_html=True)
        st.markdown("**💡 Tips untuk kamu:**")
        for t in tips: st.markdown(f"- {t}")

        if not simpan_btn:
            st.info("💾 Klik **➕ & Simpan** untuk mencatat minuman ini ke riwayat harian.")


# ─── TAB 2: CARI DATABASE ────────────────────────────────────────────────────
with tab2:
    if not os.path.exists("drinks.csv"):
        st.error("File drinks.csv tidak ditemukan.")
    else:
        df_all = pd.read_csv("drinks.csv")
        c1,c2,c3 = st.columns([3,1,1])
        with c1: search   = st.text_input("🔍 Cari minuman...", placeholder="teh, cola, susu, kopi...")
        with c2: sort_by  = st.selectbox("Urutkan", ["Nama A-Z","Gula ↑","Gula ↓","Kalori ↓"])
        with c3: cat_flt  = st.selectbox("Kategori", ["Semua","rendah","sedang","tinggi"])

        hasil = df_all.copy()
        if search:  hasil = hasil[hasil["name"].str.lower().str.contains(search.lower())]
        if cat_flt != "Semua": hasil = hasil[hasil["sugar_label"]==cat_flt]

        if sort_by=="Gula ↑":    hasil = hasil.sort_values("total_sugar_g")
        elif sort_by=="Gula ↓":  hasil = hasil.sort_values("total_sugar_g", ascending=False)
        elif sort_by=="Kalori ↓":hasil = hasil.sort_values("calories", ascending=False)
        else:                     hasil = hasil.sort_values("name")

        st.caption(f"**{len(hasil)}** minuman ditemukan")

        if hasil.empty:
            st.info("Minuman tidak ditemukan. Coba kata kunci lain atau gunakan Tab Prediksi Manual.")
        else:
            for _,row in hasil.iterrows():
                lv   = row["sugar_label"]
                em   = EMOJI_MAP.get(lv,"⚪")
                who_p= min(row["total_sugar_g"]/WHO_LIMIT*100, 100)
                with st.expander(f"{em} **{row['name']}** — {row['total_sugar_g']}g gula"):
                    ca,cb,cc,cd = st.columns(4)
                    ca.metric("Gula",     f"{row['total_sugar_g']}g")
                    cb.metric("Kalori",   f"{row['calories']} kkal")
                    cc.metric("Karbo",    f"{row['carbs_g']}g")
                    cd.metric("Sajian",   f"{row['serving_ml']}ml")
                    st.progress(who_p/100)
                    st.caption(f"{who_p:.0f}% dari batas WHO harian ({WHO_LIMIT}g)")
                    if model_ready:
                        model,scaler,le,features,_ = load_model()
                        gula    = row["total_sugar_g"]
                        per100  = (gula/(row["serving_ml"]+0.01))*100
                        ratio   = gula/(row["carbs_g"]+0.01)
                        density = row["calories"]/(row["serving_ml"]+0.01)
                        X_in    = np.array([[row["calories"],gula,row["carbs_g"],row["serving_ml"],per100,ratio,density]])
                        pred    = model.predict(scaler.transform(X_in))[0]
                        pred_lbl= le.inverse_transform([pred])[0]
                        conf    = max(model.predict_proba(scaler.transform(X_in))[0])*100
                        st.caption(f"🤖 Prediksi model: **{EMOJI_MAP[pred_lbl]} {pred_lbl.upper()}** (keyakinan {conf:.0f}%)")
                    if st.button(f"➕ Simpan ke Riwayat", key=f"db_{row['name']}"):
                        tambah_riwayat(row["name"],row["total_sugar_g"],row["calories"],lv)
                        st.success(f"✅ {row['name']} disimpan!")


# ─── TAB 3: GRAFIK PERBANDINGAN ──────────────────────────────────────────────
with tab3:
    st.markdown("#### 📊 Perbandingan Kadar Gula & Nutrisi Minuman")

    if not os.path.exists("drinks.csv"):
        st.error("drinks.csv tidak ditemukan.")
    else:
        df_chart = pd.read_csv("drinks.csv")
        semua_nama = df_chart["name"].tolist()
        default_sel = ["Coca-Cola","Teh Botol Sosro","Pocari Sweat","Aqua Mineral",
                       "Milo RTD","Kopi Susu Gula Aren","Bear Brand","Red Bull"]
        default_val = [d for d in default_sel if d in semua_nama]

        c1,c2 = st.columns([3,1])
        with c1: pilihan = st.multiselect("Pilih minuman yang dibandingkan (2–10):", semua_nama, default=default_val)
        with c2: grafik  = st.selectbox("Jenis grafik:",
                    ["🍬 Gula vs WHO","🔥 Kalori","📦 Gula/100ml","🆚 Gula + Kalori"])

        if len(pilihan)<2:
            st.warning("Pilih minimal 2 minuman.")
        else:
            df_sel = df_chart[df_chart["name"].isin(pilihan)].copy()
            df_sel["sugar_per_100ml"] = (df_sel["total_sugar_g"]/df_sel["serving_ml"])*100
            df_sel["label_short"]     = df_sel["name"].apply(lambda x: x[:16]+"…" if len(x)>16 else x)
            colors = [COLOR_MAP.get(l,"#94a3b8") for l in df_sel["sugar_label"]]

            fig,ax = plt.subplots(figsize=(max(8,len(pilihan)*1.2), 5))
            fig.patch.set_facecolor("#f8fafc")
            ax.set_facecolor("#f8fafc")
            x = np.arange(len(df_sel))

            if "Gula vs WHO" in grafik:
                bars = ax.bar(x, df_sel["total_sugar_g"], color=colors, edgecolor="white", linewidth=0.8, width=0.6, zorder=3)
                ax.axhline(WHO_LIMIT, color="#ef4444", lw=2.0, ls="--", label=f"Batas WHO ({WHO_LIMIT}g/hari)", zorder=4)
                ax.axhline(WHO_IDEAL, color="#f59e0b", lw=1.5, ls=":",  label=f"Ideal WHO ({WHO_IDEAL}g/hari)", zorder=4)
                for bar,val in zip(bars,df_sel["total_sugar_g"]):
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.6, f"{val}g",
                            ha="center",va="bottom",fontsize=9,fontweight="600")
                ax.set_ylabel("Gula per Sajian (gram)", fontsize=11)
                ax.set_title("Perbandingan Kadar Gula vs Batas WHO Harian", fontsize=13, fontweight="bold", pad=12)
                patches = [mpatches.Patch(color=c,label=l) for l,c in
                           [("Rendah (≤15g)","#22c55e"),("Sedang (16–30g)","#f59e0b"),("Tinggi (>30g)","#ef4444")]]
                ax.legend(handles=patches+ax.get_lines(), fontsize=9, loc="upper right")

            elif "Kalori" in grafik:
                bars = ax.bar(x, df_sel["calories"], color=colors, edgecolor="white", linewidth=0.8, width=0.6, zorder=3)
                for bar,val in zip(bars,df_sel["calories"]):
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, f"{val}",
                            ha="center",va="bottom",fontsize=9,fontweight="600")
                ax.set_ylabel("Kalori (kkal)", fontsize=11)
                ax.set_title("Perbandingan Kalori Minuman", fontsize=13, fontweight="bold", pad=12)

            elif "100ml" in grafik:
                vals = df_sel["sugar_per_100ml"].round(1)
                bars = ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.8, width=0.6, zorder=3)
                for bar,val in zip(bars,vals):
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.15, f"{val:.1f}g",
                            ha="center",va="bottom",fontsize=9,fontweight="600")
                ax.set_ylabel("Gula per 100ml (gram)", fontsize=11)
                ax.set_title("Konsentrasi Gula per 100ml (Perbandingan Adil)", fontsize=13, fontweight="bold", pad=12)

            elif "Gula + Kalori" in grafik:
                w = 0.38
                bars1 = ax.bar(x-w/2, df_sel["total_sugar_g"], width=w, label="Gula (g)",
                               color=colors, edgecolor="white", alpha=0.9, zorder=3)
                ax2 = ax.twinx()
                bars2 = ax2.bar(x+w/2, df_sel["calories"], width=w, label="Kalori (kkal)",
                                color="#94a3b8", edgecolor="white", alpha=0.75, zorder=2)
                ax.set_ylabel("Gula (gram)",   fontsize=11, color="#374151")
                ax2.set_ylabel("Kalori (kkal)",fontsize=11, color="#64748b")
                ax.set_title("Perbandingan Gula & Kalori", fontsize=13, fontweight="bold", pad=12)
                lines1,labels1 = ax.get_legend_handles_labels()
                lines2,labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines1+lines2, labels1+labels2, fontsize=9)

            ax.set_xticks(x)
            ax.set_xticklabels(df_sel["label_short"], rotation=30, ha="right", fontsize=9)
            ax.grid(axis="y", alpha=0.25, zorder=0)
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Tabel ringkasan
            st.markdown("**📋 Tabel Ringkasan:**")
            tbl = df_sel[["name","serving_ml","calories","total_sugar_g","sugar_per_100ml","sugar_label"]].copy()
            tbl.columns = ["Minuman","Sajian(ml)","Kalori","Gula(g)","Gula/100ml","Kategori"]
            tbl["Gula/100ml"]   = tbl["Gula/100ml"].round(1)
            tbl["% WHO Harian"] = (tbl["Gula(g)"]/WHO_LIMIT*100).round(0).astype(int).astype(str)+"%"
            st.dataframe(tbl.reset_index(drop=True), use_container_width=True, hide_index=True)


# ─── TAB 4: RIWAYAT HARIAN ───────────────────────────────────────────────────
with tab4:
    st.markdown("#### 📅 Riwayat Konsumsi Gula Harian")

    riwayat = load_riwayat()
    today   = date.today().isoformat()
    df_riw  = pd.DataFrame(riwayat) if riwayat else pd.DataFrame()
    df_today= df_riw[df_riw["tanggal"]==today].copy() if not df_riw.empty else pd.DataFrame()

    total_gula   = df_today["gula_g"].sum()   if not df_today.empty else 0
    total_kalori = df_today["kalori"].sum()    if not df_today.empty else 0
    who_pct_hr   = min(total_gula/WHO_LIMIT,1.0)
    sisa_gula    = max(WHO_LIMIT-total_gula,0)

    if   total_gula == 0:             status = ("😊 Belum ada konsumsi tercatat",   "#6b7280")
    elif total_gula <= WHO_IDEAL:     status = ("✅ Dalam batas ideal WHO",          "#22c55e")
    elif total_gula <= WHO_LIMIT:     status = ("⚠️ Mendekati batas WHO",            "#f59e0b")
    else:                             status = ("🚨 Melampaui batas harian WHO!",    "#ef4444")

    st.markdown(f"**📆 {today}** — Status: "
                f"<span style='color:{status[1]};font-weight:700'>{status[0]}</span>",
                unsafe_allow_html=True)

    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Total Gula",        f"{total_gula:.1f}g",    delta=f"{sisa_gula:.1f}g sisa kuota")
    m2.metric("Total Kalori",      f"{total_kalori} kkal")
    m3.metric("% Batas WHO",       f"{who_pct_hr*100:.0f}%")
    m4.metric("Minuman Tercatat",  f"{len(df_today)} item")

    st.progress(who_pct_hr)
    st.caption(f"{total_gula:.1f}g dari {WHO_LIMIT}g batas WHO ({who_pct_hr*100:.0f}%) — Ideal: di bawah {WHO_IDEAL}g/hari")

    st.divider()

    if df_today.empty:
        st.info("Belum ada minuman yang dicatat hari ini. Gunakan tombol **➕ & Simpan** atau **Simpan ke Riwayat** dari tab lain.")
    else:
        st.markdown("**Daftar konsumsi hari ini:**")
        for _,row in df_today.iterrows():
            col = COLOR_MAP.get(row["label"],"#6b7280")
            em  = EMOJI_MAP.get(row["label"],"⚪")
            st.markdown(
                f'<div class="riwayat-row" style="border-left-color:{col}">'
                f'<b>{em} {row["nama"]}</b> &nbsp;·&nbsp; 🍬 {row["gula_g"]}g'
                f' &nbsp;·&nbsp; 🔥 {row["kalori"]} kkal &nbsp;·&nbsp; 🕐 {row["waktu"]}'
                f'</div>', unsafe_allow_html=True)

        c1,c2 = st.columns([1,4])
        with c1:
            if st.button("🗑️ Hapus Hari Ini", type="secondary"):
                hapus_hari_ini()
                st.success("Catatan hari ini dihapus.")
                st.rerun()

    st.divider()

    # Tren 7 hari
    st.markdown("**📈 Tren Asupan Gula 7 Hari Terakhir:**")
    if df_riw.empty:
        st.info("Belum ada data riwayat. Mulai catat minumanmu hari ini!")
    else:
        df_riw["tanggal"] = pd.to_datetime(df_riw["tanggal"])
        df_ph = (df_riw.groupby("tanggal")
                 .agg(total_gula=("gula_g","sum"), total_kalori=("kalori","sum"), jumlah=("nama","count"))
                 .reset_index().sort_values("tanggal").tail(7))

        fig2,ax2 = plt.subplots(figsize=(9,4))
        fig2.patch.set_facecolor("#f8fafc")
        ax2.set_facecolor("#f8fafc")
        tgl_lbl = df_ph["tanggal"].dt.strftime("%d %b")
        bc = ["#22c55e" if g<=WHO_IDEAL else "#f59e0b" if g<=WHO_LIMIT else "#ef4444"
              for g in df_ph["total_gula"]]
        bars = ax2.bar(tgl_lbl, df_ph["total_gula"], color=bc, edgecolor="white", linewidth=0.8, width=0.6, zorder=3)
        ax2.axhline(WHO_LIMIT, color="#ef4444", lw=1.8, ls="--", label=f"Batas WHO ({WHO_LIMIT}g)", zorder=4)
        ax2.axhline(WHO_IDEAL, color="#f59e0b", lw=1.4, ls=":",  label=f"Ideal ({WHO_IDEAL}g)",     zorder=4)
        for bar,val in zip(bars, df_ph["total_gula"]):
            ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f"{val:.0f}g",
                     ha="center",va="bottom",fontsize=9,fontweight="600")
        ax2.set_ylabel("Total Gula Harian (gram)", fontsize=11)
        ax2.set_title("Asupan Gula dari Minuman — 7 Hari Terakhir", fontsize=12, fontweight="bold", pad=10)
        ax2.legend(fontsize=9)
        ax2.grid(axis="y", alpha=0.25, zorder=0)
        ax2.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        with st.expander("📋 Tabel detail per hari"):
            tbl2 = df_ph.copy()
            tbl2["tanggal"]  = tbl2["tanggal"].dt.strftime("%Y-%m-%d")
            tbl2["% WHO"]    = (tbl2["total_gula"]/WHO_LIMIT*100).round(0).astype(int).astype(str)+"%"
            tbl2["Status"]   = tbl2["total_gula"].apply(
                lambda g: "✅ Ideal" if g<=WHO_IDEAL else "⚠️ Waspada" if g<=WHO_LIMIT else "🚨 Lebih")
            tbl2.columns     = ["Tanggal","Total Gula(g)","Total Kalori","Jml Minuman","% WHO","Status"]
            st.dataframe(tbl2.reset_index(drop=True), use_container_width=True, hide_index=True)

    if riwayat:
        st.divider()
        df_exp   = pd.DataFrame(riwayat)
        csv_data = df_exp.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Riwayat (CSV)", data=csv_data,
                           file_name=f"riwayat_gula_{today}.csv", mime="text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.caption(
    "🧪 **Sugar Predictor v2.0** · Implementasi Algoritma Random Forest untuk Klasifikasi "
    "Kadar Gula Minuman Berpemanis Berbasis Web Menggunakan Streamlit · "
    "Bukan pengganti saran medis profesional"
)
