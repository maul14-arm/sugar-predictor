"""
02_train_model.py
Melatih model AI untuk prediksi kadar gula minuman.
Jalankan: python train_model.py
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import json

# ── Setup Folder ──────────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)

# ── 1. Load Dataset ───────────────────────────────────────────────────────────
print("=" * 50)
print("  SUGAR PREDICTOR — Training Script")
print("=" * 50)

df = pd.read_csv("drinks.csv")
print(f"\n✅ Dataset dimuat: {len(df)} data, {df.shape[1]} kolom")
print(f"   Distribusi label:\n{df['sugar_label'].value_counts().to_string()}\n")

# ── 2. Feature Engineering ────────────────────────────────────────────────────
# Tambah fitur turunan yang berguna
df["sugar_per_100ml"]    = (df["total_sugar_g"] / df["serving_ml"]) * 100
df["sugar_ratio_carbs"]  = df["total_sugar_g"] / (df["carbs_g"] + 0.01)
df["calorie_density"]    = df["calories"] / (df["serving_ml"] + 0.01)

features = [
    "calories",
    "total_sugar_g",
    "carbs_g",
    "serving_ml",
    "sugar_per_100ml",
    "sugar_ratio_carbs",
    "calorie_density",
]

X = df[features]
y = df["sugar_label"]

# ── 3. Encode Label ───────────────────────────────────────────────────────────
le = LabelEncoder()
le.fit(["rendah", "sedang", "tinggi"])   # urutan eksplisit
y_encoded = le.transform(y)

# ── 4. Split Data ─────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"📊 Data latih : {len(X_train)} sampel")
print(f"   Data uji   : {len(X_test)} sampel\n")

# ── 5. Normalisasi ────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 6. Train & Bandingkan 3 Model ─────────────────────────────────────────────
models = {
    "KNN (k=5)":        KNeighborsClassifier(n_neighbors=5),
    "Decision Tree":    DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest":    RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}
print("🤖 Melatih dan membandingkan model...\n")
print(f"{'Model':<20} {'CV Acc (mean)':<18} {'Test Acc':<12}")
print("-" * 50)

for name, mdl in models.items():
    mdl.fit(X_train_sc, y_train)
    cv_scores  = cross_val_score(mdl, X_train_sc, y_train, cv=5, scoring="accuracy")
    test_acc   = accuracy_score(y_test, mdl.predict(X_test_sc))
    results[name] = {"model": mdl, "cv_mean": cv_scores.mean(), "test_acc": test_acc}
    print(f"{name:<20} {cv_scores.mean():.2%} ± {cv_scores.std():.2%}   {test_acc:.2%}")

# ── 7. Pilih Model Terbaik ────────────────────────────────────────────────────
best_name  = max(results, key=lambda k: results[k]["test_acc"])
best_model = results[best_name]["model"]
best_acc   = results[best_name]["test_acc"]

print(f"\n🏆 Model terbaik: {best_name} (Akurasi: {best_acc:.2%})\n")
print("📋 Classification Report:")
print(classification_report(
    y_test,
    best_model.predict(X_test_sc),
    target_names=le.classes_
))

# ── 8. Simpan Semua Artefak ───────────────────────────────────────────────────
joblib.dump(best_model, "model/model.pkl")
joblib.dump(scaler,     "model/scaler.pkl")
joblib.dump(le,         "model/label_encoder.pkl")
joblib.dump(features,   "model/features.pkl")

# Simpan metadata model (untuk ditampilkan di app)
meta = {
    "model_name":  best_name,
    "accuracy":    round(best_acc, 4),
    "features":    features,
    "classes":     list(le.classes_),
    "n_train":     len(X_train),
    "n_test":      len(X_test),
}
with open("model/meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("✅ Model & artefak berhasil disimpan di folder model/")
print(f"   → model/model.pkl")
print(f"   → model/scaler.pkl")
print(f"   → model/label_encoder.pkl")
print(f"   → model/meta.json")
