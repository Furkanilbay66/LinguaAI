# model.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
from sklearn.model_selection import cross_val_score

from data_loader import create_word_data, prepare_data, save_model

# Klasörleri oluştur
os.makedirs('static/images', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("=" * 70)
print("📚 LINGUAAI - DİL SEVİYESİ BELİRLEME MODELİ")
print("=" * 70)

# Veriyi oluştur
df = create_word_data()
df.to_csv('data/words.csv', index=False)

# Veriyi hazırla
(X_train, X_test, y_train, y_test, scaler, features, df, level_names) = prepare_data(df)

print(f"\n📊 Veri bilgisi:")
print(f"   Eğitim: {len(X_train)} örnek")
print(f"   Test: {len(X_test)} örnek")
print(f"   Özellik sayısı: {len(features)}")

# ============================================
# MODEL EĞİTİMİ
# ============================================
print("\n🌲 Random Forest Sınıflandırma modeli eğitiliyor...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Tahmin
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n📈 Model Performansı:")
print(f"   Doğruluk: {accuracy*100:.2f}%")

# Cross-validation
cv_scores = cross_val_score(model, X_train, y_train, cv=5)
print(f"   Cross-Validation Ortalaması: {cv_scores.mean()*100:.2f}%")

print(f"\n📋 Sınıflandırma Raporu:")
print(classification_report(y_test, y_pred, target_names=level_names))

# ============================================
# KONFÜZYON MATRİSİ
# ============================================
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn_r',
            xticklabels=level_names,
            yticklabels=level_names)
plt.title('Dil Seviyesi Konfüzyon Matrisi', fontsize=14)
plt.xlabel('Tahmin Edilen Seviye', fontsize=12)
plt.ylabel('Gerçek Seviye', fontsize=12)
plt.tight_layout()
plt.savefig('static/images/level_confusion.png', dpi=150)
print("📊 Grafik kaydedildi: static/images/level_confusion.png")
plt.close()

# ============================================
# ÖZELLİK ÖNEMİ
# ============================================
importance = pd.DataFrame({
    'Özellik': features,
    'Önem': model.feature_importances_
}).sort_values('Önem', ascending=False)

print("\n📊 Özellik Önemi:")
for i, row in importance.iterrows():
    print(f"   {row['Özellik']:20s}: {row['Önem']*100:.2f}%")

# ============================================
# MODELİ KAYDET
# ============================================
save_model(model, scaler)

print("\n" + "=" * 70)
print("✅ MODEL BAŞARIYLA EĞİTİLDİ!")
print("=" * 70)