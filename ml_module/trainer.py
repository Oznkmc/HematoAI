"""
Model eğitim modülü.
VotingClassifier (RandomForest + GradientBoosting + SVC) modelini eğitir.
5-fold Cross validation kullanır ve eğitim sonuçlarını kaydeder.
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def train_model(csv_path: str, output_dir: str = "."):
    """
    Belirtilen CSV verisi ile makine öğrenmesi modelini eğitir.
    
    Args:
        csv_path (str): Eğitim verisinin yolu
        output_dir (str): Çıktıların (model, scaler, png, txt) kaydedileceği dizin
    """
    try:
        print("Eğitim verisi okunuyor...")
        df = pd.read_csv(csv_path)
        
        # Hedef değişken (target) sütunu kontrolü (Örn: 'risk_category' veya 'label')
        target_col = 'risk_category'
        if target_col not in df.columns:
            # Kaggle veri seti uyumluluğu için label arayışı
            if 'label' in df.columns:
                target_col = 'label'
            elif 'Target' in df.columns:
                target_col = 'Target'
            else:
                raise ValueError("Hedef değişken (risk_category) bulunamadı.")
                
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        features = ["WBC", "RBC", "HGB", "HCT", "MCV", "MCH", "MCHC", "PLT", 
                    "NEUTROPHIL", "LYMPHOCYTE", "MONOCYTE", "EOSINOPHIL", "BASOPHIL", 
                    "RDW", "PDW", "MPV"]
        
        # Sadece beklenen parametreleri al (eksikse 0.0 olarak oluştur, ki sonradan silinmesin)
        for col in features:
            if col not in X.columns:
                X[col] = 0.0
        X = X[features]
        
        print("Eksik değerler dolduruluyor...")
        imputer = SimpleImputer(strategy='median')
        X_imputed = imputer.fit_transform(X)
        
        print("Veri normalize ediliyor...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)
        
        # Modelleri tanımla
        rf = RandomForestClassifier(class_weight='balanced', random_state=42)
        gb = GradientBoostingClassifier(random_state=42) # GradientBoosting class_weight desteklemez
        svc = SVC(class_weight='balanced', probability=True, random_state=42)
        
        voting_clf = VotingClassifier(
            estimators=[('rf', rf), ('gb', gb), ('svc', svc)],
            voting='soft'
        )
        
        print("5-fold Cross Validation yapılıyor...")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(voting_clf, X_scaled, y, cv=cv, scoring='accuracy')
        print(f"CV Doğruluk Skoru: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        print("Final model tüm veri üzerinde eğitiliyor...")
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
        
        from collections import Counter
        print("Sınıf dağılımı (Öncesi):", Counter(y_train))
        
        # SMOTE uygulaması
        try:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            print("Sınıf dağılımı (SMOTE Sonrası):", Counter(y_train_balanced))
            voting_clf.fit(X_train_balanced, y_train_balanced)
        except ImportError:
            print("imbalanced-learn kurulu değil. Dengesiz veri ile eğitiliyor.")
            voting_clf.fit(X_train, y_train)
        
        # Tahmin ve Raporlama (Threshold 0.65 for Normal(0))
        proba = voting_clf.predict_proba(X_test)
        y_pred = []
        for p in proba:
            if p[0] > 0.65:  # Normal için eşik yükselt
                y_pred.append(0)
            else:
                # Sınıf 0 dışındaki en yüksek olasılıklı sınıfı seç
                p_adjusted = p.copy()
                p_adjusted[0] = 0 # 0'ı iptal et
                y_pred.append(np.argmax(p_adjusted))
                
        report = classification_report(y_test, y_pred)
        print("Classification Report:")
        print(report)
        cm = confusion_matrix(y_test, y_pred)
        
        os.makedirs(output_dir, exist_ok=True)
        
        print("Çıktılar kaydediliyor...")
        joblib.dump(voting_clf, os.path.join(output_dir, "model.pkl"))
        joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
        joblib.dump(imputer, os.path.join(output_dir, "imputer.pkl"))
        
        with open(os.path.join(output_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
            f.write("Cross Validation Scores:\n")
            f.write(f"{cv_scores}\nMean: {cv_scores.mean():.4f}\n\n")
            f.write("Classification Report (Test Set):\n")
            f.write(report)
            
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
        plt.close()
        
        print("Eğitim başarıyla tamamlandı!")
        return True
        
    except Exception as e:
        print(f"Eğitim sırasında hata: {str(e)}")
        return False

if __name__ == "__main__":
    # Test bloğu - Örnek sahte veri üreterek test edelim
    try:
        print("Test için sentetik veri seti oluşturuluyor...")
        np.random.seed(42)
        dummy_data = pd.DataFrame({
            "WBC": np.random.uniform(2, 30, 100),
            "RBC": np.random.uniform(2, 7, 100),
            "HGB": np.random.uniform(7, 20, 100),
            "HCT": np.random.uniform(20, 60, 100),
            "MCV": np.random.uniform(60, 130, 100),
            "MCH": np.random.uniform(20, 40, 100),
            "MCHC": np.random.uniform(28, 40, 100),
            "PLT": np.random.uniform(20, 1000, 100),
            "NEUTROPHIL": np.random.uniform(10, 90, 100),
            "LYMPHOCYTE": np.random.uniform(5, 80, 100),
            "MONOCYTE": np.random.uniform(0, 20, 100),
            "EOSINOPHIL": np.random.uniform(0, 15, 100),
            "BASOPHIL": np.random.uniform(0, 5, 100),
            "RDW": np.random.uniform(9, 20, 100),
            "PDW": np.random.uniform(5, 25, 100),
            "MPV": np.random.uniform(5, 15, 100),
            "risk_category": np.random.choice([0, 1, 2, 3, 4], 100)
        })
        dummy_data.to_csv("dummy_dataset.csv", index=False)
        
        train_model("dummy_dataset.csv", output_dir=".")
        print("Trainer module successfully tested.")
        if os.path.exists("dummy_dataset.csv"):
            os.remove("dummy_dataset.csv")
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
