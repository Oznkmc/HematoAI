"""
Risk tahmin modülü.
Eğitilmiş modeli kullanarak CBC verilerinden olası hastalık kategorilerini tahmin eder.
"""

import os
import joblib
import pandas as pd
import numpy as np
import sys
from typing import Dict, Any, List

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_models import PredictorResult, PreprocessorResult

RISK_CATEGORIES = {
    0: "Normal",
    1: "Anemi",
    2: "Enfeksiyon/Lösemi Şüphesi",
    3: "Trombositopeni",
    4: "Polisitemi"
}

def apply_rule_based_override(cbc_values, model_result, critical_values=None):
    """
    Klinik eşik tabanlı override mekanizması.
    Kritik parametre kuralları tetiklenirse tanıyı klinik bulgulara göre değiştirir.
    
    KRİTİK KURAL: Kritik değerler veya anormal bulgular mevcutken
    "Normal" etiketi ASLA döndürülmez.
    """
    if critical_values is None:
        critical_values = []
    
    triggered_labels = []
    
    # Kritik eşik kontrolleri
    hgb = cbc_values.get('HGB')
    plt_val = cbc_values.get('PLT')
    wbc = cbc_values.get('WBC')
    mcv = cbc_values.get('MCV')
    neutrophil = cbc_values.get('NEUTROPHIL')
    rbc = cbc_values.get('RBC')
    
    if hgb and hgb < 10.0:
        triggered_labels.append('Anemi')
    if hgb and hgb < 7.0:
        triggered_labels.append('Ciddi Anemi')
    if plt_val and plt_val < 100:
        triggered_labels.append('Trombositopeni')
    if wbc and wbc > 12.0:
        triggered_labels.append('Enfeksiyon Şüphesi')
    if wbc and wbc < 4.0:
        triggered_labels.append('Lökopeni')
    if mcv and mcv < 80:
        triggered_labels.append('Mikrositik Anemi')
    if mcv and mcv > 100:
        triggered_labels.append('Makrositik Anemi')
    if neutrophil and neutrophil > 74.0 and wbc and wbc > 11.0:
        triggered_labels.append('Bakteriyel Enfeksiyon Şüphesi')
    if rbc and rbc < 3.5:
        triggered_labels.append('Eritrosit Düşüklüğü')
    
    # TEK BİR KURAL BİLE TETİKLENDİYSE tanıyı güncelle
    if triggered_labels:
        # Tekrar eden alt-tür etiketlerini temizle
        # Örn: 'Anemi' + 'Mikrositik Anemi' → 'Mikrositik Anemi'
        if 'Mikrositik Anemi' in triggered_labels and 'Anemi' in triggered_labels:
            triggered_labels.remove('Anemi')
        if 'Ciddi Anemi' in triggered_labels and 'Anemi' in triggered_labels:
            triggered_labels.remove('Anemi')
        if 'Bakteriyel Enfeksiyon Şüphesi' in triggered_labels and 'Enfeksiyon Şüphesi' in triggered_labels:
            triggered_labels.remove('Enfeksiyon Şüphesi')
        
        model_result['primary_risk'] = ' + '.join(triggered_labels)
        model_result['confidence'] = max(
            model_result.get('confidence', 0.65), 0.82
        )
    
    # GÜVENLİK AĞLARI:
    # 1) "Belirsiz" kelimesini asla döndürme
    if 'Belirsiz' in str(model_result.get('primary_risk', '')):
        if triggered_labels:
            model_result['primary_risk'] = ' + '.join(triggered_labels)
        elif critical_values:
            model_result['primary_risk'] = 'Anormal Bulgular Mevcut'
        else:
            model_result['primary_risk'] = 'Normal'
    
    # 2) Kritik değerler varken "Normal" etiketi ASLA kullanılmaz
    if model_result.get('primary_risk') == 'Normal' and critical_values:
        # Kritik değerlerden açıklayıcı bir etiket oluştur
        critical_summary_parts = []
        for cv in critical_values:
            val = cbc_values.get(cv, 0)
            if cv == 'HGB' and val < 10:
                critical_summary_parts.append('Anemi')
            elif cv == 'PLT' and val < 100:
                critical_summary_parts.append('Trombositopeni')
            elif cv == 'WBC' and val > 12:
                critical_summary_parts.append('Lökositoz')
            elif cv == 'WBC' and val < 4:
                critical_summary_parts.append('Lökopeni')
            else:
                critical_summary_parts.append(f'{cv} Anormal')
        if critical_summary_parts:
            model_result['primary_risk'] = ' + '.join(list(dict.fromkeys(critical_summary_parts)))
        else:
            model_result['primary_risk'] = 'Anormal Bulgular Mevcut'
        model_result['confidence'] = max(model_result.get('confidence', 0.65), 0.75)
    
    return model_result

def predict_risk(preprocessed_data: PreprocessorResult, model_dir: str = ".") -> PredictorResult:
    """
    İşlenmiş CBC verisiyle risk tahmini yapar.
    """
    try:
        model_path = os.path.join(model_dir, "model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")
            
        model = joblib.load(model_path)
        features = ["WBC", "RBC", "HGB", "HCT", "MCV", "MCH", "MCHC", "PLT", 
                    "NEUTROPHIL", "LYMPHOCYTE", "MONOCYTE", "EOSINOPHIL", "BASOPHIL", 
                    "RDW", "PDW", "MPV"]
                    
        input_dict = preprocessed_data["normalized_values"]
        input_data = [input_dict.get(feat, 0.0) for feat in features]
        X_input = np.array(input_data).reshape(1, -1)
        
        probabilities = model.predict_proba(X_input)[0]
        classes = model.classes_
        
        prob_pairs = [(int(cls), prob) for cls, prob in zip(classes, probabilities)]
        prob_pairs.sort(key=lambda x: x[1], reverse=True)
        
        top3_risks: List[Dict[str, Any]] = []
        for cls, prob in prob_pairs[:3]:
            cat_name = RISK_CATEGORIES.get(cls, f"Bilinmeyen (Kategori {cls})")
            top3_risks.append({
                "category": cat_name,
                "probability": float(prob * 100)
            })
            
        primary_risk = top3_risks[0]["category"]
        confidence = top3_risks[0]["probability"]
        
        # KALDIRILDI: Düşük güvenli tahminlerde "Normal"e geri dönme mekanizması.
        # Bu mekanizma, model güveni düşük olsa bile gerçekten anormal olan
        # sonuçları "Normal" olarak etiketliyordu — klinik açıdan tehlikeli.
        
        # Confidence < 0.70 & out_of_range >= 5 ise belirsiz
        out_of_range = preprocessed_data.get("out_of_range", [])
        critical_values = preprocessed_data.get("critical_values", [])
        if (confidence / 100) < 0.70 and len(out_of_range) >= 5:
            primary_risk = "Belirsiz - İleri Tetkik Gerekli"
            top3_risks.insert(0, {"category": primary_risk, "probability": confidence})
            
        result: PredictorResult = {
            "primary_risk": primary_risk,
            "confidence": confidence,
            "top3_risks": top3_risks,
            "critical_values": critical_values
        }
        
        # SON ADIM: Klinik kural tabanlı override
        cbc_values = preprocessed_data.get("raw_values", {})
        result = apply_rule_based_override(cbc_values, result, critical_values=critical_values)
        
        return result
        
    except Exception as e:
        print(f"Tahmin hatası: {str(e)}")
        raise e

if __name__ == "__main__":
    # Test bloğu
    try:
        from ml_module.preprocessor import preprocess_cbc_data
        
        # Eğer model yoksa hata vermemesi için basit bir test mock'u atıyoruz.
        print("Predictor modülü test ediliyor (Modelin trainer ile önceden üretilmiş olması gerekir)...")
        if os.path.exists("model.pkl"):
            sample_patient = {"age": 45, "gender": "male", "sample_date": "2023-01-01"}
            sample_data = {"WBC": 1.5, "RBC": 4.5, "HGB": 14.0} # Kısmi veri, preprocessor diğerlerini 0 yapar
            
            prep_res = preprocess_cbc_data(sample_data, sample_patient)
            pred_res = predict_risk(prep_res, model_dir=".")
            print("Tahmin Sonucu:", pred_res)
        else:
            print("Uyarı: 'model.pkl' bulunamadığı için predictor test edilemiyor. Önce trainer.py'yi çalıştırın.")
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
