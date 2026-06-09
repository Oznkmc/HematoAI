"""
Veri ön işleme modülü.
Ham CBC verilerini alır, doğrular, eksik değerleri doldurur, normalize eder
ve referans aralıklarına göre analiz eder.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List
import sys
import os

# Üst dizini path'e ekle ki utils modülü import edilebilsin
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_models import PreprocessorResult, CBCValues, PatientInfo
from utils.reference_ranges import get_reference_range, is_critical

def preprocess_cbc_data(raw_data: dict, patient_info: PatientInfo, scaler=None) -> PreprocessorResult:
    """
    Ham CBC verisini işler.
    
    Args:
        raw_data (dict): Ham CBC değerlerini içeren sözlük
        patient_info (PatientInfo): Yaş ve cinsiyet bilgisi
        scaler: Eğitilmiş StandardScaler objesi (eğer varsa, normalizasyon için)
        
    Returns:
        PreprocessorResult: İşlenmiş veri, referans dışı ve kritik parametreler
    """
    try:
        # Ham veriyi CBCValues yapısına dök
        cbc_values: CBCValues = {
            "WBC": float(raw_data.get("WBC", 0.0)),
            "RBC": float(raw_data.get("RBC", 0.0)),
            "HGB": float(raw_data.get("HGB", 0.0)),
            "HCT": float(raw_data.get("HCT", 0.0)),
            "MCV": float(raw_data.get("MCV", 0.0)),
            "MCH": float(raw_data.get("MCH", 0.0)),
            "MCHC": float(raw_data.get("MCHC", 0.0)),
            "PLT": float(raw_data.get("PLT", 0.0)),
            "NEUTROPHIL": float(raw_data.get("NEUTROPHIL", 0.0)),
            "LYMPHOCYTE": float(raw_data.get("LYMPHOCYTE", 0.0)),
            "MONOCYTE": float(raw_data.get("MONOCYTE", 0.0)),
            "EOSINOPHIL": float(raw_data.get("EOSINOPHIL", 0.0)),
            "BASOPHIL": float(raw_data.get("BASOPHIL", 0.0)),
            "RDW": float(raw_data.get("RDW", 0.0)),
            "PDW": float(raw_data.get("PDW", 0.0)),
            "MPV": float(raw_data.get("MPV", 0.0))
        }

        out_of_range: List[str] = []
        critical_values: List[str] = []
        
        # Referans aralığı kontrolleri
        for param, value in cbc_values.items():
            ref = get_reference_range(param, patient_info["gender"], patient_info["age"])
            if ref:
                if value < ref.get("min", 0):
                    out_of_range.append(f"{param} (Düşük)")
                elif value > ref.get("max", float('inf')):
                    out_of_range.append(f"{param} (Yüksek)")
            
            if is_critical(param, value):
                critical_values.append(param)

        # Normalizasyon (Eğer scaler verilmişse)
        normalized_values: Dict[str, float] = {}
        if scaler is not None:
            # Tek bir satırı dataframe'e dönüştür ve scale et
            df = pd.DataFrame([cbc_values])
            scaled_arr = scaler.transform(df)
            for i, col in enumerate(df.columns):
                normalized_values[col] = float(scaled_arr[0][i])
        else:
            # Scaler yoksa ham değerleri dön (test için)
            normalized_values = {k: v for k, v in cbc_values.items()}

        result: PreprocessorResult = {
            "raw_values": cbc_values,
            "normalized_values": normalized_values,
            "out_of_range": out_of_range,
            "critical_values": critical_values,
            "patient_info": patient_info,
            "raw_text": raw_data.get("_raw_text", ""),
            "pdf_ref_ranges": raw_data.get("_pdf_ref_ranges", {})
        }
        return result
    except Exception as e:
        print(f"Preprocess hatası: {str(e)}")
        raise e

if __name__ == "__main__":
    import datetime
    
    # Test bloğu
    try:
        sample_patient: PatientInfo = {
            "age": 45,
            "gender": "male",
            "sample_date": datetime.datetime.now().strftime("%Y-%m-%d")
        }
        sample_data = {
            "WBC": 1.5, # Kritik düşük
            "RBC": 4.5,
            "HGB": 14.0,
            "HCT": 42.0,
            "MCV": 90.0,
            "MCH": 30.0,
            "MCHC": 34.0,
            "PLT": 250.0,
            "NEUTROPHIL": 60.0,
            "LYMPHOCYTE": 30.0,
            "MONOCYTE": 5.0,
            "EOSINOPHIL": 2.0,
            "BASOPHIL": 0.5,
            "RDW": 13.0,
            "PDW": 12.0,
            "MPV": 9.0
        }
        
        res = preprocess_cbc_data(sample_data, sample_patient)
        print("Preprocessor Test Başarılı!")
        print("Out of Range:", res["out_of_range"])
        print("Critical Values:", res["critical_values"])
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
