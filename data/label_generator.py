import pandas as pd
import numpy as np
import os

def assign_risk_category(row):
    # KATEGORİ 4: POLİSİTEMİ
    if row.get("RBC", 0) > 6.5 or row.get("HGB", 0) > 18.5:
        return 4
    
    # KATEGORİ 3: TROMBOSİTOPENİ
    # Check if PLT is in regular range or thousands (e.g. 150 vs 150000). Usually it's in 10^3.
    # The rule says < 100, assuming it's in thousands. If data is 150000, we should be careful. 
    # But I will just follow the rule strictly as given.
    plt_val = row.get("PLT", 999)
    # If PLT is stored as e.g. 150000 instead of 150, adjust the rule logic temporarily. 
    # But the rule says < 100.
    if plt_val < 100:
        return 3
    
    # KATEGORİ 2: ENFEKSİYON / LÖSEMİ ŞÜPHESİ
    wbc_val = row.get("WBC", 0)
    # Adjust for WBC unit if needed, rule says > 11.0 or < 2.0
    if wbc_val > 11.0 or wbc_val < 2.0:
        return 2
    if row.get("LYMPHOCYTE", 0) > 45 or row.get("NEUTROPHIL", 0) > 75:
        return 2
    
    # KATEGORİ 1: ANEMİ
    if row.get("HGB", 99) < 12.0:
        return 1
    if row.get("MCV", 99) < 80 or row.get("MCV", 0) > 100:
        return 1
    if row.get("RBC", 99) < 3.8:
        return 1
    
    # KATEGORİ 0: NORMAL
    return 0

def main():
    file_path = os.path.join(os.path.dirname(__file__), "..", "cbc_data.csv")
    output_path = os.path.join(os.path.dirname(__file__), "..", "cbc_labeled.csv")
    
    if not os.path.exists(file_path):
        print(f"Hata: {file_path} dosyası bulunamadı.")
        return
        
    print("Veri seti yükleniyor...")
    df = pd.read_csv(file_path)
    
    # ADIM 1 — Sütun İsimlerini Standardize Et
    rename_map = {
        "White_Blood_Cells": "WBC",
        "Red_Blood_Cells": "RBC", 
        "Hemoglobin": "HGB",
        "Hematocrit": "HCT",
        "Mean_Corpuscular_Volume": "MCV",
        "Mean_Corpuscular_Hemoglobin": "MCH",
        "Mean_Corpuscular_Hemoglobin_Concentration": "MCHC",
        "Platelets": "PLT",
        "Platelet_Count": "PLT", # Ek bir alternatif eklendi çünkü önceki analizde bu isimdeydi
        "Neutrophils": "NEUTROPHIL",
        "Lymphocytes": "LYMPHOCYTE",
        "Monocytes": "MONOCYTE",
        "Eosinophils": "EOSINOPHIL",
        "Basophils": "BASOPHIL"
    }
    
    # Mevcut sütunları kontrol et
    current_columns = df.columns.tolist()
    unmatched_cols = []
    rename_dict = {}
    
    for col in current_columns:
        if col in rename_map:
            rename_dict[col] = rename_map[col]
        elif col in rename_map.values():
            pass # Zaten standardize edilmiş
        else:
            unmatched_cols.append(col)
            
    if unmatched_cols:
        print(f"Eşleşmeyen ve atlanacak sütunlar: {unmatched_cols}")
        
    df.rename(columns=rename_dict, inplace=True)
    
    # ADIM 2 — Kural Tabanlı Etiketleme
    print("Kurallara göre etiketleme yapılıyor...")
    # Sadece rename_map.values() içinde olan sütunları tut, ayrıca Age ve Gender varsa tutalım
    keep_cols = list(set(rename_map.values()).intersection(df.columns))
    
    # Check if PLT is stored in raw numbers like 150000 instead of 150
    if "PLT" in df.columns:
        if df["PLT"].mean() > 5000:
            print("PLT birimi düzenleniyor (10^3 seviyesine indiriliyor)...")
            df["PLT"] = df["PLT"] / 1000.0
            
    # Check if WBC is stored in raw numbers like 7500 instead of 7.5
    if "WBC" in df.columns:
        if df["WBC"].mean() > 1000:
            print("WBC birimi düzenleniyor (10^3 seviyesine indiriliyor)...")
            df["WBC"] = df["WBC"] / 1000.0
            
    df["risk_category"] = df.apply(assign_risk_category, axis=1)
    
    # Sadece standardize sütunlar + risk_category tut
    final_cols = keep_cols + ["risk_category"]
    df_final = df[final_cols]
    
    # ADIM 3 — Kalite Kontrolü
    total_rows = len(df_final)
    print("\n--- KALİTE KONTROLÜ ---")
    print(f"Toplam satır sayısı: {total_rows}")
    
    distribution = df_final["risk_category"].value_counts().sort_index()
    print("\nKategori Dağılımı:")
    for cat, count in distribution.items():
        percentage = (count / total_rows) * 100
        print(f"Kategori {cat}: {count} kayıt (%{percentage:.1f})")
        if percentage < 5.0:
            print(f"   --> UYARI: Kategori {cat} oranı %5'ten az! (%{percentage:.1f})")
            
    print("\nİlk 5 Satır:")
    print(df_final.head())
    
    # ADIM 4 — Kaydet
    df_final.to_csv(output_path, index=False)
    print(f"\nİşlem tamamlandı. Orijinal dosyaya dokunulmadı.")
    print(f"Etiketli veri şu konuma kaydedildi: {output_path}")

if __name__ == "__main__":
    main()
