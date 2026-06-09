"""
CBC Parametreleri için Referans Aralıkları.
Tüm modüllerde standart aralık kontrolü için kullanılır.
(Önemli Not: Bu değerler örnek teşkil eder, kesin tanı için hastane laboratuvar değerleri esas alınmalıdır.)
"""

REFERENCE_RANGES = {
    "WBC": {
        "adult": {"min": 4.5, "max": 11.0, "unit": "10³/µL"},
        "critical_low": 2.0,
        "critical_high": 12.0
    },
    "RBC": {
        "male": {"min": 4.5, "max": 5.9, "unit": "10⁶/µL"},
        "female": {"min": 4.1, "max": 5.1, "unit": "10⁶/µL"},
        "critical_low": 2.5,
        "critical_high": 7.0
    },
    "HGB": {
        "male": {"min": 13.5, "max": 17.5, "unit": "g/dL"},
        "female": {"min": 12.0, "max": 15.5, "unit": "g/dL"},
        "critical_low": 10.0,
        "critical_high": 20.0
    },
    "HCT": {
        "male": {"min": 41.0, "max": 53.0, "unit": "%"},
        "female": {"min": 36.0, "max": 46.0, "unit": "%"},
        "critical_low": 25.0,
        "critical_high": 60.0
    },
    "MCV": {
        "adult": {"min": 80.0, "max": 100.0, "unit": "fL"},
        "critical_low": 60.0,
        "critical_high": 130.0
    },
    "MCH": {
        "adult": {"min": 27.0, "max": 33.0, "unit": "pg"},
        "critical_low": 20.0,
        "critical_high": 40.0
    },
    "MCHC": {
        "adult": {"min": 32.0, "max": 36.0, "unit": "g/dL"},
        "critical_low": 28.0,
        "critical_high": 40.0
    },
    "PLT": {
        "adult": {"min": 150.0, "max": 400.0, "unit": "10³/µL"},
        "critical_low": 100.0,
        "critical_high": 1000.0
    },
    "NEUTROPHIL": {
        "adult": {"min": 40.0, "max": 74.0, "unit": "%"},
        "critical_low": 10.0,
        "critical_high": 90.0
    },
    "LYMPHOCYTE": {
        "adult": {"min": 19.0, "max": 48.0, "unit": "%"},
        "critical_low": 5.0,
        "critical_high": 80.0
    },
    "MONOCYTE": {
        "adult": {"min": 3.4, "max": 9.0, "unit": "%"},
        "critical_low": 0.0,
        "critical_high": 20.0
    },
    "EOSINOPHIL": {
        "adult": {"min": 1.0, "max": 6.0, "unit": "%"},
        "critical_low": 0.0,
        "critical_high": 15.0
    },
    "BASOPHIL": {
        "adult": {"min": 0.0, "max": 1.5, "unit": "%"},
        "critical_low": 0.0,
        "critical_high": 5.0
    },
    "RDW": {
        "adult": {"min": 11.5, "max": 14.5, "unit": "%"},
        "critical_low": 9.0,
        "critical_high": 20.0
    },
    "PDW": {
        "adult": {"min": 9.0, "max": 17.0, "unit": "%"},
        "critical_low": 5.0,
        "critical_high": 25.0
    },
    "MPV": {
        "adult": {"min": 7.5, "max": 12.5, "unit": "fL"},
        "critical_low": 5.0,
        "critical_high": 15.0
    }
}

def get_reference_range(param: str, gender: str = "male", age: int = 30) -> dict:
    """
    Belirtilen parametre, cinsiyet ve yaş için referans aralığını döndürür.
    
    Args:
        param (str): CBC parametre adı (Örn: "HGB")
        gender (str): Cinsiyet ("male" veya "female")
        age (int): Yaş
        
    Returns:
        dict: {"min": float, "max": float, "unit": str} veya None
    """
    try:
        if param not in REFERENCE_RANGES:
            return None
        
        param_ranges = REFERENCE_RANGES[param]
        
        # Eğer parametrenin cinsiyete göre ayrılmış verisi varsa
        if gender in param_ranges:
            return param_ranges[gender]
        
        # Sadece adult ayrımı varsa (şimdilik pediyatrik referans eklenmediği için age>18 varsayıyoruz)
        if "adult" in param_ranges:
            return param_ranges["adult"]
            
        return None
    except Exception as e:
        print(f"Referans aralığı alınırken hata: {str(e)}")
        return None

def is_critical(param: str, value: float) -> bool:
    """
    Verilen değerin kritik/panik seviyesinde olup olmadığını kontrol eder.
    """
    try:
        if param not in REFERENCE_RANGES:
            return False
            
        ranges = REFERENCE_RANGES[param]
        
        if "critical_low" in ranges and value <= ranges["critical_low"]:
            return True
        if "critical_high" in ranges and value >= ranges["critical_high"]:
            return True
            
        return False
    except Exception as e:
        print(f"Kritik değer kontrolünde hata: {str(e)}")
        return False

def format_reference_summary(cbc_values: dict, gender: str = "male", age: int = 30, pdf_ranges: dict = None) -> str:
    """
    Tüm CBC parametrelerini referans aralıkları ile birlikte
    formatlanmış metin olarak döndürür.
    
    PDF'den çekilen referans aralıkları (pdf_ranges) varsa, bunlar
    hardcoded varsayılan değerlerin ÖNÜNe geçer. Böylece laboratuvarın
    kendi referans aralıkları kullanılır.
    
    Args:
        cbc_values: Parametre adı -> değer sözlüğü
        gender: Cinsiyet ("male" / "female")
        age: Yaş
        pdf_ranges: PDF'den çekilen referans aralıkları 
                    (Örn: {"RBC": {"min": 3.8, "max": 5.2}, ...})
    
    Örnek çıktı satırı:
      - WBC: 14.2 (Yüksek) — Referans: 4.5–11.0 10³/µL
      - HGB: 14.0 (Normal) — Referans: 13.5–17.5 g/dL
    """
    if pdf_ranges is None:
        pdf_ranges = {}
    
    lines = []
    for param, value in cbc_values.items():
        # Öncelik 1: PDF'den çekilen referans aralığı
        # Öncelik 2: Hardcoded varsayılan referans aralığı
        hardcoded_ref = get_reference_range(param, gender, age)
        
        if param in pdf_ranges:
            pdf_ref = pdf_ranges[param]
            min_val = pdf_ref.get("min", 0)
            max_val = pdf_ref.get("max", float('inf'))
            # Birim bilgisi PDF'den çekilemediği için hardcoded'dan alınır
            unit = hardcoded_ref.get("unit", "") if hardcoded_ref else ""
        elif hardcoded_ref:
            min_val = hardcoded_ref.get("min", 0)
            max_val = hardcoded_ref.get("max", float('inf'))
            unit = hardcoded_ref.get("unit", "")
        else:
            lines.append(f"- {param}: {value}")
            continue
        
        if value < min_val:
            status = "Düşük"
        elif value > max_val:
            status = "Yüksek"
        else:
            status = "Normal"
        
        lines.append(
            f"- {param}: {value} ({status}) — Referans: {min_val}–{max_val} {unit}"
        )
    return "\n".join(lines)

def generate_markdown_table(cbc_values: dict, gender: str = "male", age: int = 30, pdf_ranges: dict = None) -> str:
    """
    LLM'in tablo üretirken referans aralıklarını halüsinasyonla değiştirmesini 
    engellemek için tabloyu Python tarafında deterministik olarak Markdown formatında üretir.
    """
    if pdf_ranges is None:
        pdf_ranges = {}
        
    lines = [
        "| Parametre | Sonuç | Birim | Referans | Durum |",
        "|---|---|---|---|---|"
    ]
    
    for param, value in cbc_values.items():
        hardcoded_ref = get_reference_range(param, gender, age)
        
        # Referans belirleme
        if param in pdf_ranges:
            pdf_ref = pdf_ranges[param]
            min_val = pdf_ref.get("min", 0)
            max_val = pdf_ref.get("max", float('inf'))
            unit = hardcoded_ref.get("unit", "") if hardcoded_ref else ""
        elif hardcoded_ref:
            min_val = hardcoded_ref.get("min", 0)
            max_val = hardcoded_ref.get("max", float('inf'))
            unit = hardcoded_ref.get("unit", "")
        else:
            lines.append(f"| {param} | {value} | | | |")
            continue
            
        # Durum belirleme
        if value < min_val:
            status = "**Düşük**"
        elif value > max_val:
            status = "**Yüksek**"
        else:
            status = "Normal"
            
        # Float görünümünü temizle (7.0 -> 7, 7.5 -> 7.5)
        def fmt(v):
            if isinstance(v, float) and v == float('inf'):
                return "Belirsiz"
            return f"{v:g}" if isinstance(v, (int, float)) else str(v)
            
        ref_str = f"{fmt(min_val)} - {fmt(max_val)}"
        
        lines.append(f"| {param} | {fmt(value)} | {unit} | {ref_str} | {status} |")
        
    return "\n".join(lines)

if __name__ == "__main__":
    try:
        # Test bloğu
        print("--- Referans Aralıkları Test ---")
        hgb_male = get_reference_range("HGB", "male", 30)
        wbc_adult = get_reference_range("WBC", "female", 45)
        
        print(f"Erkek HGB Referans: {hgb_male}")
        print(f"Kadın WBC Referans (Adult fallback): {wbc_adult}")
        
        test_hgb_critical = 6.5
        print(f"HGB {test_hgb_critical} kritik mi?: {is_critical('HGB', test_hgb_critical)}")
        
        print("\nReference ranges module successfully loaded and tested.")
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
