"""
HematoAI için veri modelleri tanımlamaları.
Modüller arası veri transferi bu TypedDict yapıları üzerinden sağlanır.
"""

from typing import TypedDict, List, Dict, Any

class PatientInfo(TypedDict):
    age: int
    gender: str  # "male" / "female"
    sample_date: str

class CBCValues(TypedDict):
    WBC: float
    RBC: float
    HGB: float
    HCT: float
    MCV: float
    MCH: float
    MCHC: float
    PLT: float
    NEUTROPHIL: float
    LYMPHOCYTE: float
    MONOCYTE: float
    EOSINOPHIL: float
    BASOPHIL: float
    RDW: float
    PDW: float
    MPV: float

class PreprocessorResult(TypedDict):
    raw_values: CBCValues
    normalized_values: Dict[str, float]
    out_of_range: List[str]
    critical_values: List[str]
    patient_info: PatientInfo
    raw_text: str
    pdf_ref_ranges: Dict[str, Dict[str, float]]

class PredictorResult(TypedDict):
    primary_risk: str
    confidence: float
    top3_risks: List[Dict[str, Any]]
    critical_values: List[str]

class ExplainerResult(TypedDict):
    shap_values: Dict[str, float]
    feature_importance: Dict[str, float]
    explanation_text: str
    plot_paths: List[str]

class RAGResult(TypedDict):
    retrieved_docs: List[Dict[str, Any]]
    similarity_scores: List[float]
    sources: List[str]

class FinalReport(TypedDict):
    markdown_content: str
    pdf_path: str
    timestamp: str
    risk_level: str

if __name__ == "__main__":
    import datetime
    
    # Test bloğu
    try:
        sample_patient: PatientInfo = {
            "age": 45,
            "gender": "male",
            "sample_date": datetime.datetime.now().strftime("%Y-%m-%d")
        }
        print("Data models module successfully loaded and tested.")
        print(f"Sample Patient: {sample_patient}")
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
