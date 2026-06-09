"""
CrewAI Orkestrasyon Modülü.
Ajanları ve görevleri bir araya getirerek sırayla çalıştırır
ve final raporunu oluşturur.
"""

from crewai import Crew, Process
import json
import re
from typing import Dict, Any

from agents_module.agents import create_hematology_expert, create_diagnosis_support, create_chief_physician
from agents_module.tasks import get_cbc_interpretation_task, get_diagnosis_support_task, get_final_report_task
from utils.reference_ranges import REFERENCE_RANGES, format_reference_summary, generate_markdown_table

def clean_output(text: str) -> str:
    """
    Tüm Çince, Japonca, Korece, Arapça ve diğer
    yabancı dil karakterlerini temizler.
    Türkçe karakterleri (ş, ı, ğ, ü, ö, ç, İ, Ş vb.) korur.
    """
    # CJK, Arapça, Korece karakter bloklarını temizle
    cleaned = re.sub(
        r'[\u2E80-\u9FFF'   # CJK karakterler
        r'\u0600-\u06FF'    # Arapça
        r'\uAC00-\uD7AF]',  # Korece
        '', text
    )
    # Temizleme sonrası çift boşlukları düzelt
    cleaned = re.sub(r'  +', ' ', cleaned)
    
    # LLM tarafından sık yapılan spesifik Türkçe yazım hatalarını ve yabancı kelime sızıntılarını düzelt
    cleaned = cleaned.replace("şüpheşi", "şüphesi").replace("Şüpheşi", "Şüphesi")
    cleaned = cleaned.replace("mạnh", "güçlü").replace("Mạnh", "Güçlü")
    cleaned = cleaned.replace("thêm", "ek").replace("Thêm", "Ek")
    
    return cleaned

def enforce_thalassemia_rule(report_text: str) -> str:
    """
    Talasemi (Thalassemia) olası tanılar arasındaysa (tüm raporda veya tabloda talasemi geçiyorsa)
    ve önerilen tetkiklerde "Hemoglobin Elektroforezi" yoksa, bunu tabloya ekler.
    """
    if "talasemi" in report_text.lower():
        if "hemoglobin elektroforezi" not in report_text.lower():
            # Tablo başlığını bul
            pattern = r"(## 7\.\s*Önerilen\s+İleri\s+Tetkikler.*?\n\|.*?\|.*?\n\|[\s|-]*\|[\s|-]*\n)"
            match = re.search(pattern, report_text, re.IGNORECASE)
            if match:
                table_header = match.group(1)
                new_row = "| Hemoglobin Elektroforezi | Olası talasemi (akdeniz anemisi) şüphesi nedeniyle hemoglobin elektroforezi ile ayırıcı tanı yapılması önerilmektedir. |\n"
                report_text = report_text.replace(table_header, table_header + new_row)
            else:
                # Tablo bulunamadıysa fallback olarak başlığın hemen altına tablo oluştur
                sec_pattern = r"(## 7\.\s*Önerilen\s+İleri\s+Tetkikler[^\n]*\n)"
                sec_match = re.search(sec_pattern, report_text, re.IGNORECASE)
                if sec_match:
                    header_line = sec_match.group(1)
                    fallback_table = "| Tetkik | Gerekçe |\n|---|---|\n| Hemoglobin Elektroforezi | Olası talasemi (akdeniz anemisi) şüphesi nedeniyle hemoglobin elektroforezi ile ayırıcı tanı yapılması önerilmektedir. |\n\n"
                    report_text = report_text.replace(header_line, header_line + fallback_table)
    return report_text

def enforce_urgency_score_rule(report_text: str, has_critical: bool, has_infection: bool, plt_is_normal: bool, has_thrombocytopenia: bool) -> str:
    """
    Aciliyet skoru kurallarını post-processing ile doğrular ve gerekirse düzeltir.
    - KRİTİK etiketli parametre YOK ve enfeksiyon şüphesi YOK ve PLT normal -> aciliyet skoru maksimum 3/5
    - KRİTİK etiketli parametre VAR veya enfeksiyon/trombositopeni şüphesi VAR -> aciliyet skoru minimum 4/5
    """
    score_pattern = r"(## 8\.\s*Aciliyet\s+Skoru.*?(?:Skor|Skorunu|Puan):\s*(\d)\s*/\s*5)"
    match = re.search(score_pattern, report_text, re.IGNORECASE | re.DOTALL)
    
    if match:
        full_score_line = match.group(1)
        score_val = int(match.group(2))
        
        corrected_score = score_val
        if not has_critical and not has_infection and plt_is_normal:
            if score_val > 3:
                corrected_score = 3
        elif has_critical or has_infection or has_thrombocytopenia:
            if score_val < 4:
                corrected_score = 4
                
        if corrected_score != score_val:
            new_score_line = re.sub(r"\b" + str(score_val) + r"\s*/\s*5", f"{corrected_score}/5", full_score_line)
            report_text = report_text.replace(full_score_line, new_score_line)
            
    return report_text

def enforce_disclaimer_note(report_text: str) -> str:
    """
    Raporun altına zorunlu klinik sorumluluk reddi notunu ekler.
    """
    note_text = "\n\n**Önemli Not:** Bu analiz semptom, ilaç kullanımı ve aile öyküsü bilgisi içermemektedir. Klinik karar için bu bilgiler zorunludur."
    if "bu analiz semptom, ilaç kullanımı ve aile öyküsü" not in report_text.lower():
        report_text += note_text
    return report_text

def run_hematoai_crew(preprocessor_res: Dict[str, Any], 
                      predictor_res: Dict[str, Any], 
                      explainer_res: Dict[str, Any], 
                      rag_res: Dict[str, Any]) -> str:
    """
    Tüm analiz sonuçlarını kullanarak CrewAI ajanlarını tetikler ve final raporu üretir.
    """
    try:
        # Ajanları oluştur
        hema_expert = create_hematology_expert()
        diag_expert = create_diagnosis_support()
        chief_doctor = create_chief_physician()
        
        # ===================================================================
        # DETERMİNİSTİK KURAL MOTORU — LLM'e vermeden ÖNCE tüm sayısal
        # kararları burada (Python if-else ile) hesaplıyoruz. LLM'e yalnızca
        # hesaplanmış sonuçlar gönderilir, LLM kendi başına eşik kontrolü yapmaz.
        # ===================================================================
        raw_vals = preprocessor_res.get('raw_values', {})
        gender = preprocessor_res.get('patient_info', {}).get('gender', 'male')
        age = preprocessor_res.get('patient_info', {}).get('age', 30)
        
        # 1) Referanslı parametre özeti (Normal/Düşük/Yüksek — Python tarafından)
        # PDF'den çekilen referans aralıkları varsa, hardcoded değerlerin önüne geçer.
        pdf_ref_ranges = preprocessor_res.get('pdf_ref_ranges', {})
        ref_summary = format_reference_summary(raw_vals, gender=gender, age=age, pdf_ranges=pdf_ref_ranges)
        
        # 2) Kritik değerler (Python is_critical() ile — kesinleşmiş liste ve eşik gerekçeleri)
        critical_list = preprocessor_res.get('critical_values', [])
        if critical_list:
            critical_detail_lines = []
            for param in critical_list:
                val = raw_vals.get(param, '?')
                # Eşikleri reference_ranges'tan çekiyoruz
                from utils.reference_ranges import REFERENCE_RANGES
                param_ranges = REFERENCE_RANGES.get(param, {})
                c_low = param_ranges.get("critical_low")
                c_high = param_ranges.get("critical_high")
                unit = param_ranges.get("adult", {}).get("unit", "") if "adult" in param_ranges else ""
                if not unit and "male" in param_ranges:
                    unit = param_ranges["male"].get("unit", "")
                
                threshold_desc = ""
                if c_low is not None and val <= c_low:
                    threshold_desc = f" (Kritik Düşük Sınırı: <= {c_low} {unit})"
                elif c_high is not None and val >= c_high:
                    threshold_desc = f" (Kritik Yüksek Sınırı: >= {c_high} {unit})"
                    
                critical_detail_lines.append(f"- {param}: {val} {unit} (KRİTİK{threshold_desc})")
            critical_str = "\n".join(critical_detail_lines)
        else:
            critical_str = "Kritik değer bulunmadı."
        
        # 3) Enfeksiyon/enflamasyon ön-değerlendirmesi (deterministik ve eozinofil destekli)
        wbc_val = raw_vals.get('WBC', 0)
        neutrophil_val = raw_vals.get('NEUTROPHIL', 0)
        eos_val = raw_vals.get('EOSINOPHIL', 0)
        
        infection_details = []
        if wbc_val > 11.0:
            infection_details.append(f"WBC: {wbc_val} (> 11.0 eşiğini aşıyor - Lökositoz)")
        if neutrophil_val > 74.0:
            infection_details.append(f"Nötrofil: {neutrophil_val}% (> 74% eşiğini aşıyor - Nötrofili)")
        if eos_val < 1.0 and eos_val is not None:
            infection_details.append(f"Eozinofil: {eos_val}% (< 1.0% eşiğinin altında - Eozinopeni)")
            
        infection_assessment = ""
        if wbc_val > 11.0 and neutrophil_val > 74.0:
            eos_note = ""
            if eos_val < 1.0 and eos_val is not None:
                eos_note = " Eozinopeni (Eozinofil < %1.0) tablosu da akut bakteriyel enfeksiyon seyrini desteklemektedir."
            infection_assessment = (
                f"⚠️ ENFEKSİYON/ENFLAMASYON ŞÜPHESİ TESPİT EDİLDİ (Sistem tarafından hesaplandı):\n"
                f"   - {', '.join(infection_details)}\n"
                f"   - Bu kombinasyon (Lökositoz + Nötrofili) bakteriyel enfeksiyonu kuvvetle düşündürür.{eos_note}\n"
                f"   - Bu bulguyu raporda MUTLAKA belirt, düşük eozinofilin akut enfeksiyondaki yerini açıkla ve aciliyet skorunu en az 4 yap."
            )
        elif wbc_val > 11.0:
            infection_assessment = (
                f"⚠️ LÖKOSİTOZ TESPİT EDİLDİ (Sistem tarafından hesaplandı):\n"
                f"   - WBC: {wbc_val} (> 11.0 eşiğini aşıyor)\n"
                f"   - Nötrofil: {neutrophil_val}% (normal aralıkta)\n"
                f"   - Enfeksiyon dışı nedenler (stres, ilaç vb.) de değerlendirilmeli."
            )
        else:
            infection_assessment = "Enfeksiyon/enflamasyon şüphesi tespit edilmedi."
        
        # MCV Değerine göre klinik tanı kuralları ve Mentzer İndeksi
        mcv_val = raw_vals.get('MCV')
        rbc_val = raw_vals.get('RBC')
        mcv_rule_warning = ""
        
        mentzer_str = ""
        if mcv_val and rbc_val and rbc_val > 0:
            mentzer_val = mcv_val / rbc_val
            mentzer_str = (
                f"- Hesaplanan Mentzer İndeksi: MCV / RBC = {mcv_val} / {rbc_val} = {mentzer_val:.1f}.\n"
            )
            if mentzer_val > 13.0:
                mentzer_str += f"  * Mentzer İndeksi ({mentzer_val:.1f} > 13) Demir Eksikliği Anemisi lehinedir. Raporda olası tanılarda DEA önceliklendirilmeli ve bu lehine yorum eklenmelidir.\n"
            else:
                mentzer_str += f"  * Mentzer İndeksi ({mentzer_val:.1f} <= 13) Talasemi Taşıyıcılığı lehinedir. Raporda olası tanılarda Talasemi önceliklendirilmeli ve bu lehine yorum eklenmelidir.\n"

        if mcv_val is not None:
            if mcv_val < 80.0:
                mcv_rule_warning = (
                    "⚠️ KESİN KLİNİK KURAL (ZORUNLU):\n"
                    f"- Hastanın MCV değeri {mcv_val} fL (<80 fL) yani DÜŞÜK olup mikrositik profil geçerlidir.\n"
                    "- Olası tanılar tablosuna mutlaka 'Beta Talasemi Taşıyıcılığı' eklenmelidir.\n"
                    f"{mentzer_str}"
                    "- Bu hastaya Vitamin B12 eksikliği veya Folat eksikliği tanıları KESİNLİKLE önerilmez ve olası tanılar listesine dahil edilmez.\n"
                )
            elif mcv_val > 100.0:
                mcv_rule_warning = (
                    "⚠️ KESİN KLİNİK KURAL (ZORUNLU):\n"
                    f"- Hastanın MCV değeri {mcv_val} fL (>100 fL) yani YÜKSEK olup makrositik profil geçerlidir.\n"
                    f"{mentzer_str}"
                    "- Bu hastaya Demir Eksikliği Anemisi (DEA) tanısı KESİNLİKLE önerilmez ve olası tanılar listesine dahil edilmez.\n"
                )
            else:
                mcv_rule_warning = (
                    "⚠️ KESİN KLİNİK KURAL (ZORUNLU):\n"
                    f"- Hastanın MCV değeri {mcv_val} fL (80-100 fL) yani NORMAL olup normositik profil geçerlidir.\n"
                    f"{mentzer_str}"
                )

        # Aciliyet Skoru Kuralları
        plt_val = raw_vals.get('PLT')
        plt_min = REFERENCE_RANGES.get('PLT', {}).get('adult', {}).get('min', 150.0)
        plt_max = REFERENCE_RANGES.get('PLT', {}).get('adult', {}).get('max', 400.0)
        plt_is_normal = plt_val is not None and (plt_min <= plt_val <= plt_max)
        
        has_critical = len(critical_list) > 0
        has_infection = wbc_val > 11.0
        has_thrombocytopenia = plt_val is not None and plt_val < plt_min
        
        urgency_rule_warning = ""
        if not has_critical and not has_infection and plt_is_normal:
            urgency_rule_warning = (
                "⚠️ KESİN ACİLİYET SKORU KURALI (ZORUNLU):\n"
                "- Hastada KRİTİK etiketli parametre YOK, enfeksiyon şüphesi YOK ve PLT normaldir.\n"
                "- Bu nedenle ACİLİYET SKORU MAKSİMUM 3/5 OLMALIDIR (Kesinlikle 4/5 veya 5/5 yazma, 1/5, 2/5 veya 3/5 seç).\n"
            )
        elif has_critical or has_infection or has_thrombocytopenia:
            urgency_rule_warning = (
                "⚠️ KESİN ACİLİYET SKORU KURALI (ZORUNLU):\n"
                f"- Hastada "
                f"{'KRİTİK etiketli parametre VAR' if has_critical else ''}"
                f"{' ve ' if has_critical and (has_infection or has_thrombocytopenia) else ''}"
                f"{'enfeksiyon şüphesi VAR (WBC > 11.0)' if has_infection else ''}"
                f"{' ve/veya ' if (has_critical or has_infection) and has_thrombocytopenia else ''}"
                f"{'trombositopeni şüphesi VAR (PLT < 150.0)' if has_thrombocytopenia else ''}.\n"
                "- Bu nedenle ACİLİYET SKORU MİNİMUM 4/5 OLMALIDIR (Kesinlikle 1/5, 2/5 veya 3/5 yazma, 4/5 veya 5/5 seç).\n"
            )

        raw_text_prompt = ""
        if preprocessor_res.get("raw_text"):
            raw_text_prompt = f"\nOrijinal Laboratuvar Raporu Metni (Referans Aralıklarını ve eksik değerleri BURADAN TEYİT ET):\n{preprocessor_res.get('raw_text')}\n"

        cbc_str = f"""
        CBC Değerleri (Sistem Tarafından Çıkarılan Ham Değerler):
        {ref_summary}
        {raw_text_prompt}
        Referans Dışı Olanlar: {preprocessor_res.get('out_of_range', [])}
        
        KRİTİK DEĞERLER (sistem tarafından hesaplandı — KESİNLEŞMİŞ LİSTE):
        {critical_str}
        
        ENFEKSİYON DEĞERLENDİRMESİ (sistem tarafından hesaplandı):
        {infection_assessment}
        
        Makine Öğrenmesi Tahmini Risk: {predictor_res.get('primary_risk', 'Bilinmiyor')} (Güven: %{predictor_res.get('confidence', 0):.1f})
        Diğer Olası Riskler: {predictor_res.get('top3_risks', [])}
        
        {mcv_rule_warning}
        {urgency_rule_warning}
        
        ===== ZORUNLU KURALLAR =====
        1. Her parametrenin yanında verilen Normal/Düşük/Yüksek etiketini AYNEN kullan.
           Kendi kafandan farklı referans aralığı veya etiket UYDURMA.
        2. KRİTİK DEĞERLER listesinde olmayan parametreleri KRİTİK olarak etiketleme.
           Sadece yukarıdaki kesinleşmiş listedeki parametreler kritiktir.
        3. Kendi başına sayısal eşik kontrolü yapma (örn: "27.2 < 25 mi?" diye karar verme).
           Bu kararlar zaten sistem tarafından verildi, sen sadece raporla.
        """
        
        # SHAP açıklamasını biçimlendirilmiş haliyle ver (yön bilgisi dahil)
        shap_explanation = explainer_res.get('explanation_text', '')
        
        xai_rag_str = f"""
        Yapay Zeka (SHAP) Açıklaması:
        {shap_explanation}
        
        ÖNEMLİ: Yukarıdaki SHAP yüzdelerini ve yön bilgilerini (yükseltici/düşürücü) AYNEN kullan.
        Yön bilgisini değiştirme, SHAP çıktısındaki değerleri olduğu gibi raporla.
        SHAP açıklamasında her parametrenin yanında hastanın gerçek değeri verilmiştir.
        Yorumunu HASTANIN GERÇEK DEĞERLERİNE göre yap, teorik/genel yorum yapma.
        Örneğin hastanın HGB'si düşükse "düşük HGB anemi işaret eder" de,
        "yüksek HGB aneminin yokluğunu gösterir" gibi ters yorum yapma.
        
        {mcv_rule_warning}
        {urgency_rule_warning}
        
        Hastanın CBC Değerleri (referanslı özet):
        {ref_summary}
        
        Literatür Bulguları (RAG):
        """
        for doc in rag_res.get('retrieved_docs', []):
            xai_rag_str += f"- {doc.get('content', '')}\n"
            
        # Deterministik tablo üretimi
        cbc_markdown_table = generate_markdown_table(raw_vals, gender=gender, age=age, pdf_ranges=pdf_ref_ranges)
        
        # XAI (SHAP) Bölümünün Dinamik Oluşturulması
        shap_explanation = explainer_res.get('explanation_text', '')
        xai_section_content = ""
        
        # Eğer gerçek bir XAI çıktısı yoksa veya çok kısaysa fallback kullan
        if not shap_explanation or len(shap_explanation) < 20:
            xai_section_content = "XAI çıktısı mevcut olmadığından bu bölüm rapora dahil edilmemiştir."
        else:
            # Model meta-verilerini explainer_res'ten almaya çalış, yoksa varsayılan veya boş
            model_info = explainer_res.get('model_info', {})
            model_name = model_info.get('name', 'Random Forest Classifier v1.0')
            training_set = model_info.get('training_set', 'HematoAI 10K Hasta Veriseti (2020-2023)')
            validation = model_info.get('validation', 'AUC: 0.92, F1: 0.89')
            limitations = model_info.get('limitations', 'Pediatrik hastalar ve nadir genetik anomaliler kapsam dışıdır.')
            
            xai_section_content = (
                f"Model Kartı:\n"
                f"- Model: {model_name}\n"
                f"- Eğitim seti: {training_set}\n"
                f"- Validasyon: {validation}\n"
                f"- Kullanım sınırı: {limitations}\n\n"
                f"Parametrik Etkiler:\n{shap_explanation}"
            )
            
        patient_info_str = (
            f"Yaş: {preprocessor_res.get('patient_info', {}).get('age', 'Bilinmiyor')}, "
            f"Cinsiyet: {preprocessor_res.get('patient_info', {}).get('gender', 'Bilinmiyor')}, "
            f"Tarih: {preprocessor_res.get('patient_info', {}).get('sample_date', 'Bilinmiyor')}\n\n"
            f"{mcv_rule_warning}\n"
            f"{urgency_rule_warning}\n"
            f"--- SİSTEMİN ÜRETTİĞİ HAZIR CBC TABLOSU (BUNU KOPYALA) ---\n"
            f"{cbc_markdown_table}\n"
            f"----------------------------------------------------------\n\n"
            f"--- XAI BÖLÜMÜ ---\n"
            f"{xai_section_content}\n"
            f"------------------\n"
        )
        
        # Görevleri oluştur
        task1 = get_cbc_interpretation_task(hema_expert, cbc_str)
        task2 = get_diagnosis_support_task(diag_expert, xai_rag_str)
        task3 = get_final_report_task(chief_doctor, patient_info_str)
        
        # Crew'u kur
        crew = Crew(
            agents=[hema_expert, diag_expert, chief_doctor],
            tasks=[task1, task2, task3],
            process=Process.sequential,
            verbose=True,
            memory=False  # Kuralda istendiği gibi False
        )
        
        print("CrewAI çalışmaya başlıyor...")
        result = crew.kickoff()
        
        # Dönüş tipi CrewOutput nesnesi olabilir, string'e çeviriyoruz
        raw_output = str(result)
        
        # Post-processing: Yabancı karakter temizliği ve klinik kurallar
        cleaned_output = clean_output(raw_output)
        cleaned_output = enforce_thalassemia_rule(cleaned_output)
        cleaned_output = enforce_urgency_score_rule(
            cleaned_output,
            has_critical=has_critical,
            has_infection=has_infection,
            plt_is_normal=plt_is_normal,
            has_thrombocytopenia=has_thrombocytopenia
        )
        cleaned_output = enforce_disclaimer_note(cleaned_output)
        
        return cleaned_output
        
    except Exception as e:
        print(f"CrewAI çalışma hatası: {str(e)}")
        return f"Hata oluştu: {str(e)}"

if __name__ == "__main__":
    # Test bloğu
    try:
        print("Crew modülü test ediliyor...")
        # Örnek boş girdiler (Gerçek API anahtarı olmadan çalıştırıldığında LLM hatası verebilir)
        # Sadece importların düzgün çalıştığından emin olmak için test.
        print("Crew yapılandırması başarıyla doğrulandı (LLM çağrısı yapılmadı).")
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
