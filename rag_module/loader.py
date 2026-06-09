"""
Doküman Yükleyici (Loader) Modülü.
PDF ve CSV dosyalarını okur, metinleri 500 token'lık parçalara (chunk) böler
ve metadata (kaynak, sayfa vb.) ekler.
"""

import os
import pandas as pd
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def load_and_split_document(file_path: str, source_name: str = None) -> List[Document]:
    """
    Belirtilen dosyayı okur ve chunk'lara böler.
    
    Args:
        file_path (str): Dosya yolu (PDF veya CSV)
        source_name (str): Metadata için özel kaynak adı (opsiyonel)
        
    Returns:
        List[Document]: Chunk'lanmış LangChain doküman listesi
    """
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dosya bulunamadı: {file_path}")
            
        ext = os.path.splitext(file_path)[1].lower()
        documents = []
        
        # Dosya tipine göre yükleme
        if ext == '.pdf':
            loader = PyPDFLoader(file_path)
            raw_docs = loader.load()
            for doc in raw_docs:
                if source_name:
                    doc.metadata["source_name"] = source_name
                documents.append(doc)
                
        elif ext == '.csv':
            # CSV okuma
            df = pd.read_csv(file_path)
            # Her satırı bir doküman olarak alıyoruz
            for index, row in df.iterrows():
                content = " | ".join([f"{col}: {val}" for col, val in row.items()])
                meta = {"source": file_path, "row": index}
                if source_name:
                    meta["source_name"] = source_name
                documents.append(Document(page_content=content, metadata=meta))
        else:
            raise ValueError(f"Desteklenmeyen dosya formatı: {ext}")
            
        # 500 token chunk, 50 overlap
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )
        
        split_docs = text_splitter.split_documents(documents)
        return split_docs
        
    except Exception as e:
        print(f"Doküman yükleme hatası ({file_path}): {str(e)}")
        return []

import pypdf
import re
from io import BytesIO

def _extract_pdf_reference_ranges(text: str) -> dict:
    """
    PDF metninden her CBC parametresi için referans aralığını (MIN–MAX) çeker.
    Örnek satır: "MONOCYTE Monosit 4.8 % 2.0-10.0 ✓ Normal"
    Bu satırdan {"MONOCYTE": {"min": 2.0, "max": 10.0}} üretilir.
    """
    # Her parametre için aranacak anahtar kelimeler
    param_keywords = {
        'WBC':        ['WBC', r'L[oö]kosit'],
        'RBC':        ['RBC', 'Eritrosit'],
        'HGB':        ['HGB', 'H[ea]moglobin'],
        'HCT':        ['HCT', 'Hematokrit'],
        'MCV':        ['MCV'],
        'MCH':        [r'MCH(?!C)'],
        'MCHC':       ['MCHC'],
        'PLT':        ['PLT', r'Trombosit(?!\s*Da)'],
        'NEUTROPHIL': ['NEUTROPHIL', r'N[oö]trofil'],
        'LYMPHOCYTE': ['LYMPHOCYTE', 'Lenfosit'],
        'MONOCYTE':   ['MONOCYTE', 'Monosit'],
        'EOSINOPHIL': ['EOSINOPHIL', 'Eozinofil'],
        'BASOPHIL':   ['BASOPHIL', 'Bazofil'],
        'RDW':        ['RDW'],
        'MPV':        ['MPV'],
        'PDW':        ['PDW'],
    }
    
    ranges = {}
    for param, keywords in param_keywords.items():
        for kw in keywords:
            # Parametre adından sonra, SATIR SONLARI DAHİL değerleri atlayarak MIN-MAX desenini ara.
            # .{{0,120}}? ile ad ile referans aralığı arasındaki boşluk/değerleri geçiyoruz.
            # re.DOTALL flag'i ile \n karakterlerini de geçebiliriz.
            pattern = rf'(?i){kw}.{{0,120}}?(?<!\d)(\d+[\.,]?\d*)\s*[-–—]\s*(\d+[\.,]?\d*)'
            match = re.search(pattern, text, flags=re.DOTALL)
            if match:
                try:
                    min_val = float(match.group(1).replace(',', '.'))
                    max_val = float(match.group(2).replace(',', '.'))
                    if min_val < max_val:  # Mantık kontrolü
                        ranges[param] = {"min": min_val, "max": max_val}
                        break
                except ValueError:
                    continue
    return ranges


def parse_cbc_from_pdf(file_obj) -> dict:
    """
    PDF laboratuvar raporundan Regex ile CBC değerlerini ve referans aralıklarını çeker.
    """
    try:
        reader = pypdf.PdfReader(file_obj)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
            
        # PDF'den metin çekerken değer ile birim (örn: 7.210³) bitişik gelirse 
        # regex'in 7.210 olarak algılamasını engellemek için birimlerin başına boşluk ekliyoruz.
        text = text.replace("10³", " 10³").replace("10⁶", " 10⁶").replace("10^", " 10^")
        
        # ================================================================
        # DEĞER ÇIKARMA PATTERN'LERİ
        # [^\d]{0,80}? : Parametre adı ile değer arasındaki Türkçe isim,
        # birim sembolü, tab/boşluk, SATIR SONU vb. her türlü non-digit 
        # metni atlar. \n dahil — çünkü bazı PDF çıkarıcılar parametre
        # adı ile değeri farklı satırlara koyar.
        # ================================================================
        patterns = {
            'WBC':        r'(?i)(?:WBC|L[oö]kosit|Beyaz\s*Kan)[^\d]{0,80}?(\d+[\.,]?\d*)',
            'RBC':        r'(?i)(?:RBC|Eritrosit|K[iı]rm[iı]z[iı]\s*Kan)[^\d]{0,80}?(\d+[\.,]?\d*)',
            'HGB':        r'(?i)(?:HGB|H[ea]moglobin|Hb(?!\w))[^\d]{0,80}?(\d+[\.,]?\d*)',
            'HCT':        r'(?i)(?:HCT|Hematokrit)[^\d]{0,80}?(\d+[\.,]?\d*)',
            'MCV':        r'(?i)(?:MCV|Ort\.?\s*Eritrosit\s*Hacmi)[^\d]{0,80}?(\d+[\.,]?\d*)',
            'MCH':        r'(?i)(?:MCH(?!C)|Ort\.?\s*Eritrosit\s*Hgb)[^\d]{0,80}?(\d+[\.,]?\d*)',
            'MCHC':       r'(?i)(?:MCHC|Ort\.?\s*Hgb\s*Konsantr)[^\d]{0,80}?(\d+[\.,]?\d*)',
            'PLT':        r'(?i)(?:PLT|Trombosit(?!\s*Da))[^\d]{0,80}?(\d+[\.,]?\d*)',
            'NEUTROPHIL': r'(?i)(?:NEUTROPHIL|N[oö]trofil|N[eö]tr)[^\d]{0,80}?(\d+[\.,]?\d*)',
            'LYMPHOCYTE': r'(?i)(?:LYMPHOCYTE|Lenfosit|Lenf)[^\d]{0,80}?(\d+[\.,]?\d*)',
            'MONOCYTE':   r'(?i)(?:MONOCYTE|Monosit|Mono(?!\w))[^\d]{0,80}?(\d+[\.,]?\d*)',
            'EOSINOPHIL': r'(?i)(?:EOSINOPHIL|Eozinofil|Eoz)[^\d]{0,80}?(\d+[\.,]?\d*)',
            'BASOPHIL':   r'(?i)(?:BASOPHIL|Bazofil|Baz(?!\w))[^\d]{0,80}?(\d+[\.,]?\d*)',
            'RDW':        r'(?i)(?:RDW|Eritrosit\s*Da[gğ])[^\d]{0,80}?(\d+[\.,]?\d*)',
            'MPV':        r'(?i)(?:MPV|Ort\.?\s*Trombosit\s*Hacmi)[^\d]{0,80}?(\d+[\.,]?\d*)',
            'PDW':        r'(?i)(?:PDW|Trombosit\s*Da[gğ])[^\d]{0,80}?(\d+[\.,]?\d*)',
        }
        
        result = {}
        for param, pattern in patterns.items():
            match = re.search(pattern, text)
            if match:
                val_str = match.group(1).replace(',', '.')
                try:
                    value = float(val_str)
                    result[param] = value if value > 0 else 0.0
                except ValueError:
                    result[param] = 0.0
            else:
                result[param] = 0.0
                
        failed = [k for k, v in result.items() if v == 0.0]
        if failed:
            print(f"UYARI: Şu parametreler parse edilemedi: {failed}")
        
        # --- Referans Aralığı Çıkarma (PDF'den) ---
        pdf_ref_ranges = _extract_pdf_reference_ranges(text)
        result['_pdf_ref_ranges'] = pdf_ref_ranges
        
        # --- Yaş ve Cinsiyet Ayrıştırma ---
        # PDF'lerde Türkçe özel karakterler (ş, ı, İ) kaybolabiliyor.
        # "YAS: 34", "Yaş: 34", "Age: 34" gibi tüm varyasyonlar destekleniyor.
        age = None
        age_match = re.search(r'(?:YAS|Ya[sş]|Age)\s*[:\s]\s*(\d{1,3})', text, re.IGNORECASE)
        if age_match:
            age = int(age_match.group(1))
        
        # "CINSIYET: Kadin", "Cinsiyet: Kadın", "Gender: Male", "Sex: F" vb.
        gender = None
        gender_match = re.search(
            r'(?:CINSIYET|Cinsiyet|Gender|Sex)\s*[:\s]\s*(Erkek|Kad[iı]n|Male|Female|[MF]\b)',
            text, re.IGNORECASE
        )
        if gender_match:
            raw_gender = gender_match.group(1).strip().lower()
            if raw_gender in ('erkek', 'male', 'm'):
                gender = 'male'
            elif raw_gender in ('kadın', 'kadin', 'female', 'f'):
                gender = 'female'
        
        result['_age'] = age
        result['_gender'] = gender
        
        # "Tarih: 23.05.2026", "Date: 23.05.2026"
        date = None
        date_match = re.search(r'(?:Tarih|Date)\s*[:\s]\s*(\d{1,2}[\./-]\d{1,2}[\./-]\d{2,4})', text, re.IGNORECASE)
        if date_match:
            date = date_match.group(1)
        result['_date'] = date
        result['_raw_text'] = text
            
        return result
    except Exception as e:
        print(f"PDF ayrıştırma hatası: {str(e)}")
        return {}


if __name__ == "__main__":
    # Test bloğu
    try:
        print("Loader test ediliyor...")
        # Test için geçici bir CSV oluşturalım
        test_csv = "test_loader.csv"
        pd.DataFrame({"Parametre": ["WBC", "HGB"], "Anlamı": ["Lökosit", "Hemoglobin"]}).to_csv(test_csv, index=False)
        
        docs = load_and_split_document(test_csv, source_name="Test Verisi")
        print(f"{len(docs)} adet chunk oluşturuldu.")
        for i, doc in enumerate(docs):
            print(f"Chunk {i+1}:\nİçerik: {doc.page_content}\nMetadata: {doc.metadata}\n")
            
        if os.path.exists(test_csv):
            os.remove(test_csv)
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
