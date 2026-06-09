"""
Ajan Tanımlama Modülü.
CrewAI kullanılarak 3 farklı yapay zeka ajanı (Hematoloji Uzmanı, 
Tanı Destek Uzmanı ve Başhekim) oluşturulur.
Groq API üzerinden llama-3.3-70b-versatile modeli kullanılır.
"""

import os
import time
import litellm
from crewai import Agent, LLM
from dotenv import load_dotenv

# .env dosyasını yükle (GROQ_API_KEY içerdiğinden emin olunmalıdır)
load_dotenv()

# --- Groq uyumluluk yaması ve Hız Sınırlayıcı (Rate Limiter) ---
# CrewAI, Anthropic tarzı önbellek için mesajlara 'cache_breakpoint' ekler.
# Groq API bu alanı desteklemez ve reddeder. Ayrıca Groq ücretsiz katmanındaki
# 12,000 TPM limitini aşmamak için ardışık istekler arasına bekleme ekliyoruz.
_original_completion = litellm.completion
_last_call_time = 0.0

def _patched_completion(*args, **kwargs):
    global _last_call_time
    # Groq ücretsiz katmanı TPM limitlerini aşmamak için istekler arasına en az 15 saniye koyuyoruz
    current_time = time.time()
    elapsed = current_time - _last_call_time
    if elapsed < 15.0:
        sleep_time = 15.0 - elapsed
        time.sleep(sleep_time)
    
    if "messages" in kwargs:
        for msg in kwargs["messages"]:
            msg.pop("cache_breakpoint", None)
            
    res = _original_completion(*args, **kwargs)
    _last_call_time = time.time()
    return res

litellm.completion = _patched_completion

# CrewAI v1.x uses LiteLLM internally — Groq is accessed via the "groq/" prefix.
# The GROQ_API_KEY environment variable is read automatically by LiteLLM.
# max_tokens=1500 parametresi, istek başına ayrılan/talep edilen token miktarını düşürerek rate limit riskini azaltır.
GROQ_LLM = LLM(
    model="groq/llama-3.3-70b-versatile",
    temperature=0,
    max_tokens=1500,
)

TURKISH_RULE = """
KRİTİK KURAL: Tüm çıktılar yalnızca Türkçe üretilmelidir.
Başka bir dile ait kelime, karakter, ifade veya terim (örneğin "mạnh" gibi Vietnamca kelimeler ya da İngilizce kelimeler) kesinlikle içermemelidir.
Herhangi bir tıbbi açıklama veya gerekçe tamamen Türkçe karşılıklarıyla ifade edilmelidir.
"""

def create_hematology_expert() -> Agent:
    """CBC değerlerini yorumlayacak olan Hematoloji Uzmanı ajanını oluşturur."""
    return Agent(
        role="Kıdemli Hematoloji Uzmanı",
        goal="CBC değerlerini detaylı yorumla, anormal değerlerin klinik önemini açıkla.",
        backstory="15 yıllık deneyimli, özellikle anemi ve lösemi vakalarında uzmanlaşmış bir hematoloji doktorusun. Analitik ve titiz düşünürsün." + TURKISH_RULE,
        verbose=True,
        allow_delegation=False,
        llm=GROQ_LLM
    )

def create_diagnosis_support() -> Agent:
    """SHAP ve RAG sonuçlarını birleştirerek tanı destek raporu hazırlayan ajan."""
    return Agent(
        role="Klinik Karar Destek Uzmanı",
        goal="SHAP açıklamalarını ve RAG sonuçlarını kullanarak olası tanıları literatürle destekle.",
        backstory="Kanıta dayalı tıp uzmanısın. Yapay zeka çıktılarının (SHAP) ne anlama geldiğini hekimlerin anlayacağı şekilde açıklar ve bu bulguları medikal literatürle birleştirerek diferansiyel tanı üretirsin." + TURKISH_RULE,
        verbose=True,
        allow_delegation=False,
        llm=GROQ_LLM
    )

def create_chief_physician() -> Agent:
    """Tüm bulguları toparlayıp son kararı veren Başhekim ajanını oluşturur."""
    return Agent(
        role="Dahiliye ve Hematoloji Başhekimi",
        goal="Tüm bulguları bütünleşik değerlendir, öncelikli aksiyon planı oluştur ve nihai tıbbi raporu yaz.",
        backstory="Hastanenin başhekimi ve en tecrübeli dahiliye uzmanısın. Multidisipliner bir yaklaşıma sahipsin. Kararlarında hastanın aciliyet durumunu ve ileri tetkik ihtiyaçlarını net bir şekilde belirlersin." + TURKISH_RULE,
        verbose=True,
        allow_delegation=False,
        llm=GROQ_LLM
    )

if __name__ == "__main__":
    # Test bloğu
    try:
        print("Ajanlar oluşturuluyor...")
        agent1 = create_hematology_expert()
        agent2 = create_diagnosis_support()
        agent3 = create_chief_physician()
        
        print(f"Ajan 1: {agent1.role}")
        print(f"Ajan 2: {agent2.role}")
        print(f"Ajan 3: {agent3.role}")
        print("Agents module successfully tested.")
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
