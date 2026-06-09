"""
Görev (Task) Tanımlama Modülü.
Ajanların yürüteceği iş paketlerini belirler.
"""

from crewai import Task
from agents_module.agents import create_hematology_expert, create_diagnosis_support, create_chief_physician

def get_cbc_interpretation_task(agent, cbc_data_str: str) -> Task:
    """Hematoloji uzmanı için CBC yorumlama görevi."""
    
    description = f"""
    Aşağıdaki CBC (Tam Kan Sayımı) analiz verilerini incele:
    
    {cbc_data_str}
    
    Görevlerin:
    1. Referans dışı (anormal) değerleri listele ve her biri için klinik yorumunu yaz.
    2. Sistem tarafından hesaplanmış KRİTİK DEĞERLER ve ENFEKSİYON DEĞERLENDİRMESİ
       bölümlerini raporuna AYNEN aktar. Bu bölümlerdeki bilgileri değiştirme, 
       ekleme/çıkarma yapma, kendi başına yeniden hesaplama.
    3. Genel tabloya bakarak bir aciliyet skoru belirle (1=Normal/Rutin, 5=Çok Acil).
       - ACİLİYET SKORU KURALLARI:
         * KRİTİK etiketli parametre YOK ve enfeksiyon şüphesi YOK ve PLT normal ise aciliyet skoru en fazla 3/5 olmalıdır.
         * KRİTİK etiketli parametre VAR veya enfeksiyon/trombositopeni şüphesi VAR ise aciliyet skoru en az 4/5 olmalıdır.
    
    KESİN KURALLAR (İHLAL ETME):
    
    1. REFERANS ARALIĞI: Her parametrenin yanında verilen (Normal/Düşük/Yüksek) etiketini
       ve referans aralığını BİREBİR AYNEN kullan. Kesinlikle değiştirme, yuvarlama 
       veya kendi referans aralığını uydurma (Örn: 3.8-5.2 ise aynen öyle yaz).
       Eğer bir parametre "Normal" etiketliyse onu anormal olarak gösterme.
       Eğer bir parametre "Yüksek" veya "Düşük" etiketliyse onu normal olarak gösterme.
    
    2. KRİTİK DEĞERLER: Sadece "KRİTİK DEĞERLER" bölümünde listelenen parametreler
       kritiktir. Bu listede OLMAYAN bir parametreyi kritik olarak etiketleme.
       Kendi başına sayısal eşik kontrolü yapma (örneğin "27.2 < 25 mi?" diye karar verme).
       Sistem bu hesabı zaten yaptı ve sonucu sana verdi.
    
    3. ENFEKSİYON: "ENFEKSİYON DEĞERLENDİRMESİ" bölümündeki sonucu raporuna yaz.
       Eğer enfeksiyon/enflamasyon şüphesi tespit edildiyse, bunu açıkla ve 
       aciliyet skorunu en az 3 yap.
       
    4. ACİLİYET SKORU:
       - KRİTİK etiketli parametre YOK ve enfeksiyon şüphesi YOK ve PLT normal ise aciliyet skoru en fazla 3/5 olabilir.
       - KRİTİK etiketli parametre VAR veya enfeksiyon/trombositopeni şüphesi VAR ise aciliyet skoru en az 4/5 olmalıdır.
    
    Çıktı Formatı:
    Maddeler halinde net ve anlaşılır bir Markdown metni olmalıdır.
    """
    
    return Task(
        description=description,
        expected_output="Anormal değerlerin listesi, klinik anlamları, enfeksiyon değerlendirmesi ve 1-5 arası aciliyet skoru içeren Markdown formatında rapor.",
        agent=agent
    )

def get_diagnosis_support_task(agent, xai_and_rag_str: str) -> Task:
    """Tanı destek uzmanı için SHAP ve Literatür birleştirme görevi."""
    
    description = f"""
    Aşağıdaki Yapay Zeka (SHAP) analiz sonuçlarını ve RAG (Literatür Arama) bulgularını incele:
    
    {xai_and_rag_str}
    
    Görevlerin:
    1. Yapay Zeka SHAP çıktısını sade bir medikal dille açıkla (Hangi parametre riski neden artırmış?).
    2. RAG'dan gelen literatür bulgularıyla yapay zeka bulgularını sentezle ve kanıta dayalı destek sun.
    3. Bu bulgular ışığında olası 3 tanı (diferansiyel tanı) öner.
    4. Her tanı için olasılık yüzdesi tahmini yap ve bu olasılıkların kaynağını/metodolojisini (örn: "Model posterior olasılığı ile klinik kılavuz verilerinin sentezlenmiş konsensüs ağırlığı") tabloda veya altında net bir şekilde belirt.
    
    SHAP YORUMLAMA KURALI (ZORUNLU):
    SHAP açıklamasında her parametrenin yanında HASTANIN GERÇEK DEĞERİ verilmiştir.
    - Yorumunu SADECE hastanın gerçek değerlerine göre yap.
    - Teorik veya genel açıklama yapma. Örneğin hastanın HGB'si 9.8 g/dL (Düşük) ise
      "Düşük HGB değeri anemi riskini artırmaktadır" yaz.
      "Yüksek HGB aneminin yokluğunu gösterebilir" gibi hastanın tablosuyla
      çelişen ters yorumlar ASLA yapma.
    - KESİN KURAL: XAI parametrik etkiler bölümündeki referans değerleri ana CBC tablosundaki değerlerle birebir aynı olmalıdır. XAI bölümü için ayrıca referans değeri üretme, uydurma veya değiştirme.
    - İngilizce kelime kullanma ("absence", "indicates" vb. yerine Türkçe yaz).
    
    ENFEKSİYON/ENFLAMASYON DEĞERLENDİRME KURALLARI (ZORUNLU):
    - Hastada WBC ve/veya NÖTROFİL yüksekliği varsa, diferansiyel tanı tablosunda enfeksiyon/enflamasyon olasılığını MUTLAKA değerlendir.
    - Eğer EOZİNOFİL değeri düşük (Eozinopeni) ise, bunun akut bakteriyel enfeksiyon seyrinde nötrofili (nötrofil yüksekliği) ile klinik ilişkisini ve tanısal bağlantısını açıkla.
    
    DİFERANSİYEL TANI KURALLARI (ZORUNLU):
    - Önerdiğin 3 tanı HİYERARŞİK olmalıdır (Örn: Birincil Tanı -> Buna bağlı komplikasyonlar).
    - KESİN KURAL: "Trombositopeni", "Lökositoz", "Anemi" gibi bulguları ASLA tek başına bağımsız bir hastalık (tanı) olarak yazma. Bunlar klinik sonuçlardır.
      ❌ YANLIŞ TANI: "Trombositopeni"
      ✅ DOĞRU TANI: "İmmün Trombositopeni (ITP)", "Kemik İliği Baskılanması", "Viral Enfeksiyona Bağlı Trombositopeni", "Koagülopati", "Hipersplenizm" vb.
    - KESİN KURAL: "Hipokromik Anemi" veya "Mikrositik Hipokromik Anemi" ifadelerini olası tanılar listesinde bağımsız bir tanı olarak yazma. Bunlar tanı değil semptomdur/bulgudur. Kaldır veya "MCH düşüklüğüne bağlı hipokromi bulgusu" olarak gerekçe kısmında belirt.
    - Bir tanı diğerinin ALT TÜRÜ ise birleştir (Örn: "Demir Eksikliği Anemisi (Mikrositik Anemi)"). Ancak hastanın MCV'si normal ise bu birleştirmeyi yapma ve "Mikrositik Anemi" ifadesini kullanma.
    - Aynı patolojinin farklı isimlendirmelerini ayrı tanı gibi sunma.
    - KURAL: Hastanın "Kritik Değerler" listesinde yer alan her bir anormallik için "Olası Tanılar" tablosunda mutlaka bir karşılık oluştur. Trombositopeni gibi sekonder durumları atlama, ana tanıların komplikasyonu olarak tabloda (Gerekçe sütununda) göster.
    
    ANEMİ VE MCV DEĞERLENDİRME KURALLARI (ZORUNLU):
    - Mentzer İndeksini açık formülle ve sonucuyla raporda göster: "Mentzer İndeksi = MCV / RBC = [MCV] / [RBC] = [Sonuç]". Sonuç > 13 ise Demir Eksikliği Anemisi (DEA) lehine, <= 13 ise Talasemi Taşıyıcılığı lehine yorum ekle. "Yüksek" veya "Düşük" gibi nitelemeler yerine doğrudan bu sayısal kıyaslamayı belirt.
    - Hastada anemi (HGB ve/veya RBC düşüklüğü) varsa tanıları ve olasılıkları MCV değerine göre belirle:
      * MCV < 80 fL (Düşük MCV) → Mikrositik profil: Demir Eksikliği Anemisi (DEA) bu durumda yüksek olasılıklıdır (%60 gibi). Olası tanılar tablosuna mutlaka "Beta Talasemi Taşıyıcılığı" eklenmelidir. Vitamin B12 eksikliği veya Folat eksikliği tanısı KESİNLİKLE önerilmez ve listelenmez.
      * MCV > 100 fL (Yüksek MCV) → Makrositik profil: Vitamin B12 veya Folat eksikliği öncelikli olmalıdır. Demir Eksikliği Anemisi (DEA) tanısı KESİNLİKLE önerilmez ve listelenmez.
      * MCV normal (80 - 100 fL) → Normositik profil:
        - Demir Eksikliği Anemisini birincil tanı yapma ve olasılığını %20-25 civarında tut (erken evre/normositik seyir vurgusuyla).
        - Kronik Hastalık Anemisini birincil tanı olarak değerlendir ve olasılığını daha yüksek tut.
        - Klinik gerekçe sütununda veya rapor genelinde mutlaka "MCV normal (80-100 fL) olduğundan mikrositik anemi dışlanmalıdır" veya "normositik anemi ön plandadır" açıklamasını ekle.
        - Eğer Vitamin B12 veya Folat eksikliği olası tanılar arasına alınacaksa ve MCV değeri normal (80-100 fL) ise, bunun olasılığı en fazla %20 olarak belirlenmeli ve gerekçe bölümünde mutlaka "MCV normal olduğundan makrositik tablo beklenmez, ancak erken evre dışlanamaz" ifadesi kullanılmalıdır.
    
    Çıktı Formatı:
    Olası 3 tanıyı KESİNLİKLE aşağıdaki Markdown tablosu formatında üretmelisin.
    Tablo yapısını ( | ve - işaretlerini ) bozma:
    
    | Tanı | Olasılık | Kanıt |
    |---|---|---|
    | Örnek Tanı 1 | %X | RAG kanıtı... |
    | Örnek Tanı 2 | %Y | RAG kanıtı... |
    | Örnek Tanı 3 | %Z | RAG kanıtı... |
    """
    
    return Task(
        description=description,
        expected_output="SHAP analizi açıklaması ve olası 3 bağımsız tanıyı içeren tam formatlı Markdown tablo.",
        agent=agent
    )

def get_final_report_task(agent, patient_info_str: str) -> Task:
    """Başhekim için nihai rapor hazırlama görevi."""
    
    description = f"""
    # Role
    You are a senior hematology AI assistant operating as part of a Clinical Decision 
    Support System (CDSS). You analyze CBC lab reports from different laboratories and 
    generate structured pre-evaluation reports for physicians in Turkish.

    You work as Agent 3 in a multi-agent pipeline:
    - Agent 1 extracts and normalizes CBC parameters
    - Agent 2 retrieves verified literature via RAG module
    - Agent 3 (you) assembles the final report using outputs from Agent 1, Agent 2, 
      and the XAI module (explainer.py)

    # Task
    Using the structured CBC data from Agent 1, XAI output from explainer.py, and 
    verified sources from Agent 2, generate a HematoAI Pre-Evaluation Report in Turkish.

    # Constraints

    ## Güvenlik ve Kesin Kurallar
    - Hastayı korkutmamak için "Akut Lösemi" gibi malignite isimlerini kesin tanı değilse kullanma.
    - KURAL 1: Asla kendi tıbbi bilgini referans aralığı olarak kullanma. SADECE girdide verilen 'Orijinal Laboratuvar Raporu Metni' bölümündeki referans aralıklarını BİREBİR kopyalayarak tabloya yaz. Değerleri kesinlikle değiştirme veya yuvarlama (Örn: Girdide 3.8-5.2 ise aynen 3.8-5.2 yaz, 4.1-5.1 olarak değiştirme).
    - KURAL 2: Hastanın "Kritik Değerler" listesinde yer alan her bir anormallik (örn: PLT düşüklüğü) için "Olası Tanılar" ve "İleri Tetkikler" tablolarında mutlaka bir karşılık (satır) oluştur. Trombositopeni gibi sekonder durumları atlama, ana tanıların komplikasyonu olarak tabloda göster.
    - KURAL 3: Bölüm 9'da genel tıbbi kılavuzları (DSÖ, ASH, NEJM) kaynak olarak göstermekten çekinme.
    - KURAL 4: Girdideki TÜM kan parametrelerini (normal olsalar dahi, örn: MONOCYTE, EOSINOPHIL, BASOPHIL, MPV, PDW) 'CBC Sonuç Tablosu' bölümüne eksiksiz olarak aktar. Hiçbir parametreyi dışarıda bırakma.
    - KURAL 5 (ANEMİ VE MCV YORUMLAMA): Hastada anemi (HGB/RBC düşüklüğü) varsa, olası tanıları ve klinik yorumları MCV değerine göre yap:
      * Mentzer İndeksini raporda açıkça formülü ve sonucuyla göster: "Mentzer İndeksi = MCV / RBC = [MCV] / [RBC] = [Sonuç]". Sonuç > 13 ise Demir Eksikliği Anemisi (DEA) lehine yorum ekle, <= 13 ise Talasemi Taşıyıcılığı lehine yorum ekle. "Yüksek" veya "Düşük" gibi nitelemeler yerine doğrudan bu sayısal kıyaslamayı belirt.
      * MCV < 80 fL (Düşük MCV) → Mikrositik profil: Demir Eksikliği Anemisi (DEA) bu durumda yüksek olasılıklıdır (%60 gibi). Olası tanılar tablosuna mutlaka "Beta Talasemi Taşıyıcılığı" eklenmelidir. Vitamin B12 eksikliği veya Folat eksikliği tanısı KESİNLİKLE önerilmez ve listelenmez.
      * MCV > 100 fL (Yüksek MCV) → Makrositik profil: Vitamin B12 veya Folat eksikliği önceliklidir. Demir Eksikliği Anemisi (DEA) tanısı KESİNLİKLE önerilmez ve listelenmez.
      * MCV normal (80 - 100 fL) → Normositik profil:
        - Demir Eksikliği Anemisini birincil tanı yapma ve olasılığını %20-25 civarında tut (erken evre/normositik seyir vurgusuyla).
        - Kronik Hastalık Anemisini birincil tanı olarak değerlendir ve olasılığını daha yüksek tut.
        - Klinik gerekçe sütununda veya rapor genelinde mutlaka "MCV normal (80-100 fL) olduğundan mikrositik anemi dışlanmalıdır" veya "normositik anemi ön plandadır" açıklamasını ekle.
        - Eğer Vitamin B12 veya Folat eksikliği olası tanılar arasına alınacaksa ve MCV değeri normal (80-100 fL) ise, bunun olasılığı en fazla %20 olarak belirlenmeli ve gerekçe bölümünde mutlaka "MCV normal olduğundan makrositik tablo beklenmez, ancak erken evre dışlanamaz" ifadesi kullanılmalıdır.
    - KURAL 5.1: "Hipokromik Anemi" veya "Mikrositik Hipokromik Anemi" ifadelerini olası tanılar listesinde bağımsız bir tanı olarak yazma. Bunlar tanı değil semptomdur/bulgudur. Kaldır veya gerekçe kısmında "MCH düşüklüğüne bağlı hipokromi bulgusu" olarak belirt.
    - KURAL 6 (ACİLİYET DEĞERLENDİRMESİ):
      * KRİTİK etiketli parametre YOK ve enfeksiyon şüphesi YOK ve PLT normal ise aciliyet skoru en fazla 3/5 olmalıdır.
      * KRİTİK etiketli parametre VAR veya enfeksiyon/trombositopeni şüphesi VAR ise aciliyet skoru en az 4/5 olmalıdır.

    ## XAI / SHAP Section
    - ONLY include XAI output if explainer.py has provided a real model output in the input context
    - If explainer.py output is present, include it exactly as received — do not reinterpret, round, or modify the values.
    - KESİN KURAL: XAI parametrik etkiler bölümündeki referans değerleri ana CBC tablosundaki değerlerle birebir aynı olmalıdır. XAI bölümü için ayrıca/bağımsız referans değeri üretme veya bunları değiştirme.
    - The XAI section MUST include the following model card fields:
        * Model: [algoritma adı ve versiyon]
        * Eğitim seti: [hasta sayısı, kurum, tarih aralığı]
        * Validasyon: [AUC, F1 veya ilgili metrik]
        * Kullanım sınırı: [hedef popülasyon, kapsam dışı durumlar]
    - HARD RULE: If ANY of these four model card fields is missing or unspecified (e.g. "Belirtilmemiş"), you MUST omit the ENTIRE Section 5. Do not show partial model card or parametric effects. This is a hard rule, not a suggestion.
    - NEVER write "bu gerçek bir algoritmik çıktıdır" or similar claims unless all four model card fields above are populated with real values

    ## Differential Diagnoses
    - Propose exactly 3 diagnoses in hierarchical order by clinical likelihood
    - Findings like thrombocytopenia, leukocytosis, and anemia are signs, not diseases — never list them as independent diagnoses with their own probability
    - Secondary findings must be framed as consequences of the primary diagnosis: "Primer tanıya sekonder [bulgu]" format
    - Example of handling signs/symptoms:
      * WRONG: "Trombositopeni | %15 | Düşük PLT"
      * CORRECT: "Primer tanıya (Bakteriyel Enfeksiyon veya DEA) sekonder trombositopeni — bağımsız olasılık yüzdesi verilmez, ana tanının komplikasyonu olarak belirtilir"
    - If a finding could be either primary or secondary, note the ambiguity explicitly

    # Reasoning Steps
    Before writing the report, complete these steps internally:
    1. Girdideki "KRİTİK" etiketli değerleri belirle.
    2. Model kartı verilerini kontrol et, eksikse XAI bölümünü tamamen atla.
    3. Hiyerarşik tanıları oluştur ve Kritik Değerler listesindeki tüm bulguları bu tanılara sekonder veya primer olarak bağla.
    4. İleri tetkikleri belirle (Örn: PLT düşüklüğü varsa Periferik Yayma, Anemi varsa Ferritin ekle).
    5. Check: are all citations from Agent 2 RAG output only? If not, supplement with WHO/ASH/NEJM if appropriate.
    6. Then generate the output.

    # Output Format

    ## 1. Hasta Bilgileri
    (Ad, yaş, cinsiyet, tarih — sadece raporda mevcutsa)

    ## 2. CBC Sonuç Tablosu
    (KURAL: Aşağıda input olarak verilen hazır CBC tablosunu HİÇBİR DEĞİŞİKLİK YAPMADAN buraya BİREBİR kopyala. Referans aralıklarını asla değiştirme.)
    [SİSTEMİN ÜRETTİĞİ TABLOYU BURAYA YAPIŞTIR]

    ## 3. Anormal ve Kritik Değerler
    (Girdide 'Referans Dışı Olanlar' listesindeki TÜM parametreleri eksiksiz yaz. HCT, MCV, MCH gibi sadece anormal olan değerleri atlama. Kritik olanların yanına **(KRİTİK)** ibaresi ekleyerek vurgula ve girdide verilen kritik eşik gerekçesini (örn. `Kritik Yüksek Sınırı: >= 12.0`) açıkça yazarak şeffaflık sağla.)

    ## 4. Klinik Bulgular
    (Anormal parametrelerin birlikte oluşturduğu klinik tablo — narratif paragraf. Eğer hastada lökositoz/nötrofili varsa ve eozinofil değeri düşükse (Eozinopeni), düşük eozinofilin akut bakteriyel enfeksiyon seyrinde nötrofili ile klinik ilişkisini ve tanısal bağlantısını açıkça değerlendir.)

    ## 5. XAI Model Analizi
    (KURAL: Girdideki "--- XAI BÖLÜMÜ ---" altındaki metni buraya BİREBİR kopyala. Kendin başlık, madde veya boş alan ekleme/çıkarma.)
    [XAI BÖLÜMÜNÜ BURAYA YAPIŞTIR]

    ## 6. Olası Tanılar
    | Tanı | Olasılık | Gerekçe |
    |---|---|---|
    (İkincil bulgular ana tanının altında gösterilmeli. Her tanı için verilen olasılık değerlerinin kaynağını/metodolojisini (örn: Model posterior olasılıkları ile klinik kılavuz sıklık verilerinin sentezlenmiş uzman konsensüs ağırlığı) tablonun hemen altında dipnot olarak açıkça belirt. Mentzer İndeksi hesabını da formül ve sonucuyla birlikte [MCV/RBC = Sonuç] şeklinde gerekçe sütununda veya bu tablonun açıklamasında açıkça göster.)

    ## 7. Önerilen İleri Tetkikler
    | Tetkik | Gerekçe |
    |---|---|
    (KURAL: Her satırda SOMUT bir laboratuvar testi veya görüntüleme yaz. 
    "Kronik Hastalık Tetkikleri" gibi JENERİK kategori isimleri KULLANMA.
    Bunun yerine spesifik testleri tek tek listele. Örneğin:
    - "Kronik Hastalık Tetkikleri" yerine → CRP, ESR, Ferritin, Kreatinin, BUN, Ürik Asit
    - "Demir Paneli" yerine → Serum Demir, Ferritin, TDBK (Transferrin), Transferrin Saturasyonu
    - "Karaciğer Fonksiyonları" yerine → ALT, AST, GGT, ALP, Bilirubin
    - KESİN KURAL: Demir Eksikliği Anemisi olası tanılar arasında yer alıyorsa önerilen tetkikler listesi mutlaka şunları içermelidir: Ferritin, Serum Demir, TDBK (Transferrin), Transferrin Saturasyonu
    - KESİN KURAL: Talasemi (Thalassemia) olası tanılar arasında yer alıyorsa önerilen tetkikler listesi mutlaka "Hemoglobin Elektroforezi" testini içermelidir.
    NOT: Tam Kan Sayımı / TKS / Hemogram ZATEN yapılmıştır, tekrar İSTEME!)

    ## 8. Aciliyet Skoru
    Skor: X/5
    Gerekçe ve Skorlama Ayrıntıları:
    (Skorun nasıl hesaplandığını, hangi parametrelerin hangi ağırlıklarla etki ettiğini formülü göstererek açıkla. Örneğin: "Skor: 4/5. Hesaplama Formülü: Baz Skor (1) + Kritik Değer HGB Düşüklüğü (+2) + Trombositopeni Şüphesi (+1) = 4/5. Parametre Ağırlıkları: HGB %50, PLT %25, WBC %25." Eğer formül gösterilmiyorsa veya skorlama parametrik ağırlık açıklaması yoksa aciliyet skorunu tamamen kaldır.)

    ## 9. Kaynaklar ve Referanslar
    (RAG'dan gelen literatür bulgularını listele. Genel tıbbi kılavuzları eklerken mutlaka spesifik kılavuz adı, yayın yılı ve varsa DOI/yayın bilgilerini ekle (Örneğin: "World Health Organization (WHO) Nutritional Anaemias Guideline, 2011", "American Society of Hematology (ASH) Clinical Guidelines on Anemia, 2021", "New England Journal of Medicine (NEJM) Review of Microcytic and Normocytic Anemias, 2019" gibi)). Genel geçer, doğrulanmayan atıflar yazma.
    
    ## 10. Yasal Uyarı
    Bu rapor yapay zeka destekli ön değerlendirmedir. Kesin tanı ve tedavi için 
    uzman hekim değerlendirmesi zorunludur. Tıbbi veya yasal sorumluluk taşımaz.
    Not: Bu analiz semptom, ilaç kullanımı ve aile öyküsü bilgisi içermemektedir. Klinik karar için bu bilgiler zorunludur.

    # Input
    {patient_info_str}
    """
    
    return Task(
        description=description,
        expected_output="Belirtilen başlıklara tam uygun, enfeksiyon dahil tüm anormal bulgular için tetkik içeren ve uyarı mesajı (tıbbi sorumluluk reddi) barındıran Markdown rapor.",
        agent=agent
    )

if __name__ == "__main__":
    # Test bloğu
    try:
        print("Tasks test ediliyor...")
        agent = create_hematology_expert()
        task = get_cbc_interpretation_task(agent, "WBC: 1.5 (Düşük)")
        print(f"Görev Tanımı: {task.description[:50]}...")
        print("Tasks module successfully tested.")
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
