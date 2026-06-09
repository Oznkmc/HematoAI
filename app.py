"""
Ana Streamlit Uygulaması (HematoAI).
Kullanıcı arayüzünü sunar ve arkaplandaki ML, RAG ve CrewAI modüllerini entegre eder.
"""

import streamlit as st
import pandas as pd
import os
import joblib
from io import BytesIO
from dotenv import load_dotenv

from utils.data_models import PatientInfo
from ml_module.preprocessor import preprocess_cbc_data
from ml_module.predictor import predict_risk
from ml_module.explainer import explain_prediction
from rag_module.retriever import retrieve_knowledge
from rag_module.loader import parse_cbc_from_pdf
from agents_module.crew import run_hematoai_crew
from utils.report_builder import create_pdf_report, build_abnormal_table
from utils.reference_ranges import get_reference_range

# .env dosyasını yükle
load_dotenv()

st.set_page_config(
    page_title="HematoAI — Klinik Karar Destek Sistemi",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================================
# CSS — Streamlit-uyumlu ince dokunuşlar (taşma yok, native bileşenler korunuyor)
# =====================================================================
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Genel font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Başlık renkleri */
    h1 { color: #1E3A8A; }
    h2 { color: #1E40AF; border-bottom: 2px solid #DBEAFE; padding-bottom: 0.4rem; }
    h3 { color: #2563EB; }

    /* Sidebar arka planı ve kenarlık */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        border-right: 1px solid #334155;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] h5 {
        color: #F1F5F9 !important;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown {
        color: #94A3B8 !important;
    }

    /* st.metric — hafif kart hissi */
    [data-testid="stMetric"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.4rem !important;
        font-weight: 800 !important;
        color: #0F172A !important;
    }

    /* Sekmeler */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.25rem;
        background: #F1F5F9;
        border-radius: 10px;
        padding: 0.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        color: #64748B;
    }
    .stTabs [aria-selected="true"] {
        background: #1E40AF !important;
        color: #FFFFFF !important;
        border-radius: 8px;
    }

    /* Primary butonlar */
    .stButton > button[kind="primary"],
    .stDownloadButton > button {
        background: linear-gradient(135deg, #1E40AF, #3B82F6) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 0.6rem 1.5rem !important;
        box-shadow: 0 2px 8px rgba(30, 64, 175, 0.3);
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover,
    .stDownloadButton > button:hover {
        box-shadow: 0 4px 14px rgba(30, 64, 175, 0.4);
        transform: translateY(-1px);
    }

    /* Tablo başlıkları */
    .stTable th {
        background: #EFF6FF !important;
        color: #1E40AF !important;
        font-weight: 700 !important;
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    /* Divider */
    hr { border-color: #E2E8F0 !important; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #F8FAFC; }
    ::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# 1. SIDEBAR — Streamlit native bileşenler
# =====================================================================
with st.sidebar:
    st.markdown(
        "<div style='text-align:center; padding: 1rem 0 0.5rem;'>"
        "<span style='font-size:2.5rem;'>🩸</span><br>"
        "<span style='font-size:1.5rem; font-weight:800; "
        "background:linear-gradient(135deg,#3B82F6,#8B5CF6); "
        "-webkit-background-clip:text; -webkit-text-fill-color:transparent;'>"
        "HematoAI</span><br>"
        "<span style='font-size:0.7rem; color:#64748B; "
        "text-transform:uppercase; letter-spacing:0.15em;'>"
        "Klinik Karar Destek Sistemi</span>"
        "</div>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("##### 📂 Laboratuvar Verisi")
    uploaded_file = st.file_uploader(
        "Laboratuvar Sonucu Yükle",
        type=["csv", "pdf"],
        help="Hastane laboratuvar çıktısını PDF veya CSV olarak yükleyebilirsiniz."
    )

    with st.expander("ℹ️ Dosya Format Bilgisi"):
        st.markdown(
            "**CSV:** Sütun başlıkları `WBC, RBC, HGB` vb. olmalıdır.\n\n"
            "**PDF:** Hastane laboratuvar çıktısını doğrudan yükleyebilirsiniz."
        )

    st.markdown("")
    start_btn = st.button("🔬  Tahlili İncele", type="primary", use_container_width=True)

    st.divider()
    st.caption("v2.0 · Powered by CrewAI & SHAP")


# =====================================================================
# 2. ANA İÇERİK
# =====================================================================

# ── Karşılama Ekranı ──
if not start_btn and uploaded_file is None:

    st.markdown("")
    # Hero bölümü — tek bir container ile, taşma riski yok
    st.markdown(
        "<div style='"
        "background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 50%, #7C3AED 100%);"
        "border-radius: 16px; padding: 2.5rem 2rem; text-align: center;"
        "box-shadow: 0 4px 20px rgba(59,130,246,0.25); margin-bottom: 1.5rem;'>"
        "<h1 style='color:#FFFFFF !important; font-size:2rem; margin:0 0 0.5rem;'>HematoAI'ye Hoş Geldiniz</h1>"
        "<p style='color:rgba(255,255,255,0.85); font-size:1rem; margin:0 auto; max-width:550px;'>"
        "Yapay zeka destekli tam kan sayımı (CBC) analiz sistemi.<br>"
        "Kan tahlillerinizi yükleyin, saniyeler içinde klinik ön değerlendirme raporu alın."
        "</p></div>",
        unsafe_allow_html=True
    )

    # Özellik kartları — Streamlit native st.columns
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            "<div style='background:#F8FAFC; border:1px solid #E2E8F0; border-radius:12px; "
            "padding:1.5rem; text-align:center; min-height:180px;'>"
            "<div style='font-size:2rem; margin-bottom:0.5rem;'>🤖</div>"
            "<div style='font-weight:700; font-size:0.95rem; color:#0F172A; margin-bottom:0.4rem;'>"
            "Yapay Zeka Risk Analizi</div>"
            "<div style='font-size:0.8rem; color:#64748B; line-height:1.5;'>"
            "Makine öğrenmesi modelleri ile otomatik risk skorlaması ve SHAP açıklanabilirlik.</div>"
            "</div>",
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            "<div style='background:#F8FAFC; border:1px solid #E2E8F0; border-radius:12px; "
            "padding:1.5rem; text-align:center; min-height:180px;'>"
            "<div style='font-size:2rem; margin-bottom:0.5rem;'>📚</div>"
            "<div style='font-weight:700; font-size:0.95rem; color:#0F172A; margin-bottom:0.4rem;'>"
            "Literatür Taraması (RAG)</div>"
            "<div style='font-size:0.8rem; color:#64748B; line-height:1.5;'>"
            "Anormal bulgularınız vektör veri tabanında kanıta dayalı tıbbi bilgiyle eşleştirilir.</div>"
            "</div>",
            unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            "<div style='background:#F8FAFC; border:1px solid #E2E8F0; border-radius:12px; "
            "padding:1.5rem; text-align:center; min-height:180px;'>"
            "<div style='font-size:2rem; margin-bottom:0.5rem;'>👨‍⚕️</div>"
            "<div style='font-weight:700; font-size:0.95rem; color:#0F172A; margin-bottom:0.4rem;'>"
            "Çoklu Ajan Konsültasyonu</div>"
            "<div style='font-size:0.8rem; color:#64748B; line-height:1.5;'>"
            "CrewAI ile 3 uzman ajan multidisipliner değerlendirme yaparak nihai raporu oluşturur.</div>"
            "</div>",
            unsafe_allow_html=True
        )

    st.markdown("")
    st.info("👈  Sol panelden laboratuvar dosyanızı yükleyin ve **Tahlili İncele** butonuna tıklayın.")


# ── Analiz Ekranı ──
elif start_btn:
    if uploaded_file is None:
        st.error("⚠️ Lütfen analize başlamadan önce bir laboratuvar dosyası (CSV veya PDF) yükleyin.")
    else:
        st.markdown("## 📋 Tahlil Analiz Raporu")
        st.markdown("---")

        with st.status("🔄 HematoAI verileri inceliyor...", expanded=True) as status:
            try:
                # ── Veri Okuma ──
                st.write("📥 Veriler okunuyor ve referans aralıklarına göre taranıyor...")
                if uploaded_file.name.lower().endswith(".pdf"):
                    st.write("📄 PDF dosyası işleniyor...")
                    raw_dict = parse_cbc_from_pdf(uploaded_file)
                    if not raw_dict:
                        raise ValueError("PDF içinden CBC değerleri çıkarılamadı veya format desteklenmiyor.")
                else:
                    raw_df = pd.read_csv(uploaded_file)
                    raw_dict = raw_df.iloc[0].to_dict()

                age = raw_dict.pop('_age', None)
                gender = raw_dict.pop('_gender', None)
                date = raw_dict.pop('_date', None)

                if age is None:
                    age = 35
                    st.warning("⚠️ PDF'den yaş bilgisi okunamadı, varsayılan (35) kullanılıyor.")
                if gender is None:
                    gender = 'male'
                    st.warning("⚠️ PDF'den cinsiyet bilgisi okunamadı, varsayılan (Erkek) kullanılıyor.")
                else:
                    st.info(f"📋 PDF → **Yaş:** {age} · **Cinsiyet:** {'Erkek' if gender == 'male' else 'Kadın'} · **Tarih:** {date or 'Bulunamadı'}")

                patient_info: PatientInfo = {"age": age, "gender": gender, "sample_date": date or "Belirtilmemiş"}

                # ── Ön İşleme ──
                scaler_path = "model/scaler.pkl" if os.path.exists("model/scaler.pkl") else "scaler.pkl"
                scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
                prep_res = preprocess_cbc_data(raw_dict, patient_info, scaler=scaler)

                # ── ML Tahmin ──
                st.write("🧠 Makine Öğrenmesi Modelleri risk tahmini yapıyor...")
                model_dir = "model" if os.path.exists("model") else "."
                if os.path.exists(os.path.join(model_dir, "model.pkl")):
                    pred_res = predict_risk(prep_res, model_dir=model_dir)
                    expl_res = explain_prediction(prep_res, model_dir=model_dir, output_dir="plots")
                else:
                    pred_res = {"primary_risk": "Bilinmiyor", "confidence": 0.0, "top3_risks": [], "critical_values": prep_res["critical_values"]}
                    expl_res = {"shap_values": {}, "feature_importance": {}, "explanation_text": "Model yok.", "plot_paths": []}

                # ── RAG ──
                st.write("📚 Literatür veri tabanı taranıyor (RAG)...")
                query = f"Yüksek veya düşük değerlerin klinik anlamları: {', '.join(prep_res['out_of_range'][:3])}"
                rag_res = retrieve_knowledge(query, top_k=3)

                # ── CrewAI ──
                st.write("👨‍⚕️ Akıllı Ajanlar konsültasyon yapıyor, rapor yazılıyor...")
                final_markdown = run_hematoai_crew(prep_res, pred_res, expl_res, rag_res)

                # ── PDF ──
                st.write("📄 PDF Belgesi hazırlanıyor...")
                report_path = "hematoai_report.pdf"
                create_pdf_report(final_markdown, output_path=report_path, risk_level=pred_res.get("primary_risk", ""))

                status.update(label="✅ Tüm analizler başarıyla tamamlandı!", state="complete", expanded=False)

                # ────────────────────────────
                # KPI Metrikleri (native st.metric)
                # ────────────────────────────
                risk = pred_res.get('primary_risk', 'Normal')
                m1, m2, m3 = st.columns(3)
                m1.metric(label="🩺 Sistem Ön Tanısı", value=risk)
                m2.metric(label="📊 Model Güven Skoru", value=f"%{pred_res.get('confidence', 0.0):.1f}")
                m3.metric(label="🩸 Referans Dışı Bulgular", value=f"{len(prep_res['out_of_range'])} Parametre")

                st.markdown("")

                # ────────────────────────────
                # Sekmeler
                # ────────────────────────────
                tab1, tab2, tab3 = st.tabs([
                    "📋 Başhekim Raporu",
                    "🩸 Kritik Bulgular",
                    "🔬 İleri Düzey İnceleme"
                ])

                with tab1:
                    st.markdown(final_markdown)
                    st.divider()
                    if os.path.exists(report_path):
                        with open(report_path, "rb") as pdf_file:
                            PDFbyte = pdf_file.read()
                        c1, c2, c3 = st.columns([1, 2, 1])
                        c2.download_button(
                            label="📥  Resmi PDF Raporunu İndir",
                            data=PDFbyte,
                            file_name="HematoAI_Rapor.pdf",
                            mime="application/octet-stream",
                            use_container_width=True,
                            type="primary"
                        )

                with tab2:
                    st.markdown("### ⚠️ Referans Dışı Değerler")
                    rows = build_abnormal_table(prep_res["raw_values"], gender)
                    if rows:
                        out_df = pd.DataFrame(
                            [{"Parametre": r[0], "Ölçülen Değer": r[1], "Olması Gereken": r[2]} for r in rows]
                        )
                        st.table(out_df)
                    else:
                        st.success("✅ Tüm değerler normal referans aralıklarında!")

                    with st.expander("📊 Tüm CBC Tablosunu Göster"):
                        all_data = [{"Parametre": k, "Değer": v} for k, v in prep_res["raw_values"].items()]
                        st.dataframe(pd.DataFrame(all_data), use_container_width=True)

                with tab3:
                    st.caption("Bu sekme akademik inceleme ve modelin şeffaflığı (Explainability) için ayrılmıştır.")
                    st.markdown("### 🤖 Model Karar Mekanizması (SHAP)")
                    st.markdown(expl_res.get("explanation_text", "Detay bulunamadı."))

                    if expl_res.get("plot_paths"):
                        p1, p2, p3 = expl_res["plot_paths"]
                        c1, c2 = st.columns(2)
                        if os.path.exists(p1):
                            c1.image(p1, caption="Genel Özellik Etkisi")
                        if os.path.exists(p2):
                            c2.image(p2, caption="Bireysel Karar Ağacı Etkisi")
                        if os.path.exists(p3):
                            st.image(p3, caption="Olasılık Çekimi (Force Plot)")

                    st.markdown("### 📚 Çekilen Literatür Referansları (RAG)")
                    if rag_res.get("retrieved_docs"):
                        for doc in rag_res["retrieved_docs"]:
                            with st.expander(f"📄 {doc['metadata'].get('source', 'Bilinmiyor')}"):
                                st.write(doc["content"])
                    else:
                        st.info("Kullanılan kaynak bulunamadı.")

            except Exception as e:
                status.update(label="❌ Analiz sırasında hata oluştu!", state="error")
                st.error(f"**Sistem Hatası:** {str(e)}")
