import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.colors import red, black
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# Register a Turkish-supporting TrueType font (Arial) on Windows
try:
    # Windows font paths
    arial_path = "C:/Windows/Fonts/arial.ttf"
    arial_bold_path = "C:/Windows/Fonts/arialbd.ttf"
    
    if os.path.exists(arial_path):
        pdfmetrics.registerFont(TTFont('Arial', arial_path))
        pdfmetrics.registerFont(TTFont('Arial-Bold', arial_bold_path))
        from reportlab.pdfbase.pdfmetrics import registerFontFamily
        registerFontFamily('Arial', normal='Arial', bold='Arial-Bold')
        FONT_NAME = 'Arial'
        FONT_BOLD_NAME = 'Arial-Bold'
    else:
        FONT_NAME = 'Helvetica'
        FONT_BOLD_NAME = 'Helvetica-Bold'
except Exception as e:
    print(f"Font loading error: {str(e)}")
    FONT_NAME = 'Helvetica'
    FONT_BOLD_NAME = 'Helvetica-Bold'

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_models import FinalReport
from utils.reference_ranges import REFERENCE_RANGES

def build_abnormal_table(cbc_values: dict, gender: str) -> list:
    rows = []
    for param, value in cbc_values.items():
        if value is None:
            continue
        
        # Referans aralığını al
        ref = REFERENCE_RANGES.get(param, {}).get('adult', {})
        
        # Cinsiyet bazlı HGB/RBC kontrolü
        if param in ['HGB', 'RBC']:
            key = f'{param}_{gender}'
            ref = REFERENCE_RANGES.get(param, {}).get(gender, ref) # original ranges structure uses dicts inside param
            # Wait, the user provided code: REFERENCE_RANGES.get(key, {}) 
            # In my code: REFERENCE_RANGES["HGB"]["male"]
            # Let's write it safely to support both
            if gender in REFERENCE_RANGES.get(param, {}):
                ref = REFERENCE_RANGES.get(param, {}).get(gender, ref)
            
        if not ref:
            continue
        
        min_val = ref.get('min', '-')
        max_val = ref.get('max', '-')
        unit    = ref.get('unit', '')
        
        # Sadece anormal olanları ekle
        if isinstance(min_val, (int, float)) and isinstance(max_val, (int, float)):
            if value < min_val or value > max_val:
                direction = 'Düşük' if value < min_val else 'Yüksek'
                rows.append([
                    f"{param} ({direction})",
                    f"{value} {unit}",
                    f"{min_val} - {max_val} {unit}"
                ])
    return rows

def create_pdf_report(markdown_text: str, output_path: str = "report.pdf", risk_level: str = "Bilinmiyor") -> FinalReport:
    """
    Metin/Markdown içeriğini PDF dosyasına dönüştürür.
    
    Args:
        markdown_text (str): CrewAI'dan dönen nihai rapor metni.
        output_path (str): Kaydedilecek PDF dosyasının yolu.
        risk_level (str): Genel risk düzeyi (Metadata için).
        
    Returns:
        FinalReport: Rapor metadatasını içeren TypedDict nesnesi.
    """
    try:
        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            rightMargin=50,
            leftMargin=50,
            topMargin=50,
            bottomMargin=50
        )
        
        styles = getSampleStyleSheet()
        
        # Modify the base fonts in style sheet to use our registered font
        styles['Normal'].fontName = FONT_NAME
        styles['BodyText'].fontName = FONT_NAME
        styles['Heading1'].fontName = FONT_BOLD_NAME
        styles['Heading2'].fontName = FONT_BOLD_NAME
        styles['Heading3'].fontName = FONT_BOLD_NAME
        
        # Özel stiller
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontName=FONT_BOLD_NAME,
            fontSize=16,
            spaceAfter=20,
            alignment=TA_CENTER
        )
        
        normal_style = ParagraphStyle(
            'CustomNormal',
            parent=styles['Normal'],
            fontName=FONT_NAME,
            fontSize=11,
            spaceAfter=10,
            alignment=TA_JUSTIFY,
            leading=14
        )
        
        warning_style = ParagraphStyle(
            'Warning',
            parent=styles['Normal'],
            fontName=FONT_NAME,
            fontSize=10,
            textColor=red,
            spaceBefore=20,
            spaceAfter=20,
            alignment=TA_CENTER
        )
        
        story = []
        
        # Başlık eklenebilir
        story.append(Paragraph("HematoAI Ön Değerlendirme Raporu", title_style))
        story.append(Spacer(1, 12))
        
        # Markdown ayrıştırması (Basit Platypus dönüşümü)
        lines = markdown_text.split('\n')
        in_table = False
        table_data = []
        
        from reportlab.platypus import Table, TableStyle
        from reportlab.lib import colors
        import re
        
        for line in lines:
            if not line.strip():
                if in_table:
                    # Tablo bitti, PDF tablosu oluştur
                    if table_data:
                        t = Table(table_data)
                        t.setStyle(TableStyle([
                            ('BACKGROUND', (0,0), (-1,0), colors.grey),
                            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
                            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                            ('FONTNAME', (0,0), (-1,0), FONT_BOLD_NAME),
                            ('FONTNAME', (0,1), (-1,-1), FONT_NAME),
                            ('BOTTOMPADDING', (0,0), (-1,0), 12),
                            ('BACKGROUND', (0,1), (-1,-1), colors.beige),
                            ('GRID', (0,0), (-1,-1), 1, colors.black)
                        ]))
                        story.append(t)
                        story.append(Spacer(1, 12))
                    in_table = False
                    table_data = []
                story.append(Spacer(1, 6))
                continue
                
            # Tablo satırı mı?
            if line.strip().startswith('|') and line.strip().endswith('|'):
                in_table = True
                # Markdown tablo formatını listeye çevir, ayırıcı satırı atla
                row = [cell.strip() for cell in line.strip().strip('|').split('|')]
                # |---|---| gibi ayırıcıları yoksay
                if all(all(c == '-' or c == ' ' for c in cell) for cell in row):
                    continue
                table_data.append(row)
                continue
            else:
                # Eğer daha önce bir tablo açıksa ve şimdi tablo olmayan bir satır geldiyse tabloyu bitir
                if in_table:
                    if table_data:
                        t = Table(table_data)
                        t.setStyle(TableStyle([
                            ('BACKGROUND', (0,0), (-1,0), colors.grey),
                            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
                            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                            ('FONTNAME', (0,0), (-1,0), FONT_BOLD_NAME),
                            ('FONTNAME', (0,1), (-1,-1), FONT_NAME),
                            ('BOTTOMPADDING', (0,0), (-1,0), 12),
                            ('BACKGROUND', (0,1), (-1,-1), colors.beige),
                            ('GRID', (0,0), (-1,-1), 1, colors.black)
                        ]))
                        story.append(t)
                        story.append(Spacer(1, 12))
                    in_table = False
                    table_data = []

            # Çok basit bir markdown tag temizliği / kalın yapma
            formatted_line = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', line)
            
            # Başlıkları ayırt et
            if formatted_line.startswith('### '):
                story.append(Paragraph(f"<b>{formatted_line[4:]}</b>", styles['Heading3']))
            elif formatted_line.startswith('## '):
                story.append(Paragraph(f"<b>{formatted_line[3:]}</b>", styles['Heading2']))
            elif formatted_line.startswith('# '):
                story.append(Paragraph(f"<b>{formatted_line[2:]}</b>", styles['Heading1']))
            else:
                story.append(Paragraph(formatted_line, normal_style))
                
        # Dosya sonunda açık bir tablo kaldıysa ekle
        if in_table and table_data:
            t = Table(table_data)
            t.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.grey),
                ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('FONTNAME', (0,0), (-1,0), FONT_BOLD_NAME),
                ('FONTNAME', (0,1), (-1,-1), FONT_NAME),
                ('BOTTOMPADDING', (0,0), (-1,0), 12),
                ('BACKGROUND', (0,1), (-1,-1), colors.beige),
                ('GRID', (0,0), (-1,-1), 1, colors.black)
            ]))
            story.append(t)
            story.append(Spacer(1, 12))
                
        # Zorunlu yasal uyarı (Tıbbi sorumluluk reddi beyanı)
        disclaimer = (
            "DİKKAT: Bu rapor yapay zeka (HematoAI) tarafından üretilmiş bir ön değerlendirme "
            "raporudur. Sunulan analizler, tanılar ve öneriler tıbbi tavsiye niteliği taşımaz. "
            "Kesin teşhis, tanı ve tedavi planı için mutlaka uzman bir hekime başvurulmalıdır. "
            "Sistem kaynaklı olası yanlışlıklardan yasal veya medikal bir sorumluluk kabul edilmez."
        )
        story.append(Spacer(1, 24))
        story.append(Paragraph(disclaimer, warning_style))
        
        # PDF oluştur
        doc.build(story)
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        result: FinalReport = {
            "markdown_content": markdown_text,
            "pdf_path": output_path,
            "timestamp": timestamp,
            "risk_level": risk_level
        }
        
        return result
        
    except Exception as e:
        print(f"PDF oluşturma hatası: {str(e)}")
        raise e

if __name__ == "__main__":
    # Test bloğu
    try:
        print("PDF Rapor Üretici test ediliyor...")
        test_md = """
        ## Hasta Bilgileri
        Yaş: 45, Cinsiyet: Erkek
        
        ### 1. CBC Özet Tablosu
        **WBC**: 12.5 (Yüksek)
        **HGB**: 14.0 (Normal)
        
        ### 5. Olası Tanılar
        - Enfeksiyon (%80)
        - Diğer (%20)
        """
        
        result = create_pdf_report(test_md, output_path="test_report.pdf", risk_level="Orta")
        print("Rapor oluşturuldu:", result["pdf_path"])
        
        if os.path.exists("test_report.pdf"):
            print("Test PDF dosyası başarıyla diske yazıldı. Dosya boyutu:", os.path.getsize("test_report.pdf"), "byte.")
            # İsteğe bağlı olarak silinebilir
            os.remove("test_report.pdf")
            
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
