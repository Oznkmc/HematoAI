"""
Benzerlik Arama (Retriever) Modülü.
ChromaDB'de vektör araması yaparak en uygun 3 dokümanı bulur.
"""

import os
import sys
from typing import List, Dict, Any

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_models import RAGResult
from rag_module.vectorstore import get_vectorstore

def retrieve_knowledge(query: str, top_k: int = 3) -> RAGResult:
    """
    Verilen sorguya (query) en benzer belgeleri ChromaDB'den getirir.
    
    Args:
        query (str): Arama sorgusu
        top_k (int): Getirilecek maksimum belge sayısı
        
    Returns:
        RAGResult: Bulunan belgeler, skorları ve kaynakları
    """
    try:
        vectorstore = get_vectorstore()
        
        # similarity_search_with_score ile hem dokümanları hem skorları alıyoruz
        results = vectorstore.similarity_search_with_score(query, k=top_k)
        
        retrieved_docs: List[Dict[str, Any]] = []
        similarity_scores: List[float] = []
        sources: List[str] = []
        
        for doc, score in results:
            retrieved_docs.append({
                "content": doc.page_content,
                "metadata": doc.metadata
            })
            # Langchain'de score genellikle uzaklığı ifade eder (düşük = daha benzer),
            # ancak bazı modellerde benzerlik olabilir. Her iki durumda score'u alıyoruz.
            similarity_scores.append(float(score))
            
            source = doc.metadata.get("source", "Bilinmeyen Kaynak")
            if source not in sources:
                sources.append(source)
                
        rag_result: RAGResult = {
            "retrieved_docs": retrieved_docs,
            "similarity_scores": similarity_scores,
            "sources": sources
        }
        return rag_result
        
    except Exception as e:
        print(f"Retriever hatası: {str(e)}")
        # Hata durumunda boş sonuç dön
        return {
            "retrieved_docs": [],
            "similarity_scores": [],
            "sources": []
        }

if __name__ == "__main__":
    # Test bloğu
    try:
        print("Retriever test ediliyor...")
        test_query = "WBC yüksek ne anlama gelir?"
        result = retrieve_knowledge(test_query, top_k=3)
        
        print(f"Sorgu: {test_query}")
        print(f"Bulunan Doküman Sayısı: {len(result['retrieved_docs'])}")
        print(f"Kaynaklar: {result['sources']}")
        
        if result['retrieved_docs']:
            print("En iyi sonuç:")
            print(result['retrieved_docs'][0]['content'])
            
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
