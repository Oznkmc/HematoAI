"""
Vektör Veritabanı Modülü.
ChromaDB üzerinde "hematoai_knowledge" koleksiyonunu yönetir.
Dokümanları embedding'e dönüştürür ve duplicate kontrolü yaparak ekler.
"""

import os
from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db")
COLLECTION_NAME = "hematoai_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embeddings():
    """HuggingFace Embedding modelini yükler."""
    try:
        return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    except Exception as e:
        print(f"Embedding modeli yüklenemedi: {str(e)}")
        raise e

def get_vectorstore() -> Chroma:
    """ChromaDB veritabanı bağlantısını döndürür."""
    try:
        embeddings = get_embeddings()
        vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=DB_DIR
        )
        return vectorstore
    except Exception as e:
        print(f"Vektör DB bağlantı hatası: {str(e)}")
        raise e

def add_documents_to_db(documents: List[Document]) -> int:
    """
    Dokümanları ChromaDB'ye ekler. 
    Aynı kaynağın (source) tekrar eklenmemesi için duplicate kontrolü yapar.
    
    Returns:
        int: Eklenen yeni doküman sayısı
    """
    try:
        if not documents:
            return 0
            
        vectorstore = get_vectorstore()
        
        # Mevcut kaynakları çekelim (duplicate kontrolü için)
        # ChromaDB API ile tüm metadata'ları almak maliyetli olabilir, 
        # bu nedenle mevcut 'source' ları id üzerinden takip edebiliriz.
        # Basitleştirilmiş duplicate kontrolü: id'leri hashleyerek ekleme yapıyoruz.
        
        # Hash fonksiyonu olarak içerik + kaynak kullanıyoruz
        import hashlib
        ids = []
        for doc in documents:
            content_hash = hashlib.md5((doc.page_content + doc.metadata.get("source", "")).encode()).hexdigest()
            ids.append(content_hash)
            
        # Önceden eklenenleri filtreleme
        existing_data = vectorstore.get(ids=ids)
        existing_ids = set(existing_data["ids"]) if existing_data and "ids" in existing_data else set()
        
        new_docs = []
        new_ids = []
        for doc, doc_id in zip(documents, ids):
            if doc_id not in existing_ids:
                new_docs.append(doc)
                new_ids.append(doc_id)
                
        if new_docs:
            vectorstore.add_documents(documents=new_docs, ids=new_ids)
            vectorstore.persist()
            print(f"{len(new_docs)} yeni chunk veritabanına eklendi.")
        else:
            print("Eklenecek yeni doküman bulunamadı (Tümü duplicate).")
            
        return len(new_docs)
    except Exception as e:
        print(f"DB'ye doküman ekleme hatası: {str(e)}")
        return 0

if __name__ == "__main__":
    # Test bloğu
    try:
        print("Vectorstore test ediliyor...")
        test_doc = Document(page_content="Yüksek WBC enfeksiyon belirtisi olabilir.", metadata={"source": "test_medical_book.pdf"})
        added_count = add_documents_to_db([test_doc])
        print(f"Eklenen: {added_count}")
        
        # Tekrar eklemeyi deneyelim (duplicate)
        added_count2 = add_documents_to_db([test_doc])
        print(f"Tekrar ekleme sonrası eklenen: {added_count2}")
        
        db = get_vectorstore()
        print(f"Koleksiyondaki toplam doküman sayısı: {db._collection.count()}")
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
