from retrieval_engine import HybridRetrievalEngine
from evaluate import calculate_mrr_map

if __name__ == "__main__":
    print("Memuat Mesin Pencari Hybrid (BM25 + Dense + RRF)...")
    engine = HybridRetrievalEngine()
    
    # Uji Pencarian Kueri Tunggal
    query = "kecerdasan buatan dan transformasi digital umkm"
    print(f"\nMenjalankan pencarian untuk kueri: '{query}'")
    
    bm25_r = engine.search_bm25(query)
    dense_r = engine.search_dense(query)
    hasil = engine.reciprocal_rank_fusion(bm25_r, dense_r, top_k=3)
    
    for idx, res in enumerate(hasil, 1):
        print(f"\n[Peringkat {idx}] Skor RRF: {res['rrf_score']:.4f}")
        print(f"Judul : {res['judul']}")
        print(f"URL   : {res['url']}")
        
    # Evaluasi Sistem
    eval_data = [
        {"query": "subsidi energi dan bbm", "relevant_ids": [858, 659]},
        {"query": "kecerdasan buatan dan transformasi digital umkm", "relevant_ids": [1, 402, 793]}
    ]
    
    mrr, map_score = calculate_mrr_map(eval_data, engine)
    print(f"\n--- HASIL EVALUASI KESELURUHAN ---")
    print(f"Mean Reciprocal Rank (MRR) : {mrr:.4f}")
    print(f"Mean Average Precision (MAP): {map_score:.4f}")
