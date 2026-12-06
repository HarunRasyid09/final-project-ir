import numpy as np

def calculate_mrr_map(queries_evaluation_data, engine, top_k=5):
    mrr_list = []
    map_list = []
    
    for item in queries_evaluation_data:
        query = item["query"]
        relevant_ids = item["relevant_ids"]
        
        # Jalankan mesin pencari hibrid
        bm25_r = engine.search_bm25(query, top_k=50)
        dense_r = engine.search_dense(query, top_k=50)
        results = engine.reciprocal_rank_fusion(bm25_r, dense_r, top_k=top_k)
        retrieved_ids = [res['id'] for res in results]
        
        # Hitung Reciprocal Rank (RR)
        rr = 0.0
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant_ids:
                rr = 1.0 / rank
                break
        mrr_list.append(rr)
        
        # Hitung Average Precision (AP)
        hit_count = 0
        sum_precisions = 0.0
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant_ids:
                hit_count += 1
                sum_precisions += hit_count / rank
        ap = sum_precisions / len(relevant_ids) if len(relevant_ids) > 0 else 0.0
        map_list.append(ap)
        
    return np.mean(mrr_list), np.mean(map_list)
