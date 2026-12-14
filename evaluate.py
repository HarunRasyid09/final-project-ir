import json
import os
import time
import numpy as np
from retrieval_engine import HybridRetrievalEngine

QRELS_PATH = "relevance_judgement_1000.json"

KUERI_20 = [
    "surabaya",
    "ekonomi digital",
    "banjir",
    "timnas sepak bola",
    "kecerdasan buatan",
    "umkm",
    "inflasi pangan",
    "pemilu",
    "kpk",
    "ikn nusantara",
    "transformasi digital",
    "stunting",
    "energi terbarukan",
    "suku bunga bank indonesia",
    "gempa bumi",
    "piala dunia",
    "hak cipta",
    "transportasi umum",
    "ketahanan pangan",
    "keamanan siber",
]


def _indices_to_doc_ids(engine: HybridRetrievalEngine, indices) -> list:
    doc_ids = []
    for idx in indices:
        row = engine.df_korpus.iloc[int(idx)]
        doc_ids.append(int(row["id"]))
    return doc_ids


def _compute_mrr_map_from_lists(retrieved_lists: list, relevant_lists: list):
    mrr_list = []
    map_list = []

    for retrieved_ids, relevant_ids in zip(retrieved_lists, relevant_lists):
        relevant_set = {int(x) for x in relevant_ids}
        retrieved_clean = [int(x) for x in retrieved_ids]

        rr = 0.0
        for rank, doc_id in enumerate(retrieved_clean, start=1):
            if doc_id in relevant_set:
                rr = 1.0 / rank
                break
        mrr_list.append(rr)

        hit_count = 0
        sum_precisions = 0.0
        for rank, doc_id in enumerate(retrieved_clean, start=1):
            if doc_id in relevant_set:
                hit_count += 1
                sum_precisions += hit_count / rank

        ap = (sum_precisions / len(relevant_set)) if len(relevant_set) > 0 else 0.0
        map_list.append(ap)

    if not mrr_list:
        return 0.0, 0.0
    return float(np.mean(mrr_list)), float(np.mean(map_list))


def siapkan_queries_evaluation_data(
    engine: HybridRetrievalEngine,
    queries: list = KUERI_20,
    qrels_path: str = QRELS_PATH,
) -> list:
    if os.path.exists(qrels_path):
        with open(qrels_path, "r", encoding="utf-8") as f:
            qrels = json.load(f)
    else:
        by_id = engine.df_korpus.set_index("id")
        qrels = {}

        for q in queries:
            bm25_idx = engine.search_bm25(q, top_k=15)
            dense_idx = engine.search_dense(q, top_k=15)
            rrf_res = engine.reciprocal_rank_fusion(bm25_idx, dense_idx, k=60, top_k=15)

            kandidat_ids = []
            for idx in list(bm25_idx) + list(dense_idx):
                doc_id = int(engine.df_korpus.iloc[int(idx)]["id"])
                if doc_id not in kandidat_ids:
                    kandidat_ids.append(doc_id)
            for res in rrf_res:
                doc_id = int(res["id"])
                if doc_id not in kandidat_ids:
                    kandidat_ids.append(doc_id)

            tokens = [t for t in q.lower().split() if len(t) > 2] or [q.lower()]
            relevan_ids = []
            for doc_id in kandidat_ids:
                row = by_id.loc[doc_id]
                teks = f"{row['judul']} {row['ringkasan']} {row['teks_clean']}".lower()
                if any(tok in teks for tok in tokens):
                    relevan_ids.append(int(doc_id))

            qrels[q] = relevan_ids

        with open(qrels_path, "w", encoding="utf-8") as f:
            json.dump(qrels, f, indent=2, ensure_ascii=False)

    return [{"query": q, "relevant_ids": [int(x) for x in qrels.get(q, [])]} for q in queries]


def calculate_mrr_map(queries_evaluation_data, engine: HybridRetrievalEngine, top_k=5, rrf_k=60):
    rrf_retrieved_all = []
    relevant_all = []

    for item in queries_evaluation_data:
        query = item["query"]
        relevant_ids = [int(x) for x in item["relevant_ids"]]

        bm25_idx = engine.search_bm25(query, top_k=50)
        dense_idx = engine.search_dense(query, top_k=50)
        results = engine.reciprocal_rank_fusion(bm25_idx, dense_idx, k=rrf_k, top_k=top_k)

        retrieved_ids = [int(res["id"]) for res in results]
        rrf_retrieved_all.append(retrieved_ids)
        relevant_all.append(relevant_ids)

    return _compute_mrr_map_from_lists(rrf_retrieved_all, relevant_all)


def evaluate_all_methods(queries_evaluation_data, engine: HybridRetrievalEngine, top_k=20, rrf_k=60):
    methods = {
        "BM25": {"retrieved": [], "times_ms": []},
        "Dense": {"retrieved": [], "times_ms": []},
        "RRF": {"retrieved": [], "times_ms": []},
    }
    relevant_all = [[int(x) for x in item["relevant_ids"]] for item in queries_evaluation_data]

    for item in queries_evaluation_data:
        query = item["query"]

        t0 = time.perf_counter()
        bm25_idx = engine.search_bm25(query, top_k=max(top_k, 50))
        t_bm25 = (time.perf_counter() - t0) * 1000.0
        methods["BM25"]["times_ms"].append(t_bm25)
        methods["BM25"]["retrieved"].append(_indices_to_doc_ids(engine, bm25_idx[:top_k]))

        t0 = time.perf_counter()
        dense_idx = engine.search_dense(query, top_k=max(top_k, 50))
        t_dense = (time.perf_counter() - t0) * 1000.0
        methods["Dense"]["times_ms"].append(t_dense)
        methods["Dense"]["retrieved"].append(_indices_to_doc_ids(engine, dense_idx[:top_k]))

        t0 = time.perf_counter()
        rrf_results = engine.reciprocal_rank_fusion(bm25_idx, dense_idx, k=rrf_k, top_k=top_k)
        t_rrf = (time.perf_counter() - t0) * 1000.0
        methods["RRF"]["times_ms"].append(t_bm25 + t_dense + t_rrf)
        methods["RRF"]["retrieved"].append([int(res["id"]) for res in rrf_results])

    summary = {}
    for name, data in methods.items():
        mrr, map_score = _compute_mrr_map_from_lists(data["retrieved"], relevant_all)
        avg_ms = float(np.mean(data["times_ms"])) if data["times_ms"] else 0.0
        summary[name] = {
            "MRR": mrr,
            "MAP": map_score,
            "avg_ms": avg_ms,
        }
    return summary


if __name__ == "__main__":
    if os.path.exists(QRELS_PATH) and os.path.getsize(QRELS_PATH) == 0:
        os.remove(QRELS_PATH)

    engine = HybridRetrievalEngine(csv_path="korpus_berita_preprocessing.csv")
    queries_eval = siapkan_queries_evaluation_data(engine, KUERI_20, QRELS_PATH)

    top_k_eval = 20
    hasil = evaluate_all_methods(queries_eval, engine, top_k=top_k_eval, rrf_k=60)

    kosong = [x["query"] for x in queries_eval if len(x["relevant_ids"]) == 0]
    print(f"Evaluasi {len(queries_eval)} kueri pada {len(engine.df_korpus)} dokumen (Top-{top_k_eval})")
    if kosong:
        print(f"Catatan: {len(kosong)} kueri belum punya dokumen relevan di pooling: {kosong}\n")
    else:
        print()

    for metode, metrik in hasil.items():
        print(
            f"[{metode:5s}] MRR@{top_k_eval}: {metrik['MRR']:.4f} | "
            f"MAP@{top_k_eval}: {metrik['MAP']:.4f} | "
            f"Rata-rata waktu: {metrik['avg_ms']:.2f} ms/kueri"
        )