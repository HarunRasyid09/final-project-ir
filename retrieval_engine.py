import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class HybridRetrievalEngine:
    def __init__(self, csv_path="korpus_berita_preprocessing.csv"):
        self.df_korpus = pd.read_csv(csv_path, sep=";")
        self.df_korpus["teks_clean"] = self.df_korpus["teks_clean"].fillna("")
        self.corpus_texts = self.df_korpus["teks_clean"].tolist()

        # Inisialisasi BM25
        tokenized_corpus = [doc.split(" ") for doc in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Inisialisasi Dense Retriever
        self.model_embed = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.corpus_embeddings = self.model_embed.encode(
            self.corpus_texts, show_progress_bar=False
        )

    def search_bm25(self, query, top_k=50):
        query_tokenized = query.lower().split(" ")
        scores = self.bm25.get_scores(query_tokenized)
        return [int(i) for i in np.argsort(scores)[::-1][:top_k]]

    def search_dense(self, query, top_k=50):
        query_embedding = self.model_embed.encode([query])
        similarities = cosine_similarity(query_embedding, self.corpus_embeddings)[0]
        return [int(i) for i in np.argsort(similarities)[::-1][:top_k]]

    def reciprocal_rank_fusion(self, bm25_ranking, dense_ranking, k=60, top_k=5):
        rrf_scores = {}
        for rank, doc_idx in enumerate(bm25_ranking):
            idx = int(doc_idx)
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + (rank + 1))
        for rank, doc_idx in enumerate(dense_ranking):
            idx = int(doc_idx)
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + (rank + 1))

        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        top_results = []
        for doc_idx, score in sorted_docs[:top_k]:
            row = self.df_korpus.iloc[int(doc_idx)]
            raw_id = row["id"]
            if pd.notna(raw_id):
                try:
                    clean_id = int(raw_id)
                except (ValueError, TypeError):
                    clean_id = str(raw_id)
            else:
                clean_id = ""

            top_results.append({
                "id": clean_id,
                "judul": str(row["judul"]) if pd.notna(row["judul"]) else "Tanpa Judul",
                "url": str(row["url"]).strip() if pd.notna(row["url"]) else "",
                "sumber": str(row["sumber"]).strip() if pd.notna(row["sumber"]) else "-",
                "rrf_score": float(score),
            })
        return top_results