import streamlit as st
from retrieval_engine import HybridRetrievalEngine

st.set_page_config(page_title="Hybrid News Search Engine", page_icon="📰", layout="wide")


@st.cache_resource
def load_engine():
    return HybridRetrievalEngine("korpus_berita_preprocessing.csv")


with st.spinner("Memuat model pencarian hibrid (BM25 + Dense Retrieval)..."):
    engine = load_engine()

st.title("📰 Mesin Pencari Berita Hibrid (Antaranews)")
st.markdown("Proyek Akhir Information Retrieval: BM25 + Dense Retrieval via **RRF**.")

query = st.text_input(
    "Masukkan Kueri Pencarian Berita:",
    placeholder="Contoh: kecerdasan buatan dan transformasi digital umkm",
)
top_k = st.slider("Jumlah Hasil Dokumen Teratas (Top-K):", min_value=1, max_value=10, value=5)

if st.button("Cari Berita", type="primary"):
    if not query.strip():
        st.warning("Silakan masukkan kata kunci kueri terlebih dahulu!")
    else:
        with st.spinner(f"Mencari berita untuk kueri: '{query}'..."):
            bm25_r = engine.search_bm25(query, top_k=50)
            dense_r = engine.search_dense(query, top_k=50)
            hasil = engine.reciprocal_rank_fusion(bm25_r, dense_r, top_k=top_k)

            st.success(f"Ditemukan {len(hasil)} berita relevan teratas!")
            for idx, res in enumerate(hasil, 1):
                url = str(res.get("url") or "").strip()
                judul = str(res.get("judul") or "Tanpa Judul").strip()
                sumber = str(res.get("sumber") or "-").strip()
                doc_id = res.get("id", "-")
                rrf_score = float(res.get("rrf_score", 0.0))

                with st.container():
                    st.markdown(f"### Peringkat {idx} (Skor RRF: `{rrf_score:.4f}`)")
                    st.write(f"**ID Dokumen:** {doc_id} | **Sumber Rubrik:** {sumber}")
                    if url.startswith(("http://", "https://")):
                        st.markdown(f"**Judul:** [{judul}]({url})")
                        st.markdown(f"**URL Asli:** [{url}]({url})")
                    else:
                        st.markdown(f"**Judul:** {judul}")
                        st.caption("URL tidak tersedia pada dokumen ini.")
                    st.divider()