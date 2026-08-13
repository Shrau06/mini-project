from document_loader import load_pdf
from chunk_document import chunk_documents

from vector_store import (
    create_vector_store,
    get_semantic_retriever
)

from BM25_retriever import (
    create_bm25_retriever
)

from Hybrid_retriever import (
    create_hybrid_retriever
)


# ============================================================
# 1. Load PDF
# ============================================================

pdf_path = "data/Chemistry 12th.pdf"

documents = load_pdf(pdf_path)

print("Documents loaded:", len(documents))


# ============================================================
# 2. Chunk documents
# ============================================================

chunks = chunk_documents(
    documents,
    chunk_size=500,
    chunk_overlap=100
)

print("Chunks created:", len(chunks))


# ============================================================
# 3. Create semantic/vector store
# ============================================================

vector_db = create_vector_store(
    chunks,
    collection_name="chemistry",
    persist_directory="chroma_db"
)


# ============================================================
# 4. Create semantic retriever
# ============================================================

semantic_retriever = get_semantic_retriever(
    vector_db,
    k=10
)


# ============================================================
# 5. Create BM25 retriever
# ============================================================

bm25_retriever = create_bm25_retriever(
    chunks,
    k=10
)


# ============================================================
# 6. Create hybrid retriever
# ============================================================

hybrid_retriever = create_hybrid_retriever(
    semantic_retriever=semantic_retriever,
    bm25_retriever=bm25_retriever,
    semantic_weight=0.5,
    bm25_weight=0.5
)


# ============================================================
# 7. Query
# ============================================================

query = "What is halogenation?"


# ============================================================
# 8. Hybrid search
# ============================================================

results = hybrid_retriever.invoke(query)


# ============================================================
# 9. Display results
# ============================================================

print("\n")
print("=" * 80)
print("QUERY")
print("=" * 80)

print(query)


print("\n")
print("=" * 80)
print("HYBRID SEARCH RESULTS")
print("=" * 80)


for i, document in enumerate(results):

    print("\n")
    print("-" * 80)

    print(f"RANK: {i + 1}")

    print("-" * 80)

    print("\nCONTENT:")
    print(document.page_content)

    print("\nMETADATA:")
    print(document.metadata)