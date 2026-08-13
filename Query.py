# from document_loader import load_pdf
# from chunk_document import chunk_documents

# from vector_store import (
#     get_semantic_retriever,
#     SentenceTransformerEmbeddings
# )

# from BM25_retriever import create_bm25_retriever
# from Hybrid_retriever import create_hybrid_retriever

# from langchain_chroma import Chroma


# # ============================================================
# # 1. Load document
# # ============================================================

# pdf_path = "D:\\Mini_Project\\mini-project\\data\\Chemistry 12th.pdf"

# documents = load_pdf(pdf_path)

# print(f"Documents loaded: {len(documents)}")


# # ============================================================
# # 2. Chunk document
# # ============================================================

# chunks = chunk_documents(
#     documents,
#     chunk_size=500,
#     chunk_overlap=100
# )

# print(f"Chunks created: {len(chunks)}")


# # ============================================================
# # 3. Load EXISTING ChromaDB
# # ============================================================

# embeddings = SentenceTransformerEmbeddings(
#     model_name="all-MiniLM-L6-v2"
# )

# vector_db = Chroma(
#     collection_name="chemistry",
#     persist_directory="chroma_db",
#     embedding_function=embeddings
# )


# # ============================================================
# # 4. Create Semantic Retriever
# # ============================================================

# semantic_retriever = get_semantic_retriever(
#     vector_db,
#     k=10
# )


# # ============================================================
# # 5. Create BM25 Retriever
# # ============================================================

# bm25_retriever = create_bm25_retriever(
#     chunks,
#     k=10
# )


# # ============================================================
# # 6. Create Hybrid Retriever
# # ============================================================

# hybrid_retriever = create_hybrid_retriever(
#     semantic_retriever=semantic_retriever,
#     bm25_retriever=bm25_retriever,
#     semantic_weight=0.5,
#     bm25_weight=0.5
# )


# # ============================================================
# # 7. Ask Question
# # ============================================================

# query = input("\nEnter your question: ")


# # ============================================================
# # 8. Hybrid Search
# # ============================================================

# results = hybrid_retriever.invoke(query)


# # ============================================================
# # 9. Display Results
# # ============================================================

# print("\n" + "=" * 80)
# print("QUERY")
# print("=" * 80)

# print(query)


# print("\n" + "=" * 80)
# print("HYBRID RETRIEVAL RESULTS")
# print("=" * 80)


# for i, document in enumerate(results):

#     print("\n" + "-" * 80)
#     print(f"RANK {i + 1}")
#     print("-" * 80)

#     print("\nCONTENT:")
#     print(document.page_content)

#     print("\nMETADATA:")
#     print(document.metadata)






# from document_loader import load_pdf
# from chunk_document import chunk_documents

# from vector_store import (
#     get_semantic_retriever,
#     SentenceTransformerEmbeddings
# )

# from BM25_retriever import create_bm25_retriever
# from Hybrid_retriever import create_hybrid_retriever

# from langchain_chroma import Chroma


# # ============================================================
# # 1. LOAD DOCUMENT
# # ============================================================

# pdf_path = r"D:\Mini_Project\mini-project\data\Chemistry 12th.pdf"

# documents = load_pdf(pdf_path)

# print(f"Documents loaded: {len(documents)}")


# # ============================================================
# # 2. CHUNK DOCUMENT
# # ============================================================

# chunks = chunk_documents(documents)

# print(f"Chunks created: {len(chunks)}")


# # ============================================================
# # 3. LOAD EXISTING CHROMADB
# # ============================================================

# embeddings = SentenceTransformerEmbeddings(
#     model_name="all-MiniLM-L6-v2"
# )

# vector_db = Chroma(
#     collection_name="chemistry",
#     persist_directory="chroma_db",
#     embedding_function=embeddings
# )


# # ============================================================
# # 4. CREATE SEMANTIC RETRIEVER
# # ============================================================

# semantic_retriever = get_semantic_retriever(
#     vector_db,
#     k=10
# )


# # ============================================================
# # 5. CREATE BM25 RETRIEVER
# # ============================================================

# bm25_retriever = create_bm25_retriever(
#     chunks,
#     k=10
# )


# # ============================================================
# # 6. CREATE HYBRID RETRIEVER
# # ============================================================

# hybrid_retriever = create_hybrid_retriever(
#     semantic_retriever=semantic_retriever,
#     bm25_retriever=bm25_retriever,
#     semantic_weight=0.5,
#     bm25_weight=0.5
# )


# # ============================================================
# # 7. ASK QUESTION
# # ============================================================

# query = input("\nEnter your question: ")


# # ============================================================
# # 8. HYBRID SEARCH
# # ============================================================

# results = hybrid_retriever.invoke(query)


# # ============================================================
# # 9. DISPLAY RESULTS
# # ============================================================

# print("\n" + "=" * 80)
# print("QUERY")
# print("=" * 80)

# print(query)


# print("\n" + "=" * 80)
# print("HYBRID RETRIEVAL RESULTS")
# print("=" * 80)


# for i, document in enumerate(results):

#     print("\n" + "-" * 80)
#     print(f"RANK {i + 1}")
#     print("-" * 80)

#     print("\nCONTENT:")
#     print(document.page_content)

#     print("\nMETADATA:")
#     print(document.metadata)





from document_loader import load_pdf
from chunk_document import smart_chunk_documents

from vector_store import (
    get_semantic_retriever,
    SentenceTransformerEmbeddings
)

from BM25_retriever import create_bm25_retriever
from Hybrid_retriever import create_hybrid_retriever

from langchain_chroma import Chroma


# ============================================================
# 1. LOAD DOCUMENT
# ============================================================

pdf_path = r"D:\Mini_Project\mini-project\data\Chemistry 12th.pdf"

documents = load_pdf(pdf_path)

print(f"Documents loaded: {len(documents)}")


# ============================================================
# 2. SMART CHUNK DOCUMENT
# ============================================================

chunks = smart_chunk_documents(
    documents,
    chunk_size=500,
    chunk_overlap=100
)

print(f"Smart chunks created: {len(chunks)}")


# ============================================================
# 3. LOAD CHROMA DATABASE
# ============================================================

embeddings = SentenceTransformerEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vector_db = Chroma(
    collection_name="chemistry",
    persist_directory="chroma_db",
    embedding_function=embeddings
)


# ============================================================
# 4. CREATE SEMANTIC RETRIEVER
# ============================================================

semantic_retriever = get_semantic_retriever(
    vector_db,
    k=10
)


# ============================================================
# 5. CREATE BM25 RETRIEVER
# ============================================================

bm25_retriever = create_bm25_retriever(
    chunks,
    k=10
)


# ============================================================
# 6. CREATE HYBRID RETRIEVER
# ============================================================

hybrid_retriever = create_hybrid_retriever(
    semantic_retriever=semantic_retriever,
    bm25_retriever=bm25_retriever,
    semantic_weight=0.5,
    bm25_weight=0.5
)


# ============================================================
# 7. ASK QUESTION
# ============================================================

query = input("\nEnter your question: ")


# ============================================================
# 8. HYBRID SEARCH
# ============================================================

results = hybrid_retriever.invoke(query)


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 80)
print("QUERY")
print("=" * 80)

print(query)


print("\n" + "=" * 80)
print("HYBRID RETRIEVAL RESULTS")
print("=" * 80)


for i, document in enumerate(results):

    print("\n" + "-" * 80)
    print(f"RANK {i + 1}")
    print("-" * 80)

    print("\nCONTENT:")
    print(document.page_content)

    print("\nMETADATA:")
    print(document.metadata)