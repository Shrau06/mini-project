from langchain_community.retrievers import BM25Retriever


def create_bm25_retriever(
    chunks,
    k=10
):
    """
    Create a BM25 keyword retriever
    using the same chunks used by ChromaDB.
    """

    retriever = BM25Retriever.from_documents(
        chunks
    )

    retriever.k = k

    return retriever