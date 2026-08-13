from langchain_classic.retrievers import EnsembleRetriever


def create_hybrid_retriever(
    semantic_retriever,
    bm25_retriever,
    semantic_weight=0.5,
    bm25_weight=0.5
):
    """
    Combine semantic and BM25 retrieval
    using EnsembleRetriever.

    EnsembleRetriever uses Reciprocal Rank Fusion (RRF)
    to combine the ranked results.
    """

    hybrid_retriever = EnsembleRetriever(
        retrievers=[
            bm25_retriever,
            semantic_retriever
        ],
        weights=[
            bm25_weight,
            semantic_weight
        ],
        c=60
    )

    return hybrid_retriever