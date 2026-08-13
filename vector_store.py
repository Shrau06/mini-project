from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbeddings:

    def __init__(
        self,
        model_name="all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):

        embeddings = self.model.encode(
            texts,
            show_progress_bar=False
        )

        return embeddings.tolist()

    def embed_query(self, text):

        embedding = self.model.encode(text)

        return embedding.tolist()


def create_vector_store(
    chunks,
    collection_name="chemistry",
    persist_directory="chroma_db"
):
    """
    Create a Chroma vector store from document chunks.
    """

    embeddings = SentenceTransformerEmbeddings()

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory
    )

    return vector_db


def get_semantic_retriever(
    vector_db,
    k=10
):
    """
    Convert ChromaDB into a semantic retriever.
    """

    retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k
        }
    )

    return retriever