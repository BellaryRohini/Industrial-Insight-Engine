from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load embedding model only once
model = SentenceTransformer("all-MiniLM-L6-v2")


def split_text(text):
    """
    Split large text into smaller chunks
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(text)

    return chunks


def create_embeddings(chunks):
    """
    Convert text chunks into vector embeddings
    """

    embeddings = model.encode(chunks)

    return embeddings


def create_query_embedding(query):
    """
    Convert user question into embedding
    """

    embedding = model.encode([query])

    return embedding