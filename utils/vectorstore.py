import faiss
import numpy as np

def build_index(embeddings):

    if embeddings is None or len(embeddings) == 0:
        return None

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(
        np.array(embeddings)
    )

    return index


def search_index(
    index,
    query_embedding,
    k=5
):

    distances, indices = index.search(
        query_embedding,
        k
    )

    return indices