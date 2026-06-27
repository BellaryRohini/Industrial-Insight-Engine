from utils.embeddings import (
    split_text,
    create_embeddings,
    create_query_embedding
)

from utils.vectorstore import (
    build_index,
    search_index
)


def process_document(text):

    chunks = split_text(text)

    if not chunks:
        return [], None

    embeddings = create_embeddings(chunks)

    index = build_index(embeddings)

    return chunks, index


def retrieve_context(
    question,
    chunks,
    index
):

    query_embedding = create_query_embedding(
        question
    )

    indices = search_index(
        index,
        query_embedding
    )

    context = ""

    for i in indices[0]:
        context += chunks[i] + "\n\n"

    return context