from utils.rag import process_document


def test_process_document_empty_text_returns_no_chunks():
    chunks, index = process_document("")

    assert chunks == []
    assert index is None
