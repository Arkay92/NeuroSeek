def as_retriever(index, top_k: int = 5):
    try:
        from langchain_core.documents import Document
        from langchain_core.retrievers import BaseRetriever
    except ImportError as exc: raise ImportError("Install neuroseek[integrations]") from exc
    class Retriever(BaseRetriever):
        def _get_relevant_documents(self, query: str, *, run_manager=None):
            return [Document(page_content=x.text, metadata={**x.metadata, "score": x.score}) for x in index.search(query, top_k=top_k)]
    return Retriever()

