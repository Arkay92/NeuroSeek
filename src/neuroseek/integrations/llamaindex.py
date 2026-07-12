def retrieve(index, query: str, top_k: int = 5):
    try: from llama_index.core.schema import NodeWithScore, TextNode
    except ImportError as exc: raise ImportError("Install neuroseek[integrations]") from exc
    return [NodeWithScore(node=TextNode(id_=x.id, text=x.text, metadata=x.metadata), score=x.score) for x in index.search(query, top_k=top_k)]

