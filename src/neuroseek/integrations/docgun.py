from typing import Any

def index_document(index, document: Any) -> int:
    """Index a DocGun document without importing DocGun at module import time."""
    count = 0
    elements = getattr(document, "elements", None) or getattr(document, "content", [])
    for position, element in enumerate(elements):
        text = getattr(element, "text", None) or getattr(element, "content", None)
        if not text: continue
        location = getattr(element, "location", None); extra = getattr(element, "metadata", {}) or {}
        element_id = str(getattr(element, "element_id", f"element-{position}"))
        index.add(id=element_id, text=str(text), metadata={
            "document_id": str(getattr(document, "document_id", getattr(document, "id", "document"))),
            "source_name": getattr(document, "source_name", None), "element_id": element_id,
            "element_type": str(getattr(element, "type", type(element).__name__)),
            "hierarchy": getattr(element, "hierarchy", []), "page": getattr(location, "page", None),
            "extraction_confidence": getattr(element, "confidence", 1.0), "parser": extra.get("parser"),
        }); count += 1
    return count

