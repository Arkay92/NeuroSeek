from dataclasses import dataclass, field
from neuroseek import NeuroSymbolicIndex
from neuroseek.integrations.docgun import index_document

@dataclass
class Element:
    element_id: str="e1"; text: str="A policy clause"; type: str="paragraph"; confidence: float=.9; metadata: dict=field(default_factory=dict); hierarchy: list=field(default_factory=lambda:["Policy"]); location: object=None
@dataclass
class Document:
    document_id: str="d1"; source_name: str="policy.pdf"; elements: list=field(default_factory=lambda:[Element()])

def test_docgun_duck_typed_adapter():
    index=NeuroSymbolicIndex(dimensions=16)
    assert index_document(index,Document()) == 1
    assert index.records["e1"].metadata["document_id"] == "d1"

