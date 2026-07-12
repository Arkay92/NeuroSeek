from docgun import ingest
from neuroseek import NeuroSymbolicIndex
from neuroseek.integrations.docgun import index_document

index = NeuroSymbolicIndex()
index_document(index, ingest("policy.pdf"))
print(index.search("current policy"))

