from neuroseek import NeuroSymbolicIndex

index = NeuroSymbolicIndex()
index.add(id="contract", text="Employees must provide four weeks written notice.", metadata={"trust": .95})
for result in index.search("How much notice must I provide?"):
    print(result.text, result.score, result.confidence)

