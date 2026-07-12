from neuroseek import Condition, NeuroSymbolicIndex, Rule

index = NeuroSymbolicIndex()
index.add(id="old", text="The travel allowance is £20.", metadata={"current": False})
index.add(id="new", text="The travel allowance is £30.", metadata={"current": True})
index.rules.add(Rule(name="current", conditions=(Condition(field="metadata.current", value=True),), required=True))
print(index.search("travel allowance", goals=["current"]))

