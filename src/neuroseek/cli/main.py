from __future__ import annotations
import argparse, json, time
from pathlib import Path
from neuroseek import Condition, NeuroSymbolicIndex, Rule

def parser():
    p=argparse.ArgumentParser(prog="neuroseek", description="Explainable neuro-symbolic search")
    sub=p.add_subparsers(dest="command", required=True)
    init=sub.add_parser("init"); init.add_argument("directory")
    add=sub.add_parser("add"); add.add_argument("directory"); add.add_argument("paths", nargs="+"); add.add_argument("--recursive", action="store_true"); add.add_argument("--document-type")
    search=sub.add_parser("search"); search.add_argument("directory"); search.add_argument("query"); search.add_argument("--top-k", type=int, default=5); search.add_argument("--explain", action="store_true")
    fact=sub.add_parser("fact"); fact.add_argument("directory"); fact.add_argument("subject"); fact.add_argument("predicate"); fact.add_argument("object")
    rule=sub.add_parser("rule"); rule.add_argument("directory"); rule.add_argument("file")
    bench=sub.add_parser("benchmark"); bench.add_argument("directory"); bench.add_argument("queries")
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    if args.command == "init": NeuroSymbolicIndex().save(args.directory); print(f"Initialized {args.directory}"); return
    index=NeuroSymbolicIndex.load(args.directory)
    if args.command == "add":
        paths=[]
        for raw in args.paths:
            path=Path(raw); paths.extend(path.rglob("*") if args.recursive and path.is_dir() else [path])
        for path in paths:
            if path.is_file(): index.add(id=str(path.resolve()), text=path.read_text(encoding="utf-8", errors="replace"), metadata={"source_name": path.name, "document_type": args.document_type})
        index.save(args.directory); print(f"Indexed {len(paths)} path(s)")
    elif args.command == "search":
        for result in index.search(args.query, top_k=args.top_k, explain=args.explain): print(json.dumps(result.model_dump(), indent=2, default=str))
    elif args.command == "fact": index.facts.add(args.subject,args.predicate,args.object); index.save(args.directory)
    elif args.command == "rule":
        data=json.loads(Path(args.file).read_text()); index.rules.add(Rule(name=data["name"], conditions=tuple(Condition.model_validate(x) for x in data["conditions"]), score_delta=data.get("score_delta",0), required=data.get("required",False), reason=data.get("reason",""))); index.save(args.directory)
    elif args.command == "benchmark":
        queries=json.loads(Path(args.queries).read_text()); started=time.perf_counter()
        for query in queries: index.search(query if isinstance(query,str) else query["query"])
        elapsed=time.perf_counter()-started; print(json.dumps({"queries":len(queries),"seconds":elapsed,"qps":len(queries)/elapsed},indent=2))

if __name__ == "__main__": main()

