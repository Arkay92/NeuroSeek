def create_app(index):
    try: from fastapi import FastAPI
    except ImportError as exc: raise ImportError("Install neuroseek[api]") from exc
    app = FastAPI(title="NeuroSeek", version="0.1.1")
    @app.get("/health")
    def health(): return {"status": "ok", "records": len(index.records)}
    @app.post("/search")
    def search(payload: dict): return [x.model_dump() for x in index.search(**payload)]
    return app

