"""Router үйлчилгээ (Kubernetes дээр ажиллана).
  POST /v1/route  {"query": "..."}  -> ангилал, итгэл (SLM дуудахгүй)
  POST /v1/ask    {"query": "..."}  -> ангилал + тохирох SLM-ийн хариулт
  GET  /healthz                     -> бэлэн эсэх
  GET  /metrics                     -> Prometheus формат: ангилал тус бүрийн тоо, хугацаа
Тохиргоо (орчны хувьсагч):
  ROUTER_PATH  : router.joblib (03_router.py-ээр сургасан)
  ROUTES_JSON  : {"general": {"url": "http://slm-qwen3:11434", "model": "qwen3:1.7b"}, ...}
  MAX_TOKENS   : SLM-ийн хариултын дээд урт (анхдагч 256)
Том загвар руу ХЭЗЭЭ Ч шилжүүлэхгүй: SLM ажиллахгүй бол 503 буцаана.
Локал ажиллуулах:  ROUTES_JSON='...' python 10_router_service.py
"""
import importlib, json, os, re, threading, time
from collections import defaultdict

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

LocalRouter = importlib.import_module("03_router").LocalRouter

ROUTER_PATH = os.environ.get("ROUTER_PATH", "router.joblib")
ROUTES = json.loads(os.environ.get("ROUTES_JSON", "{}"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "256"))
TIMEOUT = float(os.environ.get("SLM_TIMEOUT", "300"))

app = FastAPI(title="SLM Router", version="1.0")
router = LocalRouter.load(ROUTER_PATH)
http = httpx.Client(timeout=TIMEOUT)
_lock = threading.Lock()
METRICS = defaultdict(float)


class Query(BaseModel):
    query: str


def _count(name, value=1.0):
    with _lock:
        METRICS[name] += value


@app.get("/healthz")
def healthz():
    return {"status": "ok", "backend": router.backend, "routes": sorted(ROUTES)}


@app.post("/v1/route")
def route(q: Query):
    cat, conf, _, sec = router.route(q.query)
    _count(f'router_requests_total{{category="{cat}"}}')
    _count("router_seconds_sum", sec)
    return {"category": cat, "confidence": round(conf, 4), "router_ms": round(sec * 1000, 3)}


@app.post("/v1/ask")
def ask(q: Query):
    r = route(q)
    cfg = ROUTES.get(r["category"])
    if not cfg:
        raise HTTPException(503, f"'{r['category']}' ангиллын SLM тохируулаагүй (ROUTES_JSON)")
    body = {"model": cfg["model"], "prompt": q.query, "stream": False, "options": {"num_predict": MAX_TOKENS}}
    if cfg["model"].startswith("qwen3"):
        body["think"] = False  # Qwen3-ийн бодох горимыг унтраана (05/08-ийн туршилттай ижил)
    t0 = time.perf_counter()
    try:
        resp = http.post(f"{cfg['url'].rstrip('/')}/api/generate", json=body)
        resp.raise_for_status()
        d = resp.json()
    except httpx.HTTPError as e:
        _count(f'slm_errors_total{{category="{r["category"]}"}}')
        raise HTTPException(503, f"SLM ({cfg['url']}) хариу өгсөнгүй: {e}") from e
    slm_sec = time.perf_counter() - t0
    _count(f'slm_seconds_sum{{category="{r["category"]}"}}', slm_sec)
    text = d.get("response", "")
    answer = text.split("</think>")[-1].strip() if "</think>" in text else re.sub(r"<think>.*", "", text, flags=re.S).strip()
    return {**r, "model": cfg["model"], "service": cfg["url"], "answer": answer,
            "tokens": d.get("eval_count"), "slm_ms": round(slm_sec * 1000, 1)}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    with _lock:
        return "\n".join(f"{k} {v}" for k, v in sorted(METRICS.items())) + "\n"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
