"""Router үйлчилгээ (Kubernetes дээр ажиллана) + scale-to-zero.
  POST /v1/route  {"query": "..."}  -> ангилал, итгэл (SLM дуудахгүй)
  POST /v1/ask    {"query": "..."}  -> ангилал + тохирох SLM-ийн хариулт
  GET  /healthz                     -> бэлэн эсэх
  GET  /scale                       -> SLM deployment бүрийн replicas, сүүлд ашигласан хугацаа
  GET  /metrics                     -> Prometheus формат: тоо, хугацаа, cold start
Тохиргоо (орчны хувьсагч):
  ROUTER_PATH   : router.joblib (03_router.py-ээр сургасан)
  ROUTES_JSON   : {"general": {"url": "http://slm-qwen3:11434", "model": "qwen3:1.7b"}, ...}
  MAX_TOKENS    : SLM-ийн хариултын дээд урт (анхдагч 256)
  SCALE_TO_ZERO : "1" бол асаана. Асуулт ирэхэд 0 pod-той SLM-ийг 1 болгож асаана (cold start),
                  IDLE_SECONDS (анхдагч 120) ашиглагдаагүй SLM-ийг 0 болгож унтраана.
                  Knative/KEDA-ийн "activator" зарчимтай ижил, нэмэлт компонентгүй.
  NAMESPACE     : анхдагч slm
Том загвар руу ХЭЗЭЭ Ч шилжүүлэхгүй: SLM ажиллахгүй бол 503 буцаана.
Локал ажиллуулах:  ROUTES_JSON='...' python 10_router_service.py
"""
import importlib, json, os, re, threading, time
from collections import defaultdict
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

LocalRouter = importlib.import_module("03_router").LocalRouter

ROUTER_PATH = os.environ.get("ROUTER_PATH", "router.joblib")
ROUTES = json.loads(os.environ.get("ROUTES_JSON", "{}"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "256"))
TIMEOUT = float(os.environ.get("SLM_TIMEOUT", "300"))
SCALE_TO_ZERO = os.environ.get("SCALE_TO_ZERO", "0") == "1"
IDLE_SECONDS = float(os.environ.get("IDLE_SECONDS", "120"))
COLD_START_TIMEOUT = float(os.environ.get("COLD_START_TIMEOUT", "300"))
NAMESPACE = os.environ.get("NAMESPACE", "slm")
SA_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"

app = FastAPI(title="SLM Router", version="1.1")
router = LocalRouter.load(ROUTER_PATH)
http = httpx.Client(timeout=TIMEOUT)
_lock = threading.Lock()
METRICS = defaultdict(float)


def deployment_of(cfg):
    """ROUTES-ийн бичлэгээс Kubernetes deployment-ийн нэр: "deployment" эсвэл URL-ийн host (slm-qwen3)."""
    return cfg.get("deployment") or urlparse(cfg["url"]).hostname


DEPLOYMENTS = sorted({deployment_of(c) for c in ROUTES.values()})
LAST_USED = {d: time.time() for d in DEPLOYMENTS}
_scale_locks = {d: threading.Lock() for d in DEPLOYMENTS}


def _k8s_client():
    """Pod доторх ServiceAccount-аар Kubernetes API-д хандах client."""
    token = open(f"{SA_DIR}/token").read().strip()
    return httpx.Client(base_url="https://kubernetes.default.svc", verify=f"{SA_DIR}/ca.crt", timeout=10,
                        headers={"Authorization": f"Bearer {token}"})


k8s = _k8s_client() if SCALE_TO_ZERO and os.path.exists(f"{SA_DIR}/token") else None


class Query(BaseModel):
    query: str


def _count(name, value=1.0):
    with _lock:
        METRICS[name] += value


# ---------------------------------------------------------------- scale-to-zero
def get_replicas(dep):
    r = k8s.get(f"/apis/apps/v1/namespaces/{NAMESPACE}/deployments/{dep}")
    r.raise_for_status()
    d = r.json()
    return int(d["spec"].get("replicas", 0)), int(d.get("status", {}).get("readyReplicas") or 0)


def set_replicas(dep, n):
    r = k8s.patch(f"/apis/apps/v1/namespaces/{NAMESPACE}/deployments/{dep}/scale",
                  json={"spec": {"replicas": n}}, headers={"Content-Type": "application/merge-patch+json"})
    r.raise_for_status()


def ensure_up(dep, category):
    """SLM 0 pod-той бол 1 болгож, бэлэн болтол хүлээнэ. Буцаах: cold start хугацаа (сек) эсвэл 0."""
    if k8s is None:
        return 0.0
    with _scale_locks[dep]:
        want, ready = get_replicas(dep)
        if ready >= 1:
            return 0.0
        t0 = time.perf_counter()
        if want < 1:
            set_replicas(dep, 1)
            _count(f'scale_up_total{{deployment="{dep}"}}')
        while time.perf_counter() - t0 < COLD_START_TIMEOUT:
            time.sleep(1)
            if get_replicas(dep)[1] >= 1:
                sec = time.perf_counter() - t0
                _count(f'cold_starts_total{{category="{category}"}}')
                _count(f'cold_start_seconds_sum{{category="{category}"}}', sec)
                return sec
        raise HTTPException(503, f"{dep} {COLD_START_TIMEOUT:.0f} с-д асаж амжсангүй (cold start)")


def reap_idle(now=None):
    """IDLE_SECONDS ашиглагдаагүй SLM-ийг 0 болгоно. Буцаах: унтраасан deployment-ууд."""
    if k8s is None:
        return []
    now, stopped = now or time.time(), []
    for dep in DEPLOYMENTS:
        if now - LAST_USED[dep] < IDLE_SECONDS or _scale_locks[dep].locked():
            continue
        try:
            if get_replicas(dep)[0] > 0:
                set_replicas(dep, 0)
                _count(f'scale_down_total{{deployment="{dep}"}}')
                stopped.append(dep)
        except httpx.HTTPError:
            pass
    return stopped


def _reaper_loop():
    while True:
        time.sleep(15)
        reap_idle()


@app.on_event("startup")
def _start_reaper():
    if k8s is not None:
        threading.Thread(target=_reaper_loop, daemon=True).start()


# ---------------------------------------------------------------- API
@app.get("/healthz")
def healthz():
    return {"status": "ok", "backend": router.backend, "routes": sorted(ROUTES),
            "scale_to_zero": k8s is not None, "idle_seconds": IDLE_SECONDS}


@app.get("/scale")
def scale_status():
    now, out = time.time(), {}
    for dep in DEPLOYMENTS:
        item = {"idle_s": round(now - LAST_USED[dep])}
        if k8s is not None:
            try:
                item["replicas"], item["ready"] = get_replicas(dep)
            except httpx.HTTPError as e:
                item["error"] = str(e)
        out[dep] = item
    return out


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
    dep = deployment_of(cfg)
    LAST_USED[dep] = time.time()
    try:
        cold = ensure_up(dep, r["category"])
    except httpx.HTTPError as e:
        raise HTTPException(503, f"Kubernetes API алдаа ({dep}): {e}") from e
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
    finally:
        LAST_USED[dep] = time.time()
    slm_sec = time.perf_counter() - t0
    _count(f'slm_seconds_sum{{category="{r["category"]}"}}', slm_sec)
    text = d.get("response", "")
    answer = text.split("</think>")[-1].strip() if "</think>" in text else re.sub(r"<think>.*", "", text, flags=re.S).strip()
    return {**r, "model": cfg["model"], "service": cfg["url"], "deployment": dep, "answer": answer,
            "tokens": d.get("eval_count"), "slm_ms": round(slm_sec * 1000, 1),
            "cold_start_ms": round(cold * 1000)}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    with _lock:
        return "\n".join(f"{k} {v}" for k, v in sorted(METRICS.items())) + "\n"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
