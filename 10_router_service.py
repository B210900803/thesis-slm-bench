"""Router үйлчилгээ (Kubernetes дээр ажиллана) + scale-to-zero + вэб интерфэйс.
  GET  /                            -> вэб интерфэйс (ui/index.html)
  POST /v1/route  {"query": "..."}  -> ангилал, итгэл (SLM дуудахгүй)
  POST /v1/ask    {"query": "..."}  -> ангилал + тохирох SLM-ийн хариулт
                  {"query": "...", "category": "math"} -> /v1/route-ээр өмнө нь ангилсныг дахин ангилахгүй (UI)
  GET  /healthz                     -> бэлэн эсэх, ангилал бүрийн загвар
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
  UI_DIR        : вэб интерфэйсийн хавтас (анхдагч: энэ файлын хажуудах ui/)
Том загвар руу ХЭЗЭЭ Ч шилжүүлэхгүй: SLM ажиллахгүй бол 503 буцаана.
Локал ажиллуулах:  ROUTES_JSON='...' python 10_router_service.py
"""
import importlib, json, os, re, threading, time
from collections import defaultdict
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from typing import Optional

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
UI_DIR = os.environ.get("UI_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui"))

app = FastAPI(title="SLM Router", version="1.2")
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
    category: Optional[str] = None  # UI /v1/route-ээр ангилсан бол дахин ангилахгүй


def _count(name, value=1.0):
    with _lock:
        METRICS[name] += value


# ---------------------------------------------------------------- scale-to-zero
def list_replicas():
    """Namespace-ийн бүх deployment-ийг НЭГ хүсэлтээр: {нэр: (spec.replicas, readyReplicas)} (UI 3 с тутам асууна)."""
    r = k8s.get(f"/apis/apps/v1/namespaces/{NAMESPACE}/deployments")
    r.raise_for_status()
    return {d["metadata"]["name"]: (int(d["spec"].get("replicas", 0)), int(d.get("status", {}).get("readyReplicas") or 0))
            for d in r.json().get("items", [])}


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
            "models": {c: {"model": cfg["model"], "deployment": deployment_of(cfg)} for c, cfg in ROUTES.items()},
            "scale_to_zero": k8s is not None, "idle_seconds": IDLE_SECONDS}


@app.get("/scale")
def scale_status():
    now, out, reps, err = time.time(), {}, {}, None
    if k8s is not None:
        try:
            reps = list_replicas()
        except httpx.HTTPError as e:
            err = str(e)
    for dep in DEPLOYMENTS:
        item = {"idle_s": round(now - LAST_USED[dep])}
        if err:
            item["error"] = err
        elif dep in reps:
            item["replicas"], item["ready"] = reps[dep]
        elif k8s is not None:
            item["error"] = "deployment олдсонгүй"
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
    if q.category:  # UI өмнө нь /v1/route дуудсан: router-ийн тоолуур давхар тоологдохгүй
        if q.category not in ROUTES:
            raise HTTPException(400, f"'{q.category}' ангилал байхгүй. Боломжтой: {sorted(ROUTES)}")
        r = {"category": q.category, "confidence": None, "router_ms": None}
    else:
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


@app.get("/", include_in_schema=False)
def ui():
    path = os.path.join(UI_DIR, "index.html")
    if not os.path.exists(path):
        raise HTTPException(404, f"UI олдсонгүй: {path}")
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


@app.get("/results.json", include_in_schema=False)
def ui_results():
    """12_ui_results.py-ийн гаргасан туршилтын үр дүн (байхгүй бол UI суулгасан тоогоо харуулна)."""
    path = os.path.join(UI_DIR, "results.json")
    if not os.path.exists(path):
        raise HTTPException(404, "results.json алга: python 12_ui_results.py")
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    with _lock:
        return "\n".join(f"{k} {v}" for k, v in sorted(METRICS.items())) + "\n"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
