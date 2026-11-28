"""7 SLM эрчим хүчний туршилт (Colab / WSL / Linux, NVIDIA GPU).

  python 05_bench.py --mode seq                       # ангиллыг урьдчилан өгнө (router-гүй)
  python 05_bench.py --mode seq --router local        # өөрийн local router (router.joblib)
  python 05_bench.py --mode seq --router jev          # Jev (OpenRouter API)
  python 05_bench.py --mode resident                  # бүх SLM нэг дор GPU-д
  python 05_bench.py --mode baseline                  # 27B суурь загвар
  python 05_bench.py --mode seq --only math --queries 2 --repeats 1 --tag smoke   # богино шалгалт

Гаралт: results_<mode>[_<router>][_<tag>].json, summary_...csv, routing_<router>.json
Байгаа файлыг дарж бичихээс өмнө .bak-<цаг> болгож хадгална.
"""
import argparse, gc, importlib, json, os, time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

QUERIES = importlib.import_module("01_queries").QUERIES      # тоогоор эхэлсэн файлыг importlib-ээр
_p = importlib.import_module("04_power")
PowerMeter, gpu_count, idle_power = _p.PowerMeter, _p.gpu_count, _p.idle_power

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mode", choices=["seq", "resident", "baseline"], required=True)
ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--tokens", type=int, default=100)
ap.add_argument("--only", default="", help="зөвхөн эдгээр ангилал, жишээ: math,tools")
ap.add_argument("--queries", type=int, default=5, help="ангилал тутмын асуулгын тоо")
ap.add_argument("--router", choices=["none", "jev", "local"], default="none", help="seq горимд асуулгыг хэн чиглүүлэх")
ap.add_argument("--router-path", default="router.joblib", help="local router-ийн файл")
ap.add_argument("--tag", default="", help="гаралтын файлын нэрийн нэмэлт (жишээ: smoke)")
args = ap.parse_args()

MODELS = {
    "general": "Qwen/Qwen3-4B",
    "code": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "math": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "tools": "Qwen/Qwen3-1.7B",
    "docs": "microsoft/Phi-4-mini-instruct",
    "struct": "Qwen/Qwen2.5-Coder-3B-Instruct",  # кодчилолтой ижил загвар
    "write": "google/gemma-3-4b-it",
}
ALL_MODELS = dict(MODELS)
if args.only:
    MODELS = {k: v for k, v in MODELS.items() if k in args.only.split(",")}
BASELINE = "google/gemma-3-27b-it"

N_GPU = gpu_count()
if N_GPU == 0:
    raise SystemExit("NVIDIA GPU олдсонгүй (nvidia-smi ажиллаж байгааг шалга).")
USED = [0] if args.mode == "seq" else list(range(N_GPU))  # чадлыг нь хэмжих GPU-үүд

q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)


def load(repo, device_map):
    tok = AutoTokenizer.from_pretrained(repo)
    kw = dict(quantization_config=q4, device_map=device_map)
    if device_map == "auto":
        kw["max_memory"] = {i: f"{int(torch.cuda.get_device_properties(i).total_memory / 2**30 * 0.9)}GiB"
                            for i in range(N_GPU)}
    return tok, AutoModelForCausalLM.from_pretrained(repo, **kw)


def warmup(tok, m):
    m.generate(**tok("warmup", return_tensors="pt").to(m.device), max_new_tokens=8)


def run_one(tok, m, q):
    x = tok(q, return_tensors="pt").to(m.device)
    for i in USED:
        torch.cuda.synchronize(i)
    with PowerMeter(USED) as pm:
        m.generate(**x, max_new_tokens=args.tokens, min_new_tokens=args.tokens, do_sample=False)
        for i in USED:
            torch.cuda.synchronize(i)
    return pm.sec, pm.j


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


results = []


def record(cat, repo, dt, j, idle_w, **extra):
    # joules = idle хассан (net), joules_gross = GPU-ийн нийт эрчим хүч; idle_w-г хадгалснаар дараа нь дахин тооцож болно
    results.append(dict(cat=cat, repo=repo, sec=dt, joules=max(j - idle_w * dt, 0.0), joules_gross=j, idle_w=idle_w,
                        tokens=args.tokens, **extra))


def bench_queries(tok, m, items, idle_w, repo):
    """items: [(ангилал, асуулга, extra_dict), ...]"""
    for cat, q, extra in items:
        for _ in range(args.repeats):
            dt, j = run_one(tok, m, q)
            record(cat, repo, dt, j, idle_w, **extra)


# ============================================================================ seq + router
if args.mode == "seq" and args.router != "none":
    # 1) Бүх асуулгыг эхлээд чиглүүлнэ (SLM ачаалагдаагүй, GPU цэвэр үед)
    router_joules = None
    if args.router == "jev":
        route_fn = importlib.import_module("07_jev_router").route
    else:
        _r = importlib.import_module("03_router")
        LocalRouter, measure_route_cost = _r.LocalRouter, _r.measure_route_cost
        R = LocalRouter.load(args.router_path)
        route_fn = R.route
        all_q = [q for c in MODELS for q in QUERIES[c][:args.queries]]
        rc = measure_route_cost(R, all_q)
        router_joules = rc["joules_per_route"]
        print(f"Local router ({R.backend}, {rc['device']}): p50 {rc['lat_ms_p50']:.2f} мс, "
              f"{'%.4f Ж/route' % router_joules if router_joules is not None else rc['energy_source']}")

    routing = []
    for true_cat in MODELS:
        for q in QUERIES[true_cat][:args.queries]:
            cat, conf, usd, rsec = route_fn(q)
            routing.append(dict(true_cat=true_cat, routed=cat, conf=conf, router_usd=usd, router_sec=rsec,
                                router_joules=router_joules, query=q))
            print(f"[{true_cat:>7}] -> {cat:<7} {conf:.2f}  {q}")
    json.dump(routing, open(f"routing_{args.router}.json", "w"), ensure_ascii=False, indent=1)
    acc = sum(r["true_cat"] == r["routed"] for r in routing) / len(routing)
    print(f"{args.router} нарийвчлал: {acc:.1%}, дундаж ${sum(r['router_usd'] for r in routing) / len(routing):.6f}/асуулга")
    if args.router == "local":
        del R, route_fn
        free()  # router-ийн encoder-ийг GPU-ээс чөлөөлж SLM-ийн idle-д нөлөөлөхгүй болгоно

    # 2) Router-ийн сонгосон SLM-ээр хариулна (загвар бүрийг нэг удаа ачаална)
    idle_w = idle_power(USED); print(f"Idle (GPU0): {idle_w:.1f} Вт")
    for cat in dict.fromkeys(r["routed"] for r in routing):
        repo = ALL_MODELS[cat]
        tok, m = load(repo, {"": 0}); warmup(tok, m)
        items = [(cat, r["query"], dict(true_cat=r["true_cat"], router_usd=r["router_usd"],
                                        router_sec=r["router_sec"], router_joules=r["router_joules"]))
                 for r in routing if r["routed"] == cat]
        bench_queries(tok, m, items, idle_w, repo)
        print("дууссан:", cat); free(m, tok)

# ============================================================================ seq (ангилал урьдчилан өгсөн)
elif args.mode == "seq":
    idle_w = idle_power(USED); print(f"Idle (GPU0): {idle_w:.1f} Вт")
    for cat, repo in MODELS.items():
        tok, m = load(repo, {"": 0}); warmup(tok, m)
        bench_queries(tok, m, [(cat, q, {}) for q in QUERIES[cat][:args.queries]], idle_w, repo)
        print("дууссан:", cat); free(m, tok)

# ============================================================================ resident
elif args.mode == "resident":
    loaded, used_gb = {}, [0.0] * N_GPU
    for repo in dict.fromkeys(MODELS.values()):
        g = min(range(N_GPU), key=lambda i: used_gb[i])  # хамгийн сул GPU руу
        loaded[repo] = load(repo, {"": g})
        used_gb[g] = torch.cuda.memory_allocated(g) / 1e9
        print(f"{repo} -> GPU{g} | " + ", ".join(f"GPU{i} {v:.1f} GB" for i, v in enumerate(used_gb)))
    idle_w = idle_power(USED); print(f"Бүх загвар ачаалагдсан үеийн idle ({N_GPU} GPU): {idle_w:.1f} Вт")
    for cat in MODELS:
        tok, m = loaded[MODELS[cat]]
        bench_queries(tok, m, [(cat, q, {}) for q in QUERIES[cat][:args.queries]], idle_w, MODELS[cat])
        print("дууссан:", cat)

# ============================================================================ baseline
else:
    tok, m = load(BASELINE, "auto")
    dmap = getattr(m, "hf_device_map", None) or {}
    off = sorted({str(v) for v in dmap.values()} & {"cpu", "disk"})
    print(f"GPU санах ой: {torch.cuda.memory_allocated() / 1e9:.1f} GB, байршил: {sorted({str(v) for v in dmap.values()}) or 'GPU'}")
    if off:
        print(f"АНХААР: загварын зарим хэсэг {off} руу offload хийгдсэн - эрчим хүчний хэмжилт бодитоос бага гарна!")
    idle_w = idle_power(USED); print(f"Idle ({N_GPU} GPU): {idle_w:.1f} Вт")
    warmup(tok, m)
    allq = [q for c in QUERIES for q in QUERIES[c][:args.queries]][:20]
    bench_queries(tok, m, [("baseline", q, {}) for q in allq], idle_w, BASELINE)

# ============================================================================ хадгалах
name = "_".join(x for x in [args.mode, args.router if args.router != "none" else "", args.tag] if x)
out = f"results_{name}.json"
if os.path.exists(out):
    bak = f"{out}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    os.rename(out, bak)
    print(f"Хуучин {out} -> {bak}")
json.dump(results, open(out, "w"), ensure_ascii=False)
df = pd.DataFrame(results)
s = df.groupby("cat").agg(J_per_query=("joules", "mean"), J_sd=("joules", "std"), sec=("sec", "mean")).round(2)
s["mWh_per_query"] = (s.J_per_query / 3.6).round(3)
print(s)
s.to_csv(f"summary_{name}.csv")
print("Хадгалсан:", out)
