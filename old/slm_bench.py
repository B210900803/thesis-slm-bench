"""7 SLM эрчим хүчний туршилт (WSL / Linux, 2x RTX A4000).
Ажиллуулах:
  python slm_bench.py --mode seq        # SLM-үүдийг ээлжлэн, зөвхөн GPU 0 дээр
  python slm_bench.py --mode resident   # бүх SLM нэг дор ачаалагдсан, 2 GPU
  python slm_bench.py --mode baseline   # 27B суурь загвар, 2 GPU
"""
import argparse, gc, json, threading, time
import pandas as pd, pynvml, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["seq", "resident", "baseline"], required=True)
ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--tokens", type=int, default=100)
ap.add_argument("--only", default="", help="зөвхөн эдгээр ангилал, жишээ: math,tools")
ap.add_argument("--queries", type=int, default=5, help="ангилал тутмын асуулгын тоо")
ap.add_argument("--router", choices=["none", "jev"], default="none", help="jev: асуулгыг Jev-ээр чиглүүлнэ (seq горимд)")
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
    MODELS = {k: v for k, v in MODELS.items() if k in args.only.split(',')}
BASELINE = "google/gemma-3-27b-it"
QUERIES = {
    "general": ["Монгол улсын нийслэл хаана вэ?", "Фотосинтез гэж юу вэ?", "Яагаад тэнгэр цэнхэр харагддаг вэ?", "Who wrote War and Peace?", "Хөрөнгө оруулалт гэж юу вэ?"],
    "code": ["Python-оор fibonacci функц бич", "Write a SQL query to find duplicate emails", "JavaScript-ээр массив эрэмбэлэх функц бич", "Fix this Python bug: for i in range(5) print(i)", "Write a Java class for a stack"],
    "math": ["2x + 5 = 17 тэгшитгэлийг бод", "Find the derivative of x^3 + 2x", "Хэрвээ 3 алим 12 төгрөг бол 7 алим хэд вэ?", "Prove that the sum of two even numbers is even", "Solve x^2 - 5x + 6 = 0"],
    "tools": ["Улаанбаатарын цаг агаарыг авах API дуудлага бич", "Create a calendar event tomorrow at 9am via tool call", "Send an email to Bat with subject Hello using a function call", "Search flights from UB to Seoul with a tool", "Convert 100 USD to MNT using the exchange tool"],
    "docs": ["Энэ гэрээний гол нөхцлүүдийг товчло: ...", "Summarize the key points of a quarterly financial report", "Албан тоотын загвар бич", "Extract action items from meeting notes", "Тайлангийн хураангуй бич"],
    "struct": ["Output a JSON with fields name, age, city for a person", "Return YAML config for a web server", "Тэмдэгт мөрийг JSON schema-д тохируулж гарга", "Give a CSV of 3 products with price", "Output a valid JSON array of 5 colors"],
    "write": ["Өөрийн танилцуулга эссэ бич", "Write a short story about a robot", "Хамтрагч компанид талархлын захидал бич", "Write a product description for a smart watch", "Шүлэг бичиж өг"],
}

pynvml.nvmlInit()
HANDLES = {i: pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())}
USED = [0] if args.mode == "seq" else sorted(HANDLES)  # чадал хэмжих GPU-үүд


class PowerMeter:
    """Ашиглаж буй бүх GPU-ийн чадлыг 0.1 с тутам уншиж Жоуль болгоно."""
    def __enter__(self):
        self.j, self.run, self.last = 0.0, True, time.time()
        def loop():
            while self.run:
                time.sleep(0.1)
                now = time.time()
                w = sum(pynvml.nvmlDeviceGetPowerUsage(HANDLES[i]) / 1000 for i in USED)
                self.j += w * (now - self.last)
                self.last = now
        self.t = threading.Thread(target=loop)
        self.t.start()
        return self
    def __exit__(self, *a):
        self.run = False
        self.t.join()


q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16))

def load(repo, device_map):
    tok = AutoTokenizer.from_pretrained(repo)
    kw = dict(quantization_config=q4, device_map=device_map)
    if device_map == "auto":
        kw["max_memory"] = {i: f"{int(torch.cuda.get_device_properties(i).total_memory/2**30*0.9)}GiB" for i in range(torch.cuda.device_count())}
    return tok, AutoModelForCausalLM.from_pretrained(repo, **kw)

def run_one(tok, m, q):
    x = tok(q, return_tensors="pt").to(m.device)
    for i in USED: torch.cuda.synchronize(i)
    t0 = time.time()
    with PowerMeter() as pm:
        m.generate(**x, max_new_tokens=args.tokens, min_new_tokens=args.tokens, do_sample=False)
        for i in USED: torch.cuda.synchronize(i)
    return time.time() - t0, pm.j

def idle_power(sec=30):
    with PowerMeter() as p:
        time.sleep(sec)
    return p.j / sec

def free(*objs):
    for o in objs: del o
    gc.collect(); torch.cuda.empty_cache()

results = []
def record(cat, repo, dt, j, idle_w, **extra):
    results.append(dict(cat=cat, repo=repo, sec=dt, joules=max(j - idle_w * dt, 0), tokens=args.tokens, **extra))

if args.mode == "seq" and args.router == "jev":
    from jev_router import route
    # 1) Бүх асуулгыг эхлээд Jev-ээр чиглүүлнэ (API-ийн хүлээлт GPU хэмжилтэд орохгүй)
    routing = []
    for true_cat in MODELS:
        for q in QUERIES[true_cat][:args.queries]:
            cat, conf, usd, rsec = route(q)
            routing.append(dict(true_cat=true_cat, routed=cat, conf=conf, router_usd=usd, router_sec=rsec, query=q))
            print(f"[{true_cat:>7}] -> {cat:<7} {conf:.2f}  {q}")
    json.dump(routing, open("routing_jev.json", "w"), ensure_ascii=False, indent=1)
    acc = sum(r["true_cat"] == r["routed"] for r in routing) / len(routing)
    print(f"Jev нарийвчлал: {acc:.1%}, дундаж ${sum(r['router_usd'] for r in routing)/len(routing):.6f}/асуулга")
    # 2) Jev-ийн сонгосон SLM-ээр хариулна (загвар бүрийг нэг удаа ачаална)
    idle_w = idle_power(); print(f"Idle (GPU0): {idle_w:.1f} Вт")
    for cat in dict.fromkeys(r["routed"] for r in routing):
        repo = ALL_MODELS[cat]
        tok, m = load(repo, {"": 0})
        m.generate(**tok("warmup", return_tensors="pt").to("cuda:0"), max_new_tokens=8)
        for r in [r for r in routing if r["routed"] == cat]:
            for _ in range(args.repeats):
                dt, j = run_one(tok, m, r["query"])
                record(cat, repo, dt, j, idle_w, true_cat=r["true_cat"], router_usd=r["router_usd"], router_sec=r["router_sec"])
        print("дууссан:", cat); free(m, tok)

elif args.mode == "seq":
    idle_w = idle_power(); print(f"Idle (GPU0): {idle_w:.1f} Вт")
    for cat, repo in MODELS.items():
        tok, m = load(repo, {"": 0})
        m.generate(**tok("warmup", return_tensors="pt").to("cuda:0"), max_new_tokens=8)
        for q in QUERIES[cat][:args.queries]:
            for _ in range(args.repeats):
                dt, j = run_one(tok, m, q); record(cat, repo, dt, j, idle_w)
        print("дууссан:", cat); free(m, tok)

elif args.mode == "resident":
    loaded, used_gb = {}, [0.0, 0.0]
    for repo in dict.fromkeys(MODELS.values()):
        g = 0 if used_gb[0] <= used_gb[1] else 1        # дүүрээгүй GPU руу
        loaded[repo] = load(repo, {"": g})
        used_gb[g] = torch.cuda.memory_allocated(g) / 1e9
        print(f"{repo} -> GPU{g} | GPU0 {used_gb[0]:.1f} GB, GPU1 {used_gb[1]:.1f} GB")
    idle_w = idle_power(); print(f"Бүх загвар ачаалагдсан үеийн idle (2 GPU): {idle_w:.1f} Вт")
    for cat in MODELS:
        tok, m = loaded[MODELS[cat]]
        for q in QUERIES[cat][:args.queries]:
            for _ in range(args.repeats):
                dt, j = run_one(tok, m, q); record(cat, MODELS[cat], dt, j, idle_w)
        print("дууссан:", cat)

else:  # baseline: 27B, 2 GPU-д хуваагдана
    tok, m = load(BASELINE, "auto")
    print("Хуваалт:", getattr(m, "hf_device_map", "?"))
    idle_w = idle_power(); print(f"Idle (2 GPU): {idle_w:.1f} Вт")
    m.generate(**tok("warmup", return_tensors="pt").to(m.device), max_new_tokens=8)
    allq = [q for c in QUERIES for q in QUERIES[c][:args.queries]][:20]
    for q in allq:
        for _ in range(args.repeats):
            dt, j = run_one(tok, m, q); record("baseline", BASELINE, dt, j, idle_w)

out = f"results_{args.mode}{'_jev' if args.router == 'jev' else ''}.json"
json.dump(results, open(out, "w"), ensure_ascii=False)
df = pd.DataFrame(results)
s = df.groupby("cat").agg(J_per_query=("joules", "mean"), sec=("sec", "mean")).round(2)
s["mWh_per_query"] = (s.J_per_query / 3.6e3 * 1e3).round(3)
print(s); s.to_csv(out.replace("results_", "summary_").replace(".json", ".csv"))
print("Хадгалсан:", out)
