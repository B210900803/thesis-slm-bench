"""Хариултын ЧАНАРЫН туршилт: асуулга бүрт бүтэн (байгалийн урттай) хариулт үүсгэж хадгална.
05_bench.py нь 100 токен хүчээр үүсгэж эрчим хүчийг шударга харьцуулдаг бол
энэ скрипт бодит хэрэглээ шиг хариултыг дуустал нь үүсгэж, хариулт + эрчим хүч + токеныг бичнэ.
Дараа нь 09_judge.py хариултуудыг үнэлнэ.

  python 08_quality.py --system slm --router oracle     # ангиллыг урьдчилан өгсөн 7 SLM
  python 08_quality.py --system slm --router local      # router.joblib-ээр чиглүүлсэн 7 SLM
  python 08_quality.py --system baseline                # Gemma 3 27B
  python 08_quality.py --system slm --queries 1 --max-tokens 64 --tag smoke   # богино шалгалт

Гаралт: answers_<system>[_<router>][_<tag>].json
"""
import argparse, gc, importlib, json, os, re, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

QUERIES = importlib.import_module("01_queries").QUERIES
_p = importlib.import_module("04_power")
PowerMeter, gpu_count, idle_power = _p.PowerMeter, _p.gpu_count, _p.idle_power

MODELS = {
    "general": "Qwen/Qwen3-4B",
    "code": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "math": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "tools": "Qwen/Qwen3-1.7B",
    "docs": "microsoft/Phi-4-mini-instruct",
    "struct": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "write": "google/gemma-3-4b-it",
}
BASELINE = "google/gemma-3-27b-it"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--system", choices=["slm", "baseline"], required=True)
ap.add_argument("--router", choices=["oracle", "local"], default="oracle", help="slm-д: oracle=жинхэнэ ангилал, local=router.joblib")
ap.add_argument("--router-path", default="router.joblib")
ap.add_argument("--queries", type=int, default=3, help="ангилал тутмын асуулгын тоо")
ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--tag", default="")
args = ap.parse_args()

N_GPU = gpu_count()
if N_GPU == 0:
    raise SystemExit("NVIDIA GPU олдсонгүй.")
USED = [0] if args.system == "slm" else list(range(N_GPU))
q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)


def load(repo, device_map):
    tok = AutoTokenizer.from_pretrained(repo)
    kw = dict(quantization_config=q4, device_map=device_map)
    if device_map == "auto":
        kw["max_memory"] = {i: f"{int(torch.cuda.get_device_properties(i).total_memory / 2**30 * 0.9)}GiB" for i in range(N_GPU)}
    return tok, AutoModelForCausalLM.from_pretrained(repo, **kw)


def prompt_ids(tok, query, device):
    """Загвар бүрийн өөрийн chat template-ээр. Qwen3-ийн 'thinking'-ийг унтраана (бусад загвар үл тоомсорлоно)."""
    msgs = [{"role": "user", "content": query}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        x = tok(text, return_tensors="pt", add_special_tokens=False)
    except Exception:
        x = tok(query, return_tensors="pt")
    return x.to(device)


def final_answer(text):
    """<think>...</think> хэсгийг хасаж зөвхөн эцсийн хариуг үлдээнэ (DeepSeek-R1-Distill)."""
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return re.sub(r"<think>.*", "", text, flags=re.S).strip() or text.strip()


def generate(tok, m, query):
    x = prompt_ids(tok, query, m.device)
    n_in = x["input_ids"].shape[1]
    for i in USED:
        torch.cuda.synchronize(i)
    with PowerMeter(USED) as pm:
        out = m.generate(**x, max_new_tokens=args.max_tokens, do_sample=False)
        for i in USED:
            torch.cuda.synchronize(i)
    new = out[0][n_in:]
    text = tok.decode(new, skip_special_tokens=True)
    return text, int(len(new)), pm.sec, pm.j


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- асуулга + чиглүүлэлт
items = [(c, q) for c in MODELS for q in QUERIES[c][:args.queries]]
if args.system == "slm":
    if args.router == "local":
        R = importlib.import_module("03_router").LocalRouter.load(args.router_path)
        routed = {q: R.route(q)[0] for _, q in items}
        del R
        free()
    else:
        routed = {q: c for c, q in items}
    plan = {}
    for c, q in items:
        plan.setdefault(routed[q], []).append((c, q))
else:
    plan = {"baseline": items}

# ---------------------------------------------------------------- үүсгэх
rows = []
idle_w = None
for group, its in plan.items():
    repo = BASELINE if group == "baseline" else MODELS[group]
    tok, m = load(repo, "auto" if group == "baseline" else {"": 0})
    if idle_w is None:
        idle_w = idle_power(USED); print(f"Idle: {idle_w:.1f} Вт")
    m.generate(**tok("warmup", return_tensors="pt").to(m.device), max_new_tokens=8)
    for true_cat, q in its:
        text, n_new, sec, j = generate(tok, m, q)
        jn = max(j - idle_w * sec, 0.0)
        rows.append(dict(system=args.system if args.system == "baseline" else f"slm_{args.router}",
                         true_cat=true_cat, routed=group, repo=repo, query=q,
                         answer=text, final=final_answer(text), new_tokens=n_new,
                         truncated=n_new >= args.max_tokens, sec=sec, joules=jn, joules_gross=j, idle_w=idle_w,
                         j_per_token=jn / max(n_new, 1)))
        print(f"[{true_cat:>7}->{group:<8}] {n_new:>4} ток {sec:5.1f} с {jn:7.1f} Ж  {q[:50]}")
    print("дууссан:", group); free(m, tok)

name = "_".join(x for x in ["answers", args.system, args.router if args.system == "slm" else "", args.tag] if x)
out = f"{name}.json"
if os.path.exists(out):
    os.rename(out, f"{out}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)
n = len(rows)
print(f"\nДундаж: {sum(r['joules'] for r in rows)/n:.1f} Ж/асуулга, {sum(r['new_tokens'] for r in rows)/n:.0f} токен, "
      f"{sum(r['sec'] for r in rows)/n:.1f} с, таслагдсан {sum(r['truncated'] for r in rows)}/{n}")
print("Хадгалсан:", out)
