"""Туршилтын бодит үр дүнг вэб интерфэйсэд зориулж нэгтгэнэ: -> ui/results.json
  python 12_ui_results.py
Repo-ийн үндсэн хавтаснаас ажиллуулна. Байгаа файлуудаа л уншина, байхгүйг алгасна:
  answers_*.json + judged.json   (08_quality, 09_judge)  бодит урттай хариултын чанар, эрчим хүч, хугацаа
  energy_systems.csv             (06_cost)               100 токены тестийн эрчим хүч, зардал
  router_eval_{tfidf,e5,hybrid,external}.json (03_router) router-уудын нарийвчлал, хурд, Jev-тэй харьцуулалт
  k8s_demo.json                  (11_k8s_demo)           Kubernetes cold start
UI нь results.json байхгүй бол дотроо суулгасан эцсийн тоог харуулна.
"""
import csv, glob, json, os, statistics, time

TARIFF, USD = 275.0, 3450.0  # 06_cost.py-ийн анхдагчтай ижил
CAT_ORDER = ["general", "code", "math", "tools", "docs", "struct", "write"]
out = {"generated": time.strftime("%Y-%m-%d %H:%M"), "sources": [], "metrics": [], "routers": [], "quality": []}


def metric(title, how, base, us, unit, digits, better="low", **kw):
    """pct-ийг бөөрөнхийлөхөөс өмнө тооцно (дипломын хүснэгттэй яг таарна)."""
    pct = (1 - us / base) * 100 if better == "low" else us / base * 100
    return dict(title=title, how=how, base=round(base, digits), us=round(us, digits), unit=unit, better=better,
                digits=digits, pct=round(pct, 1), **kw)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


# ---------------------------------------------------------------- чанар (бодит урттай хариулт)
rows = []
for f in sorted(glob.glob("answers_*.json")):
    if "_smoke" not in f:
        rows += json.load(open(f))
        out["sources"].append(f)
judged = json.load(open("judged.json")) if os.path.exists("judged.json") else {}
if judged:
    out["sources"].append("judged.json")

systems = {}
for r in rows:
    r["llm_score"] = judged.get(f"{r['system']}::{r['query']}", {}).get("llm_score")
    if r.get("joules_gross") is None:
        r["joules_gross"] = r["joules"] + (r.get("idle_w") or 0) * r["sec"]
    systems.setdefault(r["system"], []).append(r)

slm = next((s for s in ("slm_local", "slm_oracle") if s in systems), None)
if slm and "baseline" in systems:
    def agg(rs):
        tok = sum(r["new_tokens"] for r in rs)
        return dict(J=mean([r["joules_gross"] for r in rs]), Jtok=sum(r["joules_gross"] for r in rs) / tok,
                    sec=mean([r["sec"] for r in rs]), score=mean([r["llm_score"] for r in rs]), n=len(rs))
    b, s = agg(systems["baseline"]), agg(systems[slm])
    how = f"бодит урттай хариулт, {s['n']} асуулт"
    out["metrics"] += [
        metric("Цахилгаан, нэг асуулт", f"{how}, Жоуль", b["J"], s["J"], "Ж", 0),
        metric("Цахилгаан, нэг токен", "Жоуль / үүсгэсэн токен", b["Jtok"], s["Jtok"], "Ж", 2),
        metric("Хариултын хугацаа", "нэг асуулт, секунд", b["sec"], s["sec"], "с", 1),
    ]
    if b["score"] and s["score"]:
        out["metrics"].append(metric("Хариултын чанар", "LLM үнэлгээ, 1–5 оноо", b["score"], s["score"], "", 2, better="high", max=5))
        for c in CAT_ORDER:
            bc = mean([r["llm_score"] for r in systems["baseline"] if r["true_cat"] == c])
            sc = mean([r["llm_score"] for r in systems[slm] if r["true_cat"] == c])
            if bc is not None and sc is not None:
                out["quality"].append(dict(cat=c, base=round(bc, 2), us=round(sc, 2)))

# ---------------------------------------------------------------- 100 токены эрчим хүч, зардал
if os.path.exists("energy_systems.csv"):
    e = {r["run"]: r for r in csv.DictReader(open("energy_systems.csv", encoding="utf-8"))}
    us_run = next((k for k in ("seq_local", "seq") if k in e), None)
    if "baseline" in e and us_run:
        out["sources"].append("energy_systems.csv")
        f = lambda run, col: float(e[run][col])
        out["metrics"] += [
            metric("Цахилгаан, 100 токен", "хариултын урт тогтмол, мВт·ц", f("baseline", "mWh_gross"), f(us_run, "mWh_gross"), "мВт·ц", 1),
            metric("Ашиглалтын зардал", f"нэг асуулт, төгрөг ({TARIFF:.0f}₮/кВт·ц)", f("baseline", "MNT_per_query"),
                   f(us_run, "MNT_per_query"), "₮", 3),
        ]

# ---------------------------------------------------------------- router-ууд
NAMES = {"hybrid": "Өөрийн router (hybrid)", "e5": "Өөрийн router (e5)", "tfidf": "Өөрийн router (TF-IDF)"}
jev = None
for b in ("hybrid", "e5", "tfidf", "external"):
    f = f"router_eval_{b}.json"
    if not os.path.exists(f):
        continue
    rep = json.load(open(f))
    out["sources"].append(f)
    c = rep.get("cost", {})
    name = NAMES.get(b, f"Өөрийн router ({rep.get('backend')}, гадны тест)")
    out["routers"].append(dict(name=name, acc=round(100 * rep["accuracy"], 1), n=rep["n_test"],
                               ms=round(c["lat_ms_p50"], 1) if c.get("lat_ms_p50") is not None else None, cost="≈0 ₮"))
    jev = jev or rep.get("vs_jev")
if jev:
    out["routers"].append(dict(name="Jev (OpenRouter API)", acc=round(100 * jev["jev_accuracy"], 1), n=jev["n"],
                               ms=round(1000 * jev["jev_sec_p50"]), cost=f"{jev['jev_usd_per_query'] * USD:.3f} ₮"))

# ---------------------------------------------------------------- Kubernetes
if os.path.exists("k8s_demo.json"):
    cold = [d["cold_start_ms"] / 1000 for d in json.load(open("k8s_demo.json")) if d.get("cold_start_ms")]
    if cold:
        out["sources"].append("k8s_demo.json")
        out["k8s"] = dict(cold_mean_s=round(mean(cold), 1), cold_min_s=round(min(cold), 1), cold_max_s=round(max(cold), 1), n=len(cold))

os.makedirs("ui", exist_ok=True)
json.dump(out, open("ui/results.json", "w"), ensure_ascii=False, indent=1)
print("Уншсан:", ", ".join(out["sources"]) or "(юу ч олдсонгүй)")
for m in out["metrics"]:
    print(f"  {m['title']:<24} 27B {m['base']:>9}  7 SLM {m['us']:>9} {m['unit']:<6} ({m['pct']}%)")
for r in out["routers"]:
    print(f"  {r['name']:<34} {r['acc']:>5}%  n={r['n']:<3} {r['ms']} мс  {r['cost']}")
if "k8s" in out:
    print(f"  Kubernetes cold start: дундаж {out['k8s']['cold_mean_s']} с ({out['k8s']['n']} удаа)")
print("Хадгалсан: ui/results.json")
