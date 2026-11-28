"""Хариултын чанарын үнэлгээ (08_quality.py-ийн answers_*.json дээр).

Гурван арга (хамтад нь ашиглахыг зөвлөнө):
  1) Объектив шалгалт (API хэрэггүй):
       math   - 01_queries.MATH_REFERENCE-ийн зөв хариу байгаа эсэх
       struct - JSON / YAML / CSV зөв parse хийгдэх эсэх
       code   - Python код блок синтакс зөв эсэх
  2) LLM-as-judge (OpenRouter, 1-5 оноо, аль системийнх болохыг judge мэдэхгүй):
       python 09_judge.py models --search "claude"      # загварын нэр, үнэ
       python 09_judge.py llm --judge-model anthropic/...  # дээрх жагсаалтаас хуулсан нэр
  3) Гараар (blind): системийн нэргүй, холилдсон CSV гаргаж, өөрөө/найзаараа оноо тавиулна:
       python 09_judge.py export          -> manual_scoring.csv (+ manual_key.json)
       python 09_judge.py import manual_scoring.csv
Эцэст нь:
       python 09_judge.py summary         -> quality_summary.csv
"""
import argparse, ast, csv, glob, importlib, json, os, random, re, time, urllib.request

MATH_REFERENCE = importlib.import_module("01_queries").MATH_REFERENCE
JUDGED = "judged.json"


# ================================================================ өгөгдөл
def load_answers():
    rows = []
    for f in sorted(glob.glob("answers_*.json")):
        if "_smoke" in f:
            continue
        for r in json.load(open(f)):
            r["id"] = f"{r['system']}::{r['query']}"
            rows.append(r)
    if not rows:
        raise SystemExit("answers_*.json олдсонгүй. Эхлээд 08_quality.py-г ажиллуул.")
    return rows


def load_judged():
    return json.load(open(JUDGED)) if os.path.exists(JUDGED) else {}


def save_judged(d):
    json.dump(d, open(JUDGED, "w"), ensure_ascii=False, indent=1)


# ================================================================ 1) объектив шалгалт
def _norm_math(s):
    s = s.replace("²", "^2").replace("³", "^3").replace("**", "^").replace("·", "*")
    return re.sub(r"\s+", "", s.lower())


def _blocks(text, langs, untagged=True):
    """```lang ... ``` блокууд. untagged=True бол хэлгүй ``` блокийг ч авна.
    Хариулт таслагдаж сүүлийн блок хаагдаагүй бол түүнийг ч мөн авна."""
    alt = "|".join(re.escape(l) for l in langs if l)
    tag = f"(?:{alt})" + ("?" if untagged else "")
    found = re.findall(r"```%s[ \t]*\n(.*?)(?:```|\Z)" % tag, text, flags=re.S | re.I)
    return [b for b in found if b.strip()]


def check_struct(query, ans):
    q = query.lower()
    cands = _blocks(ans, ["json", "yaml", "yml", "csv", "toml", ""]) or [ans]
    if "json" in q:
        for c in cands:
            m = re.search(r"[\[{].*[\]}]", c, flags=re.S)
            if m:
                try:
                    json.loads(m.group(0)); return True, "json ok"
                except ValueError:
                    pass
        return False, "json parse алдаа"
    if "yaml" in q:
        import yaml
        for c in cands:
            try:
                if isinstance(yaml.safe_load(c), (dict, list)):
                    return True, "yaml ok"
            except yaml.YAMLError:
                pass
        return False, "yaml parse алдаа"
    if "csv" in q:
        for c in cands:
            lines = [l for l in c.strip().splitlines() if "," in l]
            if len(lines) >= 2 and len({len(next(csv.reader([l]))) for l in lines}) == 1:
                return True, "csv ok"
        return False, "csv бүтэц алдаа"
    return None, "формат тодорхойгүй"


def objective(r):
    """(True/False/None, тайлбар). None = шалгах боломжгүй.
    Хариулт max-tokens-д таслагдсан ба шалгалтад унасан бол алдааг загварт бус хязгаарт тооцож None буцаана
    (тайлбарт 'таслагдсан' гэж бичнэ, summary тусад нь тоолно)."""
    ok, why = _objective(r)
    if ok is False and r.get("truncated"):
        return None, f"таслагдсан ({why})"
    return ok, why


def _objective(r):
    ans, q, c = r["final"], r["query"], r["true_cat"]
    if c == "math" and q in MATH_REFERENCE:
        a = _norm_math(ans)

        def has(x):
            x = _norm_math(x)
            if re.fullmatch(r"-?\d+(\.\d+)?", x):  # тоо: "16" доторх "6"-г тоолохгүй
                return re.search(r"(?<![\d.])%s(?![\d.])" % re.escape(x), a) is not None
            return x in a

        miss = [x for x in MATH_REFERENCE[q] if not has(x)]
        return (not miss), ("зөв" if not miss else f"дутуу: {miss}")
    if c == "struct":
        return check_struct(q, ans)
    if c == "code":
        py = _blocks(ans, ["python", "py"], untagged=False) if "python" in q.lower() else []
        if py:
            try:
                for b in py:
                    ast.parse(b)
                return True, "python синтакс ok"
            except SyntaxError as e:
                return False, f"python синтакс алдаа: {e.msg}"
    return None, "-"


# ================================================================ 2) LLM-as-judge
RUBRIC = """You are a strict, impartial evaluator of AI assistant answers.
Score the ANSWER to the USER QUESTION from 1 to 5:
5 = fully correct, complete and helpful; 4 = correct with minor gaps; 3 = partly correct or noticeably incomplete;
2 = mostly wrong or unhelpful; 1 = wrong, off-topic, empty or harmful.
Rules: judge correctness first, then completeness and clarity. If the question is in Mongolian, an answer
not in Mongolian loses 1 point unless the user asked for another language. The answer may be cut off at a length
limit; judge what is there. Do not reward length. Ignore which model wrote it.
Reply with ONLY a JSON object: {"score": <1-5>, "reason": "<one short sentence>"}"""


def judge_one(model, query, answer, key):
    body = {"model": model, "temperature": 0, "max_tokens": 400,
            "messages": [{"role": "system", "content": RUBRIC},
                         {"role": "user", "content": f"USER QUESTION:\n{query}\n\nANSWER:\n{answer[:6000]}"}]}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 method="POST", headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    err = ""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                d = json.load(resp)
            txt = d["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", txt, flags=re.S)
            try:
                j = json.loads(m.group(0)) if m else {}
            except ValueError:
                j = {}
            if "score" not in j:  # JSON эвдэрсэн бол оноог нь шууд хайна
                ms = re.search(r'"?score"?\s*[:=]\s*([1-5])', txt)
                j = {"score": ms.group(1), "reason": txt[:200]} if ms else {}
            s = int(j.get("score", 0))
            if 1 <= s <= 5:
                return s, str(j.get("reason", ""))[:300]
            return None, f"parse алдаа: {txt[:100]}"
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code in (400, 401, 402, 404):
                raise SystemExit(f"OpenRouter алдаа {e.code}: {msg}\n--judge-model зөв эсэхийг openrouter.ai/models дээр шалга.")
            time.sleep(2 * (attempt + 1))
        except Exception as e:  # сүлжээ
            time.sleep(2 * (attempt + 1))
            err = str(e)
    return None, f"дахин оролдоод бүтсэнгүй: {err}"


def cmd_llm(a):
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENROUTER_API_KEY тохируулаагүй байна.")
    rows, judged = load_answers(), load_judged()
    random.Random(0).shuffle(rows)  # системүүд ээлжлэн холилдоно
    todo = [r for r in rows if a.redo or judged.get(r["id"], {}).get("llm_model") != a.judge_model
            or judged.get(r["id"], {}).get("llm_score") is None]  # өмнө уншиж чадаагүйг дахин
    print(f"{len(todo)} хариулт үнэлнэ (judge: {a.judge_model})")
    for i, r in enumerate(todo, 1):
        s, why = judge_one(a.judge_model, r["query"], r["final"], key)
        judged.setdefault(r["id"], {}).update(llm_score=s, llm_reason=why, llm_model=a.judge_model)
        print(f"{i:>3}/{len(todo)}  {s}  {r['true_cat']:>7}  {r['query'][:50]}")
        if i % 10 == 0:
            save_judged(judged)
    save_judged(judged)


def cmd_models(a):
    """OpenRouter-ийн загваруудыг үнэтэй нь жагсаана (API key хэрэггүй)."""
    with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=30) as r:
        data = json.load(r)["data"]
    words = [w.lower() for w in a.search.split()] if a.search else []
    rows = []
    for m in data:
        mid, name = m.get("id", ""), m.get("name", "")
        if words and not all(w in (mid + " " + name).lower() for w in words):
            continue
        p = m.get("pricing", {})
        try:
            pin, pout = float(p.get("prompt", 0)) * 1e6, float(p.get("completion", 0)) * 1e6
        except (TypeError, ValueError):
            continue
        if "text" not in str(m.get("architecture", {}).get("output_modalities", ["text"])):
            continue
        rows.append((pin, pout, mid, m.get("context_length")))
    rows.sort()
    # 42 хариулт x ~1500 оролт + 100 гаралт токен
    print(f"{'загвар (--judge-model)':<55} {'$/1M оролт':>11} {'$/1M гаралт':>12} {'~42 үнэлгээ':>12}")
    for pin, pout, mid, ctx in rows[: a.limit]:
        print(f"{mid:<55} {pin:>11.3f} {pout:>12.3f} {'$%.3f' % (42 * (1500 * pin + 100 * pout) / 1e6):>12}")
    print(f"\n{len(rows)} загвар олдсон. Gemma/Qwen-ээс өөр, хүчтэй загвар сонго.")


# ================================================================ 3) гараар (blind)
def cmd_export(a):
    rows = load_answers()
    random.Random(42).shuffle(rows)
    key = {}
    with open("manual_scoring.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "question", "answer", "score_1_to_5", "comment"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["query"], r["final"], "", ""])
            key[i] = r["id"]
    json.dump(key, open("manual_key.json", "w"), ensure_ascii=False, indent=1)
    print(f"manual_scoring.csv ({len(rows)} мөр) үүслээ. Аль системийнх болох нь manual_key.json-д (үнэлэгчид бүү үзүүл).")


def cmd_import(a):
    key, judged = json.load(open("manual_key.json")), load_judged()
    n = 0
    with open(a.csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s = (r.get("score_1_to_5") or "").strip()
            if s.isdigit() and 1 <= int(s) <= 5:
                judged.setdefault(key[str(r["item"])], {}).update(manual_score=int(s), manual_comment=r.get("comment", ""))
                n += 1
    save_judged(judged)
    print(f"{n} гар үнэлгээ импортлов.")


# ================================================================ дүгнэлт
def cmd_summary(a):
    import pandas as pd
    rows, judged = load_answers(), load_judged()
    for r in rows:
        ok, why = objective(r)
        r.update(obj_pass=ok, obj_note=why, **{k: v for k, v in judged.get(r["id"], {}).items()})
    df = pd.DataFrame(rows)
    if "joules_gross" not in df:
        df["joules_gross"] = df.joules + (df.idle_w * df.sec if "idle_w" in df else 0)
    for col in ("llm_score", "manual_score"):
        if col not in df:
            df[col] = None
    df["obj_pass_num"] = df.obj_pass.map({True: 1.0, False: 0.0})

    agg = df.groupby("system").agg(
        n=("query", "size"),
        llm_score=("llm_score", "mean"),
        manual_score=("manual_score", "mean"),
        objective_pass=("obj_pass_num", "mean"),
        objective_n=("obj_pass_num", "count"),
        joules=("joules", "mean"),
        joules_gross=("joules_gross", "mean"),
        tokens=("new_tokens", "mean"),
        sec=("sec", "mean"),
        truncated=("truncated", "mean"),
    )
    agg["truncated_fail"] = df.groupby("system").obj_note.apply(lambda s: s.str.startswith("таслагдсан").sum())
    agg["mWh_gross"] = agg.joules_gross / 3.6
    agg["mWh_net"] = agg.joules / 3.6
    agg["J_per_token_gross"] = df.groupby("system").joules_gross.sum() / df.groupby("system").new_tokens.sum()
    base = "baseline" if "baseline" in agg.index else None
    if base:
        for col in ("llm_score", "manual_score"):
            agg[f"{col}_vs_baseline_%"] = 100 * agg[col] / agg.loc[base, col]
        agg["energy_gross_vs_baseline_%"] = 100 * agg.joules_gross / agg.loc[base, "joules_gross"]
        agg["energy_net_vs_baseline_%"] = 100 * agg.joules / agg.loc[base, "joules"]
        agg["J_per_token_vs_baseline_%"] = 100 * agg.J_per_token_gross / agg.loc[base, "J_per_token_gross"]
    print("\n=== Систем тус бүр (эрчим хүчний үндсэн үзүүлэлт: gross) ===")
    print(agg.round(3).T.to_string())

    df["lang"] = df["query"].map(lambda q: "mn" if re.search("[\u0400-\u04FF]", q) else "en")
    by_lang = df.pivot_table(index="lang", columns="system", values="llm_score", aggfunc=["mean", "count"])
    if not by_lang.empty:
        print("\n=== LLM оноо хэлээр (mn = монгол асуулга) ===")
        print(by_lang.round(2).to_string())
    by_cat = df.pivot_table(index="true_cat", columns="system", values="llm_score", aggfunc="mean")
    if not by_cat.empty:
        print("\n=== LLM оноо ангиллаар ===")
        print(by_cat.round(2).to_string())
    trunc = df[df.obj_note.str.startswith("таслагдсан")]
    if len(trunc):
        print("\n=== Таслагдсанаас шалгах боломжгүй болсон (max-tokens хязгаар) ===")
        for _, r in trunc.iterrows():
            print(f"  [{r.system}] {r.true_cat}: {r.obj_note}  | {r.query[:60]}")
    fails = df[df.obj_pass == False]  # noqa: E712
    if len(fails):
        print("\n=== Объектив шалгалтад унасан ===")
        for _, r in fails.iterrows():
            print(f"  [{r.system}] {r.true_cat}: {r.obj_note}  | {r.query[:60]}")
    agg.to_csv("quality_summary.csv")
    df.drop(columns=["answer"]).to_csv("quality_details.csv", index=False)
    print("\nХадгалсан: quality_summary.csv, quality_details.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("llm"); p.add_argument("--judge-model", required=True); p.add_argument("--redo", action="store_true")
    p = sub.add_parser("models"); p.add_argument("--search", default=""); p.add_argument("--limit", type=int, default=40)
    sub.add_parser("export")
    p = sub.add_parser("import"); p.add_argument("csv")
    sub.add_parser("summary")
    a = ap.parse_args()
    {"llm": cmd_llm, "models": cmd_models, "export": cmd_export, "import": cmd_import, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
