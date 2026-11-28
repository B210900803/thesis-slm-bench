"""Local router - өөрийн GPU/CPU дээр ажилладаг, API төлбөргүй асуулга чиглүүлэгч.

Архитектур:
  асуулга -> encoder (embedding) -> Logistic Regression -> 7 ангиллын магадлал -> SLM
Backend-ууд:
  tfidf  : тэмдэгтийн n-gram TF-IDF (CPU, ~0.1 мс, GPU хэрэггүй)
  e5     : intfloat/multilingual-e5-small (118M, монгол хэл дэмжинэ, GPU/CPU)
  hybrid : e5 + tfidf хослол (утга + түлхүүр үг)
Итгэл threshold-оос бага бол DEFAULT_CAT (ерөнхий SLM) руу - том загвар руу ХЭЗЭЭ Ч явуулахгүй.

Хэрэглээ:
  python 03_router.py compare                  # 3 backend-ийг сургаж харьцуулаад шилдгийг router.joblib болгоно
  python 03_router.py train --backend e5       # нэг backend сургах
  python 03_router.py eval --path router.joblib
  python 03_router.py route "Python-оор fibonacci функц бич"
Python-оос:
  LocalRouter = importlib.import_module("03_router").LocalRouter
  r = LocalRouter.load("router.joblib"); cat, conf, usd, sec = r.route("...")
"""
import argparse, importlib, json, os, time

import numpy as np

_q = importlib.import_module("01_queries")          # тоогоор эхэлсэн файлыг importlib-ээр
CATEGORIES, test_set = _q.CATEGORIES, _q.test_set
train_set = importlib.import_module("02_router_data").train_set

DEFAULT_CAT = "general"
E5_MODEL = "intfloat/multilingual-e5-small"
BACKENDS = ("tfidf", "e5", "hybrid")


# ----------------------------------------------------------------------------- encoders
class E5Encoder:
    """Mean-pooled, L2-normalized multilingual-e5 embedding."""

    def __init__(self, model_name=E5_MODEL, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()

    def encode(self, texts, batch_size=64):
        torch, out = self.torch, []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = ["query: " + t for t in texts[i:i + batch_size]]  # e5-ийн шаардлагатай prefix
                x = self.tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
                h = self.model(**x).last_hidden_state
                m = x["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = (h * m).sum(1) / m.sum(1).clamp(min=1)
                out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        return np.vstack(out)


def _new_tfidf():
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, lowercase=True)


# ----------------------------------------------------------------------------- router
class LocalRouter:
    def __init__(self, backend="e5", C=10.0, threshold=0.0, model_name=E5_MODEL, dense_weight=2.0, e5=None):
        if backend not in BACKENDS:
            raise ValueError(f"backend нь {BACKENDS}-ийн нэг байх ёстой")
        self.backend, self.C, self.threshold = backend, C, threshold
        self.model_name, self.dense_weight = model_name, dense_weight
        self.tfidf = _new_tfidf() if backend in ("tfidf", "hybrid") else None
        self.e5 = (e5 or E5Encoder(model_name)) if backend in ("e5", "hybrid") else None
        self.clf = None

    @property
    def device(self):
        return self.e5.device if self.e5 else "cpu"

    def _features(self, texts):
        if self.backend == "tfidf":
            return self.tfidf.transform(texts)
        if self.backend == "e5":
            return self.e5.encode(texts)
        from scipy.sparse import csr_matrix, hstack
        return hstack([csr_matrix(self.e5.encode(texts) * self.dense_weight), self.tfidf.transform(texts)]).tocsr()

    def fit(self, texts, labels):
        from sklearn.linear_model import LogisticRegression
        if self.tfidf is not None:
            self.tfidf.fit(texts)
        self.clf = LogisticRegression(C=self.C, max_iter=5000, class_weight="balanced")
        self.clf.fit(self._features(texts), labels)
        return self

    def predict(self, texts):
        """[(ангилал, итгэл), ...]"""
        P = self.clf.predict_proba(self._features(list(texts)))
        out = []
        for p in P:
            i = int(p.argmax())
            cat, conf = str(self.clf.classes_[i]), float(p[i])
            out.append((cat if conf >= self.threshold else DEFAULT_CAT, conf))
        return out

    def route(self, query):
        """07_jev_router.route-тэй ижил гаралт: (ангилал, итгэл, үнэ_USD=0, хугацаа_сек)"""
        t0 = time.perf_counter()
        (cat, conf), = self.predict([query])
        return cat, conf, 0.0, time.perf_counter() - t0

    # -- хадгалах / ачаалах (e5-ийн жинг хадгалахгүй, HF кэшээс дахин ачаална)
    def save(self, path):
        import joblib
        joblib.dump(dict(backend=self.backend, C=self.C, threshold=self.threshold, model_name=self.model_name,
                         dense_weight=self.dense_weight, tfidf=self.tfidf, clf=self.clf), path)

    @classmethod
    def load(cls, path, threshold=None):
        import joblib
        s = joblib.load(path)
        r = cls.__new__(cls)
        r.backend, r.C, r.model_name, r.dense_weight = s["backend"], s["C"], s["model_name"], s["dense_weight"]
        r.threshold = s["threshold"] if threshold is None else threshold
        r.tfidf, r.clf = s["tfidf"], s["clf"]
        r.e5 = E5Encoder(r.model_name) if r.backend in ("e5", "hybrid") else None
        return r


# ----------------------------------------------------------------------------- drop-in function (07_jev_router.route-тэй адил)
_ROUTER = None


def route(query, path=None):
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = LocalRouter.load(path or os.environ.get("LOCAL_ROUTER_PATH", "router.joblib"))
    return _ROUTER.route(query)


# ----------------------------------------------------------------------------- measurement
def check_leakage(train, test):
    norm = lambda s: " ".join(s.lower().split())
    seen = {norm(q) for q, _ in train}
    leaked = [q for q, _ in test if norm(q) in seen]
    if leaked:
        raise SystemExit(f"АЛДАА: тестийн асуулга сургалтын өгөгдөлд байна: {leaked}")


def cross_validate(backend, texts, labels, folds=5, e5=None, **kw):
    from sklearn.model_selection import StratifiedKFold
    texts, labels = np.array(texts, dtype=object), np.array(labels)
    accs = []
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=42).split(texts, labels):
        r = LocalRouter(backend, e5=e5, **kw).fit(list(texts[tr]), list(labels[tr]))
        pred = [c for c, _ in r.predict(list(texts[te]))]
        accs.append(float(np.mean(np.array(pred) == labels[te])))
    return float(np.mean(accs)), float(np.std(accs))


def measure_route_cost(router, queries, seconds=10.0, idle_sec=5.0):
    """Нэг асуулгыг (batch=1, бодит хэрэглээ шиг) чиглүүлэх хугацаа ба эрчим хүч.
    Эрчим хүчийг олон удаа давтаж дундажлана, учир нь нэг route нь NVML-ийн 0.1 с алхмаас богино."""
    for q in queries[:5]:
        router.route(q)  # warmup
    lat = sorted(router.route(q)[3] * 1000 for q in queries)
    res = dict(lat_ms_p50=float(np.percentile(lat, 50)), lat_ms_p95=float(np.percentile(lat, 95)),
               device=router.device, joules_per_route=None, energy_source=None)

    def loop():
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            for q in queries:
                router.route(q)
                n += 1
        return n

    if router.device == "cuda":
        _p = importlib.import_module("04_power"); PowerMeter, idle_power = _p.PowerMeter, _p.idle_power
        idle_w = idle_power([0], idle_sec)
        with PowerMeter([0]) as pm:
            n = loop()
        res.update(joules_per_route=max(pm.j - idle_w * pm.sec, 0.0) / n, energy_source="GPU NVML", idle_w=idle_w)
    else:
        RaplMeter = importlib.import_module("04_power").RaplMeter
        rm = RaplMeter()
        if rm.available:
            with RaplMeter() as m0:
                time.sleep(idle_sec)
            with RaplMeter() as m:
                n = loop()
            res.update(joules_per_route=max(m.j - m0.j / m0.sec * m.sec, 0.0) / n, energy_source="CPU RAPL")
        else:
            res["energy_source"] = "хэмжих боломжгүй (CPU, RAPL байхгүй)"
    return res


def jev_on(test):
    """Jev-ийг тухайн тестийн асуулга бүр дээр дуудаж (API төлбөртэй, ~$0.00002/асуулга) харьцуулах."""
    jroute = importlib.import_module("07_jev_router").route
    rows = []
    for q, c in test:
        cat, conf, usd, sec = jroute(q)
        rows.append(dict(query=q, true_cat=c, routed=cat, conf=conf, router_usd=usd, router_sec=sec))
    return rows


def evaluate(router, measure=True, test_path=None, with_jev=False):
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    test = test_set(path=test_path)
    if not test:
        raise SystemExit(f"Тестийн өгөгдөл хоосон: {test_path}")
    texts, gold = [q for q, _ in test], [c for _, c in test]
    pred = router.predict(texts)
    pcat = [c for c, _ in pred]
    rep = dict(
        backend=router.backend,
        test_source=test_path or "01_queries.QUERIES",
        n_test=len(test),
        accuracy=float(np.mean(np.array(pcat) == np.array(gold))),
        macro_f1=float(f1_score(gold, pcat, average="macro")),
        misroutes=[dict(query=q, gold=g, pred=p, conf=round(c, 3)) for q, g, (p, c) in zip(texts, gold, pred) if p != g],
        confusion=confusion_matrix(gold, pcat, labels=CATEGORIES).tolist(),
        report=classification_report(gold, pcat, labels=CATEGORIES, zero_division=0, output_dict=True),
    )
    # Jev-тэй ЯГ ИЖИЛ асуулгууд дээр харьцуулах: --with-jev бол яг энэ тест дээр шинээр дуудна,
    # үгүй бол өмнөх routing_jev.json-ийг ашиглана (байвал)
    jr = None
    if with_jev:
        jr = jev_on(test)
        json.dump(jr, open(f"routing_jev_{'external' if test_path else 'internal'}.json", "w"), ensure_ascii=False, indent=1)
    elif os.path.exists("routing_jev.json") and not test_path:
        jr = json.load(open("routing_jev.json"))
    if jr:
        mine = router.predict([r["query"] for r in jr])
        rep["vs_jev"] = dict(
            n=len(jr),
            jev_accuracy=float(np.mean([r["routed"] == r["true_cat"] for r in jr])),
            local_accuracy=float(np.mean([m[0] == r["true_cat"] for m, r in zip(mine, jr)])),
            jev_usd_per_query=float(np.mean([r["router_usd"] for r in jr])),
            jev_sec_p50=float(np.median([r["router_sec"] for r in jr])),
        )
    if measure:
        rep["cost"] = measure_route_cost(router, texts)
    return rep


def print_report(rep):
    print(f"\n=== backend: {rep['backend']}  (тест: {rep['test_source']}) ===")
    if "cv_mean" in rep:
        print(f"CV (сургалт, 5-fold): {rep['cv_mean']:.1%} ± {rep['cv_std']:.1%}")
    print(f"Тест: нарийвчлал {rep['accuracy']:.1%}, macro-F1 {rep['macro_f1']:.3f}  (n={rep['n_test']})")
    print("Confusion (мөр=жинхэнэ, багана=таамаг):", " ".join(f"{c[:6]:>6}" for c in CATEGORIES))
    for c, row in zip(CATEGORIES, rep["confusion"]):
        print(f"  {c:>7} " + " ".join(f"{v:>6}" for v in row))
    for m in rep["misroutes"]:
        print(f"  БУРУУ: [{m['gold']}] -> {m['pred']} ({m['conf']:.2f})  {m['query']}")
    if "vs_jev" in rep:
        v = rep["vs_jev"]
        print(f"Jev-тэй ижил {v['n']} асуулга дээр: Jev {v['jev_accuracy']:.1%} vs Local {v['local_accuracy']:.1%}")
    if "cost" in rep:
        c = rep["cost"]
        e = f"{c['joules_per_route']:.4f} Ж/route" if c["joules_per_route"] is not None else c["energy_source"]
        print(f"Хугацаа: p50 {c['lat_ms_p50']:.2f} мс, p95 {c['lat_ms_p95']:.2f} мс ({c['device']}), эрчим хүч: {e}, API төлбөр: $0")


# ----------------------------------------------------------------------------- CLI
def _train(backend, args, e5=None):
    if e5 is None and backend in ("e5", "hybrid"):
        e5 = E5Encoder()  # загварыг НЭГ удаа ачаалж CV-ийн бүх fold-д хуваалцана
    train = train_set()
    check_leakage(train, test_set())
    if args.test:
        check_leakage(train, test_set(path=args.test))
    texts, labels = [q for q, _ in train], [c for _, c in train]
    kw = dict(C=args.C, threshold=args.threshold)
    cv_m, cv_s = cross_validate(backend, texts, labels, e5=e5, **kw)
    router = LocalRouter(backend, e5=e5, **kw).fit(texts, labels)
    rep = evaluate(router, measure=not args.no_measure, test_path=args.test, with_jev=args.with_jev)
    rep.update(cv_mean=cv_m, cv_std=cv_s, n_train=len(train))
    return router, rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--C", type=float, default=10.0)
        p.add_argument("--threshold", type=float, default=0.0, help="үүнээс бага итгэлтэй бол general SLM руу")
        p.add_argument("--no-measure", action="store_true", help="хугацаа/эрчим хүч хэмжихгүй")
        p.add_argument("--out", default="router.joblib")
        p.add_argument("--test", default=None, help="гадны тест CSV (жишээ: external_test.csv)")
        p.add_argument("--with-jev", action="store_true", help="Jev-ийг яг энэ тест дээр дуудаж харьцуулах (API төлбөртэй)")
        if name == "train":
            p.add_argument("--backend", choices=BACKENDS, default="e5")
        else:
            p.add_argument("--backends", default=",".join(BACKENDS))
    p = sub.add_parser("eval"); p.add_argument("--path", default="router.joblib")
    p.add_argument("--test", default=None); p.add_argument("--with-jev", action="store_true")
    p = sub.add_parser("route"); p.add_argument("text", nargs="+"); p.add_argument("--path", default="router.joblib")
    args = ap.parse_args()

    if args.cmd == "train":
        router, rep = _train(args.backend, args)
        print_report(rep)
        router.save(args.out)
        json.dump(rep, open(f"router_eval_{args.backend}.json", "w"), ensure_ascii=False, indent=1)
        print(f"Хадгалсан: {args.out}, router_eval_{args.backend}.json")

    elif args.cmd == "compare":
        backends = [b.strip() for b in args.backends.split(",") if b.strip()]
        e5 = E5Encoder() if any(b in ("e5", "hybrid") for b in backends) else None  # загварыг нэг л удаа ачаална
        results = {}
        for b in backends:
            router, rep = _train(b, args, e5=e5)
            print_report(rep)
            router.save(f"router_{b}.joblib")
            json.dump(rep, open(f"router_eval_{b}.json", "w"), ensure_ascii=False, indent=1)
            results[b] = rep
        print("\n=== Харьцуулалт ===")
        print(f"{'backend':>8} {'CV':>7} {'тест':>7} {'F1':>6} {'p50 мс':>8} {'Ж/route':>10}")
        for b, r in results.items():
            c = r.get("cost", {})
            j = c.get("joules_per_route")
            print(f"{b:>8} {r['cv_mean']:>7.1%} {r['accuracy']:>7.1%} {r['macro_f1']:>6.3f} "
                  f"{c.get('lat_ms_p50', float('nan')):>8.2f} {('%.4f' % j) if j is not None else '-':>10}")
        jev = next((r["vs_jev"] for r in results.values() if "vs_jev" in r), None)
        if jev:
            print(f"{'Jev':>8} {'-':>7} {jev['jev_accuracy']:>7.1%} {'-':>6} {jev['jev_sec_p50']*1000:>8.0f} "
                  f"{'API $%.6f' % jev['jev_usd_per_query']:>10}  (зөвхөн {jev['n']} асуулга)")
        # Шилдэг: тестийн нарийвчлал -> CV -> хурд
        best = max(results, key=lambda b: (results[b]["accuracy"], results[b]["cv_mean"],
                                           -results[b].get("cost", {}).get("lat_ms_p50", 0)))
        import shutil
        shutil.copy(f"router_{best}.joblib", args.out)
        print(f"\nШилдэг backend: {best} -> {args.out}")

    elif args.cmd == "eval":
        rep = evaluate(LocalRouter.load(args.path), test_path=args.test, with_jev=args.with_jev)
        tag = "external" if args.test else "internal"
        json.dump(rep, open(f"router_eval_{tag}.json", "w"), ensure_ascii=False, indent=1)
        print_report(rep)

    elif args.cmd == "route":
        r = LocalRouter.load(args.path)
        q = " ".join(args.text)
        cat, conf, _, sec = r.route(q)
        print(f"{q!r} -> {cat} (итгэл {conf:.2f}, {sec*1000:.2f} мс, $0)")


if __name__ == "__main__":
    main()
