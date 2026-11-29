"""Kubernetes дээрх router-т асуулга илгээх демо (хамгаалалт дээр үзүүлэхэд).
  kubectl -n slm port-forward svc/router 8080:80     # өөр терминалд
  python 11_k8s_demo.py                              # ангилал бүрээс 1 асуулга
  python 11_k8s_demo.py "Python-оор fibonacci функц бич"
Гаралт: k8s_demo.json
"""
import importlib, json, sys, time, urllib.request

URL = "http://localhost:8080"
QUERIES = importlib.import_module("01_queries").QUERIES_EN  # чанарын туршилттай ижил англи асуулгууд


def post(path, payload):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def show_scale(title):
    try:
        with urllib.request.urlopen(URL + "/scale", timeout=10) as r:
            st = json.load(r)
        print(f"\n{title}: " + ", ".join(f"{k.replace('slm-', '')}={v.get('replicas', '?')}" for k, v in st.items()))
    except Exception as e:  # хуучин router (scale-гүй)
        print(f"{title}: /scale байхгүй ({e})")


def main():
    qs = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else [v[0] for v in QUERIES.values()]
    with urllib.request.urlopen(URL + "/healthz", timeout=10) as r:
        print("router:", json.load(r))
    show_scale("SLM pod-ууд (эхэнд)")
    out = []
    for q in qs:
        t0 = time.perf_counter()
        try:
            d = post("/v1/ask", {"query": q})
        except urllib.error.HTTPError as e:
            d = {"error": e.read().decode()[:200]}
        d.update(query=q, total_ms=round((time.perf_counter() - t0) * 1000))
        out.append(d)
        if "error" in d:
            print(f"\nАЛДАА {q}: {d['error']}")
            continue
        cold = f" | COLD START {d['cold_start_ms']/1000:.1f} с" if d.get("cold_start_ms") else ""
        print(f"\n[{d['category']} {d['confidence']:.2f} | router {d['router_ms']} мс | {d['model']} {d['slm_ms']/1000:.1f} с{cold}]")
        print(f"Q: {q}\nA: {d['answer'][:300]}")
    show_scale("SLM pod-ууд (төгсгөлд)")
    json.dump(out, open("k8s_demo.json", "w"), ensure_ascii=False, indent=1)
    print("\nХадгалсан: k8s_demo.json")


if __name__ == "__main__":
    main()
