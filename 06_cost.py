"""Ашиглалтын зардал тооцоо: results_*.json -> cost_summary.csv
Ажиллуулах: python 06_cost.py --tariff 275 --usd 3450
Томьёо:
  E [кВт·ц] = Ж x PUE / 3.6e6
  C [₮]     = E x тариф  +  Jev_USD x ханш      (Jev-ийн API төлбөр, байхгүй бол 0)
  E-д local router-ийн эрчим хүч (router_joules) нэмэгдэнэ.
run багана: seq = ангиллыг урьдчилан өгсөн, seq_jev = Jev, seq_local = өөрийн router, baseline = 27B
"""
import argparse, glob, json, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--tariff", type=float, default=275.0, help="₮/кВт·ц (ЭХЗХ-ны албан ёсны тарифаар солино)")
ap.add_argument("--pue", type=float, default=1.0, help="өгөгдлийн төвийн PUE (лабораторид 1.0)")
ap.add_argument("--usd", type=float, default=3450.0, help="1 USD = ? ₮ (Монголбанкны ханшаар солино)")
a = ap.parse_args()

rows = []
for f in sorted(glob.glob("results_*.json")):
    run = os.path.basename(f)[len("results_"):-len(".json")]
    if run.startswith("resident"):
        continue
    for r in json.load(open(f)):
        r["run"] = run
        rows.append(r)
df = pd.DataFrame(rows).drop_duplicates(subset=["run", "cat", "sec", "joules"])
for col in ("router_usd", "router_joules"):
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df else 0.0
# Local router-ийн эрчим хүч SLM-ийнхтэй нэмэгдэнэ; Jev-ийн эрчим хүч хэмжигдэхгүй тул зөвхөн USD-ээр орно
df["kwh"] = (df.joules + df.router_joules) * a.pue / 3.6e6

g = df.groupby(["run", "cat"]).agg(n=("joules", "size"), J=("joules", "mean"), J_sd=("joules", "std"),
                                   sec=("sec", "mean"), kwh=("kwh", "mean"), tokens=("tokens", "mean"),
                                   router_usd=("router_usd", "mean"))
g["mWh_per_query"] = g.kwh * 1e6
g["MNT_electricity"] = g.kwh * a.tariff
g["MNT_router"] = g.router_usd * a.usd
g["MNT_per_query"] = g.MNT_electricity + g.MNT_router
g["MNT_per_1M_queries"] = g.MNT_per_query * 1e6
g = g.drop(columns=["kwh", "tokens", "router_usd"]).round(4)

print(f"Тариф: {a.tariff} ₮/кВт·ц, PUE: {a.pue}, ханш: {a.usd} ₮/USD")
print(g.to_string())
print("\nСистем тус бүрийн дундаж (₮/асуулга):")
print(g.groupby("run")[["mWh_per_query", "MNT_electricity", "MNT_router", "MNT_per_query"]].mean().round(4).to_string())
g.to_csv("cost_summary.csv")
print("Хадгалсан: cost_summary.csv")
