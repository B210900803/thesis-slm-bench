"""Эрчим хүч ба ашиглалтын зардал: results_*.json -> cost_summary.csv
Ажиллуулах:
  python 06_cost.py --tariff 275 --usd 3450                 # анхдагч: gross (GPU-ийн нийт эрчим хүч)
  python 06_cost.py --energy net                            # idle хассан утгаар
  # idle_w хадгалаагүй хуучин файлуудад (05_bench-ийн хуучин хувилбар) idle-ийг гараар өгнө:
  python 06_cost.py --idle seq=19.7,seq_jev=17.2,seq_local=29.8,baseline=33.0

Эрчим хүчний хоёр тодорхойлолт:
  gross = хүсэлтийн хугацаанд GPU-ийн нийт зарцуулсан эрчим хүч (idle-ийн хэмжилтээс хамаарахгүй, илүү найдвартай)
  net   = gross - idle_W x хугацаа (зөвхөн тооцооллын нэмэлт; idle-ийн хэмжилт буруу бол алдаа өгнө)
Томьёо:
  E [кВт·ц] = (Ж_инференц + Ж_local_router) x PUE / 3.6e6
  C [₮]     = E x тариф + Jev_USD x ханш
"""
import argparse, glob, json, os

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tariff", type=float, default=275.0, help="₮/кВт·ц (ЭХЗХ-ны албан ёсны тарифаар солино)")
ap.add_argument("--pue", type=float, default=1.0, help="өгөгдлийн төвийн PUE (лабораторид 1.0)")
ap.add_argument("--usd", type=float, default=3450.0, help="1 USD = ? ₮ (Монголбанкны ханшаар солино)")
ap.add_argument("--energy", choices=["gross", "net"], default="gross")
ap.add_argument("--idle", default="", help="хуучин файлд: run=Вт,run=Вт (жишээ seq=19.7,baseline=33.0)")
a = ap.parse_args()
IDLE = {k.strip(): float(v) for k, v in (p.split("=") for p in a.idle.split(",") if "=" in p)}

rows = []
for f in sorted(glob.glob("results_*.json")):
    run = os.path.basename(f)[len("results_"):-len(".json")]
    if run.startswith("resident"):
        continue
    for r in json.load(open(f)):
        r["run"] = run
        rows.append(r)
df = pd.DataFrame(rows).drop_duplicates(subset=["run", "cat", "sec", "joules"])
for col in ("router_usd", "router_joules", "idle_w", "joules_gross"):
    df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else float("nan")
df[["router_usd", "router_joules"]] = df[["router_usd", "router_joules"]].fillna(0.0)

# idle_w: файлд байвал түүнийг, үгүй бол --idle-ээс
df["idle_w"] = df.idle_w.fillna(df.run.map(IDLE))
missing = sorted(df.loc[df.joules_gross.isna() & df.idle_w.isna(), "run"].unique())
if missing:
    raise SystemExit(f"Эдгээр run-д idle_w алга, --idle-ээр өг: {missing}  (05_bench-ийн 'Idle (...)' мөрөөс хар)")
df["joules_gross"] = df.joules_gross.fillna(df.joules + df.idle_w * df.sec)
df["J"] = df.joules_gross if a.energy == "gross" else df.joules
df["kwh"] = (df.J + df.router_joules) * a.pue / 3.6e6

g = df.groupby(["run", "cat"]).agg(n=("J", "size"), J=("J", "mean"), J_sd=("J", "std"), sec=("sec", "mean"),
                                   idle_w=("idle_w", "mean"), kwh=("kwh", "mean"), router_usd=("router_usd", "mean"))
g["mWh_per_query"] = g.kwh * 1e6
g["MNT_electricity"] = g.kwh * a.tariff
g["MNT_router"] = g.router_usd * a.usd
g["MNT_per_query"] = g.MNT_electricity + g.MNT_router
g["MNT_per_1M_queries"] = g.MNT_per_query * 1e6
g = g.drop(columns=["kwh", "router_usd"]).round(4)

print(f"Эрчим хүч: {a.energy.upper()} | тариф {a.tariff} ₮/кВт·ц | PUE {a.pue} | ханш {a.usd} ₮/USD")
print(g.to_string())

# Систем тус бүр: gross ба net хоёуланг харуулж, idle-ийн хэмжилтэд мэдрэг эсэхийг шууд харна
s = df.groupby(["run", "cat"]).agg(gross=("joules_gross", "mean"), net=("joules", "mean"), sec=("sec", "mean"),
                                   idle_w=("idle_w", "mean")).groupby("run").mean()
s["mWh_gross"], s["mWh_net"] = s.gross / 3.6, s.net / 3.6
s["MNT_per_query"] = g.groupby("run").MNT_per_query.mean()
if "baseline" in s.index:
    s["gross_vs_27B_%"] = 100 * (1 - s.gross / s.loc["baseline", "gross"])
    s["net_vs_27B_%"] = 100 * (1 - s.net / s.loc["baseline", "net"])
print("\nСистем тус бүрийн дундаж (хэмнэлт = 27B-тэй харьцуулахад хэдэн % бага):")
print(s.round(3).to_string())
if s.idle_w.max() - s.idle_w.min() > 5:
    print(f"\nАНХААР: run-уудын idle {s.idle_w.min():.1f}-{s.idle_w.max():.1f} Вт хооронд их зөрүүтэй. "
          "net утгыг болгоомжтой тайлбарла, gross-ийг үндсэн үзүүлэлт болго.")
g.to_csv("cost_summary.csv")
s.to_csv("energy_systems.csv")
print("Хадгалсан: cost_summary.csv, energy_systems.csv")
