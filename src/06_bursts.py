"""Burst / sequence mining (RQ3).

Consecutive shots from the same physical camera belong to one burst when
  time gap <= DT seconds  AND  cosine similarity of their SigLIP embeddings >= TAU.
Bursts are runs of such links; single shots are not bursts.

Outputs
  data/processed/bursts.csv                    one row per image: burst_id (-1 = single shot), burst_size
  results/tables/bursts_sensitivity.csv        number/size of bursts for a grid of DT and TAU
  results/tables/bursts_eval.csv               only if labels/sequences_manual.csv exists
  results/figures/bursts_gaps.png, bursts_timeline_fd6.png

Manual check (optional): labels/sequences_manual.csv with columns nasa_id, seq_id, listing images
you grouped by eye (seq_id = any name; images that belong to no sequence get their own seq_id).
The script then reports pairwise precision / recall of the detected bursts on those images.

Usage
  python src/06_bursts.py                          # defaults DT=10 s, TAU=0.85, timeline by siglip k10
  python src/06_bursts.py --dt 5 --tau 0.9 --cluster-model clip --run k10
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
LAB = ROOT / "labels"


def links(meta, X):
    """For each image (in camera/time order), gap and similarity to the previous shot of the same camera."""
    m = meta.sort_values(["camera_serial", "capture_utc", "nasa_id"]).copy()
    same_cam = m["camera_serial"].eq(m["camera_serial"].shift())
    m["gap_s"] = m["capture_utc"].diff().dt.total_seconds().where(same_cam)
    rows = m["row"].values
    sim = np.r_[np.nan, np.einsum("ij,ij->i", X[rows[1:]], X[rows[:-1]])]
    m["sim_prev"] = np.where(same_cam, sim, np.nan)
    return m


def assign(m, dt, tau):
    linked = (m["gap_s"] <= dt) & (m["sim_prev"] >= tau)
    run = (~linked).cumsum()                      # new run starts wherever a link is broken
    size = run.map(run.value_counts())
    burst = np.where(size >= 2, run, -1)
    ids = pd.Series(burst, index=m.index)
    codes = {b: i for i, b in enumerate(sorted(set(burst) - {-1}))}
    return ids.map(lambda b: codes.get(b, -1)), size.where(size >= 2, 1)


def plot(m, cluster_col):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 3))
    g = m["gap_s"].dropna()
    ax.hist(np.log10(g[g > 0]), bins=100)
    ax.set_xlabel("log10 gap to previous shot of same camera [s]")
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(FIG / "bursts_gaps.png", dpi=150)
    plt.close(fig)

    d = m[m["flight_day"] == 6].copy()
    cats = sorted(d[cluster_col].astype(str).unique())
    y = d[cluster_col].astype(str).map({c: i for i, c in enumerate(cats)})
    t = (d["capture_utc"] - d["capture_utc"].min()).dt.total_seconds() / 3600
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.scatter(t, y + np.where(d["burst_id"] >= 0, 0.15, -0.15), s=3,
               c=np.where(d["burst_id"] >= 0, "tab:red", "tab:gray"))
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats)
    ax.set_xlabel(f"hours since first flight-day-6 shot ({d['capture_utc'].min():%Y-%m-%d %H:%M} UTC)")
    ax.set_title("Flight day 6: scene group over time (red = in a burst, gray = single shot)")
    fig.tight_layout()
    fig.savefig(FIG / "bursts_timeline_fd6.png", dpi=150)
    plt.close(fig)


def evaluate(m):
    f = LAB / "sequences_manual.csv"
    if not f.exists():
        return
    man = pd.read_csv(f).merge(m[["nasa_id", "burst_id"]], on="nasa_id")
    tp = fp = fn = 0
    for (_, a), (_, b) in combinations(man.iterrows(), 2):
        same_true = a.seq_id == b.seq_id
        same_pred = a.burst_id >= 0 and a.burst_id == b.burst_id
        tp += same_true and same_pred
        fp += (not same_true) and same_pred
        fn += same_true and not same_pred
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    res = pd.DataFrame([dict(images=len(man), pairs_tp=tp, pairs_fp=fp, pairs_fn=fn,
                             precision=round(p, 3), recall=round(r, 3),
                             f1=round(2 * p * r / (p + r), 3) if p + r else float("nan"))])
    res.to_csv(TAB / "bursts_eval.csv", index=False)
    print("\n== check against manual sequences\n" + res.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=10.0, help="max gap in seconds")
    ap.add_argument("--tau", type=float, default=0.85, help="min cosine similarity")
    ap.add_argument("--model", default="jina_img", help="embedding used for shot-to-shot similarity")
    ap.add_argument("--cluster-model", default="jina_img", help="clustering shown in the timeline figure")
    ap.add_argument("--run", default="k10", help="clustering run name from 04_cluster.py")
    args = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(PROC / "metadata.csv")
    meta["capture_utc"] = pd.to_datetime(meta["capture_utc"], utc=True, format="ISO8601")
    X = np.load(PROC / "embeddings" / f"emb_{args.model}.npy")
    m = links(meta, X)

    grid = []
    for dt in [2, 5, 10, 30, 60]:
        for tau in [0.75, 0.8, 0.85, 0.9, 0.95]:
            b, s = assign(m, dt, tau)
            nb = b[b >= 0].nunique()
            grid.append(dict(dt_s=dt, tau=tau, bursts=nb, images_in_bursts=int((b >= 0).sum()),
                             share_in_bursts=round((b >= 0).mean(), 3),
                             mean_size=round(s[b >= 0].groupby(b[b >= 0]).first().mean(), 2) if nb else 0,
                             max_size=int(s.max())))
    grid = pd.DataFrame(grid)
    grid.to_csv(TAB / "bursts_sensitivity.csv", index=False)

    m["burst_id"], m["burst_size"] = assign(m, args.dt, args.tau)
    m.sort_values("row")[["row", "nasa_id", "camera_serial", "capture_utc", "gap_s", "sim_prev",
                          "burst_id", "burst_size"]].to_csv(PROC / "bursts.csv", index=False)

    cl = TAB / f"clusters_{args.cluster_model}_{args.run}.csv"
    if cl.exists():
        m = m.merge(pd.read_csv(cl)[["row", "kmeans"]], on="row", how="left")
        m["group"] = "cluster " + m["kmeans"].astype("Int64").astype(str)
    else:
        print(f"{cl.name} not found: timeline grouped by suggested_class instead")
        m["group"] = m["suggested_class"]
    plot(m, "group")
    evaluate(m)

    b = m["burst_id"]
    sizes = m[b >= 0].groupby("burst_id").size()
    print(f"DT={args.dt}s TAU={args.tau}: {b[b >= 0].nunique()} bursts, {(b >= 0).sum()} images "
          f"({(b >= 0).mean():.1%}) in bursts; size median {sizes.median():.0f}, max {sizes.max()}")
    print("\nsensitivity grid:\n" + grid.pivot(index="dt_s", columns="tau", values="bursts").to_string())
    print("\nSaved data/processed/bursts.csv, results/tables/bursts_*.csv, results/figures/bursts_*.png")


if __name__ == "__main__":
    main()
