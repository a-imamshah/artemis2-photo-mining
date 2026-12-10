"""Paper figures and tables (IEEE two-column format) from the finished pipeline outputs.

Uses the chosen configuration (default: CLIP, k=10) and the human cluster names below.

Outputs in results/paper/
  fig_map.pdf          2-d map of all photos colored by named cluster          (one column)
  fig_examples.pdf     4 most typical thumbnails per cluster                     (two columns)
  fig_timeline.pdf     flight day 6: cluster over time, bursts highlighted       (two columns)
  table_clustering.tex cluster quality vs hand labels for each model and k
  table_clusters.tex   named clusters with their camera profile
  table_rules.tex      top scene -> camera-setting association rules
  table_tagging.tex    scene-tag sources compared (why zero-shot tags feed the rules)
  numbers.json         key numbers for the text
  docs/figures/*.png   PNG copies of the figures for the README
  cluster_names_<model>_<run>.csv
(.tex tables use booktabs: \\usepackage{booktabs})

Usage
  python src/08_paper.py                      # Jina image k10
  python src/08_paper.py --model clip --run k10 --scene-source siglip   (earlier CLIP version)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
TAB = ROOT / "results" / "tables"
OUT = ROOT / "results" / "paper"
DOCS = ROOT / "docs" / "figures"      # PNG copies for the README (committed to git)

# Human names for CLIP k10 clusters, from the thumbnail grids + camera profiles.
# k-means is seeded, so the numbering is stable as long as embeddings and k stay the same.
NAMES = {
    # short figure labels, based on the automatic names (10_search.py --parts name) and the cluster profiles
    ("jina_img", "k10"): {          # ids from 04_cluster.py: 0 = largest cluster
        0: "Telephoto lunar terrain",
        1: "Gibbous Moon and maria",
        2: "Moon edge, wide angle",
        3: "Crescent Earth",
        4: "Eclipse, wide angle",
        5: "Star fields and specks",
        6: "Eclipse: Sun and glow",
        7: "Earth during departure",
        8: "Noise and faint frames",
        9: "Crew and cabin",
    },
    ("clip", "k10"): {
        0: "Telephoto lunar surface",
        1: "Eclipse: corona and crescents",
        2: "Crew and cabin",
        3: "Noise and empty frames",
        4: "Earthset over lunar limb",
        5: "Earth during departure",
        6: "Z9 wide-angle sequence",
        7: "Faint mixed dark scenes",
        8: "Whole Moon from a distance",
        9: "Moon disk and limb, mid zoom",
    },
}

# dominant zero-shot tag(s) each named cluster must have; guards against renumbered clusters
EXPECTED_TAG = {
    ("jina_img", "k10"): {0: {"moon_closeup"}, 1: {"moon_closeup", "moon_disk"}, 2: {"moon_limb_terminator"},
                          3: {"earth"}, 4: {"eclipse"}, 5: {"eclipse", "star_field"}, 6: {"eclipse"},
                          7: {"earth"}, 8: {"junk"}, 9: {"cabin_crew"}},
}

COL1, COL2 = 3.5, 7.16   # IEEE column / page width in inches


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "pdf.fonttype": 42, "font.family": "serif"})
    return plt


def save(fig, name, **kw):
    """PDF for the paper (results/paper/) + PNG for the README (docs/figures/)."""
    fig.savefig(OUT / f"{name}.pdf", dpi=300, **kw)
    DOCS.mkdir(parents=True, exist_ok=True)
    fig.savefig(DOCS / f"{name}.png", dpi=170, facecolor="white", **kw)


def tex_escape(s):
    return (str(s).replace("\\", "/").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            .replace("#", "\\#").replace(">=", "$\\geq$").replace("<=", "$\\leq$")
            .replace("<", "$<$").replace(">", "$>$"))


def to_latex(df, path, caption, label, colfmt=None):
    cols = list(df.columns)
    colfmt = colfmt or "l" + "r" * (len(cols) - 1)
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\footnotesize", f"\\begin{{tabular}}{{{colfmt}}}", "\\toprule",
             " & ".join(tex_escape(c) for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(tex_escape(v) for v in r.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    path.write_text("\n".join(lines) + "\n")
    df.to_csv(path.with_suffix(".csv"), index=False)


def load(model, run, scene_source):
    meta = pd.read_csv(PROC / "metadata.csv")
    cl = pd.read_csv(TAB / f"clusters_{model}_{run}.csv")[["row", "kmeans", "hdbscan", "x", "y"]]
    z = pd.read_csv(TAB / f"zeroshot_{scene_source}.csv")[["row", "zs_pred"]]
    b = pd.read_csv(PROC / "bursts.csv")[["row", "burst_id", "burst_size"]]
    df = meta.merge(cl, on="row").merge(z, on="row", how="left").merge(b, on="row", how="left")
    df["capture_utc"] = pd.to_datetime(df["capture_utc"], utc=True, format="ISO8601")
    return df


# ---------------------------------------------------------------- figures
def fig_map(plt, df, names):
    fig, ax = plt.subplots(figsize=(COL1, 3.6))
    cmap = plt.get_cmap("tab10")
    for c in sorted(names):
        d = df[df.kmeans == c]
        ax.scatter(d.x, d.y, s=0.6, color=cmap(c % 10), rasterized=True,
                   label=f"{c}: {names[c]} ({len(d)})")
        ax.text(d.x.median(), d.y.median(), str(c), fontsize=7, weight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=cmap(c % 10), lw=0.8))
    # zoom to the bulk of the points (a few far outliers otherwise shrink the map)
    for lim, col in [(ax.set_xlim, "x"), (ax.set_ylim, "y")]:
        lo, hi = df[col].quantile([0.005, 0.995])
        pad = 0.05 * (hi - lo)
        lim(lo - pad, hi + pad)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(markerscale=5, loc="upper left", bbox_to_anchor=(0.0, -0.01, 1.0, 0.0), mode="expand",
              ncol=2, frameon=False, fontsize=5.3, handletextpad=0.1, columnspacing=0.3, borderaxespad=0.2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.27)   # plot uses the full column width
    save(fig, "fig_map")
    plt.close(fig)


def fig_examples(plt, df, names, model, tile=200, gap=6):
    """2x2 most typical images per cluster (closest to the cluster mean in embedding space),
    clusters laid out in 2 rows x 5 columns across the page width."""
    import textwrap
    X = np.load(PROC / "embeddings" / f"emb_{model}.npy")
    clusters = sorted(names)
    ncol = 5
    nrow = (len(clusters) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(COL2, nrow * 1.72), squeeze=False)
    for i, c in enumerate(clusters):
        ax = axes[i // ncol, i % ncol]
        rows = df.loc[df.kmeans == c, "row"].values
        center = X[rows].mean(0)
        best = rows[np.argsort(-(X[rows] @ center))[:4]]
        block = Image.new("RGB", (2 * tile + gap, 2 * tile + gap), "white")
        for j, r in enumerate(best):
            im = ImageOps.autocontrast(Image.open(RAW / df.loc[df.row == r, "thumb"].iloc[0]).convert("RGB"), cutoff=0.5)
            block.paste(ImageOps.fit(im, (tile, tile)), ((j % 2) * (tile + gap), (j // 2) * (tile + gap)))
        ax.imshow(block)
        ax.set_axis_off()
        ax.set_title("\n".join(textwrap.wrap(f"{c}: {names[c]}", 24)), fontsize=6, pad=2)
    for k in range(len(clusters), nrow * ncol):
        axes[k // ncol, k % ncol].set_axis_off()
    fig.tight_layout(pad=0.2, h_pad=0.3, w_pad=0.3)
    save(fig, "fig_examples")
    plt.close(fig)


def fig_timeline(plt, df, names):
    d = df[df.flight_day == 6].copy()
    t0 = d.capture_utc.min()
    d["h"] = (d.capture_utc - t0).dt.total_seconds() / 3600
    order = sorted(names)
    fig, ax = plt.subplots(figsize=(COL2, 2.3))
    in_burst = d.burst_id >= 0
    jitter = np.random.default_rng(0).uniform(-0.25, 0.25, len(d))
    y = d.kmeans.map({c: i for i, c in enumerate(order)}) + jitter
    ax.scatter(d.h[~in_burst], y[~in_burst], s=1.5, color="0.6", label="single shot", rasterized=True)
    ax.scatter(d.h[in_burst], y[in_burst], s=1.5, color="tab:red", label="in a burst", rasterized=True)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{c}: {names[c]}" for c in order])
    ax.set_xlabel(f"hours since first flight-day-6 photo ({t0:%d %b %Y %H:%M} UTC)")
    ax.grid(axis="x", lw=0.3, alpha=0.5)
    ax.legend(loc="upper right", markerscale=4, frameon=False)
    fig.tight_layout()
    save(fig, "fig_timeline")
    plt.close(fig)


# ---------------------------------------------------------------- tables
def table_clustering():
    ev = pd.read_csv(TAB / "eval_clustering.csv")
    ev = ev[ev.run.str.match(r"^(jina_img|siglip|clip|dinov2|handcrafted)_k\d+$")].copy()
    ev["model"] = ev.run.str.rsplit("_", n=1).str[0].map({"jina_img": "Jina v5 image", "siglip": "SigLIP", "clip": "CLIP", "dinov2": "DINOv2", "handcrafted": "Hand-crafted"})
    sil = []
    for f in TAB.glob("clustering_overview_k*.csv"):
        o = pd.read_csv(f)
        o["run"] = o["model"] + "_k" + o["k"].astype(str)
        sil.append(o[["run", "silhouette"]])
    if sil:
        ev = ev.merge(pd.concat(sil), on="run", how="left")
    t = ev.sort_values(["model", "k"])[["model", "k", "silhouette", "kmeans_purity", "kmeans_nmi", "kmeans_ari"]]
    t.columns = ["Model", "k", "Silhouette", "Purity", "NMI", "ARI"]
    to_latex(t, OUT / "table_clustering.tex",
             "k-means clustering quality against 448 hand-labeled images.", "tab:clustering", "lrrrrr")
    return t


def table_clusters(df, names):
    rows = []
    for c in sorted(names):
        d = df[df.kmeans == c]
        zs = d.zs_pred.value_counts(normalize=True)
        act = d.activity.dropna().str.replace(r"^\w{1,2}_", "", regex=True).str.replace(r"\s*\(\d/\d\)$", "", regex=True)
        rows.append({"#": c, "Cluster": names[c], "n": len(d),
                     "Focal (mm)": int(d.focal_length_mm.median()),
                     "ISO": int(d.iso.median()),
                     "Z9 (%)": round(100 * (d.camera_key == "nikon_z9").mean()),
                     "Main day": f"FD{int(d.flight_day.mode().iloc[0])}",
                     "Zero-shot tag (%)": f"{zs.index[0].replace('_', ' ')} ({100 * zs.iloc[0]:.0f})",
                     "Low signal (%)": round(100 * (d.quality == "low_signal").mean())})
    t = pd.DataFrame(rows)
    to_latex(t, OUT / "table_clusters.tex",
             "Named clusters (Jina v5 image, k=10) with median camera settings and dominant zero-shot tag.",
             "tab:clusters", "rlrrrrlrr")
    return t


def table_rules(model, run, top=8):
    r = pd.read_csv(TAB / f"rules_scene_to_settings_{model}_{run}.csv")
    r = r[r.antecedent.str.startswith("scene=")]
    # one rule per scene: the strongest (lift), so the table shows the spread of scenes
    r = r.sort_values(["lift", "support"], ascending=False).drop_duplicates("antecedent").head(top)

    def pretty(item):
        item = item.strip()
        rep = {"camera=nikon_d5": "Nikon D5", "camera=nikon_z9": "Nikon Z9",
               "focal<50": "focal < 50 mm", "focal50-99": "focal 50-99 mm", "focal100-199": "focal 100-199 mm",
               "focal200-299": "focal 200-299 mm", "focal>=300": "focal >= 300 mm",
               "iso<=400": "ISO <= 400", "iso401-1600": "ISO 401-1600", "iso1601-6400": "ISO 1601-6400",
               "iso>6400": "ISO > 6400", "exp<=1/1000s": "exp. <= 1/1000 s", "exp1/1000-1/100s": "exp. 1/1000-1/100 s",
               "exp1/100-1/10s": "exp. 1/100-1/10 s", "exp>1/10s": "exp. > 1/10 s"}
        return rep.get(item, item)
    t = pd.DataFrame({"Scene": r.antecedent.str.replace("scene=", "").str.replace("_", " "),
                      "Camera setting": r.consequent.map(lambda c: ", ".join(pretty(i) for i in c.split("&"))),
                      "Supp.": r.support.round(3), "Conf.": r.confidence.round(2), "Lift": r.lift.round(2)})
    to_latex(t, OUT / "table_rules.tex",
             "Top scene $\\rightarrow$ camera-setting association rules (scene from Jina joint zero-shot).",
             "tab:rules", "llrrr")
    return t


def table_tagging():
    c = pd.read_csv(TAB / "eval_classification.csv")
    keep = c[~c.method.str.contains("logistic")].copy()
    lr = c[c.method.str.contains("logistic")].sort_values("macro_f1", ascending=False).head(1).copy()
    lr["method"] = "supervised reference (" + lr.method.str.extract(r"regression (\w+)")[0] + ", 5-fold)"
    t = pd.concat([keep, lr])[["method", "accuracy", "accuracy_weighted", "macro_f1"]]
    t.columns = ["Scene-tag source", "Acc.", "Acc. (weighted)", "Macro-F1"]
    t = t.fillna("--")
    to_latex(t, OUT / "table_tagging.tex",
             "Scene-tag sources against hand labels (n=448). Weighted accuracy reweights the stratified sample.",
             "tab:tagging", "lrrr")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="jina_img")
    ap.add_argument("--run", default="k10")
    ap.add_argument("--scene-source", default="jina_joint", help="zero-shot tags used in tables")
    args = ap.parse_args()
    names = NAMES.get((args.model, args.run))
    if names is None:
        raise SystemExit(f"No cluster names for {args.model} {args.run}: add them to NAMES first.")
    OUT.mkdir(parents=True, exist_ok=True)
    plt = setup_mpl()

    df = load(args.model, args.run, args.scene_source)
    expected = EXPECTED_TAG.get((args.model, args.run), {})
    top = df.groupby("kmeans")["zs_pred"].agg(lambda s: s.value_counts().index[0])
    wrong = {c: (names[c], top[c]) for c, tags in expected.items() if top.get(c) not in tags}
    if wrong:
        raise SystemExit("Cluster names do not match the clusters (renumbered?): "
                         + "; ".join(f"{c} '{n}' has dominant tag {t}" for c, (n, t) in wrong.items()))
    pd.DataFrame({"kmeans": list(names), "name": list(names.values())}).to_csv(
        TAB / f"cluster_names_{args.model}_{args.run}.csv", index=False)

    print("figures ...")
    fig_map(plt, df, names)
    fig_examples(plt, df, names, args.model)
    fig_timeline(plt, df, names)

    print("tables ...")
    for name, t in [("clustering", table_clustering()), ("clusters", table_clusters(df, names)),
                    ("rules", table_rules(args.model, args.run)), ("tagging", table_tagging())]:
        print(f"\n== {name}\n" + t.to_string(index=False))

    b = df.burst_id >= 0
    q = pd.read_csv(TAB / "eval_quality.csv").iloc[0].to_dict() if (TAB / "eval_quality.csv").exists() else {}
    numbers = {
        "images": int(len(df)), "hand_labels": 448,
        "flight_day6_share": round(float((df.flight_day == 6).mean()), 3),
        "cameras": df.camera_key.value_counts().to_dict(),
        "low_signal_frames": int((df.quality == "low_signal").sum()),
        "low_signal_vs_junk": q,
        "bursts": int(df.loc[b, "burst_id"].nunique()), "images_in_bursts_share": round(float(b.mean()), 3),
        "burst_size_median": float(df.loc[b].groupby("burst_id").size().median()),
        "burst_size_max": int(df.loc[b].groupby("burst_id").size().max()),
    }
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=2, default=str))
    print("\n== numbers\n" + json.dumps(numbers, indent=2, default=str))
    print(f"\nSaved figures and tables in {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
