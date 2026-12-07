"""Robustness checks for the paper.

  features   hand-crafted image features as a non-deep baseline (numpy + Pillow only):
             gray-level histogram, hue/saturation histograms, gradient-magnitude and
             gradient-orientation histograms, simple statistics  ->  emb_handcrafted.npy
  seeds      k-means with 10 random seeds per model and k: NMI / ARI / purity against the hand
             labels as mean +- std, plus seed-to-seed agreement (ARI between runs, all images)
  bootstrap  95% bootstrap confidence intervals (1000 resamples of the 448 labeled images) for the
             clustering scores of each model at k=10 and for the scene-tag sources
  d5only     camera-confound check: re-cluster only Nikon D5 images and compare with the full
             clustering on the same labeled D5 images

Outputs
  data/processed/embeddings/emb_handcrafted.npy
  results/tables/robust_seeds.csv, robust_bootstrap.csv, robust_d5only.csv
  results/robustness_summary.md

Usage
  python src/09_robustness.py                          # all parts
  python src/09_robustness.py --parts features         # only the baseline features
  python src/09_robustness.py --parts seeds bootstrap d5only
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
TAB = ROOT / "results" / "tables"
LAB = ROOT / "labels"

MODELS = ["siglip", "clip", "dinov2", "handcrafted"]
MODELS += [m for m in ("jina_img",) if (ROOT / "data" / "processed" / "embeddings" / f"emb_{m}.npy").exists()]
KS = [6, 10, 15]
SEEDS = range(10)
N_BOOT = 1000


# ---------------------------------------------------------------- baseline features
def handcrafted(path, size=256):
    """~90-d descriptor of brightness, color and texture/edges. No learning involved."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size))
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    g = rgb.mean(2)
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    ori = np.mod(np.arctan2(gy, gx), np.pi)                     # unsigned orientation

    def hist(x, bins, rng, w=None):
        h, _ = np.histogram(x, bins=bins, range=rng, weights=w)
        return h / max(h.sum(), 1e-9)

    feats = [
        hist(g, 32, (0, 1)),                                     # brightness distribution
        hist(hsv[..., 0], 16, (0, 1), w=hsv[..., 1]),            # hue, weighted by saturation
        hist(hsv[..., 1], 8, (0, 1)),                            # saturation
        hist(np.log10(mag + 1e-4), 16, (-4, 0)),                 # edge strength
        hist(ori, 12, (0, np.pi), w=mag),                        # edge orientation
        [g.mean(), g.std(), (g > 0.15).mean(), (g > 0.8).mean(), mag.mean(), mag.std(),
         np.abs(np.diff(g, axis=1)).mean(), rgb[..., 0].mean() - rgb[..., 2].mean()],
    ]
    return np.concatenate([np.ravel(f) for f in feats]).astype(np.float32)


def build_features():
    ids = pd.read_csv(PROC / "embeddings" / "ids.csv")
    F = np.stack([handcrafted(RAW / p) for p in ids["thumb"]])
    np.save(PROC / "embeddings" / "emb_handcrafted.npy", F)
    print(f"handcrafted features: {F.shape} -> data/processed/embeddings/emb_handcrafted.npy")


# ---------------------------------------------------------------- helpers
def load_space(model, n_pca=50, rows=None):
    """Same preprocessing as 04_cluster.py (PCA-50); hand-crafted features are standardized first."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = np.load(PROC / "embeddings" / f"emb_{model}.npy")
    if rows is not None:
        X = X[rows]
    if model == "handcrafted":
        X = StandardScaler().fit_transform(X)
    return PCA(min(n_pca, X.shape[1]), random_state=0).fit_transform(X)


def purity(y, c):
    t = pd.crosstab(c, y)
    return t.max(axis=1).sum() / t.values.sum()


def scores(y, c):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    return purity(y, c), normalized_mutual_info_score(y, c), adjusted_rand_score(y, c)


def hand_labels():
    h = pd.read_csv(LAB / "hand_labels.csv")
    h = h[h["label"] != "skip"].drop_duplicates("nasa_id", keep="last")
    meta = pd.read_csv(PROC / "metadata.csv")[["row", "nasa_id", "camera_key", "suggested_class"]]
    return meta.merge(h[["nasa_id", "label"]], on="nasa_id")


# ---------------------------------------------------------------- seeds
def seeds_part(gt):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    out = []
    for model in MODELS:
        if not (PROC / "embeddings" / f"emb_{model}.npy").exists():
            print(f"  skip {model}: run --parts features first")
            continue
        Z = load_space(model)
        for k in KS:
            labs, rs = [], []
            for s in SEEDS:
                lab = KMeans(k, n_init=10, random_state=s).fit_predict(Z)
                labs.append(lab)
                rs.append(scores(gt.label.values, lab[gt.row.values]))
            rs = np.array(rs)
            agree = [adjusted_rand_score(labs[i], labs[j]) for i in range(len(labs)) for j in range(i + 1, len(labs))]
            out.append(dict(model=model, k=k, seeds=len(SEEDS),
                            purity_mean=rs[:, 0].mean(), purity_std=rs[:, 0].std(),
                            nmi_mean=rs[:, 1].mean(), nmi_std=rs[:, 1].std(),
                            ari_mean=rs[:, 2].mean(), ari_std=rs[:, 2].std(),
                            seed_agreement_ari=np.mean(agree)))
            print(f"  {model:12s} k={k:2d}  NMI {rs[:, 1].mean():.3f}+-{rs[:, 1].std():.3f}  "
                  f"ARI {rs[:, 2].mean():.3f}+-{rs[:, 2].std():.3f}  seed agreement {np.mean(agree):.3f}")
    res = pd.DataFrame(out).round(3)
    res.to_csv(TAB / "robust_seeds.csv", index=False)
    return res


# ---------------------------------------------------------------- bootstrap
def bootstrap_part(gt, run="k10"):
    from sklearn.cluster import KMeans
    from sklearn.metrics import accuracy_score, f1_score
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(gt), size=(N_BOOT, len(gt)))
    out = []

    def ci(name, metric_fn, values):
        stats = np.array([metric_fn(*(v[i] for v in values)) for i in idx])
        full = metric_fn(*values)
        lo, hi = np.percentile(stats, [2.5, 97.5])
        out.append(dict(item=name, value=round(full, 3), ci_low=round(lo, 3), ci_high=round(hi, 3)))

    y = gt.label.values
    for model in MODELS:
        f = TAB / f"clusters_{model}_{run}.csv"
        if f.exists():
            c = gt[["row"]].merge(pd.read_csv(f)[["row", "kmeans"]], on="row")["kmeans"].values
        elif (PROC / "embeddings" / f"emb_{model}.npy").exists():
            c = KMeans(int(run[1:]), n_init=10, random_state=0).fit_predict(load_space(model))[gt.row.values]
        else:
            continue
        for j, m in enumerate(["purity", "nmi", "ari"]):
            ci(f"cluster {model} {run} {m}", lambda a, b, j=j: scores(a, b)[j], (y, c))

    labels = sorted(set(y))
    sources = {"LLM annotations": gt["suggested_class"].values}
    for zm in ["siglip", "clip"]:
        f = TAB / f"zeroshot_{zm}.csv"
        if f.exists():
            sources[f"zero-shot {zm}"] = gt[["row"]].merge(pd.read_csv(f)[["row", "zs_pred"]], on="row")["zs_pred"].values
    for name, p in sources.items():
        ci(f"tags {name} accuracy", accuracy_score, (y, p))
        ci(f"tags {name} macro-F1",
           lambda a, b: f1_score(a, b, labels=labels, average="macro", zero_division=0), (y, p))
    if "zero-shot siglip" in sources:
        zs, llm = sources["zero-shot siglip"], sources["LLM annotations"]
        ci("tags accuracy difference (zero-shot siglip - LLM)",
           lambda a, b, c: (b == a).mean() - (c == a).mean(), (y, zs, llm))
    res = pd.DataFrame(out)
    res.to_csv(TAB / "robust_bootstrap.csv", index=False)
    print(res.to_string(index=False))
    return res


# ---------------------------------------------------------------- D5-only
def d5only_part(gt, model="clip", k=10):
    """If clustering mainly reflected the camera, removing the Z9 would change the picture a lot."""
    from sklearn.cluster import KMeans
    meta = pd.read_csv(PROC / "metadata.csv")[["row", "camera_key"]]
    d5_rows = meta.loc[meta.camera_key == "nikon_d5", "row"].values
    gt5 = gt[gt.camera_key == "nikon_d5"]
    out = []
    for m in dict.fromkeys([model] + MODELS):          # chosen model first, no duplicates
        if not (PROC / "embeddings" / f"emb_{m}.npy").exists():
            continue
        Z5 = load_space(m, rows=d5_rows)
        pos = pd.Series(np.arange(len(d5_rows)), index=d5_rows)
        lab5 = KMeans(k, n_init=10, random_state=0).fit_predict(Z5)
        c_d5 = lab5[pos[gt5.row].values]
        full = KMeans(k, n_init=10, random_state=0).fit_predict(load_space(m))[gt5.row.values]
        for name, c in [("clustered on all images", full), ("clustered on D5 images only", c_d5)]:
            p, n, a = scores(gt5.label.values, c)
            out.append(dict(model=m, k=k, setting=name, labeled_d5_images=len(gt5),
                            purity=round(p, 3), nmi=round(n, 3), ari=round(a, 3)))
    res = pd.DataFrame(out).drop_duplicates()
    res.to_csv(TAB / "robust_d5only.csv", index=False)
    print(res.to_string(index=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["features", "seeds", "bootstrap", "d5only"],
                    choices=["features", "seeds", "bootstrap", "d5only"])
    args = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    md = ["# Robustness checks", ""]

    if "features" in args.parts:
        build_features()
    if {"seeds", "bootstrap", "d5only"} & set(args.parts):
        gt = hand_labels()
        print(f"{len(gt)} hand-labeled images")
    if "seeds" in args.parts:
        print("\n== k-means over 10 seeds")
        md += ["## k-means over 10 seeds (mean, std)", seeds_part(gt).to_markdown(index=False), ""]
    if "bootstrap" in args.parts:
        print("\n== bootstrap 95% CI")
        md += ["## Bootstrap 95% confidence intervals", bootstrap_part(gt).to_markdown(index=False), ""]
    if "d5only" in args.parts:
        print("\n== camera-confound check (Nikon D5 only)")
        md += ["## Camera-confound check (Nikon D5 only)", d5only_part(gt).to_markdown(index=False), ""]
    if len(md) > 2:
        (ROOT / "results" / "robustness_summary.md").write_text("\n".join(md))
        print("\nSaved results/tables/robust_*.csv and results/robustness_summary.md")


if __name__ == "__main__":
    main()
