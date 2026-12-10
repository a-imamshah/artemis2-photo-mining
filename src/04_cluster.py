"""Unsupervised clustering of the image embeddings (RQ1).

For each embedding model:
  1. PCA to 50 dimensions
  2. k-means for k in [KMIN, KMAX], k chosen by silhouette score
  3. HDBSCAN on a 10-d UMAP projection (density-based; marks outliers as -1)
  4. 2-d UMAP map for plotting
UMAP is optional: without the umap-learn package, PCA-10 (HDBSCAN) and t-SNE (2-d map) are used.

Every run has a name, so runs never overwrite each other:
  "auto" (k chosen by silhouette) or "k<k>" (fixed k), plus "_nolow" with --exclude-low-signal.

Outputs (<run> = auto, k10, k10_nolow, ...)
  results/tables/clusters_<model>_<run>.csv         one row per image: kmeans (0 = largest), hdbscan, x, y
  results/tables/cluster_summary_<model>_<run>.csv  per k-means cluster: size, weak-label mix, quality mix
  results/tables/clustering_overview_<run>.csv      one row per model: k, silhouette, HDBSCAN stats
  results/figures/silhouette_<model>.png (auto runs), map_<model>_<run>.png
  results/figures/grids_<model>_<run>/kmeans_<c>.jpg  sample thumbnails per cluster (to name clusters)

Usage
  python src/04_cluster.py                         # all models, k by silhouette  -> run "auto"
  python src/04_cluster.py --k 10                  # fixed k                      -> run "k10"
  python src/04_cluster.py --models siglip --k 6   # one model
  python src/04_cluster.py --exclude-low-signal    # drop frames flagged low_signal -> run "auto_nolow"
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"

SEED = 0
try:
    import umap  # umap-learn
except ImportError:
    umap = None


def by_size(labels):
    """Renumber clusters from largest (0) to smallest, so cluster ids, and the names attached to
    them, do not depend on the scikit-learn version or platform."""
    order = pd.Series(labels).value_counts(sort=True).index          # largest first
    return pd.Series(labels).map({old: new for new, old in enumerate(order)}).to_numpy()


def reduce(X, n, purpose):
    """UMAP (cosine) if available, else PCA (n>2) or t-SNE (n=2)."""
    if umap is not None:
        return umap.UMAP(n_components=n, n_neighbors=30, min_dist=0.0 if n > 2 else 0.1,
                         metric="cosine", random_state=SEED).fit_transform(X)
    if n > 2:
        return PCA(n, random_state=SEED).fit_transform(X)
    from sklearn.manifold import TSNE
    return TSNE(2, init="pca", perplexity=30, random_state=SEED).fit_transform(X)


def choose_k(Z, kmin, kmax):
    scores = {}
    for k in range(kmin, kmax + 1):
        lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)
        scores[k] = silhouette_score(Z, lab, sample_size=min(4000, len(Z)), random_state=SEED)
        print(f"    k={k:2d}  silhouette={scores[k]:.3f}")
    return max(scores, key=scores.get), scores


def plot_silhouette(scores, best, name):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(list(scores), list(scores.values()), marker="o")
    ax.axvline(best, color="red", ls="--")
    ax.set_xlabel("k")
    ax.set_ylabel("silhouette")
    ax.set_title(f"{name}: k-means silhouette")
    fig.tight_layout()
    fig.savefig(FIG / f"silhouette_{name}.png", dpi=150)
    plt.close(fig)


def plot_map(df, name):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, col in zip(axes, ["kmeans", "suggested_class"]):
        cats = sorted(df[col].astype(str).unique())
        cmap = plt.get_cmap("tab20", len(cats))
        for i, c in enumerate(cats):
            d = df[df[col].astype(str) == c]
            ax.scatter(d.x, d.y, s=2, color=cmap(i), label=f"{c} ({len(d)})")
        ax.set_title(f"{name}: colored by {col}")
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(markerscale=5, fontsize=7, loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / f"map_{name}.png", dpi=150)
    plt.close(fig)


def save_grids(df, name, per_cluster=24, tile=128, ncol=6):
    """Random sample of thumbnails per k-means cluster, contrast-stretched for visibility."""
    from PIL import Image, ImageOps
    out = FIG / f"grids_{name}"
    out.mkdir(parents=True, exist_ok=True)
    for c, d in df.groupby("kmeans"):
        d = d.sample(min(per_cluster, len(d)), random_state=SEED)
        sheet = Image.new("RGB", (tile * ncol, tile * ((len(d) + ncol - 1) // ncol)))
        for i, p in enumerate(d["thumb"]):
            f = RAW / p
            if not f.exists():
                continue
            im = ImageOps.autocontrast(Image.open(f).convert("RGB"), cutoff=0.5)
            im.thumbnail((tile, tile))
            sheet.paste(im, ((i % ncol) * tile, (i // ncol) * tile))
        sheet.save(out / f"kmeans_{int(c):02d}.jpg", quality=88)


def summarize(df):
    rows = []
    for c, d in df.groupby("kmeans"):
        mix = d["suggested_class"].value_counts(normalize=True)
        rows.append(dict(kmeans=int(c), size=len(d),
                         top_suggested=mix.index[0], top_share=round(mix.iloc[0], 3),
                         second_suggested=mix.index[1] if len(mix) > 1 else "",
                         low_signal_share=round((d["quality"] == "low_signal").mean(), 3),
                         dark_share=round((d["quality"] == "dark").mean(), 3),
                         hdbscan_noise_share=round((d["hdbscan"] == -1).mean(), 3)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["siglip", "clip", "dinov2"])
    ap.add_argument("--exclude-low-signal", action="store_true")
    ap.add_argument("--kmin", type=int, default=4)
    ap.add_argument("--kmax", type=int, default=20)
    ap.add_argument("--k", type=int, default=None, help="fix k instead of choosing by silhouette")
    ap.add_argument("--min-cluster-size", type=int, default=30)
    ap.add_argument("--no-grids", action="store_true")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if umap is None:
        print("umap-learn not installed: using PCA-10 for HDBSCAN and t-SNE for maps.")

    meta = pd.read_csv(PROC / "metadata.csv")
    mask = (meta["quality"] != "low_signal").values if args.exclude_low_signal else np.ones(len(meta), bool)
    print(f"Clustering {mask.sum()} of {len(meta)} images")
    nolow = "_nolow" if args.exclude_low_signal else ""
    run = (f"k{args.k}" if args.k else "auto") + nolow
    print(f"Run name: {run}")

    overview = []
    for name in args.models:
        print(f"\n== {name}")
        X = np.load(PROC / "embeddings" / f"emb_{name}.npy")[mask]
        Z = PCA(50, random_state=SEED).fit_transform(X)

        if args.k:
            best, scores = args.k, {}
        else:
            best, scores = choose_k(Z, args.kmin, args.kmax)
            plot_silhouette(scores, best, name + nolow)
        km = by_size(KMeans(best, n_init=10, random_state=SEED).fit_predict(Z))
        sil = silhouette_score(Z, km, sample_size=min(4000, len(Z)), random_state=SEED)

        # UMAP / t-SNE do not depend on k: compute once per model and reuse across runs
        cache = PROC / f"projection_{name}{nolow}_{'umap' if umap else 'pca-tsne'}.npz"
        if cache.exists():
            c = np.load(cache)
            U, M = c["U"], c["M"]
            print(f"    reusing projections from {cache.name}")
        else:
            print("    10-d projection for HDBSCAN ...")
            U = reduce(X, 10, "hdbscan")
            print("    2-d map ...")
            M = reduce(X, 2, "map")
            np.savez(cache, U=U, M=M)
        hd = HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=10).fit_predict(U)

        df = meta.loc[mask, ["row", "nasa_id", "thumb", "flight_day", "suggested_class", "quality"]].copy()
        df["kmeans"], df["hdbscan"], df["x"], df["y"] = km, hd, M[:, 0], M[:, 1]
        df.to_csv(TAB / f"clusters_{name}_{run}.csv", index=False)
        summ = summarize(df)
        summ.to_csv(TAB / f"cluster_summary_{name}_{run}.csv", index=False)
        plot_map(df, f"{name}_{run}")
        if not args.no_grids:
            save_grids(df, f"{name}_{run}")

        n_hd = len(set(hd)) - (1 if -1 in hd else 0)
        overview.append(dict(model=name, images=int(mask.sum()), k=best, silhouette=round(sil, 3),
                             hdbscan_clusters=n_hd, hdbscan_noise_share=round((hd == -1).mean(), 3),
                             reducer="umap" if umap else "pca/tsne"))
        print(f"    k={best} (silhouette {sil:.3f}); HDBSCAN: {n_hd} clusters, "
              f"{(hd == -1).mean():.1%} noise")
        print(summ.to_string(index=False))

    pd.DataFrame(overview).to_csv(TAB / f"clustering_overview_{run}.csv", index=False)
    print(f"\nSaved results/tables/clusters_*_{run}.csv, cluster_summary_*_{run}.csv, "
          f"clustering_overview_{run}.csv and results/figures/ (run '{run}').")


if __name__ == "__main__":
    main()
