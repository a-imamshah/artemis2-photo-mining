"""Bridge to the Artemis II image search (github.com/atalaydenknalbant/artemis-ii-image-search).

  import    read the search index (Jina v5 vectors, photo catalog, exposure sequences), check the
            SHA-256 sums in its manifest and align the rows to our ids.csv by NASA ID
              -> embeddings/emb_jina_img.npy    image only (Jina v5 Omni Small)
                 embeddings/emb_jina_joint.npy  image + annotation encoded together
                 data/processed/search_sequences.csv
  compare   our bursts (06_bursts.py) against the search's exposure sequences
  facets    per-image fields the search page can filter and group by (Jina clusters with their
            automatic names, scene tag, quality flag, exposure sequence, one representative per
            sequence)   -> data/processed/search_facets.csv
  queries   encode one query per scene class with Jina v5 Text Small, as the search page does
            ("Query: " prefix, last token, L2 norm). Needs torch + transformers and downloads
            about 1.2 GB once, so run it locally.   -> data/processed/jina_queries.npz
  zeroshot  scene tag per photo from the Jina joint index   -> results/tables/zeroshot_jina_joint.csv
  search    text-to-image retrieval on the hand-labeled images: average precision and
            precision@10 per class, for SigLIP, CLIP and the two Jina indexes; zero-shot
            accuracy of each; and on the full collection, how many top-10 results are low-signal
            or repeats of one burst, before and after the facet filters
              -> results/tables/search_eval*.csv, results/search_summary.md
  route     cluster-routed search: rank only the photos in the clusters closest to the query;
            mAP and photos scored per number of clusters probed, against random groups
              -> results/tables/search_routing.csv
  name      automatic cluster names: distinctive annotation tags and the nearest class query
              -> results/tables/cluster_auto_names_*.csv

Usage
  git clone https://github.com/atalaydenknalbant/artemis-ii-image-search ../artemis-ii-image-search
  python src/10_search.py --parts import queries zeroshot compare
  python src/04_cluster.py --models jina_img --k 10
  python src/10_search.py --parts name facets search route
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
EMB = PROC / "embeddings"
TAB = ROOT / "results" / "tables"
LAB = ROOT / "labels"

INDEXES = {"jina_img": "pixels", "jina_joint": "joint"}      # the annotation-only index is not used
QUERY_MODEL = "jinaai/jina-embeddings-v5-text-small-retrieval"
QUERY_REVISION = "6856e76bb72982e58de0620458a4e8b3614da340"     # pinned in the search's models.lock.json

def prompts():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mine", ROOT / "src" / "05_mine.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PROMPTS


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hand_labels():
    h = pd.read_csv(LAB / "hand_labels.csv")
    h = h[h["label"] != "skip"].drop_duplicates("nasa_id", keep="last")
    meta = pd.read_csv(PROC / "metadata.csv")[["row", "nasa_id"]]
    return meta.merge(h[["nasa_id", "label"]], on="nasa_id")


# ---------------------------------------------------------------- import
def import_part(repo):
    index = repo / "lunar_search" / "index"
    man = json.loads((index / "manifest.json").read_text())
    photos_file = index / man["photos"]["file"]
    if sha256(photos_file) != man["photos"]["sha256"]:
        raise SystemExit(f"Checksum mismatch: {photos_file.name}")
    photos = json.loads(photos_file.read_text())
    n, d = man["count"], man["dimensions"]
    pos = {p["id"].lower(): i for i, p in enumerate(photos)}

    ids = pd.read_csv(EMB / "ids.csv")
    missing = [x for x in ids["nasa_id"] if x not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} of our images are not in the search index, e.g. {missing[:3]}")
    take = np.array([pos[x] for x in ids["nasa_id"]])

    for name, key in INDEXES.items():
        f = index / man[key]["file"]
        if sha256(f) != man[key]["sha256"]:
            raise SystemExit(f"Checksum mismatch: {f.name}")
        X = np.fromfile(f, dtype="<f4").reshape(n, d)[take]
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        np.save(EMB / f"emb_{name}.npy", X.astype(np.float32))
        print(f"emb_{name}.npy  {X.shape}  ({man[key]['format']})")

    seq = json.loads((index / man["sequences"]["file"]).read_text())
    rows = []
    for g, members in enumerate(seq["groups"]):                  # clarity is one value per catalog row
        for i in members:
            rows.append({"nasa_id": photos[i]["id"].lower(), "sequence_id": g, "clarity": seq["clarity"][i]})
    s = pd.DataFrame(rows)
    s.to_csv(PROC / "search_sequences.csv", index=False)
    print(f"search_sequences.csv: {s['sequence_id'].nunique()} sequences, {len(s)} photos "
          f"({s['nasa_id'].isin(set(ids['nasa_id'])).sum()} of them ours)")


# ---------------------------------------------------------------- compare
def compare_part():
    from sklearn.metrics import adjusted_rand_score
    b = pd.read_csv(PROC / "bursts.csv")[["nasa_id", "burst_id"]]
    s = pd.read_csv(PROC / "search_sequences.csv")
    df = b.merge(s[["nasa_id", "sequence_id"]], on="nasa_id", how="left")
    # singletons get their own group id so they count as "not grouped"
    df["b"] = np.where(df["burst_id"] >= 0, df["burst_id"].astype(str), "b_" + df["nasa_id"])
    df["s"] = np.where(df["sequence_id"].notna(), df["sequence_id"].astype("Int64").astype(str), "s_" + df["nasa_id"])

    def pairs(col):
        sizes = df.groupby(col).size()
        return int((sizes * (sizes - 1) // 2).sum())

    both = pairs(["b", "s"])
    pb, ps = pairs("b"), pairs("s")
    seq_in_one_burst = (df[df["sequence_id"].notna()].groupby("s")["b"].nunique() == 1).mean()
    out = pd.DataFrame([
        {"measure": "images in a group (ours)", "value": (df["burst_id"] >= 0).mean()},
        {"measure": "images in a group (search)", "value": df["sequence_id"].notna().mean()},
        {"measure": "groups (ours)", "value": int((df["burst_id"] >= 0).groupby(df["b"]).any().sum())},
        {"measure": "groups (search)", "value": int(df["sequence_id"].nunique())},
        {"measure": "ARI between groupings", "value": adjusted_rand_score(df["b"], df["s"])},
        {"measure": "search pairs also in one of our bursts", "value": both / ps},
        {"measure": "our burst pairs also in one search sequence", "value": both / pb},
        {"measure": "search sequences inside a single burst", "value": seq_in_one_burst},
    ])
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "search_bursts_vs_sequences.csv", index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


# ---------------------------------------------------------------- facets
def facets_part(model="jina_img", run="k10"):
    """Per-photo filter fields. Duplicates are removed with the search's exposure sequences (finer
    than our bursts): each sequence keeps its clearest frame that is not low-signal."""
    meta = pd.read_csv(PROC / "metadata.csv")[["row", "nasa_id", "quality"]]
    cl = pd.read_csv(TAB / f"clusters_{model}_{run}.csv")[["row", "kmeans"]]
    zs = pd.read_csv(TAB / "zeroshot_jina_joint.csv")[["row", "zs_pred"]]
    seq = pd.read_csv(PROC / "search_sequences.csv")[["nasa_id", "sequence_id", "clarity"]]
    df = meta.merge(cl, on="row").merge(zs, on="row").merge(seq, on="nasa_id", how="left")
    names_file = TAB / f"cluster_auto_names_{model}_{run}.csv"
    names = pd.read_csv(names_file).set_index("cluster")["auto_name"] if names_file.exists() else {}
    df["cluster_name"] = df["kmeans"].map(names).fillna(df["kmeans"].astype(str))
    df = df.rename(columns={"kmeans": "cluster", "zs_pred": "scene"})
    df["rank"] = df["clarity"].fillna(0) + np.where(df["quality"] != "low_signal", 1e6, 0)
    best = df[df["sequence_id"].notna()].sort_values("rank").groupby("sequence_id").tail(1)["row"]
    df["representative"] = df["sequence_id"].isna() | df["row"].isin(best)
    df["sequence_id"] = df["sequence_id"].astype("Int64")
    cols = ["nasa_id", "cluster", "cluster_name", "scene", "quality", "sequence_id", "representative"]
    df[cols].to_csv(PROC / "search_facets.csv", index=False)
    print(f"search_facets.csv: {len(df)} images, {df['representative'].sum()} after sequence dedup, "
          f"{(df['quality'] == 'low_signal').sum()} flagged low-signal")


# ---------------------------------------------------------------- zero-shot tags from Jina joint
def zeroshot_part():
    """Scene tag per photo = class query closest to its joint vector; same file format as
    05_mine.py --parts zeroshot, so 05/08 can use --scene-source zeroshot_jina_joint."""
    cls = list(prompts())
    q = np.load(PROC / "jina_queries.npz")
    assert list(q["classes"]) == cls
    S = np.load(EMB / "emb_jina_joint.npy") @ q["queries"].T
    ids = pd.read_csv(EMB / "ids.csv")
    out = pd.DataFrame({"row": np.arange(len(S)), "nasa_id": ids["nasa_id"], "zs_pred": np.array(cls)[S.argmax(1)]})
    for j, c in enumerate(cls):
        out[f"sim_{c}"] = S[:, j].round(4)
    out.to_csv(TAB / "zeroshot_jina_joint.csv", index=False)
    print("zeroshot_jina_joint.csv:", out["zs_pred"].value_counts().to_dict())


# ---------------------------------------------------------------- queries
def queries_part():
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QUERY_MODEL, revision=QUERY_REVISION, trust_remote_code=True)
    model = AutoModel.from_pretrained(QUERY_MODEL, revision=QUERY_REVISION, trust_remote_code=True,
                                      torch_dtype=torch.float32).eval()
    P = prompts()
    texts = [(c, t) for c, ts in P.items() for t in ts]
    vecs = []
    with torch.no_grad():
        for _, t in texts:
            inp = tok("Query: " + t, return_tensors="pt", add_special_tokens=True)
            h = model(**inp).last_hidden_state[0, -1].float().numpy()      # last token, as in query.js
            vecs.append(h / np.linalg.norm(h))
    V = np.stack(vecs)
    cls = list(P)
    Q = np.stack([V[[i for i, (c, _) in enumerate(texts) if c == k]].mean(0) for k in cls])
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    np.savez(PROC / "jina_queries.npz", classes=np.array(cls), queries=Q, prompts=np.array([t for _, t in texts]))
    print(f"jina_queries.npz: {Q.shape}")


# ---------------------------------------------------------------- search
def scores_for(method):
    """(n_images x n_classes) text-image similarity, classes in PROMPTS order."""
    cls = list(prompts())
    if method in ("siglip", "clip"):
        z = pd.read_csv(TAB / f"zeroshot_{method}.csv").sort_values("row")
        return z[[f"sim_{c}" for c in cls]].to_numpy()
    q = np.load(PROC / "jina_queries.npz")
    assert list(q["classes"]) == cls
    return np.load(EMB / f"emb_{method}.npy") @ q["queries"].T


def average_precision(rel):
    hits = np.cumsum(rel)
    return (hits / np.arange(1, len(rel) + 1))[rel.astype(bool)].mean() if rel.sum() else np.nan


def search_part(n_boot=1000):
    cls = list(prompts())
    gt = hand_labels()
    methods = ["siglip", "clip"] + ([m for m in INDEXES if (EMB / f"emb_{m}.npy").exists()]
                                    if (PROC / "jina_queries.npz").exists() else [])
    if len(methods) == 2:
        print("note: no jina_queries.npz yet - run --parts queries first; evaluating SigLIP and CLIP only")
    facets = pd.read_csv(PROC / "search_facets.csv")
    meta = pd.read_csv(PROC / "metadata.csv")[["row", "nasa_id"]]
    facets = meta.merge(facets, on="nasa_id").sort_values("row").reset_index(drop=True)
    y = gt["label"].to_numpy()
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(gt), len(gt)) for _ in range(n_boot)]

    per_class, overall, full = [], [], []
    for m in methods:
        S = scores_for(m)
        Sl = S[gt["row"].to_numpy()]
        aps = {}
        for j, c in enumerate(cls):
            if not (y == c).sum():
                continue
            order = np.argsort(-Sl[:, j])
            rel = (y[order] == c).astype(int)
            aps[c] = average_precision(rel)
            per_class.append({"method": m, "class": c, "positives": int(rel.sum()),
                              "AP": aps[c], "P@10": rel[:10].mean()})
        pred = np.array(cls)[Sl.argmax(1)]
        acc = (pred == y).mean()

        def mean_ap(idx):
            yy, ss = y[idx], Sl[idx]
            v = [average_precision((yy[np.argsort(-ss[:, j])] == c).astype(int)) for j, c in enumerate(cls)
                 if (yy == c).sum()]
            return np.nanmean(v)
        bs = np.array([mean_ap(i) for i in boots])
        overall.append({"method": m, "mAP": np.nanmean(list(aps.values())),
                        "mAP_lo": np.percentile(bs, 2.5), "mAP_hi": np.percentile(bs, 97.5),
                        "mean_P@10": np.mean([r["P@10"] for r in per_class if r["method"] == m]),
                        "zero_shot_acc": acc})

        # full collection: what a user sees in the top 10 for each class query
        keep = (facets["quality"] != "low_signal") & facets["representative"]   # "dark" kept: eclipses are dark
        for j, c in enumerate(cls):
            if c == "junk":
                continue
            for mode, mask in (("raw", np.ones(len(S), bool)), ("filtered", keep.to_numpy())):
                idx = np.where(mask)[0][np.argsort(-S[mask, j])[:10]]
                top = facets.iloc[idx]
                seqs = top["sequence_id"].dropna()
                full.append({"method": m, "class": c, "mode": mode,
                             "low_signal_in_top10": (top["quality"] == "low_signal").sum(),
                             "distinct_shots_in_top10": seqs.nunique() + top["sequence_id"].isna().sum()})

    pc, ov, fu = pd.DataFrame(per_class), pd.DataFrame(overall), pd.DataFrame(full)
    pc.to_csv(TAB / "search_eval_per_class.csv", index=False)
    ov.to_csv(TAB / "search_eval.csv", index=False)
    fu.to_csv(TAB / "search_eval_full_collection.csv", index=False)
    fsum = fu.groupby(["method", "mode"])[["low_signal_in_top10", "distinct_shots_in_top10"]].mean().reset_index()

    lines = ["# Search evaluation", "",
             f"Text-to-image retrieval on {len(gt)} hand-labeled images, one averaged query per class "
             "(same prompts as zero-shot tagging). mAP with 95% bootstrap CI.", "",
             ov.to_markdown(index=False, floatfmt=".3f"), "",
             "## Per class (AP)", "",
             pc.pivot(index="class", columns="method", values="AP").to_markdown(floatfmt=".3f"), "",
             "## Full collection, top 10 per class query (mean over 7 classes)", "",
             "raw = plain ranking; filtered = low-signal frames removed and one frame per exposure sequence.", "",
             fsum.to_markdown(index=False, floatfmt=".1f")]
    (ROOT / "results" / "search_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- route (idea A)
def centroids(X, labels, k):
    C = np.stack([X[labels == c].mean(0) for c in range(k)])
    return C / np.linalg.norm(C, axis=1, keepdims=True)


def route_part(cluster_model="jina_img", run="k10", n_random=20):
    """Cluster-routed search: score the query against the cluster centroids, then rank only the
    photos in the p best clusters. Compared with full search and with random groups of equal sizes."""
    cls = list(prompts())
    q = np.load(PROC / "jina_queries.npz")["queries"]
    lab = pd.read_csv(TAB / f"clusters_{cluster_model}_{run}.csv").sort_values("row")["kmeans"].to_numpy()
    k = lab.max() + 1
    gt = hand_labels()
    rows, y = gt["row"].to_numpy(), gt["label"].to_numpy()
    rng = np.random.default_rng(0)
    rand_labels = [rng.permutation(lab) for _ in range(n_random)]     # same group sizes, no structure

    def evaluate(S, groups, C_of, p):
        """mAP on labeled images, share of photos scored, overlap with the full top 10 (all photos)."""
        aps, scored, overlap = [], [], []
        for j, c in enumerate(cls):
            probe = np.argsort(-(C_of @ q[j]))[:p]
            inside = np.isin(groups, probe)
            s = np.where(inside, S[:, j], -np.inf)
            sl = s[rows]
            if (y == c).sum():
                order = np.lexsort((-S[rows, j], -sl))          # unprobed photos go last
                aps.append(average_precision((y[order] == c).astype(int)))
            scored.append(inside.mean())
            if c != "junk":
                full10 = set(np.argsort(-S[:, j])[:10])
                overlap.append(len(full10 & set(np.argsort(-s)[:10])) / 10)
        return np.nanmean(aps), np.mean(scored), np.mean(overlap)

    out = []
    for index in ("jina_joint", "jina_img"):
        X = np.load(EMB / f"emb_{index}.npy")
        S = X @ q.T
        C = centroids(X, lab, k)
        CR = [centroids(X, r, k) for r in rand_labels]
        full_map = evaluate(S, lab, C, k)[0]
        for p in range(1, k + 1):
            m, sc, ov = evaluate(S, lab, C, p)
            r = np.array([evaluate(S, rl, cr, p) for rl, cr in zip(rand_labels, CR)])
            out.append({"index": index, "clusters_probed": p, "photos_scored": sc,
                        "mAP": m, "mAP_share_of_full": m / full_map, "top10_overlap_with_full": ov,
                        "random_groups_mAP": r[:, 0].mean(), "random_groups_top10_overlap": r[:, 2].mean()})
    res = pd.DataFrame(out)

    # bootstrap CI of the mAP gain over full search (resampling the labeled photos)
    X = np.load(EMB / "emb_jina_joint.npy")
    S, C = X @ q.T, centroids(X, lab, k)

    def map_on(idx, p):
        yy, rr = y[idx], rows[idx]
        v = []
        for j, c in enumerate(cls):
            if not (yy == c).sum():
                continue
            probe = np.argsort(-(C @ q[j]))[:p]
            s = np.where(np.isin(lab[rr], probe), S[rr, j], -np.inf)
            order = np.lexsort((-S[rr, j], -s))
            v.append(average_precision((yy[order] == c).astype(int)))
        return np.nanmean(v)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
    for p in (1, 2, 3):
        d = np.array([map_on(b, p) - map_on(b, k) for b in boots])
        i = (res["index"] == "jina_joint") & (res["clusters_probed"] == p)
        res.loc[i, "gain_vs_full_lo"], res.loc[i, "gain_vs_full_hi"] = np.percentile(d, [2.5, 97.5])
    res.to_csv(TAB / "search_routing.csv", index=False)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return res


# ---------------------------------------------------------------- name (idea B)
def name_part(cluster_model="jina_img", run="k10", n_tags=3):
    """Name each cluster without a person: (1) its most distinctive annotation tags (class-based
    TF-IDF over the visual tags), (2) the scene class whose text query is closest to the cluster's
    centroid in the joint image+text space. Checked against the hand labels."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    cls = list(prompts())
    q = np.load(PROC / "jina_queries.npz")["queries"]
    meta = pd.read_csv(PROC / "metadata.csv").sort_values("row")
    lab = pd.read_csv(TAB / f"clusters_{cluster_model}_{run}.csv").sort_values("row")["kmeans"].to_numpy()
    k = lab.max() + 1

    # (1) distinctive tags: tag frequency in the cluster x log(k / number of clusters using the tag)
    tags = meta["visual_tags"].fillna("").map(
        lambda t: {x.strip().removeprefix("visual:") for x in t.split("|") if x.strip()})
    counts = [pd.Series([t for ts in tags[lab == c] for t in ts]).value_counts() / (lab == c).sum()
              for c in range(k)]
    df = pd.concat(counts, axis=1, keys=range(k)).fillna(0)
    idf = np.log(k / (df > 0.05).sum(axis=1).clip(lower=1))
    tfidf = df.mul(idf, axis=0)

    # (2) closest class query to the cluster centroid
    J = np.load(EMB / "emb_jina_joint.npy")
    C = centroids(J, lab, k)
    auto_class = np.array(cls)[(C @ q.T).argmax(1)]

    gt = hand_labels()
    g = gt.assign(cluster=lab[gt["row"]])
    rows = []
    for c in range(k):
        h = g[g["cluster"] == c]["label"]
        rows.append({"cluster": c, "size": int((lab == c).sum()),
                     "auto_name": ", ".join(tfidf[c].round(6).reset_index().sort_values([c, "index"], ascending=[False, True])
                                             ["index"].iloc[:n_tags]),   # ties broken alphabetically
                     "auto_class": auto_class[c],
                     "hand_majority": h.mode().iloc[0] if len(h) else "",
                     "hand_majority_share": h.value_counts(normalize=True).iloc[0] if len(h) else np.nan,
                     "labeled": len(h)})
    names = pd.DataFrame(rows)
    names.to_csv(TAB / f"cluster_auto_names_{cluster_model}_{run}.csv", index=False)

    # image-level: give every photo its cluster's auto class, compare with per-photo zero-shot
    y = g["label"].to_numpy()
    via_cluster = auto_class[g["cluster"].to_numpy()]
    per_photo = np.array(cls)[(J[g["row"].to_numpy()] @ q.T).argmax(1)]
    acc = pd.DataFrame([
        {"method": "cluster then name (auto class of the photo's cluster)", "accuracy": (via_cluster == y).mean()},
        {"method": "per-photo zero-shot, Jina joint", "accuracy": (per_photo == y).mean()},
        {"method": "upper bound: majority hand label of the photo's cluster",
         "accuracy": (names.set_index("cluster").loc[g["cluster"], "hand_majority"].to_numpy() == y).mean()},
    ])
    acc.to_csv(TAB / f"cluster_auto_names_accuracy_{cluster_model}_{run}.csv", index=False)
    match = (names["auto_class"] == names["hand_majority"]).sum()
    print(names.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nauto class = majority hand label in {match} of {k} clusters")
    print(acc.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return names, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["import", "compare", "facets", "search"],
                    choices=["import", "compare", "facets", "queries", "zeroshot", "search", "route", "name"])
    ap.add_argument("--search-repo", type=Path, default=ROOT.parent / "artemis-ii-image-search")
    args = ap.parse_args()
    for p in args.parts:
        print(f"\n== {p} ==")
        if p == "import":
            import_part(args.search_repo)
        elif p == "compare":
            compare_part()
        elif p == "facets":
            facets_part()
        elif p == "queries":
            queries_part()
        elif p == "zeroshot":
            zeroshot_part()
        elif p == "search":
            search_part()
        elif p == "route":
            route_part()
        elif p == "name":
            name_part()


if __name__ == "__main__":
    main()
