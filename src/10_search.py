"""Bridge to the Artemis II image search (github.com/atalaydenknalbant/artemis-ii-image-search).

  import    read the search index (Jina v5 vectors, photo catalog, exposure sequences), check the
            SHA-256 sums in its manifest and align the rows to our ids.csv by NASA ID
              -> embeddings/emb_jina_img.npy    image only (Jina v5 Omni Small)
                 embeddings/emb_jina_text.npy   annotation text only (Jina v5 Text Small)
                 embeddings/emb_jina_joint.npy  image + annotation encoded together
                 data/processed/search_sequences.csv
  compare   our bursts (06_bursts.py) against the search's exposure sequences
  facets    per-image fields the search page can filter and group by
              -> data/processed/search_facets.csv
  queries   encode one query per scene class with Jina v5 Text Small, as the search page does
            ("Query: " prefix, last token, L2 norm). Needs torch + transformers and downloads
            about 1.2 GB once, so run it locally.   -> data/processed/jina_queries.npz
  search    text-to-image retrieval on the hand-labeled images: average precision and
            precision@10 per class, for SigLIP, CLIP and the three Jina indexes; zero-shot
            accuracy of each; and on the full collection, how many top-10 results are low-signal
            or repeats of one burst, before and after the facet filters
              -> results/tables/search_eval*.csv, results/search_summary.md

Usage
  git clone https://github.com/atalaydenknalbant/artemis-ii-image-search ../artemis-ii-image-search
  python src/10_search.py --parts import compare facets
  python src/04_cluster.py --models jina_img jina_text jina_joint --k 10
  python src/10_search.py --parts queries search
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

INDEXES = {"jina_img": "pixels", "jina_text": "annotations", "jina_joint": "joint"}
QUERY_MODEL = "jinaai/jina-embeddings-v5-text-small-retrieval"
QUERY_REVISION = "6856e76bb72982e58de0620458a4e8b3614da340"     # pinned in the search's models.lock.json
CLUSTER_NAMES = {0: "Telephoto lunar surface", 1: "Eclipse: corona and crescents", 2: "Crew and cabin",
                 3: "Noise and empty frames", 4: "Earthset over lunar limb", 5: "Earth during departure",
                 6: "Z9 wide-angle sequence", 7: "Faint mixed dark scenes", 8: "Whole Moon from a distance",
                 9: "Moon disk and limb, mid zoom"}           # clip k10, same as 08_paper.py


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
def facets_part(model="clip", run="k10"):
    meta = pd.read_csv(PROC / "metadata.csv")[["row", "nasa_id", "quality", "q_sharpness"]]
    cl = pd.read_csv(TAB / f"clusters_{model}_{run}.csv")[["row", "kmeans"]]
    zs = pd.read_csv(TAB / "zeroshot_siglip.csv")[["row", "zs_pred"]]
    b = pd.read_csv(PROC / "bursts.csv")[["row", "burst_id", "burst_size"]]
    df = meta.merge(cl, on="row").merge(zs, on="row").merge(b, on="row")
    df["cluster_name"] = df["kmeans"].map(CLUSTER_NAMES) if (model, run) == ("clip", "k10") else df["kmeans"].astype(str)
    df = df.rename(columns={"kmeans": "cluster", "zs_pred": "scene"})
    # one representative per burst: the sharpest frame that is not low-signal
    df["rank"] = df["q_sharpness"] + np.where(df["quality"] != "low_signal", 1e6, 0)
    best = df[df["burst_id"] >= 0].sort_values("rank").groupby("burst_id").tail(1)["row"]
    df["burst_representative"] = (df["burst_id"] < 0) | df["row"].isin(best)
    cols = ["nasa_id", "cluster", "cluster_name", "scene", "quality", "burst_id", "burst_size", "burst_representative"]
    df[cols].to_csv(PROC / "search_facets.csv", index=False)
    print(f"search_facets.csv: {len(df)} images, {df['burst_representative'].sum()} after burst dedup, "
          f"{(df['quality'] == 'low_signal').sum()} flagged low-signal")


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
        keep = (facets["quality"] != "low_signal") & facets["burst_representative"]   # "dark" kept: eclipses are dark
        for j, c in enumerate(cls):
            if c == "junk":
                continue
            for mode, mask in (("raw", np.ones(len(S), bool)), ("filtered", keep.to_numpy())):
                idx = np.where(mask)[0][np.argsort(-S[mask, j])[:10]]
                top = facets.iloc[idx]
                bursts = top.loc[top["burst_id"] >= 0, "burst_id"]
                full.append({"method": m, "class": c, "mode": mode,
                             "low_signal_in_top10": (top["quality"] == "low_signal").sum(),
                             "distinct_shots_in_top10": bursts.nunique() + (top["burst_id"] < 0).sum()})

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
             "raw = plain ranking; filtered = low-signal frames removed and one frame per burst.", "",
             fsum.to_markdown(index=False, floatfmt=".1f")]
    (ROOT / "results" / "search_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["import", "compare", "facets", "search"],
                    choices=["import", "compare", "facets", "queries", "search"])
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
        elif p == "search":
            search_part()


if __name__ == "__main__":
    main()
