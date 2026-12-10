"""Evaluation against the hand-labeled ground truth (labels/hand_labels.csv).

Reports
  clustering   purity, NMI, ARI of k-means and HDBSCAN, for every clusters_*.csv found
  zero-shot    accuracy and macro-F1 of zeroshot_<model>.csv (from 05_mine.py --parts zeroshot)
  weak labels  accuracy and macro-F1 of the colleague-derived suggested_class (LLM annotations)
  supervised   logistic regression on each embedding, stratified 5-fold CV (upper bound)
  quality      how well the low_signal flag finds frames you labeled junk

Outputs
  results/tables/eval_clustering.csv, eval_classification.csv, eval_quality.csv,
  results/tables/confusion_<method>.csv, results/eval_summary.md

Usage
  python src/07_evaluate.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix, f1_score,
                             normalized_mutual_info_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TAB = ROOT / "results" / "tables"
LAB = ROOT / "labels"
SEED = 0


def purity(y_true, y_pred):
    t = pd.crosstab(y_pred, y_true)
    return t.max(axis=1).sum() / t.values.sum()


def classification_row(method, y_true, y_pred, labels, weights=None):
    """accuracy_weighted reweights the stratified sample back to the full archive's class mix."""
    return dict(method=method, n=len(y_true),
                accuracy=round(accuracy_score(y_true, y_pred), 3),
                accuracy_weighted=round(accuracy_score(y_true, y_pred, sample_weight=weights), 3)
                if weights is not None else np.nan,
                macro_f1=round(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), 3))


def stratum_weights(df):
    """Inverse sampling probability per stratum (label_tool.py samples by suggested_class)."""
    s = LAB / "to_label.csv"
    if not s.exists():
        return None
    st = pd.read_csv(s)[["nasa_id", "stratum_size"]]
    d = df[["nasa_id", "suggested_class"]].merge(st, on="nasa_id", how="left")
    n_in_sample = d.groupby("suggested_class")["nasa_id"].transform("count")
    return (d["stratum_size"] / n_in_sample).fillna(1.0).values


def save_confusion(name, y_true, y_pred, labels):
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    cm.index.name = "true \\ predicted"
    cm.to_csv(TAB / f"confusion_{name}.csv")


def main():
    hand = pd.read_csv(LAB / "hand_labels.csv")
    hand = hand[hand["label"] != "skip"].drop_duplicates("nasa_id", keep="last")
    meta = pd.read_csv(PROC / "metadata.csv")
    gt = meta.merge(hand[["nasa_id", "label"]], on="nasa_id")
    labels = sorted(gt["label"].unique())
    print(f"{len(gt)} hand-labeled images, {len(labels)} classes:\n"
          + gt["label"].value_counts().to_string())

    # ---------------- clustering
    crow = []
    for f in sorted(TAB.glob("clusters_*_*.csv")):
        run = f.stem.replace("clusters_", "")        # e.g. clip_k10
        d = gt.merge(pd.read_csv(f)[["row", "kmeans", "hdbscan"]], on="row")
        if d.empty:
            continue
        hd = d[d["hdbscan"] != -1]
        crow.append(dict(run=run, n=len(d), k=d["kmeans"].nunique(),
                         kmeans_purity=round(purity(d.label, d.kmeans), 3),
                         kmeans_nmi=round(normalized_mutual_info_score(d.label, d.kmeans), 3),
                         kmeans_ari=round(adjusted_rand_score(d.label, d.kmeans), 3),
                         hdbscan_clusters=hd["hdbscan"].nunique(),
                         hdbscan_noise_share=round(1 - len(hd) / len(d), 3),
                         hdbscan_purity_nonnoise=round(purity(hd.label, hd.hdbscan), 3) if len(hd) else np.nan,
                         hdbscan_nmi_nonnoise=round(normalized_mutual_info_score(hd.label, hd.hdbscan), 3) if len(hd) else np.nan))
    clus = pd.DataFrame(crow)
    clus.to_csv(TAB / "eval_clustering.csv", index=False)

    # ---------------- classification-style methods
    rows = []
    w = stratum_weights(gt)
    rows.append(classification_row("weak labels (colleague LLM annotations)", gt.label, gt.suggested_class, labels, w))
    save_confusion("weak_labels", gt.label, gt.suggested_class, labels)

    for model in ["jina_joint", "siglip", "clip"]:
        f = TAB / f"zeroshot_{model}.csv"
        if f.exists():
            d = gt.merge(pd.read_csv(f)[["row", "zs_pred"]], on="row")
            rows.append(classification_row(f"zero-shot {model}", d.label, d.zs_pred, labels, stratum_weights(d)))
            save_confusion(f"zeroshot_{model}", d.label, d.zs_pred, labels)

    counts = gt["label"].value_counts()
    keep = counts[counts >= 5].index           # stratified 5-fold needs >= 5 per class
    sup = gt[gt["label"].isin(keep)]
    dropped = sorted(set(labels) - set(keep))
    for model in ["jina_img", "siglip", "clip", "dinov2"]:
        f = PROC / "embeddings" / f"emb_{model}.npy"
        if not f.exists():
            continue
        X = np.load(f)[sup["row"].values]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
        pred = cross_val_predict(clf, X, sup["label"], cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
        r = classification_row(f"logistic regression {model} (5-fold CV)", sup.label, pred, sorted(keep))
        r["note"] = f"classes with <5 examples left out: {', '.join(dropped)}" if dropped else ""
        rows.append(r)
        save_confusion(f"logreg_{model}", sup.label, pred, sorted(keep))
    cls = pd.DataFrame(rows)
    cls.to_csv(TAB / "eval_classification.csv", index=False)

    # ---------------- quality flag vs hand label "junk"
    q = pd.DataFrame()
    if "junk" in labels:
        flag = gt["quality"] == "low_signal"
        junk = gt["label"] == "junk"
        tp = int((flag & junk).sum())
        q = pd.DataFrame([dict(flagged=int(flag.sum()), labeled_junk=int(junk.sum()), true_positives=tp,
                               precision=round(tp / flag.sum(), 3) if flag.sum() else np.nan,
                               recall=round(tp / junk.sum(), 3) if junk.sum() else np.nan)])
        q.to_csv(TAB / "eval_quality.csv", index=False)
        print("\nlow_signal flag vs hand-labeled junk (what else was flagged):\n"
              + gt.loc[flag, "label"].value_counts().to_string())

    md = ["# Evaluation summary", "", f"Hand-labeled images: {len(gt)}", "",
          "## Clustering", clus.to_markdown(index=False) if len(clus) else "(no clusters_*.csv)", "",
          "## Classification", cls.to_markdown(index=False), ""]
    if len(q):
        md += ["## low_signal flag vs hand-labeled junk", q.to_markdown(index=False), ""]
    (ROOT / "results" / "eval_summary.md").write_text("\n".join(md))
    print("\n== clustering\n" + clus.to_string(index=False))
    print("\n== classification\n" + cls.to_string(index=False))
    if len(q):
        print("\n== quality flag\n" + q.to_string(index=False))
    print("\nSaved results/tables/eval_*.csv, confusion_*.csv and results/eval_summary.md")


if __name__ == "__main__":
    main()
