"""Pattern mining on clusters + metadata (RQ1, RQ2, RQ4).

Three parts, each can run on its own:
  profile    per-cluster metadata profile + statistical tests (chi-square, Kruskal-Wallis)
  zeroshot   zero-shot scene tags from SigLIP / CLIP text prompts (needs torch + transformers)
  rules      association rules (Apriori, own implementation) on scene + camera-setting items

The "scene=" items in the rules come from Jina joint zero-shot tags by default (65% accurate against the
hand labels, vs 62% for the colleague's LLM tags); --scene-source suggested uses the LLM tags.

Inputs
  data/processed/metadata.csv, results/tables/clusters_<model>_<run>.csv (from 04_cluster.py),
  results/tables/zeroshot_<model>.csv, data/processed/embeddings/
Outputs (<tag> = <model>_<run>)
  results/tables/profile_<tag>.csv, tests_<tag>.csv
  results/tables/zeroshot_<model>.csv
  results/tables/rules_all_<tag>.csv, rules_scene_to_settings_<tag>.csv

Usage
  python src/05_mine.py --parts zeroshot                 # zero-shot tags (once; CPU is fine)
  python src/05_mine.py --model clip --run k10           # profile + rules for that clustering run
  python src/05_mine.py --model clip --run k10 --scene-source suggested
"""

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TAB = ROOT / "results" / "tables"

# Zero-shot prompts: several phrasings per class, averaged. "other" has no prompt.
PROMPTS = {
    "moon_disk": ["a photo of the whole Moon", "the full lunar disk in space", "a gibbous Moon seen from a spacecraft"],
    "moon_closeup": ["a close-up photo of the lunar surface with craters", "cratered terrain on the Moon",
                     "a telephoto view of lunar craters and plains"],
    "moon_limb_terminator": ["the curved edge of the Moon against black space", "the lunar terminator between day and night",
                             "a thin crescent Moon"],
    "earth": ["a photo of planet Earth from space", "a crescent Earth with clouds", "Earth rising over the lunar horizon"],
    "eclipse": ["a solar eclipse with the Sun's corona behind the Moon", "a dark Moon silhouette with a glowing ring",
                "the solar corona during an eclipse"],
    "star_field": ["stars and planets in a black sky", "a star field in space", "bright points of light on black background"],
    "cabin_crew": ["astronauts inside a spacecraft cabin", "the interior of the Orion capsule", "a crew member in a spacecraft"],
    "junk": ["a black image with random sensor noise", "an empty dark frame with grain", "a blurry overexposed photo with no subject"],
}
TEXT_MODELS = {"siglip": "google/siglip-base-patch16-224", "clip": "openai/clip-vit-base-patch16"}


def load(model, run):
    meta = pd.read_csv(PROC / "metadata.csv")
    f = TAB / f"clusters_{model}_{run}.csv"
    if not f.exists():
        raise SystemExit(f"{f.relative_to(ROOT)} not found - run 04_cluster.py for this run first.")
    cl = pd.read_csv(f)[["row", "kmeans", "hdbscan"]]
    return meta.merge(cl, on="row", how="inner")


def scene_labels(df, source):
    """Scene label per image: zero-shot prediction (default) or the colleague-derived suggested_class."""
    if source == "suggested":
        return df["suggested_class"]
    f = TAB / f"zeroshot_{source.replace('zeroshot_', '')}.csv"
    if not f.exists():
        raise SystemExit(f"{f.relative_to(ROOT)} not found - run: python src/05_mine.py --parts zeroshot")
    z = pd.read_csv(f)[["row", "zs_pred"]]
    return df[["row"]].merge(z, on="row", how="left")["zs_pred"].values


# ---------------------------------------------------------------- profiling
def activity_group(a):
    """'12_Orientale Basin (2/2)' -> 'Orientale Basin'; 'h_Observation Break' -> 'Observation Break'."""
    if not isinstance(a, str):
        return "none"
    a = re.sub(r"^\w{1,2}_", "", a)
    return re.sub(r"\s*\(\d/\d\)$", "", a).strip()


def cramers_v(table):
    chi2 = chi2_contingency(table)[0]
    n = table.values.sum()
    r, k = table.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))


def profile(model, run, scene_source):
    df = load(model, run)
    df["activity_group"] = df["activity"].map(activity_group)
    top_act = df["activity_group"].value_counts().index[:10]
    df["activity_top"] = df["activity_group"].where(df["activity_group"].isin(top_act), "other")

    rows = []
    for c, d in df.groupby("kmeans"):
        rows.append(dict(
            kmeans=c, size=len(d),
            focal_median=d.focal_length_mm.median(),
            exposure_median_s=d.exposure_seconds.median(),
            iso_median=d.iso.median(),
            z9_share=round((d.camera_key == "nikon_z9").mean(), 3),
            flight_day_mode=int(d.flight_day.mode().iloc[0]),
            fd6_share=round((d.flight_day == 6).mean(), 3),
            top_activity=d.activity_group.value_counts().index[0],
            top_suggested=d.suggested_class.value_counts().index[0],
            top_suggested_share=round(d.suggested_class.value_counts(normalize=True).iloc[0], 3),
            low_signal_share=round((d.quality == "low_signal").mean(), 3),
        ))
    prof = pd.DataFrame(rows)
    if scene_source != "suggested":
        df["scene"] = scene_labels(df, scene_source)
        top = df.groupby("kmeans")["scene"].agg(lambda s: s.value_counts().index[0])
        share = df.groupby("kmeans")["scene"].agg(lambda s: round(s.value_counts(normalize=True).iloc[0], 3))
        prof[f"top_{scene_source}"] = prof["kmeans"].map(top)
        prof[f"top_{scene_source}_share"] = prof["kmeans"].map(share)
    prof.to_csv(TAB / f"profile_{model}_{run}.csv", index=False)

    tests = []
    for col in ["camera_key", "flight_day", "activity_top", "quality"]:
        t = pd.crosstab(df["kmeans"], df[col])
        chi2, p, dof, _ = chi2_contingency(t)
        tests.append(dict(variable=col, test="chi-square", statistic=round(chi2, 1), dof=dof,
                          p_value=p, effect_size=round(cramers_v(t), 3), effect="Cramer's V"))
    for col in ["focal_length_mm", "exposure_seconds", "iso"]:
        groups = [g[col].dropna().values for _, g in df.groupby("kmeans")]
        h, p = kruskal(*groups)
        eps2 = (h - len(groups) + 1) / (len(df) - len(groups))
        tests.append(dict(variable=col, test="Kruskal-Wallis", statistic=round(h, 1), dof=len(groups) - 1,
                          p_value=p, effect_size=round(eps2, 3), effect="epsilon squared"))
    tests = pd.DataFrame(tests)
    tests.to_csv(TAB / f"tests_{model}_{run}.csv", index=False)
    print(f"\n== profile ({model}_{run})\n" + prof.to_string(index=False))
    print("\n== tests (cluster vs metadata)\n" + tests.to_string(index=False))


# ---------------------------------------------------------------- zero-shot
def zeroshot(model):
    import torch
    from transformers import AutoModel, AutoTokenizer

    hf_id = TEXT_MODELS[model]
    tok = AutoTokenizer.from_pretrained(hf_id)
    net = AutoModel.from_pretrained(hf_id).eval()
    classes = list(PROMPTS)
    vecs = []
    with torch.inference_mode():
        for c in classes:
            pad = "max_length" if model == "siglip" else True   # SigLIP was trained with max_length padding
            inp = tok(PROMPTS[c], padding=pad, truncation=True, return_tensors="pt")
            out = net.get_text_features(**inp)
            out = out if torch.is_tensor(out) else out.pooler_output
            out = torch.nn.functional.normalize(out.float(), dim=-1).mean(0)
            vecs.append(torch.nn.functional.normalize(out, dim=0).numpy())
    T = np.stack(vecs)                                       # classes x d
    X = np.load(PROC / "embeddings" / f"emb_{model}.npy")    # images x d, already L2-normalized
    S = X @ T.T
    meta = pd.read_csv(PROC / "metadata.csv")[["row", "nasa_id"]]
    out = meta.copy()
    out["zs_pred"] = np.array(classes)[S.argmax(1)]
    for j, c in enumerate(classes):
        out[f"sim_{c}"] = S[:, j].round(4)
    out.to_csv(TAB / f"zeroshot_{model}.csv", index=False)
    print(f"\n== zero-shot ({model})\n" + out["zs_pred"].value_counts().to_string())


# ---------------------------------------------------------------- association rules
def bin_focal(f):
    return None if pd.isna(f) else "focal<50" if f < 50 else "focal50-99" if f < 100 else \
        "focal100-199" if f < 200 else "focal200-299" if f < 300 else "focal>=300"


def bin_exposure(e):
    return None if pd.isna(e) else "exp<=1/1000s" if e <= 1e-3 else "exp1/1000-1/100s" if e <= 1e-2 else \
        "exp1/100-1/10s" if e <= 0.1 else "exp>1/10s"


def bin_iso(i):
    return None if pd.isna(i) else "iso<=400" if i <= 400 else "iso401-1600" if i <= 1600 else \
        "iso1601-6400" if i <= 6400 else "iso>6400"


SCENE_PREFIXES = ("cluster=", "scene=")
SETTING_PREFIXES = ("focal", "exp", "iso", "camera=")


def transactions(model, run, scene_source):
    df = load(model, run)
    items = pd.DataFrame({
        "cluster": "cluster=" + df["kmeans"].astype(str),
        "scene": "scene=" + pd.Series(scene_labels(df, scene_source), index=df.index).astype(str),
        "focal": df["focal_length_mm"].map(bin_focal),
        "exposure": df["exposure_seconds"].map(bin_exposure),
        "iso": df["iso"].map(bin_iso),
        "camera": "camera=" + df["camera_key"].astype(str),
        "day": "fd=" + df["flight_day"].astype(str),
        "activity": "activity=" + df["activity"].map(activity_group),
        "quality": "quality=" + df["quality"],
    })
    return [set(v for v in row if isinstance(v, str)) for row in items.itertuples(index=False)]


def apriori(trans, min_support, max_len=3):
    """Level-wise Apriori on a boolean item matrix. Returns {frozenset(items): support}."""
    vocab = sorted(set().union(*trans))
    idx = {it: j for j, it in enumerate(vocab)}
    B = np.zeros((len(trans), len(vocab)), dtype=bool)
    for i, t in enumerate(trans):
        B[i, [idx[x] for x in t]] = True
    n = len(trans)
    sup1 = B.mean(0)
    freq = {frozenset([vocab[j]]): sup1[j] for j in np.where(sup1 >= min_support)[0]}
    level = [tuple([j]) for j in np.where(sup1 >= min_support)[0]]
    for size in range(2, max_len + 1):
        cand = set()
        for a, b in combinations(level, 2):
            u = tuple(sorted(set(a) | set(b)))
            if len(u) == size and all(tuple(sorted(s)) in set(level) for s in combinations(u, size - 1)):
                cand.add(u)
        level = []
        for c in cand:
            s = B[:, list(c)].all(1).sum() / n
            if s >= min_support:
                freq[frozenset(vocab[j] for j in c)] = s
                level.append(c)
        if not level:
            break
    return freq


def rules(model, run, scene_source, min_support, min_conf, min_lift):
    trans = transactions(model, run, scene_source)
    freq = apriori(trans, min_support)
    out = []
    for items, s in freq.items():
        if len(items) < 2:
            continue
        for r in range(1, len(items)):
            for ante in combinations(sorted(items), r):
                ante = frozenset(ante)
                cons = items - ante
                conf = s / freq[ante]
                lift = conf / freq[cons]
                if conf >= min_conf and lift >= min_lift:
                    out.append(dict(antecedent=" & ".join(sorted(ante)), consequent=" & ".join(sorted(cons)),
                                    support=round(s, 4), confidence=round(conf, 3), lift=round(lift, 2),
                                    n=int(round(s * len(trans)))))
    res = pd.DataFrame(out).sort_values(["lift", "support"], ascending=False)
    res.to_csv(TAB / f"rules_all_{model}_{run}.csv", index=False)

    def only(text, prefixes):
        return all(p.strip().startswith(prefixes) for p in text.split("&"))
    focus = res[res.antecedent.map(lambda a: only(a, SCENE_PREFIXES)) &
                res.consequent.map(lambda c: only(c, SETTING_PREFIXES))]
    focus.to_csv(TAB / f"rules_scene_to_settings_{model}_{run}.csv", index=False)
    print(f"\n== association rules ({model}_{run}, scene items from {scene_source}): "
          f"{len(freq)} frequent itemsets, {len(res)} rules "
          f"(support>={min_support}, confidence>={min_conf}, lift>={min_lift})")
    print("Top scene -> camera-setting rules:\n" + focus.head(15).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["profile", "rules"],
                    choices=["profile", "zeroshot", "rules"])
    ap.add_argument("--model", default="jina_img", help="which clustering to profile / mine")
    ap.add_argument("--run", default="k10", help="clustering run name from 04_cluster.py, e.g. k10, auto, k10_nolow")
    ap.add_argument("--scene-source", default="zeroshot_jina_joint",
                    choices=["zeroshot_jina_joint", "zeroshot_siglip", "zeroshot_clip", "suggested"],
                    help="where the scene= items in the rules come from")
    ap.add_argument("--min-support", type=float, default=0.02)
    ap.add_argument("--min-confidence", type=float, default=0.6)
    ap.add_argument("--min-lift", type=float, default=1.2)
    args = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)

    if "zeroshot" in args.parts:
        for m in TEXT_MODELS:
            zeroshot(m)
    if "profile" in args.parts:
        profile(args.model, args.run, args.scene_source)
    if "rules" in args.parts:
        rules(args.model, args.run, args.scene_source, args.min_support, args.min_confidence, args.min_lift)


if __name__ == "__main__":
    main()
