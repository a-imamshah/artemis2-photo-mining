"""Build the per-image metadata table.

Joins three sources, one row per crew-camera image, in the same order as the embeddings:
  data/raw/manifest.csv                          download manifest (thumbnail paths)
  data/processed/embeddings/ids.csv              row order of the embedding arrays
  data/external/artemis2_image_annotations.csv   colleague's table: camera settings + LLM annotations

Adds
  - image-quality features computed from the thumbnails, and a quality flag
  - a weak "suggested_class" derived from the colleague's annotations (NOT ground truth)

Output
  data/processed/metadata.csv
  results/figures/quality_hist.png, results/figures/quality_snr_{below,above}_cut.jpg

Usage
  python src/02_prepare.py              # build metadata.csv
  python src/02_prepare.py --verify 20  # also spot-check 20 rows against NASA's PDS labels
"""

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
EXT = ROOT / "data" / "external" / "artemis2_image_annotations.csv"
FIG = ROOT / "results" / "figures"

PDS_BASE = "https://d1ejlg980osaur.cloudfront.net/archive/artemis/artemis2/artemis2_crew_camera/"

CLASSES = ["moon_disk", "moon_closeup", "moon_limb_terminator", "earth", "eclipse",
           "star_field", "cabin_crew", "junk", "other"]

# Quality thresholds. Brightness alone cannot separate faint real content (eclipse rings,
# thin crescents) from sensor noise, so "low_signal" uses a structure-based signal-to-noise
# ratio: brightest 8x8 block above the background, divided by the pixel-to-pixel noise.
# Frames are flagged, never deleted. Check results/figures/quality_* and adjust if needed.
SNR_LOW = 2.0         # below this -> low_signal (mostly noise, but can include faint content)
MEAN_DARK = 0.05      # mean grayscale below this -> dark (e.g. eclipse, night side, star field)
SHARP_QUANTILE = 0.05 # lowest 5% sharpness among the other frames -> low_sharpness

ANNOTATION_COLS = ["image_id", "capture_utc", "focal_length_mm", "exposure_seconds", "iso",
                   "f_number", "camera_key", "camera_serial", "activity", "visible_bodies",
                   "named_lunar_features", "primary_targets", "visual_tags", "visual_detail_limit"]


# ---------------------------------------------------------------- weak labels
def has(text, *words):
    return any(w in text for w in words)


def suggest_class(tags, bodies):
    """Rule-based mapping of the colleague's LLM tags to our classes. Weak label only."""
    t = str(tags).lower() if isinstance(tags, str) else ""
    b = str(bodies) if isinstance(bodies, str) else ""
    no_body = b == ""
    if no_body and has(t, "dark field", "sensor grain", "faint field", "sensor specks"):
        return "junk"
    if no_body and has(t, "orion cabin", "orion interior", "crew in cabin", "astronaut", "spacecraft cabin"):
        return "cabin_crew"
    if has(t, "solar eclipse", "corona"):
        return "eclipse"
    if "Earth" in b:
        return "earth"
    if "Moon" in b:
        if has(t, "whole moon", "full moon", "gibbous", "lunar disk"):
            return "moon_disk"
        if has(t, "close view"):
            return "moon_closeup"
        if has(t, "terminator", "limb", "crescent"):
            return "moon_limb_terminator"
        return "moon_closeup"
    if has(b, "Venus", "Saturn", "Mars", "Mercury") or has(t, "star field"):
        return "star_field"
    return "other"


# ---------------------------------------------------------------- image quality
def quality_features(path, k=8):
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    lap = (g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1])
    dx = np.abs(np.diff(g, axis=1))
    h, w = (g.shape[0] // k) * k, (g.shape[1] // k) * k
    blocks = g[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    noise = np.median(dx) + dx.mean()
    return dict(
        q_mean=float(g.mean()),
        q_p99=float(np.percentile(g, 99)),
        q_bright_frac=float((g > 0.15).mean()),
        q_sharpness=float(lap.var()),
        q_noise=float(dx.mean()),
        q_snr=float((blocks.max() - np.median(blocks)) / (noise + 2 / 255)),
    )


def quality_flag(row):
    if row.q_snr < SNR_LOW:
        return "low_signal"
    if row.q_mean < MEAN_DARK:
        return "dark"
    return "ok"


def save_quality_figures(meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    from PIL import ImageOps

    FIG.mkdir(parents=True, exist_ok=True)
    cols = ["q_mean", "q_snr", "q_bright_frac", "q_sharpness", "q_noise"]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3))
    for ax, c in zip(axes, cols):
        vals = np.log10(meta[c] + 1e-3) if c == "q_snr" else meta[c]
        ax.hist(vals, bins=80)
        ax.set_title("log10 q_snr" if c == "q_snr" else c)
        ax.set_yscale("log")
    axes[1].axvline(np.log10(SNR_LOW), color="red", ls="--")
    axes[0].axvline(MEAN_DARK, color="red", ls="--")
    fig.tight_layout()
    fig.savefig(FIG / "quality_hist.png", dpi=120)
    plt.close(fig)

    # contact sheets (contrast-stretched) to check the low_signal threshold by eye:
    # just below and just above the cut
    tile, ncol = 128, 8
    for name, df in [("below", meta[meta.q_snr < SNR_LOW]), ("above", meta[meta.q_snr >= SNR_LOW])]:
        df = df.iloc[(df["q_snr"] - SNR_LOW).abs().argsort()[:48]]
        sheet = Image.new("RGB", (tile * ncol, tile * ((len(df) + ncol - 1) // ncol)))
        for i, p in enumerate(df["thumb"]):
            im = ImageOps.autocontrast(Image.open(RAW / p).convert("RGB"), cutoff=0.5)
            im.thumbnail((tile, tile))
            sheet.paste(im, ((i % ncol) * tile, (i // ncol) * tile))
        sheet.save(FIG / f"quality_snr_{name}_cut.jpg", quality=90)


# ---------------------------------------------------------------- NASA spot-check
def to_number(text):
    """'1/1600' -> 0.000625, '80 mm' -> 80, 'f/8' -> 8; None if not numeric."""
    t = text.strip().lower().replace("mm", "").replace("f/", "").replace("sec", "").replace("s", "").strip()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", t)
    if m:
        return float(m.group(1)) / float(m.group(2))
    try:
        return float(t)
    except ValueError:
        return None


def verify_against_pds(meta, n):
    """Compare the colleague's camera settings with NASA's processed-product labels.

    For each setting, every label element whose name contains the keyword is a candidate; the
    setting counts as confirmed if any candidate's value equals the CSV value. All candidates are
    saved, so you can see which PDS fields hold the values."""
    import requests

    keys = {"focal": "focal_length_mm", "exposure": "exposure_seconds", "iso": "iso",
            "f_number": "f_number", "date_time": "capture_utc"}
    rows = meta.sample(n, random_state=0)
    out, cands = [], []
    for i, (_, r) in enumerate(rows.iterrows()):
        url = f"{PDS_BASE}data_processed/{r.fd}/{r.nasa_id}_{r.camera}_prc_{r.version}.xml"
        try:
            content = requests.get(url, timeout=60).content
            root = ET.fromstring(content)
        except Exception as e:
            print("  could not fetch", url, e)
            continue
        if i == 0:
            (PROC / "pds_example_label.xml").write_bytes(content)
        rec = {"nasa_id": r.nasa_id}
        for k, col in keys.items():
            found = [(el.tag.split("}")[-1], (el.text or "").strip()) for el in root.iter()
                     if k in el.tag.split("}")[-1].lower() and (el.text or "").strip()]
            cands += [dict(nasa_id=r.nasa_id, setting=k, element=t, value=v) for t, v in found]
            csv_val = r[col]
            if k == "date_time":
                ok = any(pd.to_datetime(v, utc=True, errors="coerce") == csv_val for _, v in found)
            else:
                ok = any(to_number(v) is not None and np.isclose(to_number(v), float(csv_val), rtol=1e-3)
                         for _, v in found)
            rec[f"{k}_csv"] = csv_val
            rec[f"{k}_confirmed"] = ok
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(PROC / "pds_spot_check.csv", index=False)
    pd.DataFrame(cands).to_csv(PROC / "pds_spot_check_candidates.csv", index=False)
    print(res.to_string(index=False))
    print("\nConfirmed share per setting:")
    print(res[[c for c in res if c.endswith("_confirmed")]].mean().round(2).to_string())
    print("\nSaved data/processed/pds_spot_check.csv, pds_spot_check_candidates.csv (all candidate "
          "PDS fields) and pds_example_label.xml (one full label).")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", type=int, default=0, help="spot-check N rows against NASA labels")
    args = ap.parse_args()

    ids = pd.read_csv(PROC / "embeddings" / "ids.csv")
    ids["fd"] = ids["flight_day"]
    ann = pd.read_csv(EXT, low_memory=False, encoding="utf-8-sig", usecols=ANNOTATION_COLS)
    ann["image_id"] = ann["image_id"].str.lower()

    meta = ids[["nasa_id", "camera", "version", "fd", "thumb"]].merge(
        ann, left_on="nasa_id", right_on="image_id", how="left", validate="one_to_one")
    missing = meta["image_id"].isna().sum()
    print(f"{len(meta)} images, {missing} without an annotation row")
    meta = meta.drop(columns="image_id")
    meta.insert(0, "row", range(len(meta)))   # row index in the embedding arrays

    meta["flight_day"] = meta["fd"].str[2:].astype(int)
    meta["capture_utc"] = pd.to_datetime(meta["capture_utc"], utc=True, errors="coerce")
    meta["suggested_class"] = [suggest_class(t, b) for t, b in zip(meta.visual_tags, meta.visible_bodies)]

    print("Computing image-quality features ...")
    q = pd.DataFrame([quality_features(RAW / p) for p in meta["thumb"]])
    meta = pd.concat([meta, q], axis=1)
    meta["quality"] = meta.apply(quality_flag, axis=1)
    visible = meta["quality"] != "low_signal"
    cut = meta.loc[visible, "q_sharpness"].quantile(SHARP_QUANTILE)
    meta["low_sharpness"] = visible & (meta["q_sharpness"] < cut)

    PROC.mkdir(parents=True, exist_ok=True)
    meta.to_csv(PROC / "metadata.csv", index=False)
    save_quality_figures(meta)

    print("\nquality:\n" + meta["quality"].value_counts().to_string())
    print(f"low_sharpness: {int(meta['low_sharpness'].sum())}")
    print("\nsuggested_class (weak, from LLM annotations):\n" + meta["suggested_class"].value_counts().to_string())
    print("\nquality x suggested_class:\n" + pd.crosstab(meta["suggested_class"], meta["quality"]).to_string())
    print("\nSaved data/processed/metadata.csv and results/figures/quality_*.")

    if args.verify:
        verify_against_pds(meta, args.verify)


if __name__ == "__main__":
    main()
