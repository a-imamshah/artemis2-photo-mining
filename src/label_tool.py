"""Hand-labeling tool for the evaluation set (ground truth).

First run draws a stratified random sample (by the weak suggested_class from 02_prepare,
at least 20 per class) and saves it to
labels/to_label.csv, so the sample is fixed and reproducible. Then it shows one thumbnail at a
time; you press a key to label it. Every key press is saved immediately to
labels/hand_labels.csv, so you can quit and continue later.

Keys
  1-9    class (see CLASSES below; the window title shows the mapping)
  s      skip (unsure / cannot tell)
  b      back to the previous image
  c      toggle contrast stretch (helps with dark frames)
  q      quit (progress is saved)

By default the colleague's suggested class is HIDDEN, to avoid anchoring bias: the hand labels
are later used to measure how accurate those LLM-derived labels are. Use --show-suggestion only
if you accept that bias (it is faster).

Usage
  python src/label_tool.py                 # label (default sample: 400 images)
  python src/label_tool.py --n 500         # different sample size (only before the first run)
  python src/label_tool.py --show-suggestion
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
LAB = ROOT / "labels"
SAMPLE = LAB / "to_label.csv"
OUT = LAB / "hand_labels.csv"

CLASSES = ["moon_disk", "moon_closeup", "moon_limb_terminator", "earth", "eclipse",
           "star_field", "cabin_crew", "junk", "other"]
HELP = "  ".join(f"{i + 1}={c}" for i, c in enumerate(CLASSES)) + "   s=skip b=back c=contrast q=quit"
SEED = 0


def draw_sample(n, min_per_group=20):
    """Stratified by the weak suggested_class, so rare scenes (cabin, star field) get enough
    examples. Proportional allocation with a floor; record the strata so results can be reweighted."""
    meta = pd.read_csv(PROC / "metadata.csv")
    df = meta[["row", "nasa_id", "thumb", "suggested_class"]]
    sizes = df["suggested_class"].value_counts()
    alloc = np.maximum(min_per_group, np.round(n * sizes / sizes.sum())).astype(int)
    parts = [df[df.suggested_class == c].sample(min(k, sizes[c]), random_state=SEED) for c, k in alloc.items()]
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample["stratum_size"] = sample["suggested_class"].map(sizes)
    LAB.mkdir(exist_ok=True)
    sample.to_csv(SAMPLE, index=False)
    print(f"Drew {len(sample)} images from {len(sizes)} strata -> {SAMPLE.relative_to(ROOT)}\n"
          + sample["suggested_class"].value_counts().to_string())
    return sample


def load_labels():
    if OUT.exists():
        return pd.read_csv(OUT)
    return pd.DataFrame(columns=["nasa_id", "label", "labeled_at"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--show-suggestion", action="store_true")
    args = ap.parse_args()

    import matplotlib.pyplot as plt
    for k in ["keymap.save", "keymap.quit", "keymap.back", "keymap.forward", "keymap.pan",
              "keymap.zoom", "keymap.home", "keymap.grid", "keymap.yscale", "keymap.xscale",
              "keymap.fullscreen", "keymap.copy"]:
        if k in plt.rcParams:
            plt.rcParams[k] = []

    sample = pd.read_csv(SAMPLE) if SAMPLE.exists() else draw_sample(args.n)
    labels = load_labels()
    done = set(labels["nasa_id"])
    state = {"i": next((i for i, x in enumerate(sample.nasa_id) if x not in done), len(sample)),
             "stretch": True, "labels": labels}

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.canvas.manager.set_window_title("Artemis II hand labeling")

    def show():
        ax.clear()
        ax.axis("off")
        i = state["i"]
        if i >= len(sample):
            ax.text(0.5, 0.5, "All images labeled. Press q.", ha="center", va="center", fontsize=16)
            fig.canvas.draw_idle()
            return
        r = sample.iloc[i]
        im = Image.open(RAW / r.thumb).convert("RGB")
        if state["stretch"]:
            im = ImageOps.autocontrast(im, cutoff=0.5)
        ax.imshow(im)
        prev = state["labels"].loc[state["labels"].nasa_id == r.nasa_id, "label"]
        title = f"{i + 1}/{len(sample)}  {r.nasa_id}"
        if len(prev):
            title += f"   [current: {prev.iloc[-1]}]"
        if args.show_suggestion:
            title += f"   suggestion: {r.suggested_class}"
        ax.set_title(title + "\n" + HELP, fontsize=8)
        fig.canvas.draw_idle()

    def save(nasa_id, label):
        lab = state["labels"]
        lab = lab[lab.nasa_id != nasa_id]
        row = pd.DataFrame([{"nasa_id": nasa_id, "label": label,
                             "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}])
        state["labels"] = pd.concat([lab, row], ignore_index=True)
        state["labels"].to_csv(OUT, index=False)

    def on_key(event):
        key, i = event.key, state["i"]
        if key == "q":
            plt.close(fig)
            return
        if key == "c":
            state["stretch"] = not state["stretch"]
        elif key == "b":
            state["i"] = max(0, i - 1)
        elif i < len(sample) and key == "s":
            save(sample.nasa_id[i], "skip")
            state["i"] += 1
        elif i < len(sample) and key in [str(k) for k in range(1, len(CLASSES) + 1)]:
            save(sample.nasa_id[i], CLASSES[int(key) - 1])
            state["i"] += 1
        show()

    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()
    n = (state["labels"]["label"] != "skip").sum()
    print(f"{n} labeled images saved in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
