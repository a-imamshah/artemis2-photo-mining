# Mining the Artemis II Crew Photo Archive

**Authors:** Ahmed Imam Shah ([a-imamshah](https://github.com/a-imamshah)) and Atalay
([atalaydenknalbant](https://github.com/atalaydenknalbant)). Ahmed: mining pipeline, clustering,
evaluation. Atalay: image annotations and [Artemis II image search](https://github.com/atalaydenknalbant/artemis-ii-image-search).
Code, figures and documentation were developed with assistance from Claude Opus 5.5 (Anthropic).
See [Data and credits](#data-and-credits).

Unsupervised clustering and pattern mining of the **10,329 handheld Nikon photos** taken by the
Artemis II crew (April 2026), released by NASA in the Planetary Data System in October 2026.

Without using any labels, the pipeline groups the photos into scene types, links each group to the
camera settings the crew used, finds photo bursts, and places everything on the mission timeline.
A small hand-labeled set (448 images) is used only to check the results.

![Map of all photos, colored by cluster](docs/figures/fig_map.png)

## Pipeline

```mermaid
flowchart TD
    A[PDS crew photos<br/>10,329 images] --> B[Embeddings, Kaggle<br/>SigLIP / CLIP / DINOv2]
    A --> J[Jina v5 index<br/>image / text / joint]
    N[Annotations<br/>camera settings, tags] --> M[Metadata + quality flags]
    B --> D[Clustering<br/>k-means + HDBSCAN]
    J -. image vectors .-> D
    M --> E[Pattern mining<br/>profiles, rules, bursts]
    D --> E
    J --> S[Search<br/>browser + rerankers]
    D --> R[Cluster-routed search<br/>+ automatic cluster names]
    S --> R
    E --> G[Facets, burst dedup]
    R --> G
    H[Hand labels<br/>448 images] -. check .-> V[Evaluation<br/>clustering, tags, search, robustness]
    G --> V

    classDef mine fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef search fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    class B,D,E,M mine
    class J,S,N,R search
```

Green: mining (Ahmed). Purple: annotations and search (Atalay).

| Step | Script | Runs on | Output |
|---|---|---|---|
| 1 | `src/01_download.py` | Kaggle | 512 px thumbnails + browse labels → `data/raw/` |
| 2 | `src/03_embed.py` | Kaggle (GPU) | SigLIP / CLIP / DINOv2 embeddings → `data/processed/embeddings/` |
| 3 | `src/02_prepare.py` | local | `metadata.csv`: camera settings, weak scene class, image-quality flags |
| 4 | `src/04_cluster.py` | local | k-means + HDBSCAN per model and k, maps, cluster thumbnail grids |
| 5 | `src/label_tool.py` | local | hand labels → `labels/hand_labels.csv` |
| 6 | `src/05_mine.py` | local | zero-shot tags, cluster profiles, statistical tests, association rules |
| 7 | `src/06_bursts.py` | local | burst / sequence mining, sensitivity grid, timeline |
| 8 | `src/07_evaluate.py` | local | clustering and scene-tag quality against the hand labels |
| 9 | `src/08_paper.py` | local | paper figures (PDF + PNG) and LaTeX tables |
| 10 | `src/09_robustness.py` | local | seed stability, bootstrap CIs, hand-crafted baseline, camera-confound check |
| 11 | `src/10_search.py` | local | Jina vectors from the image search, facets, search evaluation, cluster-routed search, automatic cluster names |

## Results

### Data
- 10,329 browse images: 7,559 from two Nikon D5 cameras, 2,770 from a Nikon Z9.
- 82% were taken on flight day 6, the lunar flyby.
- 892 frames (8.6%) are flagged `low_signal` (mostly sensor noise or empty frames; flagged, never deleted).

### Clustering quality (k-means, against 448 hand labels)

| Model | k | Silhouette | Purity | NMI | ARI |
|---|---|---|---|---|---|
| CLIP | 6 | 0.240 | 0.605 | 0.529 | 0.393 |
| **CLIP** | **10** | 0.227 | 0.737 | **0.601** | 0.402 |
| CLIP | 15 | 0.243 | 0.748 | 0.570 | 0.291 |
| DINOv2 | 6 | 0.274 | 0.647 | 0.565 | **0.542** |
| DINOv2 | 10 | 0.246 | 0.703 | 0.565 | 0.374 |
| DINOv2 | 15 | 0.265 | 0.719 | 0.557 | 0.314 |
| SigLIP | 6 | 0.246 | 0.609 | 0.546 | 0.484 |
| SigLIP | 10 | 0.237 | 0.676 | 0.548 | 0.384 |
| SigLIP | 15 | 0.238 | 0.721 | 0.559 | 0.285 |
| **Jina v5 image** | **10** | – | **0.746** | **0.631** | **0.549** |

The silhouette score is flat (0.23–0.27) for every k, so k is chosen by agreement with the hand
labels and by how interpretable the clusters are. **CLIP with k = 10** is used for the mining results
below. The image-only Jina v5 vectors from the [search index](#search) cluster best of all models
(ARI 0.549 [0.494, 0.618] vs. 0.402 [0.367, 0.455] for CLIP) and are not tied to the camera (see
Robustness).

### The ten clusters (CLIP, k = 10)

| # | Cluster | Images | Focal (mm) | ISO | Nikon Z9 | Main day | Zero-shot tag | Low signal |
|---|---|---|---|---|---|---|---|---|
| 0 | Telephoto lunar surface | 1,930 | 400 | 400 | 15% | FD6 | Moon close-up (90%) | 2% |
| 1 | Eclipse: corona and crescents | 1,194 | 110 | 6400 | 21% | FD6 | Moon limb/terminator (52%) | 0% |
| 2 | Crew and cabin | 293 | 35 | 5000 | 36% | FD6 | cabin/crew (82%) | 0% |
| 3 | Noise and empty frames | 930 | 80 | 6400 | 35% | FD6 | junk (56%) | 81% |
| 4 | Earthset over lunar limb | 971 | 195 | 400 | 14% | FD6 | Moon disk (52%) | 0% |
| 5 | Earth during departure | 873 | 350 | 400 | 0% | FD2 | Earth (98%) | 0% |
| 6 | Z9 wide-angle sequence | 921 | 35 | 400 | 100% | FD6 | Moon limb/terminator (94%) | 0% |
| 7 | Faint mixed dark scenes | 838 | 57 | 6400 | 38% | FD6 | junk (41%) | 12% |
| 8 | Whole Moon from a distance | 541 | 400 | 400 | 31% | FD4 | Moon disk (78%) | 0% |
| 9 | Moon disk and limb, mid zoom | 1,838 | 270 | 400 | 13% | FD6 | Moon disk (64%) | 0% |

The clusters follow both the subject and the shooting situation: Moon photos split by distance and
zoom (clusters 0, 4, 8, 9), Earth by mission phase (5 = departure, 4 = Earthset), and one cluster is a
single automated Nikon Z9 sequence (6).

![Most typical photos per cluster](docs/figures/fig_examples.png)

### Clusters vs. camera settings

All differences are significant (p < 0.001, n = 10,329), so effect sizes are reported:

| Variable | Effect size |
|---|---|
| Image quality | Cramér's V = 0.76 |
| ISO | ε² = 0.60 |
| Camera (D5 / Z9) | Cramér's V = 0.57 |
| Focal length | ε² = 0.43 |
| Flight day / flight-plan activity | Cramér's V = 0.39 / 0.38 |

### Association rules: scene → camera setting

Scene items come from zero-shot SigLIP tags; the strongest rule per scene is shown.

| Scene | Camera setting | Support | Confidence | Lift |
|---|---|---|---|---|
| star field | Nikon D5, ISO 1601–6400 | 0.043 | 0.69 | 5.60 |
| cabin / crew | focal < 50 mm | 0.023 | 1.00 | 3.97 |
| eclipse | Nikon Z9, focal < 50 mm | 0.025 | 0.69 | 3.43 |
| Moon close-up | focal ≥ 300 mm, ISO ≤ 400 | 0.187 | 0.75 | 2.12 |
| Earth | Nikon D5, ISO ≤ 400 | 0.088 | 0.82 | 1.50 |
| Moon disk | exposure ≤ 1/1000 s, ISO ≤ 400 | 0.164 | 0.69 | 1.34 |

### Bursts and the flyby timeline

Consecutive shots from the same camera form a burst when the gap is ≤ 10 s and the cosine
similarity of their SigLIP embeddings is ≥ 0.85. With these settings, 93.7% of images belong to 1,025 bursts (median size 3,
largest 344). Stricter similarity splits these into more, shorter bursts (similarity 0.95: 1,864 bursts);
the full grid is in `results/tables/bursts_sensitivity.csv`.

![Flight day 6 timeline](docs/figures/fig_timeline.png)

### Checks against the hand labels

Scene tags are needed for every image to mine rules; three sources were compared on the 448
hand-labeled images (95% bootstrap confidence intervals in brackets):

| Scene-tag source | Accuracy | Accuracy (reweighted) | Macro-F1 |
|---|---|---|---|
| Zero-shot SigLIP (used for the rules) | 0.645 [0.598, 0.690] | 0.623 | 0.587 [0.544, 0.625] |
| LLM-generated annotations | 0.623 [0.578, 0.667] | 0.611 | 0.547 [0.497, 0.587] |
| Zero-shot CLIP | 0.618 [0.574, 0.658] | 0.602 | 0.552 [0.514, 0.585] |
| Supervised reference (logistic regression on DINOv2, 5-fold CV) | 0.788 | – | 0.734 |

Zero-shot SigLIP and the LLM annotations are statistically indistinguishable (accuracy difference
+0.022, 95% CI [−0.038, 0.071]). Zero-shot SigLIP is used for the rules because it needs no external
annotations and is fully reproducible from the released embeddings.

### Robustness

**Hand-crafted baseline.** The same k-means on 92 hand-crafted features (brightness, color, edge
strength and orientation histograms) scores far lower than any foundation-model embedding:

| Features (k = 10, mean ± std over 10 seeds) | NMI | ARI | Seed agreement (ARI) |
|---|---|---|---|
| CLIP | 0.597 ± 0.009 | 0.397 ± 0.016 | 0.93 |
| DINOv2 | 0.561 ± 0.002 | 0.372 ± 0.001 | 0.99 |
| SigLIP | 0.555 ± 0.009 | 0.392 ± 0.010 | 0.90 |
| Jina v5 image | 0.628 ± 0.005 | 0.544 ± 0.008 | 0.95 |
| Hand-crafted | 0.310 ± 0.006 | 0.111 ± 0.007 | 0.81 |

Bootstrap 95% CIs (CLIP k = 10): purity 0.737 [0.696, 0.777], NMI 0.601 [0.579, 0.651],
ARI 0.402 [0.367, 0.455]; hand-crafted NMI 0.310 [0.293, 0.362].

**Seed stability.** Clusterings from different random seeds agree closely (pairwise ARI 0.85–0.99
for the embeddings), and label-agreement scores vary by at most ±0.02.

**Camera confound.** Re-clustering only the Nikon D5 images (312 labeled) keeps the scene structure for
SigLIP (NMI 0.526 → 0.530) and DINOv2 (0.538 → 0.540); CLIP drops (0.579 → 0.511), so part of CLIP's
advantage comes from camera and lens cues such as the Z9 wide-angle sequence. Jina v5 image vectors
improve on D5-only images (NMI 0.615 → 0.665).

The `low_signal` quality flag finds 61% of hand-labeled junk frames (precision 0.52); most of its
other hits are sparse star fields.

## Search

The project is combined with [Artemis II image search](https://github.com/atalaydenknalbant/artemis-ii-image-search),
which indexes the same photographs with Jina v5 embeddings (image only, annotation text only, and
image + annotation encoded jointly) and searches them in the browser. `src/10_search.py` imports that
index by NASA ID and connects the two parts:

- **Mining → search.** `search_facets.csv` gives each photo its cluster, scene tag, quality flag and
  burst. Removing `low_signal` frames and keeping one frame per burst turns an average of 6–7 distinct
  shots in a top-10 result list into 10.
- **Search → mining.** The Jina image vectors become the strongest clustering model (above).
- **Evaluation.** Text-to-image retrieval of each scene class on the 448 hand-labeled images
  (same prompts as the zero-shot tagging):

| Index | mAP [95% CI] | Mean P@10 | Zero-shot accuracy |
|---|---|---|---|
| SigLIP (image) | 0.609 [0.577, 0.646] | 0.688 | 0.645 |
| CLIP (image) | 0.566 [0.534, 0.601] | 0.638 | 0.618 |
| Jina v5 image | 0.577 [0.539, 0.630] | 0.688 | 0.525 |
| Jina v5 annotation text* | 0.602 [0.564, 0.649] | 0.700 | 0.625 |
| Jina v5 joint* | 0.638 [0.600, 0.682] | 0.688 | 0.647 |

\* These indexes include the LLM-drafted annotations. The joint index scores highest, but its
confidence interval overlaps SigLIP's, and it is strongest on classes that are hard to see in the
pixels (whole Moon disk, star fields, empty frames) while SigLIP is best on Earth.

**Bursts vs. sequences.** The search groups near-identical exposures into 1,225 sequences over our
images. 79% of them fall inside a single one of our 1,025 bursts, but our bursts are coarser
(adjusted Rand index 0.37 between the two groupings): the 10 s time gap chains separate sequences
together.

**Cluster-routed search.** The mined clusters double as a search index: a query is compared with
the 10 cluster centres (Jina joint vectors of the Jina image clusters), and only the photos in the
closest clusters are ranked. Random groups of the same sizes are the control.

| Clusters searched | Photos scored | mAP | Gain over full search [95% CI] | Top 10 same as full search | mAP, random groups |
|---|---|---|---|---|---|
| 1 | 11% | **0.773** | +0.135 [0.105, 0.166] | 84% | 0.396 |
| 2 | 18% | 0.721 | +0.083 [0.060, 0.106] | 94% | 0.351 |
| 3 | 30% | 0.659 | +0.021 [0.010, 0.032] | 96% | 0.358 |
| 10 (full search) | 100% | 0.638 | – | – | 0.638 |

Searching the closest 1–3 clusters scores 11–30% of the photos and raises mAP, because the cluster
removes look-alike photos of other scenes; random groups lose most of the accuracy, so the gain comes
from the mined structure. Routing with the image-only vectors helps much less (0.610 vs. 0.577 mAP at
one cluster).

**Automatic cluster names.** Each Jina image cluster is named by its most distinctive annotation tags
(class-based TF-IDF) and by the scene query closest to its centre:

| Cluster | Photos | Auto name | Auto class | Hand-label majority |
|---|---|---|---|---|
| 1 | 2,728 | close view of lunar terrain, lunar highlands, overlapping craters | Moon close-up | Moon close-up |
| 5 | 1,856 | highlands, lunar maria, gibbous Moon | Moon close-up | Moon disk |
| 9 | 1,550 | cratered wedge, diagonal cutoff, partly obscured Moon | Moon limb/terminator | Moon limb/terminator |
| 3 | 806 | Earth, waxing crescent Earth as seen from Orion, partly occulted Earth | Earth | Earth |
| 7 | 792 | Sun, solar corona, solar eclipse | eclipse | eclipse |
| 4 | 736 | recurring sensor specks, low light, solar corona | eclipse | star field |
| 2 | 707 | Sun, solar eclipse, solar glow | eclipse | eclipse |
| 8 | 523 | planetary limb, cloud bands, Earth cloud patterns | Earth | Earth |
| 0 | 325 | faint field, sensor grain, short exposure | eclipse | junk |
| 6 | 306 | Orion cabin, Jeremy Hansen, Reid Wiseman | cabin/crew | cabin/crew |

The automatic class matches the hand-label majority in 7 of 10 clusters; the misses are noise and
faint frames and the Moon disk vs. close-up boundary. Labeling each photo with its cluster's class
(accuracy 0.607) does not beat per-photo zero-shot tagging (0.647), so the names are used to describe
clusters, not as a classifier.

## Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

1. **Download and embed (Kaggle).** Run `src/01_download.py` (internet on) and then `src/03_embed.py`
   (GPU) in a Kaggle notebook. Unzip the outputs into `data/raw/` and `data/processed/embeddings/`.
2. **Annotations.** Place the annotation table at `data/external/artemis2_image_annotations.csv`
   (camera settings and LLM-generated scene tags, used as metadata and weak labels only).
3. **Run locally:**

```bash
python src/02_prepare.py --verify 20     # metadata + spot-check of camera settings against PDS labels
python src/04_cluster.py --k 10          # also --k 6, --k 15; runs never overwrite each other
python src/label_tool.py                 # hand labels (already in labels/)
python src/05_mine.py --parts zeroshot
python src/05_mine.py --model clip --run k10
python src/06_bursts.py --cluster-model clip --run k10
python src/07_evaluate.py
python src/08_paper.py                   # figures + LaTeX tables in results/paper/
python src/09_robustness.py              # robustness checks

# search bridge (clone the search repo next to this one)
git clone https://github.com/atalaydenknalbant/artemis-ii-image-search ../artemis-ii-image-search
python src/10_search.py --parts import compare facets queries
python src/04_cluster.py --models jina_img jina_text jina_joint --k 10
python src/10_search.py --parts search route name
```

## Repository layout

```
src/                 pipeline scripts (01–10, label_tool)
labels/              hand labels (448 images) and the fixed labeling sample
docs/figures/        README figures (generated by 08_paper.py)
data/                not in git: raw/, processed/, external/
results/             not in git: tables/, figures/, paper/
```

## Limitations

- Colors in the PDS browse images are not calibrated.
- Camera settings come from an annotation table derived from the PDS labels. A spot-check of 20 random
  images against the official PDS4 labels matched focal length, exposure, ISO, f-number and capture
  time in 20/20 cases (`--verify`).
- Ground truth comes from a single annotator (448 images); the Moon close-up vs. limb boundary is fuzzy.
- Some clusters reflect the camera and lens as well as the subject (e.g. the Z9 wide-angle sequence).

## Data and credits

- **Data:** Artemis II Lunar Science Team (2026). *Artemis II Crew Camera Data Bundle*, Planetary Data
  System (PDS) Cartography and Imaging Sciences (CIS) Node. https://doi.org/10.17189/x52v-tb80
- **Image credit:** NASA/Artemis II Crew.
- **Annotations and image search:** Atalay ([atalaydenknalbant](https://github.com/atalaydenknalbant))
  prepared the image annotation table (camera settings, descriptions and tags; human-reviewed LLM
  drafts) and built [Artemis II image search](https://github.com/atalaydenknalbant/artemis-ii-image-search),
  whose Jina v5 index and exposure sequences are used in `src/10_search.py`.
- **AI assistance:** Claude Opus 5.5 (Anthropic) assisted with the code, analysis scripts, figures and
  documentation of this repository.
