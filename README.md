# Mining the Artemis II Crew Photo Archive

**Authors:** Ahmed Imam Shah ([a-imamshah](https://github.com/a-imamshah)) and Atalay
([atalaydenknalbant](https://github.com/atalaydenknalbant)). Ahmed: mining pipeline, clustering,
evaluation. Atalay: image annotations and [Artemis II image search](https://github.com/atalaydenknalbant/artemis-ii-image-search).
Code, figures and documentation were developed with assistance from Claude Opus 5.5 (Anthropic).
See [Data and credits](#data-and-credits).

Unsupervised clustering and pattern mining of the **10,329 handheld Nikon photos** taken by the
Artemis II crew (April 2026), released by NASA in the Planetary Data System in October 2026.

Without using any labels, the pipeline groups the photos into scene types, links each group to the
camera settings the crew used, and uses the groups to make text search over the collection faster and
more accurate. A small hand-labeled set (448 images) is used only to check the results.

![Map of all photos, colored by cluster](docs/figures/fig_map.png)

## Pipeline

```mermaid
flowchart TD
    A[PDS crew photos<br/>10,329 images] --> J[Jina v5 vectors<br/>image / joint]
    N[Annotations<br/>camera settings, tags] --> J
    N --> M[Metadata + quality flags]
    J --> D[Clustering<br/>k-means, k = 10]
    D --> E[Mining<br/>profiles, rules, bursts]
    M --> E
    D --> R[Cluster-routed search<br/>+ automatic names]
    J --> R
    R --> F[Filters<br/>low signal, one shot per sequence]
    E --> V[Evaluation<br/>448 hand labels, baselines, robustness]
    F --> V

    classDef mine fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef search fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    class D,E,M mine
    class J,N,R,F search
```

Green: mining (Ahmed). Purple: annotations and search (Atalay). The Jina v5 vectors come from the
[Artemis II image search](https://github.com/atalaydenknalbant/artemis-ii-image-search) index: the
image-only vectors are used for clustering, the joint image + annotation vectors for search and scene
tags. SigLIP, CLIP, DINOv2 and hand-crafted features are kept as baselines.

| Step | Script | Runs on | Output |
|---|---|---|---|
| 1 | `src/01_download.py` | Kaggle | 512 px thumbnails + browse labels → `data/raw/` |
| 2 | `src/02_prepare.py` | local | `metadata.csv`: camera settings, image-quality flags |
| 3 | `src/10_search.py --parts import queries zeroshot` | local | Jina vectors, scene queries and per-photo scene tags |
| 4 | `src/04_cluster.py` | local | k-means clusters, maps, thumbnail grids |
| 5 | `src/05_mine.py` | local | cluster profiles, statistical tests, association rules |
| 6 | `src/06_bursts.py` | local | burst mining, sensitivity grid, timeline |
| 7 | `src/10_search.py --parts name facets search route` | local | automatic cluster names, filters, search evaluation, cluster-routed search |
| 8 | `src/07_evaluate.py`, `src/09_robustness.py` | local | scores against the hand labels, baselines, seeds, bootstrap CIs, camera check |
| 9 | `src/08_paper.py` | local | paper figures (PDF + PNG) and LaTeX tables |
| – | `src/03_embed.py` | Kaggle (GPU) | baseline embeddings: SigLIP / CLIP / DINOv2 |
| – | `src/label_tool.py` | local | hand labels → `labels/hand_labels.csv` |

## Results

### Data
- 10,329 browse images: 7,559 from two Nikon D5 cameras, 2,770 from a Nikon Z9.
- 82% were taken on flight day 6, the lunar flyby.
- 892 frames (8.6%) are flagged `low_signal` (mostly sensor noise or empty frames; flagged, never deleted).
- Camera settings matched the official PDS4 labels in a 20-image spot-check (20/20).

### Clustering (k-means, k = 10, against 448 hand labels, 95% bootstrap CI)

| Features | Purity | NMI | ARI |
|---|---|---|---|
| **Jina v5 image** | **0.746** [0.712, 0.786] | **0.631** [0.610, 0.685] | **0.549** [0.494, 0.618] |
| CLIP | 0.737 [0.696, 0.777] | 0.601 [0.579, 0.651] | 0.402 [0.367, 0.455] |
| DINOv2 | 0.703 [0.663, 0.748] | 0.565 [0.546, 0.618] | 0.374 [0.345, 0.428] |
| SigLIP | 0.676 [0.647, 0.723] | 0.548 [0.527, 0.602] | 0.384 [0.343, 0.442] |
| Hand-crafted (92 color, brightness and edge features) | 0.473 [0.438, 0.520] | 0.310 [0.293, 0.362] | 0.106 [0.085, 0.151] |

The silhouette score is flat (0.23–0.27) for every model and k, so k = 10 was chosen by agreement
with the hand labels and by how interpretable the clusters are.

### The ten clusters (Jina v5 image, k = 10)

| # | Cluster | Images | Focal (mm) | ISO | Nikon Z9 | Main day | Zero-shot tag | Low signal |
|---|---|---|---|---|---|---|---|---|
| 0 | Telephoto lunar terrain | 2,714 | 400 | 400 | 11% | FD6 | Moon close-up (100%) | 1% |
| 1 | Gibbous Moon and maria | 1,871 | 200 | 400 | 23% | FD6 | Moon close-up (67%) | 0% |
| 2 | Moon edge, wide angle | 1,551 | 35 | 400 | 68% | FD6 | Moon limb/terminator (48%) | 0% |
| 3 | Crescent Earth | 804 | 400 | 400 | 4% | FD6 | Earth (76%) | 0% |
| 4 | Eclipse, wide angle | 789 | 35 | 6400 | 75% | FD6 | eclipse (64%) | 5% |
| 5 | Star fields and specks | 735 | 80 | 6400 | 4% | FD6 | eclipse (56%) | 69% |
| 6 | Eclipse: Sun and glow | 707 | 200 | 6400 | 1% | FD6 | eclipse (96%) | 0% |
| 7 | Earth during departure | 523 | 310 | 400 | 0% | FD2 | Earth (100%) | 0% |
| 8 | Noise and faint frames | 330 | 35 | 6400 | 62% | FD6 | junk (54%) | 92% |
| 9 | Crew and cabin | 305 | 35 | 5000 | 35% | FD6 | cabin/crew (54%) | 0% |

Clusters are numbered from largest to smallest. Names are short versions of the
[automatic names](#automatic-cluster-names). The clusters follow both the subject and the shooting
situation: the eclipse splits into telephoto and wide-angle sequences (6, 4), Earth into departure (7)
and flyby (3), and noise frames separate from star fields (8, 5).

![Most typical photos per cluster](docs/figures/fig_examples.png)

### Clusters vs. camera settings

All differences are significant (p < 0.001, n = 10,329), so effect sizes are reported:

| Variable | Effect size |
|---|---|
| Image quality | Cramér's V = 0.72 |
| ISO | ε² = 0.69 |
| Camera (D5 / Z9) | Cramér's V = 0.60 |
| Focal length | ε² = 0.54 |
| Flight-plan activity / flight day | Cramér's V = 0.41 / 0.37 |
| Exposure time | ε² = 0.32 |

### Association rules: scene → camera setting

Scene items come from the Jina joint zero-shot tags; the strongest rule per scene is shown
(support ≥ 0.02, confidence ≥ 0.6, lift ≥ 1.2).

| Scene | Camera setting | Support | Confidence | Lift |
|---|---|---|---|---|
| eclipse | Nikon D5, ISO 1601–6400 | 0.102 | 0.60 | 4.89 |
| junk | ISO 1601–6400 | 0.024 | 0.66 | 3.47 |
| Moon close-up | exposure ≤ 1/1000 s, ISO ≤ 400 | 0.338 | 0.78 | 1.52 |
| Earth | Nikon D5, ISO ≤ 400 | 0.118 | 0.82 | 1.49 |
| Moon disk | Nikon D5, ISO ≤ 400 | 0.033 | 0.71 | 1.29 |
| Moon limb/terminator | exposure ≤ 1/1000 s, ISO ≤ 400 | 0.083 | 0.64 | 1.26 |

Cluster items give sharper rules, e.g. *crew and cabin → focal < 50 mm* (confidence 1.00, lift 3.97)
and *eclipse: Sun and glow → Nikon D5 & ISO 1601–6400* (confidence 0.95, lift 7.73).

### Bursts and the flyby timeline

Consecutive shots from the same camera form a burst when the gap is ≤ 10 s and the cosine
similarity of their Jina image vectors is ≥ 0.85: 94.8% of images belong to 904 bursts (median size 3,
largest 344). The search's exposure sequences are finer: 84% of its 1,225 sequences fall inside a
single burst (adjusted Rand index 0.34 between the two groupings), because the 10 s gap chains
separate sequences together. Search therefore removes duplicates by sequence, and bursts are kept as
a mining result. The full grid is in `results/tables/bursts_sensitivity.csv`.

![Flight day 6 timeline](docs/figures/fig_timeline.png)

## Search

### Cluster-routed search

The clusters double as a search index. A text query is compared with the 10 cluster centres (Jina
joint vectors), and only the photos in the closest clusters are ranked. Scores are mAP over the 8
scene-class queries on the 448 hand-labeled images; random groups of the same sizes are the control.

| Clusters searched | Photos scored | mAP | Gain over full search [95% CI] | Top 10 same as full search | mAP, random groups |
|---|---|---|---|---|---|
| 1 | 11% | **0.773** | +0.135 [0.105, 0.166] | 86% | 0.395 |
| 2 | 19% | 0.721 | +0.083 [0.060, 0.106] | 96% | 0.349 |
| 3 | 30% | 0.659 | +0.021 [0.010, 0.032] | 96% | 0.356 |
| 10 (full search) | 100% | 0.638 | – | – | 0.638 |

Searching the closest 1–3 clusters scores 11–30% of the photos and raises mAP, because the cluster
removes look-alike photos of other scenes. Random groups lose most of the accuracy, so the gain comes
from the mined structure.

Full search, for reference (mAP [95% CI]): Jina joint 0.638 [0.600, 0.682], SigLIP 0.609
[0.577, 0.646], Jina image 0.577 [0.539, 0.630], CLIP 0.566 [0.534, 0.601]. The joint index includes
the LLM-drafted annotations; its interval overlaps SigLIP's.

### Filters

Each photo gets its cluster, automatic cluster name, scene tag, quality flag and exposure sequence
(`search_facets.csv`). Hiding `low_signal` frames and keeping the clearest frame of each sequence
turns an average of 6.9 distinct shots in a top-10 list (Jina joint, 7 scene queries) into 10.

### Automatic cluster names

Each cluster is named by its most distinctive annotation tags (class-based TF-IDF) and by the scene
query closest to its centre:

| # | Photos | Automatic name | Auto class | Hand-label majority |
|---|---|---|---|---|
| 0 | 2,714 | close view of lunar terrain, lunar highlands, overlapping craters | Moon close-up | Moon close-up |
| 1 | 1,871 | highlands, lunar maria, gibbous Moon | Moon close-up | Moon disk |
| 2 | 1,551 | cratered wedge, diagonal cutoff, partly obscured Moon | Moon limb/terminator | Moon limb/terminator |
| 3 | 804 | Earth, waxing crescent Earth as seen from Orion, partly occulted Earth | Earth | Earth |
| 4 | 789 | Sun, solar corona, solar eclipse | eclipse | eclipse |
| 5 | 735 | recurring sensor specks, low light, solar corona | eclipse | star field |
| 6 | 707 | Sun, solar eclipse, solar glow | eclipse | eclipse |
| 7 | 523 | planetary limb, cloud bands, Earth cloud patterns | Earth | Earth |
| 8 | 330 | faint field, sensor grain, short exposure | eclipse | junk |
| 9 | 305 | Orion cabin, Jeremy Hansen, Reid Wiseman | cabin/crew | cabin/crew |

The automatic class matches the hand-label majority in 7 of 10 clusters; the misses are noise and
faint frames and the Moon disk vs. close-up boundary. The names describe clusters; labeling each photo
with its cluster's class (accuracy 0.607) does not beat per-photo tagging (0.647).

## Checks and robustness

**Scene tags** (needed for every photo to mine rules), against the 448 hand labels:

| Scene-tag source | Accuracy | Macro-F1 |
|---|---|---|
| Zero-shot Jina joint (used for the rules) | 0.647 | 0.541 |
| Zero-shot SigLIP | 0.645 [0.598, 0.690] | 0.587 [0.544, 0.625] |
| LLM-drafted annotations | 0.623 [0.578, 0.667] | 0.547 [0.497, 0.587] |
| Zero-shot CLIP | 0.618 [0.574, 0.658] | 0.552 [0.514, 0.585] |
| Supervised reference (logistic regression on Jina image, 5-fold CV) | 0.801 | 0.714 |

The zero-shot sources and the LLM annotations are statistically indistinguishable (e.g. SigLIP − LLM
accuracy +0.022, 95% CI [−0.038, 0.071]).

**Seed stability** (k = 10, 10 seeds): Jina image NMI 0.628 ± 0.005, ARI 0.544 ± 0.008, and runs
with different seeds agree at ARI 0.95. The baselines vary by at most ±0.02.

**Camera confound.** Re-clustering only the Nikon D5 photos (312 labeled) keeps the scene structure
for Jina image (NMI 0.615 → 0.665), SigLIP (0.526 → 0.530) and DINOv2 (0.538 → 0.540); CLIP drops
(0.579 → 0.511), so part of CLIP's score comes from camera and lens cues.

The `low_signal` quality flag finds 61% of hand-labeled junk frames (precision 0.52); most of its
other hits are sparse star fields.

## Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/atalaydenknalbant/artemis-ii-image-search ../artemis-ii-image-search
```

1. **Download (Kaggle).** Run `src/01_download.py` in a Kaggle notebook (internet on) and unzip the
   output into `data/raw/`. For the baselines, also run `src/03_embed.py` (GPU) and unzip into
   `data/processed/embeddings/`.
2. **Annotations.** Place the annotation table at `data/external/artemis2_image_annotations.csv`.
3. **Run locally:**

```bash
python src/02_prepare.py --verify 20                          # metadata, quality flags, PDS spot-check
python src/10_search.py --parts import queries zeroshot       # Jina vectors, queries (~1.2 GB download), tags
python src/04_cluster.py --models jina_img --k 10             # baselines: --models siglip clip dinov2
python src/05_mine.py                                         # profiles, tests, rules (Jina k10)
python src/06_bursts.py
python src/10_search.py --parts compare name facets search route
python src/07_evaluate.py
python src/09_robustness.py
python src/08_paper.py                                        # figures + LaTeX tables in results/paper/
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
- Some clusters reflect the lens as well as the subject (e.g. wide-angle vs. telephoto eclipse frames).
- The joint search index and the scene tags use the LLM-drafted annotations as well as the pixels.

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
