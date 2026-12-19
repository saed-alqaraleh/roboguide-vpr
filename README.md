# RoboGuide: Learning Where to Search and What to Compute in Hierarchical Visual Place Recognition

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25421221.svg)](https://doi.org/10.5281/zenodo.25421221) [![Verify archived evidence](https://github.com/saed-alqaraleh/roboguide-vpr/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/roboguide-vpr/actions/workflows/verify.yml)

**Coverage-aware reference search · Conditional neural execution · Representation-aware retrieval**

Efficient visual place recognition (VPR) requires more than selecting the best reference match. It requires deciding *which references to make accessible* and *which neural networks to execute* for each query. **RoboGuide unifies these decisions through a coverage–computation formulation of hierarchical recognition**, connecting learned routing, candidate generation, final ranking, and measurable execution cost.

The framework establishes a nested coverage bound on attainable recall, an exact stage-wise decomposition of recognition outcomes, and a validation-constrained rule for allocating expert computation. Controlled experiments isolate the effect of ranking representations under identical candidate conditions, while CPU and GPU profiles quantify the computational characteristics of alternative operating points.

## Research at a glance

| **Finding** | **Measured evidence** |
| --- | --- |
| Selective expert execution | A 95% reference-validation coverage target selects one expert in all three training runs, achieving **95.96 ± 1.75% room Recall@3** with only **9.33% of reference images reachable** on average. |
| Efficient candidate ranking | At seven experts, router-descriptor ranking achieves **96.97% room Recall@3**, matching exhaustive descriptor retrieval while comparing **21 rather than 236 references** (91.1% fewer final similarity comparisons). |
| Resource-aware recognition | On a two-thread Intel Xeon, the validation-selected single-expert configuration achieves **276.8 ms median recognition latency**, a 76.7% reduction relative to eleven experts. |
| GPU recognition | On an NVIDIA A100, single-expert execution achieves **10.00 ms mean recognition latency**, 74.2% lower than seven-expert execution in the same original profiling series. |

Indoor recognition values use three training seeds and the same 33 held-out queries from 11 rooms; ± denotes the sample standard deviation across seeds. CPU measurements include local JPEG preparation through final ranking; A100 measurements begin with preprocessed inputs. These are separate within-platform comparisons.

![RoboGuide operating points: reference accessibility, candidate coverage, recall, and CPU latency](figures/operating_points.png)

*Measured operating points across indoor room recognition and seasonal frame retrieval. The indoor protocol has six routing breadths; seasonal observations are available at one and seven experts.*

## Framework and analytical contributions

```mermaid
flowchart TD
    Q["Query image"] --> R["Learned router"]
    R --> B["Select top-k reference clusters"]
    B --> S["Reachable reference region"]
    B --> E["Execute selected experts"]
    S --> E
    E --> C["Retained reference candidates"]
    R -->|Router descriptor| F["Representation-aware cosine ranking"]
    Q -->|Image-vector alternative| F
    C --> F
    F --> L["Top-r reference identities"]
    L --> G["Place identity / guidance interface"]
```

### 1. Coverage–computation formulation

For a fixed router, let $S_k(q)$ be the references accessible to query $q$ at routing breadth $k$, $Q_k(q)$ the expert-selected candidates, and $L_{k,r}(q)$ the first $r$ ranked references. The framework preserves a nested search structure:

$$
L_{k,r}(q) \subseteq Q_k(q) \subseteq S_k(q).
$$

Let $\rho(k)$ denote routing coverage, $\eta(k)$ candidate coverage, and $R_r(k)$ Recall@$r$: the respective fractions of queries with at least one positive reference in these sets. The nesting establishes

$$
R_r(k) \leq \eta(k) \leq \rho(k).
$$

### 2. Exact decomposition of recognition outcomes

$$
1 = \underbrace{(1-\rho(k))}_{\text{routing exclusion}} +
\underbrace{(\rho(k)-\eta(k))}_{\text{candidate-selection loss}} +
\underbrace{(\eta(k)-R_r(k))}_{\text{ranking loss}} + R_r(k).
$$

This decomposition makes reference accessibility, candidate retention, and ranking effectiveness separately measurable within a common recognition framework.

### 3. Coverage-constrained expert allocation

For a reference-validation coverage target $\tau$, RoboGuide selects the smallest eligible routing breadth before held-out evaluation:

$$
k^\star = \min\{k:\rho_{\mathrm{val}}(k)\geq\tau\}.
$$

This selects the active expert count; empirical profiling characterizes the corresponding execution costs.

### 4. Representation-aware recognition

Matched candidate experiments preserve query identity, trained models, routing outputs, expert-selected candidates, and positive-reference definitions. Reordering the same candidates with image-vector or pooled router-descriptor cosine similarity isolates representation-dependent retrieval effects independently of changes in candidate accessibility.

Globally indexed place identities provide the architectural interface for location-specific guidance applications.

## Quick start — independently verify the research evidence

The numerical replay runs on a CPU with Python 3.13 and NumPy. It requires no source photographs, GPU, model checkpoints, or descriptor cache.

```bash
git clone https://github.com/saed-alqaraleh/roboguide-vpr.git
cd roboguide-vpr
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python scripts/verify.py
python scripts/privacy_scan.py
python -m unittest discover -s tests -v
```

| Reproducibility check | Archived evidence |
| --- | --- |
| File integrity and data partitioning | SHA-256 inventory, query/reference identities, reference-validation partitions and breadth selection |
| Recognition replay | 3,838 query–configuration records, candidate membership, ranking identities, recall and stage decomposition |
| Statistical evidence | 28 dependence-aware bootstrap intervals and 132 leave-one-room-out estimates |
| Computational profiling | 594 CPU timing observations and associated prediction agreement; original and learned-ranking A100 timing quantiles |
| External benchmarks | NetVLAD/Patch-NetVLAD recall and Region-VLAD released top-one recall |
| Implementation checks | Ranking unit tests and text privacy scan |

The GitHub Actions workflow executes the preceding checks and reports its actual status through the badge. Numerical replay reconstructs metrics from stored retrieval identities and measurements. Full model regeneration and fresh timing require authorized original inputs and compatible runtime resources, as detailed in [reproducibility instructions](docs/REPRODUCIBILITY.md).

To regenerate the operating-point figure:

```bash
python -m pip install -r requirements-figures.txt
python scripts/plot_results.py
```

## Experimental evidence

### Indoor semantic place recognition

The dataset contains 269 unique images (236 references and 33 held-out queries) across 11 rooms. A reference-only router training/validation split (214/22 images), three training seeds (17, 29, 43), and six routing breadths establish a controlled comparison of accessible reference fractions, recognition accuracy, and computation.

| Active experts | Reachable references (%) | Routing coverage (%) | Image-vector R@3 (%) | Router-descriptor R@3 (%) | CPU median (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **9.33** | **95.96** | **95.96** | **95.96** | **276.8** |
| 2 | 19.42 | 95.96 | 94.95 | 95.96 | 370.9 |
| 3 | 29.23 | 95.96 | 88.89 | 95.96 | 460.9 |
| 5 | 47.48 | 97.98 | 78.79 | 95.96 | 641.4 |
| 7 | 66.06 | 100.00 | 71.72 | 96.97 | 822.3 |
| 11 | 100.00 | 100.00 | 66.67 | 96.97 | 1,185.5 |

Recognition and reference fractions are three-seed means. CPU timing uses seed 17, batch one, two inference threads, five warm-ups per breadth and three passes over all 33 held-out images.

At seven experts, descriptor ranking improves indoor room Recall@3 by **25.25 percentage points** over image-vector ranking under identical candidates (room-cluster bootstrap 95% interval: 11.11–40.40 points). The descriptor-based operating point matches exhaustive descriptor Recall@3 at 96.97%, while reducing the number of final cosine comparisons from 236 to 21. See the [paired predictions](results/statistics/paired_predictions.csv) and [indoor controls](results/indoor/).

### Seasonal frame retrieval

The Synthesized Nordland evaluation applies a common protocol to 1,622 summer references and 1,622 winter queries, using the released ±2-frame correspondence rule. Expanding from one to seven experts increases the number of queries with a reachable positive from 171 to 782 and the number retaining a positive candidate from 105 to 412. This distinction quantifies the recognition opportunity available at each search breadth.

At seven experts, image-vector ranking achieves a 7.95-percentage-point Recall@3 advantage over the pooled router descriptor on identical candidates (95% moving-block interval: 5.06–11.41 points, block length 25). Its direction is consistent at all four evaluated block lengths. The paired indoor and seasonal experiments establish the task-specific role of ranking representation in the evaluated hierarchical configurations.

<details open>
<summary><strong>Matched retrieval benchmark — complete accuracy results</strong></summary>

| Method | Recall@1 (%) | Recall@3 (%) |
| --- | ---: | ---: |
| RoboGuide (one expert, image vector) | 5.24 | 6.47 |
| RoboGuide (one expert, router descriptor) | 4.32 | 6.47 |
| RoboGuide (seven experts, image vector) | 13.38 | 18.13 |
| RoboGuide (seven experts, router descriptor) | 6.10 | 10.17 |
| Region-VLAD (200,128) | 31.75 | — |
| Region-VLAD (400,256) | 35.33 | — |
| NetVLAD global stage | 15.60 | 25.71 |
| Patch-NetVLAD local reranking | 53.95 | 64.92 |

</details>

All methods use the shared seasonal correspondence protocol. Region-VLAD release records provide top-one identities only. NetVLAD and Patch-NetVLAD use the same frozen Mapillary WPCA128 checkpoint and official storage preset. Local reranking uses the first 100 global matches. These are matched retrieval-accuracy comparisons, not matched compute or latency comparisons.

### Component-wise execution profiling

| Platform | Active experts (comparison) | Recognition latency | Reduction |
| --- | --- | --- | ---: |
| Intel Xeon, two inference threads | 11 → 1 | 1,185.5 → 276.8 ms (median) | 76.7% |
| NVIDIA A100 | 7 → 1 | 38.71 → 10.00 ms (mean) | 74.2% |

The CPU interval spans local JPEG access, preparation, full router and expert inference, indexing and final ranking. The original A100 interval spans preprocessed query transfer, full router and expert inference, indexing and ranking. Both use resident models and reference representations; neither measures application-specific guidance delivery. The two separate profiles characterize selective computation within their respective measurement boundaries.

The complete timing evidence, including median and 95th-percentile values for all six indoor CPU breadths, is provided in [CPU records](results/cpu/) and [GPU records](results/gpu/).

## Repository and evidence map

| Directory | Contents |
| --- | --- |
| `configs/` | Frozen indoor and seasonal experiment settings |
| `src/` | Model training, routing, candidate generation and ranking implementations |
| `manifests/` | Data partitions, image fingerprints, reference order, cluster assignments and ground truth |
| `results/` | Per-query predictions, indoor controls, benchmark outcomes, paired uncertainty and CPU/GPU profiles |
| `scripts/` | Numerical verification, figure regeneration and authorized-data experiment entry points |
| `tests/` | Ranking unit tests |
| `figures/` | Reconstructed numerical research figure |
| `docs/` | Reproducibility, data provenance, evidence inventory and manuscript correspondence |

- [Reproducibility instructions](docs/REPRODUCIBILITY.md)
- [Research evidence inventory](docs/EVIDENCE.md)
- [Data access and licensing](docs/DATA.md)
- [Manuscript-to-evidence map](docs/PAPER_MAP.md)
- [Source provenance and checksums](docs/SOURCE_PROVENANCE.csv)

## Citation and research provenance

When citing RoboGuide, reference the associated manuscript and this research software version. Machine-readable software citation metadata is provided in [CITATION.cff](CITATION.cff).

**Permanent research archive:** [RoboGuide v1.0.0](https://github.com/saed-alqaraleh/roboguide-vpr/releases/tag/v1.0.0) is archived on Zenodo at [10.5281/zenodo.25421221](https://doi.org/10.5281/zenodo.25421221). This version-specific DOI identifies the frozen software and experimental evidence accompanying the manuscript.

**RoboGuide authors:** Saed Alqaraleh, Abdulmohsen Abduljaleel Bukhamseen, Ahmad El Jouma, Badar Almarri, and A. H. Abdul Hafez. See [author affiliations and contributions](docs/AUTHORS.md).

**Funding:** Deanship of Scientific Research, Vice Presidency for Graduate Studies and Scientific Research, King Faisal University, Saudi Arabia (Project No. KFU260981).

**Related publication:** For the underlying cluster-aware VPR architecture and previously reported route-level comparisons, see Abdul Hafez, Alqaraleh and El Jouma, *Real-time visual place recognition via cluster-aware hierarchical CNNs*, IEEE ICMI 2026. [DOI: 10.1109/ICMI68585.2026.11539770](https://doi.org/10.1109/ICMI68585.2026.11539770).

**Release conditions:** The repository contains the original implementation and derived research records. Source photographs, model weights, and descriptor caches are not redistributed. See [LICENSE](LICENSE) and [data access and licensing](docs/DATA.md) for the applicable access and reuse conditions.
