# RoboGuide: Learning Where to Search and What to Compute in Hierarchical Visual Place Recognition

**Coverage-aware reference search and selective neural execution.**

Saed Alqaraleh · Abdulmohsen Abduljaleel Bukhamseen · Ahmad El Jouma · Badar Almarri · A. H. Abdul Hafez

[Method](#framework) · [Results](#research-highlights) · [Reproduce](#quick-start--verify-the-research-evidence) · [Citation](#citation)

Research implementation and experimental evidence accompanying the journal manuscript. See [author affiliations and funding](docs/AUTHORS.md).

RoboGuide coordinates the reference region that a visual place recognition system can access with the expert networks it executes. A learned router selects a subset of reference clusters; cluster-specific experts retain candidate identities, and a representation-aware ranking stage resolves the final retrieval. This formulation connects reference accessibility to attainable recognition and makes the computational consequences of conditional execution explicit.

## Framework

```mermaid
flowchart TD
  A[Query image] --> B[Learned router]
  B --> C[Top-k cluster selection]
  C --> S[Reachable reference region]
  C --> E[Execute selected experts]
  S --> E
  E --> Q[Retained reference candidates]
  Q --> F[Cosine ranking]
  B -->|Pooled router descriptor| F
  A -->|Image-vector alternative| F
  F --> L[Top-r references]
  L --> G[Semantic place identity / guidance interface]
```

For a fixed router, let S(k) denote the reference region reachable at breadth k, Q(k) the retained candidates, and L(r) the first r ranked references. Their nesting establishes the empirical bounds **Recall@r ≤ candidate coverage ≤ routing coverage**. The differences decompose outcomes exactly: routing exclusion, candidate selection, ranking, and success.

Let `ρ(k)` be the fraction of queries with at least one positive in the reachable region, `η(k)` the fraction with a positive among retained candidates, and `R@r` the fraction with a positive among the first r results. Then
`1 = (1 − ρ) + (ρ − η) + (η − R@r) + R@r`. The smallest validation-selected breadth meeting a specified coverage target controls active expert count; the resulting measured latency also depends on cluster size, inference cost and execution schedule.

## Research highlights

| Scientific question | Observed result |
|---|---|
| Can limited expert activation preserve semantic room recognition? | Validation selected **one expert in all three seeds**, yielding **95.96 ± 1.75%** room Recall@3, with **9.33%** of references reachable on average (33 held-out queries, 11 rooms; SD across training seeds). |
| Can representation choice improve recognition at identical candidate sets? | At seven experts, descriptor ranking improved indoor R@3 from **71.72% to 96.97%** (+25.25 percentage points; room-cluster bootstrap 95% CI 11.11–40.40 pp). |
| How does breadth affect CPU recognition time? | Seed 17, two-thread Intel Xeon: **276.8 ms median** at one expert and 76.7% lower median than 11 experts; 594 timing observations across six breadths. |
| Does representation choice transfer unchanged to seasonal frame matching? | At seven experts, image-vector R@3 was 18.13% versus router-descriptor R@3 of 10.17% on 1,622 winter queries. The learned indoor router representation and frozen seasonal representation serve different recognition objectives. |

![Recognition coverage, recall and CPU latency by routing breadth](figures/operating_points.png)
Indoor routing and candidate coverage coincide. Seasonal measurements are available at k = 1 and k = 7 only.

CPU measurement includes preprocessing and recognition, not guidance delivery. GPU measurement excludes image preparation and disk I/O. These are distinct measurement scopes, not a matched cross-device speedup. No integrated physical-device deployment is claimed.

## Quick start — verify the research evidence

Python 3.13 is recommended. No images, GPU, checkpoints or network calls are required after installing NumPy.

```bash
python -m venv .venv
source .venv/bin/activate  # Linux / macOS
python -m pip install -r requirements.txt
python scripts/verify.py
python -m unittest discover -s tests -v
```

On Windows, activate with `.venv\Scripts\activate` instead. The verifier checks the release inventory; reference/query partitions; 3,838 matched query-configuration records; candidate and ranking membership; retrieval metrics and exact stage decomposition; validation-selected breadth; reachable reference fractions; 28 dependence-aware intervals; 132 leave-one-room-out estimates; 594 CPU observations and their output agreement; A100 timing quantiles; seasonal external benchmark recalls.

To regenerate the numerical operating-point figure:

```bash
python -m pip install -r requirements-figures.txt
python scripts/plot_results.py
```

See [evidence structure](docs/EVIDENCE.md), [reproducibility and scope](docs/REPRODUCIBILITY.md), [data acquisition](docs/DATA.md) and [manuscript mapping](docs/PAPER_MAP.md).

## Evidence and implementation

| Directory | Purpose |
|---|---|
| configs/ | Frozen indoor and seasonal experiment settings |
| src/ | Archived training, retrieval and ranking implementation, with local path adaptations |
| manifests/ | Exact split identities, reference ordering, image hashes, seasonal ground truth and cluster mapping |
| results/ | Per-query predictions, matched controls, statistical summaries and component-wise timing observations |
| scripts/ | Offline verifier, numerical figure regeneration and GPU regeneration entry point |
| tests/ | Lightweight ranking checks |
| figures/ | Numerical research figure generated from archived results |

### Seasonal benchmark (common ground truth)

| Method | R@1 (%) | R@3 (%) |
|---|---:|---:|
| Active1, image vector | 5.24 | 6.47 |
| Active1, descriptor | 4.32 | 6.47 |
| Active7, image vector | 13.38 | 18.13 |
| Active7, descriptor | 6.10 | 10.17 |
| Region-VLAD (200,128) | 31.75 | — |
| Region-VLAD (400,256) | 35.33 | — |
| NetVLAD | 15.60 | 25.71 |
| Patch-NetVLAD | 53.95 | 64.92 |

The reference database and positives are shared; the algorithms, learned representations and runtime scopes differ. The full fixed-candidate comparison and interval estimates are retained in the data files.

## Research provenance and data access

The journal study extends the earlier cluster-aware CNN architecture with a coverage–computation formulation, validation-selected operating points, controlled ranking comparisons, dependence-aware uncertainty and measured CPU/GPU profiles. The predecessor study is Abdul Hafez, Alqaraleh and El Jouma, *Real-time visual place recognition via cluster-aware hierarchical CNNs*, IEEE ICMI 2026 ([DOI](https://doi.org/10.1109/ICMI68585.2026.11539770)).

The repository distributes original research implementation and derived numerical evidence, not source photographs, pretrained weights or fitted checkpoints. See [data and licensing](docs/DATA.md) for acquisition and distribution conditions. Statistical and timing replay is independently executable; full model regeneration requires authorized data and compatible environments.

## Citation

When using this software or the associated results, cite the RoboGuide research manuscript and the corresponding repository version. Citation metadata is supplied in [CITATION.cff](CITATION.cff). The journal manuscript is under revision; no journal DOI is assigned here.

## Acknowledgments

Supported by the Deanship of Scientific Research, Vice Presidency for Graduate Studies and Scientific Research, King Faisal University, Saudi Arabia (Project No. KFU260981).
