# RoboGuide: Learning Where to Search and What to Compute in Hierarchical Visual Place Recognition

![Verify archived evidence](https://github.com/saed-alqaraleh/roboguide-vpr/actions/workflows/verify.yml/badge.svg?branch=main)

**Coverage-aware visual place recognition through selective search, conditional neural computation, and representation-aware ranking.**

Visual place recognition is not only a question of which reference best matches a query. In a resource-constrained system, two decisions precede that comparison: **where should the system search, and how much neural computation should it activate?**

RoboGuide addresses these coupled decisions through a hierarchical framework in which learned routing controls both the reference region accessible to a query and the specialist networks executed to recognize it. Rather than treating routing as an intermediate classification step, the framework makes its consequences for recognition and computational cost explicit. It establishes routing coverage as an upper bound on attainable retrieval recall, decomposes recognition outcomes into exact stage-level components, and selects operating points through a validation-defined coverage requirement.

Controlled indoor and seasonal experiments connect this formulation to measurable recognition outcomes, representation-dependent ranking, and batch-one CPU/GPU execution. In particular, the indoor results demonstrate how a system can achieve high semantic room recognition while exposing only a small fraction of its reference database to retrieval.

## Research highlights

- **Coverage–computation formulation.** The same routing breadth determines accessible references and the number of active experts. A nested-set formulation connects routing, candidate retention, and ranked recognition.
- **Exact recognition decomposition.** A retrieval failure is attributable to routing exclusion, candidate-selection loss, or ranking loss. These disjoint outcomes reveal how additional search can expand coverage without necessarily improving top-ranked recognition.
- **Coverage-constrained operating-point selection.** A fixed validation coverage target determines the smallest routing breadth before held-out evaluation, providing a principled alternative to selecting the expert count on test recall.
- **Representation-aware ranking.** Matched candidate experiments isolate the effect of image-vector and learned router-descriptor similarity across semantic indoor recognition and seasonal frame retrieval.
- **Resource-aware execution.** Measured CPU and A100 GPU profiles connect the number of active experts to recognition latency and separate inference, preprocessing, indexing, and ranking costs.

### Quantitative findings

| Scientific question | Observed result |
| --- | --- |
| How much of the indoor reference database must be accessible? | The 95% validation coverage target selects **one expert in all three training seeds**, with **95.96 ± 1.75%** held-out room Recall@3 and only **9.33%** of references reachable on average. |
| Does greater coverage guarantee better recognition? | With image-vector ranking, increasing indoor routing breadth from one to seven raises coverage from 95.96% to 100%, while Recall@3 changes from **95.96% to 71.72%**. |
| Can the ranking representation recover recognition at identical candidate sets? | At seven experts, router-descriptor ranking increases indoor Recall@3 from **71.72% to 96.97%** (+25.25 percentage points; room-cluster bootstrap 95% CI: 11.11–40.40 pp). |
| How much CPU time can selective execution save? | In the matched, two-thread Xeon profile, median recognition latency decreases from **1,185.5 ms to 276.8 ms** (11 versus one expert; **76.7% reduction**). |
| What is the corresponding GPU operating point? | In the original matched A100 profile, median indoor recognition latency is **7.75 ms** at one expert versus 45.50 ms at 11 experts. |
| Does the same ranking representation transfer to seasonal recognition? | At seven experts, image-vector Recall@3 is **18.13%** versus **10.17%** for the router descriptor on 1,622 winter queries, revealing the importance of the representation relative to the recognition task. |

Indoor recognition values aggregate three training seeds over the same 33 held-out queries from 11 rooms; ± denotes seed standard deviation. CPU measurements include local image preparation and recognition; the A100 profile begins with a preprocessed query. Both exclude guidance delivery, and the profiles are not a matched cross-device speedup comparison.

![RoboGuide operating points: routing and candidate coverage, retrieval recall, and CPU latency](figures/operating_points.png)

*Recognition and computational operating points reconstructed from the archived experimental records. Indoor routing and candidate coverage coincide in the measured protocol; seasonal results are available at breadths one and seven.*

## Framework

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
    L --> G["Recognized place / guidance interface"]
```

For a fixed router, let $S_k(q)$ denote the reference region accessible to query $q$, $Q_k(q)$ the retained candidates, and $L_{k,r}(q)$ its first $r$ ranked references. By construction,

$$
L_{k,r}(q) \subseteq Q_k(q) \subseteq S_k(q).
$$

Let $\rho(k)$ be routing coverage, $\eta(k)$ candidate coverage, and $R_r(k)$ Recall@$r$: the respective fractions of queries with at least one positive reference in each set. The nesting gives an exact empirical ordering,

$$
R_r(k) \leq \eta(k) \leq \rho(k),
$$

and the following exhaustive recognition decomposition:

$$
1 = (1-\rho(k)) + (\rho(k)-\eta(k)) + (\eta(k)-R_r(k)) + R_r(k).
$$

| Component | Interpretation |
| --- | --- |
| $1-\rho(k)$ | Routing exclusion |
| $\rho(k)-\eta(k)$ | Candidate-selection loss |
| $\eta(k)-R_r(k)$ | Ranking loss |
| $R_r(k)$ | Successful retrieval |

For a target coverage $\tau$, the validation protocol selects the smallest admissible breadth,

$$
k^\star = \min\{k:\rho_{\mathrm{val}}(k)\geq\tau\}.
$$

This selects the active expert count, not a universal latency bound. Actual runtime also depends on the selected networks, execution schedule and ranking workload. The empirical study examines these costs directly.

## Experimental evidence

### Indoor semantic place recognition

The protocol retains 236 references and 33 held-out queries spanning 11 rooms, with a reference-only router training/validation partition. Three training seeds (17, 29 and 43) are evaluated at six routing breadths.

| Active experts | Reachable references (%) | Routing coverage (%) | Image-vector R@3 (%) | CPU median (ms) |
| ---: | ---: | ---: | ---: | ---: |
| **1** | **9.33** | **95.96** | **95.96** | **276.8** |
| 2 | 19.42 | 95.96 | 94.95 | 370.9 |
| 3 | 29.23 | 95.96 | 88.89 | 460.9 |
| 5 | 47.48 | 97.98 | 78.79 | 641.4 |
| 7 | 66.06 | 100.00 | 71.72 | 822.3 |
| 11 | 100.00 | 100.00 | 66.67 | 1,185.5 |

Recognition and reachable-reference fractions are three-seed means. CPU timings use seed 17, batch one, two CPU threads and three measurements per held-out query at each breadth. The descriptor-ranking controls use the identical retained candidates, isolating the effect of ranking representation.

### Seasonal frame retrieval

The Synthesized Nordland protocol uses 1,622 summer references and 1,622 winter queries, with the shared ±2-frame positive criterion. It examines a different recognition granularity under pronounced appearance variation.

| Method | Recall@1 (%) | Recall@3 (%) |
| --- | ---: | ---: |
| RoboGuide (one expert, image vector) | 5.24 | 6.47 |
| RoboGuide (one expert, router descriptor) | 4.32 | 6.47 |
| RoboGuide (seven experts, image vector) | 13.38 | 18.13 |
| RoboGuide (seven experts, router descriptor) | 6.10 | 10.17 |
| Region-VLAD (200,128) | 31.75 | — |
| Region-VLAD (400,256) | 35.33 | — |
| NetVLAD | 15.60 | 25.71 |
| Patch-NetVLAD | 53.95 | 64.92 |

All methods use the common ground truth; their representations, execution procedures and runtime measurement scopes differ. The seasonal comparison distinguishes the routing and representation effects from overall benchmark performance.

## Quick start: verify the archived research evidence

The numerical replay runs on a CPU using Python 3.13 and NumPy. It requires no source photographs, GPU, model checkpoints or descriptor cache after dependency installation.

```bash
git clone https://github.com/saed-alqaraleh/roboguide-vpr.git
cd roboguide-vpr
python -m venv .venv
```

Activate the environment using `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python scripts/verify.py
python scripts/privacy_scan.py
python -m unittest discover -s tests -v
```

The verification workflow covers:

- SHA-256 file integrity, exact reference/query partitions, and validation-selected routing breadth.
- **3,838** matched query-configuration records, routing and candidate membership, rankings, recall, and exact recognition decomposition.
- **28** dependence-aware bootstrap intervals and **132** leave-one-room-out estimates.
- **594** CPU timing records, output agreement, A100 timing quantiles and seasonal baseline recall.
- Ranking unit tests and repository text privacy checks.

GitHub Actions automatically executes these checks on the main branch. The status badge reflects the actual verification workflow rather than a manually assigned status.

To regenerate the numerical operating-point figure:

```bash
python -m pip install -r requirements-figures.txt
python scripts/plot_results.py
```

The replay independently reconstructs numerical results from stored retrieval identities and measurements. Regenerating model predictions or repeating inference timing requires separately authorized data, checkpoints and compatible runtime resources; the full training pipeline has not been rerun by the public verification workflow.

## Repository structure

| Directory | Contents |
| --- | --- |
| `configs/` | Frozen indoor and seasonal experiment settings |
| `src/` | Archived model training, retrieval, routing and ranking implementation |
| `manifests/` | Exact data partitions, image fingerprints, reference order, cluster assignments and ground truth |
| `results/` | Query-level predictions, comparison controls, benchmark records, uncertainty analyses and CPU/GPU profiles |
| `scripts/` | Evidence verification, figure regeneration and model-experiment entry points |
| `tests/` | Ranking unit tests |
| `figures/` | Reconstructed numerical research figure |
| `docs/` | Experimental scope, data provenance, manuscript correspondence and author information |

For detailed instructions and research provenance, see [Reproducibility](docs/REPRODUCIBILITY.md), [Evidence inventory](docs/EVIDENCE.md), [Data access](docs/DATA.md) and [Manuscript-to-evidence map](docs/PAPER_MAP.md). The archived implementation is supplied with the derived numerical evidence; original images, pretrained weights, fitted checkpoints and descriptor arrays are not redistributed.

## Research provenance and citation

RoboGuide extends the earlier cluster-aware CNN architecture with a coverage–computation formulation, validation-selected operating points, matched representation comparisons, dependence-aware uncertainty, and component-wise execution profiles.

The predecessor study is Abdul Hafez, Alqaraleh and El Jouma, *Real-time visual place recognition via cluster-aware hierarchical CNNs*, IEEE ICMI 2026 ([DOI: 10.1109/ICMI68585.2026.11539770](https://doi.org/10.1109/ICMI68585.2026.11539770)).

When using the implementation or experimental evidence, cite the associated RoboGuide manuscript and the repository version. Machine-readable citation metadata is supplied in [CITATION.cff](CITATION.cff). The journal manuscript is under revision; no journal DOI has been assigned here.

**Authors:** Saed Alqaraleh, Abdulmohsen Abduljaleel Bukhamseen, Ahmad El Jouma, Badar Almarri, and A. H. Abdul Hafez. See [author affiliations and contributions](docs/AUTHORS.md).

**Funding:** Supported by the Deanship of Scientific Research, Vice Presidency for Graduate Studies and Scientific Research, King Faisal University, Saudi Arabia (Project No. KFU260981).

**Release conditions:** See [LICENSE](LICENSE) and [data and licensing](docs/DATA.md) for the applicable release conditions.
