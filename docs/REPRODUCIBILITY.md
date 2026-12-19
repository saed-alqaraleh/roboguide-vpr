# Reproducibility tiers and experimental scope

## Tier 1 — archived numerical evidence replay

Use the README commands. The verifier reconstructs ground truth from the room labels or released seasonal positive sets; reachable sets from exact reference cluster mappings; candidate coverage from retained reference IDs; Recall@1 and Recall@3 from the archived rank lists; and disjoint stage outcomes. It does not infer descriptors or rerun CNNs. The archived descriptor-score replay audit records exact agreement across 3,838 rows in the original verification; feature arrays are withheld here, so that score-level replay is not independently repeated by this package.

The indoor bootstrap retains all three seeds and queries belonging to each sampled room (11 clusters). Seasonal paired bootstrap uses moving blocks of 10, 25, 50 and 100 consecutive observed query positions, 10,000 draws per estimate, seed 20261216; it is conditional on the saved models and queries. No multiplicity correction. Leave-one-room-out sensitivity retains all remaining room outcomes. The indoor 99 observations are repeated evaluations of 33 identities, not independent distinct queries.

The 594 CPU observations are three repetitions of 33 queries at each of six breadths, seed 17, two threads, batch one. Recorded CPU selected clusters, candidate order and output ranking are compared with the original seed-17 output. Original A100 and learned-ranker A100 samples are separate profiles. Region-VLAD top-one recall is verified against released retrieval IDs; legacy PR-AUC is independently regenerated from archived scores.

## Tier 2 — GPU model regeneration (requires authorized resources)

The original source modules have been preserved with portable module names and local weight paths. The wrappers invoke the preserved research entry points; full model training is not tested in this release environment. Obtain matching data, model weights and compatible PyTorch/CUDA, torchvision, OpenCV, Pillow, scikit-learn, scikit-image, pandas and matplotlib as required by the archived source. The archived CPU environment is in results/cpu/environment.json; the A100 profiles used the reported GPU and separate environment. Do not treat modern package versions as exact historical reproductions.

```bash
python scripts/run_experiment.py indoor --data data/indoor --output outputs/new_indoor --weights data/resnet18_places365.pth.tar
python scripts/run_experiment.py seasonal --data data/nordland --output outputs/new_seasonal --weights data/resnet18_places365.pth.tar
```

Use an empty run directory. The indoor protocol removes exact duplicates, freezes three queries per room and two validation references per room, and trains seeds 17/29/43. Seasonal uses reference-only HOG grouping (cosine threshold 0.69, capacity 64), training seed 17, fixed breadths 1 and 7, and ±2 frames as positives. The independently authorized historical model checkpoints and full descriptor arrays are needed to reproduce original inference and exact score-level verification. CPU/GPU fresh profiling and external baseline re-inference additionally require the original runtime inputs; only timing/metric replay is validated here. No new training or timing claim is made.

With authorized access to the original learned-ranking archive, run
`python scripts/verify_descriptors.py path/to/extracted/learned-ranking-results`.
This optional workflow was tested on the original archive: all 3,838 rankings
and all 35 feature shard hashes matched, with maximum cosine score difference zero.
Feature arrays are not redistributed in this repository.
