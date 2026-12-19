# Evidence structure

The frozen records enable direct examination of the accuracy, coverage, candidate retention, representation effects and computational measurements.

| Evidence | Granularity | Interpretation |
|---|---|---|
| `results/statistics/paired_predictions.csv` | 3,838 query–configuration records | Indoor: 33 queries × 3 seeds × 6 breadths; seasonal: 1,622 queries × 2 breadths. Both rankers share candidate identities. |
| `results/statistics/paired_summary.csv` | Domain, seed, breadth, cutoff | Image-vector and descriptor recall, paired gains/losses, routing/candidate coverage. |
| `results/statistics/paired_bootstrap.csv` | Domain, breadth, cutoff, block length | Percentile intervals for descriptor-minus-image recall; room clusters or seasonal moving blocks. |
| `results/statistics/indoor_room_deltas.csv` | Room, breadth, cutoff | Mean paired correctness difference in each room. |
| `results/statistics/indoor_leave_one_room_out.csv` | Omitted room, breadth, cutoff | Sensitivity to excluding an entire room. |
| `results/statistics/descriptor_replay_audit.csv` | Descriptor query shard, seed, breadth | Recorded ranking and score agreement, with source shard hash. |
| `results/indoor/aggregate_routing_sweep.csv` | Breadth | Mean and sample standard deviation across three training seeds. |
| `results/indoor/seed_*/matched_controls.json` | Seed, control | Router-only distinct-room hypotheses and flat retrieval with full 236-image reference set. |
| `results/cpu/cpu_per_query.csv` | Query, breadth, repeat | Component milliseconds, total milliseconds and exact original-output comparisons. |
| `results/cpu/cpu_summary.csv` | Breadth | Median and 95th percentile for components and total recognition time. |
| `results/gpu/` | Domain, breadth, block, ranking configuration | Raw timing samples and summarized A100 timing; distinct execution profiles are not cross-device speedups. |
| `results/baselines/` | External retrieval method, query | NetVLAD/Patch-NetVLAD rank lists and Region-VLAD released top-one outcomes. |

## Reading the paired predictions

- `domain`: indoor or nordland; `seed`: training seed; `k`: active expert count.
- `query_index`, `query_id`: ordering and identity in the associated query manifest.
- `selected_clusters`: indices into the corresponding reference-to-cluster mapping.
- `candidate_ids`: retained reference identifiers (three per active expert in the reported indoor sweep).
- `positive_reference_ids`: valid same-room (indoor) or within ±2 frame (seasonal) references.
- `routing_positive`, `candidate_positive`: indicator that a ground-truth positive remains reachable or retained.
- `image_ranked_ids`, `descriptor_ranked_ids`: permutations of the same candidate set.
- `image_r1`, `image_r3`, `descriptor_r1`, `descriptor_r3`: success at the relevant rank cutoff.
- `image_failure`, `descriptor_failure`: mutually exclusive routing, candidate selection, ranking or success outcomes at rank three.

Proportions are represented on the 0–1 scale in the archived numeric files, except where names explicitly specify percentages. Latency units are milliseconds; timing quantiles are computed over observations, not by adding component-wise quantiles.

The release SHA-256 manifest authenticates the distributed file content. Hashes referring to original source archives, datasets, or models identify external inputs and are not hashes of the sanitized release copies.
