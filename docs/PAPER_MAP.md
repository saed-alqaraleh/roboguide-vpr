# Manuscript-to-evidence map

| Manuscript component | Record | Verification scope |
|---|---|---|
| Table 1 indoor composition | manifests/indoor/* | Counts, partition identity and hash separation |
| Table 2 indoor operating points | results/indoor/aggregate_routing_sweep.csv, results/statistics/paired_predictions.csv | All mean and seed SD values, reachability and retrieval replay |
| Table 3 indoor controls | results/indoor/seed_*/matched_controls.json, indoor_router_only.csv | Router-only counts; exhaustive flat controls and fixed-candidate recall replay |
| Tables 4–5 seasonal recognition and external benchmark | results/seasonal/configuration_results.csv, results/baselines/*, paired_predictions.csv | Recall from ranks and ground truth |
| Table 6 GPU latency | results/gpu/* | Original and learned-ranking sample quantiles |
| Table 7 CPU latency | results/cpu/* | All samples and output identities, median/p95 |
| Ranking dependence analysis | results/statistics/paired_bootstrap.csv, indoor_leave_one_room_out.csv | All intervals and omitted-room estimates |
| Numerical operating-point figure | scripts/plot_results.py | Recreates archived numerical content, not manuscript artwork |
| Historical outdoor and 17 Places comparisons | results/legacy_manuscript_values.csv and manuscript’s cited previous reports | Not independently reconstructed from this archive |
