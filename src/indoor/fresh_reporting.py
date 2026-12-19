"""Matched controls and publication figures generated only from measured rows."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import numpy as np

from fresh_protocol import paired_room_gain, verify_coverage_order
from roboguide_evaluation import rank_routed_candidates, _flat_unit


def flat_room_retrieval(similarities, query_rooms, reference_rooms):
    values = np.asarray(similarities, dtype=float)
    query_rooms, reference_rooms = np.asarray(query_rooms), np.asarray(reference_rooms)
    if values.ndim != 2 or values.shape != (len(query_rooms), len(reference_rooms)) or not np.isfinite(values).all():
        raise ValueError('Flat retrieval matrix and room labels do not align.')
    ranking = np.argsort(-values, axis=1, kind='stable')
    first = (reference_rooms[ranking[:, 0]] == query_rooms).astype(int)
    top3 = np.any(reference_rooms[ranking[:, :3]] == query_rooms[:, None], axis=1).astype(int)
    return {'query_count': len(query_rooms), 'correct_at_1': int(first.sum()), 'correct_at_3': int(top3.sum()),
            'recall_at_1': float(first.mean()), 'recall_at_3': float(top3.mean()),
            'query_correct_at_1': first.tolist(), 'query_correct_at_3': top3.tolist(),
            'ranked_reference_indices': ranking.tolist()}


def validate_seed_alignment(results):
    if not results: raise ValueError('No completed training seeds.')
    configurations = sorted(results[0]['rows'])
    identities = [r['query_id'] for r in results[0]['rows'][configurations[0]]]
    if len(set(identities)) != len(identities): raise ValueError('Duplicate query identities within one seed.')
    for result in results:
        if sorted(result['rows']) != configurations: raise ValueError('Seed configurations differ.')
        for rows in result['rows'].values():
            if [r['query_id'] for r in rows] != identities:
                raise ValueError('Seed query identities or ordering differ; aggregation stopped.')
    return {'seed_count': len(results), 'unique_query_count': len(identities),
            'prediction_count_per_configuration': len(results) * len(identities),
            'configurations': configurations}


def _descriptors(model, tensors, device, batch_size=32):
    import torch
    model.to(device).eval()
    with torch.no_grad():
        features = torch.cat([model.descriptor(torch.stack(tensors[s:s + batch_size]).to(device)).cpu()
                              for s in range(0, len(tensors), batch_size)]).numpy().astype(np.float64)
    return features / np.linalg.norm(features, axis=1, keepdims=True)


def compute_controls(router, references, queries, rooms, device):
    import torch
    ref_rooms, query_rooms = [r['room'] for r in references.records], [q['room'] for q in queries.records]
    with torch.no_grad():
        scores = torch.cat([router(torch.stack(queries.tensors[s:s + 16]).to(device)).cpu()
                            for s in range(0, len(queries), 16)]).numpy()
    ranking = np.argsort(scores, axis=1)[:, ::-1]
    room_indices = np.array([rooms.index(room) for room in query_rooms])
    first = ranking[:, 0] == room_indices
    top3 = np.any(ranking[:, :3] == room_indices[:, None], axis=1)
    router_control = {'query_count': len(queries), 'correct_at_1': int(first.sum()), 'correct_at_3': int(top3.sum()),
                      'recall_at_1': float(first.mean()), 'recall_at_3': float(top3.mean()),
                      'query_correct_at_1': first.astype(int).tolist(), 'query_correct_at_3': top3.astype(int).tolist(),
                      'task': 'top-one/top-three distinct room hypotheses; one router CNN'}
    ref_vectors = np.stack([_flat_unit(tensor) for tensor in references.tensors])
    query_vectors = np.stack([_flat_unit(tensor) for tensor in queries.tensors])
    flat_pixels = flat_room_retrieval(query_vectors @ ref_vectors.T, query_rooms, ref_rooms)
    flat_pixels['representation'] = 'same flattened normalized image vectors as routed final ranking'
    ref_descriptors = _descriptors(router, references.tensors, device)
    query_descriptors = _descriptors(router, queries.tensors, device)
    flat_cnn = flat_room_retrieval(query_descriptors @ ref_descriptors.T, query_rooms, ref_rooms)
    flat_cnn['representation'] = '512-dimensional penultimate descriptor of the same trained router'
    return {'router_only': router_control, 'flat_image_cosine': flat_pixels,
            'flat_router_descriptor': flat_cnn}, ref_vectors


def profile_routing(router, experts, mapping, references, queries, ref_vectors,
                    breadths, device, warmup=3, expected_rows=None):
    """Batch-one full CNN execution. No reused router/expert predictions in timing."""
    import torch
    for model in [router, *experts]: model.to(device).eval()
    cuda = str(device).startswith('cuda')
    def synchronize():
        if cuda: torch.cuda.synchronize(device)
    def infer(query, k):
        batch = query.unsqueeze(0).to(device)
        route_scores = router(batch)[0].detach().cpu().numpy()
        selected = np.argsort(route_scores)[-k:][::-1].tolist()
        expert_scores = {c: experts[c](batch)[0].detach().cpu().numpy() for c in selected}
        return rank_routed_candidates(route_scores, expert_scores, mapping, query,
                                      lambda r: ref_vectors[r], active_counts=(k,),
                                      reference_vectors_are_unit=True)[k]
    rows = {}
    if cuda: torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for k in breadths:
            for index in range(warmup): infer(queries.tensors[index % len(queries)], k)
            synchronize()
            durations = []
            for index, query in enumerate(queries.tensors):
                synchronize()
                start = time.perf_counter()
                prediction = infer(query, k)
                synchronize()
                durations.append((time.perf_counter() - start) * 1000)
                if expected_rows is not None and prediction['ranked_reference_indices'] != expected_rows[k][index]['ranked_reference_indices']:
                    raise ValueError('Timed batch-one predictions differ from recognition predictions; reconcile before reporting.')
            rows[int(k)] = {'mean_ms': float(np.mean(durations)), 'median_ms': float(np.median(durations)),
                            'p95_ms': float(np.quantile(durations, .95)), 'std_ms': float(np.std(durations, ddof=1)),
                            'samples': len(durations), 'samples_ms': durations, 'batch_size': 1, 'precision': 'FP32',
                            'scope': 'preprocessed query transfer, full router, selected full experts, indexing and cosine ranking; resident models and cached reference vectors; excludes IO and image preparation'}
    return {'device': str(device), 'gpu_name': torch.cuda.get_device_name(device) if cuda else None,
            'peak_allocated_mb': torch.cuda.max_memory_allocated(device) / 1024 ** 2 if cuda else None,
            'warmup_per_configuration': warmup, 'by_k': rows}


def write_seed_report(result, controls, mapping, reference_count, queries, seed, output_dir):
    root = Path(output_dir)
    rows = []
    room_labels = [q['room'] for q in queries]
    for k, metrics in result['metrics'].items():
        verify_coverage_order(metrics)
        prediction_rows = result['rows'][k]
        reachable = [sum(len(mapping[c]) for c in row['selected_clusters']) for row in prediction_rows]
        counts = [len(row['candidate_reference_indices']) for row in prediction_rows]
        rows.append({'seed': seed, 'k': k, 'query_count': metrics['query_count'],
                     'correct_at_1': metrics['correct_at_1'], 'correct_at_3': metrics['correct_at_3'],
                     'recall_at_1': metrics['recall_at_1'], 'recall_at_3': metrics['recall_at_3'],
                     'routing_coverage': metrics['routing_coverage'], 'candidate_coverage': metrics['candidate_coverage'],
                     'mean_reachable_reference_count': float(np.mean(reachable)),
                     'mean_reachable_reference_fraction': float(np.mean(reachable)) / reference_count,
                     'mean_returned_candidate_count': float(np.mean(counts)), 'active_experts': k,
                     'pr_auc_legacy': metrics['pr_auc_legacy']})
    with (root / 'routing_sweep.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    gains = paired_room_gain([r['correct_at_3'] for r in result['rows'][1]],
                             [r['correct_at_3'] for r in result['rows'][7]], room_labels)
    (root / 'paired_room_gain.json').write_text(json.dumps(gains, indent=2))
    (root / 'matched_controls.json').write_text(json.dumps(controls, indent=2))
    room_rows = []
    for k, prediction_rows in result['rows'].items():
        for room in sorted(set(room_labels)):
            selected = [r for i, r in enumerate(prediction_rows) if room_labels[i] == room]
            room_rows.append({'seed': seed, 'k': k, 'room': room, 'queries': len(selected),
                              'correct_at_3': sum(r['correct_at_3'] for r in selected),
                              'recall_at_3': np.mean([r['correct_at_3'] for r in selected]).item()})
    with (root / 'room_results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(room_rows[0])); writer.writeheader(); writer.writerows(room_rows)
    return rows, room_rows, gains


def finalize_reports(seed_records, split, config, run_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(run_dir)
    if [entry['seed'] for entry in seed_records] != config['training_seeds']:
        raise ValueError('Not all declared seeds finished in order; no complete report was generated.')
    alignment = validate_seed_alignment([entry['result'] for entry in seed_records])
    values = defaultdict(list)
    for entry in seed_records:
        for row in entry['sweep']: values[row['k']].append(row)
    aggregate = []
    for k, records in sorted(values.items()):
        row = {'k': k, 'training_seed_count': len(records), 'unique_test_query_count': alignment['unique_query_count']}
        for metric in ['recall_at_1', 'recall_at_3', 'routing_coverage', 'candidate_coverage',
                       'mean_reachable_reference_fraction', 'mean_returned_candidate_count']:
            x = np.array([r[metric] for r in records])
            row[metric + '_mean'] = float(x.mean())
            row[metric + '_seed_std'] = float(x.std(ddof=1)) if len(x) > 1 else 0.
        aggregate.append(row)
    with (root / 'aggregate_routing_sweep.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0])); writer.writeheader(); writer.writerows(aggregate)
    control_summary = {}
    for name in ['router_only', 'flat_image_cosine', 'flat_router_descriptor']:
        control_summary[name] = {}
        for metric in ['recall_at_1', 'recall_at_3']:
            x = np.array([entry['controls'][name][metric] for entry in seed_records])
            control_summary[name][metric + '_mean'] = float(x.mean())
            control_summary[name][metric + '_seed_std'] = float(x.std(ddof=1)) if len(x) > 1 else 0.
    primary = seed_records[0]
    summary = {'status': 'all_declared_seeds_complete', 'dataset_audit': split['audit'],
               'alignment': alignment, 'training_seeds': config['training_seeds'], 'primary_seed': primary['seed'],
               'aggregate_routing_sweep': aggregate, 'aggregate_controls': control_summary,
               'primary_seed_paired_room_gain': primary['gains'],
               'validation_selected_breadths': {str(entry['seed']): entry['breadth_selection'] for entry in seed_records},
               'primary_seed_latency': primary['timing']}
    (root / 'final_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    ks = np.array([r['k'] for r in aggregate])
    fig, ax = plt.subplots(figsize=(6.3, 3.4), constrained_layout=True)
    for metric, label, color, marker in [('routing_coverage', 'Routing coverage', '#777777', 's'),
                                        ('recall_at_3', 'RoboGuide Recall@3', '#164d80', 'o')]:
        mean = np.array([r[metric + '_mean'] for r in aggregate]) * 100
        std = np.array([r[metric + '_seed_std'] for r in aggregate]) * 100
        ax.errorbar(ks, mean, yerr=std, label=label, color=color, marker=marker, capsize=3, lw=1.5)
    ax.set(xlabel='Active experts (routing breadth k)', ylabel='Queries (%)', xticks=ks, ylim=(-2, 103))
    ax.grid(axis='y', alpha=.18); ax.legend(frameon=False, loc='best')
    for suffix in ['pdf', 'png']: fig.savefig(root / f'fresh_routing_sweep.{suffix}', dpi=300)
    plt.close(fig)
    rooms = split['audit']['rooms']
    matrix = np.array([[np.mean([r['recall_at_3'] for entry in seed_records for r in entry['room_rows']
                               if r['room'] == room and r['k'] == k]) for k in ks] for room in rooms])
    fig, ax = plt.subplots(figsize=(5.6, 4.3), constrained_layout=True)
    image = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    ax.set(xticks=np.arange(len(ks)), xticklabels=ks, yticks=np.arange(len(rooms)),
           yticklabels=[f'Room {room}' for room in rooms], xlabel='Active experts (k)')
    for i in range(len(rooms)):
        for j in range(len(ks)):
            ax.text(j, i, f'{100 * matrix[i, j]:.0f}', ha='center', va='center',
                    color='white' if matrix[i, j] > .55 else '#202020', fontsize=8)
    fig.colorbar(image, ax=ax, label='Mean Recall@3', shrink=.85)
    for suffix in ['pdf', 'png']: fig.savefig(root / f'fresh_room_recognition.{suffix}', dpi=300)
    plt.close(fig)
    if primary['timing']:
        fig, ax = plt.subplots(figsize=(5.8, 3.6), constrained_layout=True)
        xs = np.array([primary['timing']['by_k'][int(k)]['mean_ms'] for k in ks])
        ys = np.array([r['recall_at_3_mean'] * 100 for r in aggregate])
        ax.plot(xs, ys, color='#164d80', lw=1., alpha=.7)
        ax.scatter(xs, ys, c=ks, cmap='viridis', s=50, edgecolors='white', linewidths=.6)
        for x, y, k in zip(xs, ys, ks): ax.annotate(f'k={k}', (x, y), xytext=(4, 5), textcoords='offset points', fontsize=8)
        ax.set(xlabel='Mean full-pipeline inference latency (ms)', ylabel='Mean Recall@3 (%)', ylim=(-2, 103))
        ax.grid(alpha=.18)
        for suffix in ['pdf', 'png']: fig.savefig(root / f'fresh_accuracy_latency.{suffix}', dpi=300)
        plt.close(fig)
    caption = ('Routing sweep: mean and sample standard deviation across the declared training seeds, '
               'using the same 33 test queries. Candidate coverage equals routing coverage for the '
               'one-room-per-expert semantic task because each selected expert returns a reference. '
               'Room heatmap: mean Recall@3 across training seeds; each room contains three distinct test images. '
               'Accuracy-latency plot: mean Recall@3 across seeds versus batch-one FP32 latency measured '
               'for the declared primary seed; preprocessed inputs and cached reference vectors, full independent CNN execution. '
               'No seed or routing breadth was chosen using test recognition performance.\n')
    (root / 'FIGURE_NOTES.txt').write_text(caption)
    with (root / 'article_results.tex').open('w') as handle:
        a, b = primary['result']['metrics'][1], primary['result']['metrics'][7]
        audit = split['audit']
        handle.write(f'The indoor collection contains {audit["unique_image_count"]} distinct images from 11 rooms. '
                     f'The evaluation reserves 33 queries, three per room, and uses {audit["reference_count"]} references. '
                     f'For the prespecified primary training seed, Active1 and Active7 achieve Recall@3 of '
                     f'{100*a["recall_at_3"]:.2f}\\% ({a["correct_at_3"]}/33) and '
                     f'{100*b["recall_at_3"]:.2f}\\% ({b["correct_at_3"]}/33), respectively. '
                     f'The paired difference is {100*(b["recall_at_3"]-a["recall_at_3"]):.2f} percentage points. '
                     f'The routing sweep additionally evaluates $k\\in\\{{1,2,3,5,7,11\\}}$ across '
                     f'{len(seed_records)} fixed training seeds on the same held-out images.\n')
    return summary
