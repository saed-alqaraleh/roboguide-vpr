"""Frozen RoboGuide inference for a paired Active1/Active7 evaluation.

The ranking representation and PR construction match the coauthor notebook:
cosine on flattened, preprocessed images; PR scores are the winning expert's
output, and PR labels indicate whether its top-1 returned reference is valid.
This module does not retrain models, infer correspondence from query order,
or use the query dataset as an implicit reference database.
"""
from collections import Counter, OrderedDict
import csv
import json
from pathlib import Path
import re
import time

import numpy as np


def audit_room_queries(directory, expected_count=33, expected_rooms=11):
    """Audit A-Z filenames without the original A-H exclusion."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(p for p in root.rglob('*') if p.is_file()
                   and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    pattern = re.compile(r'room([A-Z])(\d+)\.(?:jpg|jpeg|png)', re.I)
    rooms = Counter()
    accepted, excluded_by_legacy, invalid = [], [], []
    for path in files:
        match = pattern.fullmatch(path.name)
        if not match:
            invalid.append(str(path.relative_to(root)))
            continue
        letter = match.group(1).upper()
        rooms[letter] += 1
        accepted.append(str(path.relative_to(root)))
        # The original expression was case sensitive and only accepted .jpg.
        if re.fullmatch(r'room([A-H])(\d+)\.jpg', path.name) is None:
            excluded_by_legacy.append(str(path.relative_to(root)))
    report = {
        'query_count': len(accepted), 'image_count': len(files),
        'rooms': dict(sorted(rooms.items())), 'files': accepted,
        'legacy_a_h_count': len(accepted) - len(excluded_by_legacy),
        'legacy_excluded_count': len(excluded_by_legacy),
        'legacy_excluded_files': excluded_by_legacy, 'invalid_filenames': invalid,
    }
    if invalid:
        raise ValueError(f'Unrecognized room filenames; none were silently skipped: {invalid}')
    if expected_count is not None and len(accepted) != expected_count:
        raise ValueError(f'Expected {expected_count} queries, found {len(accepted)}. Audit: {report}')
    if expected_rooms is not None and len(rooms) != expected_rooms:
        raise ValueError(f'Expected {expected_rooms} rooms, found {len(rooms)}. Audit: {report}')
    return report


def _scores(values, name):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or not len(arr) or not np.isfinite(arr).all():
        raise ValueError(f'{name} must be a nonempty, finite score vector.')
    return arr


def _flat_unit(image):
    if hasattr(image, 'detach'):
        image = image.detach().cpu().numpy()
    arr = np.asarray(image, dtype=np.float64).reshape(-1)
    length = np.linalg.norm(arr)
    if not np.isfinite(arr).all() or not np.isfinite(length) or length == 0:
        raise ValueError('Cosine requires finite, nonzero image vectors.')
    return arr / length


def _top(scores, count):
    # Preserve the argsort rule used in the original notebook, including ties.
    return np.argsort(scores)[-min(count, len(scores)):][::-1]


def rank_routed_candidates(router_scores, expert_scores, cluster_reference_indices,
                           query_vector, reference_vector, active_counts=(1, 7),
                           per_expert_candidates=3, reference_vectors_are_unit=False):
    router_scores = _scores(router_scores, 'Router')
    counts = tuple(sorted(set(int(k) for k in active_counts)))
    if not counts or min(counts) < 1 or max(counts) > len(router_scores):
        raise ValueError('Requested routing breadth exceeds the router output dimension.')
    if len(cluster_reference_indices) != len(router_scores) or per_expert_candidates < 1:
        raise ValueError('Cluster mapping or candidate count is invalid.')
    route = _top(router_scores, max(counts)).tolist()
    query_unit = _flat_unit(query_vector)
    by_cluster = {}
    for cluster in route:
        if cluster not in expert_scores:
            raise ValueError(f'Missing scores for selected expert {cluster}.')
        scores = _scores(expert_scores[cluster], f'Expert {cluster}')
        mapping = cluster_reference_indices[cluster]
        if len(mapping) != len(scores) or any(int(r) != r or r < 0 for r in mapping):
            raise ValueError(f'Expert {cluster} output-to-reference mapping is invalid.')
        by_cluster[cluster] = [(int(mapping[j]), float(scores[j]))
                               for j in _top(scores, per_expert_candidates)]
    # Each candidate comparison is shared by Active1 and Active7.
    similarities = {}
    for cluster in route:
        for ref, _ in by_cluster[cluster]:
            if ref not in similarities:
                unit = np.asarray(reference_vector(ref), dtype=np.float64).reshape(-1)
                if not reference_vectors_are_unit:
                    unit = _flat_unit(unit)
                if unit.shape != query_unit.shape or not np.isfinite(unit).all():
                    raise ValueError(f'Reference {ref} has an incompatible image vector.')
                similarities[ref] = float(np.clip(np.dot(query_unit, unit), -1., 1.))
    result = {}
    for k in counts:
        candidates = OrderedDict()
        for cluster in route[:k]:
            for ref, confidence in by_cluster[cluster]:
                candidates.setdefault(ref, confidence)
        ids = list(candidates)
        # Stable order reproduces the original strict 'similarity > arg_max'.
        order = np.argsort(-np.array([similarities[r] for r in ids]), kind='stable')
        ranked = [ids[int(j)] for j in order]
        winner = ranked[0]
        result[k] = {
            'selected_clusters': route[:k], 'candidate_reference_indices': ids,
            'ranked_reference_indices': ranked, 'predicted_reference_index': winner,
            'confidence': candidates[winner], 'cosine_similarity': similarities[winner],
        }
    return result


class _ReferenceCache:
    def __init__(self, dataset, max_items):
        self.dataset, self.max_items = dataset, max_items
        self.values = OrderedDict()
        self.hits, self.misses = 0, 0

    def __call__(self, index):
        if index in self.values:
            self.hits += 1
            self.values.move_to_end(index)
            return self.values[index]
        self.misses += 1
        vector = _flat_unit(self.dataset[index][0])
        self.values[index] = vector
        if len(self.values) > self.max_items:
            self.values.popitem(last=False)
        return vector


def _torch_inference(model, images, device):
    import torch
    with torch.inference_mode():
        batch = torch.stack(images).to(device)
        output = model(batch)
    return output.detach().cpu().numpy()


def _summarize(rows):
    from sklearn.metrics import auc, precision_recall_curve
    labels = np.array([r['correct'] for r in rows], dtype=int)
    scores = np.array([r['confidence'] for r in rows], dtype=float)
    # sklearn's no-positive convention gives a misleading area. Mark it undefined.
    precision, recall, thresholds, area = [], [], [], None
    if labels.any():
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        area = float(auc(recall, precision))
        precision, recall, thresholds = precision.tolist(), recall.tolist(), thresholds.tolist()
    return {
        'query_count': len(rows), 'correct_at_1': int(labels.sum()),
        'recall_at_1': float(labels.mean()),
        'correct_at_3': sum(r['correct_at_3'] for r in rows),
        'recall_at_3': sum(r['correct_at_3'] for r in rows) / len(rows),
        'routing_coverage': sum(r['reachable_positive'] for r in rows) / len(rows),
        'candidate_coverage': sum(r['candidate_positive'] for r in rows) / len(rows),
        'pr_auc_legacy': area,
        'pr_status': 'computed' if area is not None else 'undefined_no_correct_returns',
        'precision': precision, 'recall': recall, 'thresholds': thresholds,
    }


def evaluate_active1_active7(query_dataset, reference_dataset, router, experts,
                           cluster_reference_indices, positive_references, *,
                           query_ids=None, reference_ids=None, expected_query_count=None,
                           active_counts=(1, 7), per_expert_candidates=3,
                           batch_size=1, reference_cache_size=128, device=None,
                           inference_fn=None, progress=print):
    """Evaluate every query once and reuse inference across routing settings.

    positive_references[q] is an explicit set of acceptable REFERENCE indices.
    Query dataset labels are deliberately not interpreted as reference indices.
    Batch size 1 best reproduces the original numerical execution; use 8 or 16
    after confirming baseline agreement to improve GPU throughput.
    """
    nquery, nref = len(query_dataset), len(reference_dataset)
    counts = tuple(sorted(set(int(k) for k in active_counts)))
    if not nquery or not nref:
        raise ValueError('Query and reference datasets must both be nonempty.')
    if expected_query_count is not None and nquery != expected_query_count:
        raise ValueError(f'Expected {expected_query_count} queries; the loaded dataset has {nquery}.')
    if len(positive_references) != nquery:
        raise ValueError('Ground truth must cover every query; missing queries cannot be dropped.')
    positives = [set(p) for p in positive_references]
    if any(not p or any(int(r) != r or r < 0 or r >= nref for r in p) for p in positives):
        raise ValueError('Every query needs valid positive reference indices in this database.')
    if len(experts) != len(cluster_reference_indices) or not counts or min(counts) < 1:
        raise ValueError('Expert count, cluster mapping, or routing breadth is invalid.')
    if max(counts) > len(experts):
        raise ValueError('Active7 requires at least seven actual experts; k is never silently reduced.')
    mapped = [int(r) for group in cluster_reference_indices for r in group]
    if any(not group for group in cluster_reference_indices) or any(r < 0 or r >= nref for r in mapped):
        raise ValueError('Expert-to-reference mapping contains empty clusters or out-of-range indices.')
    if set(mapped) != set(range(nref)):
        raise ValueError('Some references have no expert mapping. Check database and training-class order.')
    if batch_size < 1 or reference_cache_size < 1:
        raise ValueError('Batch and cache sizes must be positive.')
    query_ids = list(map(str, range(nquery))) if query_ids is None else list(query_ids)
    reference_ids = list(map(str, range(nref))) if reference_ids is None else list(reference_ids)
    if len(query_ids) != nquery or len(set(query_ids)) != nquery:
        raise ValueError('Query IDs must be unique and cover every query.')
    if len(reference_ids) != nref or len(set(reference_ids)) != nref:
        raise ValueError('Reference IDs must be unique and cover every reference.')
    if inference_fn is None:
        import torch
        device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for model in [router, *experts]:
            model.to(device).eval()
        inference_fn = _torch_inference
    else:
        for model in [router, *experts]:
            if hasattr(model, 'eval'):
                model.eval()
    cache = _ReferenceCache(reference_dataset, reference_cache_size)
    rows = {k: [] for k in counts}
    started = time.perf_counter()
    for start in range(0, nquery, batch_size):
        stop = min(start + batch_size, nquery)
        images = [query_dataset[q][0] for q in range(start, stop)]
        router_batch = np.asarray(inference_fn(router, images, device))
        if router_batch.shape != (stop - start, len(experts)) or not np.isfinite(router_batch).all():
            raise ValueError('Router output dimension does not match the ordered expert list.')
        routes = [_top(score, max(counts)).tolist() for score in router_batch]
        collected = [{} for _ in images]
        for cluster in sorted({c for route in routes for c in route}):
            positions = [i for i, route in enumerate(routes) if cluster in route]
            output = np.asarray(inference_fn(experts[cluster], [images[i] for i in positions], device))
            if output.shape != (len(positions), len(cluster_reference_indices[cluster])):
                raise ValueError(f'Expert {cluster} output size differs from its training-class mapping.')
            if not np.isfinite(output).all():
                raise ValueError(f'Expert {cluster} produced nonfinite scores.')
            for local, position in enumerate(positions):
                collected[position][cluster] = output[local]
        for position, image in enumerate(images):
            q = start + position
            ranked = rank_routed_candidates(
                router_batch[position], collected[position], cluster_reference_indices,
                image, cache, counts, per_expert_candidates, reference_vectors_are_unit=True,
            )
            for k, result in ranked.items():
                candidates = result['candidate_reference_indices']
                reachable = set(r for c in result['selected_clusters']
                                for r in cluster_reference_indices[c])
                result.update({
                    'query_index': q, 'query_id': str(query_ids[q]), 'configuration': f'Active{k}',
                    'reference_id': str(reference_ids[result['predicted_reference_index']]),
                    'correct': int(result['predicted_reference_index'] in positives[q]),
                    'correct_at_3': int(any(r in positives[q] for r in result['ranked_reference_indices'][:3])),
                    'reachable_positive': int(bool(reachable & positives[q])),
                    'candidate_positive': int(bool(set(candidates) & positives[q])),
                })
                rows[k].append(result)
        if progress is not None and (start == 0 or stop == nquery or stop % max(batch_size, 100) == 0):
            progress(f'Processed {stop}/{nquery} queries for {list(rows)}; '
                     f'elapsed {time.perf_counter() - started:.1f} s')
    if any(len(config_rows) != nquery for config_rows in rows.values()):
        raise RuntimeError('Incomplete evaluation: no result may be published.')
    return {
        'rows': rows, 'metrics': {k: _summarize(r) for k, r in rows.items()},
        'audit': {'loaded_query_count': nquery, 'scored_query_count': nquery,
                  'reference_count': nref, 'expert_count': len(experts), 'batch_size': batch_size,
                  'reference_cache_hits': cache.hits, 'reference_cache_misses': cache.misses,
                  'elapsed_seconds': time.perf_counter() - started,
                  'ranking_representation': 'flattened_preprocessed_images_cosine',
                  'pr_score': 'winning_expert_output', 'pr_label': 'top1_matches_ground_truth',
                  'timing_scope': 'paired_offline_evaluation_including_io_and_ranking'},
    }


def imagefolder_mapping(reference_dataset, expert_class_names):
    """Use exact training-class names, replacing counts/6 and offset guessing."""
    reference_by_class = {}
    for index, (_, target) in enumerate(reference_dataset.samples):
        name = reference_dataset.classes[target]
        if name in reference_by_class:
            raise ValueError(f'Multiple images in reference class {name}; specify the intended lookup explicitly.')
        reference_by_class[name] = index
    mappings = []
    for names in expert_class_names:
        if len(set(names)) != len(names):
            raise ValueError('Duplicate expert class names.')
        missing = [name for name in names if name not in reference_by_class]
        if missing:
            raise ValueError(f'Expert classes absent from reference database: {missing[:10]}')
        mappings.append([reference_by_class[name] for name in names])
    reference_ids = [reference_dataset.classes[target] for _, target in reference_dataset.samples]
    return mappings, reference_ids


def read_positive_csv(path, query_ids, reference_ids):
    """CSV columns query_id,reference_id; use several rows for multiple positives."""
    q_lookup, r_lookup = {str(v): i for i, v in enumerate(query_ids)}, {str(v): i for i, v in enumerate(reference_ids)}
    positives = [set() for _ in query_ids]
    with open(path, newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {'query_id', 'reference_id'} <= set(reader.fieldnames):
            raise ValueError('Ground-truth CSV needs query_id and reference_id columns.')
        for row in reader:
            q, r = row['query_id'], row['reference_id']
            if q not in q_lookup or r not in r_lookup:
                raise ValueError(f'Unknown ground-truth ID pair: {q}, {r}')
            positives[q_lookup[q]].add(r_lookup[r])
    missing = [query_ids[i] for i, p in enumerate(positives) if not p]
    if missing:
        raise ValueError(f'Ground truth missing for {len(missing)} queries: {missing[:10]}')
    return positives


def save_evaluation(result, output_directory, metadata=None):
    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=True)
    for k, rows in result['rows'].items():
        with (root / f'Active{k}_predictions.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value) if isinstance(value, list) else value
                                 for key, value in row.items()})
        with (root / f'Active{k}_label_score.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['label', 'score'])
            writer.writerows((r['correct'], r['confidence']) for r in rows)
    summary = {'metrics': result['metrics'], 'audit': result['audit'], 'metadata': metadata or {}}
    (root / 'evaluation_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    return root
