"""Frozen split and paired statistics for the fresh 11-room experiment."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from indoor_assets import scan_room_files, _digest


def prepare_split(pool, seed=20261005, queries_per_room=3,
                  router_validation_per_room=2, expected_rooms=11):
    records = scan_room_files(pool)
    by_hash, aliases, unique = {}, [], []
    physical_count = sum(1 + len(r['byte_identical_copies']) for r in records)
    for original in records:
        record = dict(original)
        record['sha256'] = digest = _digest(record['path'])
        for copy in record['byte_identical_copies']:
            aliases.append({'kept_identity': record['identity'], 'duplicate_path': copy['path'],
                            'sha256': digest})
        if digest in by_hash:
            previous = by_hash[digest]
            if previous['room'] != record['room']:
                raise ValueError(f'Identical file contents have different room labels: '
                                 f'{previous["name"]}, {record["name"]}. Verify labels before training.')
            aliases.append({'kept_identity': previous['identity'], 'duplicate_path': record['path'],
                            'sha256': digest})
        else:
            by_hash[digest] = record
            unique.append(record)
    grouped = defaultdict(list)
    for record in unique: grouped[record['room']].append(record)
    rooms = sorted(grouped)
    if len(rooms) != expected_rooms:
        raise ValueError(f'Expected {expected_rooms} rooms; found {rooms}. No smaller test set was selected.')
    if queries_per_room < 1 or router_validation_per_room < 1:
        raise ValueError('Each room needs positive test and validation counts.')
    rng = np.random.default_rng(seed)
    references, queries, router_train, router_validation = [], [], [], []
    for room in rooms:
        images = grouped[room]
        minimum = queries_per_room + router_validation_per_room + 2
        if len(images) < minimum:
            raise ValueError(f'Room {room} needs at least {minimum} distinct images; found {len(images)}.')
        order = rng.permutation(len(images))
        query_indices = set(order[:queries_per_room].tolist())
        val_indices = set(order[queries_per_room:queries_per_room + router_validation_per_room].tolist())
        for index, image in enumerate(images):
            if index in query_indices:
                queries.append(image)
            else:
                references.append(image)
                (router_validation if index in val_indices else router_train).append(image)
    order_key = lambda r: (r['room'], r['view'])
    for part in [references, queries, router_train, router_validation]: part.sort(key=order_key)
    audit = {'pool_directory': str(Path(pool)), 'physical_file_count': physical_count,
             'unique_image_count': len(unique), 'duplicate_file_count': len(aliases),
             'duplicates': aliases, 'room_count': len(rooms), 'rooms': rooms,
             'images_per_room': dict(sorted(Counter(r['room'] for r in unique).items())),
             'reference_count': len(references), 'test_query_count': len(queries),
             'test_queries_per_room': dict(sorted(Counter(r['room'] for r in queries).items())),
             'references_per_room': dict(sorted(Counter(r['room'] for r in references).items())),
             'router_train_count': len(router_train), 'router_validation_count': len(router_validation),
             'split_seed': seed, 'split_rule': 'seeded random selection of three distinct images per room before augmentation',
             'exact_train_test_hash_overlap': False}
    return {'audit': audit, 'references': references, 'queries': queries,
            'router_train': router_train, 'router_validation': router_validation}


def save_frozen_protocol(split, config, run_dir, read_only=False):
    """Reject conflicting reruns instead of overwriting a split or training recipe."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {'config': config, 'dataset_audit': split['audit'],
               'reference_identities': [r['identity'] for r in split['references']],
               'test_identities': [r['identity'] for r in split['queries']],
               'router_validation_identities': [r['identity'] for r in split['router_validation']]}
    encoded = json.dumps(payload, sort_keys=True, indent=2)
    signature = hashlib.sha256(encoded.encode()).hexdigest()
    path = run_dir / 'protocol.json'
    if path.is_file() and path.read_text() != encoded:
        raise ValueError('This run folder already contains a different frozen protocol. Use a new folder.')
    if read_only:
        if not path.is_file(): raise FileNotFoundError(path)
        return signature
    path.write_text(encoded)
    (run_dir / 'protocol_sha256.txt').write_text(signature + '\n')
    for key in ['references', 'queries', 'router_train', 'router_validation']:
        with (run_dir / f'{key}_manifest.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['identity', 'room', 'view', 'name', 'path', 'sha256'])
            writer.writeheader()
            writer.writerows({k: r[k] for k in writer.fieldnames} for r in split[key])
    return signature


def choose_breadth(scores, labels, candidates=(1, 2, 3, 5, 7, 11), target=.95):
    scores, labels = np.asarray(scores), np.asarray(labels)
    candidates = tuple(sorted(set(candidates)))
    if scores.ndim != 2 or not len(scores) or labels.shape != (len(scores),):
        raise ValueError('Validation scores and room labels must cover the same images.')
    if not np.isfinite(scores).all() or labels.dtype.kind not in 'iu' or np.any(labels < 0) or np.any(labels >= scores.shape[1]):
        raise ValueError('Invalid validation scores or labels.')
    if not 0 < target <= 1 or not candidates or min(candidates) < 1 or max(candidates) > scores.shape[1]:
        raise ValueError('Invalid coverage target or routing breadths.')
    ranked = np.argsort(scores, axis=1)[:, ::-1]
    coverage = {int(k): float(np.any(ranked[:, :k] == labels[:, None], axis=1).mean()) for k in candidates}
    eligible = [k for k in candidates if coverage[k] >= target]
    if not eligible: raise ValueError('No declared routing breadth meets the validation coverage target.')
    return {'selected_k': int(min(eligible)), 'coverage_target': target, 'validation_count': len(labels),
            'coverage_by_k': coverage, 'selection_data': 'router_validation_only'}


def paired_room_gain(active1, active7, rooms, draws=5000, seed=20261005):
    first, second = np.asarray(active1), np.asarray(active7)
    rooms = np.asarray(rooms)
    if first.shape != second.shape or first.shape != rooms.shape or first.ndim != 1 or not len(first):
        raise ValueError('Paired outcomes and room labels must align.')
    if not np.isin(first, [0, 1]).all() or not np.isin(second, [0, 1]).all():
        raise ValueError('Recall outcomes must be binary.')
    labels = np.unique(rooms)
    differences = second.astype(float) - first
    totals = np.array([differences[rooms == room].sum() for room in labels])
    counts = np.array([(rooms == room).sum() for room in labels])
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(labels), size=(draws, len(labels)))
    gains = totals[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return {'gain': float(differences.mean()), 'interval_95': np.quantile(gains, [.025, .975]).tolist(),
            'query_wins': int((differences > 0).sum()), 'query_losses': int((differences < 0).sum()),
            'query_ties': int((differences == 0).sum()), 'room_count': len(labels), 'query_count': len(first),
            'bootstrap_draws': draws, 'bootstrap_unit': 'room; all its paired queries are retained',
            'room_gains': {str(room): float(totals[i] / counts[i]) for i, room in enumerate(labels)}}


def verify_coverage_order(metrics):
    recall, candidates, routing = (float(metrics[k]) for k in ['recall_at_3', 'candidate_coverage', 'routing_coverage'])
    if not 0 <= recall <= candidates + 1e-12 or not candidates <= routing + 1e-12 or not routing <= 1:
        raise ValueError(f'Recall/candidate/routing coverage ordering violated: {metrics}')
