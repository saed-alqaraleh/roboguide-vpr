"""Strict Summer-reference/Winter-query protocol for Synthesized Nordland."""
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import uuid

import numpy as np

SOURCES = {
    'release': 'https://github.com/Ahmedest61/CNN-Region-VLAD-VPR',
    'traversal_roles_and_pickle_schema': 'https://github.com/Ahmedest61/CNN-Region-VLAD-VPR/blob/master/produceResults.py',
    'frame_tolerance': 'https://repository.essex.ac.uk/26329/1/08944012.pdf',
}


def digest(path):
    result = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''): result.update(chunk)
    return result.hexdigest()


def atomic_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.inprogress')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    os.replace(temporary, path)


def atomic_numpy(array, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.inprogress')
    with temporary.open('wb') as handle: np.save(handle, array, allow_pickle=False)
    os.replace(temporary, path)


def _legacy_pickle_bytes(value, encoding, errors='strict'):
    """Reconstruct the Latin-1 bytes emitted by legacy pickle protocols."""
    if (not isinstance(value, str) or not isinstance(encoding, str)
            or encoding.lower().replace('-', '').replace('_', '') != 'latin1' or errors != 'strict'):
        raise pickle.UnpicklingError('Unsupported legacy byte reconstruction.')
    return value.encode('latin1')


class RestrictedUnpickler(pickle.Unpickler):
    """Read the release's dictionaries and numeric scalars, without arbitrary globals."""
    def find_class(self, module, name):
        if module == '_codecs' and name == 'encode':
            return _legacy_pickle_bytes
        if module == 'collections' and name in {'OrderedDict', 'defaultdict'}:
            return {'OrderedDict': OrderedDict, 'defaultdict': defaultdict}[name]
        if module in {'builtins', '__builtin__'} and name in {'list', 'dict', 'set', 'tuple', 'str', 'bytes', 'int', 'float', 'bool'}:
            import builtins
            return getattr(builtins, name)
        if module == 'numpy' and name in {'dtype', 'ndarray'}: return getattr(np, name)
        if module in {'numpy.core.multiarray', 'numpy._core.multiarray'} and name in {'scalar', '_reconstruct'}:
            import importlib
            actual = 'numpy._core.multiarray' if hasattr(np, '_core') else 'numpy.core.multiarray'
            return getattr(importlib.import_module(actual), name)
        raise pickle.UnpicklingError(f'Unexpected pickle global: {module}.{name}')


def frame_id(value):
    if isinstance(value, bytes): value = value.decode('utf-8')
    if isinstance(value, (int, np.integer)): return int(value)
    if not isinstance(value, str): raise ValueError(f'Expected an image name, received {type(value).__name__}')
    # Only numeric release filenames; never silently infer matches from list order.
    match = re.fullmatch(r'(\d+)(?:\.(?:jpg|jpeg|png))?', value, re.I)
    if not match: raise ValueError(f'Unrecognized frame identifier: {value!r}')
    return int(match.group(1))


def scan_images(folder, workers=8, *, return_audit=False):
    """Scan every image; verify same-frame copies before counting them once.

    Copy suffixes are a filesystem convention only. Release ground-truth keys
    still pass through the strict frame_id parser.
    """
    folder = Path(folder)
    if not folder.is_dir(): raise FileNotFoundError(folder)
    records = []
    for path in folder.rglob('*'):
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            match = re.fullmatch(r'(\d+)(?: \(([1-9]\d*)\))?\.(?:jpg|jpeg|png)', path.name, re.I)
            if not match: raise ValueError(f'Unrecognized frame identifier: {path.name!r}')
            records.append({'id': int(match.group(1)), 'name': path.name, 'path': str(path),
                            'room': 0, '_copy_number': int(match.group(2) or 0)})
    if not records: raise ValueError(f'No image files found: {folder}')
    # Prefer the unsuffixed file, then the smallest copy number and stable path.
    records.sort(key=lambda r: (r['id'], r['_copy_number'], r['path']))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        hashes = list(executor.map(digest, [r['path'] for r in records]))
    for record, sha in zip(records, hashes): record['sha256'] = sha
    grouped = defaultdict(list)
    for record in records: grouped[record['id']].append(record)
    unique, copies, retained_copy_names = [], [], []
    for ident, group in grouped.items():
        if len({r['sha256'] for r in group}) != 1:
            details = ', '.join(f"{r['path']} [sha256={r['sha256']}]" for r in group)
            raise ValueError(f'Conflicting image contents for duplicate frame IDs: frame {ident} in {folder}. '
                             f'{details}. No image was discarded; resolve the conflicting files before training.')
        kept = group[0]
        if kept['_copy_number']:
            retained_copy_names.append({'id': ident, 'name': kept['name'], 'path': kept['path'], 'sha256': kept['sha256']})
        for copy in group[1:]:
            copies.append({'id': ident, 'kept_name': kept['name'], 'kept_path': kept['path'],
                           'copy_name': copy['name'], 'copy_path': copy['path'], 'sha256': copy['sha256']})
        unique.append({key: value for key, value in kept.items() if key != '_copy_number'})
    audit = {'folder': str(folder), 'image_file_count': len(records), 'unique_frame_count': len(unique),
             'distinct_image_content_count': len(set(hashes)),
             'byte_identical_same_frame_copy_count': len(copies), 'byte_identical_same_frame_copies': copies,
             'retained_copy_style_filename_count': len(retained_copy_names),
             'retained_copy_style_filenames': retained_copy_names,
             'copy_policy': 'Count each numeric frame ID once only when all its files have identical SHA-256; '
                            'retain the unsuffixed file if available; otherwise retain the smallest copy number. '
                            'Different frame IDs remain separate even when their contents are identical. '
                            'No source file is renamed or deleted.'}
    return (unique, audit) if return_audit else unique


def read_release_results(path):
    path = Path(path)
    if path.stat().st_size > 64 * 1024 ** 2: raise ValueError(f'Unexpectedly large benchmark pickle: {path}')
    with path.open('rb') as handle:
        raw = RestrictedUnpickler(handle, encoding='latin1').load()
    if not isinstance(raw, dict) or not raw: raise ValueError(f'Expected a nonempty result dictionary: {path}')
    rows = {}
    for key, value in raw.items():
        query = frame_id(key)
        if query in rows or not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 4:
            raise ValueError(f'Unexpected result schema or duplicate query {key!r}: {path}')
        if value[1] not in (0, 1): raise ValueError(f'Nonbinary prediction label for {key!r}: {path}')
        score = float(value[2])
        if not np.isfinite(score): raise ValueError(f'Nonfinite prediction score for {key!r}: {path}')
        rows[query] = {'ground_truth': frame_id(value[0]), 'correct': int(value[1]),
                       'score': score, 'retrieved': frame_id(value[3])}
    return rows


def validate_ground_truth(references, queries, releases, radius=2):
    if radius != 2: raise ValueError('This released benchmark protocol uses a fixed ±2-frame tolerance.')
    ref_lookup = {r['id']: i for i, r in enumerate(references)}
    query_ids = {r['id'] for r in queries}
    if not releases: raise ValueError('No release ground-truth records were provided.')
    centers = None
    for name, rows in releases.items():
        if set(rows) != query_ids:
            raise ValueError(f'{name}: query keys differ from the complete Winter folder; '
                             f'missing={sorted(query_ids - set(rows))[:12]}, extra={sorted(set(rows) - query_ids)[:12]}. '
                             'No query subset was selected.')
        current = {q: r['ground_truth'] for q, r in rows.items()}
        if centers is not None and centers != current: raise ValueError('The two release files disagree on ground-truth correspondence.')
        centers = current
        bad = []
        for q, row in rows.items():
            if row['ground_truth'] not in ref_lookup or row['retrieved'] not in ref_lookup:
                raise ValueError(f'{name}: missing ground-truth or retrieved reference for query {q}')
            if int(abs(row['retrieved'] - row['ground_truth']) <= radius) != row['correct']: bad.append(q)
        if bad:
            raise ValueError(f'{name}: archived labels do not match the documented ±2-frame-ID rule for {len(bad)} queries '
                             f'(first: {bad[:12]}). Resolve correspondence before training; tolerance was not adjusted to fit outcomes.')
    positives = []
    for query in queries:
        center = centers[query['id']]
        positives.append([index for ident, index in ref_lookup.items() if abs(ident - center) <= radius])
    return positives, centers


def anchored_clusters(features, threshold=.69, max_size=None):
    """Consecutive HOG groups with an optional reference-only capacity bound."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all(): raise ValueError('Invalid HOG matrix.')
    if not -1 <= threshold <= 1: raise ValueError('Invalid cosine threshold.')
    if max_size is not None and (int(max_size) != max_size or max_size < 1): raise ValueError('Invalid expert capacity.')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    units = np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)
    groups, anchor = [], 0
    while anchor < len(values):
        stop = anchor + 1
        while (stop < len(values) and (max_size is None or stop - anchor < max_size)
               and float(units[anchor] @ units[stop]) >= threshold): stop += 1
        groups.append(list(range(anchor, stop)))
        anchor = stop
    return groups


def reference_hog(references, workers=8):
    from skimage.io import imread
    from skimage.transform import resize
    from skimage.feature import hog
    def one(record):
        image = imread(record['path'])
        if image.ndim == 3 and image.shape[-1] == 4: image = image[:, :, :3]
        image = resize(image, (128, 64))
        return hog(image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                   block_norm='L2-Hys', visualize=False, channel_axis=-1 if image.ndim == 3 else None)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return np.stack(list(executor.map(one, references)))


def router_split(mapping, seed=1701):
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for group in mapping:
        order = rng.permutation(group).tolist()
        count = max(1, round(len(group) * .2)) if len(group) > 1 else 0
        validation.extend(order[:count]); train.extend(order[count:])
    return sorted(train), sorted(validation)


def prepare_protocol(dataset_root, run_dir, config, fingerprints):
    root, run = Path(dataset_root), Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    print('Checking all Summer/Winter filenames and content hashes...', flush=True)
    references, reference_files = scan_images(root / 'summer', config['decode_workers'], return_audit=True)
    queries, query_files = scan_images(root / 'winter', config['decode_workers'], return_audit=True)
    image_file_audit = {'schema_version': 1, 'summer': reference_files, 'winter': query_files}
    atomic_json(image_file_audit, run / 'image_file_audit.json')
    for season, info in [('Summer', reference_files), ('Winter', query_files)]:
        print(f"{season}: {info['image_file_count']} image files, {info['unique_frame_count']} unique frame IDs, "
              f"{info['byte_identical_same_frame_copy_count']} verified identical same-frame copies.", flush=True)
    overlap = {r['sha256'] for r in references} & {r['sha256'] for r in queries}
    if overlap: raise ValueError(f'{len(overlap)} identical image contents occur across reference and query seasons.')
    paths = [root / f'Synthesized_Nordland_{suffix}.pkl' for suffix in ['200_128', '400_256']]
    releases = {path.name: read_release_results(path) for path in paths}
    positives, centers = validate_ground_truth(references, queries, releases, config['frame_radius'])
    data_identity = hashlib.sha256(json.dumps({'references': references, 'queries': queries}, sort_keys=True).encode()).hexdigest()
    hog_ready = run / 'HOG_READY.json'
    if hog_ready.is_file():
        saved = json.loads(hog_ready.read_text())
        if saved['data_identity'] != data_identity or digest(run / 'reference_hog.npy') != saved['sha256']:
            raise ValueError('Saved HOG cache differs from this dataset.')
        features = np.load(run / 'reference_hog.npy', allow_pickle=False)
    else:
        print('Clustering Summer references using HOG only...', flush=True)
        features = reference_hog(references, config['decode_workers'])
        atomic_numpy(features, run / 'reference_hog.npy')
        atomic_json({'data_identity': data_identity, 'sha256': digest(run / 'reference_hog.npy')}, hog_ready)
    # Fixed capacity is chosen before training and uses reference count only.
    # Small pools reduce the capacity to retain >=7 real, nonempty experts.
    requested_capacity = config.get('max_references_per_expert', 64)
    if int(requested_capacity) != requested_capacity or requested_capacity < 1: raise ValueError('Invalid configured expert capacity.')
    capacity = min(int(requested_capacity), max(1, len(references) // 7))
    mapping = anchored_clusters(features, config['hog_cosine_threshold'], max_size=capacity)
    labels = np.empty(len(references), dtype=np.int64)
    for cluster, group in enumerate(mapping): labels[group] = cluster
    train, validation = router_split(mapping, config['split_seed'])
    if len(mapping) < 7: raise ValueError(f'Only {len(mapping)} expert groups were produced; Active7 cannot be evaluated. No clusters were invented.')
    if not validation: raise ValueError('No reference-only router validation images are available.')
    audit = {'dataset': 'Synthesized Nordland', 'reference_season': 'summer', 'query_season': 'winter',
             'reference_count': len(references), 'query_count': len(queries), 'expert_count': len(mapping),
             'reference_image_file_count': reference_files['image_file_count'],
             'query_image_file_count': query_files['image_file_count'],
             'reference_byte_identical_same_frame_copy_count': reference_files['byte_identical_same_frame_copy_count'],
             'query_byte_identical_same_frame_copy_count': query_files['byte_identical_same_frame_copy_count'],
             'expert_sizes': [len(group) for group in mapping], 'router_train_count': len(train),
             'router_validation_count': len(validation), 'frame_tolerance': 2,
             'reference_distinct_content_count': len({r['sha256'] for r in references}),
             'query_distinct_content_count': len({r['sha256'] for r in queries}), 'cross_season_identical_content_count': 0,
             'all_unique_query_frames_included': True,
             'query_evaluation_unit': 'unique numeric frame ID; SHA-256-verified same-frame file copies count once',
             'image_file_audit': 'image_file_audit.json', 'test_images_used_for_training_or_selection': False,
             'ground_truth': 'first field of both release result dictionaries; exact agreement required',
             'clustering': 'natural frame order; consecutive groups anchored at first HOG descriptor; fixed cosine threshold and reference-only capacity bound',
             'maximum_references_per_expert': capacity,
             'capacity_policy': 'min(configured capacity, max(1, floor(reference_count/7))); no query data or outcomes used',
             'singleton_experts': sum(len(group) == 1 for group in mapping),
             'router_validation_policy': '20% of reference image identities per nonsingleton cluster; all their augmentations held out',
             'singleton_validation_policy': 'retained for router training; no validation image available',
             'sources': SOURCES}
    payload = {'config': config, 'audit': audit, 'image_file_audit': image_file_audit,
               'references': references, 'queries': queries,
               'cluster_mapping': mapping, 'router_labels': labels.tolist(), 'router_train_indices': train,
               'router_validation_indices': validation, 'positive_reference_indices': positives,
               'release_sha256': {path.name: digest(path) for path in paths}, 'code_sha256': fingerprints}
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    signature = hashlib.sha256(encoded.encode()).hexdigest()
    protocol_path = run / 'protocol.json'
    if protocol_path.is_file() and protocol_path.read_text() != encoded:
        raise ValueError('This folder contains a different frozen protocol; choose a new RUN_DIR.')
    if not protocol_path.is_file(): atomic_json(payload, protocol_path)
    atomic_json(audit, run / 'dataset_audit.json')
    (run / 'protocol_sha256.txt').write_text(signature + '\n')
    for name, records in [('references', references), ('queries', queries)]:
        with (run / f'{name}_manifest.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    with (run / 'ground_truth.csv').open('w', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(['winter_query_id', 'summer_center_id', 'valid_summer_reference_ids'])
        for query, allowed in zip(queries, positives):
            writer.writerow([query['id'], centers[query['id']], json.dumps([references[i]['id'] for i in allowed])])
    print(json.dumps(audit, indent=2), flush=True)
    return payload, signature, releases
