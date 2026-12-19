"""Read-only asset discovery and room-label recovery for the observed folders."""
from collections import Counter, deque
import hashlib
from pathlib import Path
import re
import time

ROOM = re.compile(r'room([A-Z])(\d+)( \([1-9]\d*\))?\.(?:jpg|jpeg|png)', re.I)
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}


def scan_room_files(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    records, invalid, seen = [], [], {}
    # Prefer the unsuffixed file when verified copies share one room/view.
    for path in sorted(root.rglob('*'), key=lambda p: (' (' in p.stem, str(p))):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        match = ROOM.fullmatch(path.name)
        if not match:
            invalid.append(path.name)
            continue
        room, view = match.group(1).upper(), int(match.group(2))
        identity = f'room{room}{view}'
        if identity in seen:
            original = seen[identity]
            if _digest(original['path']) != _digest(path):
                raise ValueError(f'Ambiguous image identity {identity} within {root}: '
                                 f'{original["name"]!r} and {path.name!r} have different file contents. '
                                 'Both files were retained; verify their room/view labels before evaluation.')
            original['byte_identical_copies'].append({'path': str(path), 'name': path.name})
            continue
        record = {'path': str(path), 'name': path.name, 'room': room,
                  'view': view, 'identity': identity, 'byte_identical_copies': []}
        seen[identity] = record
        records.append(record)
    if invalid:
        raise ValueError(f'Unrecognized room images in {root}; none were skipped: {invalid[:20]}')
    if not records:
        raise ValueError(f'No room images found in {root}.')
    return sorted(records, key=lambda r: (r['room'], r['view']))


def _digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit_split(root, check_content_hash=True, recover_full_heldout=False):
    root = Path(root)
    refs = scan_room_files(root / 'datasetTrain')
    queries = scan_room_files(root / 'datasetTest')
    existing_queries = list(queries)
    digest_cache = {}
    def digest(path):
        if path not in digest_cache: digest_cache[path] = _digest(path)
        return digest_cache[path]
    ref_identity = {r['identity'] for r in refs}
    query_identity = {q['identity'] for q in queries}
    overlap = sorted(ref_identity & query_identity)
    if overlap:
        raise ValueError(f'Train/test image identities overlap: {overlap}')
    if check_content_hash:
        ref_hashes = {digest(r['path']) for r in refs}
        duplicates = [q['name'] for q in queries if digest(q['path']) in ref_hashes]
        if duplicates:
            raise ValueError(f'Test images exactly duplicate training files: {duplicates}')
    ref_rooms, query_rooms = Counter(r['room'] for r in refs), Counter(q['room'] for q in queries)
    if set(query_rooms) - set(ref_rooms):
        raise ValueError(f'Query rooms absent from reference/training split: {sorted(set(query_rooms) - set(ref_rooms))}')
    full_root = next((p for p in [root / 'dataset_all', root / 'dataset' / 'dataset_all', root / 'dataset']
                      if p.is_dir()), None)
    all_records = scan_room_files(full_root) if full_root is not None else None
    unassigned = [] if all_records is None else [r['name'] for r in all_records
                                                if r['identity'] not in ref_identity | query_identity]
    added, recovered = [], False
    candidate_count = None
    if all_records is not None:
        full_lookup = {r['identity']: r for r in all_records}
        remaining = [r for r in all_records if r['identity'] not in ref_identity]
        candidate_count = len(remaining)
        balanced_33 = len(Counter(r['room'] for r in remaining)) == 11 and all(
            n == 3 for n in Counter(r['room'] for r in remaining).values())
        can_recover = (len(all_records) == 275 and len(refs) == 242 and len(remaining) == 33
                       and balanced_33 and len(ref_rooms) == 11
                       and ref_identity <= set(full_lookup)
                       and query_identity <= {r['identity'] for r in remaining})
        if recover_full_heldout and can_recover:
            # Exact content agreement prevents combining two versions with reused names.
            mismatches = [r['name'] for r in refs + existing_queries
                          if digest(r['path']) != digest(full_lookup[r['identity']]['path'])]
            if mismatches:
                raise ValueError(f'dataset_all and the existing split have different file contents '
                                 f'for the same identities: {mismatches[:20]}. Verify dataset versions before deriving 33 queries.')
            existing_lookup = {q['identity']: q for q in existing_queries}
            queries = [existing_lookup.get(r['identity'], r) for r in remaining]
            added = [q['name'] for q in queries if q['identity'] not in query_identity]
            if check_content_hash:
                duplicates = [q['name'] for q in queries if digest(q['path']) in ref_hashes]
                if duplicates: raise ValueError(f'Recovered held-out images duplicate training files: {duplicates}')
            query_rooms = Counter(q['room'] for q in queries)
            recovered = True
    excluded = [q['name'] for q in queries if re.fullmatch(r'room([A-H])(\d+)\.jpg', q['name']) is None]
    copies = [
        {'source_folder': str(folder), 'identity': record['identity'],
         'kept_name': record['name'], 'copy_name': copy['name'], 'copy_path': copy['path']}
        for folder, records in [(root / 'datasetTrain', refs),
                                (root / 'datasetTest', existing_queries),
                                (full_root, all_records or [])]
        for record in records for copy in record['byte_identical_copies']
    ]
    report = {
        'root': str(root), 'reference_count': len(refs), 'query_count': len(queries),
        'reference_room_count': len(ref_rooms), 'query_room_count': len(query_rooms),
        'references_per_room': dict(sorted(ref_rooms.items())),
        'queries_per_room': dict(sorted(query_rooms.items())),
        'raw_dataset_count': None if all_records is None else len(all_records),
        'complete_pool_image_file_count': (None if all_records is None else
                                          sum(1 + len(r['byte_identical_copies']) for r in all_records)),
        'byte_identical_copy_count': len(copies),
        'byte_identical_copies': copies,
        'complete_pool_directory': None if full_root is None else str(full_root),
        'complete_pool_per_room': {} if all_records is None else dict(sorted(Counter(r['room'] for r in all_records).items())),
        'existing_test_folder_count': len(existing_queries),
        'nonreference_images_in_complete_pool': candidate_count,
        'recovered_full_heldout': recovered,
        'additional_queries_from_complete_pool': added,
        'unassigned_raw_images': unassigned,
        'legacy_a_h_excluded_queries': excluded,
        'matches_reported_33_queries': len(queries) == 33,
        'matches_reported_11_rooms': len(ref_rooms) == 11 and len(query_rooms) == 11,
        'exact_train_test_content_overlap_checked': check_content_hash,
        'split_policy': ('all_33_nonreference_images_from_verified_275_242_pool' if recovered
                         else 'all_existing_datasetTest_images; no new split selected'),
    }
    return report, refs, queries


def recover_expert_mapping(clustered_root, cluster_names, reference_records):
    """Map saved expert classes to original room filenames, not guessed offsets."""
    lookup = {r['identity']: i for i, r in enumerate(reference_records)}
    prepared_paths = [None] * len(reference_records)
    mappings, manifest = [], []
    for cluster_index, cluster_name in enumerate(cluster_names):
        train_root = Path(clustered_root) / cluster_name / 'trainEveryImage'
        if not train_root.is_dir():
            raise FileNotFoundError(train_root)
        class_folders = sorted(p for p in train_root.iterdir() if p.is_dir())
        if not class_folders:
            raise ValueError(f'No expert class folders in {train_root}.')
        mapping = []
        for local_index, folder in enumerate(class_folders):
            originals = []
            for path in sorted(folder.iterdir()):
                match = ROOM.fullmatch(path.name) if path.is_file() else None
                if match:
                    identity = f'room{match.group(1).upper()}{int(match.group(2))}'
                    if identity in lookup:
                        originals.append((path, lookup[identity]))
                    else:
                        raise ValueError(f'Saved expert class contains an original image outside datasetTrain: {path}. '
                                         'Check checkpoint training membership before held-out evaluation.')
            if len(originals) != 1:
                raise ValueError(f'Expected one original reference image in {folder}; '
                                 f'found {len(originals)} matching datasetTrain. Check dataset/checkpoint pairing.')
            path, ref = originals[0]
            if prepared_paths[ref] is not None:
                raise ValueError(f'Reference {reference_records[ref]["name"]} appears in multiple expert classes.')
            prepared_paths[ref] = str(path)
            mapping.append(ref)
            manifest.append({'cluster_index': cluster_index, 'cluster_name': cluster_name,
                             'local_index': local_index, 'training_class': folder.name,
                             'reference_index': ref, 'reference_name': reference_records[ref]['name'],
                             'prepared_reference_path': str(path)})
        mappings.append(mapping)
    missing = [reference_records[i]['name'] for i, p in enumerate(prepared_paths) if p is None]
    if missing:
        raise ValueError(f'{len(missing)} references lack saved expert classes: {missing[:20]}. '
                         'Use the dataset and class folders associated with these checkpoints.')
    return mappings, prepared_paths, manifest


def verify_router_training_membership(train_root, reference_records):
    expected = {r['identity'] for r in reference_records}
    actual = set()
    pattern = re.compile(r'room([A-Z])(\d+)(?:-[bshct])?(?: \([1-9]\d*\))?\.(?:jpg|jpeg|png)', re.I)
    for path in Path(train_root).rglob('*'):
        match = pattern.fullmatch(path.name) if path.is_file() else None
        if match:
            actual.add(f'room{match.group(1).upper()}{int(match.group(2))}')
    if actual != expected:
        raise ValueError(f'Router training image identities differ from datasetTrain. '
                         f'Extra identities: {sorted(actual - expected)[:20]}; '
                         f'missing identities: {sorted(expected - actual)[:20]}. Verify the checkpoint/split pairing.')
    return {'verified_router_training_reference_count': len(actual)}


class RoomImageDataset:
    """Prepared training references or in-memory original query preparation."""
    def __init__(self, records, transform, prepared_paths=None, query_mode=None):
        self.records, self.transform = records, transform
        self.prepared_paths, self.query_mode = prepared_paths, query_mode

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from PIL import Image
        record = self.records[index]
        if self.prepared_paths is not None:
            with Image.open(self.prepared_paths[index]) as image:
                image = image.convert('RGB')
        elif self.query_mode == 'legacy_grayscale':
            import cv2
            # Match cell 110: cv2.imread(..., 0), resize to 227, then save/read
            # using the original filename extension. Round-trip stays in memory.
            image = cv2.imread(record['path'], 0)
            if image is None:
                raise ValueError(f'Cannot decode {record["path"]}')
            image = cv2.resize(image, (227, 227), interpolation=cv2.INTER_LINEAR)
            ok, encoded = cv2.imencode(Path(record['path']).suffix, image)
            if not ok:
                raise ValueError(f'Cannot prepare {record["path"]}')
            image = Image.fromarray(cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)).convert('RGB')
        else:
            raise ValueError('Choose prepared reference paths or explicit legacy_grayscale query preparation.')
        return self.transform(image), record['room']


def discover_nordland(root, max_depth=7, budget_seconds=30, max_directories=600):
    """Bounded folder-name inventory; never download or scan all image bytes."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    queue, visited, folders, indexes = deque([(root, 0)]), 0, [], []
    started = time.monotonic()
    while queue and visited < max_directories and time.monotonic() - started < budget_seconds:
        path, depth = queue.popleft()
        visited += 1
        try:
            children = []
            for entry in path.iterdir():
                if time.monotonic() - started >= budget_seconds:
                    break
                if entry.is_dir():
                    if entry.name in {'.git', '.locks', 'node_modules', '__pycache__'}:
                        continue
                    if 'nordland' in entry.name.lower():
                        sample = []
                        for item in entry.iterdir():
                            sample.append({'name': item.name, 'is_directory': item.is_dir()})
                            if len(sample) >= 16: break
                        folders.append({'path': str(entry), 'sample': sample,
                                        'sampling_only': True,
                                        'possible_cache_or_descriptors': any(s in str(entry).lower()
                                                                           for s in ['descriptor', '.cache', 'huggingface', 'compact'])})
                        # Large datasets are not recursively enumerated here.
                    elif depth < max_depth:
                        children.append(entry)
                elif 'nordland' in entry.name.lower() and entry.suffix.lower() in {'.txt', '.csv', '.json'}:
                    indexes.append(str(entry))
            for child in sorted(children, key=lambda p: (p.name.lower() != 'datasets', p.name.lower())):
                queue.append((child, depth + 1))
        except (OSError, PermissionError):
            continue
    return {'folders': folders, 'index_files': indexes, 'directories_visited': visited,
            'stopped_at_budget': bool(queue), 'elapsed_seconds': time.monotonic() - started,
            'inventory_scope': 'bounded folder search with entry samples, not a complete dataset verification'}
