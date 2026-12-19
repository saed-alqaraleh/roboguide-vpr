"""Two disjoint Colab workers with persistent Drive checkpoints and reports."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid
import zipfile

import numpy as np

from fresh_protocol import prepare_split, save_frozen_protocol, choose_breadth
from fresh_training import (initialize_backbone, extract_training_cache, build_cnn, train_cached,
                            save_tail, restore_tail, normalized_tensor, decode_images, TensorDataset,
                            atomic_torch_save)
from fresh_reporting import compute_controls, profile_routing, write_seed_report, finalize_reports
from indoor_assets import _digest
from roboguide_evaluation import evaluate_active1_active7, save_evaluation


def _atomic_json(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.inprogress')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temporary, path)


def _atomic_numpy(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.inprogress')
    with temporary.open('wb') as handle: np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def code_fingerprints():
    import fresh_protocol, fresh_training, fresh_reporting, indoor_assets, roboguide_evaluation
    paths = [Path(__file__), *(Path(module.__file__) for module in
                              [fresh_protocol, fresh_training, fresh_reporting, indoor_assets, roboguide_evaluation])]
    return {path.name: _digest(path) for path in paths}


def prepare_shared(split, config, run_dir, role, device, protocol_id):
    import torch
    from torchvision.models import resnet18
    shared = Path(run_dir) / 'shared'
    shared.mkdir(exist_ok=True)
    ready = shared / 'READY.json'
    if role in ['A', 'SINGLE'] and not ready.is_file():
        base, source = initialize_backbone(config['pretraining_source'], config.get('local_pretrained_weights'))
        base.cpu().eval()
        atomic_torch_save({'state_dict': base.state_dict(), 'output_count': base.fc.out_features,
                           'source': source}, shared / 'base.pt')
        cache = extract_training_cache(base, split['references'], device=device,
                                       workers=config['decode_workers'], batch_size=config['feature_batch_size'])
        _atomic_numpy(cache['features'].numpy(), shared / 'training_features.npy')
        _atomic_numpy(np.stack(cache['decoded_references']), shared / 'reference_gray.npy')
        decoded_queries = decode_images(split['queries'], config['decode_workers'])
        _atomic_numpy(np.stack(decoded_queries), shared / 'query_gray.npy')
        manifest = {'protocol_id': protocol_id, 'initialization': source,
                    'cache_seconds': cache['elapsed_seconds'], 'cache_shape': list(cache['features'].shape),
                    'cache_dtype': 'float32',
                    'sha256': {name: _digest(shared / name) for name in
                               ['base.pt', 'training_features.npy', 'reference_gray.npy', 'query_gray.npy']}}
        _atomic_json(manifest, ready)
        print('Shared cache is complete on Drive. Worker B can train now.', flush=True)
        return base, cache, decoded_queries, manifest
    waited = 0
    while not ready.is_file():
        if waited % 60 == 0: print('Waiting for Worker A to finish the shared preparation...', flush=True)
        time.sleep(10); waited += 10
    manifest = json.loads(ready.read_text())
    if manifest['protocol_id'] != protocol_id: raise ValueError('Shared cache protocol differs from this worker.')
    for name, digest in manifest['sha256'].items():
        if _digest(shared / name) != digest: raise ValueError(f'Corrupt or incomplete shared file: {name}.')
    payload = torch.load(shared / 'base.pt', map_location='cpu', weights_only=False)
    base = resnet18(weights=None, num_classes=payload['output_count']).eval()
    base.load_state_dict(payload['state_dict'])
    # Load once into runtime RAM. Training never performs per-batch Drive reads.
    features = torch.from_numpy(np.load(shared / 'training_features.npy', allow_pickle=False))
    references = list(np.load(shared / 'reference_gray.npy', allow_pickle=False))
    queries = list(np.load(shared / 'query_gray.npy', allow_pickle=False))
    cache = {'features': features, 'decoded_references': references,
             'origins': np.repeat(np.arange(len(references)), 6), 'variants': np.tile(np.arange(6), len(references))}
    return base, cache, queries, manifest


def _restore_result(payload):
    payload['result']['rows'] = {int(k): v for k, v in payload['result']['rows'].items()}
    payload['result']['metrics'] = {int(k): v for k, v in payload['result']['metrics'].items()}
    if payload['timing']:
        payload['timing']['by_k'] = {int(k): v for k, v in payload['timing']['by_k'].items()}
    return payload


def run_seed(seed, split, config, base, cache, decoded_queries, run_dir, device, protocol_id, cache_manifest):
    import torch
    seed_dir = Path(run_dir) / f'seed_{seed}'
    seed_dir.mkdir(exist_ok=True)
    complete = seed_dir / 'COMPLETE.json'
    if complete.is_file():
        payload = json.loads(complete.read_text())
        if payload['protocol_id'] != protocol_id: raise ValueError('Completed seed belongs to another protocol.')
        print(f'Seed {seed} already complete; all saved results reused.', flush=True)
        return _restore_result(payload)
    refs, queries, rooms = split['references'], split['queries'], split['audit']['rooms']
    lookup = {record['identity']: i for i, record in enumerate(refs)}
    room_index = {room: i for i, room in enumerate(rooms)}
    checkpoint_dir = seed_dir / 'checkpoints'; checkpoint_dir.mkdir(exist_ok=True)
    original_train = [lookup[r['identity']] for r in split['router_train']]
    router_indices = np.array([i * 6 + j for i in original_train for j in range(6)])
    router_labels = [room_index[refs[cache['origins'][i]]['room']] for i in router_indices]
    val_origins = [lookup[r['identity']] for r in split['router_validation']]
    val_indices = np.array(val_origins) * 6
    val_labels = np.array([room_index[refs[i]['room']] for i in val_origins])

    def train_or_restore(backbone, outputs, indices, labels, name, local_seed, epochs, validation=None, balanced=False):
        tail_path = checkpoint_dir / (name + '_tail.pt')
        if tail_path.is_file():
            model, metadata = restore_tail(base, tail_path)
            if metadata['protocol_id'] != protocol_id or metadata['name'] != name:
                raise ValueError(f'Saved {name} belongs to a different protocol.')
            print(f'Reused completed {name} for seed {seed}.', flush=True)
            return model, metadata['training_report']
        model = build_cnn(backbone, outputs, local_seed, is_router=name == 'router')
        model, report = train_cached(model, cache, indices, labels, epochs=epochs, device=device,
                                     batch_size=config['training_batch_size'], seed=local_seed,
                                     validation=validation, balanced_classes=balanced,
                                     use_amp=config['mixed_precision_training'], name=name,
                                     checkpoint_path=checkpoint_dir / (name + '_resume.pt'),
                                     checkpoint_every=config['checkpoint_every_epochs'], protocol_id=protocol_id)
        save_tail(model, tail_path, {'name': name, 'seed': seed, 'protocol_id': protocol_id,
                                     'training_report': report})
        return model, report

    router, router_report = train_or_restore(base, len(rooms), router_indices, router_labels,
                                             'router', seed * 100, config['router_epochs'],
                                             validation=(val_indices, val_labels), balanced=True)
    router.to(device).eval()
    with torch.no_grad():
        val_scores = torch.softmax(router.cached_logits(cache['features'][val_indices].to(device)), dim=1).cpu().numpy()
    selection = choose_breadth(val_scores, val_labels, candidates=config['routing_breadths'],
                               target=config['validation_coverage_target'])
    _atomic_json(selection, seed_dir / 'validation_selected_breadth.json')
    router.cpu()
    mapping, experts, expert_reports = [], [], []
    for cluster, room in enumerate(rooms):
        members = [i for i, ref in enumerate(refs) if ref['room'] == room]
        mapping.append(members)
        indices = np.array([i * 6 + j for i in members for j in range(6)])
        local_lookup = {ref: local for local, ref in enumerate(members)}
        labels = [local_lookup[int(cache['origins'][i])] for i in indices]
        expert, report = train_or_restore(router.network, len(members), indices, labels,
                                          f'expert_{room}', seed * 100 + cluster + 1, config['expert_epochs'])
        experts.append(expert); expert_reports.append(report)
    _atomic_json({'router': router_report, 'experts': dict(zip(rooms, expert_reports)),
                  'expert_mapping': mapping, 'reference_identities': [r['identity'] for r in refs]},
                 seed_dir / 'training_and_mapping.json')
    _atomic_json({'protocol_id': protocol_id, 'models': [str(p.name) for p in checkpoint_dir.glob('*_tail.pt')]},
                 seed_dir / 'TRAINING_COMPLETE.json')
    capacity = {'router_parameters': sum(p.numel() for p in router.parameters()),
                'expert_parameters': {room: sum(p.numel() for p in expert.parameters()) for room, expert in zip(rooms, experts)},
                'trainable_router_parameters': sum(p.numel() for p in router.parameters() if p.requires_grad),
                'runtime_models': 'one full router plus one full reference-class expert per room'}
    capacity['all_resident_parameters'] = capacity['router_parameters'] + sum(capacity['expert_parameters'].values())
    capacity['fp32_parameter_storage_mb'] = capacity['all_resident_parameters'] * 4 / 1024 ** 2
    _atomic_json(capacity, seed_dir / 'model_capacity.json')
    reference_tensors = [normalized_tensor(gray) for gray in cache['decoded_references']]
    query_tensors = [normalized_tensor(gray) for gray in decoded_queries]
    reference_set, query_set = TensorDataset(reference_tensors, refs), TensorDataset(query_tensors, queries)
    positives = [{r for r, ref in enumerate(refs) if ref['room'] == query['room']} for query in queries]
    result = evaluate_active1_active7(query_set, reference_set, router, experts, mapping, positives,
                                      query_ids=[q['identity'] for q in queries], reference_ids=[r['identity'] for r in refs],
                                      expected_query_count=33, active_counts=config['routing_breadths'],
                                      per_expert_candidates=3, batch_size=config['evaluation_batch_size'],
                                      reference_cache_size=len(refs), device=device)
    metadata = {'protocol_id': protocol_id, 'training_seed': seed, 'split_seed': config['split_seed'],
                'gpu': torch.cuda.get_device_name(device), 'torch_version': str(torch.__version__),
                'initialization': cache_manifest['initialization'], 'training_precision': 'AMP FP16' if config['mixed_precision_training'] else 'FP32',
                'inference_precision': 'FP32', 'preprocessing': 'grayscale, 227x227 original-format round-trip, RGB replication, ImageNet normalization',
                'ground_truth': 'same semantic room as query; all references in that room are positives'}
    save_evaluation(result, seed_dir, metadata)
    controls, ref_vectors = compute_controls(router, reference_set, query_set, rooms, device)
    sweep, room_rows, gains = write_seed_report(result, controls, mapping, len(refs), queries, seed, seed_dir)
    timing = None
    if seed == config['training_seeds'][0] and config['measure_latency']:
        print('Measuring genuine full-CNN routing latency for the primary seed.', flush=True)
        timing = profile_routing(router, experts, mapping, reference_set, query_set, ref_vectors,
                                  config['routing_breadths'], device, expected_rows=result['rows'])
        _atomic_json(timing, seed_dir / 'latency.json')
    payload = {'protocol_id': protocol_id, 'seed': seed, 'result': result, 'controls': controls,
               'sweep': sweep, 'room_rows': room_rows, 'gains': gains, 'breadth_selection': selection,
               'timing': timing, 'metadata': metadata}
    _atomic_json(payload, complete)
    for k in [1, 7]:
        metric = result['metrics'][k]
        print(f'Seed {seed} Active{k}: Recall@3 {metric["correct_at_3"]}/33 '
              f'= {metric["recall_at_3"] * 100:.2f}%', flush=True)
    for model in [router, *experts]: model.cpu()
    torch.cuda.empty_cache()
    return payload


def run_worker(pool, run_dir, config, role='A'):
    import torch
    if role not in ['A', 'B', 'SINGLE']: raise ValueError('Worker role must be A, B or SINGLE.')
    if not torch.cuda.is_available(): raise RuntimeError('Select a Colab GPU runtime before starting this experiment.')
    config = dict(config)
    config['code_sha256'] = code_fingerprints()
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    device = torch.device('cuda:0')
    root = Path(run_dir); root.mkdir(parents=True, exist_ok=True)
    split = prepare_split(pool, seed=config['split_seed'])
    if role == 'B':
        while not (root / 'shared/READY.json').is_file():
            print('Worker B is waiting for Worker A shared preparation.', flush=True); time.sleep(15)
    protocol_id = save_frozen_protocol(split, config, root, read_only=role == 'B')
    if role in ['A', 'SINGLE']:
        code_dir = root / 'code'; code_dir.mkdir(exist_ok=True)
        for name in config['code_sha256']:
            source = Path(__file__).parent / name
            shutil.copyfile(source, code_dir / name)
    _atomic_json({'worker': role, 'torch': str(torch.__version__),
                   'numpy': str(np.__version__), 'gpu': torch.cuda.get_device_name(device),
                   'protocol_id': protocol_id}, root / f'worker_{role}_environment.json')
    base, cache, decoded_queries, cache_manifest = prepare_shared(split, config, root, role, device, protocol_id)
    assigned = config['training_seeds'][:1] if role == 'A' else config['training_seeds'][1:] if role == 'B' else config['training_seeds']
    print('Worker:', role, '| GPU:', torch.cuda.get_device_name(device), '| Assigned seeds:', assigned, flush=True)
    print('Dataset:', split['audit'], flush=True)
    for seed in assigned:
        run_seed(seed, split, config, base, cache, decoded_queries, root, device, protocol_id, cache_manifest)
    if role == 'B':
        print('Worker B finished both confirmation seeds. All files are on Drive.', flush=True)
        return {'worker': 'B', 'status': 'completed', 'run_directory': str(root)}
    waited = 0
    paths = [root / f'seed_{seed}/COMPLETE.json' for seed in config['training_seeds']]
    while not all(path.is_file() for path in paths):
        if waited % 60 == 0:
            print('Primary seed complete. Waiting for confirmation seeds:',
                  [seed for seed, path in zip(config['training_seeds'], paths) if not path.is_file()], flush=True)
        time.sleep(15); waited += 15
    seed_records = [_restore_result(json.loads(path.read_text())) for path in paths]
    if any(entry['protocol_id'] != protocol_id for entry in seed_records): raise ValueError('Worker protocol mismatch.')
    summary = finalize_reports(seed_records, split, config, root)
    archive_path = root / 'RoboGuide_11Room_Results.zip'
    with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in root.rglob('*'):
            relative = path.relative_to(root)
            if path.is_file() and path != archive_path and 'shared' not in relative.parts and 'checkpoints' not in relative.parts and '.inprogress' not in path.name:
                archive.write(path, str(relative))
    print('All declared seeds completed. Results ZIP:', archive_path, flush=True)
    print('Measured article text:', root / 'article_results.tex', flush=True)
    return summary
