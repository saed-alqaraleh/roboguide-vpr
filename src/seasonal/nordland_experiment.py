"""Paired RoboGuide experiment; one GPU or two disjoint expert-training workers."""
import csv
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from nordland_data import digest, atomic_json, atomic_numpy, prepare_protocol
from nordland_training import (initialize_base, decode_gray, normalized_tensor, feature_cache,
                               train_head, atomic_torch_save)
from roboguide_evaluation import _ReferenceCache, _summarize, rank_routed_candidates


def wait_for(path, description):
    path = Path(path); waited = 0
    while not path.is_file():
        if waited % 60 == 0: print(description, f'({waited}s)', flush=True)
        time.sleep(10); waited += 10


def fingerprints():
    root = Path(__file__).parent
    return {name: digest(root / name) for name in
            ['nordland_data.py', 'nordland_training.py', 'nordland_experiment.py', 'roboguide_evaluation.py']}


def load_head(path, protocol_id):
    import torch
    info = json.loads(Path(path).with_suffix('.json').read_text())
    if info['protocol_id'] != protocol_id or digest(path) != info['sha256']:
        raise ValueError(f'Incomplete or different completed model: {path}')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload['protocol_id'] != protocol_id: raise ValueError(f'Model belongs to a different protocol: {path}')
    head = torch.nn.Linear(512, payload['output_count'])
    head.load_state_dict(payload['state_dict'])
    return head.eval()


def shared_training_data(protocol, protocol_id, config, run, role, device):
    import torch
    shared = run / 'shared'; shared.mkdir(exist_ok=True)
    ready = shared / 'READY.json'
    if role == 'B': wait_for(ready, 'Worker B is waiting for Worker A to finish the reference feature cache.')
    base, source = initialize_base(shared)
    if ready.is_file():
        manifest = json.loads(ready.read_text())
        if manifest['protocol_id'] != protocol_id or manifest['initialization']['sha256'] != source['sha256']:
            raise ValueError('Shared feature cache protocol/initialization differs from this worker.')
        for name, sha in manifest['sha256'].items():
            if not (shared / name).is_file() or digest(shared / name) != sha: raise ValueError(f'Incomplete shared file: {name}')
        gray = np.load(shared / 'reference_gray.npy', allow_pickle=False)
        features = torch.from_numpy(np.load(shared / 'reference_features.npy', allow_pickle=False))
    else:
        gray = decode_gray(protocol['references'], config['decode_workers'])
        features = feature_cache(base, gray, shared / 'reference_shards', protocol_id, device,
                                 variants=6, batch_size=config['feature_batch_size'])
        atomic_numpy(gray, shared / 'reference_gray.npy')
        atomic_numpy(features.numpy(), shared / 'reference_features.npy')
        atomic_json({'protocol_id': protocol_id, 'initialization': source,
                     'sha256': {name: digest(shared / name) for name in ['reference_gray.npy', 'reference_features.npy']}}, ready)
    if features.shape != (6 * len(protocol['references']), 512): raise ValueError('Reference feature cache size is invalid.')
    base.to(device).eval()
    return base, gray, features, source


def train_and_save(features, indices, labels, output_count, seed, epochs, device, destination,
                   protocol_id, name, config, validation=None, balanced=False):
    complete = destination.with_suffix('.json')
    if complete.is_file():
        info = json.loads(complete.read_text())
        if info['protocol_id'] != protocol_id or digest(destination) != info['sha256']:
            raise ValueError(f'Completed model checkpoint differs: {destination}')
        print(f'Reusing completed {name}.', flush=True)
        return
    head, report = train_head(features, indices, labels, output_count, seed, epochs=epochs, device=device,
                              path=destination.with_suffix('.training.pt'), protocol_id=protocol_id,
                              name=name, batch_size=config['training_batch_size'], validation=validation, balanced=balanced)
    atomic_torch_save({'protocol_id': protocol_id, 'output_count': output_count, 'state_dict': head.state_dict()}, destination)
    atomic_json({'protocol_id': protocol_id, 'sha256': digest(destination), 'report': report}, complete)


def train_seed(seed, protocol, protocol_id, features, config, seed_dir, role, device):
    seed_dir.mkdir(exist_ok=True)
    labels = np.asarray(protocol['router_labels'])
    origins = np.repeat(np.arange(len(labels)), 6)
    if role != 'B':
        indices = np.flatnonzero(np.isin(origins, protocol['router_train_indices']))
        val_indices = 6 * np.asarray(protocol['router_validation_indices'], dtype=int)
        train_and_save(features, indices, labels[origins[indices]], len(protocol['cluster_mapping']), seed,
                       config['router_epochs'], device, seed_dir / 'router.pt', protocol_id, f'Router seed {seed}', config,
                       validation=(val_indices, labels[np.asarray(protocol['router_validation_indices'])]), balanced=True)
    mapping = protocol['cluster_mapping']
    for cluster, group in enumerate(mapping):
        if role == 'A' and cluster % 2 != 0: continue
        if role == 'B' and cluster % 2 != 1: continue
        indices = np.concatenate([np.arange(6 * index, 6 * index + 6) for index in group])
        local_labels = np.repeat(np.arange(len(group)), 6)
        train_and_save(features, indices, local_labels, len(group), seed + 1000 + cluster,
                       config['expert_epochs'], device, seed_dir / f'expert_{cluster:04d}.pt', protocol_id,
                       f'Expert {cluster + 1}/{len(mapping)} seed {seed}', config)


class GrayDataset:
    def __init__(self, images): self.images = images
    def __len__(self): return len(self.images)
    def __getitem__(self, index): return normalized_tensor(self.images[index]), 0


def verify_metrics(result):
    first_ids = [row['query_id'] for row in result['rows'][1]]
    if len(set(first_ids)) != len(first_ids): raise ValueError('Duplicate query predictions.')
    for k, rows in result['rows'].items():
        if [row['query_id'] for row in rows] != first_ids: raise ValueError('Paired configurations do not align.')
        m = result['metrics'][k]
        if not 0 <= m['recall_at_1'] <= m['recall_at_3'] <= m['candidate_coverage'] <= m['routing_coverage'] <= 1:
            raise ValueError('Recall/candidate/routing coverage ordering violated.')
    for a, b in zip(result['rows'][1], result['rows'][7]):
        if not set(a['candidate_reference_indices']) <= set(b['candidate_reference_indices']):
            raise ValueError('Active1 candidates are not contained in Active7 candidates.')


def evaluate_pairs(router, experts, features, ref_gray, query_gray, protocol, protocol_id, seed_dir, device):
    import torch
    mapping = protocol['cluster_mapping']
    positives = [set(group) for group in protocol['positive_reference_indices']]
    cache = _ReferenceCache(GrayDataset(ref_gray), 128)
    rows = {1: [], 7: []}
    directory = seed_dir / 'prediction_shards'; directory.mkdir(exist_ok=True)
    router.to(device); [head.to(device) for head in experts]
    for start in range(0, len(query_gray), 100):
        stop = min(start + 100, len(query_gray))
        path = directory / f'paired_{start:06d}_{stop:06d}.json'
        if path.is_file():
            shard = json.loads(path.read_text())
            if shard['protocol_id'] != protocol_id or shard['query_ids'] != [r['id'] for r in protocol['queries'][start:stop]]:
                raise ValueError('Saved prediction shard differs from the frozen query manifest.')
            for k in rows: rows[k].extend(shard['rows'][str(k)])
            print(f'Reused paired predictions through query {stop}/{len(query_gray)}.', flush=True)
            continue
        new_rows = {1: [], 7: []}
        with torch.no_grad():
            for q in range(start, stop):
                feature = features[q:q + 1].to(device)
                router_scores = router(feature).softmax(1)[0].cpu().numpy()
                route = np.argsort(router_scores)[-7:][::-1]
                expert_scores = {int(c): experts[int(c)](feature).sigmoid()[0].cpu().numpy() for c in route}
                ranked = rank_routed_candidates(router_scores, expert_scores, mapping, normalized_tensor(query_gray[q]),
                                                cache, active_counts=(1, 7), reference_vectors_are_unit=True)
                for k, prediction in ranked.items():
                    reachable = {r for c in prediction['selected_clusters'] for r in mapping[c]}
                    prediction.update(query_index=q, query_id=str(protocol['queries'][q]['id']), configuration=f'Active{k}',
                                      reference_id=str(protocol['references'][prediction['predicted_reference_index']]['id']),
                                      correct=int(prediction['predicted_reference_index'] in positives[q]),
                                      correct_at_3=int(bool(set(prediction['ranked_reference_indices'][:3]) & positives[q])),
                                      reachable_positive=int(bool(reachable & positives[q])),
                                      candidate_positive=int(bool(set(prediction['candidate_reference_indices']) & positives[q])))
                    new_rows[k].append(prediction)
        atomic_json({'protocol_id': protocol_id, 'query_ids': [r['id'] for r in protocol['queries'][start:stop]],
                     'rows': new_rows}, path)
        for k in rows: rows[k].extend(new_rows[k])
        print(f'Saved paired predictions: {stop}/{len(query_gray)} queries.', flush=True)
    if any(len(values) != len(query_gray) for values in rows.values()): raise ValueError('Incomplete evaluation.')
    result = {'rows': rows, 'metrics': {k: _summarize(values) for k, values in rows.items()},
              'audit': {'reference_count': len(ref_gray), 'query_count': len(query_gray), 'expert_count': len(experts),
                        'ranking': 'cosine on flattened normalized grayscale images; up to three candidates per expert',
                        'neural_accuracy_execution': 'cached frozen CNN features, then each trained classification layer',
                        'training_scope': 'all convolutional weights frozen; learned router and specialist classification layers',
                        'score_for_legacy_pr': 'sigmoid output of the expert corresponding to the winning reference',
                        'legacy_pr_label': 'whether the top-one returned reference is in the ±2-frame ground-truth set',
                        'primary_metrics': ['recall_at_1', 'recall_at_3', 'routing_coverage', 'candidate_coverage'],
                        'timing': 'accuracy cache throughput is not reported as full-CNN inference latency'}}
    verify_metrics(result)
    return result


def profile_full_cnn(base, router, experts, ref_gray, query_gray, protocol, result, config, device, seed):
    import torch
    mapping = protocol['cluster_mapping']
    indices = sorted(np.random.default_rng(config['timing_seed']).choice(
        len(query_gray), min(config['timing_queries'], len(query_gray)), replace=False).tolist())
    cache = _ReferenceCache(GrayDataset(ref_gray), 128)
    for head in [router, *experts]: head.to(device).eval()
    base.to(device).eval()
    durations = {1: [], 7: []}
    with torch.no_grad():
        for k in [1, 7]:
            for q in indices:
                image = normalized_tensor(query_gray[q])
                batch = image.unsqueeze(0)
                # Prepare reference vectors before timing; image preparation is excluded.
                units = {r: cache(r) for r in result['rows'][k][q]['candidate_reference_indices']}
                def infer():
                    current = batch.to(device)
                    scores = router(base(current)).softmax(1)[0].cpu().numpy()
                    route = np.argsort(scores)[-k:][::-1]
                    # Execute an entire ResNet18 separately for EVERY active expert.
                    local = {int(c): experts[int(c)](base(current)).sigmoid()[0].cpu().numpy() for c in route}
                    return rank_routed_candidates(scores, local, mapping, image, lambda r: units[r],
                                                  active_counts=(k,), reference_vectors_are_unit=True)[k]
                for _ in range(config['timing_repeats']):
                    if q == indices[0]:
                        for _ in range(3): infer()
                    torch.cuda.synchronize(device)
                    started = time.perf_counter(); prediction = infer(); torch.cuda.synchronize(device)
                    durations[k].append((time.perf_counter() - started) * 1000)
                    if prediction['ranked_reference_indices'] != result['rows'][k][q]['ranked_reference_indices']:
                        raise ValueError('Full-CNN timed predictions differ from cached-feature predictions; reconcile before reporting latency.')
    return {'gpu': torch.cuda.get_device_name(device), 'seed': seed, 'query_indices': indices,
            'repeats_per_query': config['timing_repeats'], 'batch_size': 1, 'precision': 'FP32',
            'scope': 'preprocessed query transfer, one complete router CNN, k complete expert CNN forwards, indexing and cosine ranking; '
                     'frozen backbone and all learned classifiers resident; excludes disk IO and image preparation',
            'by_k': {k: {'mean_ms': float(np.mean(values)), 'median_ms': float(np.median(values)),
                         'p95_ms': float(np.quantile(values, .95)), 'samples': len(values), 'samples_ms': values,
                         'full_cnn_forwards_per_query': k + 1} for k, values in durations.items()}}


def finalize(run, protocols, protocol_id, config, releases):
    records = []
    for seed in config['training_seeds']:
        path = run / f'seed_{seed}' / 'COMPLETE.json'
        if not path.is_file(): return {'status': 'partial', 'missing_seed': seed}
        record = json.loads(path.read_text())
        if record['protocol_id'] != protocol_id: raise ValueError('Completed seed protocol differs.')
        record['result']['rows'] = {int(k): values for k, values in record['result']['rows'].items()}
        record['result']['metrics'] = {int(k): values for k, values in record['result']['metrics'].items()}
        verify_metrics(record['result']); records.append(record)
    aggregate = {}
    metrics = ['recall_at_1', 'recall_at_3', 'routing_coverage', 'candidate_coverage', 'pr_auc_legacy']
    for k in [1, 7]:
        aggregate[k] = {}
        for metric in metrics:
            values = [entry['result']['metrics'][k][metric] for entry in records]
            defined = all(v is not None for v in values)
            aggregate[k][metric] = {'seed_values': values, 'mean': float(np.mean(values)) if defined else None,
                                     'sd': float(np.std(values, ddof=1)) if defined and len(values) > 1 else None}
    from sklearn.metrics import precision_recall_curve, auc
    baselines = {}
    for name, rows in releases.items():
        selected = [rows[q['id']] for q in protocols['queries']]
        labels, scores = [r['correct'] for r in selected], [r['score'] for r in selected]
        p, r, _ = precision_recall_curve(labels, scores)
        baselines[name] = {'method': 'Region-VLAD; archived release outputs', 'query_count': len(selected),
                           'recall_at_1': float(np.mean(labels)), 'pr_auc_legacy': float(auc(r, p)) if any(labels) else None,
                           'source': protocols['audit']['sources']['release']}
    summary = {'status': 'complete', 'dataset': 'Synthesized Nordland', 'reference_season': 'summer', 'query_season': 'winter',
               'protocol_id': protocol_id, 'training_seeds': config['training_seeds'],
               'reference_count': len(protocols['references']), 'query_count': len(protocols['queries']),
               'expert_count': len(protocols['cluster_mapping']), 'active_configurations': aggregate, 'archived_baselines': baselines,
               'historical_0_838_reproduced': False,
               'reporting': 'Both RoboGuide scores were measured with the same newly trained hierarchy and the complete verified '
                            'Summer-reference/Winter-query protocol. Do not pair either with historical Spring/Fall results. '
                            'Primary retrieval recall uses every query in its denominator; legacy PR-AUC retains the archived correctness-score convention.'}
    atomic_json(summary, run / 'final_summary.json')
    with (run / 'configuration_results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['seed', 'k', 'query_count', 'correct_at_1', 'recall_at_1',
                               'correct_at_3', 'recall_at_3', 'routing_coverage', 'candidate_coverage', 'pr_auc_legacy'])
        writer.writeheader()
        for entry in records:
            for k in [1, 7]: writer.writerow({'seed': entry['seed'], 'k': k,
                                           **{key: entry['result']['metrics'][k][key] for key in writer.fieldnames[2:]}})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout='constrained')
    colors = {1: '#243E58', 7: '#477B78'}
    for k in [1, 7]:
        axes[0].plot([1, 3], [aggregate[k]['recall_at_1']['mean'] * 100, aggregate[k]['recall_at_3']['mean'] * 100],
                     marker='o' if k == 1 else 's', color=colors[k], label=f'Active{k}')
        primary = records[0]['result']['metrics'][k]
        axes[1].plot(primary['recall'], primary['precision'], color=colors[k], label=f'Active{k}', linewidth=1.8)
    axes[0].set(xticks=[1, 3], xticklabels=['Recall@1', 'Recall@3'], ylabel='Retrieval recall (%)', ylim=(0, 100))
    axes[1].set(xlabel='Recall (correctness-score convention)', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.02))
    for axis in axes:
        axis.grid(alpha=.15); axis.spines[['top', 'right']].set_visible(False); axis.legend(frameon=False)
    fig.savefig(run / 'Nordland_Active1_Active7.pdf'); fig.savefig(run / 'Nordland_Active1_Active7.png', dpi=300); plt.close(fig)
    archive = run / 'Nordland_Results.zip'
    with zipfile.ZipFile(archive.with_suffix('.zip.inprogress'), 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(run.rglob('*')):
            if path.is_file() and path.suffix.lower() in {'.json', '.csv', '.txt', '.pdf', '.png', '.py', '.md'}:
                bundle.write(path, path.relative_to(run))
    archive.with_suffix('.zip.inprogress').replace(archive)
    print(json.dumps(summary, indent=2), flush=True)
    print('Upload Nordland_Results.zip for the final manuscript/figure consistency check:', archive, flush=True)
    return summary


def run_experiment(dataset_root, run_dir, config, role='SINGLE'):
    import torch
    if role not in ['SINGLE', 'A', 'B']: raise ValueError('WORKER_ROLE must be SINGLE, A, or B.')
    if not config['training_seeds'] or len(set(config['training_seeds'])) != len(config['training_seeds']):
        raise ValueError('Declare at least one unique training seed.')
    if min(config['router_epochs'], config['expert_epochs'], config['training_batch_size'],
           config['feature_batch_size'], config['decode_workers']) < 1: raise ValueError('Epochs, batches and workers must be positive.')
    if config['timing_queries'] < 0 or config['timing_repeats'] < 1: raise ValueError('Invalid timing sample settings.')
    if not torch.cuda.is_available(): raise RuntimeError('Select a Colab GPU runtime; CPU training is not selected automatically.')
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    run = Path(run_dir); run.mkdir(parents=True, exist_ok=True)
    layout_path = run / 'worker_layout.json'
    layout = {'mode': 'single' if role == 'SINGLE' else 'parallel'}
    if role == 'B': wait_for(layout_path, 'Worker B is waiting for Worker A to declare parallel execution.')
    if layout_path.is_file() and json.loads(layout_path.read_text()) != layout:
        raise ValueError('Worker B must accompany an A worker, not a SINGLE worker. Select the mode before starting, '
                         'or use a different RUN_DIR after stopping the other run.')
    if not layout_path.is_file(): atomic_json(layout, layout_path)
    if role == 'B': wait_for(run / 'protocol.json', 'Worker B is waiting for Worker A to freeze the protocol.')
    protocol, protocol_id, releases = prepare_protocol(dataset_root, run, config, fingerprints())
    code_dir = run / 'code'; code_dir.mkdir(exist_ok=True)
    for name in fingerprints():
        content = (Path(__file__).parent / name).read_bytes()
        destination = code_dir / name
        if destination.is_file() and destination.read_bytes() != content: raise ValueError('Saved source differs from this run.')
        destination.write_bytes(content)
    atomic_json({'gpu': torch.cuda.get_device_name(device), 'torch': str(torch.__version__), 'numpy': str(np.__version__),
                 'role': role, 'protocol_id': protocol_id}, run / f'worker_{role}_environment.json')
    base, ref_gray, features, source = shared_training_data(protocol, protocol_id, config, run, role, device)
    atomic_json(source, run / 'initialization.json')
    for seed in config['training_seeds']:
        directory = run / f'seed_{seed}'
        train_seed(seed, protocol, protocol_id, features, config, directory, role, device)
    if role == 'B':
        atomic_json({'status': 'assigned_experts_complete', 'protocol_id': protocol_id}, run / 'worker_B_COMPLETE.json')
        print('Worker B finished. Worker A will evaluate both configurations and write the final report.', flush=True)
        return {'status': 'worker_B_complete'}
    for seed in config['training_seeds']:
        directory = run / f'seed_{seed}'
        for cluster in range(len(protocol['cluster_mapping'])):
            wait_for(directory / f'expert_{cluster:04d}.json', f'Waiting for saved expert {cluster + 1} for seed {seed}.')
    # Query images/features are first prepared after every declared model is trained/selected.
    shared = run / 'shared'
    query_gray = decode_gray(protocol['queries'], config['decode_workers'])
    query_features = feature_cache(base, query_gray, shared / 'query_shards', protocol_id, device,
                                   variants=1, batch_size=1)  # match full batch-one inference numerics
    for seed in config['training_seeds']:
        directory = run / f'seed_{seed}'
        completed = directory / 'COMPLETE.json'
        if completed.is_file():
            if json.loads(completed.read_text())['protocol_id'] != protocol_id: raise ValueError('Completed seed differs.')
            continue
        router = load_head(directory / 'router.pt', protocol_id)
        experts = [load_head(directory / f'expert_{cluster:04d}.pt', protocol_id)
                   for cluster in range(len(protocol['cluster_mapping']))]
        result = evaluate_pairs(router, experts, query_features, ref_gray, query_gray, protocol, protocol_id, directory, device)
        atomic_json(result, directory / 'paired_predictions.json')
        timing = None
        if seed == config['training_seeds'][0] and config['timing_queries']:
            print('Measuring full router/expert CNN execution separately from cached accuracy evaluation...', flush=True)
            timing = profile_full_cnn(base, router, experts, ref_gray, query_gray, protocol, result, config, device, seed)
            atomic_json(timing, directory / 'full_cnn_latency.json')
        atomic_json({'protocol_id': protocol_id, 'seed': seed, 'result': result, 'timing': timing}, completed)
        del router, experts; torch.cuda.empty_cache()
    return finalize(run, protocol, protocol_id, config, releases)
