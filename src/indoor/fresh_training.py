"""Cached training, parallel decoding and full-CNN inference for RoboGuide.

Torch/OpenCV imports are lazy so split/statistic verification needs no GPU.
"""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np

from indoor_assets import _digest


def initialize_backbone(source='places365', local_weights=None):
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    if source == 'imagenet':
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        return model.eval(), {'source': 'torchvision.ResNet18_Weights.IMAGENET1K_V1'}
    if source != 'places365':
        raise ValueError('Choose places365 or imagenet before freezing the protocol.')
    path = Path(local_weights) if local_weights else Path('data/resnet18_places365.pth.tar')
    url = 'http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar'
    if not path.is_file():
        if local_weights:
            raise FileNotFoundError(path)
        print('Downloading the official Places365 initialization (one pretrained CNN).', flush=True)
        torch.hub.download_url_to_file(url, str(path), progress=True)
    payload = torch.load(path, map_location='cpu', weights_only=False, encoding='latin1')
    state = {name.removeprefix('module.'): tensor for name, tensor in payload['state_dict'].items()}
    model = resnet18(weights=None, num_classes=365)
    model.load_state_dict(state)
    return model.eval(), {'source': 'official Places365 ResNet18', 'url': url,
                          'weights_path': str(path), 'sha256': _digest(path)}


def build_cnn(backbone, output_count, seed, is_router=False):
    import torch
    from torch import nn
    torch.manual_seed(seed)

    class RoboGuideCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.is_router = is_router
            self.network = copy.deepcopy(backbone).cpu()
            self.network.fc = nn.Linear(self.network.fc.in_features, output_count)
            for parameter in self.network.parameters(): parameter.requires_grad_(False)
            for component in [self.network.layer4, self.network.fc]:
                for parameter in component.parameters(): parameter.requires_grad_(True)

        def early(self, images):
            net = self.network
            x = net.maxpool(net.relu(net.bn1(net.conv1(images))))
            return net.layer3(net.layer2(net.layer1(x)))

        def cached_descriptor(self, features):
            x = self.network.layer4(features)
            return self.network.avgpool(x).flatten(1)

        def cached_logits(self, features):
            return self.network.fc(self.cached_descriptor(features))

        def descriptor(self, images):
            return self.cached_descriptor(self.early(images))

        def forward(self, images):
            logits = self.cached_logits(self.early(images))
            return torch.softmax(logits, dim=1) if self.is_router else torch.sigmoid(logits)

    return RoboGuideCNN().eval()


def decode_images(records, workers=8, size=227):
    import cv2
    cv2.setNumThreads(1)

    def decode(record):
        image = cv2.imread(record['path'], cv2.IMREAD_GRAYSCALE)
        if image is None: raise ValueError(f'Cannot decode {record["path"]}; no image was skipped.')
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        ok, encoded = cv2.imencode(Path(record['path']).suffix, image)
        if not ok: raise ValueError(f'Cannot prepare {record["path"]}')
        decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        if decoded is None: raise ValueError(f'Cannot round-trip {record["path"]}')
        return decoded

    with ThreadPoolExecutor(max_workers=workers) as executor:
        result = list(executor.map(decode, records))
    return result


def normalized_tensor(gray, variant=0):
    import torch
    from PIL import Image, ImageEnhance, ImageOps
    image = Image.fromarray(gray)
    if variant in [1, 2]: image = ImageEnhance.Brightness(image).enhance({1: .8, 2: 1.2}[variant])
    elif variant in [3, 4]: image = ImageEnhance.Contrast(image).enhance({3: .8, 4: 1.2}[variant])
    elif variant == 5: image = ImageOps.mirror(image)
    elif variant != 0: raise ValueError('Unknown augmentation variant.')
    array = np.repeat(np.asarray(image, dtype=np.float32)[None], 3, axis=0) / 255.
    array = (array - np.array([.485, .456, .406], dtype=np.float32)[:, None, None]) / np.array(
        [.229, .224, .225], dtype=np.float32)[:, None, None]
    return torch.from_numpy(array.copy())


def extract_training_cache(base, references, *, device, workers=8, batch_size=64):
    """Only reference images enter this cache; no held-out test images are passed."""
    import torch
    started = time.perf_counter()
    decoded = decode_images(references, workers)
    origins = np.repeat(np.arange(len(references)), 6)
    variants = np.tile(np.arange(6), len(references))
    extractor = build_cnn(base, 1, 0).to(device).eval()
    features = None
    # no_grad creates ordinary tensors usable by the trainable tail's autograd.
    with torch.no_grad():
        for start in range(0, len(origins), batch_size):
            stop = min(start + batch_size, len(origins))
            batch = torch.stack([normalized_tensor(decoded[origins[j]], int(variants[j]))
                                 for j in range(start, stop)]).to(device)
            output = extractor.early(batch).float().cpu()
            if features is None: features = torch.empty((len(origins), *output.shape[1:]), dtype=torch.float32)
            features[start:stop].copy_(output)
            if start == 0 or stop == len(origins) or stop % (batch_size * 5) == 0:
                print(f'Cached training views: {stop}/{len(origins)}', flush=True)
    extractor.cpu()
    del extractor
    if str(device).startswith('cuda'): torch.cuda.empty_cache()
    return {'features': features, 'origins': origins, 'variants': variants,
            'decoded_references': decoded, 'elapsed_seconds': time.perf_counter() - started}


def _freeze_running_statistics(model):
    import torch
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm): module.eval()


def train_cached(model, cache, indices, labels, *, epochs, device, batch_size=64,
                 seed=17, validation=None, balanced_classes=False, use_amp=True, name='CNN',
                 checkpoint_path=None, checkpoint_every=5, protocol_id=None):
    import torch
    from torch.nn import functional as F
    torch.manual_seed(seed)
    if str(device).startswith('cuda'): torch.cuda.manual_seed_all(seed)
    labels = torch.as_tensor(labels, dtype=torch.long)
    indices = np.asarray(indices, dtype=int)
    if len(indices) != len(labels) or not len(indices): raise ValueError('Training indices and labels differ.')
    model.to(device)
    optimizer = torch.optim.AdamW([
        {'params': model.network.layer4.parameters(), 'lr': .0001},
        {'params': model.network.fc.parameters(), 'lr': .003},
    ], weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    amp = bool(use_amp and str(device).startswith('cuda'))
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    weights = None
    if balanced_classes:
        counts = torch.bincount(labels, minlength=model.network.fc.out_features).float()
        if (counts == 0).any(): raise ValueError('A router class has no training images.')
        weights = (counts.sum() / (len(counts) * counts)).to(device)
    generator = torch.Generator().manual_seed(seed)
    history, best_loss, best_state, best_epoch = [], float('inf'), None, None
    prior_training_seconds = 0.
    start_epoch = 0
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
    if checkpoint_path and checkpoint_path.is_file():
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if saved['protocol_id'] != protocol_id or saved['name'] != name or saved['epochs'] != epochs:
            raise ValueError(f'Checkpoint protocol differs for {name}; do not combine runs.')
        model.network.layer4.load_state_dict(saved['layer4'])
        model.network.fc.load_state_dict(saved['fc'])
        optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler']); generator.set_state(saved['generator_state'])
        torch.set_rng_state(saved['torch_rng'])
        if str(device).startswith('cuda'): torch.cuda.set_rng_state_all(saved['cuda_rng'])
        history, best_loss, best_state, best_epoch = saved['history'], saved['best_loss'], saved['best_state'], saved['best_epoch']
        start_epoch = saved['completed_epochs']
        prior_training_seconds = saved.get('training_seconds', 0.)
        print(f'Resuming {name} after saved epoch {start_epoch}/{epochs}.', flush=True)
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        _freeze_running_statistics(model)
        order = torch.randperm(len(indices), generator=generator).numpy()
        total_loss, correct, seen = 0., 0, 0
        for start in range(0, len(order), batch_size):
            positions = order[start:start + batch_size]
            batch = cache['features'][indices[positions]].to(device)
            targets = labels[positions].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', enabled=amp):
                logits = model.cached_logits(batch)
                loss = F.cross_entropy(logits, targets, weight=weights)
            if not torch.isfinite(loss): raise ValueError(f'Nonfinite training loss in {name}.')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
            scaler.step(optimizer); scaler.update()
            total_loss += float(loss.detach()) * len(positions)
            correct += int((logits.detach().argmax(1) == targets).sum())
            seen += len(positions)
        scheduler.step()
        row = {'epoch': epoch + 1, 'train_loss': total_loss / seen, 'train_accuracy': correct / seen}
        if validation is not None:
            val_indices, val_labels = validation
            model.eval()
            with torch.no_grad():
                val_logits = torch.cat([model.cached_logits(cache['features'][val_indices[s:s + batch_size]].to(device))
                                        for s in range(0, len(val_indices), batch_size)])
                targets = torch.as_tensor(val_labels, dtype=torch.long, device=device)
                val_loss = float(F.cross_entropy(val_logits, targets))
                row.update(validation_loss=val_loss, validation_accuracy=float((val_logits.argmax(1) == targets).float().mean()))
                if val_loss < best_loss:
                    best_loss, best_epoch = val_loss, epoch + 1
                    best_state = {'layer4': _cpu_copy(model.network.layer4.state_dict()),
                                  'fc': _cpu_copy(model.network.fc.state_dict())}
        history.append(row)
        if checkpoint_path and ((epoch + 1) % checkpoint_every == 0 or epoch + 1 == epochs):
            atomic_torch_save({'protocol_id': protocol_id, 'name': name, 'epochs': epochs,
                               'completed_epochs': epoch + 1,
                               'layer4': model.network.layer4.state_dict(), 'fc': model.network.fc.state_dict(),
                               'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                               'scaler': scaler.state_dict(), 'generator_state': generator.get_state(),
                               'torch_rng': torch.get_rng_state(),
                               'cuda_rng': torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else [],
                               'history': history, 'best_loss': best_loss, 'best_state': best_state, 'best_epoch': best_epoch,
                               'training_seconds': prior_training_seconds + time.perf_counter() - started}, checkpoint_path)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(name, row, flush=True)
    if best_state is not None:
        model.network.layer4.load_state_dict(best_state['layer4'])
        model.network.fc.load_state_dict(best_state['fc'])
    model.zero_grad(set_to_none=True)
    model.cpu().eval()
    return model, {'history': history, 'selected_epoch': best_epoch or epochs,
                   'selection': 'minimum_router_validation_cross_entropy' if validation is not None else 'fixed_final_epoch',
                   'training_seconds': prior_training_seconds + time.perf_counter() - started, 'mixed_precision_training': amp}


def _cpu_copy(value):
    import torch
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: _cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list): return [_cpu_copy(v) for v in value]
    if isinstance(value, tuple): return tuple(_cpu_copy(v) for v in value)
    return value


def atomic_torch_save(payload, path):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.inprogress')
    torch.save(_cpu_copy(payload), temporary)
    os.replace(temporary, path)


def save_tail(model, path, metadata):
    import torch
    atomic_torch_save({'layer4': model.network.layer4.state_dict(), 'fc': model.network.fc.state_dict(),
                       'output_count': model.network.fc.out_features, 'is_router': model.is_router,
                       'metadata': metadata}, path)


def restore_tail(base, path):
    import torch
    payload = torch.load(path, map_location='cpu', weights_only=False)
    model = build_cnn(base, payload['output_count'], 0, is_router=payload.get('is_router', False))
    model.network.layer4.load_state_dict(payload['layer4'])
    model.network.fc.load_state_dict(payload['fc'])
    return model.eval(), payload['metadata']


class TensorDataset:
    def __init__(self, tensors, records): self.tensors, self.records = tensors, records
    def __len__(self): return len(self.records)
    def __getitem__(self, index): return self.tensors[index], self.records[index]['room']


def torch_smoke_check(device):
    """Real gradients, cached/full inference equivalence and state restoration."""
    import torch
    from torchvision.models import resnet18
    import tempfile
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = resnet18(weights=None).eval()
    model = build_cnn(base, 3, 17).to(device).eval()
    x = torch.randn(2, 3, 64, 64, device=device)
    with torch.no_grad(): features = model.early(x).detach().cpu()
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x), torch.sigmoid(model.cached_logits(features.to(device))), rtol=1e-5, atol=1e-6)
        router_check = build_cnn(base, 3, 17, is_router=True).to(device).eval()
        torch.testing.assert_close(router_check(x).sum(dim=1), torch.ones(2, device=device))
    before_fc, before_early = model.network.fc.weight.detach().clone(), model.network.conv1.weight.detach().clone()
    cache = {'features': features}
    model, report = train_cached(model, cache, [0, 1], [0, 1], epochs=1, device=device,
                                 batch_size=2, use_amp=False, name='Software smoke check')
    assert not torch.equal(before_fc.cpu(), model.network.fc.weight)
    torch.testing.assert_close(before_early.cpu(), model.network.conv1.weight)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'tail.pt'
        save_tail(model, path, {'smoke': True})
        restored, metadata = restore_tail(base, path)
        with torch.no_grad(): torch.testing.assert_close(model(x.cpu()), restored(x.cpu()))
        first = build_cnn(base, 3, 19)
        checkpoint = Path(directory) / 'training.pt'
        first, _ = train_cached(first, cache, [0, 1], [0, 1], epochs=1, device=device,
                                batch_size=2, use_amp=False, checkpoint_path=checkpoint,
                                checkpoint_every=1, protocol_id='smoke', name='Resume smoke check')
        resumed = build_cnn(base, 3, 19)
        resumed, _ = train_cached(resumed, cache, [0, 1], [0, 1], epochs=1, device=device,
                                  batch_size=2, use_amp=False, checkpoint_path=checkpoint,
                                  checkpoint_every=1, protocol_id='smoke', name='Resume smoke check')
        for name, tensor in first.state_dict().items(): torch.testing.assert_close(tensor, resumed.state_dict()[name])
        # Inject an interruption after an actual saved epoch, then compare the
        # continued optimization with an uninterrupted two-epoch training run.
        baseline = build_cnn(base, 3, 23)
        baseline, _ = train_cached(baseline, cache, [0, 1], [0, 1], epochs=2, device=device,
                                    batch_size=2, seed=23, use_amp=False, name='Uninterrupted smoke check')
        interrupted = build_cnn(base, 3, 23)
        resume_path = Path(directory) / 'interrupted.pt'
        save_function = globals()['atomic_torch_save']
        class InjectedInterruption(RuntimeError): pass
        def save_then_interrupt(payload, destination):
            save_function(payload, destination)
            if payload.get('completed_epochs') == 1: raise InjectedInterruption()
        globals()['atomic_torch_save'] = save_then_interrupt
        try:
            try:
                train_cached(interrupted, cache, [0, 1], [0, 1], epochs=2, device=device,
                             batch_size=2, seed=23, use_amp=False, checkpoint_path=resume_path,
                             checkpoint_every=1, protocol_id='interrupted-smoke', name='Interrupted smoke check')
            except InjectedInterruption:
                pass
        finally:
            globals()['atomic_torch_save'] = save_function
        resumed = build_cnn(base, 3, 23)
        resumed, _ = train_cached(resumed, cache, [0, 1], [0, 1], epochs=2, device=device,
                                  batch_size=2, seed=23, use_amp=False, checkpoint_path=resume_path,
                                  checkpoint_every=1, protocol_id='interrupted-smoke', name='Interrupted smoke check')
        for name, tensor in baseline.state_dict().items(): torch.testing.assert_close(tensor, resumed.state_dict()[name])
    assert metadata['smoke']
    return {'gradient_update': True, 'early_layers_frozen': True,
            'cached_full_forward_equivalence': True, 'checkpoint_restoration': True,
            'optimizer_and_epoch_resume': True, 'interrupted_vs_uninterrupted_optimization': True}
