"""Frozen-convolution CNN training with resumable, small classifier checkpoints."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
from nordland_data import digest, atomic_json, atomic_numpy


def atomic_torch_save(payload, path):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.inprogress')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def initialize_base(shared):
    import torch
    from torchvision.models import resnet18
    shared = Path(shared)
    destination = shared / 'places365_initialization.pth.tar'
    url = 'http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar'
    if not destination.is_file():
        temporary = destination.with_name(destination.name + '.download')
        print('Downloading the official Places365 initialization...', flush=True)
        torch.hub.download_url_to_file(url, str(temporary), progress=True)
        os.replace(temporary, destination)
    payload = torch.load(destination, map_location='cpu', weights_only=False, encoding='latin1')
    state = {key.removeprefix('module.'): value for key, value in payload['state_dict'].items()}
    base = resnet18(weights=None, num_classes=365)
    base.load_state_dict(state)
    base.fc = torch.nn.Identity()
    base.requires_grad_(False).eval()
    return base, {'source': 'official Places365 ResNet18', 'url': url, 'sha256': digest(destination)}


def decode_gray(records, workers=8, size=227):
    import cv2
    cv2.setNumThreads(1)
    def one(record):
        image = cv2.imread(record['path'], cv2.IMREAD_GRAYSCALE)
        if image is None: raise ValueError(f'Cannot decode {record["path"]}; no image was skipped.')
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        ok, encoded = cv2.imencode(Path(record['path']).suffix, image)
        if not ok: raise ValueError(f'Cannot prepare {record["path"]}')
        decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        if decoded is None: raise ValueError(f'Cannot decode the prepared image: {record["path"]}')
        return decoded
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return np.stack(list(executor.map(one, records)))


def normalized_tensor(gray, variant=0):
    import torch
    from PIL import Image, ImageEnhance, ImageOps
    image = Image.fromarray(gray)
    if variant in [1, 2]: image = ImageEnhance.Brightness(image).enhance({1: .8, 2: 1.2}[variant])
    elif variant in [3, 4]: image = ImageEnhance.Contrast(image).enhance({3: .8, 4: 1.2}[variant])
    elif variant == 5: image = ImageOps.mirror(image)
    elif variant != 0: raise ValueError('Unknown augmentation.')
    array = np.repeat(np.asarray(image, dtype=np.float32)[None], 3, axis=0) / 255.
    array = (array - np.array([.485, .456, .406], dtype=np.float32)[:, None, None]) / np.array(
        [.229, .224, .225], dtype=np.float32)[:, None, None]
    return torch.from_numpy(array.copy())


def feature_cache(base, gray, directory, protocol_id, device, variants=6, batch_size=64, shard_images=128):
    """Every completed shard is saved; interrupted extraction resumes at its next shard."""
    import torch
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    chunks = []
    base.to(device).eval()
    for start in range(0, len(gray), shard_images):
        stop = min(start + shard_images, len(gray))
        array_path = directory / f'features_{start:06d}_{stop:06d}.npy'
        ready = array_path.with_suffix('.json')
        if ready.is_file():
            manifest = json.loads(ready.read_text())
            if manifest['protocol_id'] != protocol_id or manifest['variants'] != variants or digest(array_path) != manifest['sha256']:
                raise ValueError(f'Invalid cached feature shard: {array_path}')
            values = np.load(array_path, allow_pickle=False)
        else:
            origins = np.repeat(np.arange(start, stop), variants)
            augmentations = np.tile(np.arange(variants), stop - start)
            pieces = []
            with torch.no_grad():
                for offset in range(0, len(origins), batch_size):
                    batch = torch.stack([normalized_tensor(gray[int(i)], int(v))
                                         for i, v in zip(origins[offset:offset + batch_size], augmentations[offset:offset + batch_size])]).to(device)
                    pieces.append(base(batch).float().cpu().numpy())
            values = np.concatenate(pieces)
            atomic_numpy(values, array_path)
            atomic_json({'protocol_id': protocol_id, 'variants': variants, 'sha256': digest(array_path)}, ready)
        if values.shape != ((stop - start) * variants, 512) or not np.isfinite(values).all():
            raise ValueError('Feature shard dimensions or values are invalid.')
        chunks.append(values)
        print(f'Saved/reused CNN feature cache: {stop}/{len(gray)} images; {variants} view(s) each.', flush=True)
    return torch.from_numpy(np.concatenate(chunks))


def train_head(features, indices, labels, output_count, seed, *, epochs, device, path, protocol_id,
               name, batch_size=128, validation=None, balanced=False):
    import torch
    from torch.nn import functional as F
    torch.manual_seed(seed)
    if str(device).startswith('cuda'): torch.cuda.manual_seed_all(seed)
    indices = np.asarray(indices, dtype=int)
    targets_all = torch.as_tensor(labels, dtype=torch.long)
    if not len(indices) or len(indices) != len(targets_all): raise ValueError('Training indices and labels differ.')
    model = torch.nn.Linear(512, output_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(seed)
    weights = None
    if balanced:
        counts = torch.bincount(targets_all, minlength=output_count).float()
        if (counts == 0).any(): raise ValueError('Router training does not cover every cluster.')
        weights = (counts.sum() / (output_count * counts)).to(device)
    path = Path(path)
    history, best, best_loss, best_epoch, start_epoch, prior_seconds = [], None, float('inf'), None, 0, 0.
    if path.is_file():
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['protocol_id'] != protocol_id or saved['name'] != name or saved['epochs'] != epochs:
            raise ValueError(f'Training checkpoint protocol differs: {name}')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']); generator.set_state(saved['generator'])
        history, best, best_loss, best_epoch, start_epoch, prior_seconds = (
            saved['history'], saved['best'], saved['best_loss'], saved['best_epoch'], saved['completed_epochs'], saved['training_seconds'])
        print(f'Resuming {name}: saved epoch {start_epoch}/{epochs}.', flush=True)
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        model.train()
        order = torch.randperm(len(indices), generator=generator).numpy()
        total, correct, seen = 0., 0, 0
        for offset in range(0, len(order), batch_size):
            chosen = order[offset:offset + batch_size]
            x, y = features[indices[chosen]].to(device), targets_all[chosen].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x); loss = F.cross_entropy(logits, y, weight=weights)
            if not torch.isfinite(loss): raise ValueError(f'Nonfinite training loss: {name}')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            total += float(loss.detach()) * len(chosen); correct += int((logits.detach().argmax(1) == y).sum()); seen += len(chosen)
        scheduler.step()
        row = {'epoch': epoch + 1, 'train_loss': total / seen, 'train_accuracy': correct / seen}
        model.eval()
        if validation is not None:
            val_indices, val_labels = validation
            with torch.no_grad():
                val_logits = torch.cat([model(features[val_indices[i:i + batch_size]].to(device))
                                        for i in range(0, len(val_indices), batch_size)])
                y = torch.as_tensor(val_labels, dtype=torch.long, device=device)
                val_loss = float(F.cross_entropy(val_logits, y))
                row.update(validation_loss=val_loss, validation_accuracy=float((val_logits.argmax(1) == y).float().mean()))
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch + 1
                best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history.append(row)
        # Small classifier states allow saving after every epoch.
        atomic_torch_save({'protocol_id': protocol_id, 'name': name, 'epochs': epochs,
                           'completed_epochs': epoch + 1, 'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                           'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'generator': generator.get_state(),
                           'history': history, 'best': best, 'best_loss': best_loss, 'best_epoch': best_epoch,
                           'training_seconds': prior_seconds + time.perf_counter() - started}, path)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs: print(name, row, flush=True)
    if best is not None: model.load_state_dict(best)
    model.cpu().eval()
    return model, {'history': history, 'selected_epoch': best_epoch or epochs,
                   'selection': 'minimum_reference_validation_cross_entropy' if validation is not None else 'fixed_final_epoch',
                   'training_seconds': prior_seconds + time.perf_counter() - started,
                   'trainable_layers': 'classification layer only; all convolutional weights and batch statistics frozen',
                   'singleton_expert': output_count == 1}


def gpu_software_check(device):
    """Actual full-CNN/cache equivalence, gradient update and interrupted optimization."""
    import tempfile
    import torch
    from torchvision.models import resnet18
    torch.manual_seed(101)
    base = resnet18(weights=None).to(device).eval().requires_grad_(False)
    base.fc = torch.nn.Identity()
    head = torch.nn.Linear(512, 3).to(device)
    full = copy.deepcopy(base); full.fc = copy.deepcopy(head)
    batch = torch.randn(2, 3, 64, 64, device=device)
    with torch.no_grad():
        features = base(batch).cpu()
        torch.testing.assert_close(full(batch), head(features.to(device)), rtol=1e-5, atol=1e-6)
    before = base.conv1.weight.detach().cpu().clone()
    with tempfile.TemporaryDirectory() as directory:
        baseline, _ = train_head(features, [0, 1], [0, 1], 3, 17, epochs=2, device=device,
                                 path=Path(directory) / 'baseline.pt', protocol_id='check', name='Baseline check', batch_size=2)
        original_save = globals()['atomic_torch_save']
        class InjectedInterruption(RuntimeError): pass
        def interrupt(payload, path):
            original_save(payload, path)
            if payload.get('completed_epochs') == 1: raise InjectedInterruption()
        globals()['atomic_torch_save'] = interrupt
        try:
            try:
                train_head(features, [0, 1], [0, 1], 3, 17, epochs=2, device=device,
                           path=Path(directory) / 'resumed.pt', protocol_id='check', name='Resume check', batch_size=2)
            except InjectedInterruption: pass
        finally: globals()['atomic_torch_save'] = original_save
        resumed, _ = train_head(features, [0, 1], [0, 1], 3, 17, epochs=2, device=device,
                               path=Path(directory) / 'resumed.pt', protocol_id='check', name='Resume check', batch_size=2)
        for key, value in baseline.state_dict().items(): torch.testing.assert_close(value, resumed.state_dict()[key])
        torch.manual_seed(17); initial = torch.nn.Linear(512, 3)
        if torch.equal(initial.weight, baseline.weight): raise RuntimeError('Classifier weights did not update.')
    torch.testing.assert_close(before, base.conv1.weight.detach().cpu())
    del base, full, head
    torch.cuda.empty_cache()
    return {'full_cnn_vs_cached_logits': True, 'classification_weights_updated': True,
            'convolutional_weights_frozen': True, 'interrupted_vs_uninterrupted_optimizer_resume': True}
