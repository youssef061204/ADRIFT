"""Fit models on the training split, select on validation, calibrate on 2024."""
import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from forecast import (ROOT, MODELS, TemporalNet, features, boosted_features,
                      baseline_mean, nll, sample_velocities)


def atomic_write(path, write):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def save_torch(path, value):
    atomic_write(path, lambda f: torch.save(value, f))


def checkpoint(progress):
    save_torch(ROOT / 'resume.pt', progress)


def split_hashes():
    hashes = {}
    for split in ('train', 'val', 'cal'):
        path = Path(__file__).parent / 'data' / f'{split}.npz'
        with path.open('rb') as f:
            hashes[split] = hashlib.file_digest(f, 'sha256').hexdigest()
    return hashes


def run_config(args, device):
    return dict(version=1, epochs=args.epochs, seeds=list(args.seeds), batch=args.batch,
                limit=args.limit, val_limit=args.val_limit, cal_limit=args.cal_limit,
                device=device, torch_version=str(torch.__version__), splits=split_hashes())


def open_progress(config, resume):
    path = ROOT / 'resume.pt'
    if resume:
        if not path.exists():
            raise ValueError('No training resume checkpoint exists')
        progress = torch.load(path, map_location='cpu', weights_only=True)
        if progress['config'] != config:
            raise ValueError('Resume configuration or split SHA256 differs from checkpoint')
        return progress
    progress = dict(config=config, networks={}, stages={})
    checkpoint(progress)
    return progress


def load(split, limit, seed):
    data = np.load(Path(__file__).parent / 'data' / f'{split}.npz')
    index = np.arange(len(data['lat']))
    if limit and len(index) > limit:
        index = np.random.default_rng(seed).choice(index, limit, replace=False)
    x = data['xy'][index].astype(np.float32)
    v, c = features(x[:, :48], data['lat'][index], data['lon'][index], data['time'][index])
    y = np.diff(x[:, 47:], axis=1)
    return v, c, y


def train_net(name, train, val, scale, args, device, progress):
    physics = name == 'physics'
    train = [torch.from_numpy(z).to(device) for z in train]
    val = [torch.from_numpy(z).to(device) for z in val]
    state = progress['networks'].setdefault(name, dict(records=[], seed_index=0, next_epoch=0, best=None))
    records = state['records']
    # The progress file is the source of truth if a prior run stopped before
    # publishing the selected model checkpoint.
    if state['best'] is not None:
        save_torch(ROOT / f'{name}.pt', state['best'])
    for seed_index in range(state['seed_index'], len(args.seeds)):
        seed = args.seeds[seed_index]
        torch.manual_seed(seed)
        net = TemporalNet(physics, scale).to(device)
        optim = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
        next_epoch = state['next_epoch']
        if next_epoch:
            net.load_state_dict(state['net'])
            optim.load_state_dict(state['optim'])
            torch.set_rng_state(state['cpu_rng'])
            if device == 'cuda':
                torch.cuda.set_rng_state_all(state['cuda_rng'])
        for epoch in range(next_epoch, args.epochs):
            net.train()
            losses = []
            for idx in torch.randperm(len(train[0]), device=device).split(args.batch):
                loss = nll(net(train[0][idx], train[1][idx]), train[2][idx].flatten(1) / scale, physics)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optim.step()
                losses.append(loss.detach())
            net.eval()
            with torch.no_grad():
                val_loss = torch.stack([nll(net(v, c), y.flatten(1) / scale, physics) for v, c, y in zip(*(z.split(args.batch) for z in val))]).mean().item()
            train_loss = torch.stack(losses).mean().item()
            record = dict(model=name, seed=seed, epoch=epoch + 1, train_nll=train_loss, val_nll=val_loss)
            records.append(record)
            print(json.dumps(record), flush=True)
            improved = state['best'] is None or val_loss < state['best']['val_nll']
            if improved:
                weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                state['best'] = dict(scale=scale, state=weights, seed=seed, epoch=epoch+1, val_nll=val_loss)
                # Preserve RNG consumption from the original training loop.
                TemporalNet(physics, scale)
            if epoch + 1 == args.epochs:
                state.update(seed_index=seed_index+1, next_epoch=0)
                for key in ('net', 'optim', 'cpu_rng', 'cuda_rng'):
                    state.pop(key, None)
            else:
                state.update(seed_index=seed_index, next_epoch=epoch+1, net=net.state_dict(), optim=optim.state_dict(),
                             cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device == 'cuda' else [])
            checkpoint(progress)
            if improved:
                save_torch(ROOT / f'{name}.pt', state['best'])
    best_net = TemporalNet(physics, scale)
    best_net.load_state_dict(state['best']['state'])
    return best_net.eval(), records


def train_baselines(train, val, args):
    v, c, y = train
    # Learn six-hour block velocity means and expand to hourly predictions.
    boost = MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=15, random_state=42), n_jobs=1)
    boost.fit(boosted_features(v, c), y.reshape(-1, 6, 6, 2).mean(2).reshape(-1, 12))
    baseline = {'boosted': boost, 'residuals': {}}
    rng = np.random.default_rng(42)
    index = rng.choice(len(v), min(20000, len(v)), replace=False)
    for name in MODELS[:4]:
        residual = y[index] - baseline_mean(v[index], c[index], name, boost)
        residual -= residual.mean(0)
        baseline['residuals'][name] = residual.astype(np.float32)
    atomic_write(ROOT / 'baselines.pkl', lambda f: pickle.dump(baseline, f))
    return baseline


def calibrate(cal, models):
    v, c, y = cal
    actual = y.cumsum(1)
    rng = np.random.default_rng(2024)
    factors = {}
    summary = {}
    for name in MODELS:
        spread, errors, ade, fde = [], [], [], []
        means = baseline_mean(v, c, name, models[name].get('boosted')) if name in MODELS[:4] else None
        for i in range(len(v)):
            if means is None:
                paths = sample_velocities(v[i:i+1], c[i:i+1], name, 128, rng, models[name]).cumsum(1)
            else:
                residuals = models[name]['residuals'][name]
                paths = (means[i] + residuals[rng.integers(len(residuals), size=128)]).cumsum(1)
            center = paths.mean(0)
            deviations = paths - center
            covariance = np.einsum('nhi,nhj->hij', deviations, deviations) / (len(paths) - 1)
            covariance += np.eye(2)[None] * 1e-5
            delta = actual[i] - center
            mahalanobis = np.sqrt(np.maximum(0, np.einsum('hi,hij,hj->h', delta, np.linalg.inv(covariance), delta)))
            spread.append(np.full(36, np.sqrt(4.605170186)))
            error = np.linalg.norm(delta, axis=-1)
            errors.append(mahalanobis)
            ade.append(error.mean()); fde.append(error[-1])
        spread, errors = np.asarray(spread), np.asarray(errors)
        factor = np.quantile(errors / np.maximum(spread, 1e-4), .9, axis=0)
        factors[name] = np.maximum(factor, .01).astype(np.float32)
        summary[name] = dict(ade=float(np.mean(ade)), fde=float(np.mean(fde)), raw_coverage90=float(np.mean(errors <= spread)), calibrated_coverage90=float(np.mean(errors <= spread * factors[name])), scale=factor.tolist())
        print(name, summary[name], flush=True)
    atomic_write(ROOT / 'calibration.pkl', lambda f: pickle.dump(factors, f))
    return summary


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123])
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--limit', type=int, default=50000)
    parser.add_argument('--val-limit', type=int, default=5000)
    parser.add_argument('--cal-limit', type=int, default=2000)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--small', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Continue the last run from its committed epoch or stage')
    parser.add_argument('--output', type=Path, help='Write checkpoints to a separate model directory')
    args = parser.parse_args()
    if args.small:
        args.cpu, args.epochs, args.limit, args.val_limit, args.cal_limit = True, 1, 512, 128, 128
    if args.output:
        ROOT = args.output.resolve()
    elif args.small:
        ROOT = ROOT.parent / 'smoke-models'
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print('Device:', device, flush=True)
    progress = open_progress(run_config(args, device), args.resume)
    train = load('train', args.limit, 42)
    val = load('val', args.val_limit, 43)
    cal = load('cal', args.cal_limit, 44)
    scale = float(max(np.sqrt(np.mean(train[0] ** 2)), .01))
    models = {}
    records = []
    for name in ('tcn', 'physics'):
        models[name], log = train_net(name, train, val, scale, args, device, progress)
        records.extend(log)
    stages = progress['stages']
    if stages.get('baselines'):
        with (ROOT / 'baselines.pkl').open('rb') as f:
            baseline = pickle.load(f)
    else:
        baseline = train_baselines(train, val, args)
        stages['baselines'] = True
        checkpoint(progress)
    for name in MODELS[:4]:
        models[name] = baseline
    if 'calibration' not in stages:
        stages['calibration'] = calibrate(cal, models)
        checkpoint(progress)
    summary = stages['calibration']
    metrics = dict(device=device, counts=dict(train=len(train[0]), val=len(val[0]), cal=len(cal[0])), scale=scale, training=records, calibration=summary)
    atomic_write(ROOT / 'metrics.json', lambda f: f.write(json.dumps(metrics, indent=2).encode()))


if __name__ == '__main__':
    main()


