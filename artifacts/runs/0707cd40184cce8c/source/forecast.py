"""Probabilistic drifter forecasts in a local east/north coordinate frame."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch import nn
import pickle

MODELS = ['stationary', 'velocity', 'damped', 'boosted', 'tcn', 'physics']
ROOT = Path(__file__).parent / 'artifacts' / 'models'
HORIZON = 36
RANK = 6


def features(x, lat, lon, time):
    x = np.asarray(x, dtype=np.float32)
    v = np.diff(x, axis=1, prepend=x[:, :1])
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    season = np.asarray(time) / (365.25 * 86400) * 2 * np.pi
    context = np.stack([np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon), np.sin(season), np.cos(season)], axis=-1)
    return v, context.astype(np.float32)


def physics_path(v, context):
    """Hourly relaxation and clockwise inertial rotation in Northern hemisphere."""
    t = torch.arange(1, HORIZON + 1, device=v.device, dtype=v.dtype)[None, :]
    recent = v[:, -6:].mean(1)
    drift = v[:, -24:].mean(1)
    residual = recent - drift
    angle = -0.525 * context[:, :1] * t
    damping = torch.exp(-t / 24)
    u = residual[:, 0:1] * torch.cos(angle) - residual[:, 1:2] * torch.sin(angle)
    w = residual[:, 0:1] * torch.sin(angle) + residual[:, 1:2] * torch.cos(angle)
    return drift[:, None, :] + torch.stack([u, w], -1) * damping[..., None]


class TemporalNet(nn.Module):
    def __init__(self, physics=False, scale=1.0):
        super().__init__()
        self.physics = physics
        self.register_buffer('scale', torch.tensor(float(scale)))
        self.encoder = nn.Sequential(nn.Conv1d(2, 48, 5, padding=2), nn.GELU(), nn.Conv1d(48, 64, 5, dilation=2, padding=4), nn.GELU(), nn.Conv1d(64, 64, 5, dilation=4, padding=8), nn.GELU())
        self.head = nn.Sequential(nn.Linear(64 * 3 + 6, 128), nn.GELU(), nn.Linear(128, 3 * (1 + 72 * (2 + RANK)) if physics else 144))

    def forward(self, v, context):
        s = self.scale
        z = self.encoder((v / s).transpose(1, 2))
        z = torch.cat([z[:, :, -1], z[:, :, -12:].mean(-1), z.mean(-1), context], -1)
        out = self.head(z)
        if not self.physics:
            mean, log_std = out.chunk(2, -1)
            return mean, log_std.clamp(-4, 3).exp() + .03
        out = out.reshape(-1, 3, 1 + 72 * (2 + RANK))
        logits = out[..., 0]
        mean, log_std, low = torch.split(out[..., 1:], [72, 72, 72 * RANK], -1)
        mean = mean + physics_path(v, context).reshape(-1, 1, 72) / s
        return logits, mean, log_std.clamp(-4, 3).exp() + .03, low.reshape(-1, 3, 72, RANK) * .15


def nll(output, target, physics):
    """Mean Gaussian mixture negative log likelihood, omitting the common constant."""
    if not physics:
        mean, std = output
        return (.5 * ((target - mean) / std).square() + std.log()).mean()
    logits, mean, std, low = output
    # Woodbury identity and determinant lemma for diagonal + low-rank covariance.
    r = (target[:, None] - mean) / std
    u = low / std[..., None]
    eye = torch.eye(RANK, device=target.device)
    gram = eye + u.transpose(-1, -2) @ u
    q = (u.transpose(-1, -2) @ r[..., None])
    chol = torch.linalg.cholesky_ex(gram)[0]
    whitened = torch.linalg.solve_triangular(chol, q, upper=False)
    correction = whitened.square().sum((-1, -2))
    mahal = r.square().sum(-1) - correction
    logdet = 2 * std.log().sum(-1) + 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return -torch.logsumexp(logits.log_softmax(-1) - .5 * (mahal + logdet), -1).mean() / 72


def boosted_features(v, c):
    return np.concatenate([v[:, -12:].reshape(len(v), -1), *(v[:, -k:].mean(1) for k in (3, 6, 12, 24, 48)), c], -1)


def baseline_mean(v, c, model, boost=None):
    if model == 'stationary':
        return np.zeros((len(v), 36, 2), dtype=np.float32)
    if model == 'velocity':
        return np.repeat(v[:, -6:].mean(1)[:, None], 36, axis=1)
    if model == 'damped':
        return physics_path(torch.from_numpy(v), torch.from_numpy(c)).numpy()
    if model == 'boosted':
        return np.repeat(boost.predict(boosted_features(v, c)).reshape(-1, 6, 2), 6, axis=1)
    raise ValueError(model)


@lru_cache(maxsize=8)
def load_model(model):
    if model in ('physics', 'tcn'):
        torch.set_num_threads(1)
        checkpoint = torch.load(ROOT / f'{model}.pt', map_location='cpu', weights_only=True)
        net = TemporalNet(model == 'physics', checkpoint['scale'])
        net.load_state_dict(checkpoint['state'])
        return net.eval()
    with (ROOT / 'baselines.pkl').open('rb') as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def calibration():
    with (ROOT / 'calibration.pkl').open('rb') as f:
        return pickle.load(f)


def sample_velocities(v, c, model, n, rng, loaded=None):
    loaded = load_model(model) if loaded is None else loaded
    if model in ('physics', 'tcn'):
        with torch.no_grad():
            out = [a.numpy()[0] for a in loaded(torch.from_numpy(v), torch.from_numpy(c))]
        scale = loaded.scale.item()
        if model == 'physics':
            logits, mean, std, low = out
            probs = np.exp(logits - logits.max()); probs /= probs.sum()
            k = rng.choice(len(probs), n, p=probs)
            samples = mean[k] + std[k] * rng.normal(size=(n, 72)) + np.einsum('nir,nr->ni', low[k], rng.normal(size=(n, RANK)))
        else:
            mean, std = out
            samples = mean + std * rng.normal(size=(n, 72))
        return samples.reshape(n, 36, 2) * scale
    mean = baseline_mean(v, c, model, loaded.get('boosted'))[0]
    residuals = loaded['residuals'][model]
    return mean + residuals[rng.integers(len(residuals), size=n)]


def predict(history, lat, lon, time, model='physics', n=512, seed=42):
    """Return n sampled future hourly positions (36 x 2, km)."""
    history = np.asarray(history, dtype=np.float32)
    if history.shape != (48, 2) or n < 1:
        raise ValueError('history must have shape (48, 2) and n must be positive')
    raw = model == 'raw'
    model = 'physics' if raw else model
    if model not in MODELS:
        raise ValueError(f'Unknown model: {model}')
    v, c = features(history[None], np.array([lat]), np.array([lon]), np.array([time]))
    velocity = sample_velocities(v, c, model, n, np.random.default_rng(seed))
    paths = velocity.cumsum(1)
    if not raw:
        center = paths.mean(0)
        paths = center + (paths - center) * calibration()[model][None, :, None]
    return (paths + history[-1]).astype(np.float32)




