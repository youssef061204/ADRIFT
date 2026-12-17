"""ADRIFT v2 environmental trajectory distribution (kilometers, hourly UTC)."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
import forecast as legacy

ROOT = Path(__file__).resolve().parents[1] / "artifacts/v2/models"
MODES = {
    "joint": (False, False, True),
    "joint_strain": (True, False, True),
    "joint_wind": (False, True, True),
    "joint_full": (True, True, True),
    "joint_tcn": (False, False, False),
}
MODELS = [*legacy.MODELS, "linear_env", "joint_pretrain", *MODES]
RANK = 4
COMPONENTS = 3
HORIZON = 36


def prepare(history, lat, lon, time, strain=None, wind=None, wind_mask=None):
    """Causal input encoding; absent data is represented by explicit masks."""
    history = np.asarray(history, dtype=np.float32)
    n = len(history)
    valid = np.isfinite(history).all(-1)
    # Forward fill gaps from observed history. Leading missing values use
    # the first available fix, which is already known at the forecast origin.
    if not valid.all():
        history = history.copy()
        for i in range(n):
            if not valid[i].any():
                raise ValueError("At least one historical fix is required")
            last = history[i, np.flatnonzero(valid[i])[0]].copy()
            for j in range(48):
                if valid[i, j]:
                    last = history[i, j]
                else:
                    history[i, j] = last
    velocity, context = legacy.features(history, lat, lon, time)
    if strain is None:
        strain = np.full((n, 48), np.nan, np.float32)
    strain = np.asarray(strain, np.float32)
    strain_ok = np.isfinite(strain) & (strain >= 0)
    strain_values = np.where(strain_ok, np.log1p(np.maximum(strain, 0)) / 4, 0)
    hist = np.concatenate([velocity, valid[..., None],
                           strain_values[..., None], strain_ok[..., None]], -1)
    if wind is None:
        wind = np.zeros((n, 36, 2), np.float32)
        wind_mask = np.zeros((n, 36), bool)
    wind = np.asarray(wind, np.float32)
    ok = np.isfinite(wind).all(-1)
    if wind_mask is not None:
        ok &= np.asarray(wind_mask, bool)
    env = np.concatenate([np.where(ok[..., None], wind / 10, 0),
                          ok[..., None]], -1)
    return hist.astype(np.float32), context, env.astype(np.float32)


class JointNet(nn.Module):
    def __init__(self, mode="joint_full", scale=1.0):
        super().__init__()
        self.mode = mode
        self.strain, self.wind, self.physics = MODES[mode]
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.encoder = nn.Sequential(
            nn.Conv1d(5 if self.strain else 3, 40, 5, padding=2), nn.GELU(),
            nn.Conv1d(40, 48, 5, dilation=2, padding=4), nn.GELU(),
            nn.Conv1d(48, 48, 5, dilation=4, padding=8), nn.GELU(),
        )
        if self.wind:
            self.wind_encoder = nn.Sequential(nn.Linear(3, 24), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(48 * 3 + 6 + (24 * 6 if self.wind else 0), 128),
            nn.GELU(), nn.Linear(128, COMPONENTS * (1 + 72 * (2 + RANK)))
        )

    def forward(self, hist, context, env):
        h = torch.cat([hist[..., :2] / self.scale, hist[..., 2:]], -1)
        if not self.strain:
            h = h[..., :3]
        z = self.encoder(h.transpose(1, 2))
        chunks = [z[..., -1], z[..., -12:].mean(-1), z.mean(-1), context]
        if self.wind:
            chunks.append(self.wind_encoder(env).reshape(len(env), 6, 6, 24).mean(2).flatten(1))
        out = self.head(torch.cat(chunks, -1)).float().reshape(-1, COMPONENTS, 1 + 72 * (2 + RANK))
        logits = out[..., 0]
        mean, log_std, low = torch.split(out[..., 1:], [72, 72, 72 * RANK], -1)
        if self.physics:
            prior = legacy.physics_path(hist[..., :2].float(), context.float())
            mean = mean + prior.reshape(-1, 1, 72) / self.scale
        return logits, mean, log_std.clamp(-4, 2).exp() + .035, low.reshape(-1, COMPONENTS, 72, RANK) * .15


def loss(output, target):
    """Joint velocity likelihood with auxiliary path displacement targeting."""
    logits, mean, std, low = [x.float() for x in output]
    r = (target[:, None] - mean) / std
    u = low / std[..., None]
    gram = torch.eye(RANK, device=u.device) + u.transpose(-1, -2) @ u
    chol = torch.linalg.cholesky(gram)
    q = torch.linalg.solve_triangular(chol, u.transpose(-1, -2) @ r[..., None], upper=False)
    mahal = r.square().sum(-1) - q.square().sum((-1, -2))
    logdet = 2 * (std.log().sum(-1) + chol.diagonal(dim1=-2, dim2=-1).log().sum(-1))
    likelihood = -torch.logsumexp(logits.log_softmax(-1) - .5 * (mahal + logdet), -1).mean() / 72
    expected = (mean * logits.softmax(-1)[..., None]).sum(1)
    displacement = (expected - target).reshape(-1, 36, 2).cumsum(1)
    return likelihood + .01 * displacement.square().mean()


def linear_features(hist, context, env):
    v = hist[..., :2]
    return np.concatenate([
        legacy.boosted_features(v, context),
        
        hist[..., 2:].reshape(len(hist), 6, 8, 3).mean(2).reshape(len(hist), -1),
        env.reshape(len(env), 6, 6, 3).mean(2).reshape(len(env), -1)
    ], axis=-1)


@lru_cache(maxsize=12)
def load(model):
    if model == "linear_env":
        with np.load(ROOT / (model + ".npz")) as saved:
            return {k: saved[k] for k in saved}
    checkpoint = torch.load(ROOT / (model + ".pt"), map_location="cpu", weights_only=True)
    net = JointNet("joint" if model == "joint_pretrain" else model, checkpoint["scale"])
    net.load_state_dict(checkpoint["state"])
    return net.eval()


def sample_encoded(hist, context, env, model, n, rng, loaded=None):
    loaded = load(model) if loaded is None else loaded
    if model == "linear_env":
        mean = linear_features(hist, context, env) @ loaded["coef"] + loaded["intercept"]
        residual = loaded["residual"]
        return (mean + residual[rng.integers(len(residual), size=n)]).reshape(n, 36, 2).cumsum(1)
    with torch.no_grad():
        logits, mean, std, low = [x[0].numpy() for x in loaded(*map(torch.from_numpy, (hist, context, env)))]
    probabilities = np.exp(logits - logits.max())
    k = rng.choice(COMPONENTS, size=n, p=probabilities / probabilities.sum())
    v = mean[k] + std[k] * rng.normal(size=(n, 72))
    v += np.einsum("nij,nj->ni", low[k], rng.normal(size=(n, RANK)))
    return (v.reshape(n, 36, 2) * float(loaded.scale)).cumsum(1)


@lru_cache(maxsize=12)
def scales(model):
    with np.load(ROOT / (model + "_calibration.npz")) as payload:
        return payload["scale"]


def predict(history, lat, lon, time, strain=None, wind=None, wind_mask=None,
            model="joint_full", n=512, seed=42):
    """Return reproducible calibrated local position paths [n,36,2]."""
    if model in legacy.MODELS or model == "raw":
        return legacy.predict(history, lat, lon, time, model, n, seed)
    if n < 1 or np.shape(history) != (48, 2):
        raise ValueError("Invalid particle count or history")
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")
    encode = lambda a: None if a is None else np.asarray(a)[None]
    hist, context, env = prepare(np.asarray(history)[None], np.array([lat]), np.array([lon]), np.array([time]),
                                  encode(strain), encode(wind), encode(wind_mask))
    paths = sample_encoded(hist, context, env, model, n, np.random.default_rng(seed))
    center = paths.mean(0)
    origin = np.asarray(history)[-1]
    if not np.isfinite(origin).all():
        origin = np.asarray(history)[np.flatnonzero(np.isfinite(history).all(-1))[-1]]
    return (center + (paths - center) * scales(model)[None, :, None] + origin).astype(np.float32)

