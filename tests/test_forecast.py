import numpy as np
import torch
from forecast import TemporalNet, nll, physics_path, features


def test_physics_rotation():
    velocity = torch.zeros(2, 48, 2)
    velocity[:, -6:, 0] = 1
    context = torch.zeros(2, 6)
    context[:, 0] = torch.tensor([.5, -.5])
    pred = physics_path(velocity, context)
    assert pred.shape == (2, 36, 2)
    assert pred[0, 0, 1] < 0 < pred[1, 0, 1]


def test_likelihood_finite_gradients():
    v = torch.randn(4, 48, 2)
    c = torch.randn(4, 6)
    for physics in (False, True):
        net = TemporalNet(physics)
        loss = nll(net(v, c), torch.randn(4, 72), physics)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_feature_translation_invariance():
    p = np.arange(96, dtype=np.float32).reshape(1, 48, 2)
    args = (np.array([20]), np.array([30]), np.array([1700000000]))
    np.testing.assert_array_equal(features(p, *args)[0], features(p + 5, *args)[0])


def test_low_rank_likelihood_matches_dense_covariance():
    torch.manual_seed(42)
    logits = torch.randn(2, 3, dtype=torch.double)
    mean = torch.randn(2, 3, 72, dtype=torch.double)
    std = torch.rand(2, 3, 72, dtype=torch.double) + .2
    low = torch.randn(2, 3, 72, 6, dtype=torch.double) * .1
    y = torch.randn(2, 72, dtype=torch.double)
    covariance = torch.diag_embed(std.square()) + low @ low.transpose(-1, -2)
    distribution = torch.distributions.MultivariateNormal(mean, covariance_matrix=covariance)
    direct = -torch.logsumexp(logits.log_softmax(-1) + distribution.log_prob(y[:, None]), dim=-1).mean() / 72
    reconstructed = nll((logits, mean, std, low), y, True) + .5 * np.log(2 * np.pi)
    torch.testing.assert_close(direct, reconstructed)
