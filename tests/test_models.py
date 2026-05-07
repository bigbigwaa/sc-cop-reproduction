import torch

from sc_cop.models import BetaActorCritic, GaussianActorCritic


def test_beta_policy_bounds_and_shapes():
    model = BetaActorCritic()
    obs = torch.zeros(4, 14)
    out = model.act(obs)
    assert out["action"].shape == (4, 2)
    assert out["raw_action"].shape == (4, 2)
    assert torch.all(out["action"][:, 0] >= -5.0)
    assert torch.all(out["action"][:, 0] <= 5.0)
    assert torch.all(out["action"][:, 1] >= -0.5)
    assert torch.all(out["action"][:, 1] <= 0.5)
    eval_out = model.evaluate_actions(obs, out["raw_action"])
    assert eval_out["log_prob"].shape == (4,)


def test_gaussian_policy_shapes():
    model = GaussianActorCritic()
    obs = torch.zeros(4, 14)
    out = model.act(obs)
    assert out["action"].shape == (4, 2)
    eval_out = model.evaluate_actions(obs, out["raw_action"])
    assert eval_out["log_prob"].shape == (4,)
