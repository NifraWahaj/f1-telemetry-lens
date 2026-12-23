import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "models"))

from car_removal import ReverseGrad, centre_by_car, driver_loss
from car_removal_results import bootstrap


def test_centring_weights_both_drivers_equally():
    x = np.array([[1.0], [1.0], [1.0], [5.0]])[:, None]
    meta = pd.DataFrame({"Season": 2024, "Race": "Monza", "Car": "Ferrari", "Driver": ["LEC"] * 3 + ["SAI"]})
    assert centre_by_car(x, meta).ravel().tolist() == [-2, -2, -2, 2]


def test_reverse_grad_flips_and_scales():
    x = torch.ones(3, requires_grad=True)
    ReverseGrad.apply(x, 0.5).sum().backward()
    assert x.grad.tolist() == [-0.5] * 3


def test_teammate_loss_ignores_other_teams():
    teammates = torch.tensor([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=torch.bool)
    a = driver_loss(torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([0]), teammates)
    b = driver_loss(torch.tensor([[1.0, 0.0, 9.0]]), torch.tensor([0]), teammates)
    assert torch.isclose(a, b)


def test_bootstrap_of_identical_groups_has_no_spread():
    table = pd.DataFrame([{"method": "m", "seed": s, "group": g, "sum": 3, "size": 4} for s in (0, 1) for g in "abc"])
    assert np.allclose(bootstrap(table, np.random.default_rng(0))["m"], 0.75)
