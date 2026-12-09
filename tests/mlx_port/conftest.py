# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""MLX tests run only where ``mlx`` is installed (Apple silicon); elsewhere they are skipped."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")

from mlx_port.helpers import FIXTURE, prefixed  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


@pytest.fixture(scope="session")
def fixture_tensors():
    import mlx.core as mx

    return mx.load(str(FIXTURE))


@pytest.fixture(scope="session")
def tiny_models(fixture_tensors):
    """The base and few-step tiny models with the fixture weights, in float32."""
    import mlx.core as mx

    from sana_mlx.video25 import SanaVideo25Model, tiny_config
    from sana_mlx.weights import check_keys, convert_state

    models = {}
    for variant in ("base", "fewstep"):
        state = prefixed(fixture_tensors, "base.weight.")
        if variant == "fewstep":
            state.update(prefixed(fixture_tensors, "fewstep.weight."))
        state = convert_state(state, mx.float32)
        model = SanaVideo25Model(tiny_config(fewstep=variant == "fewstep"))
        check_keys(model, state)
        model.load_weights(list(state.items()), strict=True)
        models[variant] = model
    return models


@pytest.fixture(scope="session")
def inputs(fixture_tensors):
    import mlx.core as mx

    values = prefixed(fixture_tensors, "input.")
    values["text_mask"] = values["text_mask"].astype(mx.bool_)
    return values


@pytest.fixture(scope="session")
def module_io(fixture_tensors):
    def get(variant, name):
        return prefixed(fixture_tensors, f"{variant}.module.{name}.")

    return get
