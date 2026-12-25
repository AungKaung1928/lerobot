#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.multi_task_dit.configuration_multi_task_dit import MultiTaskDiTConfig

# The executed actions start at the current observation, index `n_obs_steps - 1` of the `horizon`
# generated steps, so a chunk holds at most `horizon - n_obs_steps + 1` of them.
CONFIG_CLASSES = [DiffusionConfig, MultiTaskDiTConfig]


@pytest.mark.parametrize("config_class", CONFIG_CLASSES)
@pytest.mark.parametrize(
    ("horizon", "n_obs_steps", "n_action_steps"),
    [(16, 2, 16), (16, 2, 40), (16, 4, 14), (16, 1, 17)],
)
def test_rejects_more_action_steps_than_the_horizon_supplies(
    config_class, horizon, n_obs_steps, n_action_steps
):
    with pytest.raises(ValueError, match="horizon - n_obs_steps \\+ 1"):
        config_class(horizon=horizon, n_obs_steps=n_obs_steps, n_action_steps=n_action_steps)


@pytest.mark.parametrize("config_class", CONFIG_CLASSES)
@pytest.mark.parametrize(
    ("horizon", "n_obs_steps", "n_action_steps"),
    [(16, 2, 15), (16, 2, 8), (16, 4, 13), (16, 1, 16)],
)
def test_accepts_action_steps_the_horizon_supplies(config_class, horizon, n_obs_steps, n_action_steps):
    config = config_class(horizon=horizon, n_obs_steps=n_obs_steps, n_action_steps=n_action_steps)

    assert config.n_action_steps == n_action_steps
    assert len(config.action_delta_indices) == horizon


def test_default_configs_are_valid():
    for config_class in CONFIG_CLASSES:
        config = config_class()
        assert config.n_action_steps <= config.horizon - config.n_obs_steps + 1
