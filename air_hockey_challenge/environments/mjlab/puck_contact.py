"""Puck–mallet contact detection with a per-substep history."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.sensor import ContactSensor, ContactSensorCfg


class PuckContactSensor(ContactSensor):
    """Retain whether a named geom pair has any non-separating contact.

    The sensor checks ``contact.dist <= 0`` after each
    physics step. Force history cannot express this: a valid contact may have
    zero force, while a positive-distance speculative contact may have force.
    """

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.non_separating_history = torch.zeros(
            (data.time.shape[0], self.cfg.history_length),
            dtype=torch.bool,
            device=device,
        )

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.non_separating_history[ids] = False

    def update(self, dt):
        super().update(dt)
        data = self._extract_sensor_data()
        assert data.found is not None and data.dist is not None
        touched = torch.any((data.found > 0) & (data.dist <= 0), dim=-1)
        self.non_separating_history[:] = self.non_separating_history.roll(1, dims=1)
        self.non_separating_history[:, 0] = touched


@dataclass(kw_only=True)
class PuckContactSensorCfg(ContactSensorCfg):
    """Build a sensor with an exact per-substep contact predicate."""

    def build(self) -> PuckContactSensor:
        return PuckContactSensor(self)


def policy_contact(env, sensor_name: str) -> torch.Tensor:
    return env.scene[sensor_name].non_separating_history.any(dim=1)
