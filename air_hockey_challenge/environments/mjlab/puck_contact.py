"""Puck–mallet contact detection with a per-substep history."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from air_hockey_challenge.utils.cuda_graph import CapturedCall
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

        self._contact_call = None
        if (self.non_separating_history.is_cuda and self._air_time_state is None
                and self._history_state is not None and set(self._history_state) == {"force", "dist"}
                and self.cfg.fields == ("found", "force", "dist")):
            self._contact_call = CapturedCall(self._next_history)

    def _next_history(self, force, dist, contact):
        # The slots are views into the live, fixed MuJoCo sensor buffer.
        data = self._extract_sensor_data()
        force = force.roll(1, dims=2)
        force[:, :, 0, :] = data.force
        dist = dist.roll(1, dims=2)
        dist[:, :, 0] = data.dist
        contact = contact.roll(1, dims=1)
        contact[:, 0] = torch.any((data.found > 0) & (data.dist <= 0), dim=-1)
        return force, dist, contact

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.non_separating_history[ids] = False

    def update(self, dt):
        if self._contact_call is not None:
            self._invalidate_cache()
            history = self._history_state
            history["force"], history["dist"], touched = self._contact_call(
                history["force"], history["dist"], self.non_separating_history,
            )
            self.non_separating_history.copy_(touched)
            return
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
