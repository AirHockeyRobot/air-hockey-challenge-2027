"""Cache pre-integration body poses for policy observations."""
from dataclasses import dataclass
import torch
from mjlab.sensor import Sensor, SensorCfg

EE_POSE_SENSOR = 'end_effector_pose'

class EndEffectorPoseSensor(Sensor[torch.Tensor]):
    """Cache xpos immediately after step, before MJLab's extra policy forward.

    After each physics step, derived xpos still reflects the pre-integration
    state. Cache that sample before MJLab forwards again for observations.
    Reset lanes use the pose from the reset forward and leave other lanes'
    cached poses intact.
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def edit_spec(self, scene_spec, entities):
        pass  # Read-only state capture: no compiled-model changes.

    def initialize(self, mj_model, model, data, device):
        self._xpos = data.xpos
        self._body_ids = [mj_model.body(f'air_hockey/iiwa_{i}/striker_mallet').id for i in (1, 2)]
        self._sample = torch.zeros((data.time.shape[0], 2, 3), device=device)
        self._valid = torch.zeros(data.time.shape[0], dtype=torch.bool, device=device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._valid[slice(None) if env_ids is None else env_ids] = False

    def update(self, dt):
        super().update(dt)
        self._sample[:] = self._xpos[:, self._body_ids]
        self._valid[:] = True

    def _compute_data(self):
        return torch.where(self._valid[:, None, None], self._sample, self._xpos[:, self._body_ids])

@dataclass(kw_only=True)
class EndEffectorPoseSensorCfg(SensorCfg):
    def build(self):
        return EndEffectorPoseSensor(self)
