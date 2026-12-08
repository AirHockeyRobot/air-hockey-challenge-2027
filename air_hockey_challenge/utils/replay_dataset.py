"""Numeric, pickle-free recording of evaluation runs and playback of the recorded states."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

from air_hockey_challenge.framework.challenge_env import _copied as copied
from air_hockey_challenge.framework.agent_base import (
    _file_hash as file_hash, _save_bundle as save_bundle, _load_bundle as load_bundle,
)


def fingerprint(env):
    model = env.base_env.sim.mj_model
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    versions = {}
    for package in ('torch', 'mujoco', 'mujoco-warp', 'warp-lang', 'mjlab', 'numpy'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'unavailable'
    return {'compiled_model_sha256': hashlib.sha256(buffer.tobytes()).hexdigest(),
            'versions': versions, 'python': sys.version.split()[0],
            'device': str(env.device), 'num_envs': env.num_envs,
            'interpolation_orders': list(env.env_info['interpolation_orders']),
            'physics': {'timestep': model.opt.timestep, 'integrator': int(model.opt.integrator),
                        'cone': int(model.opt.cone), 'impratio': model.opt.impratio,
                        'ccd_iterations': int(model.opt.ccd_iterations)},
            'cuda_runtime': torch.version.cuda if torch.device(env.device).type == 'cuda' else None,
            'gpu_name': torch.cuda.get_device_name(env.device) if torch.device(env.device).type == 'cuda' else None}


def transition_payload(env, reward, terminated, truncated, info, *, next_observation=None):
    post = env.capture.snapshot()
    terminal = {key: value.copy() for key, value in post.items()}
    valid = np.zeros(env.num_envs, dtype=bool)
    reference = copied(env.base_env.action_manager.get_term('joint_trajectory').last_trace)
    if env.capture.terminal:
        # reset() clears the action term's trace even on a partial lane reset;
        # the last executed reference for every lane was captured beforehand.
        reference = copied(next(iter(env.capture.terminal.values()))['reference'])
    terminal_references = {}
    for lane, entry in env.capture.terminal.items():
        valid[lane] = True
        for key in terminal:
            terminal[key][lane] = entry['state'][key]
        terminal_references[str(lane)] = {key: value[lane:lane+1] for key, value in entry['reference'].items()}
    selected = {key: copied(value) for key, value in info.items()
                if key in ('success', 'constraints_value', 'air_hockey/done_reason',
                           'challenge/reset_env_ids', 'challenge/agent_reset_env_ids',
                           'challenge/final_step')
                or key.startswith(('tournament/', 'air_hockey/mallet_', 'air_hockey/puck_'))}
    # Scoring uses pre-reset success/constraints, never the reset state's values.
    for lane, entry in env.capture.terminal.items():
        old = env._step_info(entry['info'])
        if 'success' in old and 'success' in selected:
            selected['success'][lane] = old['success'][lane]
        if 'air_hockey/done_reason' in old and 'air_hockey/done_reason' in selected:
            selected['air_hockey/done_reason'][lane] = old['air_hockey/done_reason'][lane]
        if 'constraints_value' in old:
            src, dst = old['constraints_value'], selected['constraints_value']
            for source, target in zip(src if isinstance(src, list) else [src],
                                      dst if isinstance(dst, list) else [dst]):
                for name in target:
                    target[name][lane] = source[name][lane]
    return {'post': post, 'terminal': terminal, 'terminal_valid': valid,
            'returned_observation': np.stack([copied(env.agent_observation(i+1))
                                              for i in range(env.env_info['n_agents'])], axis=1),
            'next_observation': copied(env.agent_observation(1) if next_observation is None else next_observation),
            'reference': reference, 'terminal_reference': terminal_references,
            'reward': copied(reward), 'terminated': copied(terminated),
            'truncated': copied(truncated), 'info': selected}


class RolloutRecorder:
    """Attach to ChallengeCore; context exit marks failures as incomplete."""
    def __init__(self, env, path, *, chunk_size=250, evaluation=None):
        if chunk_size < 1:
            raise ValueError('chunk_size must be positive')
        self.env, self.path = env, Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.chunk_size, self.pending = chunk_size, []
        self.step = 0
        self.episode = np.zeros(env.num_envs, dtype=np.int64)
        self.last_record = None
        self.closed = False
        self.manifest = {'schema': 'air_hockey.rollout.v1', 'complete': False,
                         'fingerprint': fingerprint(env), 'creation': env.creation,
                         'evaluation': evaluation, 'chunks': [], 'steps': 0,
                         'max_episode_length': env.base_env.max_episode_length,
                         'episode_length_s': env.base_env.cfg.episode_length_s,
                         'auto_reset': env.base_env.cfg.auto_reset,
                         'dt': env.base_env.step_dt}
        self._write_manifest()

    def _write_manifest(self):
        temporary = self.path/'manifest.tmp'
        temporary.write_text(json.dumps(self.manifest, indent=2, allow_nan=False)+'\n')
        temporary.replace(self.path/'manifest.json')

    def before_reset(self, seed):
        if self.step or (self.path/'initial').exists():
            raise RuntimeError('one initial reset per recording; create a new recording')
        self.manifest['seed'] = seed

    def after_reset(self):
        payload = {'state': self.env.capture.snapshot()}
        if hasattr(self, 'initial_state'):
            payload['reset_state'] = self.initial_state
        save_bundle(self.path/'initial', payload)
        self.manifest['initial_sha256'] = file_hash(self.path/'initial/manifest.json')
        self._write_manifest()

    def before_actions(self, *, agent_observations=None):
        self.observation = np.stack([copied(self.env.agent_observation(i+1))
                                     for i in range(self.env.env_info['n_agents'])], axis=1)
        self.agent_observations = copied(agent_observations)

    def before_step(self, requested, timeout, computation):
        self.input = {'requested_action': copied(requested), 'timeout': copied(timeout),
                      'computation_time': copied(computation)}

    def after_step(self, transition):
        record = transition_payload(self.env, transition.reward, transition.terminated,
                                    transition.truncated, transition.info,
                                    next_observation=transition.next_observation)
        record.update(self.input)
        record.update(step=self.step, lane=np.arange(self.env.num_envs), episode=self.episode.copy(),
                      simulation_time=(self.step+1)*self.env.base_env.step_dt,
                      observation=self.observation, agent_input_observation=self.agent_observations,
                      executed_action=copied(transition.action),
                      controller_action=copied(self.env.last_encoded_action))
        # A terminal final step does not start a new point. Count only resets
        # that actually happened, including partial vector-lane resets.
        reset_lanes = record['info'].get('challenge/reset_env_ids')
        if reset_lanes is not None:
            self.episode[np.asarray(reset_lanes, dtype=np.int64)] += 1
        else:
            self.episode += (record['terminated'] | record['truncated']).astype(np.int64)
        self.last_record = record
        self.pending.append(record)
        self.step += 1
        # Flush the previous chunk on the following step so evaluator annotations
        # (quota selection) can be attached to last_record before it is persisted.
        if len(self.pending) > self.chunk_size:
            self._flush(self.chunk_size)

    def _flush(self, count=None):
        count = len(self.pending) if count is None else count
        if not count:
            return
        name = f'chunk_{len(self.manifest["chunks"]):06d}'
        save_bundle(self.path/name, self.pending[:count])
        self.pending = self.pending[count:]
        self.manifest['chunks'].append({'path': name, 'steps': count,
                                        'manifest_sha256': file_hash(self.path/name/'manifest.json')})
        self.manifest['steps'] += count
        self._write_manifest()

    def close(self, *, complete=True):
        if self.closed:
            return
        self._flush()
        self.manifest['complete'] = bool(complete and 'initial_sha256' in self.manifest)
        self._write_manifest()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close(complete=exc_type is None)


class Recording:
    def __init__(self, path, *, allow_incomplete=False):
        self.path = Path(path)
        self.manifest = json.loads((self.path/'manifest.json').read_text())
        if self.manifest.get('schema') != 'air_hockey.rollout.v1':
            raise ValueError('unsupported recording schema')
        if not self.manifest['complete'] and not allow_incomplete:
            raise ValueError('incomplete recording cannot produce a completed result')

    def __iter__(self):
        expected_step = 0
        for chunk in self.manifest['chunks']:
            name = chunk['path']
            if Path(name).name != name:
                raise ValueError('invalid chunk path')
            if file_hash(self.path/name/'manifest.json') != chunk['manifest_sha256']:
                raise ValueError('chunk checksum mismatch')
            records, _ = load_bundle(self.path/name)
            if len(records) != chunk['steps']:
                raise ValueError('chunk length mismatch')
            for record in records:
                if record['step'] != expected_step:
                    raise ValueError('non-contiguous recorded steps')
                expected_step += 1
                yield record
        if expected_step != self.manifest['steps']:
            raise ValueError('recorded step count mismatch')


def recreate(recording, *, device=None):
    """Build the recorded environment again, e.g. for the MuJoCo model of a playback."""
    from air_hockey_challenge.framework.challenge_env import make_challenge_env
    creation = dict(recording.manifest['creation'])
    kwargs = creation.pop('kwargs')
    external = creation.pop('external_opponent')
    task = creation.pop('task')
    if device is not None:
        creation['device'] = device
    if isinstance(creation['interpolation_order'], list):
        creation['interpolation_order'] = tuple(creation['interpolation_order'])
    env = make_challenge_env(task, **creation, **kwargs, opponent_agent=object() if external else None)
    env.base_env.cfg.episode_length_s = recording.manifest['episode_length_s']
    env.base_env.cfg.auto_reset = recording.manifest['auto_reset']
    return env


def state_frames(path, *, lane=0, terminal=False):
    """Yield recorded states without creating an environment or integrating."""
    recording = Recording(path)
    if not 0 <= lane < recording.manifest['fingerprint']['num_envs']:
        raise ValueError('lane out of range')
    for record in recording:
        if 'evaluation_active' in record and not record['evaluation_active'][lane]:
            continue
        key = 'terminal' if terminal and record['terminal_valid'][lane] else 'post'
        yield {'step': record['step'], 'time': record['simulation_time'],
               'episode': int(record.get('evaluation_episode_ids', record['episode'])[lane]),
               'terminal': bool(record['terminal_valid'][lane]),
               **{name: value[lane].copy() for name, value in record[key].items()},
               'info': record['info']}


def point_batches(path):
    """Validated members of an evaluation collection, or None for a v1 rollout."""
    path = Path(path)
    manifest = json.loads((path/'manifest.json').read_text())
    if manifest.get('schema') != 'air_hockey.point_collection.v1':
        return None
    if not manifest['complete']:
        raise ValueError('incomplete point evaluation')
    result = []
    for item in manifest['batches']:
        if Path(item['path']).name != item['path']:
            raise ValueError('invalid point batch path')
        member = path/item['path']
        if file_hash(member/'manifest.json') != item['manifest_sha256']:
            raise ValueError('point batch checksum mismatch')
        result.append(member)
    ids = [i for item in manifest['batches'] for i in item['episode_ids']]
    if ids != list(range(manifest['quota'])):
        raise ValueError('point episode IDs do not match the declared quota')
    return result


class StateRenderer:
    """Render a private CPU model/data copy, never advance the simulation."""
    def __init__(self, model, *, width=1280, height=720):
        import copy
        if width < 1 or height < 1:
            raise ValueError('render dimensions must be positive')
        self.model = copy.deepcopy(model)
        self.data = mujoco.MjData(self.model)
        self.width, self.height = width, height
        self.model.vis.global_.offwidth = max(width, self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(height, self.model.vis.global_.offheight)
        self.renderer = self.viewer = None
        self._viewer_thread = None
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.lookat[:] = (0., 0., .1)
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 3.2, 90., -45.

    def _launch_viewer(self):
        import os
        from queue import Empty, Queue
        from threading import Thread

        if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
            raise RuntimeError('Interactive rendering requires a display (DISPLAY is not set). '
                               'Run without -r, or use render(record=True) to get frames without a display.')
        from mujoco import viewer as viewer_module

        if sys.platform == 'darwin':
            return viewer_module.launch_passive(self.model, self.data)

        # MuJoCo 3.14's launch_passive hides its daemon thread. Own the
        # thread so close() can wait through native viewer destruction.
        handles = Queue(maxsize=1)
        self._viewer_thread = Thread(
            target=viewer_module._launch_internal,
            args=(self.model, self.data),
            kwargs={'run_physics_thread': False, 'handle_return': handles},
            daemon=True,
        )
        self._viewer_thread.start()
        while self._viewer_thread.is_alive():
            try:
                return handles.get(timeout=.1)
            except Empty:
                continue
        raise RuntimeError('MuJoCo viewer exited before returning a handle')

    def frame(self, qpos, qvel, *, record=True, text='', simulation_time=None):
        from contextlib import nullcontext

        qpos, qvel = np.asarray(qpos), np.asarray(qvel)
        if qpos.shape != (self.model.nq,) or qvel.shape != (self.model.nv,):
            raise ValueError('recorded state dimensions do not match the rendering model')
        if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
            raise ValueError('cannot render a nonfinite state')
        with self.viewer.lock() if self.viewer is not None else nullcontext():
            self.data.qpos[:], self.data.qvel[:] = qpos, qvel
            if simulation_time is not None:
                self.data.time = float(simulation_time)
            mujoco.mj_forward(self.model, self.data)
        if record:
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            self.renderer.update_scene(self.data, camera=self.camera)
            frame = self.renderer.render().copy()
            if text:
                from PIL import Image, ImageDraw
                picture = Image.fromarray(frame)
                draw = ImageDraw.Draw(picture)
                draw.rectangle((0, 0, self.width, 28), fill=(18, 22, 29))
                draw.text((8, 8), text, fill=(240, 243, 248))
                frame = np.asarray(picture)
            return frame
        if self.viewer is None:
            self.viewer = self._launch_viewer()
            self.viewer.cam.lookat[:] = self.camera.lookat
            self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = 3.2, 90., -45.
        if not self.viewer.is_running():
            raise KeyboardInterrupt('viewer closed')
        self.viewer.sync()
        return None

    def close(self):
        if self.viewer is not None:
            try:
                self.viewer.close()
            finally:
                if self._viewer_thread is not None:
                    self._viewer_thread.join(timeout=5.)
                    if self._viewer_thread.is_alive():
                        raise RuntimeError('MuJoCo viewer thread did not stop within 5 seconds')
                    self._viewer_thread = None
                self.viewer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def render_recording(path, *, video=None, lane=0, width=1280, height=720):
    """Play recorded states; no policy or integration is executed.

    Point collections concatenate the selected lane from each batch, skipping
    its inactive padding. The recording must come from the same compiled model.
    """
    import time
    from contextlib import ExitStack
    import imageio.v2 as imageio
    paths = point_batches(path)
    paths = [Path(path)] if paths is None else paths
    video = Path(video) if video is not None else None
    if lane < 0:
        raise ValueError('lane must be nonnegative')
    if video is not None:
        if video.suffix.lower() != '.mp4':
            raise ValueError('video output must have an .mp4 extension')
        if video.exists():
            raise FileExistsError(video)
        video.parent.mkdir(parents=True, exist_ok=True)
    frames = 0
    with ExitStack() as resources:
        writer, frame_dt = None, None
        for member in paths:
            recording = Recording(member)
            if lane >= recording.manifest['fingerprint']['num_envs']:
                if len(paths) == 1:
                    raise ValueError('lane out of range')
                continue  # A smaller final point batch may not contain this lane.
            dt = recording.manifest['dt']
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError('recording frame interval must be positive and finite')
            if frame_dt is not None and not np.isclose(dt, frame_dt):
                raise ValueError('collection contains inconsistent frame intervals')
            frame_dt = dt
            # The frame's MuJoCo model is recreated on CPU even for CUDA recordings.
            with recreate(recording, device='cpu') as env:
                if fingerprint(env)['compiled_model_sha256'] != recording.manifest['fingerprint']['compiled_model_sha256']:
                    raise ValueError('recording requires a different compiled model')
                if video is not None and writer is None:
                    writer = resources.enter_context(imageio.get_writer(video, fps=1./dt, codec='libx264',
                                                                          macro_block_size=None))
                renderer = StateRenderer(env.base_env.sim.mj_model, width=width, height=height)
                try:
                    for frame in state_frames(member, lane=lane, terminal=True):
                        label = f"{recording.manifest['creation']['task']} | lane {lane} | episode {frame['episode']} | step {frame['step']} | t={frame['time']:.2f}s"
                        if frame['terminal']:
                            label += ' | terminal'
                        score = frame['info'].get('tournament/score')
                        if score is not None:
                            label += f' | score {score[lane].tolist()}'
                        if lane in frame['info'].get('challenge/reset_env_ids', []):
                            label += ' | reset'
                        image = renderer.frame(frame['qpos'], frame['qvel'], record=video is not None,
                                               text=label, simulation_time=frame['time'])
                        if writer is not None:
                            writer.append_data(image)
                        else:
                            time.sleep(dt)
                        frames += 1
                finally:
                    renderer.close()
    if not frames:
        raise ValueError('recording contains no frames for this lane')
    return {'frames': frames, 'lane': lane, 'video': str(video) if video else None,
            'mode': 'recorded_state_playback', 'policy_executed': False, 'physics_stepped': False}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Play numeric rollout states without rerunning agents.')
    parser.add_argument('path', metavar='recording', type=Path)
    parser.add_argument('--video', type=Path, help='write MP4 instead of opening a viewer')
    parser.add_argument('--lane', type=int, default=0)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    print(json.dumps(render_recording(**vars(parser.parse_args())), indent=2))
