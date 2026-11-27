"""D1/D1H locomotion runner: world model + BPTT policy training, no mocap.

Adapted from supermimic's ``SuperMimicRunner`` with the motion-tracking
couplings replaced by velocity-command couplings:

- Replay buffer stores a ``command`` field instead of ``motion_time``.
- Goals come from the real env's velocity command manager (collection) or the
  buffered command (imagination).
- Reset-state sampling is uniform over buffer transitions (the motion-anchored
  ReturnSampler does not apply without mocap).
"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import torch
import wandb
from tensordict import TensorDict

from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.runners.supermimic_runner import Ratio
from supermimic.sim_context import SimContext
from supermimic.utils.logger import Logger
from supermimic.utils.wandb_artifacts import log_model_artifact

from supermimic_d1.envs.locomotion_world_model_env import (
  LocomotionWorldModelEnv,
  sample_loco_start,
)
from supermimic_d1.representations import D1GenCoordRepresentation
from supermimic_d1.rewards.wm_rewards import LocoRewardCfg
from supermimic_d1.tasks.task_spec import resolve_loco_task_specs


def _loco_action_scale_offset(env) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[no-untyped-def]
  """Concatenated (scale, offset) across both action terms, in active order.

  Action layout: ``[leg position targets (N_leg), wheel velocity targets
  (N_wheel)]`` — matching the env cfg's ``{joint_pos, wheel_vel}`` ordering.
  """
  action_manager = env.unwrapped.action_manager
  scales, offsets = [], []
  for name in action_manager.active_terms:
    term = action_manager.get_term(name)
    scale = term.scale.to(env.unwrapped.device).float()
    if scale.dim() > 1:
      scale = scale[0:1]
    scales.append(scale.squeeze(0))
    offset = term._offset.to(env.unwrapped.device).float()  # noqa: SLF001
    if offset.dim() > 1:
      offset = offset[0:1]
    offsets.append(offset.squeeze(0))
  return torch.cat(scales, dim=0), torch.cat(offsets, dim=0)


@dataclass
class D1LocoRunnerCfg:
  wandb_project: str = "supermimic-d1"
  run_name: str | None = None
  headless: bool = True
  buffer_size: int = 1000
  representation: str = "gencoord"  # only gencoord is wired for D1/D1H
  actor_obs: str = "proprio"  # deploy-shape proprio (D1H hides wheel angles)
  log_interval: int = 10
  save_interval: int = 1000
  history_length: int = 1
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
  max_iterations: int = 1000000
  replay_ratio: int = 16
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_bc_weight: float = 0.0  # single-task: latent BC has no counterpart
  slot_mix: dict[str, float] = field(default_factory=lambda: {"velocity": 1.0})
  policy: BpttPolicyLearnerCfg | ActorCriticPolicyLearnerCfg = field(
    default_factory=ActorCriticPolicyLearnerCfg
  )


class D1LocomotionRunner:
  """Trains the world model and the velocity-slot actor for D1/D1H."""

  def __init__(
    self,
    env,  # RslRlVecEnvWrapper
    cfg: D1LocoRunnerCfg,
    task_id: str,
    reward_cfg: LocoRewardCfg,
    device: str = "cuda:0",
  ):
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.reward_cfg = reward_cfg
    self.device = device

    if cfg.representation != "gencoord":
      raise ValueError("D1/D1H runner only supports the gencoord representation")
    if cfg.actor_obs != "proprio":
      raise ValueError(
        "D1/D1H runner requires actor_obs='proprio' (deployment-shape sensor)"
      )

    self._init_common()
    self._init_policy()

    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
    )

  # ------------------------------------------------------------------
  # World model / buffer setup
  # ------------------------------------------------------------------

  def _init_common(self) -> None:
    obs, _ = self.env.reset()
    num_full_state = obs["full_state"].shape[-1]
    num_actions = self.env.num_actions
    print(f"[INFO] Full-state dim: {num_full_state}, actions: {num_actions}")

    self.sim_context = SimContext.from_env(self.env.unwrapped)
    print(
      f"[INFO] Sim context: {self.sim_context.output_dim} dim "
      f"({[s.name for s in self.sim_context.specs]})"
    )

    default_joint_pos = self.env.unwrapped.scene["robot"].data.default_joint_pos[0].to(
      self.device
    )
    self.representation = D1GenCoordRepresentation(
      num_joints=num_actions, default_joint_pos=default_joint_pos
    )
    # create_representation-equivalent wiring (actor_obs is always proprio here).
    self.representation.actor_obs_mode = "proprio"
    self.representation.register_buffer(
      "_proprio_noise_bounds",
      self.representation.proprio_noise_bounds(
        num_actions, default_joint_pos.device
      ),
      persistent=False,
    )
    self.representation.dt = self.env.unwrapped.step_dt
    self.representation.substep_coeff = (
      self.env.unwrapped.cfg.decimation + 1
    ) / (2 * self.env.unwrapped.cfg.decimation)
    self.representation.bind(self.env.unwrapped, self.sim_context)
    self.representation = self.representation.to(self.device)

    action_scale, action_offset = _loco_action_scale_offset(self.env)
    self.dynamics = Dynamics(
      self.representation,
      num_actions,
      self.sim_context.output_dim,
      action_scale,
      action_offset,
      hidden_dims=self.cfg.dynamics_hidden_dims,
    ).to(self.device)

    self.action_manager = self.env.unwrapped.action_manager
    self.command_term = self.env.unwrapped.command_manager.get_term("twist")

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.world_model_learner = WorldModelLearner(
      self.dynamics, self.representation, self.cfg.wm, device=self.device
    )

    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    schema = {
      "state": FieldSpec(self.representation.full_state_dim),
      "action": FieldSpec(self.dynamics.num_actions),
      "prev_action": FieldSpec(self.dynamics.num_actions),
      "command": FieldSpec(3),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
      "sim_ctx": FieldSpec(self.sim_context.output_dim),
    }
    # Proprio + history_length > 1: keep the real sensor for history warm-start.
    if self.cfg.history_length > 1:
      schema["actor_obs"] = FieldSpec(
        self.representation.proprio_obs_dim(self.dynamics.num_actions)
      )
    self._buffer_fields = tuple(schema.keys())
    return schema

  # ------------------------------------------------------------------
  # Policy / imagination env
  # ------------------------------------------------------------------

  def _init_policy(self) -> None:
    task_specs = resolve_loco_task_specs(
      {
        "lin_vel_x": tuple(self.command_term.cfg.ranges.lin_vel_x),
        "lin_vel_y": tuple(self.command_term.cfg.ranges.lin_vel_y),
        "ang_vel_z": tuple(self.command_term.cfg.ranges.ang_vel_z),
      }
    )
    obs_dim = self.representation.proprio_obs_dim(self.dynamics.num_actions)
    self.actor = MultiEncoderAE(
      obs_dim=obs_dim,
      action_dim=self.dynamics.num_actions,
      task_specs=task_specs,
      slot_mix=self.cfg.slot_mix,
      latent_dim=self.cfg.latent_dim,
      hidden_dims=self.cfg.actor_hidden_dims,
      latent_bc_weight=self.cfg.latent_bc_weight,
      history_length=self.cfg.history_length,
    ).to(self.device)

    critic_input_dim = (
      self.representation.rep_state_dim
      + 3
      + self.sim_context.output_dim
    )
    critic = build_mlp(
      critic_input_dim, self.cfg.critic_hidden_dims, output_dim=1
    ).to(self.device)

    self.wm_env = LocomotionWorldModelEnv(
      dynamics=self.dynamics,
      representation=self.representation,
      env=self.env,
      task_specs=task_specs,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      reward_cfg=self.reward_cfg,
    )
    if torch.cuda.is_available():
      self.wm_env.step = torch.compile(self.wm_env.step)

    policy_cfg = self.cfg.policy
    if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      self.policy_learner = ActorCriticPolicyLearner(
        self.actor, critic, self.wm_env, policy_cfg, device=self.device
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        self.actor, self.wm_env, policy_cfg, device=self.device
      )

  # ------------------------------------------------------------------
  # Real-sim collection
  # ------------------------------------------------------------------

  def _seed_sim_history(self) -> None:
    if self.cfg.history_length == 1:
      return
    seed = self.representation.add_proprio_noise(
      self.env.get_observations()["actor"].to(self.device)
    )
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self.representation.add_proprio_noise(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  def _build_sim_obs_td(
    self,
    sensor: torch.Tensor,
    command: torch.Tensor,
  ) -> TensorDict:
    goals = {"velocity": command}
    return TensorDict(
      {"history": self._collection_history(sensor), "goal_velocity": goals["velocity"]},
      batch_size=[sensor.shape[0]],
      device=self.device,
    )

  def _step_and_store(
    self,
    actions: torch.Tensor,
    curr_states: torch.Tensor,
    actor_td: TensorDict,
    command: torch.Tensor,
    extra_fields: dict[str, torch.Tensor],
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    raw_actions = actions.detach().clone()
    prev_action = self.action_manager.action.clone()

    next_obs, rewards, dones, extras = self.env.step(actions)

    truncated = extras.get(
      "time_outs",
      torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
    )
    terminated = dones.bool() & ~truncated

    fields: dict[str, torch.Tensor] = {
      "state": curr_states,
      "action": raw_actions,
      "prev_action": prev_action,
      "command": command,
      "terminated": terminated,
      "truncated": truncated,
      **extra_fields,
    }
    self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

    self._pending_norm_updates.append(
      (curr_states.clone(), raw_actions.clone(), actor_td.detach().clone())
    )
    return next_obs, rewards, dones, extras

  def _flush_normalization(self) -> None:
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    self.actor.train()
    for actor_td in actor_inputs:
      self.actor.update_normalization(actor_td)
    self._pending_norm_updates.clear()

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)
      sim_ctx = self.sim_context.read(self.env.unwrapped)
      command = self.command_term.generated_commands.to(self.device)

      sensor = self.representation.compute_actor_sensor(
        self.representation.represent(curr_states),
        sim_ctx,
        sim_actor_obs=sim_actor_obs,
        noisy=True,
      )
      actor_td = self._build_sim_obs_td(sensor, command)

      actions = self.actor(actor_td)

      extra_fields = {"sim_ctx": sim_ctx}
      if self.cfg.history_length > 1:
        extra_fields["actor_obs"] = sim_actor_obs

      next_obs, rewards, dones, extras = self._step_and_store(
        actions, curr_states, actor_td, command, extra_fields
      )
      self._advance_sim_history(next_obs["actor"].to(self.device), dones)
      terminated = self.env.unwrapped.termination_manager.terminated
      self.logger.process_env_step(rewards, terminated, extras)

    self._flush_normalization()
    return self.env.num_envs

  # ------------------------------------------------------------------
  # Bookkeeping / main loop
  # ------------------------------------------------------------------

  def _create_log_dir(self) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("logs", self.task_id, timestamp)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Logging to {log_dir}")
    return log_dir

  def _init_wandb(self, log_dir: Path) -> None:
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name or f"{self.task_id}-{log_dir.name}",
      config={
        "env_cfg": asdict(self.env.cfg),
        "runner_cfg": asdict(self.cfg),
      },
    )

  def _cleanup(self) -> None:
    close = getattr(self.env, "close", None)
    if close:
      close()
    wandb.finish()

  def preload_buffer(self, data: dict | TensorDict) -> None:
    """Insert offline transitions (teacher / random collection) into the buffer.

    ``data`` may be a TensorDict or a dict of numpy arrays / tensors. Missing
    ``sim_ctx`` fields are filled with zeros (the normalized DR-range mean);
    missing ``prev_action`` falls back to zeros.
    """
    def _get(name: str, batch_shape: tuple[int, ...]) -> torch.Tensor:
      if name in data:
        t = torch.as_tensor(data[name])
        return t.to(self.device)
      if name == "sim_ctx":
        return torch.zeros(
          (*batch_shape, self.sim_context.output_dim), device=self.device
        )
      if name == "prev_action":
        return torch.zeros((*batch_shape, self.dynamics.num_actions), device=self.device)
      raise KeyError(f"offline data is missing required field '{name}'")

    n = torch.as_tensor(data["state"]).shape[0]
    for lo in range(0, n, self.env.num_envs):
      hi = min(lo + self.env.num_envs, n)
      bs = (hi - lo,)
      self.replay_buffer.insert(
        TensorDict(
          {k: _get(k, bs)[lo:hi] for k in self._buffer_fields},
          batch_size=list(bs),
          device=self.device,
        )
      )
    states = torch.as_tensor(data["state"]).to(self.device)
    actions = torch.as_tensor(data["action"]).to(self.device)
    self.world_model_learner.update_normalization(states, actions)
    print(f"[INFO] Preloaded {n} transitions into the replay buffer")

  def run(self) -> None:
    log_dir = self._create_log_dir()
    self._init_wandb(log_dir)

    self.env.reset()
    self._seed_sim_history()

    print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor] = {}
    log_count = 0
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None

    for it in range(self.cfg.max_iterations):
      num_collected_steps += self.step()

      for _ in range(should_train(it)):
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
          continue

        data = (
          self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        )
        starts = (
          sample_loco_start(
            self.replay_buffer, self.cfg.history_length, self.cfg.policy.batch_size
          )
          for _ in range(self.cfg.policy.num_batches)
        )

        wm_t = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_learn_time += time.time() - wm_t

        pol_t = time.time()
        policy_logs = self.policy_learner.update(starts)
        policy_learn_time += time.time() - pol_t

        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)

      if it % self.cfg.log_interval == 0:
        elapsed = time.time() - start_time
        total_train = wm_learn_time + policy_learn_time
        self.logger.log(
          it=log_count,
          total_it=self.cfg.max_iterations // self.cfg.log_interval,
          collect_time=elapsed - total_train,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
        )
        log_count += 1
        start_time = time.time()
        wm_learn_time = 0
        policy_learn_time = 0
        num_collected_steps = 0

      if it % self.cfg.save_interval == 0:
        assert wandb.run is not None
        if upload is not None:
          upload.result()
        wm_path = str(log_dir / "world_model.pt")
        actor_path = str(log_dir / "actor.pt")
        torch.save(
          {
            "dynamics": self.dynamics.state_dict(),
            "sim_context": self.sim_context.state_dict(),
          },
          wm_path,
        )
        torch.save(self.actor.state_dict(), actor_path)
        files = [wm_path, actor_path]
        critic = getattr(self.policy_learner, "critic", None)
        if critic is not None:
          critic_path = str(log_dir / "critic.pt")
          torch.save(critic.state_dict(), critic_path)
          files.append(critic_path)
        upload = uploader.submit(log_model_artifact, files)

    uploader.shutdown()
    self._cleanup()
