from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def apply_payload_force_to_bodies(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  mass_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  gravity: float = 9.81,
  body_mass_weights: tuple[float, ...] | None = None,
  lateral_force_range: tuple[float, float] = (0.0, 0.0),
  torque_range: tuple[float, float] = (0.0, 0.0),
) -> None:
  """Apply episode-long payload-like external wrench to selected bodies.

  This approximates objects resting on the arms/hands by applying a
  constant downward force sampled from a payload mass range.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

  asset: Entity = env.scene[asset_cfg.name]

  num_bodies = (
    len(asset_cfg.body_ids)
    if isinstance(asset_cfg.body_ids, list)
    else asset.num_bodies
  )

  size = (len(env_ids), num_bodies, 3)

  # Per-body payload mass. If you want total payload mass split across both arms,
  # change this to sample once per env and divide by num_bodies.
  mass = torch.empty((len(env_ids), num_bodies), device=env.device)
  mass.uniform_(mass_range[0], mass_range[1])

  forces = torch.zeros(size, device=env.device)
  torques = torch.zeros(size, device=env.device)

  # Optional small horizontal perturbation.
  if lateral_force_range != (0.0, 0.0):
    forces[..., 0].uniform_(lateral_force_range[0], lateral_force_range[1])
    forces[..., 1].uniform_(lateral_force_range[0], lateral_force_range[1])

  # Payload gravity.
  forces[..., 2] = -mass * gravity

  if torque_range != (0.0, 0.0):
    torques.uniform_(torque_range[0], torque_range[1])

  asset.write_external_wrench_to_sim(
    forces,
    torques,
    env_ids=env_ids,
    body_ids=asset_cfg.body_ids,
  )
