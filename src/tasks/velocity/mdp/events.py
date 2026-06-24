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

  This event approximates an object resting on the arms by applying a
  constant downward force to selected robot bodies.

  The intended behavior is:
  - sample one total payload mass per environment;
  - distribute that total mass over the selected bodies;
  - optionally add small lateral forces and torques.

  For Condition S, use symmetric body_mass_weights. For example, with body
  order:

    left_elbow_link
    left_wrist_yaw_link
    right_elbow_link
    right_wrist_yaw_link

  weights:

    (0.35, 0.15, 0.35, 0.15)

  produce a symmetric left/right split:

    left  = 0.35 + 0.15 = 0.50
    right = 0.35 + 0.15 = 0.50
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

  asset: Entity = env.scene[asset_cfg.name]

  if asset_cfg.body_ids is None:
    body_ids = None
    num_bodies = asset.num_bodies
  else:
    body_ids = asset_cfg.body_ids
    num_bodies = len(body_ids)

  num_envs = len(env_ids)
  wrench_shape = (num_envs, num_bodies, 3)

  forces = torch.zeros(wrench_shape, device=env.device)
  torques = torch.zeros(wrench_shape, device=env.device)

  if body_mass_weights is None:
    weights = torch.ones(num_bodies, device=env.device) / num_bodies
  else:
    if len(body_mass_weights) != num_bodies:
      raise ValueError(
        "body_mass_weights length must match the number of selected bodies: "
        f"got {len(body_mass_weights)} weights for {num_bodies} bodies."
      )

    weights = torch.tensor(body_mass_weights, device=env.device, dtype=torch.float)
    weight_sum = weights.sum()

    if torch.isclose(weight_sum, torch.zeros((), device=env.device)):
      raise ValueError("body_mass_weights must not sum to zero.")

    weights = weights / weight_sum

  total_mass = torch.empty((num_envs, 1), device=env.device)
  total_mass.uniform_(mass_range[0], mass_range[1])

  body_mass = total_mass * weights.unsqueeze(0)

  forces[..., 2] = -body_mass * gravity

  if lateral_force_range != (0.0, 0.0):
    forces[..., 0].uniform_(lateral_force_range[0], lateral_force_range[1])
    forces[..., 1].uniform_(lateral_force_range[0], lateral_force_range[1])

  if torque_range != (0.0, 0.0):
    torques.uniform_(torque_range[0], torque_range[1])

  asset.write_external_wrench_to_sim(
    forces,
    torques,
    env_ids=env_ids,
    body_ids=body_ids,
  )
