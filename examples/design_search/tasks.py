from abc import ABC, abstractmethod
import numpy as np
import pyrobotdesign as rd

class ForwardSpeedTask(ABC):
  def __init__(self, time_step=1.0/240, discount_factor=0.99, interval=16,
               horizon=16, episode_len=128, noise_seed=0, force_std=0.0,
               torque_std=0.0):
    self.time_step = time_step
    self.discount_factor = discount_factor
    self.interval = interval
    self.horizon = horizon
    self.episode_len = episode_len
    self.noise_seed = noise_seed
    self.force_std = force_std
    self.torque_std = torque_std

    self.objective_fn = rd.DotProductObjective()
    self.objective_fn.base_dir_weight = np.array([-2.0, 0.0, 0.0])
    self.objective_fn.base_up_weight = np.array([0.0, 2.0, 0.0])
    self.objective_fn.base_vel_weight = np.array([2.0, 0.0, 0.0])

    # Maximum reasonable result (designs achieving higher results are rejected)
    self.result_bound = 10.0

  def get_objective_fn(self):
    return self.objective_fn

  def add_noise(self, sim, time_step_idx):
    assert sim.get_robot_count() == 1
    noise_rng = np.random.RandomState(self.noise_seed + time_step_idx)
    sim.add_link_force_torque(0, 0,
                              noise_rng.normal(0.0, self.force_std, size=3),
                              noise_rng.normal(0.0, self.torque_std, size=3))

  @abstractmethod
  def add_terrain(self, sim):
    pass

class FlatTerrainTask(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible over flat
  terrain.
  """

  def __init__(self, **kwargs):
    super().__init__(**kwargs)

    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [40.0, 1.0, 10.0])

  def add_terrain(self, sim):
    sim.add_prop(self.floor, [0.0, -1.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

class RidgedTerrainTask(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible over ridged
  terrain.
  """

  def __init__(self, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 1.0, 10.0])
    self.bump = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [0.1, 0.2, 10.0])

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    sim.add_prop(self.floor, [0.0, -1.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    for i in range(20):
      sim.add_prop(self.bump,
                   [rng.normal(0.5, 0.1) + i, -0.2 + 0.02 * (i + 1), 0.0],
                   rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

class GapTerrainTask(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible over
  terrain with several large gaps.
  """

  def __init__(self, x_min=-20.0, x_max=20.0, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    rng = np.random.RandomState(self.seed)
    gap_centers = np.arange(0.5, x_max, 1.0)
    gap_centers += rng.normal(0.0, 0.1, size=gap_centers.shape)
    gap_widths = np.linspace(0.1, 0.5, num=len(gap_centers))
    platform_x_min = np.concatenate(([x_min], gap_centers + 0.5 * gap_widths))
    platform_x_max = np.concatenate((gap_centers - 0.5 * gap_widths, [x_max]))
    platform_x = 0.5 * (platform_x_min + platform_x_max)
    platform_half_widths = 0.5 * (platform_x_max - platform_x_min)

    self.platform_x = platform_x
    self.platforms = [
        rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [half_width, 1.0, 10.0]) for
        half_width in platform_half_widths]
    self.floor_x = 0.5 * (x_min + x_max)
    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5,
                         [0.5 * (x_max - x_min), 1.0, 10.0])

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    for i, (x, platform) in enumerate(zip(self.platform_x, self.platforms)):
      sim.add_prop(platform, [x, -1.0 + rng.normal(0.0, 0.01 * i), 0.0],
                   rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.floor, [self.floor_x, -2.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

class SteppedTerrainTask(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible on stepped
  terrain.
  """

  def __init__(self, x_min=-20.0, x_max=20.0, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    rng = np.random.RandomState(self.seed)
    edge_x = np.arange(0.0, x_max, 0.5)
    edge_x += rng.normal(0.0, 0.1, size=edge_x.shape)
    platform_x_min = np.concatenate(([x_min], edge_x))
    platform_x_max = np.concatenate((edge_x, [x_max]))
    platform_x = 0.5 * (platform_x_min + platform_x_max)
    platform_half_widths = 0.5 * (platform_x_max - platform_x_min)

    self.platform_x = platform_x
    self.platforms = [
        rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [half_width, 1.0, 10.0]) for
        half_width in platform_half_widths]

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    y = -1.0
    for i, (x, platform) in enumerate(zip(self.platform_x, self.platforms)):
      sim.add_prop(platform, [x, y, 0.0], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
      y += rng.normal(0.0, min(0.015 * i, 0.1))

class WallTerrainTask(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible around a
  series of walls.
  """

  def __init__(self, seed=0, **kwargs):
    super().__init__(horizon=32, **kwargs)
    self.seed = seed

    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 1.0, 10.0])
    self.wall = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [0.05, 0.5, 0.25])
    self.side_wall = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20, 0.5, 0.05])

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    sim.add_prop(self.floor, [0.0, -1.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.side_wall, [0.0, 0.0, 1.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.side_wall, [0.0, 0.0, -1.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    for i in range(10):
      sim.add_prop(self.wall,
                   [rng.normal(2.0 * i + 0.5, 0.1), 0.0, rng.normal(i % 2 - 0.5, 0.1)],
                   rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

class FrozenLakeTask(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible on a flat,
  low-friction surface.
  """

  def __init__(self, **kwargs):
    super().__init__(**kwargs)

    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.05, [20.0, 1.0, 10.0])
    self.floor.color = [0.8, 0.9, 1.0]

  def add_terrain(self, sim):
    sim.add_prop(self.floor, [0.0, -1.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

class HillTerrainTask(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible over
  terrain with hills.
  """

  def __init__(self, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    self.rng = np.random.RandomState(self.seed)
    y = np.clip(self.rng.normal(0.5, 0.125, size=(97, 33)), 0.0, 1.0)
    self.heightfield = rd.HeightfieldProp(0.5, [30.0, 0.25, 10.0], y)

  def add_terrain(self, sim):
    sim.add_prop(self.heightfield, [20.0, -0.25, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

'''
higher ridges at beginning
'''
class NewRidgedTerrainTask(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible over ridged
  terrain.
  """

  def __init__(self, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 1.0, 10.0])
    self.bump = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [0.1, 0.2, 10.0])

    self.objective_fn.base_dir_weight = np.array([-1.0, 0.0, 0.0])
    self.objective_fn.base_up_weight = np.array([0.0, 1.0, 0.0])
    self.objective_fn.base_vel_weight = np.array([8.0, 0.0, 0.0])

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    sim.add_prop(self.floor, [0.0, -1.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    for i in range(20):
      sim.add_prop(self.bump,
                   [rng.normal(0.5, 0.05) + i, -0.2 + rng.uniform(0.06, min(0.20, 0.09 * (i + 1))), 0.0],
                   rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

'''
higher ridges at beginning
'''
class NewRidgedTerrainTask2(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible over ridged
  terrain.
  """

  def __init__(self, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 1.0, 10.0])
    self.bump = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [0.1, 0.2, 10.0])

    self.objective_fn.base_dir_weight = np.array([-1.0, 0.0, 0.0])
    self.objective_fn.base_up_weight = np.array([0.0, 1.0, 0.0])
    self.objective_fn.base_vel_weight = np.array([8.0, 0.0, 0.0])

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    sim.add_prop(self.floor, [0.0, -1.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    for i in range(20):
      if i == 0:
        sim.add_prop(self.bump,
                [rng.normal(0.5, 0.05) + i, -0.2 + 0.06, 0.0],
                rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
      if i == 1:
        sim.add_prop(self.bump,
            [rng.normal(0.5, 0.05) + i, -0.2 + 0.12, 0.0],
            rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
      if i > 1:
        sim.add_prop(self.bump,
                    [rng.normal(0.5, 0.05) + i, -0.2 + 0.18, 0.0],
                    rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

'''
wider gaps at beginning
'''
class NewGapTerrainTask(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible over
  terrain with several large gaps.
  """

  def __init__(self, x_min=-20.0, x_max=20.0, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    rng = np.random.RandomState(self.seed)
    gap_centers = np.arange(0.5, x_max, 0.7)
    gap_centers += rng.normal(0.0, 0.05, size=gap_centers.shape)
    gap_widths = np.zeros(len(gap_centers))
    for i in range(len(gap_widths)):
      gap_widths[i] = rng.uniform(min(0.06 * (i + 1), 0.2), min(0.12 * (i + 1), 0.4))

    platform_x_min = np.concatenate(([x_min], gap_centers + 0.5 * gap_widths))
    platform_x_max = np.concatenate((gap_centers - 0.5 * gap_widths, [x_max]))
    platform_x = 0.5 * (platform_x_min + platform_x_max)
    platform_half_widths = 0.5 * (platform_x_max - platform_x_min)

    self.platform_x = platform_x
    self.platforms = [
        rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [half_width, 1.0, 10.0]) for
        half_width in platform_half_widths]
    self.floor_x = 0.5 * (x_min + x_max)
    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5,
                         [0.5 * (x_max - x_min), 1.0, 10.0])

    self.objective_fn.base_dir_weight = np.array([-1.0, 0.0, 0.0])
    self.objective_fn.base_up_weight = np.array([0.0, 1.0, 0.0])
    self.objective_fn.base_vel_weight = np.array([3.0, 0.0, 0.0])

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    for i, (x, platform) in enumerate(zip(self.platform_x, self.platforms)):
      sim.add_prop(platform, [x, -1.0, 0.0],
                  rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    # for i, (x, platform) in enumerate(zip(self.platform_x, self.platforms)):
    #   sim.add_prop(platform, [x, -1.0 + rng.normal(0.0, 0.01 * i), 0.0],
    #             rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.floor, [self.floor_x, -2.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

'''
regular upward stairs
'''
class NewSteppedTerrainTask1(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible on stepped
  terrain.
  """

  def __init__(self, x_min=-20.0, x_max=20.0, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    rng = np.random.RandomState(self.seed)
    edge_x = np.arange(0.0, x_max, 0.3)
    # edge_x += rng.normal(0.0, 0.05, size=edge_x.shape)
    platform_x_min = np.concatenate(([x_min], edge_x))
    platform_x_max = np.concatenate((edge_x, [x_max]))
    platform_x = 0.5 * (platform_x_min + platform_x_max)
    platform_half_widths = 0.5 * (platform_x_max - platform_x_min)

    self.platform_x = platform_x
    self.platforms = [
        rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [half_width, 5.0, 10.0]) for
        half_width in platform_half_widths]

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    for i, (x, platform) in enumerate(zip(self.platform_x, self.platforms)):
      sim.add_prop(platform, [0.5 + x, -5.0 + i * 0.07, 0.0], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

'''
regular upward stairs
'''
class NewSteppedTerrainTask2(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible on stepped
  terrain.
  """

  def __init__(self, x_min=-20.0, x_max=20.0, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    rng = np.random.RandomState(self.seed)
    edge_x = np.arange(0.0, x_max, 0.3)
    # edge_x += rng.normal(0.0, 0.1, size=edge_x.shape)
    platform_x_min = np.concatenate(([x_min], edge_x))
    platform_x_max = np.concatenate((edge_x, [x_max]))
    platform_x = 0.5 * (platform_x_min + platform_x_max)
    platform_half_widths = 0.5 * (platform_x_max - platform_x_min)

    self.platform_x = platform_x
    self.platforms = [
        rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [half_width, 5.0, 10.0]) for
        half_width in platform_half_widths]

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    y = -1.0
    for i, (x, platform) in enumerate(zip(self.platform_x, self.platforms)):
      sim.add_prop(platform, [0.5 + x, -5.0 + i * 0.05, 0.0], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

'''
regular upward stairs
'''
class NewSteppedTerrainTask3(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible on stepped
  terrain.
  """

  def __init__(self, x_min=-20.0, x_max=20.0, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    rng = np.random.RandomState(self.seed)
    edge_x = np.arange(0.0, x_max, 0.3)
    # edge_x += rng.normal(0.0, 0.1, size=edge_x.shape)
    platform_x_min = np.concatenate(([x_min], edge_x))
    platform_x_max = np.concatenate((edge_x, [x_max]))
    platform_x = 0.5 * (platform_x_min + platform_x_max)
    platform_half_widths = 0.5 * (platform_x_max - platform_x_min)

    self.platform_x = platform_x
    self.platforms = [
        rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [half_width, 5.0, 10.0]) for
        half_width in platform_half_widths]

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    y = -5.0
    for i, (x, platform) in enumerate(zip(self.platform_x, self.platforms)):
      sim.add_prop(platform, [x, y, 0.0], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
      # y += rng.normal(0.0, min(0.015 * i, 0.1))
      y += rng.uniform(0.0, min(0.02 * i, 0.1))

'''
regular upward stairs
'''
class NewSteppedTerrainTask4(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible on stepped
  terrain.
  """

  def __init__(self, x_min=-20.0, x_max=20.0, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    rng = np.random.RandomState(self.seed)
    edge_x = np.arange(0.0, x_max, 0.3)
    # edge_x += rng.normal(0.0, 0.05, size=edge_x.shape)
    platform_x_min = np.concatenate(([x_min], edge_x))
    platform_x_max = np.concatenate((edge_x, [x_max]))
    platform_x = 0.5 * (platform_x_min + platform_x_max)
    platform_half_widths = 0.5 * (platform_x_max - platform_x_min)

    self.platform_x = platform_x
    self.platforms = [
        rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [half_width, 5.0, 10.0]) for
        half_width in platform_half_widths]

    self.objective_fn.base_dir_weight = np.array([-1.0, 0.0, 0.0])
    self.objective_fn.base_up_weight = np.array([0.0, 1.0, 0.0])
    self.objective_fn.base_vel_weight = np.array([8.0, 0.0, 0.0])

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    for i, (x, platform) in enumerate(zip(self.platform_x, self.platforms)):
      sim.add_prop(platform, [0.5 + x, -5.0 + i * 0.1, 0.0], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

class NewWallTerrainTask(ForwardSpeedTask):
  """
  Task where the objective is to move forward as quickly as possible around a
  series of walls.
  """

  def __init__(self, seed=0, **kwargs):
    super().__init__(horizon=32, **kwargs)
    self.seed = seed

    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 1.0, 10.0])
    self.wall = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [0.05, 0.5, 0.45])
    self.side_wall = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20, 0.5, 0.05])

    self.objective_fn.base_dir_weight = np.array([-1.0, 0.0, 0.0])
    self.objective_fn.base_up_weight = np.array([0.0, 1.0, 0.0])
    self.objective_fn.base_vel_weight = np.array([8.0, 0.0, 0.0])

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    sim.add_prop(self.floor, [0.0, -1.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.side_wall, [0.0, 0.0, 1.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.side_wall, [0.0, 0.0, -1.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    for i in range(10):
      sim.add_prop(self.wall,
                   [1.5 * i + 0.5, 0.0, i % 2 - 0.5],
                   rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
      

class LowTunnelTerrainTask(ForwardSpeedTask):
  """
  Custom Task: Plafond bas progressif avec petits obstacles au sol (style Limbo / Spéléologie).
  Bloque les morphologies hautes (échassiers) et favorise les robots larges/surbaissés ou rampants.
  """

  def __init__(self, seed=0, **kwargs):
    # On garde horizon=16 (par défaut) et les poids standards pour un calcul rapide et comparable !
    super().__init__(**kwargs)
    self.seed = seed

    # Sol standard (surface supérieure à y = 0.0)
    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 1.0, 10.0])
    
    # Plafond du tunnel : commence à x = 1.0m (demi-longueur X = 10.0m, demi-épaisseur Y = 0.5m)
    # Laisse 24 cm de hauteur libre sous le plafond (y de 0.0 à 0.24)
    self.ceiling = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [10.0, 0.5, 10.0])
    self.ceiling.color = [0.4, 0.4, 0.45]

    # Petites barres au sol (4 cm de haut) pour empêcher un simple bloc sans pattes de glisser
    self.ridge = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [0.06, 0.02, 10.0])
    self.ridge.color = [0.7, 0.5, 0.3]

  def add_terrain(self, sim):
    rng = np.random.RandomState(self.seed)
    # 1. Sol à y = -1.0 (surface à y = 0.0)
    sim.add_prop(self.floor, [0.0, -1.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    
    # 2. Plafond placé à x = 11.0 (couvre de x = 1.0m à x = 21.0m)
    # Centre Y = 0.24 (hauteur libre) + 0.5 (demi-épaisseur) = 0.74
    sim.add_prop(self.ceiling, [11.0, 0.74, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

    # 3. Petits obstacles au sol tous les 1.2m sous le tunnel
    for i in range(15):
      x_pos = 1.5 + 1.2 * i + rng.normal(0.0, 0.05)
      # Centre Y = 0.02 -> dépasse de 4 cm au-dessus du sol (y = 0.04)
      sim.add_prop(self.ridge, [x_pos, 0.02, 0.0],
                   rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
      
      
class NarrowTrenchTerrainTask(ForwardSpeedTask):
  """
  Custom Task: Couloir plat ultra-étroit (56 cm de largeur libre), sans bosses au sol.
  Isoler purement la contrainte latérale pour bloquer les 2 longs membres de GHS.
  """

  def __init__(self, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed

    # 1. Sol plat standard
    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 1.0, 10.0])

    # 2. Murs du couloir étroit (de x = 0.45m à x = 20.45m)
    self.trench_wall = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [10.0, 0.6, 0.10])
    self.trench_wall.color = [0.35, 0.4, 0.45]

    # 3. Bloqueurs latéraux à l'entrée (x = 0.55m) pour empêcher de contourner le couloir
    self.entry_blocker = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [0.10, 0.6, 2.0])
    self.entry_blocker.color = [0.35, 0.4, 0.45]

  def add_terrain(self, sim):
    sim.add_prop(self.floor, [0.0, -1.0, 0.0],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

    # Couloir de 56 cm de large (z de -0.28 à +0.28)
    sim.add_prop(self.trench_wall, [10.45, 0.5, 0.38],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.trench_wall, [10.45, 0.5, -0.38],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

    # Murs perpendiculaires à l'entrée pour bloquer les grands bras dès le 1er pas
    sim.add_prop(self.entry_blocker, [0.55, 0.5, 2.28],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.entry_blocker, [0.55, 0.5, -2.28],
                 rd.Quaterniond(1.0, 0.0, 0.0, 0.0))

class NarrowTunnelTerrainTask(ForwardSpeedTask):
  """
  Couloir assoupli (52 cm de large, z in [-0.26, +0.26]) avec plafond bas (28 cm).
  """
  def __init__(self, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed
    self.floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 1.0, 10.0])
    self.trench_wall = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [10.0, 0.6, 0.10])
    self.trench_wall.color = [0.35, 0.4, 0.45]
    self.entry_blocker = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [0.10, 0.6, 2.0])
    self.entry_blocker.color = [0.35, 0.4, 0.45]
    self.ceiling = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [10.0, 0.5, 10.0])
    self.ceiling.color = [0.4, 0.4, 0.45]

  def add_terrain(self, sim):
    sim.add_prop(self.floor, [0.0, -1.0, 0.0], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.trench_wall, [10.45, 0.5,  0.36], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.trench_wall, [10.45, 0.5, -0.36], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.entry_blocker, [0.55, 0.5,  2.26], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.entry_blocker, [0.55, 0.5, -2.26], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.ceiling, [10.45, 0.78, 0.0], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))


class TwinRailsTerrainTask(ForwardSpeedTask):
  """
  Fossé central assoupli (38 cm, z in [-0.19, +0.19]) avec deux banquettes latérales.
  """
  def __init__(self, seed=0, **kwargs):
    super().__init__(**kwargs)
    self.seed = seed
    self.rail = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 0.5, 2.0])
    self.rail.color = [0.45, 0.55, 0.65]
    self.pit_floor = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [20.0, 0.5, 10.0])
    self.pit_floor.color = [0.25, 0.25, 0.28]
    self.pit_baffle = rd.Prop(rd.PropShape.BOX, 0.0, 0.5, [0.05, 0.425, 0.19])
    self.pit_baffle.color = [0.6, 0.3, 0.3]

  def add_terrain(self, sim):
    sim.add_prop(self.rail, [0.0, -0.5,  2.19], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.rail, [0.0, -0.5, -2.19], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    sim.add_prop(self.pit_floor, [0.0, -1.5, 0.0], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
    for i in range(25):
      sim.add_prop(self.pit_baffle, [0.4 + 0.8 * i, -0.575, 0.0], rd.Quaterniond(1.0, 0.0, 0.0, 0.0))
