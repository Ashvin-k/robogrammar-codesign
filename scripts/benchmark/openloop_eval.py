"""Open-loop gait evaluation, an alternative to per-step MPPI replanning.

Every hinge gets a fixed periodic position target
u_j(t) = offset_j + amp_j * sin(omega * t + phase_j); only the per-joint
[amp, phase, offset] are optimized (sep-CMA-ES, short episodes first, full
length last). A whole population of gaits is rolled out in parallel on the
engine's C++ thread pool by feeding a ConstantInputSampler to MPPIOptimizer
and reading back last_sim_returns. The best gait is then replayed with task
noise, so the returned reward is on the same scale as the MPC path (mean
per-sim-step objective) at roughly 3-4x fewer sim steps. Open-loop cannot
react to the terrain, so scores bias low vs MPC on reactive terrains.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import numpy as np

DEFAULT_POP = 32
DEFAULT_FREQ_HZ = 1.2
DEFAULT_AMP_MAX = 0.6
OFFSET_MAX = 0.5 * np.pi  # +/-90 deg posture bias on the servo target

#valeur modifié pour etre plus coherant avec mpc
def default_sched(episode_len: int) -> list:
    """(generations, episode length) tiers, short to full. Only full-length
    generations can set the winning gait."""
    return [
        (128, max(24, episode_len // 4)), # 128 générations (courtes)
        (64, max(48, episode_len // 2)),  # 64 générations (moyennes)
        (64, episode_len),                # 64 générations (complètes)
    ]


def _cma_init(n: int, pop: int) -> dict:
    """sep-CMA-ES state: diagonal covariance, CSA step-size, separable-case
    learning-rate speedup of (n+2)/3."""
    mu = max(1, pop // 2)
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / np.sum(w ** 2)
    cs = (mueff + 2) / (n + mueff + 5)
    ds = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    c1 *= (n + 2) / 3.0
    cmu *= (n + 2) / 3.0
    if c1 + cmu > 1:
        f = c1 + cmu
        c1 /= f
        cmu /= f
    chiN = np.sqrt(n) * (1 - 1.0 / (4 * n) + 1.0 / (21 * n * n))
    return dict(n=n, mu=mu, w=w, mueff=mueff, cs=cs, ds=ds, cc=cc, c1=c1,
                cmu=cmu, chiN=chiN, m=np.zeros(n), sig=0.5, C=np.ones(n),
                ps=np.zeros(n), pc=np.zeros(n))


def _cma_update(es: dict, z: np.ndarray, y: np.ndarray, ret: np.ndarray,
                gen: int) -> None:
    w = es["w"]
    mu = es["mu"]
    idx = np.argsort(ret)[::-1][:mu]
    zs = z[idx]
    ys = y[idx]
    wz = w @ zs
    wy = w @ ys
    es["m"] = es["m"] + es["sig"] * wy
    es["ps"] = ((1 - es["cs"]) * es["ps"]
                + np.sqrt(es["cs"] * (2 - es["cs"]) * es["mueff"]) * wz)
    psn = float(np.linalg.norm(es["ps"]))
    es["sig"] = float(np.clip(
        es["sig"] * np.exp((es["cs"] / es["ds"]) * (psn / es["chiN"] - 1)),
        1e-3, 10.0))
    hs = 1.0 if (psn / np.sqrt(1 - (1 - es["cs"]) ** (2 * (gen + 1)))
                 / es["chiN"]) < 1.4 + 2.0 / (es["n"] + 1) else 0.0
    es["pc"] = ((1 - es["cc"]) * es["pc"]
                + hs * np.sqrt(es["cc"] * (2 - es["cc"]) * es["mueff"]) * wy)
    es["C"] = ((1 - es["c1"] - es["cmu"]) * es["C"]
               + es["c1"] * (es["pc"] ** 2
                             + (1 - hs) * es["cc"] * (2 - es["cc"]) * es["C"])
               + es["cmu"] * (w @ (ys ** 2)))
    es["C"] = np.maximum(es["C"], 1e-8)


def _gait_sequences(amp: np.ndarray, phase: np.ndarray, offset: np.ndarray,
                    omega: float, length: int) -> np.ndarray:
    """[pop, dof] params -> [pop, dof, length] targets, one per control step."""
    t = np.arange(length)[None, None, :]
    return offset[:, :, None] + amp[:, :, None] * np.sin(
        omega * t + phase[:, :, None])


def _optimize_gait(rd: Any, task: Any, make_sim_fn: Any, objective_fn: Any,
                   dof_count: int, opt_seed: int, thread_count: int,
                   pop: int, freq_hz: float, amp_max: float,
                   sched: Optional[Sequence[Tuple[int, int]]]
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the best (amp, phase, offset) seen in a full-length generation
    (noiseless episodes, like MPC planning rollouts)."""
    episode_len = int(task.episode_len)
    interval = int(task.interval)
    if sched is None:
        sched = default_sched(episode_len)
    gen_lengths = [min(int(length) if int(length) > 0 else episode_len,
                       episode_len)
                   for (cnt, length) in sched
                   for _ in range(int(cnt))] or [episode_len]

    rng = np.random.RandomState(int(opt_seed) & 0x7FFFFFFF)
    # Phase advance per CONTROL step; targets are held for `interval` sim steps.
    omega = 2.0 * np.pi * freq_hz * interval * float(task.time_step)
    amid = ascl = 0.5 * amp_max

    es = _cma_init(3 * dof_count, pop)
    evaluators: dict = {}  # episode length -> (sampler, optimizer)

    def evaluator(length: int):
        if length not in evaluators:
            sampler = rd.ConstantInputSampler()
            # kappa/discount 1.0: the MPPI average is unused and ranking is
            # undiscounted so it matches the final mean-reward metric.
            opt = rd.MPPIOptimizer(1.0, 1.0, dof_count, interval, length, pop,
                                   thread_count, int(opt_seed) & 0x7FFFFFFF,
                                   make_sim_fn, objective_fn,
                                   rd.NullValueEstimator(), sampler)
            evaluators[length] = (sampler, opt)
        return evaluators[length]

    best_score = -np.inf
    best_params = (np.zeros(dof_count), np.zeros(dof_count),
                   np.zeros(dof_count))
    total_gens = len(gen_lengths)
    for gen, length in enumerate(gen_lengths):
        z = rng.standard_normal((pop, es["n"]))
        y = np.sqrt(es["C"]) * z
        x = es["m"] + es["sig"] * y
        amp = np.clip(amid + ascl * x[:, :dof_count], 0.0, amp_max)
        phase = np.pi + np.pi * x[:, dof_count:2 * dof_count]
        offset = np.clip(OFFSET_MAX * x[:, 2 * dof_count:],
                         -OFFSET_MAX, OFFSET_MAX)
        seqs = _gait_sequences(amp, phase, offset, omega, length)
        sampler, opt = evaluator(length)
        # ConstantInputSampler serves sample k the row block [k*dof, (k+1)*dof).
        sampler.samples = seqs.reshape(pop * dof_count, length)
        opt.update()
        ret = np.asarray(opt.last_sim_returns, dtype=float) / float(
            length * interval)
        if length >= episode_len:
            k = int(np.argmax(ret))
            if ret[k] > best_score:
                best_score = float(ret[k])
                best_params = (amp[k].copy(), phase[k].copy(),
                               offset[k].copy())
        if gen < total_gens - 1:
            _cma_update(es, z, y, ret, gen)
    return best_params


def simulate_openloop(robot: Any, task: Any, opt_seed: int, thread_count: int,
                 episode_count: int = 1, *, pop: int = DEFAULT_POP,
                 freq_hz: float = DEFAULT_FREQ_HZ,
                 amp_max: float = DEFAULT_AMP_MAX,
                 sched: Optional[Sequence[Tuple[int, int]]] = None,
                 return_gait_params: bool = False,
                 ) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Drop-in replacement for design_search.simulate: same signature, same
    (input_sequence, mean_reward) return. episode_count is accepted for
    signature parity but unused (no value estimator to train).

    ``return_gait_params=True`` appends a third dict {amp, phase, offset,
    freq_hz} (one amp/phase/offset value per DOF) describing the optimized
    per-joint sine gait -- opt-in so the default 2-tuple contract used
    elsewhere in the pipeline (as a generic ``simulate_fn``) is unchanged.
    """
    import pyrobotdesign as rd
    import design_search as ds

    robot_init_pos, has_self_collision = ds.presimulate(robot)
    if has_self_collision:
        return (None, None, None) if return_gait_params else (None, None)

    def make_sim_fn():
        sim = rd.BulletSimulation(task.time_step)
        task.add_terrain(sim)
        # Rotate 180 degrees around the y axis, so the base points to the right
        sim.add_robot(robot, robot_init_pos, rd.Quaterniond(0.0, 0.0, 1.0, 0.0))
        return sim

    main_sim = make_sim_fn()
    robot_idx = main_sim.find_robot_index(robot)
    dof_count = main_sim.get_robot_dof_count(robot_idx)
    episode_len = int(task.episode_len)
    interval = int(task.interval)
    objective_fn = task.get_objective_fn()

    if dof_count > 0:
        amp, phase, offset = _optimize_gait(
            rd, task, make_sim_fn, objective_fn, dof_count, opt_seed,
            thread_count, pop, freq_hz, amp_max, sched)
    else:
        amp = phase = offset = np.zeros(0)

    omega = 2.0 * np.pi * freq_hz * interval * float(task.time_step)
    t = np.arange(episode_len)[None, :]
    input_sequence = offset[:, None] + amp[:, None] * np.sin(
        omega * t + phase[:, None])

    # Replay the best gait WITH task noise, like the MPC path's final rollout.
    rewards = np.zeros(episode_len * interval)
    for j in range(episode_len):
        for k in range(interval):
            main_sim.set_joint_targets(robot_idx,
                                       input_sequence[:, j].reshape(-1, 1))
            task.add_noise(main_sim, j * interval + k)
            main_sim.step()
            rewards[j * interval + k] = objective_fn(main_sim)

    mean_reward = float(np.mean(rewards))
    if return_gait_params:
        gait_params = {"amp": amp, "phase": phase, "offset": offset, "freq_hz": freq_hz}
        return input_sequence, mean_reward, gait_params
    return input_sequence, mean_reward


def make_openloop_simulate_fn(*, pop: int = DEFAULT_POP,
                         freq_hz: float = DEFAULT_FREQ_HZ,
                         amp_max: float = DEFAULT_AMP_MAX,
                         sched: Optional[Sequence[Tuple[int, int]]] = None
                         ) -> Any:
    """Bind open-loop gait hyperparameters into a callable with design_search.simulate's
    signature, for injection anywhere a simulate_fn is expected."""

    def _simulate(robot: Any, task: Any, opt_seed: int, thread_count: int,
                  episode_count: int = 1):
        return simulate_openloop(robot, task, opt_seed, thread_count, episode_count,
                            pop=pop, freq_hz=freq_hz, amp_max=amp_max,
                            sched=sched)

    return _simulate
