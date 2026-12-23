import contextlib
import multiprocessing as mp
import os
import time

import numpy as np


class PixelSamplerPolicy(object):
    def __init__(self, agent):
        self.agent = agent

    def __call__(self, observations):
        actions, self.agent = self.agent.eval_actions(observations['obs'], observations['state'])
        assert np.isfinite(actions).all()
        return actions


def _pixel_eval_worker(process_id, seeds, env_fn, obs_queue, act_queue, terminal_queue):
    """Eval worker, spawned not forked (the trainer's jax/CUDA and wandb threads deadlock
    forked children). Builds its env from env_fn, never touches jax, and always posts a
    terminal message, even on a crash, so the parent cannot wait forever."""
    import traceback
    trajs, env = [], None
    try:
        # robosuite's env.reset makes a TemporaryDirectory, and the node's /tmp
        # cleaner can reap a per-job TMPDIR between evals.
        if os.environ.get("TMPDIR"):
            os.makedirs(os.environ["TMPDIR"], exist_ok=True)
        env = env_fn()
        for seed in seeds:
            np.random.seed(seed)
            rewards = []
            observation, done = env.reset(), False
            while not done:   # the env wrapper ends every episode by its horizon
                obs_queue.put(observation)
                observation, reward, done, _ = env.step(act_queue.get())
                rewards.append(reward)
            trajs.append(dict(rewards=np.array(rewards, dtype=np.float32)))
    except Exception:
        traceback.print_exc()
    finally:
        terminal_queue.put((process_id, trajs))
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


@contextlib.contextmanager
def cpu_jax():
    """Processes spawned inside start on CPU jax: they re-import the training module, and an
    import-time jax call would otherwise open this job's GPU in each of them."""
    saved = os.environ.get("JAX_PLATFORMS")
    os.environ["JAX_PLATFORMS"] = "cpu"
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("JAX_PLATFORMS", None)
        else:
            os.environ["JAX_PLATFORMS"] = saved


def call_spawned(fn, *args):
    """fn(*args) in a fresh spawned process (with its own renderer), on CPU jax."""
    with cpu_jax(), mp.get_context("spawn").Pool(1) as pool:
        return pool.apply(fn, args)


STALL_S = 900   # no worker progress for this long: drop the silent workers rather than hang


class NoEpisodes(RuntimeError):
    """An eval attempt whose workers all died or stalled before finishing an episode."""


def _sample_parallel(policy, env_fn, n_trajs, n_workers):
    """Episodes in n_workers spawned processes: they render, while this process
    serves policy actions one observation at a time, unbatched as in data
    collection (so EXPO evaluates with the kernel it acts with)."""
    ctx = mp.get_context("spawn")
    # The CPUs this process may run on, not the machine's (a cluster job may get only a few).
    n_cpus = len(os.sched_getaffinity(0))
    n_workers = max(1, min(n_workers, n_trajs, n_cpus))
    per_worker = [n_trajs // n_workers + (1 if i < n_trajs % n_workers else 0) for i in range(n_workers)]

    terminal_queue = ctx.Queue()
    obs_qs = {i: ctx.Queue() for i in range(n_workers)}
    act_qs = {i: ctx.Queue() for i in range(n_workers)}
    processes = {}
    with cpu_jax():
        for i in range(n_workers):
            seeds = list(range(10000 + sum(per_worker[:i]), 10000 + sum(per_worker[:i + 1])))
            processes[i] = ctx.Process(
                target=_pixel_eval_worker,
                args=(i, seeds, env_fn, obs_qs[i], act_qs[i], terminal_queue),
                daemon=True,
            )
            processes[i].start()

    all_trajs = []
    dead_since = {}
    last_progress = time.time()
    while processes:
        while not terminal_queue.empty():
            pid, trajs = terminal_queue.get()
            all_trajs.extend(trajs)
            if pid in processes:
                processes[pid].join(timeout=30)
                del processes[pid]
            obs_qs.pop(pid, None); act_qs.pop(pid, None); dead_since.pop(pid, None)
            last_progress = time.time()
        served = False
        for pid, q in list(obs_qs.items()):
            if q.empty():
                continue
            served = True
            act_qs[pid].put(policy(q.get()))
        if served:
            last_progress = time.time()
        else:
            # a worker killed hard never reaches its terminal put: reap it
            # after a grace period long enough for an in-flight terminal
            now = time.time()
            for pid, p in list(processes.items()):
                if p.is_alive():
                    dead_since.pop(pid, None)
                elif now - dead_since.setdefault(pid, now) > 60:
                    print(f"[eval] worker {pid} died without result", flush=True)
                    del processes[pid]
                    obs_qs.pop(pid, None); act_qs.pop(pid, None); dead_since.pop(pid, None)
            if now - last_progress > STALL_S:   # alive but silent (a hung env or GL call): drop them
                print(f"[eval] workers {sorted(processes)} made no progress for {STALL_S}s; dropped", flush=True)
                for p in processes.values():
                    p.terminate()
                break
            time.sleep(0.001)
    if not all_trajs:
        raise NoEpisodes("every eval worker died or stalled without finishing an episode")
    return all_trajs


def _traj_stats(trajs):
    """return / length / success (return > 0: the rewards are sparse)."""
    return {"return": np.mean([np.sum(t["rewards"]) for t in trajs]),
            "length": np.mean([len(t["rewards"]) for t in trajs]),
            "success": np.mean([float(np.sum(t["rewards"]) > 0) for t in trajs])}


def evaluate_image_robo(agent, env_fn, num_episodes: int, num_workers: int):
    """A short eval (a worker died or stalled) is retried once, and the fuller attempt is kept: a
    raise would end a run that cannot resume. Only an eval with no episodes in either attempt
    raises. n_episodes is always logged."""
    best = []
    for attempt in (1, 2):
        try:
            trajs, why = _sample_parallel(PixelSamplerPolicy(agent), env_fn, num_episodes, num_workers), ""
        except NoEpisodes as e:
            if attempt == 2 and not best:
                raise
            trajs, why = [], f" ({e})"
        best = max(best, trajs, key=len)
        if len(best) >= num_episodes:
            break
        print(f"[eval] WARNING: {len(trajs)} of {num_episodes} episodes{why}"
              + ("; retrying" if attempt == 1 else f"; keeping {len(best)}"), flush=True)
    return {**_traj_stats(best), "n_episodes": len(best)}
