import numpy as np

from abr_sim import ABREnv, BITRATES, MU, LAM, make_trace

EPS_TOL = 1e-9


def estimate_throughput(history, default):
    """Arithmetic mean of the last three observed throughputs (or all available)."""
    if len(history) == 0:
        return default
    return float(np.mean(history[-3:]))


def bitrate_index(b):
    return int(np.argmin(np.abs(BITRATES - b)))


# --------------------------------------------------------------------------
# Conventional controllers
# --------------------------------------------------------------------------
class FixedPolicy:
    def __init__(self, bitrate):
        self.idx = bitrate_index(bitrate)
        self.name = f"Fixed-{BITRATES[self.idx]:.2f}"

    def select(self, obs):
        return self.idx


class RateBasedPolicy:
    """Highest bitrate <= 0.85 x (mean of last 3 throughputs); 0.30 for chunk 1."""
    name = "Rate-based"

    def __init__(self, safety=0.85):
        self.safety = safety

    def select(self, obs):
        if len(obs["tput_history"]) == 0:
            return 0
        limit = self.safety * estimate_throughput(obs["tput_history"], None)
        feasible = np.nonzero(BITRATES <= limit + EPS_TOL)[0]
        return int(feasible[-1]) if len(feasible) else 0


class BufferBasedPolicy:
    """Bitrate from buffer table; intervals are [lo, hi) except [18, 20]."""
    name = "Buffer-based"
    LOWER_BOUNDS = np.array([0.0, 4.0, 8.0, 12.0, 16.0, 18.0])

    def select(self, obs):
        # side="right" puts a value equal to a lower bound into that interval;
        # B never exceeds 20, so 20 falls in the last interval [18, 20].
        return int(np.searchsorted(self.LOWER_BOUNDS, obs["buffer"], side="right") - 1)


# --------------------------------------------------------------------------
# Tabular Q-learning
# --------------------------------------------------------------------------
BUF_EDGES = np.array([4.0, 8.0, 12.0, 16.0])     # -> [0,4) [4,8) [8,12) [12,16) [16,20]
TPUT_EDGES = np.array([1.0, 2.0, 3.0, 4.0])      # -> [0,1) [1,2) [2,3) [3,4) [4,inf)
N_BUF, N_TPUT, N_PREV, N_ACT = 5, 5, len(BITRATES), len(BITRATES)
TPUT_INIT = 1.0


def discretize(obs):
    b = int(np.searchsorted(BUF_EDGES, obs["buffer"], side="right"))
    est = estimate_throughput(obs["tput_history"], TPUT_INIT)
    c = int(np.searchsorted(TPUT_EDGES, est, side="right"))
    p = bitrate_index(obs["prev_bitrate"])
    return (b, c, p)


class QLearningAgent:
    name = "RL (Q-learning)"

    def __init__(self, alpha=0.1, gamma=0.95, eps0=1.0, eps_min=0.05,
                 decay=0.995, seed=0):
        self.alpha, self.gamma = alpha, gamma
        self.eps0, self.eps_min, self.decay = eps0, eps_min, decay
        self.Q = np.zeros((N_BUF, N_TPUT, N_PREV, N_ACT))
        self.visits = np.zeros_like(self.Q, dtype=int)
        # Separate streams: agents built with the same seed see the same
        # scenario/trace sequence even when their actions differ (Problem 5).
        explore_ss, trace_ss = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(explore_ss)
        self.trace_rng = np.random.default_rng(trace_ss)

    # -- acting ------------------------------------------------------------
    def greedy_action(self, s):
        """Deterministic argmax: ties (incl. unvisited states) -> lowest bitrate."""
        return int(np.argmax(self.Q[s]))

    def explore_action(self, s, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(N_ACT))
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())      # random tie-breaking in training
        return int(self.rng.choice(best))

    def select(self, obs):
        """Evaluation interface: pure greedy, no exploration, no learning."""
        return self.greedy_action(discretize(obs))

    # -- learning ----------------------------------------------------------
    def update(self, s, a, r, s_next, done):
        future = 0.0 if done else self.gamma * float(np.max(self.Q[s_next]))
        idx = s + (a,)
        self.Q[idx] += self.alpha * (r + future - self.Q[idx])
        self.visits[idx] += 1

    def train(self, n_episodes=2000, mu=MU, lam=LAM, scenarios=("A", "B", "C")):
        """Train on scenarios chosen uniformly per episode (fresh C traces)."""
        eps = self.eps0
        history = {"qoe": [], "scenario": [], "eps": []}
        for _ in range(n_episodes):
            scen = scenarios[self.trace_rng.integers(len(scenarios))]
            env = ABREnv(make_trace(scen, self.trace_rng), mu, lam)
            obs = env.reset()
            s = discretize(obs)
            done, total = False, 0.0
            while not done:
                a = self.explore_action(s, eps)
                obs, r, done, _ = env.step(a)
                s_next = discretize(obs)
                self.update(s, a, r, s_next, done)
                s, total = s_next, total + r
            history["qoe"].append(total / env.t)
            history["scenario"].append(scen)
            history["eps"].append(eps)
            eps = max(self.eps_min, eps * self.decay)
        return {k: np.array(v) for k, v in history.items()}
