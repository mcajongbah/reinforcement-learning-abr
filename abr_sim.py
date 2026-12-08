import numpy as np

BITRATES = np.array([0.30, 0.75, 1.20, 1.85, 2.85, 4.30])
N_CHUNKS = 50
CHUNK_SEC = 4.0
BUF_MAX = 20.0
B_INIT = 4.0
B_PREV_INIT = 0.30
MU = 4.3
LAM = 1.0


# --------------------------------------------------------------------------
# Throughput traces (Mbps, one value per chunk index)
# --------------------------------------------------------------------------
def trace_A():
    """Stable: 3 Mbps for all chunks."""
    return np.full(N_CHUNKS, 3.0)


def trace_B():
    """Dynamic: 1 and 5 Mbps alternating every 5 chunks, starting at 1."""
    blocks = (np.arange(N_CHUNKS) // 5) % 2
    return np.where(blocks == 0, 1.0, 5.0)


def trace_C(rng):
    """Random: independent uniform samples on [0.5, 5]."""
    return rng.uniform(0.5, 5.0, N_CHUNKS)


def trace_D():
    """Sudden degradation: 4 for chunks 1-15, 0.5 for 16-30, 4 for 31-50."""
    tr = np.full(N_CHUNKS, 4.0)
    tr[15:30] = 0.5
    return tr


def trace_E(rng):
    """High bandwidth: independent uniform samples on [5, 10]."""
    return rng.uniform(5.0, 10.0, N_CHUNKS)


def make_trace(name, rng=None):
    """Trace for scenario name; C and E draw fresh samples from rng."""
    if name in ("C", "E"):
        return trace_C(rng) if name == "C" else trace_E(rng)
    return {"A": trace_A, "B": trace_B, "D": trace_D}[name]()


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
class ABREnv:
    """One 50-chunk streaming session over a fixed throughput trace."""

    def __init__(self, trace, mu=MU, lam=LAM):
        self.trace = np.asarray(trace, dtype=float)
        assert len(self.trace) == N_CHUNKS
        self.mu = mu
        self.lam = lam
        self.reset()

    def reset(self):
        self.t = 0                      # 0-based index of the next chunk
        self.buffer = B_INIT
        self.prev_bitrate = B_PREV_INIT
        self.tput_history = []
        self.log = {k: [] for k in (
            "bitrate", "throughput", "buffer_before", "buffer_after",
            "download_time", "rebuffer", "change", "reward")}
        return self.obs()

    def obs(self):
        return {
            "t": self.t,
            "buffer": self.buffer,
            "prev_bitrate": self.prev_bitrate,
            "tput_history": list(self.tput_history),
        }

    def step(self, action_idx):
        assert self.t < N_CHUNKS, "episode already finished"
        b = float(BITRATES[action_idx])
        C = float(self.trace[self.t])
        B = self.buffer

        D = CHUNK_SEC * b / C
        T = max(D - B, 0.0)
        B_next = min(BUF_MAX, max(B - D, 0.0) + CHUNK_SEC)
        change = abs(b - self.prev_bitrate)
        r = b - self.mu * T - self.lam * change

        for k, v in (("bitrate", b), ("throughput", CHUNK_SEC * b / D),
                     ("buffer_before", B), ("buffer_after", B_next),
                     ("download_time", D), ("rebuffer", T),
                     ("change", change), ("reward", r)):
            self.log[k].append(v)

        self.tput_history.append(CHUNK_SEC * b / D)   # observed throughput
        self.buffer = B_next
        self.prev_bitrate = b
        self.t += 1
        done = self.t == N_CHUNKS
        return self.obs(), r, done, {"rebuffer": T, "download_time": D}


# --------------------------------------------------------------------------
# Running policies and computing metrics
# --------------------------------------------------------------------------
def run_episode(policy, trace, mu=MU, lam=LAM):
    """Run a policy (object with .select(obs) -> action index) over a trace."""
    env = ABREnv(trace, mu, lam)
    obs = env.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    done = False
    while not done:
        a = policy.select(obs)
        obs, _, done, _ = env.step(a)
    return {k: np.array(v) for k, v in env.log.items()}


METRIC_NAMES = ["mean_bitrate", "total_rebuffer", "mean_abs_change", "mean_qoe"]
METRIC_LABELS = {
    "mean_bitrate": "Mean bitrate (Mbps)",
    "total_rebuffer": "Total rebuffer (s)",
    "mean_abs_change": "Mean |Δbitrate| (Mbps)",
    "mean_qoe": "Mean QoE",
}


def metrics(log, mu=MU, lam=LAM):
    """Four scalar metrics; QoE is always recomputed with the given mu/lam."""
    reward = log["bitrate"] - mu * log["rebuffer"] - lam * log["change"]
    return {
        "mean_bitrate": float(np.mean(log["bitrate"])),
        "total_rebuffer": float(np.sum(log["rebuffer"])),
        "mean_abs_change": float(np.mean(log["change"])),
        "mean_qoe": float(np.mean(reward)),
    }


def evaluate(policy, traces, mu=MU, lam=LAM):
    """Run a policy on several traces; return per-trace metrics and logs."""
    per_trace, logs = [], []
    for tr in traces:
        log = run_episode(policy, tr, mu, lam)
        logs.append(log)
        per_trace.append(metrics(log, mu, lam))
    summary = {}
    for m in METRIC_NAMES:
        vals = np.array([d[m] for d in per_trace])
        summary[m] = (float(vals.mean()), float(vals.std()))
    return summary, logs
