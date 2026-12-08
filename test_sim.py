"""Sanity checks against hand-computed values. Run: python3 test_sim.py"""

import numpy as np

from abr_sim import (ABREnv, BITRATES, N_CHUNKS, metrics, run_episode,
                     trace_A, trace_B, trace_C, trace_D, trace_E)
from policies import (BufferBasedPolicy, FixedPolicy, QLearningAgent,
                      RateBasedPolicy, discretize)


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


def test_traces():
    B = trace_B()
    assert list(B[:5]) == [1] * 5 and list(B[5:10]) == [5] * 5 and B[10] == 1 and B[-1] == 5
    D = trace_D()
    assert (D[:15] == 4).all() and (D[15:30] == 0.5).all() and (D[30:] == 4).all()
    rng = np.random.default_rng(0)
    C, E = trace_C(rng), trace_E(rng)
    assert C.min() >= 0.5 and C.max() <= 5 and E.min() >= 5 and E.max() <= 10
    assert len(C) == len(E) == N_CHUNKS


def test_fixed_285_on_A():
    log = run_episode(FixedPolicy(2.85), trace_A())
    assert close(log["download_time"][0], 3.8)
    assert np.allclose(log["buffer_before"][:4], [4.0, 4.2, 4.4, 4.6])
    assert log["rebuffer"].sum() == 0
    assert np.allclose(log["throughput"], 3.0)          # observed = 4b/D = C
    m = metrics(log)
    assert close(m["mean_abs_change"], 2.55 / 50)
    assert close(m["mean_qoe"], 2.85 - 2.55 / 50)


def test_fixed_075_on_A():
    log = run_episode(FixedPolicy(0.75), trace_A())
    m = metrics(log)
    assert close(m["mean_qoe"], 0.75 - 0.45 / 50)
    assert log["buffer_after"].max() == 20.0
    assert np.allclose(log["buffer_after"][:3], [7, 10, 13])


def test_fixed_285_on_B_first_chunk():
    log = run_episode(FixedPolicy(2.85), trace_B())
    assert close(log["download_time"][0], 11.4)
    assert close(log["rebuffer"][0], 7.4)
    assert close(log["buffer_after"][0], 4.0)
    assert close(log["reward"][0], 2.85 - 4.3 * 7.4 - 2.55)


def test_buffer_based_edges():
    p = BufferBasedPolicy()
    cases = {0.0: 0.3, 3.99: 0.3, 4.0: 0.75, 7.99: 0.75, 8.0: 1.2, 12.0: 1.85,
             16.0: 2.85, 17.99: 2.85, 18.0: 4.3, 20.0: 4.3}
    for buf, expected in cases.items():
        got = BITRATES[p.select({"buffer": buf})]
        assert close(got, expected), (buf, got, expected)


def test_rate_based():
    p = RateBasedPolicy()
    sel = lambda h: BITRATES[p.select({"tput_history": h})]
    assert sel([]) == 0.30                     # first chunk
    assert sel([1.0]) == 0.75                  # 0.85 -> 0.75
    assert sel([3, 3, 3]) == 1.85              # 2.55 -> 1.85
    assert sel([9, 9, 1, 1, 1]) == 0.75        # only last 3 used
    assert sel([0.3]) == 0.30                  # nothing fits -> 0.30
    assert sel([5, 5, 5]) == 2.85              # 4.25 < 4.3
    log = run_episode(p, trace_B())
    assert close(log["bitrate"][0], 0.30) and close(log["bitrate"][1], 0.75)


def test_discretize():
    obs = {"buffer": 4.0, "tput_history": [], "prev_bitrate": 0.30}
    assert discretize(obs) == (1, 1, 0)        # estimate initialised to 1 Mbps
    obs = {"buffer": 20.0, "tput_history": [9, 9, 9], "prev_bitrate": 4.30}
    assert discretize(obs) == (4, 4, 5)
    obs = {"buffer": 3.9, "tput_history": [0.5], "prev_bitrate": 1.85}
    assert discretize(obs) == (0, 0, 3)


def test_q_update_terminal():
    ag = QLearningAgent()
    s, s2 = (1, 1, 0), (2, 2, 1)
    ag.Q[s2] = 100.0
    ag.update(s, 3, 1.0, s2, done=True)        # future term ignored
    assert close(ag.Q[s + (3,)], 0.1)
    ag.update(s, 3, 1.0, s2, done=False)
    assert close(ag.Q[s + (3,)], 0.1 + 0.1 * (1.0 + 0.95 * 100.0 - 0.1))


def test_env_rejects_extra_steps():
    env = ABREnv(trace_A())
    for _ in range(N_CHUNKS):
        _, _, done, _ = env.step(0)
    assert done
    try:
        env.step(0)
    except AssertionError:
        return
    raise AssertionError("step after done should fail")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
