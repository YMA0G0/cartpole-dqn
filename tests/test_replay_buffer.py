"""Phase 2 tests: replay buffer behavior."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cartpole_dqn.replay_buffer import ReplayBuffer


def _push_n(buf: ReplayBuffer, n: int, *, start: int = 0, terminated_every: int | None = None) -> None:
    for i in range(start, start + n):
        s = np.array([i, i + 0.1, i + 0.2, i + 0.3], dtype=np.float32)
        ns = s + 1.0
        term = terminated_every is not None and (i % terminated_every == 0)
        trunc = (not term) and (i % 5 == 0)
        buf.push(s, action=i % 2, reward=float(i), next_state=ns, terminated=term, truncated=trunc)


def test_replay_buffer_init_and_len() -> None:
    buf = ReplayBuffer(capacity=10)
    assert len(buf) == 0
    assert buf.capacity == 10


def test_replay_buffer_invalid_capacity() -> None:
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0)
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=-1)


def test_push_and_len() -> None:
    buf = ReplayBuffer(capacity=5)
    _push_n(buf, 3)
    assert len(buf) == 3
    _push_n(buf, 2, start=3)
    assert len(buf) == 5


def test_circular_wraparound_overwrites_oldest() -> None:
    buf = ReplayBuffer(capacity=3, seed=0)
    # Push 4 items; oldest (i=0) should be overwritten.
    _push_n(buf, 4, start=0)
    assert len(buf) == 3
    # Sample all 3 (deterministic by sampling full buffer repeatedly not possible without replace=False;
    # instead inspect internal storage directly for this white-box capacity test).
    assert buf._states is not None
    stored_first_components = sorted(float(buf._states[i][0]) for i in range(buf.capacity))
    # should contain 1,2,3 (0 overwritten by 3)
    assert stored_first_components == [1.0, 2.0, 3.0]


def test_sample_shapes_and_dtypes_cpu() -> None:
    buf = ReplayBuffer(capacity=100, seed=42)
    _push_n(buf, 50)
    batch = buf.sample(16, device="cpu")
    assert batch.states.shape == (16, 4)
    assert batch.actions.shape == (16,)
    assert batch.rewards.shape == (16,)
    assert batch.next_states.shape == (16, 4)
    assert batch.terminated.shape == (16,)
    assert batch.truncated.shape == (16,)
    assert batch.states.dtype == torch.float32
    assert batch.actions.dtype == torch.int64
    assert batch.rewards.dtype == torch.float32
    assert batch.next_states.dtype == torch.float32
    assert batch.terminated.dtype == torch.bool
    assert batch.truncated.dtype == torch.bool


def test_sample_values_match_pushed_transition() -> None:
    buf = ReplayBuffer(capacity=10, seed=0)
    s = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    ns = np.array([1.1, 2.1, 3.1, 4.1], dtype=np.float32)
    buf.push(s, action=1, reward=0.5, next_state=ns, terminated=True, truncated=False)
    batch = buf.sample(1)
    assert torch.allclose(batch.states[0], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.allclose(batch.next_states[0], torch.tensor([1.1, 2.1, 3.1, 4.1]))
    assert batch.actions.item() == 1
    assert torch.isclose(batch.rewards[0], torch.tensor(0.5))
    assert batch.terminated.item() is True
    assert batch.truncated.item() is False


def test_terminated_truncated_stored_separately() -> None:
    buf = ReplayBuffer(capacity=10, seed=0)
    s = np.zeros(4, dtype=np.float32)
    ns = np.ones(4, dtype=np.float32)
    # both false
    buf.push(s, 0, 1.0, ns, terminated=False, truncated=False)
    # terminated only
    buf.push(s, 1, 1.0, ns, terminated=True, truncated=False)
    # truncated only
    buf.push(s, 0, 1.0, ns, terminated=False, truncated=True)
    # (pathological but stored distinctly)
    buf.push(s, 1, 1.0, ns, terminated=True, truncated=True)

    assert buf._terminated[:4].tolist() == [False, True, False, True]
    assert buf._truncated[:4].tolist() == [False, False, True, True]


def test_sample_without_replacement() -> None:
    buf = ReplayBuffer(capacity=100, seed=123)
    _push_n(buf, 20)
    batch = buf.sample(10)
    # states first component encodes the original index i; should be unique
    first = batch.states[:, 0].tolist()
    assert len(first) == len(set(first))


def test_sample_more_than_size_raises() -> None:
    buf = ReplayBuffer(capacity=10, seed=0)
    _push_n(buf, 3)
    with pytest.raises(ValueError):
        buf.sample(4)


def test_sample_zero_raises() -> None:
    buf = ReplayBuffer(capacity=10, seed=0)
    _push_n(buf, 5)
    with pytest.raises(ValueError):
        buf.sample(0)


def test_state_shape_mismatch_raises() -> None:
    buf = ReplayBuffer(capacity=10)
    buf.push(np.zeros(4, dtype=np.float32), 0, 0.0, np.zeros(4, dtype=np.float32), False, False)
    with pytest.raises(ValueError):
        buf.push(np.zeros(3, dtype=np.float32), 0, 0.0, np.zeros(4, dtype=np.float32), False, False)


def test_wraparound_sampling_contains_recent_items() -> None:
    buf = ReplayBuffer(capacity=5, seed=0)
    _push_n(buf, 8)  # pushes 0..7, buffer should contain 3..7
    # exhaustive sampling over many draws should only see 3..7
    seen = set()
    for _ in range(50):
        batch = buf.sample(5)
        seen.update(int(x) for x in batch.states[:, 0].tolist())
    assert seen == {3, 4, 5, 6, 7}
