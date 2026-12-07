from pathlib import Path
from types import SimpleNamespace

import numpy as np


def append(store, start, length):
    numbers = np.arange(start, start + length)
    store.reserve(numbers.astype(np.float32)[:, None], numbers.astype(np.int32)[:, None],
                  np.ones((length, 2), dtype=np.uint8))
    store.record(numbers, -numbers.astype(np.float32), numbers.astype(np.float32))


def test_growth_preserves_all_columns(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools" / "high_pressure"))
    from v3_rollout_storage import RolloutStorage

    store = RolloutStorage(2)
    append(store, 0, 2)
    append(store, 2, 3)
    batch = store.batch()
    numbers = np.arange(5)
    for name in ("features", "cards"):
        np.testing.assert_array_equal(batch[name][:, 0], numbers)
    for name in ("actions", "old_value"):
        np.testing.assert_array_equal(batch[name], numbers)
    np.testing.assert_array_equal(batch["old_logp"], -numbers)
    np.testing.assert_array_equal(batch["mask"], np.ones((5, 2), dtype=np.uint8))
    assert all(col.flags.c_contiguous for col in batch.values())


def test_outstanding_batch_survives_retry_and_only_released_storage_is_reused(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools" / "high_pressure"))
    from v3_rollout_storage import install_storage

    ctx = SimpleNamespace(games=1)
    acquire = install_storage(ctx)
    first = acquire()
    append(first, 0, 3)
    held = first.batch()
    second = acquire()
    append(second, 10, 3)
    current = second.batch()
    ctx.release_rollout(held)
    np.testing.assert_array_equal(held["features"][:, 0], [0, 1, 2])
    assert not np.shares_memory(held["features"], current["features"])
    assert second.leased
    ctx.release_rollout(current)
    assert acquire() is second
    append(second, 20, 3)
    np.testing.assert_array_equal(second.batch()["actions"], [20, 21, 22])

