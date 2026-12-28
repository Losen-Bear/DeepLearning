from types import SimpleNamespace

import numpy as np
import pytest

from minidl.components.g20_checkpoint.checkpoint import (
    load_weights,
    save_weights,
    state_dict,
)


class ToyModel:
    def __init__(self, data=(2.0, 3.0), running=(4.0,), include_buffer=True):
        self.p = SimpleNamespace(data=np.array(data, dtype=float))
        self.running = np.array(running)
        self.include_buffer = include_buffer

    def named_parameters(self):
        yield "layer.weight", self.p
        yield "alias.weight", self.p

    def named_buffers(self):
        if self.include_buffer:
            yield "layer.running", self.running

    def predict(self, x):
        return np.asarray(x) @ self.p.data + self.running[0]


def test_state_dict_deduplicates_shared_objects_and_takes_a_copy():
    model = ToyModel()
    states = state_dict(model)
    assert len(states) == 2
    assert sorted(tuple(x.tolist()) for x in states.values()) == [(2.0, 3.0), (4.0,)]
    model.p.data[:] = 9
    model.running[:] = 10
    assert sorted(tuple(x.tolist()) for x in states.values()) == [(2.0, 3.0), (4.0,)]


def test_round_trip_preserves_weights_buffers_and_predictions(tmp_path):
    src, dst = ToyModel(), ToyModel((-1.0, -2.0), (0.0,))
    expected = src.predict([[3.0, -2.0], [0.0, 1.0]])
    path = tmp_path / "weights.npz"
    save_weights(src, path)
    assert path.is_file()
    before_identity = dst.p.data
    load_weights(dst, path, strict=True)
    assert dst.p.data is before_identity
    np.testing.assert_allclose(dst.p.data, src.p.data)
    np.testing.assert_allclose(dst.running, src.running)
    np.testing.assert_allclose(dst.predict([[3.0, -2.0], [0.0, 1.0]]), expected)


@pytest.mark.parametrize(
    "bad_model",
    [
        ToyModel(data=(1.0,)),
        ToyModel(include_buffer=False),
        ToyModel(running=(1.0, 2.0)),
    ],
    ids=["weight-shape", "missing-buffer", "buffer-shape"],
)
def test_strict_load_preserves_model_when_any_entry_is_invalid(bad_model, tmp_path):
    path = tmp_path / "invalid.npz"
    save_weights(bad_model, path)
    dst = ToyModel((11.0, 12.0), (13.0,))
    with pytest.raises((ValueError, KeyError, TypeError)):
        load_weights(dst, path, strict=True)
    np.testing.assert_array_equal(dst.p.data, [11, 12])
    np.testing.assert_array_equal(dst.running, [13])

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
import pytest
from minidl.components.g20_checkpoint.atomic import (
    atomic_save_arrays,
    read_arrays,
    inspect_checkpoint,
)


def test_checkpoint_version_metadata_and_independent_round_trip(tmp_path):
    path = tmp_path / "model.npz"
    source = {
        "weight": np.arange(6.0).reshape(2, 3),
        "counter": np.array(4, dtype=np.int64),
    }
    atomic_save_arrays(path, source)
    loaded = read_arrays(path)
    np.testing.assert_array_equal(loaded["weight"], source["weight"])
    loaded["weight"][:] = 9
    np.testing.assert_array_equal(read_arrays(path)["weight"], source["weight"])
    meta = inspect_checkpoint(path)
    assert meta["version"] == 1
    assert meta["arrays"]["weight"]["shape"] == [2, 3]
    assert meta["arrays"]["counter"]["dtype"] == "int64"


def test_failed_write_does_not_replace_existing_file_or_leave_temporary_files(tmp_path):
    path = tmp_path / "model.npz"
    atomic_save_arrays(path, {"x": np.array([1.0])})
    before = path.read_bytes()
    with pytest.raises((ValueError, TypeError)):
        atomic_save_arrays(path, {"bad": np.array([object()], dtype=object)})
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.npz"]
