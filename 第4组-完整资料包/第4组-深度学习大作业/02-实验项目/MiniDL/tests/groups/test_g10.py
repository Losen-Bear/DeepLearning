import numpy as np
import pytest

from minidl.components.g10_cnn.lenet import build_lenet, train_demo


class RecordingLayers:
    def __init__(self):
        self.events = []
        self.regularized = False

    def conv2d(self, in_channels, out_channels):
        def layer(x):
            n, c, h, w = x.shape
            assert c == in_channels
            self.events.append(("conv", h, w))
            return np.zeros((n, out_channels, h - 2, w - 2))

        return layer

    def pool2d(self):
        def layer(x):
            n, c, h, w = x.shape
            self.events.append(("pool", h, w))
            return np.zeros((n, c, h // 2, w // 2))

        return layer

    def relu(self, x):
        self.events.append(("relu",))
        return x

    def flatten(self, x):
        self.events.append(("flatten", *x.shape[1:]))
        return x.reshape(x.shape[0], -1)

    def linear(self, in_features, out_features):
        def layer(x):
            assert x.shape[1] == in_features
            self.events.append(("linear",))
            return np.zeros((len(x), out_features))

        return layer


@pytest.mark.parametrize(("h", "w", "classes"), [(16, 16, 3), (20, 24, 5), (17, 19, 2)])
def test_cnn_layer_order_and_classification_head(h, w, classes):
    api = RecordingLayers()
    model = build_lenet(api, (2, h, w), classes)
    result = model(np.zeros((3, 2, h, w)))
    assert result.shape == (3, classes)
    assert [event[0] for event in api.events] == [
        "conv",
        "relu",
        "pool",
        "conv",
        "relu",
        "pool",
        "flatten",
        "linear",
    ]
    assert api.events[2] == ("pool", h - 2, w - 2)
    assert api.events[3] == ("conv", (h - 2) // 2, (w - 2) // 2)
    assert api.events[5] == ("pool", (h - 2) // 2 - 2, (w - 2) // 2 - 2)
    assert api.events[6][-2:] == (((h - 2) // 2 - 2) // 2, ((w - 2) // 2 - 2) // 2)


def test_training_demo_uses_injected_training_loop_and_batches():
    batches = [(np.zeros((1, 1, 16, 16)), np.array([1]))]
    api = RecordingLayers()
    api.in_shape, api.nclass = (1, 16, 16), 2

    def train(model, source):
        assert source is batches
        assert model(source[0][0]).shape == (1, 2)
        return {"steps": 1}

    api.train = train
    assert train_demo(api, batches) == {"steps": 1}

# ---- 扩展要求与边界验证（与基础用例统一执行） ----

import numpy as np
import pytest
from minidl.components.g10_cnn.builder import build_configurable_cnn
from test_g10 import RecordingLayers


def test_config_builder_produces_shape_and_parameter_report():
    config = [
        {"type": "conv", "out_channels": 4},
        {"type": "relu"},
        {"type": "pool"},
        {"type": "flatten"},
        {"type": "linear", "out_features": 3},
    ]
    model, summary = build_configurable_cnn(RecordingLayers(), (1, 8, 8), config)
    assert model(np.ones((2, 1, 8, 8))).shape == (2, 3)
    assert [tuple(row["output_shape"]) for row in summary] == [
        (4, 6, 6),
        (4, 6, 6),
        (4, 3, 3),
        (36,),
        (3,),
    ]
    assert [row["parameters"] for row in summary] == [40, 0, 0, 0, 111]


def test_builder_rejects_linear_before_flatten():
    with pytest.raises(ValueError):
        build_configurable_cnn(
            RecordingLayers(), (1, 8, 8), [{"type": "linear", "out_features": 3}]
        )
