"""The new student components must participate in real graph training."""
import numpy as np
import pytest
from minidl import Tensor
from minidl import functional as F
from minidl.nn import Upsample2d, ConvTranspose2d, MultiHeadCrossAttention
from minidl.optim import SGD


@pytest.mark.parametrize('mode',['nearest','bilinear'])
def test_upsampling_module_joins_autograd(mode):
    x = Tensor(np.arange(4.,dtype=float).reshape(1,1,2,2),requires_grad=True)
    model = Upsample2d(2,mode)
    y = model(x)
    y.sum().backward()
    assert y.shape == (1,1,4,4)
    np.testing.assert_allclose(x.grad,np.full((1,1,2,2),4.))


def test_transpose_convolution_parameters_train_against_real_target():
    x = np.array([[[[1.,2.],[3.,4.]]]])/4
    model = ConvTranspose2d(1,1,2,stride=2)
    target = np.repeat(np.repeat(x,2,2),2,3)
    optimizer = SGD(model.parameters(),lr=.2)
    initial = F.mse(model(x),target).item()
    for _ in range(40):
        optimizer.zero_grad()
        F.mse(model(x),target).backward()
        optimizer.step()
    assert F.mse(model(x),target).item() < initial*.2
    assert all(p.grad is not None for p in model.parameters())


def test_cross_attention_trains_parameters_and_both_inputs_receive_gradients():
    rng = np.random.default_rng(722)
    query = Tensor(rng.normal(size=(2,2,3)),requires_grad=True)
    context = Tensor(rng.normal(size=(2,4,2)),requires_grad=True)
    layer = MultiHeadCrossAttention(3,2,4,2,out_width=2,seed=22)
    target = rng.normal(size=(2,2,2))
    optimizer = SGD(layer.parameters(),lr=.03)
    initial = F.mse(layer(query,context),target).item()
    for _ in range(30):
        optimizer.zero_grad()
        query.zero_grad()
        context.zero_grad()
        F.mse(layer(query,context),target).backward()
        optimizer.step()
    assert F.mse(layer(query,context),target).item() < initial*.85
    assert query.grad.shape == query.shape and context.grad.shape == context.shape
    assert len(list(layer.parameters())) == 4
    assert all(p.grad is not None and np.all(np.isfinite(p.grad)) for p in layer.parameters())
