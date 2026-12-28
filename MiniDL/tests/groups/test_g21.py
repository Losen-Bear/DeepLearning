"""G21 unified acceptance: core behavior, extensions, gradients and edge cases."""
import numpy as np
import pytest
from course_support.gradcheck import check_gradients
from minidl.components.g21_upsampling import NearestUpsample2d, BilinearUpsample2d, ConvTranspose2dOp


def test_nearest_known_values_and_overlap_gradient():
    op = NearestUpsample2d((2, 3))
    x = np.array([[[[1., 2.], [3., 4.]]]])
    (y,), cache = op.forward((x,), attrs={})
    np.testing.assert_array_equal(y[0, 0], [[1,1,1,2,2,2],[1,1,1,2,2,2],[3,3,3,4,4,4],[3,3,3,4,4,4]])
    np.testing.assert_array_equal(op.backward(cache, (np.ones_like(y),))[0], np.full_like(x, 6))


def test_bilinear_half_pixel_known_values():
    (y,), _ = BilinearUpsample2d(2).forward((np.array([[[[1.,2.],[3.,4.]]]]),), attrs={})
    np.testing.assert_allclose(y[0,0], [[1,1.25,1.75,2],[1.5,1.75,2.25,2.5],[2.5,2.75,3.25,3.5],[3,3.25,3.75,4]])


@pytest.mark.parametrize('cls', [NearestUpsample2d, BilinearUpsample2d])
def test_scale_one_is_identity_with_independent_cache(cls):
    rng = np.random.default_rng(21)
    x, second = rng.normal(size=(2,3,2,4)), rng.normal(size=(1,1,1,1))
    op = cls(1)
    (y,), cache = op.forward((x,), attrs={})
    op.forward((second,), attrs={})
    np.testing.assert_allclose(y, x)
    np.testing.assert_array_equal(op.backward(cache, (np.ones_like(y),))[0], np.ones_like(x))


@pytest.mark.parametrize('cls', [NearestUpsample2d, BilinearUpsample2d])
@pytest.mark.parametrize('shape,scale', [((2,2,2,3),(2,3)), ((1,1,1,3),(3,2))])
def test_upsample_full_input_gradients(cls, shape, scale):
    rng = np.random.default_rng(121)
    op, x = cls(scale), rng.normal(size=shape)
    (y,), _ = op.forward((x,), attrs={})
    check_gradients(op, (x,), (rng.normal(size=y.shape),))


@pytest.mark.parametrize('cls', [NearestUpsample2d, BilinearUpsample2d])
@pytest.mark.parametrize('value', [0, -1, 1.5, (2,0), (2,), True])
def test_invalid_scale(cls, value):
    with pytest.raises(ValueError):
        cls(value)


@pytest.mark.parametrize('cls', [NearestUpsample2d, BilinearUpsample2d])
def test_invalid_image_and_backward_shape(cls):
    op = cls(2)
    with pytest.raises(ValueError):
        op.forward((np.zeros((2,3)),), attrs={})
    (_,), cache = op.forward((np.ones((1,1,2,2)),), attrs={})
    with pytest.raises(ValueError):
        op.backward(cache, (np.ones((1,1,2,2)),))


def test_transpose_kernel_orientation_and_overlap():
    x = np.array([[[[1.,2.],[3.,4.]]]])
    w = np.array([[[[1.,2.],[3.,4.]]]])
    (y,), cache = ConvTranspose2dOp().forward((x,w,np.zeros(1)), attrs={})
    np.testing.assert_allclose(y[0,0], [[1,4,4],[6,20,16],[9,24,16]])
    dx, dw, db = ConvTranspose2dOp().backward(cache, (np.ones_like(y),))
    np.testing.assert_allclose(dx, np.full_like(x,10))
    np.testing.assert_allclose(dw, np.full_like(w,10))
    np.testing.assert_allclose(db,[9])


@pytest.mark.parametrize('kwargs', [dict(), dict(stride=2,padding=1,output_padding=1), dict(stride=(2,3),padding=(0,1),output_padding=(1,2))])
def test_transpose_all_gradients_and_non_square_kernel(kwargs):
    rng = np.random.default_rng(221)
    values = tuple(rng.normal(size=s) for s in [(2,2,2,2),(2,3,2,3),(3,)])
    op = ConvTranspose2dOp(**kwargs)
    (y,), _ = op.forward(values,attrs={})
    check_gradients(op,values,(rng.normal(size=y.shape),))


def test_output_padding_extends_bottom_and_right_without_mixing_samples():
    x = np.array([[[[1.]]],[[[3.]]]])
    (y,), _ = ConvTranspose2dOp(stride=2,output_padding=1).forward((x,np.ones((1,2,1,1)),np.array([0.5,1.5])),attrs={})
    assert y.shape == (2,2,2,2)
    np.testing.assert_allclose(y[:,0], [[[1.5,.5],[.5,.5]],[[3.5,.5],[.5,.5]]])
    np.testing.assert_allclose(y[:,1], y[:,0]+1)


@pytest.mark.parametrize('kwargs', [dict(stride=0),dict(padding=-1),dict(output_padding=1),dict(stride=2,output_padding=2)])
def test_transpose_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ConvTranspose2dOp(**kwargs)


def test_transpose_rejects_channels_bias_output_and_seed_mismatch():
    x, w, b = np.ones((1,1,2,2)), np.ones((1,2,2,2)), np.zeros(2)
    for values in [(x,w,np.zeros(1)),(x,np.ones((2,2,2,2)),b)]:
        with pytest.raises(ValueError):
            ConvTranspose2dOp().forward(values,attrs={})
    with pytest.raises(ValueError):
        ConvTranspose2dOp(padding=4).forward((x,w,b),attrs={})
    (_,), cache = ConvTranspose2dOp().forward((x,w,b),attrs={})
    with pytest.raises(ValueError):
        ConvTranspose2dOp().backward(cache,(np.ones((1,2,1,1)),))
