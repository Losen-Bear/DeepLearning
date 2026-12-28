"""G22 unified acceptance: cross attention, masks, heads and all local gradients."""
import numpy as np
import pytest
from course_support.gradcheck import check_gradients
from minidl.components.g22_cross_attention import ScaledCrossAttention, MultiHeadCrossAttentionOp, combine_cross_masks


def make_inputs(seed=22, heads=2):
    rng = np.random.default_rng(seed)
    values = [rng.normal(size=s)*.3 for s in [(1,2,3),(1,3,2),(3,4),(2,4),(2,4),(4,3)]]
    return (*values, np.array([[[False,True,False],[True,True,True]]]))


def test_single_head_uniform_hand_calculation_and_weights():
    q, k = np.zeros((1,2,2)), np.zeros((1,3,2))
    v = np.array([[[2.,4.],[6.,8.],[10.,12.]]])
    mask = np.array([[[False,False,False],[True,False,True]]])
    (y,), cache = ScaledCrossAttention().forward((q,k,v,mask),attrs={})
    np.testing.assert_allclose(y,[[[6,8],[6,8]]])
    np.testing.assert_allclose(cache['weights'],[[[1/3,1/3,1/3],[0,1,0]]])


def test_mask_composition_or_semantics_and_batch_isolation():
    padding = np.array([[False,True,False],[True,False,False]])
    attention = np.array([[False,False,True],[True,False,False]])
    mask = combine_cross_masks(2,2,3,padding,attention)
    np.testing.assert_array_equal(mask, [[[False,True,True],[True,True,False]],[[True,False,True],[True,False,False]]])
    np.testing.assert_array_equal(combine_cross_masks(2,2,3), np.zeros((2,2,3),dtype=bool))


def test_single_head_gradients_with_non_equal_lengths_and_value_width():
    rng = np.random.default_rng(122)
    values = tuple(rng.normal(size=s) for s in [(2,2,3),(2,4,3),(2,4,2)])
    mask = np.zeros((2,2,4),dtype=bool)
    mask[0,0,:], mask[1,1,1] = True, True
    check_gradients(ScaledCrossAttention(),(*values,mask),(rng.normal(size=(2,2,2)),))


def test_all_blocked_single_head_has_zero_output_and_all_gradients():
    q,k,v = np.ones((1,2,2)),np.ones((1,3,2)),np.ones((1,3,4))
    op = ScaledCrossAttention()
    (y,), cache = op.forward((q,k,v,np.ones((1,2,3),bool)),attrs={})
    np.testing.assert_array_equal(y,np.zeros((1,2,4)))
    for grad in op.backward(cache,(np.ones_like(y),))[:3]:
        assert np.all(np.isfinite(grad)) and np.all(grad == 0)


def test_large_scores_remain_finite_and_mask_has_no_leak():
    q,k = np.full((1,2,2),1e3), np.full((1,3,2),1e3)
    v = np.arange(6.,dtype=float).reshape(1,3,2)
    mask = np.zeros((1,2,3),bool)
    mask[:,:,1] = True
    op = ScaledCrossAttention()
    (y,), cache = op.forward((q,k,v,mask),attrs={})
    v[:,1] = 1e10
    (changed,), _ = op.forward((q,k,v,mask),attrs={})
    assert np.all(np.isfinite(y))
    np.testing.assert_allclose(y,changed)
    np.testing.assert_allclose(cache['weights'].sum(-1),1)


@pytest.mark.parametrize('heads', [1,2,4])
def test_multihead_all_six_differentiable_inputs(heads):
    values = make_inputs()
    op = MultiHeadCrossAttentionOp(heads)
    (y,), cache = op.forward(values,attrs={})
    assert y.shape == (1,2,3) and cache['weights'].shape == (1,heads,2,3)
    check_gradients(op,values,(np.random.default_rng(222).normal(size=y.shape),))


def test_one_head_identity_projections_equal_single_attention():
    rng = np.random.default_rng(322)
    q,context = rng.normal(size=(2,2,3)),rng.normal(size=(2,4,3))
    mask = np.zeros((2,2,4),bool)
    eye = np.eye(3)
    (actual,), _ = MultiHeadCrossAttentionOp(1).forward((q,context,eye,eye,eye,eye,mask),attrs={})
    (expected,), _ = ScaledCrossAttention().forward((q,context,context,mask),attrs={})
    np.testing.assert_allclose(actual,expected)


def test_multihead_masked_context_does_not_leak_and_caches_are_per_call():
    values = make_inputs()
    op = MultiHeadCrossAttentionOp(2)
    (y,), cache = op.forward(values,attrs={})
    modified = [np.array(v,copy=True) for v in values]
    modified[1][:,1] += 1e6
    (other,), _ = op.forward(tuple(modified),attrs={})
    np.testing.assert_allclose(y,other)
    grads = op.backward(cache,(np.ones_like(y),))
    np.testing.assert_array_equal(grads[1][:,1],0)
    np.testing.assert_array_equal(y[:,1],0)


@pytest.mark.parametrize('heads', [0,-1,1.5,True])
def test_invalid_heads(heads):
    with pytest.raises(ValueError):
        MultiHeadCrossAttentionOp(heads)


@pytest.mark.parametrize('index,shape', [(2,(4,4)),(3,(3,4)),(4,(2,3)),(5,(3,3)),(6,(1,3,2))])
def test_invalid_projection_and_mask_shapes(index,shape):
    values = list(make_inputs())
    values[index] = np.zeros(shape,dtype=bool if index == 6 else float)
    with pytest.raises(ValueError):
        MultiHeadCrossAttentionOp(2).forward(tuple(values),attrs={})


def test_head_divisibility_and_invalid_seed():
    with pytest.raises(ValueError):
        MultiHeadCrossAttentionOp(3).forward(make_inputs(),attrs={})
    op = MultiHeadCrossAttentionOp(2)
    (_,), cache = op.forward(make_inputs(),attrs={})
    with pytest.raises(ValueError):
        op.backward(cache,(np.zeros((1,3,3)),))


@pytest.mark.parametrize('kwargs', [dict(key_padding_mask=np.zeros((1,3))),dict(key_padding_mask=np.zeros((2,3),bool)),dict(attention_mask=np.zeros((3,2),bool))])
def test_invalid_mask_composition(kwargs):
    with pytest.raises(ValueError):
        combine_cross_masks(1,2,3,**kwargs)
