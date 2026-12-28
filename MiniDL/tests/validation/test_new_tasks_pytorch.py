"""Optional independent PyTorch forward/backward comparisons for G21/G22."""
import numpy as np
import pytest
torch = pytest.importorskip('torch')
import torch.nn.functional as TF
from minidl.components.g21_upsampling import NearestUpsample2d, BilinearUpsample2d, ConvTranspose2dOp
from minidl.components.g22_cross_attention import MultiHeadCrossAttentionOp


def compare(op,values,reference):
    (out,),cache = op.forward(values,attrs={})
    tensors = [torch.tensor(v,requires_grad=v.dtype.kind=='f') for v in values]
    expected = reference(*tensors)
    seed = np.random.default_rng(921).normal(size=out.shape)
    (expected*torch.tensor(seed)).sum().backward()
    np.testing.assert_allclose(out,expected.detach().numpy(),atol=1e-10,rtol=1e-9)
    for grad,tensor in zip(op.backward(cache,(seed,)),tensors):
        if tensor.requires_grad:
            np.testing.assert_allclose(grad,tensor.grad.numpy(),atol=1e-9,rtol=1e-8)


@pytest.mark.parametrize('kind',['nearest','bilinear'])
def test_interpolation_against_torch(kind):
    x = np.random.default_rng(821).normal(size=(2,2,2,3))
    op = NearestUpsample2d((2,3)) if kind=='nearest' else BilinearUpsample2d((2,3))
    compare(op,(x,),lambda a:TF.interpolate(a,scale_factor=(2,3),mode=kind,**({'align_corners':False} if kind=='bilinear' else {})))


@pytest.mark.parametrize('kwargs',[dict(stride=1),dict(stride=2,padding=1,output_padding=1),dict(stride=(2,3),padding=(0,1),output_padding=(1,2))])
def test_transpose_convolution_against_torch(kwargs):
    rng = np.random.default_rng(921)
    values = tuple(rng.normal(size=s) for s in [(2,2,2,3),(2,3,2,3),(3,)])
    compare(ConvTranspose2dOp(**kwargs),values,lambda x,w,b:TF.conv_transpose2d(x,w,b,**kwargs))


def test_projected_cross_attention_against_torch_sdpa():
    rng = np.random.default_rng(922)
    values = tuple(rng.normal(size=s) for s in [(2,2,3),(2,3,2),(3,4),(2,4),(2,4),(4,3)])
    mask = np.zeros((2,2,3),bool)
    mask[0,0,:],mask[1,1,1] = True,True
    def reference(q,c,wq,wk,wv,wo,m):
        def split(v):
            return v.reshape(2,-1,2,2).transpose(1,2)
        a = TF.scaled_dot_product_attention(split(q@wq),split(c@wk),split(c@wv),attn_mask=~m[:,None])
        return a.transpose(1,2).reshape(2,2,4)@wo
    compare(MultiHeadCrossAttentionOp(2),(*values,mask),reference)
