"""Diagnostic exercises for the 04 group. No collection data, training or file writes."""
from train import SymbolNet, F, Tensor, NAMES, np


def check():
    # Projection cannot distinguish opposite diagonals.
    x = Tensor(np.array([[[[1., 0.], [0., 1.]]],
                         [[[0., 1.], [1., 0.]]]]), requires_grad=True)
    rows = x.mean(axis=3).reshape(2, 2)
    cols = x.mean(axis=2).reshape(2, 2)
    both = F.concat((rows, cols), axis=1)
    np.testing.assert_allclose(both.data, np.full((2, 4), .5))
    print("两种对角线的行、列均值", both.data)
    # d/d x[i,j] of (1*r0+2*r1+3*c0+4*c1) = (w_row[i]+w_col[j])/2.
    w = Tensor(np.array([[1., 2., 3., 4.]]))
    loss = (both * w).sum()
    loss.backward()
    expected = np.array([[2., 2.5], [2.5, 3.]])
    np.testing.assert_allclose(x.grad, np.tile(expected, (2, 1, 1, 1)))
    print("手算梯度和 MiniDL 一致", x.grad[0, 0])
    # For common CNN heads, absent projections must not contribute a gradient.
    samples = np.random.default_rng(2026).uniform(size=(4,1,24,24))
    targets = np.array([0,2,3,6], dtype=np.int64)
    outputs = {}
    for code in NAMES:
        net = SymbolNet(code, 42)
        logits = net(samples)
        outputs[code] = logits.data.copy()
        assert logits.shape == (4, 8)
        F.cross_entropy(logits, targets).backward()
        params = list(net.parameters())
        assert all(p.grad is not None and np.isfinite(p.grad).all() for p in params)
        if code == 'E1':
            continue
        head = next(p for p in params if p.data.size==304*64)
        g = head.grad if head.grad.shape[0] == 304 else head.grad.T
        slots = (bool(np.any(g[256:280])), bool(np.any(g[280:304])))
        assert slots == (code in ('E3','E5','E6'), code in ('E4','E5','E6'))
        print(code, "投影权重有梯度（行、列）", slots)
    np.testing.assert_array_equal(outputs['E2'], outputs['C1'])
    np.testing.assert_array_equal(outputs['E5'], outputs['E6'])
    print('7 个模型的前后向检查通过。增强仅在训练批次处理。')


if __name__ == '__main__':
    check()

