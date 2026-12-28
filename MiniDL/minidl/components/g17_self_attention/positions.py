"""G17 奇偶特征维的正弦位置编码。"""

import numpy as np


def sinusoidal_positions(length, width):
    """生成固定正弦/余弦位置编码。

    参数 length：序列长度；width：特征宽度，支持奇数 width。
    返回 (length,width) 数组：第 i 对列 (2i,2i+1) 的角度为
    pos / 10000 ** (2i / width)，偶数列取 sin、奇数列取 cos；
    width 为奇数时最后一列只有 sin。无可训练参数，直接返回矩阵、不返回 cache。
    """
    # TODO(G17)
    for value, name in ((length, "length"), (width, "width")):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a non-negative integer")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if width < 1:
        raise ValueError("width must be positive")
    positions = np.arange(int(length), dtype=float)[:, None]
    pairs = np.arange((int(width) + 1) // 2, dtype=float)
    angles = positions / np.power(10000.0, 2.0 * pairs / int(width))
    result = np.zeros((int(length), int(width)), dtype=float)
    result[:, 0::2] = np.sin(angles[:, : (int(width) + 1) // 2])
    result[:, 1::2] = np.cos(angles[:, : int(width) // 2])
    return result
