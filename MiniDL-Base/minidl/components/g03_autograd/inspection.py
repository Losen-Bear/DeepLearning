"""G03 计算图的非破坏性检查工具。"""

from .engine import _reverse_order


def graph_summary(output):
    """返回计算图的结构摘要，且不修改图与梯度。

    参数 output：apply 产生的输出 Tensor。
    返回整数值字典：nodes 为去重算子调用数，leaves 为叶子对象数，
    depth 为最长算子路径深度；只读遍历，不得改动图结构或 .grad。
    返回形式：return {'nodes': nodes, 'leaves': leaves, 'depth': depth}   # 元素名称仅供参考，个数与顺序必须一致
    """
    # TODO(G03)
    root = getattr(output, "_node", None)
    if root is None:
        return {"nodes": 0, "leaves": 1, "depth": 0}

    order = _reverse_order(root)
    depth = {}
    leaf_ids = set()
    for call in reversed(order):
        longest = 0
        for tensor in call.inputs:
            parent = getattr(tensor, "_node", None)
            if parent is None:
                leaf_ids.add(id(tensor))
            else:
                parent_depth = depth.get(id(parent))
                if parent_depth is not None and parent_depth > longest:
                    longest = parent_depth
        depth[id(call)] = longest + 1

    return {"nodes": len(order), "leaves": len(leaf_ids), "depth": depth[id(root)]}
