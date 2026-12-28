"""G05 Sequential 容器与稳定参数命名。"""

from .module import Module


class Sequential(Module):
    def __init__(self, *layers):
        """按 layer_0、layer_1… 顺序登记各层。

        参数 *layers：Module 实例序列。按顺序以 layer_i 名称注册为子模块并保留顺序。
        """
        # TODO(G05)
        super().__init__()
        for index, layer in enumerate(layers):
            self.register_module(f"layer_{index}", layer)

    def forward(self, x):
        """按登记顺序逐层传递输入。

        参数 x：输入（Tensor）；依次调用各层，空容器原样返回输入。
        """
        # TODO(G05)
        for layer in self._modules.values():
            x = layer(x)
        return x

    def __len__(self):
        """返回直接登记的层数。

        无参数；返回 int，供 len() 使用。
        """
        # TODO(G05)
        return len(self._modules)

    def __getitem__(self, index):
        """按顺序索引层，支持负索引。

        参数 index：整数层号；返回对应层对象，越界按标准行为抛 IndexError。
        """
        # TODO(G05)
        return list(self._modules.values())[index]


def count_parameters(model):
    """统计模型中要求梯度的去重参数元素总数。

    参数 model：Module 实例。返回 int：requires_grad 为真的参数元素数，
    共享参数按对象身份只计一次；不返回 Tensor。
    """
    # TODO(G05)
    total = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            total += int(parameter.data.size)
    return total
