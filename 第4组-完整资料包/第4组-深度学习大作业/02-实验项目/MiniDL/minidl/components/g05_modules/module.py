"""G05 参数登记、子模块遍历、模式切换与 Linear 封装。"""

import numpy as np

from ...runtime import Tensor, apply
from .linear import LinearOp


class Parameter(Tensor):
    # G05：Parameter 是优化器可以更新的叶子张量，默认跟踪梯度。
    def __init__(self, data):
        """创建默认跟踪梯度的参数张量。

        参数 data：数组类输入，保存为独立数据；requires_grad 默认置为 True。
        Parameter 是优化器可直接更新的叶子张量。
        """
        # TODO(G05)
        super().__init__(data, requires_grad=True)


class Module:
    def __init__(self):
        """初始化模块状态：训练模式与空登记表。

        无额外参数；维护 training=True 及空的 _parameters、_modules、_buffers 登记表。
        """
        # TODO(G05)
        self.training = True
        self._parameters = {}
        self._modules = {}
        self._buffers = {}

    def _register(self, name, value, collection):
        """校验名称后把对象登记进指定登记表，并暴露为同名属性。

        参数 name：属性名字符串；value：待登记对象；
        collection：目标登记表（_parameters/_modules/_buffers 之一）。
        名称必须是合法标识符、不以下划线开头、不覆盖已有属性，违规抛 ValueError；
        所有检查应在改变登记表之前完成。
        """
        # TODO(G05)
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
            raise ValueError(f"Invalid registration name: {name!r}")
        if name in collection or hasattr(self, name):
            raise ValueError(f"Attribute already exists: {name!r}")
        collection[name] = value
        setattr(self, name, value)

    def register_parameter(self, name, parameter):
        """登记 Parameter 参数。

        参数 name：名称；parameter：Parameter 实例，其他类型抛 TypeError。
        登记后可通过同名属性访问。
        """
        # TODO(G05)
        if not isinstance(parameter, Parameter):
            raise TypeError("register_parameter expects a Parameter")
        self._register(name, parameter, self._parameters)

    def register_module(self, name, module):
        """登记子模块。

        参数 name：名称；module：Module 实例，类型错误抛 TypeError；
        还要拒绝会形成循环关系的子模块（如把自身注册为自己的子模块）。
        """
        # TODO(G05)
        if not isinstance(module, Module):
            raise TypeError("register_module expects a Module")
        for _, child in module._walk("", set()):
            if child is self:
                raise ValueError("Registering this module would create a cycle")
        self._register(name, module, self._modules)

    def register_buffer(self, name, buffer):
        """登记 ndarray 缓冲。

        参数 name：名称；buffer：NumPy ndarray，其他类型抛 TypeError。
        缓冲不参与求导，登记后可通过同名属性访问。
        """
        # TODO(G05)
        if not isinstance(buffer, np.ndarray):
            raise TypeError("register_buffer expects a NumPy ndarray")
        self._register(name, buffer, self._buffers)

    def _walk(self, prefix="", seen=None):
        """遍历自身及全部子模块，生成 (路径前缀, module)。

        参数 prefix：当前路径前缀，默认 ''；seen：已访问模块集合，默认 None。
        共享模块按对象身份去重，只遍历一次。
        """
        # TODO(G05)
        if seen is None:
            seen = set()
        if id(self) in seen:
            return
        seen.add(id(self))
        yield prefix, self
        for name, child in self._modules.items():
            path = f"{prefix}.{name}" if prefix else name
            yield from child._walk(path, seen)

    def _named(self, collection):
        """按模块路径拼接名称，遍历指定登记表并按对象去重。

        参数 collection：目标登记表名（如 _parameters/_buffers）。
        生成 (完整名称, 对象)，稳定保留登记顺序，共享对象按身份只出现一次。
        """
        # TODO(G05)
        seen = set()
        for prefix, module in self._walk("", set()):
            for name, value in getattr(module, collection).items():
                if id(value) in seen:
                    continue
                seen.add(id(value))
                yield (f"{prefix}.{name}" if prefix else name), value

    def named_parameters(self):
        """生成完整参数名和参数对象。

        无参数；返回迭代器，元素为 (str名称, Parameter)；
        名称用子模块路径拼接，共享参数按对象身份只返回一次，顺序稳定。
        """
        # G05：名称用子模块路径拼接。共享参数按对象身份只返回一次。
        # TODO(G05)
        yield from self._named("_parameters")

    def parameters(self):
        """按登记顺序生成去重参数对象。

        无参数；返回 Parameter 迭代器，共享参数按对象身份只出现一次。
        """
        # TODO(G05)
        for _, parameter in self.named_parameters():
            yield parameter

    def named_buffers(self):
        """生成完整缓冲名和数组。

        无参数；返回迭代器，元素为 (str名称, ndarray)，按对象身份去重。
        """
        # TODO(G05)
        yield from self._named("_buffers")

    def train(self, mode=True):
        """递归切换训练/推理模式。

        参数 mode：布尔值，默认 True。递归设置自身及所有已登记子模块的 training
        并返回自身。
        """
        # G05：训练或推理模式需要传给所有已经登记的子模块。
        # TODO(G05)
        mode = bool(mode)
        for _, module in self._walk("", set()):
            module.training = mode
        return self

    def eval(self):
        """递归进入推理模式。

        等价于 train(False)；递归设置所有已登记子模块并返回自身。
        """
        # TODO(G05)
        return self.train(False)

    def __call__(self, *args, **kwargs):
        """完整转交位置/关键字参数到 forward。

        参数 *args、**kwargs 原样传给 self.forward；返回 forward 的结果。
        """
        # TODO(G05)
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class Linear(Module):
    def __init__(self, in_dim, out_dim, *, rng=None):
        """校验维度并初始化、登记 weight/bias 的全连接层。

        参数 in_dim、out_dim：正整数维度（非正抛 ValueError）；rng：可选随机源，keyword-only 默认 None。
        权重用 Xavier uniform 初始化，偏置为零；通过 register_parameter 登记 weight 和 bias。
        """
        # TODO(G05)
        if in_dim < 1 or out_dim < 1:
            raise ValueError("Linear dimensions must be positive")
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        rng = np.random.default_rng() if rng is None else rng
        limit = np.sqrt(6.0 / (self.in_dim + self.out_dim))
        weight = rng.uniform(-limit, limit, (self.out_dim, self.in_dim))
        self.register_parameter("weight", Parameter(weight))
        self.register_parameter("bias", Parameter(np.zeros(self.out_dim)))

    def forward(self, x):
        """以当前参数计算全连接前向并接入计算图。

        参数 x：输入 Tensor。通过公共 apply 接口调用 LinearOp 传递 x/weight/bias，
        返回结果 Tensor，使参数进入计算图；不返回 cache。
        """
        # G05：把同一个 NumPy 算子接入计算图，并让框架记录这次调用。
        # TODO(G05)
        (output,) = apply(LinearOp(), x, self.weight, self.bias)
        return output
