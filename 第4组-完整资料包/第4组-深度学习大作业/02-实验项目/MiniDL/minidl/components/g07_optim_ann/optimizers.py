"""G07 SGD 与 Adam：按参数维护状态并存档。"""

import copy
import numpy as np


def unique_parameters(parameters):
    """按对象身份去重参数序列，保留首次出现顺序。

    参数 parameters：参数对象序列，可含重复对象；对象需提供 .data 和 .grad。
    返回去重后的列表；重复参数后续更新不得被一步更新两次。
    """
    # TODO(G07)
    unique = []
    seen = set()
    for parameter in parameters:
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        unique.append(parameter)
    return unique


class SGD:
    def __init__(self, parameters, lr):
        """构造随机梯度下降优化器并校验参数。

        参数 parameters：参数对象序列（内部去重）；lr：学习率，必须是有限正数，否则抛 ValueError。
        保存去重后的参数列表供 step/zero_grad 使用。
        """
        # TODO(G07)
        lr = float(lr)
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be a finite positive number")
        self.parameters = unique_parameters(parameters)
        self.lr = lr

    def zero_grad(self):
        """把所有参数梯度置为 None。

        无参数、无返回值；只清空各参数 .grad，不修改参数 data 与优化器状态。
        """
        # TODO(G07)
        for parameter in self.parameters:
            parameter.grad = None

    def step(self):
        """执行一步梯度下降，原地更新有梯度的参数。

        无参数、无返回值；对 grad 不为 None 的参数执行 data -= lr * grad，
        grad=None 的参数跳过；更新直接写入参数 data，不包装为局部算子输出元组。
        """
        # TODO(G07)
        for parameter in self.parameters:
            grad = parameter.grad
            if grad is None:
                continue
            parameter.data -= self.lr * np.asarray(grad, dtype=float)


class Adam(SGD):
    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        """构造 Adam 优化器并校验超参数。

        参数 parameters：参数序列（去重）；lr：学习率，默认 0.001；
        betas：两个动量系数，默认 (0.9, 0.999)，都必须在 [0,1)；
        eps：数值稳定项，默认 1e-8，必须 >0；否则抛 ValueError。
        逐参数初始化 m、v 和 steps 状态。
        """
        # TODO(G07)
        super().__init__(parameters, lr)
        betas = tuple(betas)
        if len(betas) != 2:
            raise ValueError("betas must contain two coefficients")
        for beta in betas:
            beta = float(beta)
            if not np.isfinite(beta) or not 0.0 <= beta < 1.0:
                raise ValueError("betas must lie in [0, 1)")
        eps = float(eps)
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be a finite positive number")
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = eps
        self.m = [np.zeros_like(parameter.data, dtype=float) for parameter in self.parameters]
        self.v = [np.zeros_like(parameter.data, dtype=float) for parameter in self.parameters]
        self.steps = [0 for _ in self.parameters]

    def step(self):
        """执行一步 Adam 更新（含偏差修正）。

        无参数、无返回值；仅当参数有梯度时递增其步数并按该参数自己的步数做偏差修正，
        grad=None 的参数跳过且不推进步数；原地更新参数 data。
        """
        # TODO(G07)
        beta1, beta2 = self.betas
        for index, parameter in enumerate(self.parameters):
            grad = parameter.grad
            if grad is None:
                continue
            grad = np.asarray(grad, dtype=float)
            self.steps[index] += 1
            step = self.steps[index]
            self.m[index] = beta1 * self.m[index] + (1.0 - beta1) * grad
            self.v[index] = beta2 * self.v[index] + (1.0 - beta2) * grad * grad
            m_hat = self.m[index] / (1.0 - beta1 ** step)
            v_hat = self.v[index] / (1.0 - beta2 ** step)
            parameter.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def state_dict(self):
        """返回 Adam 状态的独立快照。

        无参数；返回包含 lr/betas/eps/m/v/steps 的字典，数组为副本，
        不与优化器内部状态共享可变数据；状态按去重后的参数顺序排列。
        """
        # TODO(G07)
        return {
            "lr": self.lr,
            "betas": tuple(self.betas),
            "eps": self.eps,
            "m": [np.array(value, copy=True) for value in self.m],
            "v": [np.array(value, copy=True) for value in self.v],
            "steps": list(self.steps),
        }

    def load_state_dict(self, state):
        """校验并复制加载 Adam 状态。

        参数 state：state_dict 产生的状态字典。校验参数数量与各状态数组形状，
        以快照值恢复 lr/betas/eps；全部合法后以副本替换状态（不与调用方数组共享），
        非法状态不部分写入、抛异常；
        加载不覆盖参数 data，续跑时由调用方同时恢复对应参数数据。
        """
        # TODO(G07)
        if not isinstance(state, dict):
            raise ValueError("state must be a dictionary")
        for key in ("lr", "betas", "eps", "m", "v", "steps"):
            if key not in state:
                raise ValueError(f"state is missing {key!r}")
        lr = float(state["lr"])
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be a finite positive number")
        betas = tuple(state["betas"])
        if len(betas) != 2:
            raise ValueError("betas must contain two coefficients")
        new_betas = []
        for beta in betas:
            beta = float(beta)
            if not np.isfinite(beta) or not 0.0 <= beta < 1.0:
                raise ValueError("betas must lie in [0, 1)")
            new_betas.append(beta)
        eps = float(state["eps"])
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be a finite positive number")
        count = len(self.parameters)
        if len(state["m"]) != count or len(state["v"]) != count or len(state["steps"]) != count:
            raise ValueError("state does not match the number of parameters")
        new_m, new_v, new_steps = [], [], []
        for parameter, m, v, step in zip(self.parameters, state["m"], state["v"], state["steps"]):
            m = np.asarray(m, dtype=float)
            v = np.asarray(v, dtype=float)
            if m.shape != parameter.data.shape or v.shape != parameter.data.shape:
                raise ValueError("state array shape does not match parameter data")
            if not isinstance(step, (int, np.integer)) or int(step) < 0:
                raise ValueError("steps must be non-negative integers")
            new_m.append(np.array(m, copy=True))
            new_v.append(np.array(v, copy=True))
            new_steps.append(int(step))
        self.lr = lr
        self.betas = (new_betas[0], new_betas[1])
        self.eps = eps
        self.m = new_m
        self.v = new_v
        self.steps = new_steps
