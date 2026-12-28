"""G07 动量 SGD 与独立状态快照。"""

import copy
import numpy as np
from .optimizers import SGD


class MomentumSGD(SGD):
    def __init__(self, parameters, lr, momentum=0.9):
        """构造动量 SGD 优化器并校验超参数。

        参数 parameters：参数序列（去重）；lr：有限正学习率；
        momentum：动量系数，默认 0.9，必须在 [0,1) 且有限，否则抛 ValueError。
        为每个参数独立初始化与 data 同形状的 velocity 状态。
        """
        # TODO(G07)
        super().__init__(parameters, lr)
        momentum = float(momentum)
        if not np.isfinite(momentum) or not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must lie in [0, 1)")
        self.momentum = momentum
        self.velocity = [
            np.zeros_like(parameter.data, dtype=float) for parameter in self.parameters
        ]

    def step(self):
        """执行一步动量更新，原地更新有梯度的参数。

        无参数、无返回值；对有梯度参数按 v = momentum * v + grad、
        data -= lr * v 更新，每参数独立维护 velocity；
        grad=None 的参数跳过、状态不推进。
        """
        # TODO(G07)
        for index, parameter in enumerate(self.parameters):
            grad = parameter.grad
            if grad is None:
                continue
            self.velocity[index] = (
                self.momentum * self.velocity[index]
                + np.asarray(grad, dtype=float)
            )
            parameter.data -= self.lr * self.velocity[index]

    def state_dict(self):
        """返回动量 SGD 状态的独立快照。

        无参数；返回包含 lr/momentum/velocity 的字典，数组为副本，
        不与优化器内部状态共享可变数据；状态按去重后的参数顺序排列。
        """
        # TODO(G07)
        return {
            "lr": self.lr,
            "momentum": self.momentum,
            "velocity": [np.array(value, copy=True) for value in self.velocity],
        }

    def load_state_dict(self, state):
        """校验并复制加载动量 SGD 状态。

        参数 state：state_dict 产生的状态字典。校验参数数量与 velocity 形状，
        以快照值恢复 lr/momentum；全部合法后以副本替换状态（不与调用方数组共享），
        非法状态不部分写入、抛异常；
        加载不覆盖参数 data，续跑时由调用方同时恢复对应参数数据。
        """
        # TODO(G07)
        if not isinstance(state, dict):
            raise ValueError("state must be a dictionary")
        for key in ("lr", "momentum", "velocity"):
            if key not in state:
                raise ValueError(f"state is missing {key!r}")
        lr = float(state["lr"])
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be a finite positive number")
        momentum = float(state["momentum"])
        if not np.isfinite(momentum) or not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must lie in [0, 1)")
        velocities = state["velocity"]
        if len(velocities) != len(self.parameters):
            raise ValueError("state does not match the number of parameters")
        new_velocity = []
        for parameter, value in zip(self.parameters, velocities):
            value = np.asarray(value, dtype=float)
            if value.shape != parameter.data.shape:
                raise ValueError("velocity shape does not match parameter data")
            new_velocity.append(np.array(value, copy=True))
        self.lr = lr
        self.momentum = momentum
        self.velocity = new_velocity
