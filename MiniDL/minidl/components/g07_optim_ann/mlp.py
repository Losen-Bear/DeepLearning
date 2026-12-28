"""G07 MLP 构建器：兼容录制夹具与真实层。"""

from ...runtime.composition import Composed


def build_mlp(api, in_dim, hidden_dim, out_dim):
    """按 Linear→ReLU→Linear 组装 MLP 模型。

    参数 api：提供 linear(i, o) 层工厂和 relu(x) 激活的接口对象；
    in_dim/hidden_dim/out_dim：各层维度。
    构建时创建层并登记参数层（使用公共 Composed 管理），返回可调用、
    可枚举参数的模型：接收 (B,in_dim) 输出 (B,out_dim)，也保留 Linear 支持的其他合法前缀；
    不得直接转 NumPy 破坏计算图，也不能在每次 model(x) 时重新初始化权重。
    """
    # TODO(G07)
    first = api.linear(in_dim, hidden_dim)
    second = api.linear(hidden_dim, out_dim)

    def forward(x):
        return second(api.relu(first(x)))

    return Composed(forward, children=(first, second))
