"""G11 按通道的 NCHW 批归一化。"""

from .batch_norm import BatchNorm1d


class BatchNorm2d(BatchNorm1d):
    rank = 4

    def __init__(self, channels, eps=1e-5, momentum=0.1):
        """构造二维（NCHW）批归一化。

        参数 channels：通道数 C；eps：默认 1e-05 且 >0；momentum：默认 0.1 且在 [0,1]；
        违规抛 ValueError。支持 NCHW 输入，按每通道的 N/H/W 轴计算统计，
        其余语义（运行统计初始化与更新）复用 BatchNorm1d。
        """
        # TODO(G11)
        super().__init__(channels, eps, momentum)
