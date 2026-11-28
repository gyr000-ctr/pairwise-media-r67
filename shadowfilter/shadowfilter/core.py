"""shadowfilter 核心 API（初始未实现，仅标准库）。"""


class ShadowFilter:
    def __init__(self, radius, taps):
        """构造"""
        raise NotImplementedError

    def weights(self):
        """核权重"""
        raise NotImplementedError

    def visibility(self, depth, uv, ref):
        """可见性"""
        raise NotImplementedError
