"""frustumcull 核心 API（初始未实现，仅标准库）。"""


class FrustumCull:
    def __init__(self, matrix):
        """构造"""
        raise NotImplementedError

    def planes(self):
        """六平面"""
        raise NotImplementedError

    def cull(self, center, radius):
        """剔除判定"""
        raise NotImplementedError
