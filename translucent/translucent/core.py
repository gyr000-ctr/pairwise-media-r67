"""translucent 核心 API（初始未实现，仅标准库）。"""


class Translucent:
    def __init__(self, layers):
        """构造"""
        raise NotImplementedError

    def composite(self, fragments):
        """合成"""
        raise NotImplementedError

    def residual(self):
        """残差能量"""
        raise NotImplementedError
