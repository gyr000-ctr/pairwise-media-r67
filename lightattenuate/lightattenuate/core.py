"""lightattenuate 核心 API（初始未实现，仅标准库）。"""


class LightAttenuate:
    def __init__(self, radius, smooth):
        """构造"""
        raise NotImplementedError

    def attenuate(self, dist):
        """衰减"""
        raise NotImplementedError

    def window(self, dist):
        """窗口函数"""
        raise NotImplementedError
