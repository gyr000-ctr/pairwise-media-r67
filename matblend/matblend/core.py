"""matblend 核心 API（初始未实现，仅标准库）。"""


class MatBlend:
    def __init__(self, hardness):
        """构造"""
        raise NotImplementedError

    def weights(self, heights):
        """权重"""
        raise NotImplementedError

    def blend(self, layers, heights):
        """混合"""
        raise NotImplementedError
