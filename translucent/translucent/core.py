"""translucent 核心 API（仅标准库）。

半透明深度剥离合成：碎片按从前到后顺序以 over 算子合成，
最多剥离 ``layers`` 层；alpha 为 0 的层不参与合成也不占用层数预算。
层数不足时，被丢弃尾部的能量作为残差能量报告。
"""

__all__ = ["Translucent"]


def _check_fragment(frag):
    """校验 (alpha, color) 碎片，非法时抛出 ValueError。"""
    try:
        alpha, color = frag
        ok = 0.0 <= alpha <= 1.0 and 0.0 <= color <= 1.0
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(
            "each fragment must be an (alpha, color) pair of finite "
            "numbers within [0, 1]"
        )


class Translucent:
    """深度剥离合成器，剥离层数可配。"""

    def __init__(self, layers):
        """构造：layers 为正整数，否则抛出 ValueError（非法层数可区分报错）。"""
        if isinstance(layers, bool) or not isinstance(layers, int) or layers < 1:
            raise ValueError("layers must be a positive integer")
        self._layers = layers
        self._residual = 0.0

    @property
    def layers(self):
        return self._layers

    def layers_used(self, fragments):
        """返回实际参与合成的碎片列表（跳过 alpha=0，至多 layers 层）。"""
        used = []
        budget = self._layers
        count = 0
        for frag in fragments:
            count += 1
            _check_fragment(frag)
            alpha = frag[0]
            if alpha == 0.0:
                continue
            if budget:
                used.append((float(frag[0]), float(frag[1])))
                budget -= 1
        if count == 0:
            raise ValueError("fragments must be a non-empty sequence")
        return used

    def composite(self, fragments):
        """按从前到后 over 合成，返回合成结果（float）。

        解析式：sum_i alpha_i * color_i * prod_{j<i}(1 - alpha_j)，
        仅取前 layers 个非全透明碎片。同一输入多次调用结果确定，
        且不修改传入的 fragments。残差能量为被丢弃尾部的能量：
        T_peeled * (1 - prod_{dropped}(1 - alpha_i))，全部合成时为 0。
        """
        budget = self._layers
        transmittance = 1.0
        acc = 0.0
        peeled_t = 0.0
        tail = 1.0
        count = 0
        for frag in fragments:
            count += 1
            try:
                alpha, color = frag
                ok = 0.0 <= alpha <= 1.0 and 0.0 <= color <= 1.0
            except (TypeError, ValueError):
                ok = False
            if not ok:
                raise ValueError(
                    "each fragment must be an (alpha, color) pair of finite "
                    "numbers within [0, 1]"
                )
            if alpha == 0.0:
                # 全透明层不改变结果，也不占用剥离层数
                continue
            if budget:
                acc += transmittance * alpha * color
                transmittance *= 1.0 - alpha
                budget -= 1
                if not budget:
                    peeled_t = transmittance
            else:
                # 层数不足：累计被丢弃尾部的透过率
                tail *= 1.0 - alpha
        if count == 0:
            raise ValueError("fragments must be a non-empty sequence")
        self._residual = peeled_t * (1.0 - tail) if tail < 1.0 else 0.0
        return acc

    def residual(self):
        """残差能量：上一次 composite 因层数不足而丢弃的尾部能量，范围 [0, 1]。"""
        return self._residual
