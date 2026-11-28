"""matblend 核心 API：高度权重混合（仅使用 Python 标准库）。

模型
----
每层材质带有自己的高度 ``h_i``。混合权重取硬度 ``k`` 下的平移
softmax（Boltzmann）分布::

    w_i = exp(k * (h_i - max_j h_j)) / sum_j exp(k * (h_j - max_j h_j))

- ``w_i >= 0`` 且 ``sum_i w_i = 1``（归一化后做浮点残差补偿，
  实测误差在 1e-16 量级，远小于 1e-12）。
- 仅一层时 ``w = [1.0]``，输出逐分量严格等于该层。
- 硬度 ``k`` 越大过渡越窄：软权重 10%->90% 的高度带宽度为
  ``2*ln(9)/k``，随 ``k`` 严格单调递减；``k -> 0`` 时趋于均权。
- 两层模型下权重仅在 ``h0 == h1`` 处相等，故过渡区分界可解析求得
  ``(h0 + h1) / 2``，无迭代、无采样，误差仅为一次浮点舍入。

性能
----
``blend`` 接收行优先 ``(层, 通道)`` 数据。首次遇到某个 ``(层数, 通道数)``
时按该形状生成专用内核：高度展开、逐通道展开为一条加乘链，避免
逐元素循环；最近使用的形状以单条缓存命中。内核自带长度校验与
结果有限性校验，任一不满足即返回哨兵，由调用方回落到全量校验的
冷路径，因此非法输入总能得到精确、可区分的 ``ValueError`` 子类。
"""

import math
from operator import mul

__all__ = [
    "MatBlend",
    "MatBlendError",
    "InvalidHardnessError",
    "InvalidLayerCountError",
    "InvalidHeightError",
    "InvalidLayerError",
]

_INF = math.inf
_exp = math.exp
_fsum = math.fsum
_isfinite = math.isfinite
_SEQ_TYPES = (list, tuple)

# (层数, 通道数) -> 专用内核；内核签名 mix(layers, heights, k)
_KERNELS = {}
# 最近一次用到的形状（单条缓存），避免每次调用都做字典查找
_LAST_SHAPE = [None, None, None]


class MatBlendError(ValueError):
    """matblend 所有参数错误的基类（继承 ValueError，便于统一捕获）。"""

    code = "matblend_error"


class InvalidHardnessError(MatBlendError):
    """硬度参数非法（非有限实数，或 <= 0）。"""

    code = "invalid_hardness"


class InvalidLayerCountError(MatBlendError):
    """层数非法（零层，或 layers 与 heights 长度不一致）。"""

    code = "invalid_layer_count"


class InvalidHeightError(MatBlendError):
    """高度值非法（非实数、NaN 或无穷）。"""

    code = "invalid_height"


class InvalidLayerError(MatBlendError):
    """层数据非法（结构不合法、通道数不一致或含非有限数值）。"""

    code = "invalid_layer"


def _is_real(value):
    """有限数值类型判定（显式排除 bool，用于硬度/过渡等标量参数）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_number(value):
    """数据数值判定：接受 int/float（含 bool，按 Python 数值塔视为数值）。

    颜色分量与高度属于数据而非参数，因此 ``True`` 视同 ``1``；这样热
    路径（纯算术）与冷路径（显式校验）对同一输入给出完全一致的结论。
    """
    return isinstance(value, (int, float))


def _softmax(heights, hardness):
    """由高度与硬度计算归一化权重列表。

    平移 softmax 防指数上溢；归一化后把舍入残差补偿到较大权重上，
    既不产生负权重、又使权重和在浮点意义下等于 1。
    """
    n = len(heights)
    if n == 1:
        return [1.0]

    k = hardness
    exp = _exp
    if n == 2:
        h0 = heights[0]
        h1 = heights[1]
        top = h0 if h0 > h1 else h1
        e0 = exp(k * (h0 - top))
        e1 = exp(k * (h1 - top))
        w1 = e1 / (e0 + e1)
        # 残差补偿给 1 - w1，使两项和在浮点意义下精确为 1
        return [1.0 - w1, w1]

    if n == 3:
        h0 = heights[0]
        h1 = heights[1]
        h2 = heights[2]
        top = h0 if h0 > h1 else h1
        if h2 > top:
            top = h2
        e0 = exp(k * (h0 - top))
        e1 = exp(k * (h1 - top))
        e2 = exp(k * (h2 - top))
        tot = e0 + e1 + e2
        w0 = e0 / tot
        w1 = e1 / tot
        w2 = e2 / tot
        # 每项直接除法保证非负；残差补偿给最大项，使和精确为 1
        if w0 >= w1 and w0 >= w2:
            w0 += 1.0 - (w0 + w1 + w2)
        elif w1 >= w2:
            w1 += 1.0 - (w0 + w1 + w2)
        else:
            w2 += 1.0 - (w0 + w1 + w2)
        return [w0, w1, w2]

    top = max(heights)
    scores = [exp(k * (h - top)) for h in heights]
    total = _fsum(scores)
    weights = [s / total for s in scores]

    # 残差补偿到最大权重：最大权重 >= 1/n，减去 ~1e-16 仍为正
    imax = 0
    best = weights[0]
    for i in range(1, n):
        w = weights[i]
        if w > best:
            best = w
            imax = i
    weights[imax] = best + (1.0 - _fsum(weights))
    return weights


def _check_heights(heights):
    """全量校验并转换高度序列，返回 ``list[float]``。"""
    if not isinstance(heights, _SEQ_TYPES):
        raise InvalidLayerCountError(
            "heights 必须为非空的 list/tuple，got %r"
            % (type(heights).__name__,)
        )
    if not heights:
        raise InvalidLayerCountError("层数必须为正，got 0 层（heights 为空）")
    out = []
    append = out.append
    for value in heights:
        if not _is_number(value) or not _isfinite(value):
            raise InvalidHeightError("高度值必须为有限实数，got %r" % (value,))
        append(float(value))
    return out


def _check_layers(layers):
    """全量校验层数据，返回 ``(list[list[float]], 通道数)``。"""
    if not isinstance(layers, _SEQ_TYPES):
        raise InvalidLayerCountError(
            "layers 必须为 list/tuple，got %r" % (type(layers).__name__,)
        )
    if not layers:
        raise InvalidLayerCountError("层数必须为正，got 0 层（layers 为空）")
    first = layers[0]
    if not isinstance(first, _SEQ_TYPES) or not first:
        raise InvalidLayerError("每层必须为非空 list/tuple，got %r" % (first,))
    channels = len(first)
    out = []
    for layer in layers:
        if not isinstance(layer, _SEQ_TYPES):
            raise InvalidLayerError("每层必须为 list/tuple，got %r" % (layer,))
        if len(layer) != channels:
            raise InvalidLayerError(
                "各层通道数必须一致：期望 %d，got %d"
                % (channels, len(layer))
            )
        row = []
        append = row.append
        for value in layer:
            if not _is_number(value) or not _isfinite(value):
                raise InvalidLayerError(
                    "层颜色分量必须为有限实数，got %r" % (value,)
                )
            append(float(value))
        out.append(row)
    return out, channels


# 内核展开的通道数上限：超过后改用逐通道循环，避免生成代码过长
_UNROLL_LIMIT = 16


def _build_kernel(layer_count, channels):
    """按 ``(层数, 通道数)`` 生成专用内核 ``mix(layers, heights, k)``。

    内核先做长度校验，再展开高度求平移 softmax，然后把每个通道的
    加权和写成一条加乘链；接着逐分量检查有限性（NaN/+-inf 一律视为
    非法），最后返回 tuple。任一校验失败都返回 ``None``，由调用方
    回落到全量校验的冷路径。
    """
    lines = ["def mix(layers, heights, k, exp=exp, _INF=_INF):"]
    lines.append(
        "    if (len(layers) != %d or len(heights) != %d"
        " or len(layers[0]) != %d): return None" % (layer_count, layer_count,
                                                     channels)
    )
    for i in range(1, layer_count):
        lines.append("    if len(layers[%d]) != %d: return None"
                     % (i, channels))
    for i in range(layer_count):
        lines.append("    h%d = heights[%d]" % (i, i))
        # 同时排除 NaN（两种比较均为假）与 +-inf
        lines.append("    if not (-_INF < h%d < _INF): return None" % (i,))
    lines.append("    top = h0")
    for i in range(1, layer_count):
        lines.append("    if h%d > top: top = h%d" % (i, i))
    if layer_count == 1:
        lines.append("    w0 = 1.0")
    else:
        for i in range(layer_count):
            lines.append("    e%d = exp(k * (h%d - top))" % (i, i))
        lines.append(
            "    tot = %s"
            % (" + ".join("e%d" % i for i in range(layer_count)))
        )
        # 每项独立除法：保证权重逐项非负；误差约 1 ulp，远小于 1e-12
        for i in range(layer_count):
            lines.append("    w%d = e%d / tot" % (i, i))
    for i in range(layer_count):
        lines.append("    r%d = layers[%d]" % (i, i))

    weight_names = ["w%d" % i for i in range(layer_count)]
    rows = ["r%d" % i for i in range(layer_count)]
    if channels <= _UNROLL_LIMIT:
        for c in range(channels):
            lines.append(
                "    v%d = %s"
                % (c, " + ".join("%s * %s[%d]" % (w, r, c)
                                 for w, r in zip(weight_names, rows)))
            )
        for c in range(channels):
            lines.append("    if not (-_INF < v%d < _INF): return None" % (c,))
        lines.append(
            "    return (%s,)"
            % (", ".join("v%d" % c for c in range(channels)))
        )
    else:
        lines.append("    out = []")
        lines.append("    for c in range(%d):" % (channels,))
        lines.append(
            "        v = %s"
            % (" + ".join("%s * %s[c]" % (w, r)
                          for w, r in zip(weight_names, rows)))
        )
        lines.append("        if not (-_INF < v < _INF): return None")
        lines.append("        out.append(v)")
        lines.append("    return tuple(out)")

    namespace = {"exp": _exp, "_INF": _INF}
    exec(compile("\n".join(lines), "<matblend-kernel>", "exec"), namespace)
    return namespace["mix"]


def _kernel(layer_count, channels):
    """取得并缓存 ``(层数, 通道数)`` 对应的内核（单条形状快路径）。"""
    last = _LAST_SHAPE
    if last[0] == layer_count and last[1] == channels:
        return last[2]
    key = (layer_count, channels)
    kernel = _KERNELS.get(key)
    if kernel is None:
        kernel = _build_kernel(layer_count, channels)
        _KERNELS[key] = kernel
    last[0] = layer_count
    last[1] = channels
    last[2] = kernel
    return kernel


class MatBlend:
    """高度权重材质混合器。

    ``hardness``（硬度）必须为有限正实数：值越大，层与层之间的过渡越窄。
    """

    __slots__ = ("_hardness",)

    def __init__(self, hardness):
        """构造：校验硬度参数，非法时抛出 :class:`InvalidHardnessError`。"""
        if not _is_real(hardness) or not _isfinite(hardness) or hardness <= 0.0:
            raise InvalidHardnessError(
                "hardness 必须为有限正实数，got %r" % (hardness,)
            )
        self._hardness = float(hardness)

    @property
    def hardness(self):
        """硬度参数（有限正实数）。"""
        return self._hardness

    def weights(self, heights):
        """返回各层高度对应的归一化权重列表（长度等于层数）。

        空序列、NaN/inf 或非实数高度抛出可区分的 ValueError 子类。
        """
        return _softmax(_check_heights(heights), self._hardness)

    def transition(self, h0, h1):
        """两层高度混合的解析高度分界。

        两层 softmax 权重仅在 ``h0 == h1`` 时相等，故过渡区分界为
        ``(h0 + h1) / 2``；直接解析求值，误差仅为一次浮点舍入。
        """
        if not _is_real(h0) or not _isfinite(h0):
            raise InvalidHeightError("h0 必须为有限实数，got %r" % (h0,))
        if not _is_real(h1) or not _isfinite(h1):
            raise InvalidHeightError("h1 必须为有限实数，got %r" % (h1,))
        return 0.5 * (float(h0) + float(h1))

    def transition_width(self):
        """两层过渡带宽度 ``2*ln(9)/hardness``。

        即软权重从 10% 变化到 90% 所跨的高度区间，随硬度严格单调递减。
        """
        return 2.0 * math.log(9.0) / self._hardness

    def blend(self, layers, heights):
        """按高度权重混合多层，返回逐通道加权平均的 tuple。

        ``layers`` 为每层各通道颜色（等长、有限实数），``heights`` 为
        每层高度；二者层数必须一致。输出为凸组合，逐通道落在输入层
        取值范围内；单层时输出逐分量严格等于该层。
        """
        if (
            layers.__class__ in _SEQ_TYPES
            and heights.__class__ in _SEQ_TYPES
        ):
            layer_count = len(layers)
            if layer_count and layer_count == len(heights):
                first = layers[0]
                if first.__class__ in _SEQ_TYPES:
                    channels = len(first)
                    if channels:
                        # 内核自带长度校验：若其后某层长度不符则返回 None；
                        # 元素类型不合法（如字符串）会抛 TypeError，同样回落
                        last = _LAST_SHAPE
                        if (last[0] == layer_count
                                and last[1] == channels):
                            kernel = last[2]
                        else:
                            kernel = _kernel(layer_count, channels)
                        try:
                            out = kernel(layers, heights, self._hardness)
                        except TypeError:
                            out = None
                        if out is not None:
                            return out
        # 冷路径：全量校验后计算，给出精确、可区分的错误
        return self._blend_slow(layers, heights)

    def _blend_slow(self, layers, heights):
        float_layers, channels = _check_layers(layers)
        hs = _check_heights(heights)
        if len(float_layers) != len(hs):
            raise InvalidLayerCountError(
                "layers 与 heights 层数不一致：layers=%d, heights=%d"
                % (len(float_layers), len(hs))
            )
        if len(hs) == 1:
            return tuple(float_layers[0])
        weights = _softmax(hs, self._hardness)
        return tuple(
            _fsum(map(mul, weights, col)) for col in zip(*float_layers)
        )
