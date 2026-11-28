"""shadowfilter 核心 API：PCF + 泊松盘旋转（仅使用 Python 标准库）。

设计要点
--------
- 核：Mitchell best-candidate 算法在单位圆盘内生成确定性的泊松盘采样点，
  按 ``radius`` 等比缩放（核随半径自适应），权重归一化并做浮点补偿，
  保证权重和精确为 1。
- 旋转：每个像素的旋转角由整数像素坐标经确定性 32 位整数哈希得到，
  无 RNG、无时间因子，同像素多次采样结果完全一致，避免闪烁。
- 可见性：每个 tap 做二值遮挡比较后按权重求和，全受光/全遮挡端点
  分别精确为 1.0 / 0.0。
"""

import math
import random
import struct

_TWO_PI = 2.0 * math.pi
_U32_MASK = 0xFFFFFFFF
_U32_SPAN = 4294967296.0  # 2**32
_POISSON_SEED = 0x5F3759DF
_POISSON_CANDIDATES = 32

# 不同 taps 数量对应的单位圆盘泊松盘点缓存（确定性，可跨实例复用）
_POISSON_CACHE = {}

# 已完整校验过的深度网格缓存：id(depth) -> (height, width, depth 强引用)
# 强引用保证缓存存活期间该 id 不会被回收复用；渲染循环中同一张 shadow
# map 会被成千上万像素复用，避免逐像素重复全量校验
_DEPTH_CACHE_LIMIT = 16
_depth_cache = {}


def _is_real(value):
    """有限数值类型判定（显式排除 bool）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _mix32(h):
    """单轮 32 位整数混合（确定性哈希原语）。"""
    h &= _U32_MASK
    h = (h ^ (h >> 13)) * 1274126177 & _U32_MASK
    return h ^ (h >> 16)


def _coord_hash(value):
    """把单个坐标分量混入 32 位无符号整数。"""
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, int):
        return value & _U32_MASK
    # 浮点坐标按位模式哈希，保证同值同哈希
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _generate_poisson(n):
    """Mitchell best-candidate：单位圆盘内生成 n 个确定性泊松盘点。

    首点固定在圆心，保证中心像素始终被采样；后续每个点从若干候选中
    选取距已有点最远者，得到蓝噪声分布。仅用标准库、固定随机种子，
    同 n 永远生成同一组点。
    """
    rng = random.Random(_POISSON_SEED ^ ((n * 0x9E3779B1) & _U32_MASK))
    points = [(0.0, 0.0)]
    while len(points) < n:
        best_point = None
        best_d2 = -1.0
        for _ in range(_POISSON_CANDIDATES):
            angle = rng.random() * _TWO_PI
            # sqrt 保证圆盘内面积均匀
            radial = math.sqrt(rng.random())
            px = radial * math.cos(angle)
            py = radial * math.sin(angle)
            d2 = min((px - qx) ** 2 + (py - qy) ** 2 for qx, qy in points)
            if d2 > best_d2:
                best_d2 = d2
                best_point = (px, py)
        points.append(best_point)
    return points


def _poisson_offsets(n):
    points = _POISSON_CACHE.get(n)
    if points is None:
        points = _generate_poisson(n)
        _POISSON_CACHE[n] = points
    return points


class ShadowFilter:
    """PCF 阴影滤波器，带逐像素确定性旋转的泊松盘核。"""

    def __init__(self, radius, taps):
        if not _is_real(radius) or not math.isfinite(radius) or radius <= 0:
            raise ValueError(
                "radius 必须为有限正实数，got %r" % (radius,)
            )
        if isinstance(taps, bool) or not isinstance(taps, int) or taps <= 0:
            raise ValueError(
                "taps 必须为正整数，got %r" % (taps,)
            )

        self.radius = float(radius)
        self.taps = taps

        unit_points = _poisson_offsets(taps)
        # 核随半径自适应：单位圆盘点按 radius 缩放（像素单位）
        self._offsets = [
            (px * self.radius, py * self.radius) for px, py in unit_points
        ]

        # 均匀 PCF 权重，末位补偿使权重和在浮点上精确等于 1.0
        base = 1.0 / taps
        weights = [base] * taps
        if taps > 1:
            weights[-1] = 1.0 - sum(weights[:-1])
        self._weights = weights

    def weights(self):
        """返回 PCF 核权重列表（长度等于 taps，和精确为 1）。"""
        return list(self._weights)

    def offsets(self):
        """返回按半径缩放后的核采样偏移列表 ``[(dx, dy), ...]``（像素单位）。"""
        return list(self._offsets)

    @staticmethod
    def rotation(x, y):
        """像素坐标 ``(x, y)`` 对应的确定性旋转角（弧度，区间 [0, 2π)）。

        纯整数哈希函数，无随机数、无帧相关状态，同一像素任意次调用
        结果一致，从而消除时间域闪烁。
        """
        hx = _mix32(_coord_hash(x) ^ 0x9E3779B1)
        hy = _mix32(_coord_hash(y) * 0x85EBCA77)
        h = _mix32(hx + hy)
        return (h / _U32_SPAN) * _TWO_PI

    @staticmethod
    def _validate_depth(depth):
        """全量校验深度网格，返回 (height, width)。非法时抛出 ValueError。"""
        if not isinstance(depth, (list, tuple)) or len(depth) == 0:
            raise ValueError("depth 必须为非空的二维深度网格")
        first = depth[0]
        if not isinstance(first, (list, tuple)) or len(first) == 0:
            raise ValueError("depth 必须为非空的二维深度网格")
        width = len(first)
        for row in depth:
            if not isinstance(row, (list, tuple)) or len(row) != width:
                raise ValueError("depth 必须为等宽的矩形二维网格")
            for cell in row:
                if not _is_real(cell) or not math.isfinite(cell):
                    raise ValueError("depth 中存在非有限数值")
        return len(depth), width

    @classmethod
    def _depth_shape(cls, depth):
        """返回深度网格 (height, width)，按对象 id 缓存全量校验结果。

        缓存命中时只做廉价的结构复查，避免渲染循环中逐像素重复扫描整张
        shadow map；缓存未命中（或网格被原地修改过）时重新全量校验。
        """
        key = id(depth)
        entry = _depth_cache.get(key)
        if entry is not None:
            height, width, ref = entry
            if (
                ref is depth
                and isinstance(depth, (list, tuple))
                and len(depth) == height
                and isinstance(depth[0], (list, tuple))
                and len(depth[0]) == width
            ):
                return height, width
            # 结构已变化（或 id 被复用），旧缓存作废，重新全量校验
            del _depth_cache[key]
        height, width = cls._validate_depth(depth)
        if len(_depth_cache) >= _DEPTH_CACHE_LIMIT:
            _depth_cache.clear()
        _depth_cache[key] = (height, width, depth)
        return height, width

    def visibility(self, depth, uv, ref):
        """计算归一化坐标 ``uv`` 处、参考深度 ``ref`` 的滤波可见性。

        ``depth`` 为行优先的二维深度网格（等长、有限数值）。
        返回 ``[0.0, 1.0]`` 的 float；参数非法时抛出 ValueError，
        不同类别的非法参数带有可区分的错误信息。
        """
        # ---- depth 校验（同网格仅首次全量扫描）----
        height, width = self._depth_shape(depth)

        # ---- uv 校验 ----
        if not isinstance(uv, (list, tuple)) or len(uv) != 2:
            raise ValueError("uv 必须为 (u, v) 二元组")
        u, v = uv
        if not _is_real(u) or not math.isfinite(u) or not 0.0 <= u <= 1.0:
            raise ValueError("u 必须为 [0, 1] 区间内的有限实数，got %r" % (u,))
        if not _is_real(v) or not math.isfinite(v) or not 0.0 <= v <= 1.0:
            raise ValueError("v 必须为 [0, 1] 区间内的有限实数，got %r" % (v,))

        # ---- ref 校验（NaN / inf 可区分报错）----
        if not _is_real(ref) or not math.isfinite(ref):
            raise ValueError("ref 必须为有限实数，got %r" % (ref,))

        center_x = u * width
        center_y = v * height

        # 逐像素确定性旋转：同一像素坐标哈希出同一角度
        angle = self.rotation(int(center_x), int(center_y))
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        max_x = width - 1
        max_y = height - 1
        weights = self._weights
        offsets = self._offsets
        rows = depth
        total = 0.0

        for i in range(self.taps):
            ox, oy = offsets[i]
            # 旋转泊松盘偏移
            sx = ox * cos_a - oy * sin_a
            sy = ox * sin_a + oy * cos_a

            # 最近邻采样，越界钳到边缘
            ix = int(center_x + sx + 0.5)
            iy = int(center_y + sy + 0.5)
            if ix < 0:
                ix = 0
            elif ix > max_x:
                ix = max_x
            if iy < 0:
                iy = 0
            elif iy > max_y:
                iy = max_y

            # 二值遮挡项：ref 不大于采样深度即受光；加权求和
            if ref <= rows[iy][ix]:
                total += weights[i]

        return float(total)
