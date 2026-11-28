"""lightattenuate 核心实现（仅使用 Python 标准库）。

物理模型
--------
点光源在距离 ``d`` 处的辐照度（强度为 1）按平方反比衰减：

    a(d) = W(d) / d^2

其中 ``W`` 是平滑窗口函数：

* ``d <= R * (1 - smooth)``            ——  ``W = 1``（严格 1/d^2 区域）；
* ``R * (1 - smooth) < d < R``         ——  五次 smootherstep 平滑降到 0；
* ``d >= R``                           ——  ``W = 0``。

于是 ``W(R) = 0``，且 ``W``、``W'``、``W''`` 在全体实数上连续（C2，
强于要求的 C1）；``W'`` 与 ``W''`` 在定义域内均有界。

能量
----
对球体积分：

    E = ∫ a(d) dV = 4π ∫_0^R (W(r) / r^2) r^2 dr = 4π ∫_0^R W(r) dr

窗口为 1 的区域长 ``R(1-s)``，过渡区（平均值为 1/2）长 ``R s``，因此

    E = 4π (R - R s / 2)

存在解析闭式解，无需数值积分。``d = 0`` 处辐照度按约定钳制为有限值 0
（该点为测度零，不影响体积分）。

聚光锥
------
内外锥（角度制式：弧度）之间的衰减因子为解析的余弦斜坡：

    f(θ) = clamp((cosθ - cos(outer)) / (cos(inner) - cos(outer)), 0, 1)

``θ <= inner`` 时 ``f = 1``，``θ >= outer`` 时 ``f = 0``，中间线性过渡。
``attenuate(d, angle)`` 返回 ``a(d) * f(θ)``。

参数校验
--------
非法半径、非法平滑参数、非法距离、非法锥角以及内外锥顺序颠倒均抛出
可区分的异常（均继承自 ``ValueError``，便于通用捕获）。构造时按
半径 → 平滑参数 → 锥参数的顺序校验，确保多个参数同时非法时错误
顺序确定、可区分。
"""

import math

__all__ = [
    "LightAttenuate",
    "SpotLight",
    "LightAttenuateError",
    "InvalidRadiusError",
    "InvalidSmoothnessError",
    "InvalidDistanceError",
    "InvalidConeAngleError",
    "InvalidConeOrderError",
    # 简短别名
    "InvalidRadius",
    "InvalidSmooth",
    "InvalidDistance",
    "InvalidConeAngle",
    "InvalidConeOrder",
]

# 过渡区最小宽度（占半径比例）：保证 smooth 取 0 时窗口仍保持 C1 连续。
_MIN_SMOOTH_FRACTION = 1e-6
_FOUR_PI = 4.0 * math.pi
_HALF_PI = 0.5 * math.pi


# --------------------------------------------------------------------------- #
# 异常类型
# --------------------------------------------------------------------------- #
class LightAttenuateError(ValueError):
    """lightattenuate 所有参数错误的基类（继承 ValueError）。"""


class InvalidRadiusError(LightAttenuateError):
    """半径非法（非有限数或 <= 0）。"""

    def __init__(self, radius):
        super().__init__(f"invalid radius: must be a finite number > 0, got {radius!r}")


class InvalidSmoothnessError(LightAttenuateError):
    """平滑参数非法（超出 [0, 1] 或非有限数）。"""

    def __init__(self, smooth):
        super().__init__(f"invalid smooth: must be a finite number in [0, 1], got {smooth!r}")


class InvalidDistanceError(LightAttenuateError):
    """距离非法（负数或 NaN）。"""

    def __init__(self, dist):
        super().__init__(f"invalid distance: must be a finite number >= 0, got {dist!r}")


class InvalidConeAngleError(LightAttenuateError):
    """锥角非法（越界、NaN 或缺失配对参数）。"""

    def __init__(self, angle, detail="must be a finite number in [0, pi]"):
        super().__init__(f"invalid cone angle ({detail}), got {angle!r}")


class InvalidConeOrderError(InvalidConeAngleError):
    """内外锥顺序非法（inner > outer）——与越界角度错误可区分。"""

    def __init__(self, inner, outer):
        ValueError.__init__(
            self,
            "invalid cone order: inner angle %r must be <= outer angle %r" % (inner, outer),
        )


# 简短别名
InvalidRadius = InvalidRadiusError
InvalidSmooth = InvalidSmoothnessError
InvalidDistance = InvalidDistanceError
InvalidConeAngle = InvalidConeAngleError
InvalidConeOrder = InvalidConeOrderError


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def _window_value(x, plateau, inv_span):
    """给定归一化距离 x = d / R ∈ [0, 1)，计算窗口值。

    采用五次 smootherstep S(t) = 6t^5 - 15t^4 + 10t^3 的补函数：
    在 t=0 与 t=1 处值与一阶、二阶导数均为 0，故整体 C2。
    """
    if x <= plateau:
        return 1.0
    t = (x - plateau) * inv_span
    t2 = t * t
    # 1 - (6 t^5 - 15 t^4 + 10 t^3) = 1 - t^3 (6 t^2 - 15 t + 10)
    return 1.0 - t * t2 * (6.0 * t2 - 15.0 * t + 10.0)


def _to_float(value, exc_type):
    try:
        return float(value)
    except (TypeError, ValueError):
        raise exc_type(value) from None


# --------------------------------------------------------------------------- #
# 主类
# --------------------------------------------------------------------------- #
class LightAttenuate:
    """带平滑窗口的平方反比点光源（可选聚光锥）。"""

    def __init__(self, radius, smooth, inner_angle=None, outer_angle=None, *, inner=None, outer=None):
        # 允许以 inner/outer 关键字传入锥角。
        if inner is not None:
            if inner_angle is not None:
                raise TypeError("inner_angle 与 inner 不能同时指定")
            inner_angle = inner
        if outer is not None:
            if outer_angle is not None:
                raise TypeError("outer_angle 与 outer 不能同时指定")
            outer_angle = outer

        # --- 校验顺序 1：半径 ---
        r = _to_float(radius, InvalidRadiusError)
        if not (r > 0.0) or math.isinf(r):
            raise InvalidRadiusError(radius)

        # --- 校验顺序 2：平滑参数 ---
        s = _to_float(smooth, InvalidSmoothnessError)
        if not (0.0 <= s <= 1.0) or math.isinf(s):
            raise InvalidSmoothnessError(smooth)

        # --- 校验顺序 3：锥角 ---
        if inner_angle is None and outer_angle is None:
            ci = co = None
            ia = oa = None
        elif inner_angle is None or outer_angle is None:
            raise InvalidConeAngleError(
                inner_angle if outer_angle is None else outer_angle,
                detail="inner_angle and outer_angle must be provided together",
            )
        else:
            ia = _to_float(inner_angle, InvalidConeAngleError)
            oa = _to_float(outer_angle, InvalidConeAngleError)
            if not (0.0 <= ia <= math.pi) or not (0.0 < oa <= math.pi):
                raise InvalidConeAngleError(inner_angle if not (0.0 <= ia <= math.pi) else outer_angle)
            if ia > oa:
                raise InvalidConeOrderError(inner_angle, outer_angle)
            ci = math.cos(ia)
            co = math.cos(oa)

        span = s if s >= _MIN_SMOOTH_FRACTION else _MIN_SMOOTH_FRACTION
        self.radius = r
        self.smooth = s
        self.inner_angle = ia
        self.outer_angle = oa
        # 热路径缓存（避免每次求值重复计算）
        self._radius = r
        self._inv_radius = 1.0 / r
        self._span = span
        self._plateau = 1.0 - span
        self._inv_span = 1.0 / span
        self._cos_inner = ci
        self._cos_outer = co

    # ------------------------------------------------------------------ #
    def attenuate(self, dist, angle=None):
        """距离 ``dist`` 处的衰减值；给定 ``angle``（弧度，相对光轴）时叠加聚光锥因子。"""
        d = _to_float(dist, InvalidDistanceError)
        if d != d or d < 0.0:  # NaN 或负数
            raise InvalidDistanceError(dist)
        if d == 0.0:  # 约定：零距离钳制为有限值 0（测度零，不影响体积分）
            return 0.0
        x = d * self._inv_radius
        if x >= 1.0:
            return 0.0
        if x <= self._plateau:
            value = 1.0 / (d * d)
        else:
            value = _window_value(x, self._plateau, self._inv_span) / (d * d)
        if angle is not None:
            value *= self.cone(angle)
        return value

    def window(self, dist):
        """窗口函数 W(dist) ∈ [0, 1]；W(radius) = 0。"""
        d = _to_float(dist, InvalidDistanceError)
        if d != d or d < 0.0:
            raise InvalidDistanceError(dist)
        x = d * self._inv_radius
        if x >= 1.0:
            return 0.0
        return _window_value(x, self._plateau, self._inv_span)

    def energy(self):
        """辐照度在球内的体积分闭式解：4π (R - R·span/2)。"""
        return _FOUR_PI * self._radius * (1.0 - 0.5 * self._span)

    # ------------------------------------------------------------------ #
    def cone(self, angle):
        """相对光轴 ``angle``（弧度）处的聚光锥因子 ∈ [0, 1]；未配置锥时恒为 1。"""
        a = _to_float(angle, InvalidConeAngleError)
        if a != a or not (0.0 <= a <= math.pi):
            raise InvalidConeAngleError(angle, detail="must be a finite number in [0, pi]")
        return self._cone_cos(math.cos(a))

    # 常用别名
    spot = cone

    def cone_cos(self, cos_theta):
        """直接以 ``cos(θ)`` 计算聚光锥因子（供已缓存余弦的调用方使用）。"""
        c = _to_float(cos_theta, InvalidConeAngleError)
        if c != c or not (-1.0 <= c <= 1.0):
            raise InvalidConeAngleError(cos_theta, detail="cos(theta) must be in [-1, 1]")
        return self._cone_cos(c)

    spot_cos = cone_cos

    def _cone_cos(self, cos_theta):
        ci = self._cos_inner
        if ci is None:  # 未配置聚光锥 → 各向同性
            return 1.0
        if cos_theta >= ci:
            return 1.0
        if cos_theta <= self._cos_outer:
            return 0.0
        return (cos_theta - self._cos_outer) / (ci - self._cos_outer)

    def __repr__(self):
        if self._cos_inner is None:
            return "LightAttenuate(radius=%r, smooth=%r)" % (self.radius, self.smooth)
        return "LightAttenuate(radius=%r, smooth=%r, inner_angle=%r, outer_angle=%r)" % (
            self.radius,
            self.smooth,
            self.inner_angle,
            self.outer_angle,
        )


class SpotLight(LightAttenuate):
    """必需内外锥参数的聚光灯光源（等价于带锥参数的 LightAttenuate）。"""

    def __init__(self, radius, smooth, inner_angle, outer_angle, **kwargs):
        super().__init__(radius, smooth, inner_angle, outer_angle, **kwargs)
