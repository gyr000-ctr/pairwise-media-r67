# lightattenuate

## 题面（可直接粘贴）

光源衰减（平方反比 + C1 窗口 + 聚光锥）。约束：衰减与 1/d^2 成比例且与解析式 ≤1e-9；窗口函数在半径处值为 0（≤1e-12）且一阶、二阶导有界（C1 连续，数值校验）；必须实现内外锥的聚光衰减并与解析式 ≤1e-9；能量按球面积分与解析积分 ≤1%；d=0 时钳制到有限值；10 万次求值不超过 200 ms；非法半径与非法锥角顺序可区分报错。 工作目录为仓库内的 lightattenuate/。 验收：cd lightattenuate && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd lightattenuate && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
