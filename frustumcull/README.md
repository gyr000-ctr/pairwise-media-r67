# frustumcull

## 题面（可直接粘贴）

视锥剔除（层次包围盒遍历 + 保守性）。约束：视锥六个平面由投影矩阵提取，与解析平面 ≤1e-9；必须实现 BVH 层次遍历剔除，结果与逐物体平面测试完全一致（≤1e-12）；剔除必须保守——视锥扩大时可见集合只能增大不能减小（单调性可测）；支持 off-center / 非对称投影矩阵；平面归一化后常数项符号正确；1 万物体不超过 500 ms；非法矩阵可区分报错。 工作目录为仓库内的 frustumcull/。 验收：cd frustumcull && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd frustumcull && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
