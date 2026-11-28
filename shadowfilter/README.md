# shadowfilter

## 题面（可直接粘贴）

阴影滤波（PCF + 泊松盘旋转）。约束：PCF 核权重和为 1（≤1e-12）且核按半径自适应；旋转用确定性哈希避免闪烁（同像素多次采样一致）；全遮挡/全受光端点精确（≤1e-12）；滤波后方差随半径增大而下降（单调）；1 万像素不超过 500 ms；非法半径可区分报错。 工作目录为仓库内的 shadowfilter/。 验收：cd shadowfilter && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd shadowfilter && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
