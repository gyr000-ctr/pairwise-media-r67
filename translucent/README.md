# translucent

## 题面（可直接粘贴）

半透明深度剥离合成。约束：多层按从前到后 over 合成且与解析式 ≤1e-12；剥离层数可配，层数不足时残差能量可报告（≤1%）；同一像素多次合成为确定；alpha=0 层不改变结果（≤1e-12）；100 万像素不超过 700 ms；非法层数可区分报错。 工作目录为仓库内的 translucent/。 验收：cd translucent && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd translucent && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
