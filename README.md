# 中文语音助手意图识别与数据质检系统

面向校园/生活类中文语音助手场景的 NLP 项目，覆盖从数据生成、数据质量检查、清洗、意图分类到槽位抽取的完整流程。项目不依赖大型模型，核心分类器使用字符 n-gram + 多项式朴素贝叶斯实现，适合展示算法基础、数据处理能力和工程落地意识。

## 项目亮点

- 构建 8 类中文语音指令意图：课程查询、校园报修、地点导航、设备控制、日程提醒、天气查询、联系人呼叫、音乐控制。
- 实现数据质检规则：重复文本、空文本、缺失标签、未知标签、短文本异常、标签分布不均衡。
- 自研字符 n-gram 朴素贝叶斯分类器，输出 Accuracy、Macro-F1 和各类别 Precision/Recall/F1。
- 规则抽取时间、地点、设备、维修对象、联系人、动作等槽位，可用于后续任务编排。
- 提供命令行预测 Demo、自动化流水线、测试脚本和简历项目描述。

## 快速开始

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py
```

单条预测：

```bash
python -m voice_intent_qc.cli predict "宿舍A的空调坏了需要报修"
```

如果直接从仓库根目录运行模块命令，请先设置：

```bash
set PYTHONPATH=src
```

## 项目结构

```text
smart-voice-intent-qc/
  src/voice_intent_qc/
    dataset.py      # 构造带噪声的中文语音指令数据
    qc.py           # 数据质检与清洗
    model.py        # 字符 n-gram 朴素贝叶斯分类器
    text.py         # 文本归一化、特征与槽位抽取
    cli.py          # 命令行入口
  scripts/run_pipeline.py
  tests/run_tests.py
  docs/resume_snippet.md
```

## 验收结果

已通过 `scripts/run_pipeline.py` 和 `tests/run_tests.py` 验收：

- 原始样例数据：1,444 条，清洗后数据：920 条，移除异常/重复数据 524 条。
- 数据质量评分：42 -> 92，重复文本、空文本、缺失标签、未知标签均已清理。
- 意图识别测试集：Accuracy 1.0000，Macro-F1 1.0000。
- 单条预测示例可抽取意图、置信度和关键槽位，例如 `宿舍A的空调坏了需要报修` -> `repair_report`。

> 说明：仓库内数据为可复现的模拟样例数据，重点展示 NLP 数据处理、模型训练与质检流程。
