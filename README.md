# Multi-Agents Self-Driving Lab

面向“AI 辅助低温电导率测量”的多 Agent 自驱动实验室框架。

本项目不是简单把原来的自动化脚本拆成函数，而是将原有温控、CHI 测量、EIS 数据处理、相变区间预测和报告生成能力，重构为一个 **LLM 主导、Tools 执行、RAG 增强、Human-in-the-loop 约束** 的多 Agent 实验平台原型。

当前版本优先用于架构展示、面试讲述和后续开发学习。它保留了仿真模式，不会直接操作真实硬件。

## 项目定位

旧版本平台更接近固定流程自动化：

```text
设定温度 -> 等待稳定 -> 操作 CHI -> 保存数据 -> 拟合分析 -> 生成结果
```

本项目希望升级为 LLM-native 的闭环实验系统：

```text
实验目标
-> 主 Agent 规划
-> 温控 Agent 控温
-> 测量 Agent 采集 EIS
-> 数据处理 Agent 提取 Rb/电导率
-> 策略 Agent 预测相变区间并推荐步长
-> Safety Agent 审查风险
-> 报告 Agent 生成专业报告
-> Memory 记录全过程
-> 下一轮实验决策
```

核心闭环：

```text
测量 -> 分析 -> 预测 -> 决策 -> 调整下一轮测量
```

## 为什么是 LLM 驱动

本项目中的 Agent 不是普通函数调用器。每个 Agent 都包含：

- `agents.md`：角色、目标、推理流程、安全约束
- `skills.md`：专业能力描述
- `tools.md`：可调用工具列表
- LLM 决策：根据任务、上下文、RAG 检索结果和工具输出生成结构化 JSON 决策
- Tools 执行：仅执行确定性、可验证的动作

也就是说：

```text
LLM 负责理解、规划、判断、解释
Tools 负责串口控制、文件读取、拟合计算、报告写入等确定性动作
Safety/Human-in-the-loop 负责约束高风险操作
```

API key 位置见 `.env.example`：

```text
OPENAI_API_KEY=replace-with-your-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4.1-mini
```

没有 API key 时，系统会使用离线 demo 决策，便于学习项目结构。

## 组成架构

```text
multi-agents_self-driving_lab/
├── agents/
│   ├── orchestrator/
│   ├── temperature_agent/
│   ├── measurement_agent/
│   ├── data_processing_agent/
│   ├── strategy_agent/
│   ├── report_agent/
│   └── safety_agent/
├── tools/
│   ├── temperature_tools.py
│   ├── chi_measurement_tools.py
│   ├── eis_processing_tools.py
│   ├── transition_prediction_tools.py
│   ├── report_tools.py
│   ├── human_tools.py
│   └── memory_tools.py
├── rag/
│   ├── documents/
│   ├── vector_store.py
│   └── build_index.py
├── memory/
│   ├── experiment_state.json
│   ├── measurement_history.json
│   └── agent_logs.jsonl
├── workflows/
│   └── simple_workflow.py
├── web/
│   ├── app.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── app.js
│       └── style.css
├── mcp/
│   └── README.md
├── configs/
│   ├── experiment_config.json
│   └── safety_limits.json
├── llm/
│   └── llm_client.py
└── main.py
```

## Agent 说明

### Orchestrator Agent

主 Agent，负责理解实验目标、规划流程、调度子 Agent 和决定下一步实验动作。

它不直接控制硬件，而是调用专业 Agent 和 tools。

### Temperature Control Agent

负责低温系统控制，包括：

- 连接温控器
- 设置目标温度
- 读取当前温度
- 判断温度稳定性
- 处理超时、过冲、串口异常

旧脚本中的串口控温逻辑会逐步迁移到 `temperature_tools.py`。

### Measurement Agent

负责 CHI 电化学工作站自动测量，包括：

- 检查 CHI 状态
- 设置 EIS 高频、低频、初始电压
- 触发测量
- 保存 EIS 文件

旧版本中 PyAutoGUI + OpenCV 模板匹配的固定脚本，会封装为 CHI measurement tools。

### Data Processing Agent

负责 EIS 数据分析，包括：

- 读取 `Freq / Zreal / Zimag`
- 滤波与异常点剔除
- Rb 拟合
- 电导率计算
- Arrhenius 拟合
- 数据质量判断

它不只是调用拟合函数，还要判断拟合是否可靠、是否需要重复测量。

### Strategy Agent

负责 AI 策略决策，是项目中最能体现 AI-assisted 的部分。

功能包括：

- 提取温度-电导率曲线特征
- 调用 GBDT 分位回归模型预测相变区间
- 输出 `[lower, center, upper]`
- 估计置信度
- 推荐粗测、精测、重复测量或人工确认

当前 `transition_prediction_tools.py` 先放置了 GBDT 分位模型接口和 demo 逻辑，后续可替换为真实训练好的模型。

### Safety Agent

负责安全和质检：

- 温度范围检查
- 最大步长检查
- 低置信预测拦截
- 拟合失败拦截
- 硬件操作人工确认
- 紧急停止建议

### Report Agent

负责生成专业报告：

- 实验过程总结
- Rb、电导率、Arrhenius 结果解释
- 相变区间预测解释
- 数据质量和不确定性说明
- 调用 RAG 知识库增强专业性

## Tools 设计

原来的固定脚本不会废弃，而是转换为 tools。

示例：

```text
auto_control/temp_controller.py
-> tools/temperature_tools.py

auto_control/run_chi.py
auto_control/open_CHI.py
auto_control/chi_parameter_setter.py
-> tools/chi_measurement_tools.py

specific_conductance/data_processing.py
specific_conductance/rb_fitting.py
specific_conductance/conductivity.py
-> tools/eis_processing_tools.py

GBDT 相变区间预测模型
-> tools/transition_prediction_tools.py

报告和图片生成模块
-> tools/report_tools.py
```

这样做的好处是：

- Agent 可以选择工具，但不能绕过安全约束
- 工具是确定性的，可测试、可复现
- LLM 负责判断，工具负责执行

## MCP 扩展计划

当前版本为了便于学习，tools 以本地 Python 模块形式存在。后续可以将这些 tools 暴露为 MCP Server：

```text
temperature-control-mcp
chi-measurement-mcp
eis-analysis-mcp
transition-prediction-mcp
experiment-memory-mcp
knowledge-rag-mcp
```

MCP 的作用是统一 Agent 调用工具、知识库和实验设备的协议。项目中的 MCP 规划见：

```text
mcp/README.md
```

硬件相关 MCP 必须内置安全校验，LLM 只能提出动作建议，不能绕过温度限制、人工确认和紧急停止规则。

## RAG 知识库

项目包含一个本地向量数据库框架：

```text
rag/documents/
-> 文档切分
-> 向量化
-> 本地 vector_index.pkl
-> Agent 检索专业知识
```

当前示例资料包括：

- EIS 与 Rb 拟合说明
- GBDT 分位相变区间预测说明
- 实验安全说明

后续可以加入：

- CHI660E 用户手册
- 低温系统说明书
- EIS 分析论文
- Arrhenius 理论资料
- 历史实验报告
- 项目答辩文档

报告 Agent 在生成报告时，可以先检索相关知识，再结合实验结果输出更专业、可追溯的解释。

## Human-in-the-loop

真实实验系统不能让 LLM 自由控制硬件。本项目保留人工确认机制：

```text
request_human_approval(reason, proposed_action, risk_level)
```

触发场景包括：

- 硬件真实执行
- 温度接近安全边界
- GBDT 置信度低
- 数据拟合失败
- CHI 自动化多次失败
- Safety Agent 判断风险较高

## 为什么当前不用 LangGraph

当前版本刻意使用简单顺序编排：

```text
workflows/simple_workflow.py
```

原因是先帮助理解 Agent、tools、RAG、memory 和 human approval 的基本关系。

后续可以升级为 LangGraph：

```text
INIT -> PLAN -> TEMPERATURE -> MEASURE -> ANALYZE -> PREDICT -> SAFETY -> REPORT
```

## 运行 demo

安装依赖：

```powershell
pip install -r requirements.txt
```

运行：

```powershell
python main.py
```

默认是仿真模式：

```text
LAB_SIMULATION_MODE=true
```

它会执行一个简化的多 Agent demo：

1. Orchestrator 规划
2. Temperature Agent 准备温控
3. Measurement Agent 生成模拟 EIS 文件
4. Data Processing tools 拟合 Rb 和电导率
5. Strategy Agent 调用相变区间预测
6. Report Agent 输出 Markdown 报告

报告会生成在：

```text
memory/report.md
```

## 启动网页端

网页端是一个多 Agent 实验控制台，用于展示实验目标、Agent 决策链路、工具调用、RAG 检索、相变区间预测和报告预览。

启动：

```powershell
python web/app.py
```

访问：

```text
http://127.0.0.1:7860
```

当前网页端仍然运行在仿真模式下，不会直接操作真实硬件。真实硬件接入前，需要将 `tools/temperature_tools.py` 与 `tools/chi_measurement_tools.py` 中的 hardware mode 绑定到原有温控和 CHI 自动化脚本，并保留 Safety Agent 与 Human-in-the-loop 校验。

## 面试讲述建议

可以这样介绍：

> 我们将原先固定脚本式的低温电导率测量平台，重构为一个 LLM 驱动的多 Agent 自驱动实验室框架。系统中主 Agent 负责实验规划和调度，温控 Agent 负责低温系统控制，测量 Agent 负责 CHI 软件自动测量，数据处理 Agent 负责 EIS 拟合和电导率计算，策略 Agent 基于 GBDT 分位回归预测相变区间并推荐下一步降温策略，报告 Agent 结合 RAG 知识库生成专业报告，Safety Agent 和 Human-in-the-loop 机制负责硬件安全和低置信度决策拦截。
>
> 原有代码中的串口控制、PyAutoGUI 自动测量、Rb 拟合、Arrhenius 分析等固定脚本，被封装成可验证的 tools；LLM 不直接操作硬件，而是在专业提示词、实验 Memory 和 RAG 知识库支持下进行规划、判断和解释。这样系统从固定流程自动化升级为具有实验记忆、知识检索、策略反馈和安全约束的智能实验闭环。
