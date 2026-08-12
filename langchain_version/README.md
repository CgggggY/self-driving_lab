# LangChain 多 Agent 版本：Phase 2

本目录是原项目的并行学习版本。Phase 2 将温控、测量、数据处理、实验策略、安全审查和报告整理迁移为相互隔离的 LangChain 专业 Agent，同时保留根目录旧版 `agents/`、`tools/`、`workflows/`、`llm/`、`rag/` 和 `main.py`。

## 为什么目录名是 `langchain_version/`

若在仓库根目录创建本地 `langchain/` 包，Python 会优先导入本地目录，从而遮蔽第三方 `langchain`，破坏 `from langchain.agents import create_agent`。因此采用 `langchain_version/` 保证依赖解析正确。

## Phase 2 架构

```text
User
  -> Supervisor Agent (create_agent)
       |-- temperature_control_subagent
       |     -> Temperature Agent (create_agent)
       |          -> five temperature tools
       |-- measurement_subagent
       |     -> Measurement Agent (create_agent)
       |          -> three CHI tools
       |-- data_processing_subagent
       |     -> Data Processing Agent (create_agent)
       |          -> four EIS/data tools
       |-- strategy_subagent
       |     -> Strategy Agent (create_agent)
       |          -> two transition/step tools
       |-- safety_subagent
       |     -> Safety Agent (create_agent)
       |          -> two deterministic safety tools
       `-- report_subagent
             -> Report Agent (create_agent)
                  -> Markdown report tool
```

Supervisor 只拥有六个 Sub-Agent Tools，不直接拥有任何底层实验工具。每个专业 Agent 也只看到自己的原子工具，从而形成清晰的职责与权限边界。

## Agent 与 Tools

| Agent | 可见 Tools |
|---|---|
| Temperature Agent | `connect_temperature_controller`, `read_current_temperature`, `set_target_temperature`, `wait_until_stable`, `emergency_stop_temperature_control` |
| Measurement Agent | `check_chi_connection`, `set_chi_parameters`, `run_eis_measurement` |
| Data Processing Agent | `read_eis_file`, `fit_rb`, `calculate_conductivity`, `fit_arrhenius` |
| Strategy Agent | `predict_transition_interval`, `recommend_next_step` |
| Safety Agent | `check_temperature_limits`, `check_cooling_step` |
| Report Agent | `generate_experiment_report` |
| Supervisor | 六个对应的 `*_subagent` 工具 |

Measurement、Data Processing、Strategy 和 Report Tools 采用薄适配层复用根目录现有确定性函数。Agent 负责推理与选择，旧版函数负责测量仿真、科学计算或文件生成。Temperature Tools 延续 Phase 1 的独立实现和执行层安全校验。

## Nested ReAct 与上下文隔离

Supervisor 和每个专业 Agent 都通过 `create_agent()` 创建。LangChain 运行时负责循环：

```text
LLM -> tool_call -> ToolMessage -> LLM -> next tool_call / final answer
```

Supervisor 根据用户目标和已返回结果动态决定下一个 Sub-Agent，Python 中没有写死 Agent 调用顺序。子 Agent 在独立 messages 上下文中完成本领域 ReAct，Wrapper 只把子 Agent 的 final response 返回给 Supervisor。

Phase 2 尚未定义结构化 `LabState`。跨 Agent 数据通过 Supervisor 当前 messages 中的 ToolMessage 和下一次显式 query 传递，例如：

```text
Measurement final: file_path=...
  -> Supervisor ToolMessage
  -> data_processing_subagent(query="Analyze file_path=..., thickness=..., area=...")
```

`--trace` 可以分别查看 Supervisor 与每个实际被调用子 Agent 的消息边界。

仓库中的 smoke tests 使用可控的 tool-calling 测试模型驱动真实 `create_agent()` runtime，因此无需在线 API 也能验证消息循环和工具隔离；它只存在于测试目录，不是产品运行时的 fake LLM fallback。

## 真实性与安全边界

- Temperature 和 CHI 当前都只实现 simulation mode；hardware mode 明确抛出 `NotImplementedError`，不能宣称已接入真机闭环。
- Measurement simulation 会生成确定性的、可供现有 Rb 算法读取的 EIS fixture，并在结果中明确标记。
- `set_target_temperature` 自身仍从 `configs/safety_limits.json` 执行 Python 安全校验。Safety Agent 的审查结果不能绕过执行 Tool 的最终约束。
- Strategy Tool 返回的 `GBDT_quantile_placeholder` 是基于曲线梯度、曲率和形状特征的 Phase 2 启发式 demo predictor，不是已经加载或训练完成的真实 GBDT 分位数模型。未来可替换工具内部实现而保持 Agent 接口不变。
- Report Agent 不使用 RAG，只整理 Supervisor 显式提供的实际结果，并区分 simulation、确定性计算和 heuristic prediction。

## 安装与配置

从仓库根目录安装本目录的独立依赖：

```powershell
python -m pip install -r langchain_version/requirements.txt
```

设置环境变量，不要把真实 key 写入代码或提交到仓库：

```powershell
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_BASE_URL="https://api.openai.com/v1"
$env:OPENAI_MODEL="gpt-4.1-mini"
$env:LAB_SIMULATION_MODE="true"
```

兼容 OpenAI 接口的其他服务也可通过 `OPENAI_BASE_URL` 和 `OPENAI_MODEL` 配置，但模型必须支持 tool calling。缺少 API key 时程序明确报错，不使用关键词规则伪装 LLM。

## 运行

运行覆盖主要链路的默认多 Agent demo：

```powershell
python -m langchain_version.main
```

显示 Supervisor 与所有实际被调用专业 Agent 的消息轨迹：

```powershell
python -m langchain_version.main --trace
```

传入任意任务：

```powershell
python -m langchain_version.main "Review whether a target of 500 K is safe."
```

Trace 结构示例：

```text
=== Supervisor Messages ===
HumanMessage
AIMessage(tool_call: safety_subagent)
ToolMessage
AIMessage(tool_call: temperature_control_subagent)
...

=== Safety Agent Messages (run 1) ===
HumanMessage
AIMessage(tool_call: check_temperature_limits)
ToolMessage
AIMessage(final)

=== Temperature Agent Messages (run 1) ===
...
```

本次未调用的 Agent 不输出空 trace。

## 当前范围

Phase 2 聚焦 Multi-Agent delegation、Sub-Agent-as-Tool、Nested ReAct 和 context isolation。尚未加入 RAG、HITL/interrupt、MCP、Checkpointer、Store、Long-term Memory、自定义复杂 LabState、强化学习或真实硬件接入。
