# LangChain 多 Agent 版本：Phase 1

本目录是原项目的并行学习版本，只实现最小可运行的温控闭环：Supervisor、Temperature Agent 和 Temperature Tools。根目录原有的 `agents/`、`tools/`、`workflows/`、`llm/`、`rag/` 和 `main.py` 均保留不动。

## 为什么目录名是 `langchain_version/`

如果在仓库根目录创建本地 `langchain/` 包，Python 从仓库根目录运行时会优先导入本地目录，从而遮蔽第三方 `langchain` 包，导致 `from langchain.agents import create_agent` 无法解析。为保证依赖导入正确，本项目采用需求允许的 `langchain_version/`。

## 架构

```text
User
  -> Supervisor (create_agent)
       -> temperature_control_subagent (LangChain Tool)
            -> Temperature Agent (create_agent, isolated messages)
                 -> connect_temperature_controller
                 -> read_current_temperature
                 -> set_target_temperature
                 -> wait_until_stable
                 -> emergency_stop_temperature_control
```

Supervisor 只看得到 `temperature_control_subagent`。Temperature Agent 只看得到五个温控工具。Supervisor 不持有底层温控工具，因此职责、工具权限和消息上下文保持分离。

## 与旧版的区别

旧版通过自定义 `BaseAgent`、`ToolRegistry` 和手工 JSON 决策组织流程，适合展示项目概念，但 Agent 循环主要由应用代码维护。新版直接使用 LangChain v1 的 `create_agent()`：模型产生 tool call，运行时执行工具并生成 `ToolMessage`，工具结果重新进入模型上下文；模型可以继续调用工具，直到输出 final answer。

这里没有手工解析 `tool_calls`，也没有用关键词规则冒充 LLM。缺少 API key 时程序会明确报错。

## ReAct 与上下文隔离

Temperature Agent 会根据任务和每一次工具结果动态决定下一步。比如“连接、设置 260 K、等待稳定”通常形成：

```text
LLM -> connect -> ToolMessage -> LLM -> set target -> ToolMessage
    -> LLM -> wait stable -> ToolMessage -> LLM final
```

这个顺序没有写死在 Python 工作流中。Supervisor 调用子 Agent 时只传入一条完整任务，子 Agent 在自己的消息状态中工作，最终只把最后回答返回给 Supervisor。默认情况下，两层 Agent 的 message state 不共享，这正是 subagent-as-tool 模式的 context isolation。

## 为什么安全校验在 Tool 层

Prompt 只能约束模型行为，不能构成设备安全边界。`set_target_temperature` 每次都会读取根目录 `configs/safety_limits.json`，在 Python 中确定性检查目标温度。即使 LLM 请求越界温度，工具仍返回 `accepted: false`，不会更新目标。

当前温控工具只实现 simulation mode：

- `LAB_SIMULATION_MODE=true` 时不访问真实硬件。
- hardware mode 尚未实现，会明确抛出 `NotImplementedError`。
- 本阶段不能宣称已经完成真机闭环。

## 安装与配置

建议从仓库根目录创建独立虚拟环境后安装：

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

兼容 OpenAI 接口的其他服务也可以通过 `OPENAI_BASE_URL` 和 `OPENAI_MODEL` 配置，但所选模型必须支持 tool calling。

## 运行

从仓库根目录运行默认任务：

```powershell
python -m langchain_version.main
```

查看 Supervisor 与 Temperature Agent 各自的完整消息边界：

```powershell
python -m langchain_version.main --trace
```

也可以传入自定义任务：

```powershell
python -m langchain_version.main "Set target temperature to 500 K and explain the result."
```

## 当前范围

本目录仅为 Phase 1。尚未迁移或加入 Measurement、Analysis、Strategy、Safety Agent、HITL、Memory、RAG、MCP。安全校验目前是 Temperature Tool 自身的确定性边界，不是独立 Safety Agent。
