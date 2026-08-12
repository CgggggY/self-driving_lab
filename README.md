# Multi-Agents Self-Driving Lab

面向“AI 辅助低温电导率测量”的 LLM 驱动多 Agent 实验室原型。项目把原先固定的温控、CHI 测量、EIS 拟合、相变区间预测和报告流程封装为确定性 Tools，由 Supervisor 与专业 Agent 根据用户目标动态选择和组合。

当前仓库同时保留两个版本：

- 根目录旧版：原始自动化、RAG 框架、Web 展示和仿真工具，保留用于对照与复用。
- `langchain_version/`：Phase 3 主实现，包含 Supervisor/Specialist Nested ReAct、SQLite Checkpointer、LangGraph Store、Memory Agent、HITL 和真实 stdio MCP 集成。

## Phase 3 架构

```text
User
  |
  v
Supervisor Agent
  |-- SQLite Checkpointer -> 同一 thread 的短期状态
  |-- HITL Middleware     -> 中断、审批、拒绝与恢复
  |-- 6 Domain Specialists
  |     `-- isolated Agent -> atomic tools
  |-- Memory Agent        -> shared LangGraph Store
  `-- External Knowledge Agent
        `-- MCP Client -> stdio -> FastMCP Server
```

核心调用层级没有被改成固定 Python workflow：

```text
User -> Supervisor create_agent -> Specialist as Tool
     -> Specialist create_agent -> Atomic Tools
```

Supervisor 遵循 minimal delegation，只调用当前目标真正需要的 specialist。LLM 负责理解、路由、判断和解释；Tools 负责可测试的确定性动作；执行层安全限制和 HITL 约束高风险动作。

## Phase 3 能力

- **Thread persistence**：SQLite Checkpointer 让相同 `thread_id` 在进程重启后继续 conversation state。
- **Cross-thread memory**：Memory Agent 通过 `ToolRuntime.store` 保存与检索样品事实。
- **Human-in-the-loop**：官方 middleware 在温控或测量 subagent 执行前 interrupt，并用同一 thread 的 `Command(resume=...)` 恢复。
- **MCP interoperability**：外部知识 Agent 通过 MCP adapter 发现独立 FastMCP 进程中的工具。
- **Regression coverage**：保留 Phase 2 的工具隔离、Nested ReAct、安全检查和动态 specialist 子集测试。

这里的边界很重要：Checkpointer 是 thread 内短期状态；Store 是应用自己的跨 thread 记忆；MCP 是连接另一进程能力的协议。当前 `InMemoryStore` 不能跨 Python 进程重启持久化，MCP 内容是静态 demo 数据，硬件仍未接入，GBDT 仍是占位接口，HITL 也只是高层工具级演示策略。

## 快速开始

```powershell
python -m pip install -r langchain_version/requirements.txt
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_MODEL="gpt-4.1-mini"
python -m langchain_version.main "Review whether a target of 500 K is safe." --thread-id safety-001 --trace
```

高级能力演示：

```powershell
python -m langchain_version.demos.memory_demo
python -m langchain_version.demos.hitl_demo --thread-id hitl-001 --decision approve
python -m langchain_version.demos.mcp_demo
```

运行测试：

```powershell
python -m unittest discover -s langchain_version/tests -v
```

完整的组成、工作流、运行命令和真实性说明见 [`langchain_version/README.md`](langchain_version/README.md)。

## 旧版入口

旧版 Web 与自动化框架没有被 Phase 3 覆盖或删除，仍可按原入口运行：

```powershell
python main.py
python web/app.py
```

旧版主要用于展示原始项目能力；新的 Agent runtime 开发集中在 `langchain_version/`。
