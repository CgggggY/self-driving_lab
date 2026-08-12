# LangChain 多 Agent 版本：Phase 3

本目录是在不改动旧版平台的前提下新增的 LangChain/LangGraph 学习实现。Phase 3 保留 Phase 2 的动态多 Agent 层级，并补充 Checkpointer、Store、Memory Agent、Human-in-the-loop（HITL）和真实 MCP 进程通信。

## 核心架构

```text
User
  |
  v
Supervisor Agent (create_agent)
  |-- SQLite Checkpointer
  |     `-- thread-scoped short-term persistence
  |-- HumanInTheLoopMiddleware
  |     `-- interrupt / approve / reject / edit / resume
  |-- Temperature / Measurement / Data / Strategy / Safety / Report Agents
  |     `-- each Specialist create_agent -> isolated atomic tools
  |-- Memory Agent
  |     `-- ToolRuntime.store -> shared InMemoryStore
  `-- External Knowledge Agent
        `-- MCP adapter -> stdio -> FastMCP demo server
```

调用层级始终是：

```text
User -> Supervisor create_agent -> Specialist as Tool
     -> Specialist create_agent -> Atomic Tools
```

Supervisor 只拥有高层 `*_subagent` 工具，不直接拥有实验原子工具。它根据当前用户目标和已有 `ToolMessage` 动态选择所需 specialist；Python 中没有写死固定实验工作流。原则是：**Only call specialists necessary to satisfy the current user goal.**

## Specialist 与工具边界

| Specialist | 可见能力 |
|---|---|
| Temperature Agent | 连接、读温度、设定目标、等待稳定、紧急停止 |
| Measurement Agent | 检查 CHI、配置 EIS、执行测量 |
| Data Processing Agent | 读取 EIS、拟合 Rb、计算电导率、Arrhenius 拟合 |
| Strategy Agent | 相变区间预测、下一温度步长建议 |
| Safety Agent | 温度范围、降温步长检查 |
| Report Agent | 基于已提供事实生成 Markdown 报告 |
| Memory Agent | 保存、精确读取、按样品列出 Store memory |
| External Knowledge Agent | 调用由外部 MCP 进程提供的样品目录和仪器手册工具 |

每个 specialist 都是独立 `create_agent()`，只绑定本领域工具。其内部保留真实的 ReAct 循环：

```text
LLM -> tool_call -> ToolMessage -> LLM -> next tool_call / final answer
```

## 三类状态与外部能力

### Checkpointer：同一 thread 的短期上下文

`runtime/persistence.py` 使用 `SqliteSaver` 将 Supervisor conversation state 保存到 `runtime/checkpoints.sqlite`。调用必须提供：

```python
config = {"configurable": {"thread_id": "experiment-001"}}
```

同一 `thread_id` 能在后续 invocation，乃至重新启动 Python 后，继续读取该 thread 的消息状态；不同 `thread_id` 不共享这些短期消息。生成的 SQLite 文件不会提交到 Git。

### Store：跨 thread 的应用记忆

Memory Agent 的三个工具通过注入的 `ToolRuntime.store` 访问 LangGraph Store：

- `save_sample_memory`
- `get_sample_memory`
- `search_sample_memories`

namespace 为 `("samples", sample_id)`。当前使用 `InMemoryStore`，在共享同一 Store 实例的前提下可以跨 thread，但**不能跨 Python 进程重启持久化**。生产部署应替换为持久 Store 后端。当前 Store 未配置 embeddings，因此 `search_sample_memories` 是 namespace 下的列表检索，不宣称语义向量检索。

### MCP：访问另一进程提供的能力

`mcp/server.py` 是独立 FastMCP stdio server，`mcp/client.py` 使用 `MultiServerMCPClient.get_tools()` 发现并转换 MCP tools，未手工复制工具 schema。External Knowledge Agent 再基于这些 MCP-adapted tools 执行 ReAct。

当前 MCP 数据只是明确标注来源的静态演示数据，不是真实厂商数据库。

```text
Store / Memory = Agent 应用自身保留的实验事实
MCP            = 访问另一进程或服务所托管能力的互操作协议
```

例如，“上周对 YSZ-001 观察到了什么？”应走 Memory/Store；“外部样品目录如何描述 YSZ-8？”应走 MCP。

## HITL 与恢复

Supervisor 可选启用官方 `HumanInTheLoopMiddleware`。当前 demo policy 在执行以下高层调用前中断：

- `temperature_control_subagent`：允许 approve、edit、reject
- `measurement_subagent`：允许 approve、reject

状态恢复链路为：

```text
LLM proposes subagent tool
-> HITL middleware interrupts before execution
-> Checkpointer saves state
-> human decision
-> Command(resume={"decisions": [...]}) with the same thread_id
-> graph continues from the saved state
```

这是按高层 subagent 名称拦截的粗粒度演示策略，不是生产级权限系统。若未来要区分 `read_temperature` 与 `set_temperature`，应增加 lower-level action policy 或自定义 middleware。HITL 必须配合 Checkpointer 使用。

## 目录

```text
langchain_version/
|-- agents/                 # Supervisor 与八类 specialist builders
|-- tools/                  # 原子实验工具及 Store memory tools
|-- runtime/
|   |-- persistence.py      # sync/async SQLite Checkpointer + shared Store
|   `-- context.py          # 最小 LabContext 示例
|-- mcp/
|   |-- server.py           # 独立 FastMCP stdio demo server
|   `-- client.py           # MCP tool discovery 与 External Agent builder
|-- demos/
|   |-- memory_demo.py
|   |-- hitl_demo.py
|   `-- mcp_demo.py
|-- tests/                  # Phase 2 regression + Phase 3 runtime tests
|-- model.py                # OpenAI-compatible model configuration
`-- main.py                 # 普通持久化 Supervisor CLI
```

目录名没有使用 `langchain/`，因为本地同名包会遮蔽第三方 `langchain` 依赖。

## 安装与配置

在仓库根目录执行：

```powershell
python -m pip install -r langchain_version/requirements.txt
```

设置模型环境变量，真实 key 不应写入代码或提交：

```powershell
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_BASE_URL="https://api.openai.com/v1"
$env:OPENAI_MODEL="gpt-4.1-mini"
$env:LAB_SIMULATION_MODE="true"
```

模型必须支持 tool calling。未配置 API key 时程序会明确报错，不使用关键词路由或规则脚本伪装 LLM。

## 运行示例

普通 Supervisor conversation，并持久化到指定 thread：

```powershell
python -m langchain_version.main "Set and stabilize temperature at 260 K." --thread-id experiment-001
python -m langchain_version.main "What did we just do?" --thread-id experiment-001
python -m langchain_version.main "What did another thread do?" --thread-id experiment-002
```

显示 Supervisor 和实际被调用 specialist 的消息轨迹：

```powershell
python -m langchain_version.main "Review whether 500 K is safe." --thread-id safety-001 --trace
```

Store 跨 thread demo（两个 thread 必须处于同一 Python 进程，才能共享当前 `InMemoryStore`）：

```powershell
python -m langchain_version.demos.memory_demo
```

HITL approve/reject 与 checkpoint resume：

```powershell
python -m langchain_version.demos.hitl_demo --thread-id hitl-approve-001 --decision approve
python -m langchain_version.demos.hitl_demo --thread-id hitl-reject-001 --decision reject
```

真实 stdio MCP discovery 与调用链：

```powershell
python -m langchain_version.demos.mcp_demo
```

MCP server 也可单独启动以观察其 stdio 服务：

```powershell
python -m langchain_version.mcp.server
```

## 测试

测试模型只用于离线、确定性验证真实 `create_agent()` 消息循环，不进入产品运行路径：

```powershell
python -m unittest discover -s langchain_version/tests -v
```

覆盖内容包括：Phase 2 工具隔离、Nested ReAct、minimal delegation 和安全回归；Phase 3 SQLite thread 恢复、Store 跨 thread、HITL interrupt/approve/reject/resume，以及 MCP server/tool discovery/Agent trace。

## 真实性边界

- 温控和 CHI 仍是 simulation mode；hardware mode 未接入真机。
- `GBDT_quantile_placeholder` 是启发式接口占位，不是已训练的 GBDT 模型。
- `InMemoryStore` 不跨进程持久化，也未启用向量语义搜索。
- MCP server 是真实独立进程和真实协议调用，但其内容是静态 demo 数据。
- HITL 是高层工具级 demo policy，不是生产级精细权限控制。
- Report Agent 只基于显式输入整理事实；当前 LangChain 版本没有伪称已接入完整论文 RAG。

需要牢记：**Checkpointer != Store，Store != MCP，Memory != Checkpointer alone，HITL depends on persistence，MCP is an interoperability protocol。**
