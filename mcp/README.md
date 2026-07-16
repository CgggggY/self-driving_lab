# MCP Integration Plan

MCP, Model Context Protocol, can be used as the standard tool-access layer for this project.

Current version keeps tools as local Python modules for learning simplicity. A later version can expose each tool group as an MCP server without changing the Agent responsibilities.

## Proposed MCP Servers

```text
temperature-control-mcp
  - connect_temperature_controller
  - read_current_temperature
  - set_target_temperature
  - wait_until_stable
  - emergency_stop_temperature_control

chi-measurement-mcp
  - check_chi_connection
  - set_chi_parameters
  - run_eis_measurement

eis-analysis-mcp
  - read_eis_file
  - fit_rb
  - calculate_conductivity
  - fit_arrhenius

transition-prediction-mcp
  - predict_transition_interval
  - recommend_next_step

experiment-memory-mcp
  - read_experiment_state
  - update_experiment_state
  - append_measurement_history
  - log_agent_decision

knowledge-rag-mcp
  - retrieve_domain_knowledge
  - rebuild_vector_index
```

## Why MCP Is Useful Here

- Standardizes how LLM agents call tools.
- Separates agent reasoning from hardware execution.
- Makes tools reusable by different agent frameworks.
- Allows permission boundaries for risky hardware operations.
- Makes future migration to external clients or cloud orchestration easier.

## Safety Requirement

Hardware MCP servers must enforce deterministic safety rules. LLM decisions are advisory until safety checks and, when needed, human approval pass.
