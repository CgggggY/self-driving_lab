const runBtn = document.getElementById("runBtn");
const clearBtn = document.getElementById("clearBtn");
const ragBtn = document.getElementById("ragBtn");
const timeline = document.getElementById("timeline");
const goalInput = document.getElementById("goal");
const simulationMode = document.getElementById("simulationMode");
const runState = document.getElementById("runState");
const llmState = document.getElementById("llmState");
const agentList = document.getElementById("agentList");
const ragInput = document.getElementById("ragInput");
const ragResults = document.getElementById("ragResults");
const reportPreview = document.getElementById("reportPreview");

const intervalMetric = document.getElementById("intervalMetric");
const confidenceMetric = document.getElementById("confidenceMetric");
const rbMetric = document.getElementById("rbMetric");
const sigmaMetric = document.getElementById("sigmaMetric");

const agentNames = {
  orchestrator: "Orchestrator",
  temperature: "Temperature",
  measurement: "Measurement",
  data: "Data Processing",
  strategy: "Strategy",
  report: "Report",
  safety: "Safety"
};

function setState(element, text, className) {
  element.textContent = text;
  element.className = `status-pill ${className}`;
}

function formatNumber(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "--";
  const numeric = Number(value);
  if (Math.abs(numeric) >= 1000 || Math.abs(numeric) < 0.01) {
    return numeric.toExponential(2);
  }
  return numeric.toFixed(digits);
}

async function loadAgents() {
  const response = await fetch("/api/agents");
  const data = await response.json();
  agentList.innerHTML = "";
  Object.keys(data).forEach((key) => {
    const item = document.createElement("div");
    item.className = "agent-chip";
    item.textContent = agentNames[key.replace("_agent", "")] || key.replaceAll("_", " ");
    agentList.appendChild(item);
  });
}

function renderTrace(trace) {
  timeline.classList.remove("empty");
  timeline.innerHTML = "";
  trace.forEach((step, index) => {
    const item = document.createElement("div");
    item.className = "trace-item";

    const title = document.createElement("div");
    title.className = "trace-title";
    const name = agentNames[step.agent] || step.agent;
    const action = step.decision?.next_action || inferAction(step.tool_results) || "observed";
    title.innerHTML = `<span>${index + 1}. ${name}</span><span class="trace-action">${action}</span>`;
    item.appendChild(title);

    const summary = document.createElement("div");
    summary.className = "trace-summary";
    summary.textContent = step.decision?.reasoning_summary || summarizeTools(step.tool_results);
    item.appendChild(summary);

    const tools = [...(step.decision?.tool_calls || []), ...(step.tool_results || [])];
    if (tools.length) {
      const list = document.createElement("div");
      list.className = "tool-list";
      tools.slice(0, 4).forEach((tool) => {
        const row = document.createElement("div");
        row.className = "tool-row";
        row.textContent = JSON.stringify(compactTool(tool), null, 2);
        list.appendChild(row);
      });
      item.appendChild(list);
    }

    timeline.appendChild(item);
  });
}

function compactTool(tool) {
  if (tool.result?.freq) {
    return {
      tool: tool.tool,
      status: tool.status,
      result: {
        status: tool.result.status,
        points: tool.result.points,
        freq_preview: tool.result.freq.slice(0, 3),
        zreal_preview: tool.result.zreal.slice(0, 3)
      }
    };
  }
  return tool;
}

function inferAction(toolResults = []) {
  const first = toolResults.find(Boolean);
  return first?.tool || "";
}

function summarizeTools(toolResults = []) {
  if (!toolResults || !toolResults.length) return "No tool output.";
  return toolResults.map((item) => item?.tool).filter(Boolean).join(", ");
}

function updateMetrics(trace) {
  let transition = null;
  let rb = null;
  let sigma = null;

  trace.forEach((step) => {
    (step.tool_results || []).forEach((tool) => {
      const result = tool?.result || {};
      if (result.lower_k !== undefined) transition = result;
      if (result.rb !== undefined) rb = result.rb;
      if (result.conductivity_s_cm !== undefined) sigma = result.conductivity_s_cm;
    });
  });

  if (transition) {
    intervalMetric.textContent = `${formatNumber(transition.lower_k, 1)} - ${formatNumber(transition.upper_k, 1)} K`;
    confidenceMetric.textContent = formatNumber(transition.confidence, 3);
  }
  if (rb !== null) rbMetric.textContent = `${formatNumber(rb, 2)} Ω`;
  if (sigma !== null) sigmaMetric.textContent = `${formatNumber(sigma, 3)} S/cm`;
}

async function runWorkflow() {
  setState(runState, "Workflow: running", "running");
  runBtn.disabled = true;
  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        goal: goalInput.value,
        simulation_mode: simulationMode.checked
      })
    });
    const result = await response.json();
    setState(llmState, result.llm_configured ? "LLM: configured" : "LLM: offline demo", result.llm_configured ? "done" : "running");
    renderTrace(result.trace || []);
    updateMetrics(result.trace || []);
    reportPreview.textContent = result.report_markdown || "No report generated.";
    setState(runState, "Workflow: complete", "done");
  } catch (error) {
    setState(runState, "Workflow: error", "error");
    timeline.classList.remove("empty");
    timeline.innerHTML = `<div class="empty-state">${error.message}</div>`;
  } finally {
    runBtn.disabled = false;
  }
}

async function searchRag() {
  ragResults.innerHTML = "";
  const response = await fetch("/api/rag", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query: ragInput.value })
  });
  const data = await response.json();
  data.results.forEach((item) => {
    const div = document.createElement("div");
    div.className = "rag-item";
    div.innerHTML = `
      <div class="rag-source">
        <span>${item.metadata.source}</span>
        <span>${formatNumber(item.score, 3)}</span>
      </div>
      <div>${escapeHtml(item.text.slice(0, 360))}</div>
    `;
    ragResults.appendChild(div);
  });
}

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

clearBtn.addEventListener("click", () => {
  timeline.className = "timeline empty";
  timeline.innerHTML = '<div class="empty-state">等待启动工作流</div>';
  reportPreview.textContent = "No report generated yet.";
  intervalMetric.textContent = "--";
  confidenceMetric.textContent = "--";
  rbMetric.textContent = "--";
  sigmaMetric.textContent = "--";
  setState(runState, "Workflow: idle", "idle");
});

runBtn.addEventListener("click", runWorkflow);
ragBtn.addEventListener("click", searchRag);

loadAgents();
searchRag();
