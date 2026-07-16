from typing import Any, Callable, Dict

from tools import chi_measurement_tools, eis_processing_tools, human_tools, memory_tools, report_tools
from tools import temperature_tools, transition_prediction_tools


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Callable[..., Any]] = {}
        self._register_defaults()

    def register(self, name: str, func: Callable[..., Any]) -> None:
        self._tools[name] = func

    def call(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if name not in self._tools:
            return {"status": "failed", "tool": name, "error": "Unknown tool"}
        try:
            result = self._tools[name](**arguments)
            if isinstance(result, dict):
                return {"status": "success", "tool": name, "result": result}
            return {"status": "success", "tool": name, "result": {"value": result}}
        except Exception as exc:
            return {"status": "failed", "tool": name, "error": str(exc)}

    def list_tools(self) -> Dict[str, str]:
        return {name: func.__doc__ or "" for name, func in self._tools.items()}

    def _register_defaults(self) -> None:
        self.register("read_experiment_state", memory_tools.read_experiment_state)
        self.register("update_experiment_state", memory_tools.update_experiment_state)
        self.register("append_measurement_history", memory_tools.append_measurement_history)
        self.register("log_agent_decision", memory_tools.log_agent_decision)

        self.register("request_human_approval", human_tools.request_human_approval)

        self.register("connect_temperature_controller", temperature_tools.connect_temperature_controller)
        self.register("read_current_temperature", temperature_tools.read_current_temperature)
        self.register("set_target_temperature", temperature_tools.set_target_temperature)
        self.register("wait_until_stable", temperature_tools.wait_until_stable)
        self.register("emergency_stop_temperature_control", temperature_tools.emergency_stop_temperature_control)

        self.register("check_chi_connection", chi_measurement_tools.check_chi_connection)
        self.register("set_chi_parameters", chi_measurement_tools.set_chi_parameters)
        self.register("run_eis_measurement", chi_measurement_tools.run_eis_measurement)

        self.register("read_eis_file", eis_processing_tools.read_eis_file)
        self.register("fit_rb", eis_processing_tools.fit_rb)
        self.register("calculate_conductivity", eis_processing_tools.calculate_conductivity_tool)
        self.register("fit_arrhenius", eis_processing_tools.fit_arrhenius)

        self.register("predict_transition_interval", transition_prediction_tools.predict_transition_interval)
        self.register("recommend_next_step", transition_prediction_tools.recommend_next_step)

        self.register("generate_experiment_report", report_tools.generate_experiment_report)
