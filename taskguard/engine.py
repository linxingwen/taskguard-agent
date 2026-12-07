from __future__ import annotations

import time
from typing import Any

from taskguard.llm_adapter import BasePlanner, build_default_planner
from taskguard.schemas import AgentResponse, GuardrailEvent, StepTrace
from taskguard.tools import ToolRegistry


class TaskGuardEngine:
    """Multi-step state machine: Planner -> Tool Call -> Verify -> Answer."""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        planner: BasePlanner | None = None,
        default_max_steps: int = 5,
    ) -> None:
        self.registry = registry or ToolRegistry()
        self.planner = planner or build_default_planner()
        self.default_max_steps = default_max_steps

    def run(self, query: str, max_steps: int | None = None) -> AgentResponse:
        limit = max_steps or self.default_max_steps
        start_total = time.perf_counter()

        traces: list[StepTrace] = []
        guardrail_events: list[GuardrailEvent] = []
        history: list[dict[str, Any]] = []
        had_error = False
        self_corrected = False
        tools = self.registry.list_schemas()

        for step in range(1, limit + 1):
            t0 = time.perf_counter()
            action = self.planner.plan(query=query, history=history, tools=tools, step=step)
            plan_ms = round((time.perf_counter() - t0) * 1000, 2)

            if action.action_type == "answer":
                traces.append(
                    StepTrace(
                        step=step,
                        phase="answer",
                        thought=action.thought,
                        status="ok",
                        duration_ms=plan_ms,
                    )
                )
                return AgentResponse(
                    query=query,
                    answer=action.answer or "",
                    status="completed",
                    steps_taken=step,
                    max_steps=limit,
                    self_corrected=self_corrected,
                    traces=traces,
                    guardrail_events=guardrail_events,
                    total_duration_ms=round((time.perf_counter() - start_total) * 1000, 2),
                )

            # Tool Call phase
            tool_name = action.tool_name or ""
            tool_args = action.tool_args or {}
            t_tool = time.perf_counter()
            result = self.registry.execute(tool_name, tool_args)
            tool_ms = round((time.perf_counter() - t_tool) * 1000, 2)

            history.append(
                {
                    "step": step,
                    "thought": action.thought,
                    "tool_name": tool_name,
                    "tool_args": tool_args,
                    "result": result,
                }
            )

            # Verify phase: Guardrail block
            if result.get("blocked"):
                event = GuardrailEvent(
                    step=step,
                    tool_name=tool_name,
                    rule=result.get("rule", "UNKNOWN_RULE"),
                    reason=result.get("error", "安全护栏已拦截"),
                    blocked_input=str(tool_args.get("sql", tool_args)),
                )
                guardrail_events.append(event)
                traces.append(
                    StepTrace(
                        step=step,
                        phase="tool_call",
                        thought=action.thought,
                        tool_name=tool_name,
                        tool_args=tool_args,
                        tool_result=result,
                        status="blocked",
                        duration_ms=round(plan_ms + tool_ms, 2),
                    )
                )
                return AgentResponse(
                    query=query,
                    answer=f"请求已被安全护栏拦截（规则：{event.rule}）：{event.reason}",
                    status="blocked",
                    steps_taken=step,
                    max_steps=limit,
                    self_corrected=False,
                    traces=traces,
                    guardrail_events=guardrail_events,
                    total_duration_ms=round((time.perf_counter() - start_total) * 1000, 2),
                )

            # Verify phase: Execution error (triggers self-correction on next step)
            if not result.get("ok"):
                had_error = True
                traces.append(
                    StepTrace(
                        step=step,
                        phase="verify",
                        thought=f"{action.thought} | 校验失败: {result.get('error')}",
                        tool_name=tool_name,
                        tool_args=tool_args,
                        tool_result=result,
                        status="error",
                        duration_ms=round(plan_ms + tool_ms, 2),
                    )
                )
                continue

            # Verify phase: Success
            if had_error:
                self_corrected = True
            traces.append(
                StepTrace(
                    step=step,
                    phase="verify",
                    thought=action.thought,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    tool_result=result,
                    status="ok",
                    duration_ms=round(plan_ms + tool_ms, 2),
                )
            )

        # Max steps fallback
        fallback_msg = (
            f"已达到最大执行步数限制（max_steps={limit}），安全终止任务。"
            "建议缩小排查范围或检查目标表名/服务名是否正确。"
        )
        traces.append(
            StepTrace(
                step=limit,
                phase="fallback",
                thought="超过最大步数限制，触发安全兜底终止。",
                status="error",
                duration_ms=0.0,
            )
        )
        return AgentResponse(
            query=query,
            answer=fallback_msg,
            status="max_steps_reached",
            steps_taken=limit,
            max_steps=limit,
            self_corrected=self_corrected,
            traces=traces,
            guardrail_events=guardrail_events,
            total_duration_ms=round((time.perf_counter() - start_total) * 1000, 2),
        )
