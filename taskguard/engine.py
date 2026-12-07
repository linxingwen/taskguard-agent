from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

from taskguard.guardrails import validate_user_query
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
        max_repeated_calls: int = 3,
    ) -> None:
        self.registry = registry or ToolRegistry()
        self.planner = planner or build_default_planner()
        self.default_max_steps = default_max_steps
        self.max_repeated_calls = max(1, max_repeated_calls)

    @staticmethod
    def _merge_token_usage(
        acc: dict[str, int] | None,
        delta: dict[str, int] | None,
    ) -> dict[str, int] | None:
        if not delta:
            return acc
        merged = dict(acc or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            merged[key] = merged.get(key, 0) + int(delta.get(key, 0))
        return merged

    @staticmethod
    def _call_signature(tool_name: str, tool_args: dict[str, Any]) -> tuple[str, str]:
        canonical = json.dumps(tool_args, sort_keys=True, ensure_ascii=False, default=str)
        return tool_name, canonical

    def iter_events(
        self,
        query: str,
        max_steps: int | None = None,
    ) -> Iterator[tuple[str, Any]]:
        """Execute state machine step-by-step, yielding ('step'|'guardrail'|'done', payload)."""
        limit = max_steps or self.default_max_steps
        start_total = time.perf_counter()

        traces: list[StepTrace] = []
        guardrail_events: list[GuardrailEvent] = []
        history: list[dict[str, Any]] = []
        failed_tools: set[str] = set()
        call_counts: dict[tuple[str, str], int] = {}
        token_usage: dict[str, int] | None = None
        self_corrected = False
        tools = self.registry.list_schemas()

        # Pre-flight input guardrail (prompt-injection / guardrail-bypass / NUL-byte check)
        input_check = validate_user_query(query)
        if not input_check.allowed:
            event = GuardrailEvent(
                step=1,
                tool_name="input_guardrail",
                rule=input_check.rule or "INPUT_BLOCKED",
                reason=input_check.reason or "输入已被安全护栏拦截",
                blocked_input=query[:300],
            )
            guardrail_events.append(event)
            yield ("guardrail", event)
            trace = StepTrace(
                step=1,
                phase="plan",
                thought=f"输入预检触发安全拦截（规则：{event.rule}）。",
                tool_name="input_guardrail",
                tool_args={"query": query[:300]},
                tool_result={
                    "ok": False,
                    "blocked": True,
                    "rule": event.rule,
                    "error_type": "GUARDRAIL_BLOCKED",
                    "error": event.reason,
                },
                status="blocked",
                duration_ms=round((time.perf_counter() - start_total) * 1000, 2),
            )
            traces.append(trace)
            yield ("step", trace)
            response = AgentResponse(
                query=query,
                answer=f"请求已被安全护栏拦截（规则：{event.rule}）：{event.reason}",
                status="blocked",
                steps_taken=1,
                max_steps=limit,
                self_corrected=False,
                error_code=event.rule,
                token_usage=token_usage,
                traces=traces,
                guardrail_events=guardrail_events,
                total_duration_ms=round((time.perf_counter() - start_total) * 1000, 2),
            )
            yield ("done", response)
            return

        for step in range(1, limit + 1):
            t0 = time.perf_counter()
            try:
                action = self.planner.plan(query=query, history=history, tools=tools, step=step)
            except Exception as exc:
                plan_ms = round((time.perf_counter() - t0) * 1000, 2)
                error_code = getattr(exc, "error_type", "PLANNER_ERROR")
                trace = StepTrace(
                    step=step,
                    phase="fallback",
                    thought=f"规划器执行异常（{error_code}）：{exc}",
                    status="error",
                    duration_ms=plan_ms,
                )
                traces.append(trace)
                yield ("step", trace)
                response = AgentResponse(
                    query=query,
                    answer=f"规划阶段异常终止（{error_code}）：{exc}",
                    status="failed",
                    steps_taken=step,
                    max_steps=limit,
                    self_corrected=self_corrected,
                    error_code=error_code,
                    token_usage=token_usage,
                    traces=traces,
                    guardrail_events=guardrail_events,
                    total_duration_ms=round((time.perf_counter() - start_total) * 1000, 2),
                )
                yield ("done", response)
                return

            plan_ms = round((time.perf_counter() - t0) * 1000, 2)
            token_usage = self._merge_token_usage(token_usage, action.token_usage)

            if action.action_type == "answer":
                trace = StepTrace(
                    step=step,
                    phase="answer",
                    thought=action.thought,
                    status="ok",
                    duration_ms=plan_ms,
                )
                traces.append(trace)
                yield ("step", trace)
                response = AgentResponse(
                    query=query,
                    answer=action.answer or "",
                    status="completed",
                    steps_taken=step,
                    max_steps=limit,
                    self_corrected=self_corrected,
                    token_usage=token_usage,
                    traces=traces,
                    guardrail_events=guardrail_events,
                    total_duration_ms=round((time.perf_counter() - start_total) * 1000, 2),
                )
                yield ("done", response)
                return

            # Tool Call phase
            tool_name = action.tool_name or ""
            tool_args = action.tool_args if isinstance(action.tool_args, dict) else {}

            # Loop circuit breaker
            signature = self._call_signature(tool_name, tool_args)
            if call_counts.get(signature, 0) >= self.max_repeated_calls:
                trace = StepTrace(
                    step=step,
                    phase="fallback",
                    thought=(
                        f"检测到重复工具调用循环（{tool_name} 相同参数已执行 "
                        f"{self.max_repeated_calls} 次），触发循环熔断并终止任务。"
                    ),
                    tool_name=tool_name,
                    tool_args=tool_args,
                    status="error",
                    duration_ms=plan_ms,
                )
                traces.append(trace)
                yield ("step", trace)
                response = AgentResponse(
                    query=query,
                    answer=(
                        f"检测到连续重复调用同一工具（{tool_name}），已触发循环熔断安全终止任务。"
                        "请检查查询条件、目标表名或服务名是否正确。"
                    ),
                    status="failed",
                    steps_taken=step,
                    max_steps=limit,
                    self_corrected=self_corrected,
                    error_code="LOOP_DETECTED",
                    token_usage=token_usage,
                    traces=traces,
                    guardrail_events=guardrail_events,
                    total_duration_ms=round((time.perf_counter() - start_total) * 1000, 2),
                )
                yield ("done", response)
                return
            call_counts[signature] = call_counts.get(signature, 0) + 1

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
                yield ("guardrail", event)
                trace = StepTrace(
                    step=step,
                    phase="tool_call",
                    thought=action.thought,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    tool_result=result,
                    status="blocked",
                    duration_ms=round(plan_ms + tool_ms, 2),
                )
                traces.append(trace)
                yield ("step", trace)
                response = AgentResponse(
                    query=query,
                    answer=f"请求已被安全护栏拦截（规则：{event.rule}）：{event.reason}",
                    status="blocked",
                    steps_taken=step,
                    max_steps=limit,
                    self_corrected=False,
                    error_code=event.rule,
                    token_usage=token_usage,
                    traces=traces,
                    guardrail_events=guardrail_events,
                    total_duration_ms=round((time.perf_counter() - start_total) * 1000, 2),
                )
                yield ("done", response)
                return

            # Verify phase: Execution error (triggers self-correction on next step)
            if not result.get("ok"):
                failed_tools.add(tool_name)
                trace = StepTrace(
                    step=step,
                    phase="verify",
                    thought=f"{action.thought} | 校验失败: {result.get('error')}",
                    tool_name=tool_name,
                    tool_args=tool_args,
                    tool_result=result,
                    status="error",
                    duration_ms=round(plan_ms + tool_ms, 2),
                )
                traces.append(trace)
                yield ("step", trace)
                continue

            # Verify phase: Success (mark self_corrected only when the same failed tool recovers)
            if tool_name in failed_tools:
                self_corrected = True
                failed_tools.discard(tool_name)
            trace = StepTrace(
                step=step,
                phase="verify",
                thought=action.thought,
                tool_name=tool_name,
                tool_args=tool_args,
                tool_result=result,
                status="ok",
                duration_ms=round(plan_ms + tool_ms, 2),
            )
            traces.append(trace)
            yield ("step", trace)

        # Max steps fallback
        fallback_msg = (
            f"已达到最大执行步数限制（max_steps={limit}），安全终止任务。"
            "建议缩小排查范围或检查目标表名/服务名是否正确。"
        )
        trace = StepTrace(
            step=limit,
            phase="fallback",
            thought="超过最大步数限制，触发安全兜底终止。",
            status="error",
            duration_ms=0.0,
        )
        traces.append(trace)
        yield ("step", trace)
        response = AgentResponse(
            query=query,
            answer=fallback_msg,
            status="max_steps_reached",
            steps_taken=limit,
            max_steps=limit,
            self_corrected=self_corrected,
            error_code="MAX_STEPS_REACHED",
            token_usage=token_usage,
            traces=traces,
            guardrail_events=guardrail_events,
            total_duration_ms=round((time.perf_counter() - start_total) * 1000, 2),
        )
        yield ("done", response)

    def run_stream(
        self,
        query: str,
        max_steps: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield JSON-serializable event dictionaries for streaming consumers."""
        for event_type, payload in self.iter_events(query=query, max_steps=max_steps):
            yield {"event": event_type, "data": payload.model_dump()}

    def run(self, query: str, max_steps: int | None = None) -> AgentResponse:
        final_response: AgentResponse | None = None
        for event_type, payload in self.iter_events(query=query, max_steps=max_steps):
            if event_type == "done":
                final_response = payload
        assert final_response is not None
        return final_response
