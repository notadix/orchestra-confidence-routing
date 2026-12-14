from __future__ import annotations

from typing import Optional

from ..agents import AgentState
from ..agents.planner import planner_agent
from ..agents.executor import ExecutorAgent
from ..agents.verifier import verifier_agent
from ..agents.escalator import EscalatorAgent
from ..router import ConfidenceRouter, TrustStore
from ..mcp import AuditLog


class Pipeline:
    def __init__(self, trust_store: Optional[TrustStore] = None,
                 audit: Optional[AuditLog] = None, memory=None):
        self.trust = trust_store or TrustStore()
        self.audit = audit or AuditLog()
        self.memory = memory
        self.router = ConfidenceRouter(trust_store=self.trust)
        self.executor = ExecutorAgent(router=self.router, audit=self.audit,
                                      memory=self.memory)
        self.escalator = EscalatorAgent(audit=self.audit)
        self._graph = self._try_build_langgraph()

    def _try_build_langgraph(self):
        try:
            from langgraph.graph import StateGraph, START, END
        except Exception:
            return None

        g = StateGraph(AgentState)
        g.add_node("planner", planner_agent)
        g.add_node("executor", self.executor)
        g.add_node("verifier", verifier_agent)
        g.add_node("escalator", self.escalator)

        g.add_edge(START, "planner")
        g.add_edge("planner", "executor")
        g.add_edge("executor", "verifier")

        def route_after_verify(state: AgentState) -> str:
            return "escalator" if state.get("next") == "escalator" else END

        g.add_conditional_edges("verifier", route_after_verify,
                                {"escalator": "escalator", END: END})
        g.add_edge("escalator", END)
        return g.compile()

    def run(self, task: dict) -> AgentState:
        init: AgentState = {"task": task, "handoff_log": []}
        if self._graph is not None:
            return self._graph.invoke(init)
        return self._run_fallback(init)

    def _run_fallback(self, state: AgentState) -> AgentState:
        state = {**state, **planner_agent(state)}
        state = {**state, **self.executor(state)}
        state = {**state, **verifier_agent(state)}
        if state.get("next") == "escalator":
            state = {**state, **self.escalator(state)}
        return state


_DEFAULT_PIPELINE: Optional[Pipeline] = None


def build_pipeline(**kwargs) -> Pipeline:
    return Pipeline(**kwargs)


def run_task(task: dict) -> AgentState:
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = Pipeline()
    return _DEFAULT_PIPELINE.run(task)
