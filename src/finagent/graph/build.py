"""Assemble the agent graph. v1: minimal linear flow"""
from langgraph.graph import StateGraph, END

from finagent.config import get_settings
from finagent.graph.nodes.calculator import run_calculation
from finagent.graph.nodes.navigator import navigate
from finagent.graph.nodes.planner import plan_computation
from finagent.graph.nodes.qual_assembler import assemble_qualitative
from finagent.graph.nodes.router import route_question
from finagent.graph.nodes.verifier import verify
from finagent.graph.state import AgentState
from finagent.graph.nodes.retriever import retrieve
from finagent.graph.nodes.assembler import assemble
from finagent.graph.nodes.evidence import extract_evidence

from langgraph.types import RetryPolicy

_RETRY = RetryPolicy(max_attempts=4, initial_interval=2.0, backoff_factor=2.0)

def after_verifier(state: AgentState) -> str:
    """Decide where to go after verification."""
    if state.verified or state.refused:
        return END
    return "retriever"

def after_assembler(state: AgentState) -> str:
    if state.refused:
        if state.retrieval_attempts < get_settings().max_retrieval_attempts:
            return "retriever"
        return END
    return "verifier"

def after_planner(state: AgentState) -> str:
    return "calculator" if state.needs_calculation else "assembler"

def after_calculator(state: AgentState) -> str:
    if state.calc_error and state.calc_attempts < get_settings().max_calc_attempts:
        return "calculator"
    return "assembler"

def after_retriever(state: AgentState) -> str:
    return "qual_assembler" if state.question_type == "qualitative" else "evidence"

def after_qual(state: AgentState) -> str:
    if state.refused and state.retrieval_attempts < get_settings().max_retrieval_attempts:
        return "retriever"
    return END



def build_graph():
    g = StateGraph(AgentState)
    g.add_node("navigator", navigate, retry_policy=_RETRY)
    g.add_node("qual_assembler", assemble_qualitative, retry_policy=_RETRY)
    g.add_node("planner", plan_computation, retry_policy=_RETRY)
    g.add_node("calculator", run_calculation, retry_policy=_RETRY)
    g.add_node("retriever", retrieve, retry_policy=_RETRY)
    g.add_node("assembler", assemble, retry_policy=_RETRY)
    g.add_node("evidence", extract_evidence, retry_policy=_RETRY)
    g.add_node("verifier", verify, retry_policy=_RETRY)
    g.add_node("router", route_question, retry_policy=_RETRY)
    g.set_entry_point("router")
    g.add_edge("router", "navigator")
    g.add_edge("navigator", "retriever")

    g.add_conditional_edges("retriever", after_retriever, ["qual_assembler", "evidence"])
    g.add_conditional_edges("qual_assembler", after_qual, ["retriever", END])

    g.add_edge("evidence", "planner")
    g.add_conditional_edges("planner", after_planner, ["calculator", "assembler"])
    g.add_conditional_edges("calculator", after_calculator, ["calculator", "assembler"])
    g.add_conditional_edges("assembler", after_assembler, ["retriever", "verifier", END])
    g.add_conditional_edges("verifier", after_verifier, ["retriever", END])
    return g.compile()