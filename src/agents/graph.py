import pandas as pd
from langgraph.graph import END, START, StateGraph

from src import store
from src.agents.alert import alert_agent
from src.agents.drift import drift_agent
from src.agents.forecast import forecast_agent
from src.agents.report import report_agent, report_due
from src.agents.state import State


def logged(agent):
    def node(state):
        try:
            return agent(state)
        except Exception as error:
            failure = {"time": state["run_time"], "agent": agent.__name__, "model": "none", "error": f"{type(error).__name__}: {error}"}
            store.insert("agent_failure_log", pd.DataFrame([failure]))
            raise

    return node


def build_graph():
    graph = StateGraph(State)
    for agent in (forecast_agent, alert_agent, report_agent, drift_agent):
        graph.add_node(agent.__name__, logged(agent))
    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_conditional_edges(
        "alert_agent",
        lambda state: "report_agent" if report_due(state) else "drift_agent",
        ["report_agent", "drift_agent"],
    )
    graph.add_edge("report_agent", "drift_agent")
    graph.add_edge("drift_agent", END)
    return graph.compile()


def run():
    run_time = pd.Timestamp.now("UTC").tz_localize(None).floor("s")
    final = build_graph().invoke({"run_time": run_time, "llm_calls": []})
    if final["llm_calls"]:
        calls = pd.DataFrame(final["llm_calls"])
        store.insert("agent_call_log", calls)
        store.insert("agent_failure_log", calls.loc[calls["status"] == "failed", ["time", "agent", "model", "error"]])


if __name__ == "__main__":
    run()
