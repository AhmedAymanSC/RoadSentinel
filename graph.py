from langgraph.graph import StateGraph, START, END

from state import AlertState
from nodes import (detect, route, alert_path, review_path,
                   send_telegram, log_sheet)


def build_graph():
    g = StateGraph(AlertState)

    g.add_node("detect", detect)
    g.add_node("alert_path", alert_path)
    g.add_node("review_path", review_path)
    g.add_node("send_telegram", send_telegram)
    g.add_node("log_sheet", log_sheet)

    g.add_edge(START, "detect")
    g.add_conditional_edges("detect", route, {
        "alert_path": "alert_path",
        "review_path": "review_path",
    })

    # الفرعين بيروحوا لـ Telegram و Sheets (زي n8n بالظبط)
    for n in ("alert_path", "review_path"):
        g.add_edge(n, "send_telegram")
        g.add_edge(n, "log_sheet")

    g.add_edge("send_telegram", END)
    g.add_edge("log_sheet", END)
    return g.compile()


graph = build_graph()