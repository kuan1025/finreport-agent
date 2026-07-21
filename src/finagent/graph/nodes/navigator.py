"""Node: map the question to likely 10-K sections. Pure rules.
The 10-K item structure is SEC-mandated domain knowledge."""

from finagent.graph.state import AgentState
_SECTION_RULES: list[tuple[tuple[str, ...], list[str]]] = [
    (("risk", "threat", "uncertainty", "cyclical"), ["Item 1A", "Item 7A"]),
    (("revenue", "sales", "margin", "income", "profit", "cash",
      "expense", "cost", "assets", "liabilities"), ["Item 7", "Item 8"]),
    (("dividend", "repurchase", "buyback", "shareholder"), ["Item 5", "Item 8"]),
    (("legal", "lawsuit", "litigation"), ["Item 3", "Item 8"]),
    (("business", "product", "segment", "competition", "customer"),
     ["Item 1", "Item 1A", "Item 7"]),
]


def navigate(state: AgentState) -> dict:
    
    if state.question_type == "qualitative":
        return {"target_sections": []}

    q = state.question.lower()
    for keywords, sections in _SECTION_RULES:
        if any(k in q for k in keywords):
            return {"target_sections": sections}
    return {"target_sections": []}