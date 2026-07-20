"""Node: classify the question and pick the model tier."""
from pydantic import BaseModel, Field

from finagent.graph.llm import get_llm
from finagent.graph.state import AgentState, QuestionType

SYSTEM = """ Classify the question about a company's 10-k filing.
- lookup: the answer is a figure stated directly in the filing
- calculation: require arithmetic on filing figure (ratios, growth, differences)
- qualitative: asks about risks, strategy, descriptions. no specific figure needed
Respond only with a JSON object matching the schema
"""

class Route(BaseModel):
    question_type: QuestionType = Field(description="One of the three types")

def route_question(state: AgentState) -> dict:
    llm = get_llm("cheap").with_structured_output(Route)
    result: Route = llm.invoke([
        ("system", SYSTEM),
        ("human", state.question),
    ])
    tier = "cheap" if result.question_type == "lookup" else "strong"
    return {"question_type": result.question_type, "model_tier": tier}