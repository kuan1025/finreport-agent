from fastapi import APIRouter
from pydantic import BaseModel

from finagent.graph.build import build_graph
from finagent.graph.state import AgentState

router = APIRouter()
_graph = build_graph()   # compiled once at import, reused across requests


class AskRequest(BaseModel):
    question: str
    doc_name: str | None = None   # optional: scope to one filing; else auto-route


class Citation(BaseModel):
    page: int
    section: str | None = None


class AskResponse(BaseModel):
    answer: str | None
    refused: bool
    question_type: str | None
    evidence_pages: list[int]
    retrieval_attempts: int


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    final = _graph.invoke(AgentState(question=req.question, doc_name=req.doc_name))
    return AskResponse(
        answer=final.get("answer"),
        refused=final.get("refused", False),
        question_type=final.get("question_type"),
        evidence_pages=sorted({e.page for e in final.get("evidence", [])}),
        retrieval_attempts=final.get("retrieval_attempts", 0),
    )