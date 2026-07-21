from typing import Optional, Literal
from pydantic import BaseModel, Field
from finagent.db.store import SearchHit
import re

QuestionType = Literal["lookup", "calculation", "qualitative"]



class Evidence(BaseModel):
    """One extracted figure with its provenance"""
    label: str  = Field(description="What this figure represents, e.g. 'FY2022 total net sales'")
    value: str = Field(description="The number as written e.g. '394,328' ")
    unit: Optional[str] = Field(default = None, description="e.g. 'USD millions', 'kg' , '%' ")
    page: int = Field(description="Page number where the figure appears ")
    quote: str = Field(description="Short verbatim quote containing the figure ")

class AgentState(BaseModel):
    # input
    question: str
    doc_name: Optional[str] = None  # e.g. "AMD_2022_10K"; scopes retrieval
    # retriever output # Note!!! incorrect  = []
    chunks: list[SearchHit] = Field(default_factory=list)
    retrieval_attempts: int = 0

    # evidence output
    evidence: list[Evidence] = Field(default_factory=list)
    # Assemble output
    answer: Optional[str] = None

    # verifier output
    verified: Optional[bool] = None
    refused: bool = False

    # planner output
    needs_calculation: Optional[bool] = None
    plan: Optional[str] = None

    # calculator output
    code: Optional[str] = None
    calc_result: Optional[str] = None
    calc_error: Optional[str] = None
    calc_error_history: list[str] = Field(default_factory=list)
    calc_attempts: int = 0

    # Router output
    question_type: Optional[QuestionType] = None
    model_tier: Literal["cheap", "strong"] = "strong"

    # navigator output
    target_sections: list[str] = Field(default_factory=list)

    missing_info: Optional[str] = None 



