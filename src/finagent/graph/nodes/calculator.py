"""Node: generate Python code from the plan and execute it in a
restricted namespace, feeding errors back for self-repair."""
import re

from typing import Optional
import ast


from finagent.graph.llm import get_llm
from finagent.graph.state import AgentState
import json
import subprocess
import sys
import textwrap

SYSTEM = """Write plain Python code that implements the calculation plan \
using the evidence values. Rules: use only literals and arithmetic; \
no imports, no file/network access; assign the final value to a variable \
named `result`. If a previous error is shown, fix the code."""

_ALLOWED_BUILTINS = {
    "abs": abs, "round": round, "min": min, "max": max,
    "sum": sum, "len": len, "float": float, "int": int, "pow": pow, "print": print
}



# Small constants that legitimately appear in arithmetic (percentages, etc.)
_MATH_CONSTANTS = {0, 1, 2, 100, 1000, 1_000_000}


def _evidence_numbers(state: AgentState) -> set[float]:
    """All numeric values present in the evidence, normalized.
    Percent values are admitted in both forms (64 and 0.64)."""
    numbers: set[float] = set()
    for e in state.evidence:
        raw = f"{e.value} {e.unit or ''}"
        is_percent = "%" in raw
        cleaned = (e.value.replace(",", "").replace("$", "")
                   .replace("%", "").strip())
        try:
            v = float(cleaned)
        except ValueError:
            continue
        numbers.add(v)
        if is_percent:
            numbers.add(round(v / 100, 10))   # 64% may legitimately appear as 0.64
    return numbers


def _validate_literals(code: str, allowed: set[float]) -> Optional[str]:
    """Every numeric literal in the code must come from evidence."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"Syntax error: {exc}"
    bad = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and float(node.value) not in allowed
        and float(node.value) not in _MATH_CONSTANTS
    ]
    if bad:
        return (f"These numbers do not appear in the evidence: {bad}. "
                f"Copy values exactly from the evidence.")
    return None

_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

def _strip_fences(text: str) -> str:
    """Extract the first fenced code block, or return the text as-is."""
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()

# Runs in a FRESH interpreter (-I): no parent imports, ~100ms startup.
_RUNNER = textwrap.dedent("""
    import builtins, json, sys, traceback
    ALLOWED = {n: getattr(builtins, n)
               for n in ("abs", "round", "min", "max", "sum", "len",
                         "float", "int", "pow", "print")}
    code = sys.stdin.read()
    ns = {}
    try:
        exec(code, {"__builtins__": ALLOWED}, ns)
    except Exception:
        print(json.dumps({"error": traceback.format_exc(limit=2)}))
        sys.exit(0)
    if "result" not in ns:
        print(json.dumps({"error": "Code ran but did not assign a "
                                   "variable named `result`."}))
    else:
        print(json.dumps({"result": str(ns["result"])}))
""")

# Legit code is straight-line arithmetic; a clean interpreter starts in
# ~0.1s, so 5s is >10x headroom over the slowest legitimate run.
_EXEC_TIMEOUT_S = 5.0


def _execute(code: str) -> tuple[Optional[str], Optional[str]]:
    """Run code in a restricted namespace inside a killable subprocess."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER],
            input=code, capture_output=True, text=True,
            timeout=_EXEC_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return None, (f"Execution timed out after {_EXEC_TIMEOUT_S}s — "
                      f"likely an infinite loop. Write straight-line "
                      f"arithmetic only; no loops.")
    lines = proc.stdout.strip().splitlines()
    if not lines:
        return None, f"Sandbox produced no output. stderr: {proc.stderr[-300:]}"
    payload = json.loads(lines[-1])          # user print() lines come first
    return payload.get("result"), payload.get("error")

def run_calculation(state: AgentState) -> dict:
    evidence_text = "\n".join(
        f"- {e.label}: {e.value} {e.unit or ''}" for e in state.evidence
    )

    history = "\n".join(f"- attempt {i + 1}: {err}"
                        for i, err in enumerate(state.calc_error_history))
    error_hint = (f"\n\nAll previous attempts failed:\n{history}\n"
                  f"Most recent code:\n{state.code}\n"
                  f"Fix ALL issues above." if history else "")

    response = get_llm("strong").invoke([
        ("system", SYSTEM),
        ("human", f"Question: {state.question}\n\nEvidence:\n{evidence_text}"
                  f"\n\nPlan:\n{state.plan or '(derive from the question)'}"
                  f"{error_hint}"),
    ])
    code = _strip_fences(response.text)

    # Validate first; execute only if clean. Either way, single exit below.
    error = _validate_literals(code, _evidence_numbers(state))
    result = None
    if error is None:
        result, error = _execute(code)

    new_history = (state.calc_error_history + [error]
                   if error else state.calc_error_history)
    return {
        "code": code,
        "calc_result": result,
        "calc_error": error,
        "calc_attempts": state.calc_attempts + 1,
        "calc_error_history": new_history[-2:],
    }
