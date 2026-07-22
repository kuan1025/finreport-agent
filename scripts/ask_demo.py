"""First end-to-end question answering."""
from finagent.graph.build import build_graph
from finagent.graph.state import AgentState

graph = build_graph()

for q in [
    # "What was Apple's total net sales in fiscal 2022?",
    "What percentage of Apple's fiscal 2022 total net sales came from Services?",
    # "What are the main risk factors Apple discusses?",
]:
    print(f"\n{'='*60}\nQ: {q}")
    for step in graph.stream(AgentState(question=q)):
        for node_name, update in step.items():
            print(f"\n--- node: {node_name} ---")
            for key, value in update.items():
                if key == "chunks":
                    print(f"  chunks: {len(value)} retrieved")
                elif key == "evidence":
                    for e in value:
                        print(f"  evidence: {e.label} = {e.value} "
                              f"{e.unit or ''} (p.{e.page})")
                    if not value:
                        print("  evidence: (EMPTY)")
                else:
                    print(f"  {key}: {value}")