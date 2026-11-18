from typing import TypedDict, List
import laya
from langgraph.graph import StateGraph, START, END
from huggingface_hub import snapshot_download

import os 

if "laya" not in os.listdir("models/"):
    snapshot_download(
        repo_id="convaiinnovations/laya",
        local_dir="./models/laya"
    )


gatekeeper = laya.load("./models/laya")


# This would be
KNOWLEDGE_GRAPH = [
    ("machine_1", "HAS_LOG", "2026-10-01: Routine oil top-up. Operating normally."),
    ("machine_3", "HAS_LOG", "2026-11-05: Spindle vibration spike detected at 4,200 RPM."),
    ("machine_3", "HAS_LOG", "2026-11-10: Bearing wear warning; scheduled replacement overdue."),
    ("machine_9", "HAS_LOG", "2026-10-22: Replaced coolant filter. Pressure nominal."),
]

class MaintenanceState(TypedDict):
    user_question: str
    target_machine: str
    kg_logs: List[str]
    needs_urgent_action: float  


def identify_machine_node(state: MaintenanceState) -> dict:
    questions = {
        "machine_id": {
            "type": "choice",
            "instructions": "Which machine is the user asking about?",
            "criteria": {
                "machine_1": "Questions regarding Machine .1 or unit 1",
                "machine_3": "Questions regarding Machine .3 or unit 3",
                "machine_9": "Questions regarding Machine .9 or unit 9",
            },
        }
    }
    res = gatekeeper.predict(state["user_question"], questions)
    chosen_machine = res["answers"]["machine_id"]["choice"]
    return {"target_machine": chosen_machine}


def node__machine_meta_enrichment(state: MaintenanceState) -> dict:
    machine = state["target_machine"]
    # Filter graph triples matching the selected machine
    logs = [
        obj for subj, rel, obj in KNOWLEDGE_GRAPH
        if subj == machine and rel == "HAS_LOG"
    ]
    return {"kg_logs": logs}

# 6. Node 3: Ask Laya a decision question using the enriched state
def assess_status_node(state: MaintenanceState) -> dict:
    # Combine user question and retrieved KG context (keep compact for Laya's 512-token window)
    enriched_context = (
        f"Question: {state['user_question']}\n"
        f"Maintenance Logs for {state['target_machine']}:\n"
        + "\n".join(f"- {log}" for log in state["kg_logs"])
    )
    
    questions = {
        "urgent_action": {
            "type": "noul", 
            "instructions": "Do the maintenance logs mention anything regarding this particular anomaly alert?",
        }
    }
    res = gatekeeper.predict(enriched_context, questions)
    prob = res["answers"]["urgent_action"]["noul"]
    return {"needs_urgent_action": round(prob, 3)}

# 7. Build and compile the LangGraph workflow
builder = StateGraph(MaintenanceState)
builder.add_node("identify_machine", identify_machine_node)
builder.add_node("enrich_from_kg", node__machine_meta_enrichment)
builder.add_node("assess_status", assess_status_node)

builder.add_edge(START, "identify_machine")
builder.add_edge("identify_machine", "enrich_from_kg")
builder.add_edge("enrich_from_kg", "assess_status")
builder.add_edge("assess_status", END)

graph = builder.compile()

# 8. Run the workflow
initial_state = {
    "user_question": "MACHINE 1. ANOMALY REPORT: Subtle anomalies are being detected on machines humidity sensor channel"
}
final_state = graph.invoke(initial_state)

print("Target Machine:", final_state["target_machine"])
print("Enriched KG Logs:", final_state["kg_logs"])
print("Urgent Action Probability:", final_state["needs_urgent_action"])