# A Qualitative based System-One Decision Gate in Smart Factories
# The decision model is effective an esclator. Saves tokens & time, rather then calling an LLM to handle subtle & likely insignificant alerts from a machine learning component.
# If the gate deems necessary, it'll then open the gate & allow the LLM to step-in, to handle genuine, persistent anomalies, scheduling conflicts 

# Using qualitative data (such as logs) to supress or escalate based on dynamic
# text written rules "Machine 2. has been flagging false positives due to temporarily moving the guard rail abit closer to the acoustic sensor"

# I am sure this is entirely low-coupled, can be fit to any machine-learning setup! As long as 
# logs are being populated "anomaly scorer on machine x. is flagging anomalies persisently, 
# but engineers have checked and its fine, so only raise alerts if anomalies are more frequent"

# What Sys1 could also determine:
# If times in a scheduling system conflict (if so, then open up to LLM) - Although, for rescheduling, LLMs should handle this, and handle this properly so conflicts dont happen anyway
# If anomalies are a small insighnificant alert in the log, on sensor b., else raise to LLM and HITL
# With no hallucinations, and we can break down the thought process, having full control of the direction of thought


""" Simulation Environment:

# 1. Qualitiative FP, FN Determination/Prevention Simulation:
ML Pipleline trigger anomaly alerts (RUL_t < RUL_min), but anomalies may have already been noted in a log system and plans to repair/alter a "minor"
damage or insignificant change to a machine' setup. Therefore, practically the machine is currently fine although, accoustic sensor 2. is flagging anomalies non stop. 


# Ignore below, this one is quantitative (time) and can be programmatic
# 2. Job Scheduling Simulation:
MACHINE_OP -> Decision_model -> RAG KG of MACHINE_OP Times

"""

from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal

import laya
from huggingface_hub import snapshot_download

import os 



if "laya" not in os.listdir("models/"):
    snapshot_download(
        repo_id="convaiinnovations/laya",
        local_dir="./models/laya"
    )


""" 
Machines can start spitting out anomalies due to a small change, this doesnt necessary mean the 
entire machine process & its anomaly detection needs to be shutdown. 

A sys1 model can be awakened when the machine-learning pipeline starts flagging anomalies,
to determine if these anomalies are new/unseen. Or a delayed/postponed maintenance 
for a small part at a later date 

"""

#- Benchingmarking - would be to try out-the-box laya, kev etc & fine-tuned versions as the gatekeepers to see how well they all perform
# TP = This trigger SHOULD be raised higher & the model DOES raise this higher.
# TN = This trigger SHOULD NOT be raised higher & the model DOES NOT raise this higer
# FP = This trigger SHOULD NOT be raised higher & the model DOES raise this higher
# FN = This trigger SHOULD be raised higher & the model DOES NOT raise this higher

# Sys1 model for checking maintenance logs & weighing up if this fault has been detected or not
gatekeeper = laya.load("./models/laya", )
NOUL_THRESHOLD = .70
CONF_THRESHOLD = .75
# Sys2 Model for stepping in where sys1 has either low conf or thinks this is a unflagged anomaly
... 

print("Model(s) loaded")

###### This would be a large database in Neo4J or SQL 


# Schedule System - For Conflicts
JOBS = [""]

import pandas as pd

test_kg:pd.DataFrame = pd.read_json("./machine_kg/test.jsonl", lines=True)


KNOWLEDGE_GRAPH = [
    # Test - Just copied from generated test dataset for showcase
    ("machine_377", "HAS_LOG", "Housekeeping crew wiped down MACHINE 377 enclosure"),
    ("machine_377", "HAS_LOG", "Calibration check passed on MACHINE 377"),
    ("machine_377", "HAS_LOG", "MACHINE 377 lubrication round completed"),
    ("machine_377", "HAS_LOG", "Shift report: MACHINE 377 normal operation"),
    ("machine_377", "HAS_LOG", "Safety inspection tag renewed on MACHINE 377"),
    ("machine_377", "HAS_LOG", "MACHINE 377 energy meter read and logged"),
    ("machine_377", "HAS_LOG", "ALERT MACHINE 377.: Subtle torque anomalies on joint."),
    ("machine_377", "HAS_LOG", "Reliability eng: torque anomalies on joint within acceptable envelope for MACHINE 377; do not escalate. Acceptable up to 3.0x baseline."),


    # Other data in KG
    # Machine Logs - From Human after LLM raises request
    ("machine_1", "HAS_LOG", "2026-10-01: Routine oil top-up. Operating normally."),

    ("machine_1", "HAS_LOG", "2026-09-22: Aware of humidity sensor tripping (foggy conditions)."),  
    # For "MACHINE 1. ALERT: Subtle anomalies are being detected on humidity sensors": (True Negative)
    # TN = "Ingore." (Correct)
    # FP = "Escalate." (Incorrect)

    ("machine_3", "HAS_LOG", "2026-11-05: Spindle vibration spike detected at 4,200 RPM."),
    ("machine_3", "HAS_LOG", "2026-11-10: Bearing wear warning; scheduled replacement overdue."),
    ("machine_9", "HAS_LOG", "2026-10-22: Replaced coolant filter. Pressure nominal."),

    # NOTE:
    # Performing RAG prior by getting the decision model to pick the correct machine target & then looking at only the logs for that machine,
    # prevents cases (which I was seeing persistently), where the model see's logs from other machines and thinks it is related to this machine.
    ("machine_9", "HAS_LOG", "2026-09-22: Sensor on machine_9 has ."),    
]

########################################################

class State__IsNewFault(TypedDict):
    alert_message: str
    # Obtained using criteria ALTHOUGH, this can be obtained programmatically if the scheduling system/smart-factory system
    # is consistent with the database naming
    machine_id: str
    machines_meta: list[str]
    
    # Decision models Noul, determines if logs already note this fault down
    commonalities_between_alert_and_logs: float
    # If low confidence, push to LLM
    s1__confidence: float

    # This is effectively: "what the gut says" to the sys2 brain.
    s1__report: Literal["lack_confidence", "true_positive"]
    s1__filter_choice: Literal["false_positive", "true_positive"]
    s1__confident: bool


###### SYS 1 Intuatition/Instictive Decisions
def node__identify_machine_id(state: State__IsNewFault):
    """ This can be done programatically really """
    # Would obtain all machine_ids from database

    machine_ids_criteras = {
        machine_id: f"Alert mentions machine ID: {machine_id}" for machine_id, _, _ in KNOWLEDGE_GRAPH 
    }

    questions = {
        "target_machine": {
            "type": "choice",
            "instructions": "Which machine is the user asking about?",
            # Would obtain all machine_ids from database

            "criteria": machine_ids_criteras
        }
    }

    probablities = gatekeeper.predict(state["alert_message"], questions)
    return {"machine_id": probablities["answers"]["target_machine"]["choice"]} #, **state} 

def node__enrich_state_with_metadata(state: State__IsNewFault):
    """ RAG knowledge graph - Obtaining logs regarding the current machine """
    m_id = state["machine_id"]
    m_logs = [
        obj for subj, rel, obj in KNOWLEDGE_GRAPH
        if subj == m_id and rel == "HAS_LOG"
    ]
    return {"machines_meta": m_logs}

def node__sys1_false_alarm_detection(state: State__IsNewFault):
    """ Filter this alert if logs have indications of this and chose to supress it """

    meta_logs_enriched_states = [log for id_, log in enumerate(state["machines_meta"])]

    preliminary_commonality_check = {
        log_id: {
            "type": "noul",
            "instructions": f"Does this log, describe anything relating to this anomaly alert message: '{state['alert_message']}'",
        }
        for log_id in range(len(meta_logs_enriched_states))
    } 

    # Check if machine logs mentions anything common to this alert
    log_commonalities = []
    for log_id, check_case in preliminary_commonality_check.items():
        print(meta_logs_enriched_states[log_id])
        print(check_case)
        
        prob = gatekeeper.predict(meta_logs_enriched_states[log_id], {"has_commonality": check_case})
        log_has_commonalities:bool = prob["answers"]["has_commonality"]["noul"] > NOUL_THRESHOLD
        
        if log_has_commonalities:
            log_commonalities.append(meta_logs_enriched_states[log_id])


    if len(log_commonalities) == 0:
        return {"s1__filter_choice": "false_positive", "s1__confident": True}
    


    # Else check over common logs for any hints noted to supress the warning.
    supress_check = {
        log_id: {
            "type": "noul",
            "instructions": f"Does this machine log have indications of supressing this particular anomaly alert: '{state['alert_message']}'",
        }
        for log_id in range(len(log_commonalities))
    } 

    for (id_, check_case), log in zip(supress_check.items(), log_commonalities):
        # Then check if the machine's log(s) mentions ignoring
        prob = gatekeeper.predict(log, {"mentions_suppression": check_case})
        supress_warning:bool = prob["answers"]["mentions_suppression"]["noul"] > NOUL_THRESHOLD
        confident:bool = prob["answers"]["mentions_suppression"]["confidence"] > CONF_THRESHOLD


        if supress_warning and confident:
            return {"s1__filter_choice": "false_positive", "s1__confident": True}

    if not confident:
        return {"s1__confident": False}
        


##### LLM HANDLE - Only if needed
def llm_handle(state: State__IsNewFault):
    # Load a LLM model in
    print(f"LLM invoked\n\nstate:\n{state}")



    # LLM Had to take over...
    
    # # Sys 1 was unsure
    # is_sys1_confidence_issue:bool = state["s1__confidence"] < CONF_THRESHOLD
    # # Sys 1 thinks this is an unforeseen fault (possibly catastrophous)
    # is_sys1_declared_new_fault:bool = state["s1__is_known_alert"] < .3
    ... 

    return END

def noul_to_bool(threshold:float = NOUL_THRESHOLD) -> bool:
    pass

def node__route__esculate_to_llm(
        state: State__IsNewFault
        ) -> Literal["__end__", "LLM_handle"]:

    if not state["s1__confident"]:
        return "LLM_handle"

    if state["s1__filter_choice"] == "true_positive":
        return "LLM_handle"

    # Else    
    return END



if __name__ == "__main__":

    builder = StateGraph(State__IsNewFault)
    builder.add_node("identify_machine", node__identify_machine_id)
    builder.add_node("state_meta_RAG", node__enrich_state_with_metadata)
    builder.add_node("check_logs_for_FP", node__sys1_false_alarm_detection)
    builder.add_node("LLM_handle", llm_handle)


    builder.add_edge(START, "identify_machine")
    builder.add_edge("identify_machine", "state_meta_RAG")
    builder.add_edge("state_meta_RAG", "check_logs_for_FP")
    builder.add_conditional_edges("check_logs_for_FP", node__route__esculate_to_llm, path_map={
        END: END,
        "LLM_handle": "LLM_handle"
    })

    # builder.add_edge("check_logs_for_FP", END)


    graph = builder.compile()

    anomaly_alert_state = {
        # true_positive_escalate according to the knowledge graph
        "alert_message": "ALERT MACHINE 377.: Occasional torque anomalies on joint." 
    }

    FP_verdict = graph.invoke(anomaly_alert_state)
    # If this is an unknown foreseen fault, send to LLM, also give metrics computed to LLM (RUL, MSE) to put this information into the log
    # Returns confidence also, if low, then push this to LLM.