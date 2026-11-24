"""
Per-machine (knowledge-graph style) alert suppression dataset.

A fixed fleet of machines each has a persistent log history (what a KG query
MATCH (m:Machine {id: X})-[:HAS_LOG]->(l) would return). Several incoming alerts are then
fired at each machine. Ground truth is computed by a rule engine over that machine's history:

  SILENCE  (false positive): the same signature (subsystem + metric + axis + location) is already
                             noted on THIS machine as benign / known / open.
  ESCALATE (true positive):  the signature is new for this machine, or the earlier note no longer applies
                             (fixed, waiver expired, exceeded waived limit) or only concerns another machine.
Descriptor words (Frequent / Subtle / Intermittent ...) do NOT change the signature.
"""
import random, json, csv, os
from datetime import datetime, timedelta
from collections import Counter

# ---------------------------------------------------------------- signatures
SIGS = {  # sig: (group, loc_kind, has_axis)
 "vib":          ("bearing", "bearing", True),
 "btemp":        ("bearing", "bearing", False),
 "spindle_speed":("spindle", None, False),
 "spindle_load": ("spindle", None, False),
 "hyd_pressure": ("hydraulic", "circuit", False),
 "hyd_temp":     ("hydraulic", None, False),
 "coolant_flow": ("coolant", None, False),
 "coolant_conc": ("coolant", None, False),
 "robot_torque": ("robot", "joint", False),
 "robot_drift":  ("robot", None, False),
 "belt_drift":   ("conveyor", None, False),
 "conv_current": ("conveyor", None, False),
 "defect_rate":  ("vision", None, False),
}
# templates; the LAST one in each list is TEST-ONLY phrasing
ALERT_T = {
 "vib": ["{D} {ax}-axis vibrational anomalies detected on {L}.", "Elevated {ax}-axis vibration RMS on {L}.",
         "{ax}-axis vibration spectrum shift on {L} (1x/2x harmonics)."],
 "btemp": ["{D} temperature rise detected on {L}.", "{L} temperature trending above baseline.",
           "Thermal anomaly on {L}: delta-T exceeds model prediction."],
 "spindle_speed": ["{D} spindle speed nearing max limit.", "Spindle RPM exceeding 95% of rated maximum.",
                   "Spindle overspeed margin reduced."],
 "spindle_load": ["{D} spindle load fluctuations beyond 3-sigma.", "Spindle motor current spike detected.",
                  "Spindle torque signature outside learned envelope."],
 "hyd_pressure": ["{D} hydraulic pressure drops on {L}.", "Hydraulic pressure oscillation outside expected band on {L}.",
                  "{L} pressure below setpoint under load."],
 "hyd_temp": ["{D} hydraulic oil temperature excursions.", "Hydraulic reservoir temperature above predicted range.",
              "Oil temperature anomaly in hydraulic unit."],
 "coolant_flow": ["{D} coolant flow dips below threshold.", "Coolant pump pressure low.",
                  "Coolant delivery rate deviates from model."],
 "coolant_conc": ["{D} coolant concentration out of range.", "Coolant refractometer reading deviates from model.",
                  "Coolant mix ratio anomaly."],
 "robot_torque": ["{D} torque anomalies on {L}.", "Unexpected servo torque pattern on {L}.",
                  "{L} torque deviates from learned profile."],
 "robot_drift": ["{D} positional repeatability drift detected.", "TCP positioning error trending upward.",
                 "Robot accuracy degradation vs calibration baseline."],
 "belt_drift": ["{D} belt tracking drift detected.", "Conveyor belt lateral offset exceeding tolerance.",
                "Belt alignment anomaly."],
 "conv_current": ["{D} conveyor drive current above baseline.", "Conveyor motor load anomaly detected.",
                  "Drive current profile outside expected range."],
 "defect_rate": ["{D} defect rate spikes on optical inspection.", "Reject ratio above control limit.",
                 "Inspection fail count outside process band."],
}
NOUN = {"vib": "{ax}-axis vibration on {L}", "btemp": "{L} temperature", "spindle_speed": "spindle speed near max",
        "spindle_load": "spindle load fluctuation", "hyd_pressure": "hydraulic pressure drops on {L}",
        "hyd_temp": "hydraulic oil temperature", "coolant_flow": "low coolant flow",
        "coolant_conc": "coolant concentration drift", "robot_torque": "torque anomalies on {L}",
        "robot_drift": "robot positional drift", "belt_drift": "belt tracking drift",
        "conv_current": "conveyor motor current", "defect_rate": "optical defect rate"}
DESC_TRAIN = ["Frequent", "Subtle", "Intermittent", "Sporadic", "Persistent", "Slight", "Repeated"]
DESC_TEST_ONLY = ["Marginal", "Minor", "Recurring", "Occasional"]
GROUP_SIBLINGS = {}
for s, (g, _, _) in SIGS.items(): GROUP_SIBLINGS.setdefault(g, []).append(s)

# ---------------------------------------------------------------- log templates (last 2 = test-only)
BENIGN_ANNOT = [
 "Technician review: {noun} is a known, benign condition on this machine. No action needed.",
 "Marked {noun} alerts as expected behaviour, caused by {cause}.",
 "Ack by maintenance: {noun} considered normal for this unit, suppress repeat alerts.",
 "Reliability eng: {noun} within acceptable envelope for MACHINE {mid}; do not escalate.",
 "Signed off {noun} as a nuisance alert after inspection.",
 "Nothing to worry about re {noun} here, it has behaved like this since commissioning.",
]
OPEN_ISSUE = [
 "WO-{wo} raised: {noun} confirmed on MACHINE {mid}, {action} scheduled. Alerts expected until repair.",
 "Known fault: {noun}. Repair booked ({action}); keep running until the window.",
 "Reliability eng confirmed {noun}; part on order, {action} planned. No new ticket needed for repeats.",
 "Issue logged for {noun}, awaiting {action}. Operators informed.",
 "Defect tracker: {noun} is an open item pending {action}.",
 "Spares for {action} due next week; {noun} remains a tracked open issue.",
]
FIXED = [
 "WO-{wo} closed: {noun} root cause repaired ({action} done). Machine restored to normal.",
 "{action} completed on MACHINE {mid}; {noun} resolved, issue closed.",
 "Repair verified after {action}: {noun} back within spec, ticket closed.",
 "Post-repair check passed ({action}). {noun} no longer expected.",
 "Maintenance closed out the {noun} problem after {action}.",
 "{action} finished and signed off; the {noun} fault is cleared.",
]
OTHER_MACHINE = [
 "Same {noun} pattern seen on MACHINE {other} last month, fixed there with {action}.",
 "FYI MACHINE {other} had {noun} and it was benign; unrelated to this unit.",
 "Cross-machine note: MACHINE {other} reported {noun}, resolved by {action}.",
 "MACHINE {other} suppressed alerts for {noun} after review.",
 "Engineering memo: {noun} observed on MACHINE {other} only.",
 "Heads-up from the other line: {noun} on MACHINE {other}, cause was {action}.",
]
CAUSES = ["a known sensor placement offset", "a long-standing calibration offset", "normal process behaviour for this product mix",
          "a resonance with the floor mount", "ageing but in-spec components", "ambient temperature swings"]
ACTIONS = ["bearing swap", "coupling realignment", "seal replacement", "sensor re-mount", "belt retension",
           "firmware patch", "pump rebuild", "regrind", "recalibration"]
NOISE = [
 "MACHINE {mid}: coolant topped up during shift",
 "MACHINE {mid}: filter replaced, no findings",
 "Operator note: tooling changed on MACHINE {mid}",
 "Firmware v3.{v} applied to MACHINE {mid} controller",
 "PM completed on MACHINE {mid}; routine inspection of bearings, no findings",
 "Cycle count milestone reached on MACHINE {mid}",
 "Shift report: MACHINE {mid} normal operation",
 "Calibration check passed on MACHINE {mid}",
 "Guard door sensor on MACHINE {mid} cleaned",
 "MACHINE {mid} lubrication round completed",
 "Operator reported a scratch on the HMI of MACHINE {mid}",
 "Work order WO-{wo} scheduled for MACHINE {mid} (non-critical)",
 "MACHINE {mid} moved to night shift schedule",
 "Spindle warm-up routine executed on MACHINE {mid}",
 "Safety inspection tag renewed on MACHINE {mid}",
 "MACHINE {mid} idle for 2h waiting on material",
 # test-only (last 4)
 "Housekeeping crew wiped down MACHINE {mid} enclosure",
 "MACHINE {mid} energy meter read and logged",
 "Training run on MACHINE {mid} with new apprentice",
 "Network cable to MACHINE {mid} gateway re-seated",
]
NOISE_TEST_ONLY = NOISE[-4:]
SOURCES_ANNOT = ["maintenance", "reliability_eng", "operator", "technician_review"]
SOURCES_NOISE = ["maintenance", "operator", "MES", "calibration"]

SILENCE_STATUSES = {"benign_annotated", "prior_alert_only", "annotation_only", "open_issue"}
STATUS_W = [("benign_annotated", 25), ("prior_alert_only", 20), ("annotation_only", 14), ("open_issue", 10),
            ("fixed", 12), ("waiver_expired", 8), ("other_machine_ref", 11)]

# ---------------------------------------------------------------- helpers
def loc_phrase(sig, loc):
    kind = SIGS[sig][1]
    if kind is None: return ""
    return kind + (f" {loc}" if loc is not None else "")

def make_key(sig, rng, numbered):
    _, kind, has_axis = SIGS[sig]
    axis = rng.choice(["x", "y", "z"]) if has_axis else None
    loc = None
    if kind and numbered:
        loc = {"bearing": rng.randint(1, 4), "joint": rng.randint(1, 6), "circuit": rng.choice(["A", "B"])}[kind]
    return (sig, axis, loc)

def render_alert(key, rng, split, allow_unseen):
    sig, axis, loc = key
    ts = ALERT_T[sig]
    n_ok = len(ts) if (split == "test" and allow_unseen) else len(ts) - 1
    ti = rng.randrange(n_ok)
    pool = DESC_TRAIN + (DESC_TEST_ONLY if (split == "test" and allow_unseen) else [])
    d = rng.choice(pool)
    text = ts[ti].format(D=d, ax=axis, L=loc_phrase(sig, loc))
    unseen = (ti == len(ts) - 1) or d in DESC_TEST_ONLY
    return text, unseen

def noun(key):
    sig, axis, loc = key
    return NOUN[sig].format(ax=axis, L=loc_phrase(sig, loc))

def pick(tmpls, rng, split, unseen_prob=0.5):
    if split == "test" and rng.random() < unseen_prob: i = rng.randrange(len(tmpls))
    else: i = rng.randrange(len(tmpls) - 2)
    return tmpls[i], i >= len(tmpls) - 2

def date(dt): return dt.strftime("%Y-%m-%d")

# ---------------------------------------------------------------- machine history
def build_machine(mid, split, rng):
    numbered = rng.random() < 0.7
    n_rec = rng.choices([0, 1, 2, 3], [12, 38, 32, 18])[0]
    logs = []   # dicts: time, source, text, tag
    records = []
    unseen_log = False
    used = set()
    for _ in range(n_rec):
        for _try in range(20):
            key = make_key(rng.choice(list(SIGS)), rng, numbered)
            if key not in used: break
        else: continue
        used.add(key)
        status = rng.choices([s for s, _ in STATUS_W], [w for _, w in STATUS_W])[0]
        limit = None
        valid_until = None
        t1 = datetime(2026, 6, 1) + timedelta(days=rng.randint(0, 80 if status == "waiver_expired" else 110), hours=rng.randint(6, 20))
        nn = noun(key); act = rng.choice(ACTIONS)
        fmt = dict(noun=nn, mid=mid, wo=rng.randint(1000, 9999), action=act, cause=rng.choice(CAUSES), other=rng.randint(1, 999))
        idxs = []
        def add(t, src, text, tag):
            logs.append(dict(time=t, source=src, text=text, tag=tag, rec=len(records))); idxs.append(len(logs) - 1)
        if status in ("benign_annotated", "waiver_expired", "annotation_only"):
            tm, u = pick(BENIGN_ANNOT, rng, split); unseen_log |= u
            text = tm.format(**fmt)
            if status == "benign_annotated" and rng.random() < 0.3:
                limit = rng.choice([1.5, 2.0, 2.5, 3.0]); text += f" Acceptable up to {limit}x baseline."
            if status == "benign_annotated" and rng.random() < 0.3:
                valid_until = datetime(2026, 12, 1) + timedelta(days=rng.randint(0, 90)); text += f" Valid until {date(valid_until)}."
            if status == "waiver_expired":
                valid_until = t1 + timedelta(days=rng.randint(14, 40)); text += f" Valid until {date(valid_until)}."
            if status != "annotation_only":
                add(t1, "alert_system", f"ALERT MACHINE {mid}.: " + render_alert(key, rng, "train", False)[0], "alert")
            add(t1 + timedelta(days=rng.randint(0, 3), hours=rng.randint(1, 10)), rng.choice(SOURCES_ANNOT), text, "disposition")
        elif status == "prior_alert_only":
            add(t1, "alert_system", f"ALERT MACHINE {mid}.: " + render_alert(key, rng, "train", False)[0], "alert")
        elif status == "open_issue":
            tm, u = pick(OPEN_ISSUE, rng, split); unseen_log |= u
            add(t1, "alert_system", f"ALERT MACHINE {mid}.: " + render_alert(key, rng, "train", False)[0], "alert")
            add(t1 + timedelta(days=rng.randint(0, 3), hours=3), rng.choice(SOURCES_ANNOT), tm.format(**fmt), "disposition")
        elif status == "fixed":
            tm, u = pick(FIXED, rng, split); unseen_log |= u
            add(t1, "alert_system", f"ALERT MACHINE {mid}.: " + render_alert(key, rng, "train", False)[0], "alert")
            add(t1 + timedelta(days=rng.randint(4, 25), hours=2), rng.choice(SOURCES_ANNOT), tm.format(**fmt), "disposition")
        elif status == "other_machine_ref":
            tm, u = pick(OTHER_MACHINE, rng, split); unseen_log |= u
            add(t1, rng.choice(SOURCES_ANNOT), tm.format(**fmt), "other_machine")
        records.append(dict(key=key, status=status, limit=limit, valid_until=valid_until, log_idx=idxs))
    # noise
    pool = NOISE[:-4] if split == "train" else NOISE[:-4] + NOISE_TEST_ONLY * 2
    for tm in rng.sample(pool, rng.randint(3, 8)):
        logs.append(dict(time=datetime(2026, 6, 1) + timedelta(days=rng.randint(0, 120), hours=rng.randint(0, 23)),
                         source=rng.choice(SOURCES_NOISE),
                         text=tm.format(mid=mid, v=rng.randint(0, 9), wo=rng.randint(1000, 9999)), tag="noise", rec=None))
    order = sorted(range(len(logs)), key=lambda i: logs[i]["time"])
    remap = {old: new for new, old in enumerate(order)}
    logs = [logs[i] for i in order]
    for r in records: r["log_idx"] = [remap[i] for i in r["log_idx"]]
    for new, l in enumerate(logs): l["log_id"] = f"M{mid}-L{new}"
    return dict(mid=mid, numbered=numbered, logs=logs, records=records, unseen_log=unseen_log)

# ---------------------------------------------------------------- ground truth
def decide(machine, key, dev):
    """returns (action, reason, supporting_log_idx, matched_status)"""
    sig, axis, loc = key
    for r in machine["records"]:
        if r["key"] == key:
            s = r["status"]
            if s == "fixed": return "ESCALATE", "recurrence_after_fix", r["log_idx"], s
            if s == "waiver_expired": return "ESCALATE", "waiver_expired", r["log_idx"], s
            if s == "other_machine_ref": return "ESCALATE", "other_machine_only", r["log_idx"], s
            if s == "benign_annotated" and r["limit"] is not None and dev > r["limit"]:
                return "ESCALATE", "exceeds_waived_limit", r["log_idx"], s
            reason = {"benign_annotated": "benign_annotated", "prior_alert_only": "prior_alert_only",
                      "annotation_only": "annotation_only", "open_issue": "known_open_issue"}[s]
            return "SILENCE", reason, r["log_idx"], s
    if not machine["records"]: return "ESCALATE", "no_history", [], None
    for r in machine["records"]:
        if r["key"][0] == sig:
            return "ESCALATE", ("new_axis" if (sig == "vib" and r["key"][2] == loc) else "new_location"), [], None
    for r in machine["records"]:
        if SIGS[r["key"][0]][0] == SIGS[sig][0]: return "ESCALATE", "new_metric", [], None
    return "ESCALATE", "new_subsystem", [], None

def mutate(machine, rec, rng):
    sig, axis, loc = rec["key"]; numbered = machine["numbered"]
    opts = []
    if SIGS[sig][2]: opts.append("axis")
    if SIGS[sig][1] and numbered: opts.append("loc")
    if len(GROUP_SIBLINGS[SIGS[sig][0]]) > 1: opts.append("metric")
    opts.append("subsystem")
    m = rng.choice(opts)
    if m == "axis": return (sig, rng.choice([a for a in "xyz" if a != axis]), loc)
    if m == "loc":
        k = SIGS[sig][1]
        choices = {"bearing": [1, 2, 3, 4], "joint": [1, 2, 3, 4, 5, 6], "circuit": ["A", "B"]}[k]
        return (sig, axis, rng.choice([c for c in choices if c != loc]))
    if m == "metric":
        sib = [s for s in GROUP_SIBLINGS[SIGS[sig][0]] if s != sig][0]
        k = make_key(sib, rng, numbered)
        if SIGS[sib][1] == SIGS[sig][1] and numbered: k = (sib, k[1], loc)
        return k
    other = rng.choice([s for s in SIGS if SIGS[s][0] != SIGS[sig][0]])
    return make_key(other, rng, numbered)

def make_alerts(machine, split, rng, split_idx):
    out = []
    for _ in range(rng.randint(3, 5)):
        r = rng.random()
        if machine["records"] and r < 0.55: rec = rng.choice(machine["records"]); key = rec["key"]
        elif machine["records"] and r < 0.82: key = mutate(machine, rng.choice(machine["records"]), rng)
        else: key = make_key(rng.choice(list(SIGS)), rng, machine["numbered"])
        rec_for_limit = next((x for x in machine["records"] if x["key"] == key), None)
        if rec_for_limit and rec_for_limit["limit"] is not None:
            lim = rec_for_limit["limit"]
            dev = round(rng.uniform(lim * 1.1, lim * 2.0), 1) if rng.random() < 0.45 else round(rng.uniform(1.1, lim * 0.98), 1)
        else: dev = round(rng.uniform(1.1, 3.5), 1)
        t = datetime(2026, 10, 1) + timedelta(days=rng.randint(0, 42), hours=rng.randint(0, 23), minutes=rng.randint(0, 59))
        msg, unseen = render_alert(key, rng, split, True)
        action, reason, sup, status = decide(machine, key, dev)
        out.append((t, key, msg, unseen, dev, action, reason, sup, status))
    return out

EXPL = {
 "benign_annotated": "Same signature already reviewed and marked benign on this machine; wording/severity differences don't change the signature.",
 "prior_alert_only": "Same signature already appeared as an alert on this machine; it is noted, so the repeat is silenced.",
 "annotation_only": "A note on this machine already declares this signature normal/expected.",
 "known_open_issue": "Same signature is a tracked open issue (repair pending) on this machine.",
 "recurrence_after_fix": "Same signature was previously closed as repaired; recurrence after a fix is new information.",
 "waiver_expired": "The earlier benign waiver for this signature has expired.",
 "other_machine_only": "Only another machine's history mentions this signature; nothing is noted for this machine.",
 "exceeds_waived_limit": "Signature is waived, but only up to a stated limit; this alert exceeds it.",
 "new_axis": "Machine has this signal noted on a different axis only.",
 "new_location": "Machine has this signal noted on a different component location only (e.g. other bearing/joint/circuit).",
 "new_metric": "Machine has a related metric on the same component noted, but not this metric.",
 "new_subsystem": "Machine history covers other subsystems only.",
 "no_history": "No prior alert or note for any signature on this machine.",
}

def build(n_machines, split, seed, id_pool):
    rng = random.Random(seed)
    ids = rng.sample(id_pool, n_machines)
    samples, kg = [], []
    k = 0
    for mid in ids:
        m = build_machine(mid, split, rng)
        for l in m["logs"]:
            kg.append(dict(log_id=l["log_id"], machine_id=mid, time=l["time"].strftime("%Y-%m-%d %H:%M"),
                           source=l["source"], text=l["text"], split=split))
        for (t, key, msg, unseen, dev, action, reason, sup, status) in make_alerts(m, split, rng, k):
            k += 1
            samples.append(dict(
                id=f"{split}-{k:04d}", split=split, machine_id=mid,
                alert_time=t.strftime("%Y-%m-%d %H:%M"),
                alert_text=f"ALERT MACHINE {mid}.: {msg}", alert_message=msg, deviation_x_baseline=dev,
                machine_logs=[dict(log_id=l["log_id"], time=l["time"].strftime("%Y-%m-%d %H:%M"), source=l["source"], text=l["text"]) for l in m["logs"]],
                label="false_positive_silence" if action == "SILENCE" else "true_positive_escalate",
                action=action, reason_code=reason,
                supporting_log_ids=[m["logs"][i]["log_id"] for i in sup],
                matched_signature=dict(subsystem=key[0], axis=key[1], location=key[2]),
                prior_status=status, explanation=EXPL[reason],
                unseen_alert_phrasing=bool(unseen) and split == "test",
                unseen_log_phrasing=bool(m["unseen_log"]) and split == "test"))
    return samples, kg

if __name__ == "__main__":
    out = "./output"; os.makedirs(out, exist_ok=True)
    pool = list(range(1, 1000))
    rng = random.Random(1); rng.shuffle(pool)
    train, kg_tr = build(300, "train", 11, pool[:600])
    test, kg_te = build(80, "test", 12, pool[600:])      # disjoint machine ids
    for name, d in (("train", train), ("test", test)):
        with open(f"{out}/{name}.jsonl", "w") as f:
            for r in d: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{out}/kg_logs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["log_id", "machine_id", "time", "source", "text", "split"]); w.writeheader()
        for r in kg_tr + kg_te: w.writerow(r)
    with open(f"{out}/dataset_flat.csv", "w", newline="") as f:
        cols = ["id", "split", "machine_id", "alert_time", "alert_text", "deviation_x_baseline", "machine_logs_text",
                "label", "reason_code", "supporting_log_ids", "prior_status", "explanation"]
        w = csv.DictWriter(f, cols); w.writeheader()
        for r in train + test:
            row = {c: r.get(c) for c in cols}
            row["machine_logs_text"] = "\n".join(f"[{l['time']}] {l['log_id']} ({l['source']}) {l['text']}" for l in r["machine_logs"])
            row["supporting_log_ids"] = ",".join(r["supporting_log_ids"])
            w.writerow(row)
    for name, d in (("train", train), ("test", test)):
        print(name, len(d), Counter(r["label"] for r in d)); print("  ", dict(Counter(r["reason_code"] for r in d)))