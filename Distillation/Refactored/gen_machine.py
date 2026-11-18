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


# ---------------------------------------------------------------- log templates (last 6 = test-only)
BENIGN_ANNOT = [
    "[STATUS: BENIGN_WAIVER] {noun} on MACHINE {mid} is a known baseline condition. Suppress repeat alerts.",
    "CMMS note: {noun} reviewed on MACHINE {mid}, classified harmless. No work order required.",
    "Reliability eng sign-off: {noun} is normal behaviour for this unit, attributed to {cause}. Do not escalate.",
    "Shift handover: ignore {noun} alarms on MACHINE {mid}, known nuisance trip, nothing to chase.",
    "Tech ticket comment: inspected this unit, {noun} is within its normal operating signature. Close repeat alerts as expected.",
    "Alert disposition: BENIGN. {noun} on MACHINE {mid} is a characteristic of this unit, linked to {cause}.",
    "Condition monitoring review complete; {noun} on MACHINE {mid} is a stable, expected baseline. Auto-suppress recurrences.",
    "Operator note: {noun} has always shown up on this unit and has never led to a fault. Safe to ignore.",
    "[STATUS: KNOWN / ACCEPTED] {noun} on MACHINE {mid} accepted by the reliability team as harmless; repeat alerts can be dismissed.",
    "ERP memo: no corrective action for {noun} on MACHINE {mid}. Behaviour is expected given {cause}.",
    "Maintenance planner: {noun} flagged again on this unit, reviewed and confirmed to be a benign artefact. Dismiss without a ticket.",
    "Baseline update: {noun} on MACHINE {mid} added to the normal-behaviour profile. Further alerts for it are noise.",
    "Vibration analyst comment: {noun} on this unit is a harmless signature caused by {cause}. No follow-up needed.",
    "Supervisor ack: we know about {noun} on MACHINE {mid}; it is expected and not a concern. Silence repeats.",
    "Commissioning carry-over: {noun} is part of how MACHINE {mid} normally runs. Not a fault.",
    "Engineering decision: {noun} on this unit is tolerated as normal. Alerts of this type should be suppressed.",
    # --- TEST-ONLY (last 6) ---
    "re: {noun} (MACHINE {mid}) -- yeah that's just how this one runs, ignore it :)",
    "Q: Is {noun} on MACHINE {mid} a problem? A: No. Chronic quirk of this unit, traced to {cause}. Disregard.",
    "MACHINE {mid} | topic: {noun} | verdict: nuisance, harmless | action: none | alerts: mute",
    "Walkdown findings - nothing abnormal; the {noun} reading on this unit is background behaviour. Leave it alone.",
    "Per long-standing engineering precedent, {noun} on MACHINE {mid} counts as normal wear-in character and should not page anyone.",
    "// Verified harmless: {noun} @ MACHINE {mid} is expected (cause: {cause}); don't raise tickets for it.",
]

OPEN_ISSUE = [
    "[STATUS: OPEN / PENDING REPAIR] WO-{wo}: {noun} confirmed on MACHINE {mid}. {action} scheduled; repeat alerts do not need a new ticket.",
    "CMMS entry WO-{wo}: {noun} on MACHINE {mid} is an active defect. {action} awaiting maintenance window.",
    "Reliability eng: {noun} on this unit is a confirmed, unresolved fault. Parts for {action} on order; no new ticket needed for repeats.",
    "Shift handover: {noun} on MACHINE {mid} is already logged under WO-{wo}. {action} is pending, keep running and monitor.",
    "Tech ticket comment: diagnosed {noun} on this unit, {action} required. Waiting on spares. Link any new alerts to WO-{wo}.",
    "Defect tracker: {noun} on MACHINE {mid} remains OPEN. Next step is {action}, date TBC.",
    "Alert disposition: KNOWN OPEN ISSUE. {noun} on this unit is tracked in WO-{wo}; {action} not yet carried out.",
    "Planner note: {action} for {noun} on MACHINE {mid} booked for the next planned stop. Issue still active until then.",
    "Operators informed: {noun} on this unit is a known fault awaiting {action}. Do not open duplicates.",
    "[STATUS: ACKNOWLEDGED / REPAIR PENDING] {noun} on MACHINE {mid}. Root cause identified as {cause}; {action} pending.",
    "Spares request raised for {action} to address {noun} on MACHINE {mid} (WO-{wo}). Problem persists until fitted.",
    "Risk assessment complete: machine may continue running with {noun} on this unit until {action} is done. WO-{wo} open.",
    "Engineering memo: {noun} on MACHINE {mid} traced to {cause}. Fix ({action}) approved but not yet performed; ticket remains open.",
    "Maintenance backlog item: {action} outstanding for {noun} on this unit. Repeat alerts are already covered by WO-{wo}.",
    "Condition monitoring: {noun} on MACHINE {mid} is a tracked, unresolved defect. Awaiting {action}; escalation already done.",
    "Handover to nights: nothing new on {noun} for this unit, it is the known open job (WO-{wo}), {action} still to do.",
    # --- TEST-ONLY (last 6) ---
    "WO-{wo} // status: still open // MACHINE {mid} // symptom: {noun} // plan: {action} (not done yet)",
    "We already know about {noun} on this unit - it's sitting in the queue waiting for {action}. Please don't log it again.",
    "pending: {action}. reason: {noun} on MACHINE {mid} (see WO-{wo}). machine runs degraded until then.",
    "Ticket {wo} remains unresolved; the {noun} fault on this unit stays live pending {action}, tentatively next shutdown.",
    "Known defect, fix outstanding: {noun}, MACHINE {mid}. Contractor to carry out {action} once parts land; duplicates to be merged into the existing job.",
    "Awaiting {action}; until completion expect {noun} to keep tripping on MACHINE {mid} -- already reported (job {wo}, cause: {cause}).",
]

FIXED = [
    "[STATUS: CLOSED / VERIFIED FIXED] WO-{wo}: {noun} on MACHINE {mid} resolved via {action}. Back to normal baseline.",
    "CMMS entry WO-{wo} closed: {action} completed on MACHINE {mid}, {noun} cleared and verified.",
    "Reliability eng sign-off: {noun} on this unit repaired by {action}; root cause was {cause}. Machine restored to normal operation.",
    "Shift handover: {noun} on MACHINE {mid} is fixed. {action} done and tested, WO-{wo} closed.",
    "Tech ticket comment: {action} carried out on this unit, {noun} no longer present after test run. Closing ticket.",
    "Repair verified: after {action}, {noun} on MACHINE {mid} is back within spec. Work order closed.",
    "Alert disposition: RESOLVED. {noun} on this unit eliminated by {action} (WO-{wo}).",
    "Post-repair validation passed on MACHINE {mid}: {noun} gone following {action}. Baseline re-established.",
    "[STATUS: RESOLVED] {noun} on this unit was fixed with {action}; fault no longer expected.",
    "Planner note: {action} finished for {noun} on MACHINE {mid}. Job WO-{wo} completed and signed off.",
    "Condition monitoring: following {action}, {noun} on this unit has returned to healthy levels. Case closed.",
    "Engineering memo: {noun} on MACHINE {mid} was caused by {cause}; permanently corrected via {action}. Ticket closed.",
    "Operators informed: {noun} on this unit has been repaired ({action}). Machine back in normal production.",
    "Maintenance close-out WO-{wo}: {action} done, {noun} on MACHINE {mid} confirmed rectified after 24h monitoring.",
    "Fault cleared: {noun} no longer occurs on this unit since {action}.",
    "Handover to nights: nothing outstanding on {noun} for MACHINE {mid}, it was repaired via {action} and WO-{wo} is closed.",
    # --- TEST-ONLY (last 6) ---
    "WO-{wo} // status: done // MACHINE {mid} // symptom: {noun} // remedy: {action} // result: normal",
    "Good news - the {noun} problem on this unit is sorted. {action} did the trick and the job is shut.",
    "closed. {action} performed, retest ok, {noun} on MACHINE {mid} no longer showing. (cause was {cause})",
    "Ticket {wo} has been completed; the {noun} fault on this unit was remedied by {action} and readings are nominal again.",
    "Rectification confirmed on MACHINE {mid}: {action} eliminated {noun}; QA sign-off given, no open items remain.",
    "Issue gone after {action} -- {noun} on this unit back in its healthy band, job {wo} archived.",
]

OTHER_MACHINE = [
    "[STATUS: OTHER UNIT] {noun} was observed on MACHINE {other}, not this machine. Fixed there with {action}.",
    "Cross-machine note: MACHINE {other} reported {noun} last month; resolved by {action}. No finding for this unit.",
    "FYI: {noun} on MACHINE {other} was reviewed and judged benign. Does not apply to this machine.",
    "CMMS entry WO-{wo}: {noun} repaired on MACHINE {other} via {action}. Raised for reference only.",
    "Reliability eng memo: {noun} seen on MACHINE {other} only; root cause {cause}. Nothing recorded against this unit.",
    "Shift handover: other line had {noun} on MACHINE {other}, sorted with {action}. No such issue noted here.",
    "Tech ticket comment: while at MACHINE {other}, saw {noun} and applied {action}. Different unit, not related to this one.",
    "Lessons learned: MACHINE {other} suffered {noun} due to {cause}. Shared for awareness; not observed on this machine.",
    "[STATUS: INFORMATIONAL / OTHER ASSET] {noun} on MACHINE {other} suppressed after engineering review.",
    "Engineering memo: {noun} observed on MACHINE {other} during audit. No equivalent condition has been recorded on this unit.",
    "Benchmarking note: MACHINE {other} showed {noun} and the fix was {action} (WO-{wo}).",
    "Planner note: {action} booked for {noun} on MACHINE {other}. This is a different asset to the one under review.",
    "Condition monitoring: {noun} flagged on neighbouring MACHINE {other}, benign per analyst. Unrelated to this unit.",
    "Spare parts log: {action} kit issued to MACHINE {other} to cure {noun}. Not for this machine.",
    "Heads-up from the other line: MACHINE {other} had {noun}, cause was {cause}.",
    "Maintenance meeting minutes: {noun} on MACHINE {other} discussed; outcome {action}. No action items for this unit.",
    # --- TEST-ONLY (last 6) ---
    "MACHINE {other} | issue: {noun} | outcome: {action} | applies to: that unit only",
    "Heard from the Line 2 crew that {noun} cropped up on MACHINE {other} -- they dealt with it via {action}, nothing to do with us.",
    "Peer review of MACHINE {other}: {noun} considered harmless there (cause: {cause}). Not transferable to other equipment.",
    "Audit trail excerpt - ticket {wo}, MACHINE {other}: {noun} cleared after {action}. Logged under that asset only.",
    "Over on MACHINE {other} they had {noun} too; whatever fixed it ({action}) was specific to that machine.",
    "Note to file: no relation to this unit, but {noun} was diagnosed on MACHINE {other} and handled by {action}.",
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
    if split == "test" and rng.random() < unseen_prob: 
        i = rng.randrange(len(tmpls))
    else: 
        # NOTE, after new scenarios update, now using 6 test cases.
        i = rng.randrange(len(tmpls) - 6)
    return tmpls[i], i >= len(tmpls) - 6

def date(dt): return dt.strftime("%Y-%m-%d")

# REFACTOR: 
# ---------------------------------------------------------------- machine history (PATCHED)
def build_machine(mid, split, rng):
    numbered = rng.random() < 0.7
    n_rec = rng.choices([0, 1, 2, 3], [12, 38, 32, 18])[0]
    logs = []
    records = []
    unseen_log = False
    used = set()

    for _ in range(n_rec):
        for _try in range(20):
            key = make_key(rng.choice(list(SIGS)), rng, numbered)
            if key not in used:
                break
        else:
            continue
        used.add(key)

        status = rng.choices([s for s, _ in STATUS_W], [w for _, w in STATUS_W])[0]
        limit = None
        valid_until = None
        t1 = datetime(2026, 6, 1) + timedelta(
            days=rng.randint(0, 105), hours=rng.randint(6, 20)
        )
        nn = noun(key)
        act = rng.choice(ACTIONS)
        # Bug #3 Fix: guarantee other != mid
        other_mid = rng.choice([x for x in range(1, 1000) if x != mid])
        fmt = dict(
            noun=nn,
            mid=mid,
            wo=rng.randint(1000, 9999),
            action=act,
            cause=rng.choice(CAUSES),
            other=other_mid,
        )
        idxs = []

        def add(t, src, text, tag):
            logs.append(dict(time=t, source=src, text=text, tag=tag, rec=len(records)))
            idxs.append(len(logs) - 1)

        hist_dev = round(rng.uniform(1.1, 2.5), 1)
        hist_alert_msg = render_alert(key, rng, "train", False)[0]
        hist_alert_text = f"ALERT MACHINE {mid} ({hist_dev}x baseline): {hist_alert_msg}"

        if status in ("benign_annotated", "waiver_expired", "annotation_only"):
            tm, u = pick(BENIGN_ANNOT, rng, split)
            unseen_log |= u
            text = tm.format(**fmt)

            # Bug #3 Fix: add benign decoy cross-machine note ~25% of the time
            if rng.random() < 0.25:
                text += f" (Checked alongside MACHINE {other_mid}; confirmed normal on MACHINE {mid}.)"

            if status == "benign_annotated" and rng.random() < 0.35:
                limit = rng.choice([1.5, 2.0, 2.5, 3.0])
                text += f" Acceptable up to {limit}x baseline."

            # Bug #2 Fix: overlapping date window (Sep 15 - Dec 15) for BOTH active and expired waivers
            if status == "benign_annotated" and rng.random() < 0.35:
                valid_until = datetime(2026, 10, 2) + timedelta(days=rng.randint(0, 75))
                text += f" Valid until {date(valid_until)}."
            elif status == "waiver_expired":
                valid_until = datetime(2026, 9, 15) + timedelta(days=rng.randint(0, 55))
                text += f" Valid until {date(valid_until)}."

            if status != "annotation_only":
                add(t1, "alert_system", hist_alert_text, "alert")
            add(
                t1 + timedelta(days=rng.randint(0, 2), hours=rng.randint(1, 10)),
                rng.choice(SOURCES_ANNOT),
                text,
                "disposition",
            )

        elif status == "prior_alert_only":
            add(t1, "alert_system", hist_alert_text, "alert")

        elif status == "open_issue":
            tm, u = pick(OPEN_ISSUE, rng, split)
            unseen_log |= u
            add(t1, "alert_system", hist_alert_text, "alert")
            add(
                t1 + timedelta(days=rng.randint(0, 2), hours=3),
                rng.choice(SOURCES_ANNOT),
                tm.format(**fmt),
                "disposition",
            )

        elif status == "fixed":
            tm, u = pick(FIXED, rng, split)
            unseen_log |= u
            add(t1, "alert_system", hist_alert_text, "alert")
            add(
                t1 + timedelta(days=rng.randint(4, 20), hours=2),
                rng.choice(SOURCES_ANNOT),
                tm.format(**fmt),
                "disposition",
            )

        elif status == "other_machine_ref":
            tm, u = pick(OTHER_MACHINE, rng, split)
            unseen_log |= u
            add(t1, rng.choice(SOURCES_ANNOT), tm.format(**fmt), "other_machine")

        records.append(
            dict(key=key, status=status, limit=limit, valid_until=valid_until, log_idx=idxs)
        )

    # Noise logs
    pool = NOISE[:-4] if split == "train" else NOISE[:-4] + NOISE_TEST_ONLY * 2
    for tm in rng.sample(pool, rng.randint(3, 8)):
        other_mid = rng.choice([x for x in range(1, 1000) if x != mid])
        noise_txt = tm.format(mid=mid, v=rng.randint(0, 9), wo=rng.randint(1000, 9999))
        # Decoy cross-machine mention in noise
        if rng.random() < 0.15:
            noise_txt += f" (shared shift log with MACHINE {other_mid})"
        logs.append(
            dict(
                time=datetime(2026, 6, 1)
                + timedelta(days=rng.randint(0, 120), hours=rng.randint(0, 23)),
                source=rng.choice(SOURCES_NOISE),
                text=noise_txt,
                tag="noise",
                rec=None,
            )
        )

    order = sorted(range(len(logs)), key=lambda i: logs[i]["time"])
    remap = {old: new for new, old in enumerate(order)}
    logs = [logs[i] for i in order]
    for r in records:
        r["log_idx"] = [remap[i] for i in r["log_idx"]]
    for new, l in enumerate(logs):
        l["log_id"] = f"M{mid}-L{new}"

    return dict(
        mid=mid, numbered=numbered, logs=logs, records=records, unseen_log=unseen_log
    )


# ---------------------------------------------------------------- ground truth (unchanged logic)
def decide(machine, key, dev, alert_time):
    sig, axis, loc = key
    for r in machine["records"]:
        if r["key"] == key:
            s = r["status"]
            if s == "fixed":
                return "ESCALATE", "recurrence_after_fix", r["log_idx"], s
            if s == "waiver_expired":
                return "ESCALATE", "waiver_expired", r["log_idx"], s
            if s == "other_machine_ref":
                return "ESCALATE", "other_machine_only", r["log_idx"], s
            if s == "benign_annotated" and r["limit"] is not None and dev > r["limit"]:
                return "ESCALATE", "exceeds_waived_limit", r["log_idx"], s
            reason = {
                "benign_annotated": "benign_annotated",
                "prior_alert_only": "prior_alert_only",
                "annotation_only": "annotation_only",
                "open_issue": "known_open_issue",
            }[s]
            return "SILENCE", reason, r["log_idx"], s
    if not machine["records"]:
        return "ESCALATE", "no_history", [], None
    for r in machine["records"]:
        if r["key"][0] == sig:
            return (
                "ESCALATE",
                ("new_axis" if (sig == "vib" and r["key"][2] == loc) else "new_location"),
                [],
                None,
            )
    for r in machine["records"]:
        if SIGS[r["key"][0]][0] == SIGS[sig][0]:
            return "ESCALATE", "new_metric", [], None
    return "ESCALATE", "new_subsystem", [], None


def mutate(machine, rec, rng):
    sig, axis, loc = rec["key"]
    numbered = machine["numbered"]
    opts = []
    if SIGS[sig][2]:
        opts.append("axis")
    if SIGS[sig][1] and numbered:
        opts.append("loc")
    if len(GROUP_SIBLINGS[SIGS[sig][0]]) > 1:
        opts.append("metric")
    opts.append("subsystem")
    m = rng.choice(opts)
    if m == "axis":
        return (sig, rng.choice([a for a in "xyz" if a != axis]), loc)
    if m == "loc":
        k = SIGS[sig][1]
        choices = {
            "bearing": [1, 2, 3, 4], 
            "joint": [1, 2, 3, 4, 5, 6],
            "circuit": ["A", "B"],
        }[k]
        return (sig, axis, rng.choice([c for c in choices if c != loc]))
    if m == "metric":
        sib = [s for s in GROUP_SIBLINGS[SIGS[sig][0]] if s != sig][0]
        k = make_key(sib, rng, numbered)
        if SIGS[sib][1] == SIGS[sig][1] and numbered:
            k = (sib, k[1], loc)
        return k
    other = rng.choice([s for s in SIGS if SIGS[s][0] != SIGS[sig][0]])
    return make_key(other, rng, numbered)


def make_alerts(machine, split, rng, split_idx):
    out = []
    # Rebalance training alerts to ~50/50 SILENCE/ESCALATE; keep val/test at original 70/30

    p_exact = 0.76 if split == "train"  or split == "val" else 0.55
    p_mutate = 0.90 if split == "train" or split == "val" else 0.82

    for _ in range(rng.randint(3, 5)):
        r = rng.random()
        if machine["records"] and r < p_exact:
            rec = rng.choice(machine["records"])
            key = rec["key"]
        elif machine["records"] and r < p_mutate:
            key = mutate(machine, rng.choice(machine["records"]), rng)
        else:
            key = make_key(rng.choice(list(SIGS)), rng, machine["numbered"])

        rec_match = next((x for x in machine["records"] if x["key"] == key), None)


        # Bug #1 Fix: sample dev cleanly around waived limit when present
        if rec_match and rec_match["limit"] is not None:
            lim = rec_match["limit"]
            dev = (
                round(rng.uniform(lim * 1.1, lim * 2.0), 1)
                if rng.random() < 0.45
                else round(rng.uniform(1.1, lim * 0.98), 1)
            )
        else:
            dev = round(rng.uniform(1.1, 3.5), 1)

        # Bug #2 Fix: ensure alert_time strictly aligns with active vs expired waiver dates
        latest_log_time = max((l["time"] for l in machine["logs"]), default=datetime(2026, 10, 1))
        min_alert_time = max(datetime(2026, 10, 1), latest_log_time + timedelta(hours=1))

        if rec_match and rec_match["status"] == "waiver_expired" and rec_match["valid_until"]:
            # Alert MUST occur AFTER valid_until
            low = max(min_alert_time, rec_match["valid_until"] + timedelta(days=1))
            t = low + timedelta(days=rng.randint(0, 25), hours=rng.randint(0, 23))
        elif (
            rec_match
            and rec_match["status"] == "benign_annotated"
            and rec_match["valid_until"]
        ):
            # Alert MUST occur BEFORE valid_until
            high = rec_match["valid_until"] - timedelta(days=1)
            if high > min_alert_time:
                span = (high - min_alert_time).days
                t = min_alert_time + timedelta(
                    days=rng.randint(0, max(0, span)), hours=rng.randint(0, 23)
                )
            else:
                # Push valid_until forward so alert remains genuinely valid
                rec_match["valid_until"] = min_alert_time + timedelta(days=rng.randint(5, 30))
                for idx in rec_match["log_idx"]:
                    if "Valid until " in machine["logs"][idx]["text"]:
                        old_txt = machine["logs"][idx]["text"]
                        machine["logs"][idx]["text"] = (
                            old_txt.split("Valid until ")[0]
                            + f"Valid until {date(rec_match['valid_until'])}."
                        )
                t = min_alert_time + timedelta(hours=rng.randint(1, 48))
        else:
            t = min_alert_time + timedelta(
                days=rng.randint(0, 35), hours=rng.randint(0, 23), minutes=rng.randint(0, 59)
            )

        msg, unseen = render_alert(key, rng, split, True)
        action, reason, sup, status = decide(machine, key, dev, t)
        out.append((t, key, msg, unseen, dev, action, reason, sup, status))
    return out


# ---------------------------------------------------------------- dataset builder (PATCHED)
def format_laya_prompt(alert_time_str, alert_text, logs):
    """Bug #4 Fix: clean, leak-free prompt without log_id prefixes."""
    if logs:
        log_lines = "\n".join(
            f"[{l['time']}] ({l['source']}) {l['text']}" for l in logs
        )
    else:
        log_lines = "(No prior history on record for this machine)"

    return (
        f"Current Time: {alert_time_str}\n"
        f"Incoming Alert: {alert_text}\n\n"
        f"Machine Log History:\n{log_lines}\n\n"
        f"Should this alert be silenced as benign/known or escalated as a new/active issue?"
    )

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
            kg.append(
                dict(
                    log_id=l["log_id"],
                    machine_id=mid,
                    time=l["time"].strftime("%Y-%m-%d %H:%M"),
                    source=l["source"],
                    text=l["text"],
                    split=split,
                )
            )
        for (t, key, msg, unseen, dev, action, reason, sup, status) in make_alerts(
            m, split, rng, k
        ):
            k += 1
            alert_time_str = t.strftime("%Y-%m-%d %H:%M")
            # Bug #1 Fix: include deviation directly in alert_text
            alert_text = f"ALERT MACHINE {mid} ({dev}x baseline): {msg}"
            formatted_logs = [
                dict(
                    log_id=l["log_id"],
                    time=l["time"].strftime("%Y-%m-%d %H:%M"),
                    source=l["source"],
                    text=l["text"],
                )
                for l in m["logs"]
            ]
            samples.append(
                dict(
                    id=f"{split}-{k:04d}",
                    split=split,
                    machine_id=mid,
                    alert_time=alert_time_str,
                    alert_text=alert_text,
                    alert_message=msg,
                    deviation_x_baseline=dev,
                    prompt_text=format_laya_prompt(alert_time_str, alert_text, formatted_logs),
                    machine_logs=formatted_logs,
                    label="false_positive_silence"
                    if action == "SILENCE"
                    else "true_positive_escalate",
                    action=action,
                    reason_code=reason,
                    supporting_log_ids=[m["logs"][i]["log_id"] for i in sup],
                    matched_signature=dict(subsystem=key[0], axis=key[1], location=key[2]),
                    prior_status=status,
                    explanation=EXPL[reason],
                    unseen_alert_phrasing=bool(unseen) and split == "test",
                    unseen_log_phrasing=bool(m["unseen_log"]) and split == "test",
                )
            )
    return samples, kg


if __name__ == "__main__":
    # Check placeholder validity after update:
    fmt_test = dict(noun="x-axis vibration on bearing 1", mid=1, wo=1000, action="bearing swap", cause="offset", other=2)
    for name, lst in [("BENIGN_ANNOT", BENIGN_ANNOT), ("OPEN_ISSUE", OPEN_ISSUE), ("FIXED", FIXED), ("OTHER_MACHINE", OTHER_MACHINE)]:
        assert len(lst) == 20, f"{name} has {len(lst)} items"
        for s in lst:
            _ = s.format(**fmt_test)
    print("All 80 templates validated cleanly!")



    out = "./machine_kg"
    os.makedirs(out, exist_ok=True)
    pool = list(range(1, 1000))
    rng = random.Random(1)
    rng.shuffle(pool)

    # Disjoint machine pools for train (240), val (60), and test (80)
    train, kg_tr = build(240, "train", 11, pool[:480])
    val, kg_va = build(60, "val", 13, pool[480:600])
    test, kg_te = build(80, "test", 12, pool[600:])

    for name, d in (("train", train), ("val", val), ("test", test)):
        with open(f"{out}/{name}.jsonl", "w") as f:
            for r in d:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(f"{out}/kg_logs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["log_id", "machine_id", "time", "source", "text", "split"])
        w.writeheader()
        for r in kg_tr + kg_va + kg_te:
            w.writerow(r)

    with open(f"{out}/dataset_flat.csv", "w", newline="") as f:
        cols = [
            "id",
            "split",
            "machine_id",
            "alert_time",
            "alert_text",
            "deviation_x_baseline",
            "prompt_text",
            "label",
            "reason_code",
            "supporting_log_ids",
            "prior_status",
            "explanation",
        ]
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in train + val + test:
            row = {c: r.get(c) for c in cols}
            row["supporting_log_ids"] = ",".join(r["supporting_log_ids"])
            w.writerow(row)

    for name, d in (("train", train), ("val", val), ("test", test)):
        print(name, len(d), Counter(r["label"] for r in d))
        print("  ", dict(Counter(r["reason_code"] for r in d)))
