"""
=============================================================================
TIMETABLE SCHEDULING - Mathematical Modeling Assignment
Department of Computer Science - University of Yaounde I
=============================================================================

USAGE:
    Place room.json and subject.json in the same folder as this script, then:
        pip install ortools
        python timetable_scheduling.py

MATHEMATICAL MODEL:
-------------------
Decision Variable:
    x[c, s, r, d, p] ∈ {0, 1}
    = 1 if class c takes subject s in room r on day d at period p

Constraints:
    C1: No class scheduled in 2+ rooms at same time
        ∑_{s,r} x[c,s,r,d,p] ≤ 1   ∀ c, d, p

    C2: Each subject scheduled exactly once per week
        ∑_{r,d,p} x[c,s,r,d,p] = 1  ∀ c, s ∈ curriculum(c)

    C3: No room hosts 2+ classes at same time
        ∑_{c,s} x[c,s,r,d,p] ≤ 1   ∀ r, d, p

    C4: No teacher teaches 2+ classes at same time
        ∑_{c, s:teacher(s)=t, r} x[c,s,r,d,p] ≤ 1  ∀ t, d, p

    C5: Class only takes subjects from its curriculum (enforced by variable scope)

Objective:
    Maximize ∑ x[c,s,r,d,p] * w[p]
    where morning periods get higher weights → maximizes schedules before noon
=============================================================================
"""

import json
import os
from ortools.sat.python import cp_model


# =============================================================================
# LOAD JSON FILES
# =============================================================================

def load_json(filename):
    """Load a JSON file from the same directory as this script."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n[ERROR] '{filename}' not found.\n"
            f"  Expected at: {path}\n"
            f"  Make sure room.json and subject.json are in the same folder as this script.\n"
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# PARSE room.json  →  list of room dicts
# =============================================================================

def parse_rooms(room_json):
    """
    Expects room.json structure:
        { "Informatique": [ { "num": ..., "capacite": ..., "batiment": ... }, ... ] }

    Returns a flat list of rooms.
    """
    # Support both { "Informatique": [...] } and a direct list
    if isinstance(room_json, dict):
        # Take the first key's list (e.g. "Informatique")
        rooms = []
        for key, val in room_json.items():
            if isinstance(val, list):
                rooms.extend(val)
        return rooms
    elif isinstance(room_json, list):
        return room_json
    else:
        raise ValueError("[ERROR] room.json has unexpected structure.")


# =============================================================================
# PARSE subject.json  →  { "L1S1": [{code, name, lecturers}], "L1S2": [...], ... }
# =============================================================================

def parse_subjects(subject_json):
    """
    Expects subject.json structure:
        { "niveau": { "1": { "s1": { "subjects": [...] }, "s2": {...} }, "2": {...}, ... } }

    Returns:
        { "L1S1": [{"code": ..., "name": ..., "lecturers": [...]}, ...], "L1S2": [...], ... }

    - Skips subjects with empty/missing code or list-type names
    - Collects all lecturer names from any key containing "lecturer"
    """
    result = {}

    niveau = subject_json.get("niveau", subject_json)  # handle both with/without "niveau" wrapper

    for level_str, semesters in niveau.items():
        level = int(level_str)

        for sem_key, sem_data in semesters.items():
            sem_num     = sem_key[1]                   # "1" or "2"
            class_label = f"L{level}S{sem_num}"
            parsed      = []

            for subj in sem_data.get("subjects", []):
                code = subj.get("code", "")
                if isinstance(code, list):
                    code = code[0] if code else ""
                code = code.strip()

                name = subj.get("name", "")
                if isinstance(name, list):
                    # Some entries have a list as name — use code as fallback
                    name = code
                name = name.strip() if name else code

                if not code:   # skip entries with no code at all
                    continue

                # Collect all non-empty lecturer names from any lecturer-related field
                lecturers = set()
                for key, val in subj.items():
                    if "lecturer" in key.lower() and isinstance(val, list):
                        for v in val:
                            v = str(v).strip()
                            if v:
                                lecturers.add(v)

                parsed.append({
                    "code":      code,
                    "name":      name if name else code,
                    "lecturers": list(lecturers),
                })

            if parsed:
                result[class_label] = parsed

    return result


# =============================================================================
# CONFIGURATION
# =============================================================================

DAYS    = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
PERIODS = ["07:00-09:55", "10:05-12:55", "13:05-15:55", "16:05-18:55", "19:05-21:55"]
NUM_DAYS    = len(DAYS)      # 6
NUM_PERIODS = len(PERIODS)   # 5

# Higher weight = preferred slot.
# Morning slots (p=0 and p=1, i.e. before noon) get the highest weights
# so the objective function pushes as many courses as possible to the morning.
PERIOD_WEIGHTS = {
    0: 50,   # 07:00-09:55  ☀ before noon
    1: 40,   # 10:05-12:55  ☀ before noon
    2: 10,   # 13:05-15:55  afternoon
    3:  5,   # 16:05-18:55  late afternoon
    4:  1,   # 19:05-21:55  evening
}


# =============================================================================
# SOLVER
# =============================================================================

def solve_timetable():
    model  = cp_model.CpModel()
    solver = cp_model.CpSolver()

    # --- Load data from JSON files ---
    # Try both lowercase and uppercase filenames (Linux is case-sensitive)
    def load_any(names):
        for name in names:
            try:
                return load_json(name)
            except FileNotFoundError:
                continue
        raise FileNotFoundError(
            f"\n[ERROR] Could not find any of: {names}\n"
            f"  Make sure the JSON files are in the same folder as this script.\n"
        )

    print("  Loading rooms.json    ...", end=" ")
    rooms = parse_rooms(load_any(["rooms.json", "room.json", "ROOM.json"]))
    print(f"{len(rooms)} rooms loaded.")

    print("  Loading subjects.json ...", end=" ")
    SUBJECTS_DATA = parse_subjects(load_any(["subjects.json", "subject.json", "SUBJECT.json"]))
    classes       = sorted(SUBJECTS_DATA.keys())   # L1S1, L1S2, L2S1, ..., L4S2
    print(f"{len(classes)} classes loaded: {', '.join(classes)}")

    num_rooms = len(rooms)

    # --- Build flat subject list + per-class index lists ---
    all_subjects       = []
    subjects_per_class = {}

    for cls in classes:
        subjects_per_class[cls] = []
        for subj in SUBJECTS_DATA[cls]:
            idx = len(all_subjects)
            all_subjects.append(subj)
            subjects_per_class[cls].append(idx)

    num_subjects = len(all_subjects)

    # --- Build teacher → set of global subject indices ---
    teacher_subjects = {}
    for s_idx, subj in enumerate(all_subjects):
        for lect in subj["lecturers"]:
            lect = lect.strip()
            if lect:
                teacher_subjects.setdefault(lect, set()).add(s_idx)

    # ------------------------------------------------------------------
    # DECISION VARIABLES  x[c_idx, s_idx, r_idx, d, p] ∈ {0,1}
    # ------------------------------------------------------------------
    x = {}
    for c_idx, cls in enumerate(classes):
        for s_idx in subjects_per_class[cls]:
            for r_idx in range(num_rooms):
                for d in range(NUM_DAYS):
                    for p in range(NUM_PERIODS):
                        x[c_idx, s_idx, r_idx, d, p] = model.NewBoolVar(
                            f"x_{c_idx}_{s_idx}_{r_idx}_{d}_{p}"
                        )

    # ------------------------------------------------------------------
    # C1 — A class cannot attend 2+ sessions simultaneously
    #       ∑_{s,r} x[c,s,r,d,p] ≤ 1  ∀ c, d, p
    # ------------------------------------------------------------------
    for c_idx, cls in enumerate(classes):
        for d in range(NUM_DAYS):
            for p in range(NUM_PERIODS):
                model.AddAtMostOne(
                    x[c_idx, s_idx, r_idx, d, p]
                    for s_idx in subjects_per_class[cls]
                    for r_idx in range(num_rooms)
                )

    # ------------------------------------------------------------------
    # C2 — Each subject must be scheduled exactly once per week
    #       ∑_{r,d,p} x[c,s,r,d,p] = 1  ∀ c, s ∈ curriculum(c)
    # ------------------------------------------------------------------
    for c_idx, cls in enumerate(classes):
        for s_idx in subjects_per_class[cls]:
            model.AddExactlyOne(
                x[c_idx, s_idx, r_idx, d, p]
                for r_idx in range(num_rooms)
                for d in range(NUM_DAYS)
                for p in range(NUM_PERIODS)
            )

    # ------------------------------------------------------------------
    # C3 — A room cannot host 2+ classes at the same time
    #       ∑_{c,s} x[c,s,r,d,p] ≤ 1  ∀ r, d, p
    # ------------------------------------------------------------------
    for r_idx in range(num_rooms):
        for d in range(NUM_DAYS):
            for p in range(NUM_PERIODS):
                model.AddAtMostOne(
                    x[c_idx, s_idx, r_idx, d, p]
                    for c_idx, cls in enumerate(classes)
                    for s_idx in subjects_per_class[cls]
                )

    # ------------------------------------------------------------------
    # C4 — A teacher cannot teach 2+ sessions at the same time
    #       ∑_{c, s:teacher(s)=t, r} x[c,s,r,d,p] ≤ 1  ∀ t, d, p
    # ------------------------------------------------------------------
    for teacher, t_subjects in teacher_subjects.items():
        for d in range(NUM_DAYS):
            for p in range(NUM_PERIODS):
                involved = [
                    x[c_idx, s_idx, r_idx, d, p]
                    for c_idx, cls in enumerate(classes)
                    for s_idx in subjects_per_class[cls]
                    if s_idx in t_subjects
                    for r_idx in range(num_rooms)
                ]
                if len(involved) > 1:
                    model.AddAtMostOne(involved)

    # ------------------------------------------------------------------
    # OBJECTIVE — Maximize sessions before noon
    #   Maximize ∑ x[c,s,r,d,p] * w[p]
    # ------------------------------------------------------------------
    model.Maximize(sum(
        x[c_idx, s_idx, r_idx, d, p] * PERIOD_WEIGHTS[p]
        for c_idx, cls in enumerate(classes)
        for s_idx in subjects_per_class[cls]
        for r_idx in range(num_rooms)
        for d in range(NUM_DAYS)
        for p in range(NUM_PERIODS)
    ))

    # ------------------------------------------------------------------
    # SOLVE
    # ------------------------------------------------------------------
    solver.parameters.max_time_in_seconds = 60.0
    solver.parameters.log_search_progress = False

    W = 72
    print()
    print("=" * W)
    print("  TIMETABLE SCHEDULING SOLVER")
    print("  Dept. of Computer Science — University of Yaounde I")
    print("=" * W)
    print(f"  Rooms     : {num_rooms}")
    print(f"  Classes   : {len(classes)}  →  {', '.join(classes)}")
    print(f"  Subjects  : {num_subjects} total across all classes")
    print(f"  Slots     : {NUM_DAYS} days × {NUM_PERIODS} periods = {NUM_DAYS * NUM_PERIODS} slots/room")
    print(f"\n  Solving ...\n")

    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(f"  ✗ No solution found. Status: {solver.StatusName(status)}")
        return

    label = "OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE"
    print(f"  ✓ Solution found ({label})  |  Objective = {int(solver.ObjectiveValue())}\n")

    total_sessions   = 0
    morning_sessions = 0

    for c_idx, cls in enumerate(classes):
        print("=" * W)
        print(f"  TIMETABLE — {cls}")
        print("=" * W)
        print(f"  {'Day':<11} {'Period':<25} {'Room':<7}  Subject")
        print("  " + "─" * (W - 2))

        scheduled = []
        for s_idx in subjects_per_class[cls]:
            for r_idx in range(num_rooms):
                for d in range(NUM_DAYS):
                    for p in range(NUM_PERIODS):
                        if solver.Value(x[c_idx, s_idx, r_idx, d, p]):
                            scheduled.append((
                                d, p,
                                rooms[r_idx]["num"],
                                all_subjects[s_idx]["code"],
                                all_subjects[s_idx]["name"],
                            ))
                            total_sessions += 1
                            if p < 2:
                                morning_sessions += 1

        for d, p, room, code, name in sorted(scheduled):
            icon  = "☀" if p < 2 else "🌙"
            short = (name[:39] + "…") if len(name) > 39 else name
            print(f"  {DAYS[d]:<11} {PERIODS[p]:<25} {room:<7}  {icon} {code}: {short}")
        print()

    # ------------------------------------------------------------------
    # GLOBAL SUMMARY
    # ------------------------------------------------------------------
    afternoon = total_sessions - morning_sessions
    pct_am    = int(100 * morning_sessions / total_sessions) if total_sessions else 0
    print("=" * W)
    print("  GLOBAL SUMMARY")
    print(f"  Classes scheduled  : {len(classes)}")
    print(f"  Total sessions     : {total_sessions}")
    print(f"  Before noon  ☀     : {morning_sessions}  ({pct_am}%)")
    print(f"  After noon   🌙    : {afternoon}  ({100 - pct_am}%)")
    print("=" * W)


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    solve_timetable()
