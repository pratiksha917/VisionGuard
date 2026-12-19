"""
safety_logic.py
---------------
Simple rules that decide whether each detected person is wearing a helmet
and a safety vest.

IDEA (easy version):
    1. Every detection is a small dictionary:
           {"label": "person" | "helmet" | "vest",
            "conf":  0.0 - 1.0,
            "box":   (x1, y1, x2, y2)}      <- pixel coordinates
    2. For every person we define two "zones" inside their box:
           - HEAD zone  -> top part of the person box   (helmet should be here)
           - TORSO zone -> middle part of the person box (vest should be here)
    3. A helmet / vest belongs to a person if most of the helmet / vest box
       lies inside that person's zone. We call this number the
       "overlap ratio" (0 = no overlap, 1 = completely inside).
    4. If several people compete for the same helmet/vest, the person with
       the highest overlap gets it.
"""

# ---------------------------------------------------------------------------
# Status names, emojis and colours
# ---------------------------------------------------------------------------
STATUS_SAFE = "SAFE"
STATUS_HELMET_MISSING = "HELMET MISSING"
STATUS_VEST_MISSING = "VEST MISSING"
STATUS_VIOLATION = "SAFETY VIOLATION"

# Colours are in BGR order because OpenCV uses BGR (not RGB).
STATUS_INFO = {
    STATUS_SAFE:           {"emoji": "🟢", "color": (0, 180, 0),   "text": "Helmet and Safety Vest detected"},
    STATUS_HELMET_MISSING: {"emoji": "🟠", "color": (0, 140, 255), "text": "Safety Vest detected but Helmet missing"},
    STATUS_VEST_MISSING:   {"emoji": "🟠", "color": (0, 140, 255), "text": "Helmet detected but Safety Vest missing"},
    STATUS_VIOLATION:      {"emoji": "🔴", "color": (0, 0, 255),   "text": "Both Helmet and Safety Vest missing"},
}

# ---------------------------------------------------------------------------
# Class names. Different datasets use different spellings, so we map the
# common ones to our 3 standard names: person, helmet, vest.
# Classes like "NO-Hardhat" are NOT in this list, so they are ignored.
# ---------------------------------------------------------------------------
REQUIRED_CLASSES = ["person", "helmet", "vest"]

CLASS_ALIASES = {
    "person": "person", "people": "person", "worker": "person",
    "helmet": "helmet", "hardhat": "helmet", "hard hat": "helmet",
    "safety helmet": "helmet",
    "vest": "vest", "safety vest": "vest", "safety jacket": "vest",
}


def normalize_class_name(name):
    """Return 'person', 'helmet' or 'vest' for a model class name (or None)."""
    cleaned = str(name).strip().lower().replace("_", " ").replace("-", " ")
    return CLASS_ALIASES.get(cleaned)


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------
def overlap_ratio(inner_box, outer_box):
    """
    How much of `inner_box` lies inside `outer_box`?
    Returns a number from 0.0 (outside) to 1.0 (fully inside).
    """
    ix1 = max(inner_box[0], outer_box[0])
    iy1 = max(inner_box[1], outer_box[1])
    ix2 = min(inner_box[2], outer_box[2])
    iy2 = min(inner_box[3], outer_box[3])

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h

    inner_area = max(1.0, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    return inter_area / inner_area


def head_zone(person_box):
    """Top 35% of the person box (+10% above it, because helmets stick out)."""
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    return (x1, y1 - 0.10 * h, x2, y1 + 0.35 * h)


def torso_zone(person_box):
    """Part of the person box from 15% to 75% of the height (chest/stomach)."""
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    return (x1, y1 + 0.15 * h, x2, y1 + 0.75 * h)


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------
def get_status(has_helmet, has_vest):
    """Turn two True/False values into one of the four safety statuses."""
    if has_helmet and has_vest:
        return STATUS_SAFE
    if has_vest and not has_helmet:
        return STATUS_HELMET_MISSING
    if has_helmet and not has_vest:
        return STATUS_VEST_MISSING
    return STATUS_VIOLATION


def _assign_items_to_people(items, people, zone_function, overlap_threshold):
    """
    Give each helmet (or vest) to the person whose zone it overlaps most.
    Returns a dict:  {person_index: best_item_detection}
    """
    assigned = {}
    for item in items:
        best_person, best_ratio = None, 0.0
        for index, person in enumerate(people):
            ratio = overlap_ratio(item["box"], zone_function(person["box"]))
            if ratio > best_ratio:
                best_person, best_ratio = index, ratio

        # Accept the match only if the overlap is big enough
        if best_person is not None and best_ratio >= overlap_threshold:
            old = assigned.get(best_person)
            if old is None or item["conf"] > old["conf"]:
                assigned[best_person] = item
    return assigned


def evaluate_safety(detections, conf_threshold=0.35, overlap_threshold=0.4):
    """
    Decide the safety status of every person.

    detections        : list of detection dictionaries (see top of this file)
    conf_threshold    : ignore detections with confidence below this value
    overlap_threshold : minimum overlap ratio needed to link helmet/vest to person

    Returns a list with one dictionary per person:
        {"person": det, "helmet": det or None, "vest": det or None, "status": "..."}
    """
    # 1) Keep only confident detections
    detections = [d for d in detections if d["conf"] >= conf_threshold]

    # 2) Split detections by class
    persons = [d for d in detections if d["label"] == "person"]
    helmets = [d for d in detections if d["label"] == "helmet"]
    vests = [d for d in detections if d["label"] == "vest"]

    # 3) Link helmets and vests to the correct persons
    helmet_for = _assign_items_to_people(helmets, persons, head_zone, overlap_threshold)
    vest_for = _assign_items_to_people(vests, persons, torso_zone, overlap_threshold)

    # 4) Build the result for every person
    results = []
    for index, person in enumerate(persons):
        helmet = helmet_for.get(index)
        vest = vest_for.get(index)
        results.append({
            "person": person,
            "helmet": helmet,
            "vest": vest,
            "status": get_status(helmet is not None, vest is not None),
        })
    return results


def count_statuses(people_results):
    """Count how many people fall into each status."""
    counts = {s: 0 for s in STATUS_INFO}
    for p in people_results:
        counts[p["status"]] += 1
    return counts
