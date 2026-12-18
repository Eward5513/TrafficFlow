"""Physical tensor axes and the names used in the audit protocol."""
from itertools import combinations

from analysis.mstt_temporal_mix_e_stage2_audit.common import check

ST_AXES = ("space", "time")
ADAPTIVE_AXES = ("position", "road")
HOUR_AXES = (*ADAPTIVE_AXES, "hour")
DISPLAY = ("road", "position", "hour", "space", "time")
SEGMENTS = {"node16": slice(0, 16), "tail32": slice(16, 48)}
BASIC = ("zero", "mean", "demean", "permute")
TEMPLATE = ("independent_mean", "shared_mean", "rotate_templates")


def components(axes):
    """Map sets of physical dimensions to public names, including the highest-order remainder."""
    check(axes in (ST_AXES, ADAPTIVE_AXES, HOUR_AXES), axes)
    result = {}
    for degree in range(len(axes)+1):
        for keep in combinations(range(len(axes)), degree):
            selected = {axes[i] for i in keep}
            result[keep] = "_".join(x for x in DISPLAY if x in selected) or "constant"
    check(len(set(result.values())) == 2**len(axes), axes)
    return result


def removal(axes, op):
    check(op.startswith("drop_"), op)
    name = op.removeprefix("drop_")
    if axes == ST_AXES and name == "interaction":
        name = "space_time"
    check(name in components(axes).values(), (axes, op))
    return name


def conditions(arm):
    centered = arm in ("stage2_96", "ST", "Full")
    tables = ["tod"]
    if arm not in ("A48", "A56"):
        tables.append("nid")
    if arm != "A56":
        tables.append("jointhour")
    tables.extend(("st", "pe") if centered else ("adaptive",))
    result = [f"{key}/{op}" for key in tables for op in BASIC] + ["all/zero"]
    if centered:
        result += ["tail/zero", "st/mean_interaction", "st/interaction_only"]
        result += ["st/drop_"+x for x in ("space", "time", "interaction", "constant")]
    else:
        names = components(HOUR_AXES if arm == "A56" else ADAPTIVE_AXES).values()
        expected = {"constant", "position", "road", "road_position"}
        if arm == "A56":
            expected.update(("hour", "position_hour", "road_hour", "road_position_hour"))
        check(set(names) == expected, f"{arm} decomposition does not cover the protocol")
        result.extend("adaptive/drop_"+x for x in names)
        if arm == "A48":
            result.extend(f"adaptive/drop_{seg}_{x}" for seg in SEGMENTS for x in names)
        if arm in ("C0", "C1", "C2", "C3"):
            result.extend("adaptive/"+op for op in TEMPLATE)
    # Validate every route before registration, including recursive and third-order removals.
    check(len(result) == len(set(result)), arm)
    for condition in result:
        key, op = condition.split("/")
        if key in ("all", "tail"):
            check(op == "zero" and (key == "all" or centered), condition)
            continue
        check(key in tables, condition)
        if op in BASIC:
            continue
        if key == "st":
            if op not in ("mean_interaction", "interaction_only"):
                removal(ST_AXES, op)
            else:
                removal(ST_AXES, "drop_interaction")
            continue
        check(key == "adaptive", condition)
        if op in TEMPLATE:
            check(arm in ("C0", "C1", "C2", "C3"), condition)
            continue
        section, op = segment(op)
        check(section is None or arm == "A48", condition)
        removal(HOUR_AXES if arm == "A56" else ADAPTIVE_AXES, op)
    return result


def segment(op):
    for key, sl in SEGMENTS.items():
        prefix = f"drop_{key}_"
        if op.startswith(prefix):
            return sl, "drop_"+op.removeprefix(prefix)
    return None, op
