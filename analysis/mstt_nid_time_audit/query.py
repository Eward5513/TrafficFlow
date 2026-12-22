"""Read-only road-major view of delivered FP32 arrays, with no second physical copy."""

import numpy as np

from analysis.mstt_temporal_mix_e_stage2_audit.common import check, read, source_file

from . import FREQUENCIES, REPORT


def road_view(freq, field, *, root=REPORT):
    """[road, date, target_slot-11, channel], dates in manifest order."""
    check(freq in FREQUENCIES, freq)
    tensor = read(root / "tensors.json")[freq][field]
    parts = [np.load(source_file(root / file), mmap_mode="r", allow_pickle=False) for file in tensor["parts"]]
    return np.stack(parts).transpose(2, 0, 1, 3)


def lookup(freq, date, hhmm, edge_id, *, root=REPORT):
    check(freq in FREQUENCIES and isinstance(edge_id, str), (freq, edge_id))
    index = read(root / freq / "bind/train_source/index.json")
    hour, minute = map(int, hhmm.split(":"))
    check(0 <= hour < 24 and 0 <= minute < 60 and minute % 5 == 0, hhmm)
    slot = 12*hour + minute//5
    day = [d["date"] for d in index["dates"]].index(date)
    road = index["road_ids"].index(edge_id)
    if not index["valid_target"][slot]:
        return dict(valid=False, target_slot=slot)
    tensors = read(root / "tensors.json")[freq]
    result = {key: np.load(source_file(root / entry["parts"][day]), mmap_mode="r")[slot-11, road].copy()
              for key, entry in tensors.items()}
    for loss in ("I", "J"):
        result[loss+"_cross"] = result[loss+"_net"]-result[loss+"_self"]
    return dict(valid=True, date=date, road=road, edge_id=edge_id, target_slot=slot, **result)
