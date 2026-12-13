"""Source inventory. Historical paths and source hashes remain untouched."""
from pathlib import Path

from data_root import code_root, xuancheng26_training_3s_root
from ..evidence import dependencies, history_dir
from ..protocol import SIZE, digest, require, sha
from .store import layout

SCHEMA = dict(feature=["mean96"], axes="date shard, flattened [target_slot=11..287,node], channel",
              first_block="validation seed42 first manifest day", replay="GPU, CPU on GPU route, CPU deployment",
              width=96, dtype="float32", forward_batch=4, point_atol=5e-4, point_rtol=2e-5,
              metric_atol=1e-5, metric_rtol=1e-5, tie="1e-6*(1+max(abs(loss))) inclusive -> fixed",
              near_flip="either near or distance to decision boundary <= measured perturbation + tie tolerance",
              route_flip="logit margin <= sum of measured logit perturbations + 1e-6",
              checkpoint="best_checkpoint.pt", selection="mean validation inflow MAE seeds 42..46")

SHARD = {name: [[SIZE, *shape], dtype] for dtype, fields in (
    ("float32", dict(mean96=[96], x=[3], y=[4], loss=[2], logits=[2], raw=[2, 4], final=[2, 4])),
    ("float64", dict(error=[2], delta=[])),
    ("uint8", dict(fixed=[], route=[], production=[], exact=[], inflow=[])),
    ("bool", dict(task_near=[], task_tie=[], inflow_near=[], inflow_tie=[])),
) for name, shape in fields.items()}


def file_stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def input_paths(job):
    area = xuancheng26_training_3s_root()
    dataset = area/"datasets"/job["dataset"]
    yield area/"graph/r_graph.npz"
    yield area/"graph/r_nodes.csv"
    for filename in ("dataset_manifest.json", "all_sp_c_normalization.json", "penetration_schedule.json",
                     "all_sp_c_ready.json"):
        yield dataset/filename
    for filename in ("state_normalization.json", "state_window_manifest.json", "validation_summary.json"):
        yield dataset/"shared"/filename
    for seed in range(42, 47):
        root = history_dir(job, seed)
        for filename in ("node_mapping.csv", "split_manifest.json", "state_normalization.json"):
            yield root/filename
        if seed == 42:
            yield root/"state_window_manifest.json"
            yield root/"validation_summary.json"
    for block in layout(job):
        directory = day_dir(job, block)
        for name in ("all_sp_c.npz", "all.npz", "day_identity.json"):
            yield directory/name


def day_dir(job, block):
    return history_dir(job, block["seed"])/"p5_p15"/block["split"]/block["date"]


def stamp(item):
    files = {}
    for p in input_paths(item["job"]):
        try:
            files[str(p)] = file_stamp(p)
        except OSError as exc:
            files[str(p)] = str(exc)
    return digest([dependencies(item, False), files])


def extraction_code():
    root = code_root()
    paths = ["MSTT/__init__.py", "MSTT/trainer.py", "MSTT/config.py", "MSTT/functional_routing.py",
             "MSTT/time_calendar.py", "MSTT/time_tables.py", "MSTT/utils/losses.py",
             "reimplementation/stgcn/validation.py", "reimplementation/common/utils/checkpoint.py",
             "reimplementation/common/utils/hashing.py", "analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"]
    for folder in ("MSTT/model", "MSTT/data", "reimplementation/common/data"):
        paths.extend(str(p.relative_to(root)) for p in sorted((root/folder).glob("*.py")))
    return {k: sha(root/k) for k in paths}


def dimensions(job):
    blocks = list(layout(job))
    rows = sum(b["rows"] for b in blocks)
    require(len(blocks) == 65, "daily blocks")
    return dict(blocks=len(blocks), rows=rows, mean96=rows*96*4,
                # raw, final, y, x, logits, losses, double inflow errors and delta, bits and masks
                supervision=rows*((16+4+3+2+2)*4+3*8+9), decisions=rows*6*(2*8+1))
