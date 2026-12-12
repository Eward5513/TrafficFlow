"""Lossless join, materialized only for the requested half-open range."""
import json
import time

from .common import check, csv_table, encode, read, rows, sha


def query(audit, args):
    for field in ("frequency", "preprocess", "k", "split", "seed", "window", "node"):
        check(getattr(args, field) is not None, f"--{field} required")
    key = f"{args.frequency}/{args.preprocess}/k_{args.k}"
    report = audit.report
    classification = read(report / "coverage.json")["classification"]
    check(key in classification, "classification not verified")
    directory = report / "classification" / key
    mapping = directory / "road_class_mapping.csv"
    check(sha(mapping) == read(directory / "manifest.json")["mapping_sha256"], mapping)
    roads = list(rows(mapping))
    index = report / "probes" / args.frequency / "index.csv"
    check(sha(index) == read(index.parent / "data.json")["files"]["index.csv"], index)
    windows = [r for r in rows(index) if r["split"] == args.split and int(r["sampling_seed"]) == args.seed]
    stop = args.end_window if args.end_window is not None else args.window+1
    end = args.end_node if args.end_node is not None else args.node+1
    check(0 <= args.window < stop <= len(windows) and 0 <= args.node < end <= len(roads), "out of range")
    export = audit.root / "exports" / str(time.time_ns())
    part = 0
    batch = []
    for window in windows[args.window:stop]:
        q = json.loads(window["q"])
        for road in roads[args.node:end]:
            c = int(road["class_id"])
            joint = [48*c + h for h in q]
            row = dict(key=key, binding=classification[key], split=args.split,
                       sampling_seed=args.seed, window=int(window["sample_index"]),
                       date=window["date"], target_slot=int(window["target_slot"]), node_index=int(road["node_index"]),
                       road_id=road["road_id"], spatial_class=c, time_class=q, joint_class=joint,
                       target_joint_class=joint[-1])
            if args.end_window is None and args.end_node is None:
                print(encode(row))
                return 0
            batch.append(row)
            if len(batch) == 50000:
                csv_table(export / f"{part:05d}.csv", batch)
                batch.clear()
                part += 1
    csv_table(export / f"{part:05d}.csv", batch)
    print(export)
    return 0
