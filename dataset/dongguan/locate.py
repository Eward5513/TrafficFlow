"""Join offline visual decisions to geometry and dated road labels, without changing OSM."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import AUDIT, PREP, check, digest, event, read, stage, table, write
from .register import FOLDER, ORIGIN, SCALE, rows
from .roads import STREETS


def keyed(path, ids):
    data = rows(path)
    result = {r["intersection_id"]: r for r in data}
    check(sorted(result) == ids and len(data) == len(ids), f"Site coverage: {path}")
    return result


def segments(ways):
    # Only directly consecutive vertices are used. Never bridge a gap at the window edge.
    lines, keys = [], []
    for key, (_, points) in ways.items():
        for x, y in zip(points, points[1:]):
            if x and y and x != y:
                lines.append((x, y))
                keys.append(key)
    data = (np.asarray(lines)-ORIGIN)*SCALE
    a = data[:, 0]
    v = data[:, 1]-a
    return keys, a, v, (v*v).sum(axis=1)


def gaps(point, geometry):
    keys, a, v, norm = geometry
    t = np.clip(((point-a)*v).sum(axis=1)/norm, 0., 1.)
    d = np.linalg.norm(a+v*t[:, None]-point, axis=1)
    distances = {}
    for i in np.flatnonzero(d <= 150):
        key = keys[i]
        distances[key] = min(distances.get(key, np.inf), d[i])
    return distances


def layers(window):
    jan = {k: (w, [window["coordinates"].get(n) for n in w["nodes"]])
           for k, w in window["ways"].items() if w["tags"]["highway"] in STREETS}
    result = {"230101": jan}
    info = {}
    for label in ("20230310", "later"):
        src = read(AUDIT / "sources" / f"names_{label}.json.json")
        path = Path(src["path"])
        check(digest(path) == src["file"], "Changed lookup")
        data = read(path)
        info[label] = dict(query=src["url"], server_base=data["osm3s"]["timestamp_osm_base"],
                           count=len(data["elements"]))
        result[label] = {str(w["id"]): (w, [[p["lon"], p["lat"]] for p in w["geometry"]])
                         for w in data["elements"] if w["tags"]["highway"] in STREETS}
    return {k: (ways, segments(ways)) for k, ways in result.items()}, info


def label_evidence(site, point, anchors, sources, evidence):
    # A near line is a search lead. Reserve the separate same-node field for
    # actual incident ways whose relevant OSM node is still near its old location.
    names = {}
    for label, (ways, geometry) in sources.items():
        found = set()
        distances = gaps(point, geometry)
        if label == "230101":
            check(distances, f"No streets near {site}")
            names["nearest_street_m"] = round(min(distances.values()), 2)
        for key, gap in sorted(distances.items(), key=lambda x: (x[1], x[0])):
            w, coords = ways[key]
            check(len(w["nodes"]) == len(coords), f"Geometry for {key}")
            shared = [str(n) for n, p in zip(w["nodes"], coords) if str(n) in anchors and p
                      and np.linalg.norm((np.asarray(p)-anchors[str(n)])*SCALE) <= 20]
            if gap > 35 and not shared:
                continue
            name = w["tags"].get("name", "")
            evidence.append(dict(intersection_id=site, layer=label, way=key,
                gap_m=round(gap, 2), shared_nodes=" ".join(shared), name=name,
                ref=w["tags"].get("ref", ""), highway=w["tags"]["highway"]))
            if name and shared:
                found.add(name)
        names["shared_node_names_"+label] = " / ".join(sorted(found))
    return names


def main():
    ids = read(AUDIT / "totals.json")["ids"]
    markers = keyed(FOLDER / "markers.csv", ids)
    reviews = keyed(FOLDER / "review.csv", ids)
    readings = keyed(AUDIT / "label_readings.csv", ids)
    keyed(PREP / "intersections.csv", ids)
    window = read(AUDIT / "window.json")
    sources, lookups = layers(window)
    west, south, east, north = read(AUDIT / "roads.json")["extent"]

    def inside(x, y):
        return west <= x <= east and south <= y <= north

    candidates, pairs = defaultdict(dict), defaultdict(list)
    for c in rows(FOLDER / "nearby.csv"):
        candidates[c["intersection_id"]][c["node"]] = c
    for r in rows(FOLDER / "distances.csv"):
        for i, j in (("a", "b"), ("b", "a")):
            pairs[r[i]].append((float(r["published_m"]), r[j], float(r["chord_m"]),
                                float(r["published_minus_chord_m"])))
    classes = {k: [] for k in ("已确认", "候选", "未定位")}
    records, evidence, used = [], [], set()
    for i, (site, m) in enumerate(markers.items()):
        r = reviews[site]
        status = r["status"]
        classes[status].append(site)
        lon, lat = float(m["estimated_lon"]), float(m["estimated_lat"])
        check(inside(lon, lat) and len(pairs[site]) == len(ids)-1, f"Bounds or pairs {site}")
        near, other, chord, _ = min(pairs[site])
        conflicts = sorted((d, key) for _, key, _, d in pairs[site] if d < 0)
        groups = r["nodes"].split("|") if r["nodes"] else []
        selected = [n for group in groups for n in group.split()]
        check(len(selected) == len(set(selected)) and (bool(selected) == (status != "未定位"))
              and all(g.split() for g in groups) and r["reason"], f"Review {site}")
        anchors, distances, ways = {}, [], set()
        for node in selected:
            c = candidates[site][node]
            pos = window["coordinates"][node]
            check(inside(*pos) and pos == [float(c["lon"]), float(c["lat"])], node)
            anchors[node] = np.asarray(pos)
            distances.append(float(c["residual_m"]))
            ways.update(c["ways"].split())
        x = y = ""
        if status == "已确认":
            check(len(groups) == 1 and min(distances) <= 20 and max(distances) <= 35
                  and float(m["median_m"]) < 10 and float(m["within_30m"]) >= .8
                  and all(d > -50 for d, _ in conflicts) and not used.intersection(selected),
                  f"Insufficient evidence {site}")
            used.update(selected)
            x, y = np.mean(list(anchors.values()), axis=0).round(7)
        names = label_evidence(site, (np.array([lon, lat])-ORIGIN)*SCALE, anchors, sources, evidence)
        records.append(dict(intersection_id=site, status=status, crs="WGS84 (EPSG:4326), lon lat",
            junction_group_mean_lon=x, junction_group_mean_lat=y, node_hypotheses=r["nodes"],
            way_ids=" ".join(sorted(ways)), node_offsets_m=" ".join(map(str, distances)),
            other_screened_nodes=" ".join(k for k in candidates[site] if k not in anchors),
            **names, **{k:v for k,v in m.items() if k != "intersection_id"},
            closest_table_id=other, table_m=near, fitted_chord_m=chord,
            shortfalls_id_m=" ".join(f"{j}:{d}" for d, j in conflicts),
            reading=readings[site]["reading"], visual_evidence=r["reason"],
            source="UrbanLPR-Dataset/intersection_map.png",
            panel=f"registration/alignment_{1+i//12}.png"))
    table(PREP / "intersection_locations.csv", records)
    table(FOLDER / "street_evidence.csv", evidence)
    summary = dict(classes=classes, inside_extent=len(records), confirmed_sensor_coordinates=0,
        max_nearest_street_m=max(r["nearest_street_m"] for r in records),
        named_at_selected_nodes={label: [r["intersection_id"] for r in records
            if r["shared_node_names_"+label]] for label in sources},
        name_sources=lookups, review=digest(FOLDER / "review.csv"),
        scope="Static junction groups only. Marker projections, group means and dated labels are not measured sensor positions.")
    write(AUDIT / "locations.json", summary)
    event("locate", classes=classes, street_evidence=len(evidence))


if __name__ == "__main__":
    with stage("locate"):
        main()
