"""Pin selected AMS files, then build topology independently of all trajectory data."""
from collections import defaultdict
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import tempfile
import zipfile

import numpy as np
from scipy.spatial import cKDTree

from .common import (BLOCK, CFG, atomic, check_external, csvout, describe, distribution, fetch,
                     log, read, record, require, safe, sha, snapshot, timestamp)

BASE = "Chicago RDE/03 Scenarios/BasicInput/NetworkFiles/"
GIS = "Chicago RDE/01 Clustering Analysis/Incident Data/"
DAT = list(CFG["members"]) + ["control.dat", "TrafficFlowModel.dat"]
SHAPE = ["networklink." + ext for ext in ("shp", "shx", "dbf", "prj", "sbn", "sbx", "cpg")]
ALLOWED = {f"{BASE}{p}".lower(): "ams/"+p for p in DAT}
ALLOWED.update({f"{GIS}{p}".lower(): "gis/"+p for p in SHAPE})


class NoRange(Exception):
    pass


class Remote(io.RawIOBase):
    """Seekable single-version ZIP access with a bounded read-ahead cache."""
    def __init__(self, url, evidence):
        self.url = url
        self.evidence = evidence
        self.pos = self.length = self.offset = 0
        self.data = b""
        self.request(0, 0)

    def request(self, start, end):
        def accept(response):
            if response.status == 200:
                raise NoRange
            require(response.status == 206, response.status)
            span = response.headers.get("Content-Range", "")
            match = re.fullmatch(rf"bytes {start}-{end}/(\d+)", span)
            require(match and int(response.headers["Content-Length"]) == end-start+1, span)
            total = int(match[1])
            tag = response.headers.get("ETag")
            require(tag and (not self.length or (self.length == total and self.tag == tag)),
                    "remote ZIP version changed")
            data = response.read()
            require(len(data) == end-start+1, "short range")
            self.length, self.tag = total, tag
            self.evidence.update(etag=tag, bytes=total, modified=response.headers.get("Last-Modified"))
            self.evidence.setdefault("ranges", []).append([response.status, span, len(data)])
            log("AMS", span, tag)
            return data
        headers = {"Range": f"bytes={start}-{end}"}
        if self.length:
            headers["If-Match"] = self.tag
        return fetch(self.url, accept, headers)

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.length)[whence] + offset
        if self.pos < 0:
            raise OSError("negative offset")
        return self.pos

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.pos+size, self.length)
        if end <= self.pos:
            return b""
        require(end-self.pos < 64 << 20, "oversize ZIP request")
        if not (self.offset <= self.pos and end <= self.offset+len(self.data)):
            self.offset = max(0, self.pos-65536)
            self.data = self.request(self.offset, min(self.length, max(end, self.pos+262144))-1)
        result = self.data[self.pos-self.offset:end-self.offset]
        self.pos = end
        return result


def complete_zip(root, evidence):
    def save(response):
        length = int(response.headers["Content-Length"])
        require(response.status == 200 and 0 < length < shutil.disk_usage(root).free//2, length)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
            shutil.copyfileobj(response, out, BLOCK)
            require(out.tell() == length, "short ZIP")
        path = Path(out.name)
        digest = sha(path)
        target = safe(root, f"Chicago_RDE_{digest}.zip")
        if not target.exists():
            os.link(path, target)
        require(sha(target) == digest, "cached ZIP collision")
        path.unlink()
        evidence.update(cache=describe(target), etag=response.headers.get("ETag"))
        return target
    return fetch(CFG["zip"], save, timeout=120)


def obtain(src, choice, code):
    root = safe(src, "network")
    root.mkdir(exist_ok=True)
    marker = safe(root, "source.json")
    if marker.is_file() and choice == "auto":
        evidence = read(marker)
        check_external([m["file"] for m in evidence["members"]])
        require(all(sha(root / "ams" / k) == v for k, v in CFG["members"].items()), "AMS digest drift")
        return evidence
    evidence = dict(url=CFG["zip"], time=timestamp(), code=code, members=[])
    if choice == "auto":
        local = next((p for p in [src / "SHRP2_Chicago_network.zip", root / "SHRP2_Chicago_network.zip",
                                  root / "ams", root] if p.is_file() or
                      all((p / k).is_file() for k in CFG["members"])), None)
    else:
        local = None if choice == "official" else Path(choice).resolve(strict=True)
    selected = {}

    def add(name, data, original, crc=None):
        require(name not in selected and 0 < len(data) <= 64 << 20, name)
        selected[name] = data
        evidence["members"].append(dict(name=original, destination=name, crc32=crc))

    if local and local.is_dir():
        evidence["directory"] = str(local)
        for name in DAT:
            file = local / name if (local / name).exists() else local / "ams" / name
            if file.is_file():
                require(file.stat().st_size <= 64 << 20, file)
                add("ams/"+name, file.read_bytes(), str(file))
        for name in SHAPE:
            file = local / "gis" / name
            if file.is_file() and file.stat().st_size <= 64 << 20:
                add("gis/"+name, file.read_bytes(), str(file))
    else:
        if local:
            evidence["package"] = describe(local)
            if local.name == "SHRP2_Chicago_network.zip":
                require(local.stat().st_size == 742383 and sha(local) == CFG["local_bundle_sha256"],
                        "bundle revision mismatch")
            source = local
        else:
            try:
                source = Remote(CFG["zip"], evidence)
            except NoRange:
                source = complete_zip(root, evidence)
        with zipfile.ZipFile(source) as archive:
            for info in archive.infolist():
                key = info.filename.lower()
                dest = ALLOWED.get(key)
                if local and not dest:
                    dest = next((v for v in ALLOWED.values() if key == v.lower()
                                 or key == "shrp2_chicago_network/"+v.lower()), None)
                if not dest:
                    continue
                path = PurePosixPath(info.filename)
                mode = stat.S_IFMT(info.external_attr >> 16)
                require(not path.is_absolute() and ".." not in path.parts and "\\" not in key
                        and info.orig_filename == info.filename and not info.flag_bits & 1
                        and (info.create_system != 3 or mode in (0, stat.S_IFREG))
                        and 0 < info.file_size <= 64 << 20 and info.compress_size <= 64 << 20,
                        "unexpected archive member")
                data = archive.read(info)  # ZipExtFile reads to EOF and checks CRC.
                require(len(data) == info.file_size, info.filename)
                add(dest, data, info.filename, f"{info.CRC:08x}")
    for name, digest in CFG["members"].items():
        data = selected.get("ams/"+name, b"")
        require(hashlib.sha256(data).hexdigest() == digest,
                f"{name} missing or changed: {hashlib.sha256(data).hexdigest()}")
    for m in evidence["members"]:
        path = safe(root, m["destination"])
        data = selected[m["destination"]]
        if path.exists():
            require(path.read_bytes() == data, f"source collision: {path}")
        else:
            atomic(path, data)
        m["file"] = describe(path)
    if marker.exists():
        require([m["file"] for m in read(marker)["members"]] == [m["file"] for m in evidence["members"]],
                "source manifest collision")
        return read(marker)
    record(marker, evidence)
    return evidence


def rows(path):
    return [s.split() for s in path.read_text(encoding="ascii").splitlines() if s.strip()]


def geometry(file, coords, endpoints):
    if not file.exists():
        return {"available": False}
    # Read the first and last vertex of each polyline. Never use SHP record order as an ID.
    points = []
    with file.open("rb") as src:
        head = src.read(100)
        require(struct.unpack_from(">i", head)[0] == 9994, "bad shapefile")
        while h := src.read(8):
            size = struct.unpack(">ii", h)[1]*2
            data = src.read(size)
            if struct.unpack_from("<i", data)[0] not in (3, 13, 23):
                continue
            parts, n = struct.unpack_from("<ii", data, 36)
            points.append([struct.unpack_from("<dd", data, 44+parts*4+i*16) for i in [0, n-1]])
    if not points:
        return {"available": False}
    names = np.array(list(coords))
    dist, hits = cKDTree(list(coords.values())).query(points)
    pairs = [tuple(x) for x in names[hits]]
    return dict(available=True, shapes=len(points), max_error_deg=distribution(dist.max(axis=1)),
                within_1e_4_deg=int((dist.max(axis=1) < 1e-4).sum()),
                forward=sum(p in endpoints for p in pairs), reversed=sum(p[::-1] in endpoints for p in pairs),
                unique_forward=len(set(pairs) & set(endpoints)))


def derive(src, code):
    root = safe(src, "network")
    base = root / "ams"
    raw = rows(base / "network.dat")
    zones, n, edges = map(int, raw[0][:3])
    nodes = raw[1:n+1]
    links = raw[n+1:n+edges+1]
    require((n, edges) == (1578, 4805) and len(links) == edges, raw[0])
    coords = {node: (float(x)/1e6, -float(y)/1e6) for node, x, y, *_ in rows(base / "xy.dat")}
    require(set(coords) == {r[0] for r in nodes} and len(coords) == n, "node join")
    require(all(-90 < x < -85 and 40 < y < 44 for x, y in coords.values()), "coordinate range")
    endpoints = {(r[0], r[1]): str(i) for i, r in enumerate(links)}
    require(len(endpoints) == edges and all(a in coords and b in coords for a, b in endpoints), "edge join")
    follow = defaultdict(list)
    for (a, b), link in endpoints.items():
        follow[a].append(link)
    topology = {(i, j) for (a, b), i in endpoints.items() for j in follow[b]}
    moves = set()
    movement = rows(base / "movement.dat")
    for a, b, *targets in movement:
        for c in targets:
            if c != "0":
                moves.add((endpoints[a, b], endpoints[b, c]))
    require((len(topology), len(moves)) == (16255, 12163) and moves <= topology,
            f"topology {len(topology)}, movements {len(moves)}")
    out = safe(root, "static") / (sha(Path(__file__))[:12] + "-" + sha(root / "source.json")[:12])
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        stage = Path(tempfile.mkdtemp(dir=out.parent))
        csvout(stage / "nodes.csv", ["node_id", "zone", "lon", "lat"],
               ((r[0], r[1], *coords[r[0]]) for r in nodes))
        csvout(stage / "links.csv",
               "link_id upnode downnode length_ft length_m lanes posted_mph posted_kmh".split(),
               ((str(i), r[0], r[1], r[4], float(r[4])*.3048, r[5], r[8], float(r[8])*1.609344)
                for i, r in enumerate(links)))
        csvout(stage / "link_index.csv", ["index", "link_id"], enumerate(map(str, range(edges))))
        csvout(stage / "link_adjacency.csv", ["from_link", "to_link", "listed_movement"],
               ((a, b, int((a, b) in moves)) for a, b in sorted(topology)))
        csvout(stage / "movement.csv", ["from_link", "to_link"], sorted(moves))
        gis = geometry(root / "gis/networklink.shp", coords, endpoints)
        record(stage / "checks.json", dict(code=code, zones=zones, nodes=n, links=edges,
               topology=len(topology), movements=len(moves), geometry=gis,
               lon=distribution([x for x, _ in coords.values()]), lat=distribution([y for _, y in coords.values()]),
               length_ft=distribution([float(r[4]) for r in links]), lanes=distribution([float(r[5]) for r in links]),
               posted_mph=distribution([float(r[8]) for r in links])))
        stage.rename(out)
    info = dict(root=str(out), files=snapshot(out), checks=read(out / "checks.json"))
    marker = out.parent / f"{out.name}.json"
    if marker.exists():
        require(read(marker) == info, "changed static tables")
    else:
        record(marker, info)
    record(root / "manifest.json", dict(source=describe(root / "source.json"), static=describe(marker)))
    return info
