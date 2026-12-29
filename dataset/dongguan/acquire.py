"""Acquire the historical Geofabrik PBF and public source documentation only."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from .common import (AUDIT, BATCH, CHINA, PINS, RAW, REV, check, digest, event,
                     now, publish, read, safe, stage, temporary, write)

INDEX = "https://download.geofabrik.de/asia/china/index.html"
URL = urljoin(INDEX, CHINA.name)
SIZE = 991264005
ETAG = '"3b157d05-5f13da0a4b080"'
HF = "https://huggingface.co/api/datasets/abin1234/UrbanLPR-Dataset/tree/" + REV
DOI = "10.1016/j.measurement.2025.118339"
CITY_PAGE = "https://nr.dg.gov.cn/zfxxgkml/tjxx/zrzygk/content/post_4319843.html"
TOWN_PAGE = "https://www.dg.gov.cn/hengli/gk/hlgk/index.html"
TOWN_REFERENCE = "https://www.zgcounty.com/news/63144.html"
PAPER = "https://www.sciencedirect.com/science/article/pii/S0263224125016987"
ODBL = "© OpenStreetMap contributors, ODbL 1.0 https://www.openstreetmap.org/copyright"


def fetch(url, part, stage_name):
    # Headers stay in memory. Do not persist redirects, cookies or error bodies.
    check(not safe(part).exists(), "Unexpected partial reference")
    cmd = ["curl", "-q", "-fsL", "--proto", "=https", "--proto-redir", "=https",
           "--connect-timeout", "60", "--speed-time", "90", "--speed-limit", "1024",
           "--max-time", "90", "-D", "-", "-o", str(part)]
    if url.startswith("https://overpass-api.de/api/"):
        cmd.extend(["--user-agent", "TrafficFlow-Dongguan/1.0 (one-time academic road-name comparison)",
                    "-H", "Accept: application/json"])
    run = subprocess.run(cmd + [url], stdout=subprocess.PIPE)
    headers = run.stdout.decode("latin1").replace("\r", "")
    codes = re.findall(r"^HTTP/\S+ (\d+)", headers, re.M)
    final = headers.rsplit("\nHTTP/", 1)[-1]
    fields = {key.lower(): val.strip() for key, val in
              re.findall("^([a-zA-Z-]+): *(.+)$", final, re.M)}
    meta = dict(url=url, acquired_utc=now(), http=codes, curl_exit=run.returncode,
                etag=fields.get("etag"), last_modified=fields.get("last-modified"),
                content_range=fields.get("content-range"), length=fields.get("content-length"))
    event(stage_name, **meta)
    if run.returncode or codes[-1:] != ["200"]:
        raise OSError(f"curl {run.returncode}, HTTP {codes[-1:]}")
    return meta


def range_get(job):
    """One disjoint interval. Validate the response before appending any bytes."""
    path, start, end = job
    pos = start + (safe(path).stat().st_size if path.exists() else 0)
    check(start <= pos <= end, "Invalid range cache")
    while pos < end:
        before = pos
        req = Request(URL, headers={"Range": f"bytes={pos}-{end-1}", "If-Match": ETAG,
                                    "Accept-Encoding": "identity"})
        try:
            with urlopen(req, timeout=60) as stream:
                check(stream.url == URL and stream.status == 206 and stream.headers["ETag"] == ETAG
                      and stream.headers["Content-Range"] == f"bytes {pos}-{end-1}/{SIZE}"
                      and int(stream.headers["Content-Length"]) == end-pos,
                      "Check HTTP status, ETag and Content-Range")
                event("geofabrik", response=206, etag=ETAG, start=pos, stop=end)
                since, initial = time.monotonic(), pos
                with safe(path).open("ab") as dst:
                    while pos < end:
                        data = stream.read(min(65536, end-pos))
                        if not data:
                            raise OSError("Truncated response")
                        dst.write(data)
                        pos += len(data)
                        elapsed = time.monotonic()-since
                        if elapsed > 60 and pos-initial < elapsed*50000 and pos < end:
                            event("geofabrik", slow_resume=pos, stop=end)
                            break
                    dst.flush()
                    os.fsync(dst.fileno())
        except HTTPError:
            raise
        except OSError as e:
            event("geofabrik", interrupted=pos, stop=end, reason=type(e).__name__)
            if pos == before or pos != safe(path).stat().st_size + start:
                raise
            time.sleep(5)
    info = digest(path)
    check(info["bytes"] == end-start, "Range size")
    event("geofabrik", complete_range=start, stop=end, **info)
    return dict(start=start, stop=end, **info)


def ranges(part):
    scratch = safe(Path(os.environ["TMPDIR"]) / f"geofabrik-{BATCH}-{ETAG[1:-1]}")
    scratch.mkdir(exist_ok=True)
    check(scratch.stat().st_dev == part.parent.stat().st_dev, "Scratch must be on data disk")
    # Retain the prefix downloaded with the same If-Match by the first transfer.
    ledger = scratch / "prefix.json"
    if not ledger.exists():
        if not part.exists():
            part.touch(exist_ok=False)
        write(ledger, dict(etag=ETAG, url=URL, **digest(part)))
    prefix = read(ledger)
    check(prefix["etag"] == ETAG and prefix["url"] == URL, "Wrong transfer")
    block = 8 * 1024**2
    jobs = [(scratch / str(a), a, min(a+block, SIZE)) for a in range(prefix["bytes"], SIZE, block)]
    event("geofabrik", prefix=prefix, chunks=len(jobs), concurrency=6)
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(range_get, jobs))
    write(AUDIT / "ranges.json", dict(prefix=prefix, ranges=records))
    with part.open("r+b") as dst:
        check(hashlib.sha256(dst.read(prefix["bytes"])).hexdigest() == prefix["sha256"], "Prefix changed")
        for (path, start, end), info in zip(jobs, records):
            data = path.read_bytes()
            check(hashlib.sha256(data).hexdigest() == info["sha256"] and dst.tell() == start, "Bad block")
            previous = dst.read(end-start)
            check(data.startswith(previous), "Assembly conflict")
            dst.write(data[len(previous):])
        dst.flush()
        os.fsync(dst.fileno())


def document(name, url, license_name, validate, group="references"):
    target = safe(RAW / "sources" / group / BATCH / name)
    record = AUDIT / "sources" / (name + ".json")
    if record.exists():
        info = read(record)
        check(info["url"] == url and info["file"] == digest(target), "Reference changed")
        return target
    part = temporary(target)
    meta = fetch(url, part, group)
    data = part.read_bytes()
    check(data and validate(data), f"Unexpected content {name}")
    publish(part, target)
    write(record, dict(path=str(target), file=digest(target), version=BATCH,
                       status="downloaded", license=license_name, **meta))
    return target


def references():
    def matches(data, text):
        return text in data.decode("utf8", "ignore") or text in data.decode("gb18030", "ignore")

    def tree(data):
        files = {o["path"]: o for o in json.loads(data)}
        return files["UrbanLPR-Dataset.zip"]["lfs"]["oid"] == PINS["UrbanLPR-Dataset.zip"][1]

    refs = [
        ("tree.json", HF, "Hugging Face repository metadata, UrbanLPR CC BY 4.0", tree),
        ("crossref.json", "https://api.crossref.org/works/" + DOI, "Crossref bibliographic metadata",
         lambda b: json.loads(b)["message"]["DOI"] == DOI),
        ("openalex.json", "https://api.openalex.org/works/https://doi.org/" + DOI,
         "OpenAlex, CC0 metadata", lambda b: json.loads(b)["doi"].endswith(DOI)),
        ("publisher_metadata.xml", "https://api.elsevier.com/content/article/PII:S0263224125016987?httpAccept=text/xml",
         "Elsevier, for source verification only", lambda b: DOI.encode() in b
         and b"full-text-retrieval-response" in b),
        ("dongguan.html", CITY_PAGE, "东莞市自然资源局，未标开放许可", lambda b: matches(b, "113°31")),
        ("hengli.html", TOWN_PAGE, "东莞市政府，未标开放许可", lambda b: matches(b, "横沥镇")),
        ("town_bounds.html", TOWN_REFERENCE, "中国县域，未标开放许可",
         lambda b: matches(b, "横沥镇") and matches(b, "113°55")),
    ]
    for name, url, license_name, validate in refs:
        try:
            document(name, url, license_name, validate)
        except (ValueError, OSError, KeyError) as e:
            event("references", unavailable=url, reason=str(e)[:180])


def geofabrik():
    index = document("index.html", INDEX, "Geofabrik public directory", lambda b:
                     f'href="{URL}"'.encode() in b, "geofabrik")
    md5_name = CHINA.name + ".md5"
    expected = None
    if md5_name.encode() in index.read_bytes():
        checksum = document(md5_name, URL + ".md5", ODBL, lambda b:
                            re.match(rb"[0-9a-fA-F]{32}\s", b), "geofabrik")
        expected = checksum.read_text().split()[0].lower()
    # This historic release has no listed checksum. Also checked the unlisted
    # .md5 URL by HEAD (404) at preflight. An ETag only pins the transfer.
    record = AUDIT / "sources" / "china.json"
    if record.exists():
        check(read(record)["file"] == digest(CHINA), "PBF changed")
        return
    part = safe(CHINA.with_name(f".{BATCH}.part.osm.pbf"))
    part.parent.mkdir(parents=True, exist_ok=True)
    source = CHINA if CHINA.exists() else part
    status = "reused" if source == CHINA else "downloaded"
    if source == part and (not part.exists() or part.stat().st_size < SIZE):
        ranges(part)
    check(source.stat().st_size == SIZE, "Geofabrik length mismatch")
    with source.open("rb") as f:
        check(b"OSMHeader" in f.read(64), "Invalid PBF header")
    h = digest(source)
    if expected:
        with source.open("rb") as f:
            check(hashlib.file_digest(f, "md5").hexdigest() == expected, "Publisher MD5 mismatch")
    event("geofabrik", action="full_parse", **h)
    info = json.loads(subprocess.check_output(["osmium", "fileinfo", "-e", "-j", str(source)]))
    check(info["data"]["count"]["ways"] > 0 and info["data"]["count"]["nodes"] > 0,
          "Empty PBF")
    if source == part:
        publish(part, CHINA)
    check(digest(CHINA) == h, "PBF readback")
    info["file"]["name"] = str(CHINA)
    write(AUDIT / "china_fileinfo.json", info)
    write(record, dict(url=URL, index=str(index), status=status, path=str(CHINA),
                       file=h, publisher_md5=expected, etag=ETAG, license=ODBL, utc=now(),
                       version="230101", verified_by="osmium fileinfo -e -j, SHA-256, length"))


if __name__ == "__main__":
    operation = {"references": references, "geofabrik": geofabrik}[sys.argv[1]]
    with stage(operation.__name__):
        operation()
