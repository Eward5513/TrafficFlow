"""Acquire the historical Geofabrik PBF and public source documentation only."""
import hashlib
import json
import re
import subprocess
import sys
from urllib.parse import urljoin

from .common import (AUDIT, BATCH, CHINA, PINS, RAW, REV, check, digest, event,
                     now, publish, read, safe, stage, temporary, write)

INDEX = "https://download.geofabrik.de/asia/china/index.html"
URL = urljoin(INDEX, CHINA.name)
SIZE = 991264005
ETAG = '"3b157d05-5f13da0a4b080"'
HF = "https://huggingface.co/api/datasets/abin1234/UrbanLPR-Dataset/tree/" + REV
DOI = "10.1016/j.measurement.2025.118339"
CITY_PAGE = "https://nr.dg.gov.cn/zfxxgkml/tjxx/zrzygk/content/post_4319843.html"
TOWN_PAGE = "https://www.dg.gov.cn/hengli/gk/"
PAPER = "https://www.sciencedirect.com/science/article/pii/S0263224125016987"
ODBL = "© OpenStreetMap contributors, ODbL 1.0 https://www.openstreetmap.org/copyright"


def fetch(url, part, stage_name, *, pbf=False):
    # Headers stay in memory. Do not persist redirects, cookies or error bodies.
    offset = safe(part).stat().st_size if part.exists() else 0
    cmd = ["curl", "-q", "-fsL", "--proto", "=https", "--proto-redir", "=https",
           "--connect-timeout", "30", "--speed-time", "90", "--speed-limit", "1024",
           "--max-time", "7200" if pbf else "90", "-D", "-", "-o", str(part)]
    if pbf:
        cmd.extend(["-H", "If-Match: " + ETAG, "-C", "-"])
    else:
        check(not offset, "Unexpected partial reference")
    run = subprocess.run(cmd + [url], stdout=subprocess.PIPE)
    headers = run.stdout.decode("latin1").replace("\r", "")
    codes = re.findall(r"^HTTP/\S+ (\d+)", headers, re.M)
    final = headers.rsplit("\nHTTP/", 1)[-1]
    fields = {key.lower(): val.strip() for key, val in
              re.findall("^([a-zA-Z-]+): *(.+)$", final, re.M)}
    meta = dict(url=url, acquired_utc=now(), http=codes, curl_exit=run.returncode, offset=offset,
                etag=fields.get("etag"), last_modified=fields.get("last-modified"),
                content_range=fields.get("content-range"), length=fields.get("content-length"))
    event(stage_name, **meta)
    if run.returncode or codes[-1:] != (["206"] if offset else ["200"]):
        raise OSError(f"curl {run.returncode}, HTTP {codes[-1:]}")
    if pbf:
        check(fields.get("etag") == ETAG and (not offset or
              meta["content_range"] == f"bytes {offset}-{SIZE-1}/{SIZE}"), "Different PBF version/range")
        check(part.stat().st_size == SIZE, "PBF length")
    return meta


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
        ("study.html", PAPER, "Elsevier, for source verification only",
         lambda b: b"Hengli" in b and b"UrbanLPR" in b),
        ("dongguan.html", CITY_PAGE, "东莞市自然资源局，未标开放许可", lambda b: matches(b, "113°31")),
        ("hengli.html", TOWN_PAGE, "东莞市政府，未标开放许可", lambda b: matches(b, "横沥镇")),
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
        fetch(URL, part, "geofabrik", pbf=True)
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
