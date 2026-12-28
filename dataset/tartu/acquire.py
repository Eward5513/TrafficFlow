"""Download only the five pinned Tartu originals. Never run upstream scripts."""
import argparse
import re
import stat
import subprocess
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import NamedTemporaryFile

from .common import check_file, context, digests, layout, lock, log, now, publish, write_json

FORECAST = "https://github.com/novinsh/traffic_forecasting/blob/19fd4ab5b12ddac348ebd1aee3eb687d47231d80/"
CALIB = "https://github.com/Khoshkhah/NRTCalib/tree/4dec561232ee8e6c3f02303f6f28643562d124cb"
ZIP = "calibration_tartu_2023-06-01.zip"
RECORD = "https://zenodo.org/records/8125656"
API = "https://zenodo.org/api/records/8125656"
FILES = {
    "edgeinfo.csv": (1063265, "05520db5c173bc8e3fde3234da5eb968027d4c40c6f2f5edd5f325e00bb00d70"),
    "tartu_edge.csv": (1411711, "cf2f5ae1b53c117509f3442f4d80ec647847938d23abc0a42bade9e664fb1e05"),
    "aggregated.zip": (27901773, "8e6dbfa935e18fa757e867dd218e9de432c7f61d12daea224ab2b489f00e528e"),
    "data.zip": (277538785, "5561f0053349414767367bce57e717bae98cc68d9f7613caf3f8750915c09c51"),
    ZIP: (None, "3575f8af2ae9b41c2885022ab25017e9"),
}


def source(name):
    if name == ZIP:
        return dict(version="v1", record=RECORD, api=API, documentation=CALIB,
                    url=f"{RECORD}/files/{ZIP}?download=1", published_md5=FILES[name][1])
    return dict(script=FORECAST + "download_data.sh", counts=FORECAST + "paper_results/daily_trips.csv",
                filename=name, expected_bytes=FILES[name][0], expected_sha256=FILES[name][1])


def download_url(name, links):
    if name == ZIP:
        return source(name)["url"]
    # Read the four public links from the supplied request or pinned author script.
    # Do not log share keys, signed redirects or unrelated URLs from either document.
    prefix = r"https://www\.dropbox\.com/scl/fi/[a-zA-Z0-9]+/"
    found = re.findall(prefix + re.escape(name) + r"\?rlkey=[a-zA-Z0-9_-]+&dl=[01]",
                       links.read_text(encoding="utf-8"))
    if len(found) != 1:
        raise ValueError(f"Expected one publisher link for {name}")
    return found[0][:-1] + "1"


def inventory(path):
    members, names, files = [], set(), set()
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            name = info.filename
            p = PurePosixPath(name)
            mode = stat.S_IFMT(info.external_attr >> 16)
            if (info.orig_filename != name or "\\" in name or p.is_absolute() or not p.parts
                    or ".." in p.parts or PureWindowsPath(name).drive or p in names
                    or str(p) + ("/" if info.is_dir() else "") != name
                    or mode not in (0, stat.S_IFREG, stat.S_IFDIR) or info.flag_bits & 1):
                raise ValueError("Unsafe, duplicate or encrypted member")
            names.add(p)
            if not info.is_dir():
                files.add(p)
            # ZipExtFile checks CRC at EOF, including when a member is empty.
            with z.open(info) as stream:
                item = digests(stream)
            if item["bytes"] != info.file_size:
                raise ValueError("Wrong uncompressed length")
            members.append(dict(path=name, crc32=f"{info.CRC:08x}",
                                compressed_bytes=info.compress_size, **item))
        if any(set(p.parents) & files for p in names):
            raise ValueError("ZIP file shadows directory")
    return dict(members=members, crc="pass", duplicate_paths=0, unsafe_paths=0)


def verify(path, name):
    size, expected = FILES[name]
    result = check_file(path)
    if result["md5" if name == ZIP else "sha256"] != expected or (
            size is not None and result["bytes"] != size):
        raise ValueError("Unexpected original digest or size")
    if name.endswith(".zip"):
        result.update(inventory(path))
    return result


def transfer(url, temp):
    cmd = ["curl", "-q", "--proto", "=https", "--proto-redir", "=https", "-L",
           "--connect-timeout", "35", "--speed-limit", "1024", "--speed-time", "180",
           "--max-time", "7200", "--fail-with-body", "-s", "--dump-header", "-",
           "--output", str(temp), "--config", "-"]
    run = subprocess.run(cmd, input=f'url = "{url}"\n', capture_output=True, text=True,
                         encoding="latin1")
    codes = re.findall(r"^HTTP/\S+\s+([0-9]{3})", run.stdout, re.M)
    retry = re.findall(r"^Retry-After:[ \t]*(.+)$", run.stdout, re.I | re.M)
    return dict(curl_exit=run.returncode, statuses=codes, retry_after=retry,
                **check_file(temp))


def quarantine_response(temp, run):
    dest = run / (temp.name + ".quarantined")
    with temp.open("rb") as f:
        prefix = f.read(2048).lower()
    if b"<html" in prefix or b"<!doctype html" in prefix:
        # Error pages can include one-time access recovery links. Keep only
        # the diagnostic and the transfer record with original size and hashes.
        restricted = b"unusual traffic" in prefix
        temp.write_text("HTML response omitted. " + (
            "Network restricted for unusual traffic." if restricted else "Unexpected HTML."
        ) + "\n", encoding="utf-8")
    publish(temp, dest)
    return str(dest)


def acquire(name, links, run, *, reuse_only=False):
    raw, project, _ = layout()
    path = raw / name
    info = dict(path=str(path), source=source(name))
    with lock(project, name):
        temp = None
        try:
            if path.exists() or path.is_symlink():
                info.update(action="reuse", verified=verify(path, name))
            elif reuse_only:
                raise FileNotFoundError(f"Original unavailable for reuse: {name}")
            else:
                url = download_url(name, links)
                with NamedTemporaryFile(dir=raw, prefix=f".{name}.", suffix=".part",
                                        delete=False) as f:
                    temp = Path(f.name)
                log(run / "events.jsonl", file=name, stage="downloading", part=temp.name)
                transfer_info = transfer(url, temp)
                log(run / "events.jsonl", file=name, stage="response", **transfer_info)
                info.update(transfer=transfer_info)
                if transfer_info["curl_exit"] or transfer_info["statuses"][-1:] != ["200"]:
                    raise OSError("Unsuccessful HTTPS transfer")
                info.update(action="download", verified=verify(temp, name))
                publish(temp, path)
                info["acquired_utc"] = now()
            if check_file(path)["sha256"] != info["verified"]["sha256"]:
                raise OSError("Original readback failed")
            info.update(status="verified", verified_utc=now())
        except Exception as e:
            info.update(status="failed", error=type(e).__name__ + ": " + str(e)[:250])
            if temp and temp.exists():
                info["quarantine"] = quarantine_response(temp, run)
        write_json(run / (name + ".json"), info)
        log(run / "events.jsonl", file=name, stage=info["status"],
            size=info.get("verified", {}).get("bytes"), error=info.get("error"))
        return info["status"] == "verified"


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--links", type=Path)
    mode.add_argument("--reuse-only", action="store_true")
    parser.add_argument("names", nargs="+", choices=FILES)
    args = parser.parse_args()
    if any(n != ZIP for n in args.names) and not (args.links or args.reuse_only):
        parser.error("--links must point to the supplied request or publisher script")
    raw, project, audit = layout()
    raw.mkdir(exist_ok=True)
    run = audit / "acquisition" / now().replace(":", "")
    run.mkdir(parents=True)
    write_json(run / "context.json", dict(**context(), files=args.names, reuse_only=args.reuse_only))
    results = [acquire(n, args.links, run, reuse_only=args.reuse_only) for n in args.names]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
