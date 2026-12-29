"""Compare every extracted OSM object against its source, including role strings."""
import hashlib
import subprocess

from .common import AUDIT, CHINA, CITY, check, digest, event, read, stage, write


def opl(command):
    # Ordered plain OSM object records have no varying file header.
    event("compare", command=command)
    h, count = hashlib.sha256(), 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as p:
        while data := p.stdout.read(2**20):
            h.update(data)
            count += data.count(b"\n")
        check(p.wait() == 0, "OPL read")
    return dict(objects=count, sha256=h.hexdigest())


def main():
    source = opl(["osmium", "getid", "-I", str(CITY), str(CHINA), "-f", "opl"])
    extract = opl(["osmium", "cat", str(CITY), "-f", "opl"])
    check(source == extract and source["objects"] == sum(read(AUDIT / "roads.json")["count"].values()),
          "OSM object discrepancy")
    write(AUDIT / "object_comparison.json", dict(source_selected=source, extract=extract,
          original=digest(CHINA), city=digest(CITY), identity="ordered full OPL, all object types"))


if __name__ == "__main__":
    with stage("compare"):
        main()
