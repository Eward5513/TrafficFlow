"""Compare every extracted OSM object against its source, including role strings."""
import hashlib
import subprocess
import tempfile

from .common import AUDIT, CHINA, CITY, check, digest, event, read, stage, write


def opl(command, *, collect=None, select=None):
    # Ordered plain OSM object records have no varying file header.
    event("compare", command=command)
    h, count = hashlib.sha256(), 0
    with subprocess.Popen(command, stdin=select, stdout=subprocess.PIPE) as p:
        for data in p.stdout:
            h.update(data)
            count += 1
            if collect is not None:
                collect.write(data.split(b" ", 1)[0] + b"\n")
        check(p.wait() == 0, "OPL read")
    return dict(objects=count, sha256=h.hexdigest())


def main():
    # In Osmium 1.11.1 -I requests referenced objects outside the extract too.
    # Only use typed IDs at the start of actual OPL records, in original order.
    with tempfile.TemporaryFile() as typed:
        extract = opl(["osmium", "cat", str(CITY), "-f", "opl"], collect=typed)
        typed.seek(0)
        source = opl(["osmium", "getid", "-i", "-", str(CHINA), "-f", "opl"], select=typed)
    check(source == extract and source["objects"] == sum(read(AUDIT / "roads.json")["count"].values()),
          "OSM object discrepancy")
    write(AUDIT / "object_comparison.json", dict(source_selected=source, extract=extract,
          original=digest(CHINA), city=digest(CITY), identity="ordered full OPL, all object types"))


if __name__ == "__main__":
    with stage("compare"):
        main()
