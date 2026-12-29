"""Additional public evidence about named roads and signal changes in Hengli."""
import json
import sys
from urllib.parse import urlencode

from .acquire import ODBL, TOWN_REFERENCE, document
from .common import event, stage

PLAN = "https://www.dg.gov.cn/attachment/0/285/285827/4268641.pdf"
GAZETTEER = "https://bkso.baidu.com/item/%E6%A8%AA%E6%B2%A5%E9%95%87/17689"


def geography():
    # Town context only. A planning diagram cannot date the observed roads.
    for filename, url, owner, condition in [
        ("hengli_plan_draft.pdf", PLAN, "东莞市政府，横沥镇国土空间总体规划草案",
         lambda b: b.startswith(b"%PDF-") and b"startxref" in b[-4096:] and b.rstrip().endswith(b"%%EOF")),
        ("hengli_bounds.html", GAZETTEER, "百度百科，横沥镇条目",
         lambda b: all(s.encode() in b for s in ("横沥镇", "113°55", "22°59"))),
    ]:
        try:
            document(filename, url, owner + "，仅供核对", condition, "geography")
        except (ValueError, OSError) as exc:
            event("geography", unavailable=url, reason=str(exc)[:160])


def roads(date):
    # Geographic bounds rounded outwards from public town limits. No input
    # derived from detection records, markers or candidate nodes is transmitted.
    time = f'[date:"{date}"]' if date else ""
    query = f'[out:json][timeout:45]{time};way[highway][name](22.98,113.91,23.07,114.04);out geom;'
    return "https://overpass-api.de/api/interpreter?" + urlencode(dict(data=query))


def named(data):
    root = json.loads(data)
    return (root.get("elements") and "remark" not in root and root["osm3s"]["timestamp_osm_base"]
            and all(w.get("type") == "way" and "name" in w["tags"] and w.get("geometry")
                    for w in root["elements"]))


def main():
    for filename, url, license_name, condition in [
        ("names_20230310.json", roads("2023-03-10T12:00:00Z"), ODBL, named),
        ("names_later.json", roads(None), ODBL, named),
        ("zhenxing_2019.html", "https://idg.timedg.com/p/20850602.html",
         "i东莞，未标开放许可", lambda b: "借道左转".encode() in b and "振兴路".encode() in b),
        ("tiantou_2020.html", "https://webzdg.sun0769.com/web/news/content/147173",
         "东莞阳光网，未标开放许可", lambda b: "田头村".encode() in b and "配时".encode() in b),
        ("town_bounds.html", TOWN_REFERENCE, "中国县域，未标开放许可",
         lambda b: "横沥镇" in b.decode("utf-8", "ignore") and b"113" in b),
    ]:
        try:
            document(filename, url, license_name, condition, "supplement")
        except (ValueError, OSError, KeyError) as exc:
            event("supplement", unavailable=url, reason=str(exc)[:160])


if __name__ == "__main__":
    operation = {"supplement": main, "geography": geography}[sys.argv[1] if len(sys.argv) > 1 else "supplement"]
    with stage("supplement" if operation is main else "geography"):
        operation()
