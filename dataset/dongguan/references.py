"""Additional public evidence about named roads and signal changes in Hengli."""
import json
from urllib.parse import urlencode

from .acquire import ODBL, TOWN_REFERENCE, document
from .common import event, stage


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
    with stage("supplement"):
        main()
