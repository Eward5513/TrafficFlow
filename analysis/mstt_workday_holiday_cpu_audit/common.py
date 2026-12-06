"""Paths, thread caps and the frozen 2023 holiday calendar for the workday/holiday CPU audit.

Heavy outputs go to the data disk (``AUDIT_DATA``); the git tree keeps code, the light tables, the figures and the
Chinese report. ``cap_threads`` runs before numpy or torch are imported by the caller.
"""

from __future__ import annotations

import os as _os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_THREAD_LIMIT"):
    _os.environ[_name] = "1"
_os.environ["CUDA_VISIBLE_DEVICES"] = ""
_os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from analysis.mstt_ad32_p5_p35_day_dow_audit import common as P  # noqa: E402

read_json, write_json, read_csv, write_csv = P.read_json, P.write_json, P.read_csv, P.write_csv
sha256_file, now, thread_snapshot = P.sha256_file, P.now, P.thread_snapshot
FREQS, BANDS, BAND_LABEL, SAMPLING_SEEDS = P.FREQS, P.BANDS, P.BAND_LABEL, P.SAMPLING_SEEDS
split_dates, weekday_of, WEEKDAY_NAMES = P.split_dates, P.weekday_of, P.WEEKDAY_NAMES
run_dir, window_root, dataset_id = P.run_dir, P.window_root, P.dataset_id

OUT = Path(__file__).resolve().parent
AUDIT_NAME = "mstt_workday_holiday_cpu_audit"
AUDIT_DATA = P.data_root() / "xuancheng26/training_results_3s/audits" / AUDIT_NAME
OLD_AUDIT_DATA = P.AUDIT_DATA
OLD_TABLES = P.OUT / "tables"
TASKS_MAX = 90
CODE_VERSION = "workday_holiday_v1"

# 国务院办公厅《关于2023年部分节假日安排的通知》（国办发明电〔2022〕16号，2022-12-08）。
# https://app.www.gov.cn/govdata/gov/202212/08/495070/article.html
# 只固化本数据集日期范围内实际适用的条目；标签描述的是公开安排，当天的交通形态由数据另行验证。
HOLIDAY_NOTICE = {
    "document": "国务院办公厅关于2023年部分节假日安排的通知",
    "reference": "国办发明电〔2022〕16号",
    "issued": "2022-12-08",
    "source": "https://app.www.gov.cn/govdata/gov/202212/08/495070/article.html",
    "applicable": {
        "2023_04_05": "清明节，放假一天",
        "2023_04_23": "劳动节调休：4月23日（星期日）上班",
        "2023_04_29": "劳动节假期：4月29日至5月3日放假调休，共5天",
        "2023_04_30": "劳动节假期：4月29日至5月3日放假调休，共5天",
    },
}
STATUTORY = {"2023_04_05", "2023_04_30"}          # 清明节、劳动节当天
MAKEUP_WORKDAY = {"2023_04_23"}                    # 星期日补班
HOLIDAY_PERIOD = {"2023_04_29", "2023_04_30"}      # 劳动节假期内（数据只覆盖到 04-30）
REST_BY_ARRANGEMENT = {"2023_04_05"} | HOLIDAY_PERIOD


def calendar_row(date: str, split: str) -> dict:
    """One natural day. Both binary rules and the fields they are built from are kept side by side."""
    dow = weekday_of(date)
    weekend = int(dow >= 5)
    rest = int(date in REST_BY_ARRANGEMENT or (weekend == 1 and date not in MAKEUP_WORKDAY))
    return {
        "date": date, "split": split, "dow": dow, "dow_name": WEEKDAY_NAMES[dow],
        "plain_weekend": weekend,                                              # 普通周末：周六、周日 = 1
        "arranged_rest": rest,                                                 # 按安排休息：周末 + 放假 - 补班
        "makeup_workday": int(date in MAKEUP_WORKDAY),                         # 周末补班
        "statutory_holiday": int(date in STATUTORY),                           # 法定节假日当天
        "holiday_period": int(date in HOLIDAY_PERIOD),                         # 假期内（含调休连休）
        "rules_agree": int(weekend == rest),                                   # 两种二分类是否一致
        "relabelled": int(weekend != rest),
        "notice_clause": HOLIDAY_NOTICE["applicable"].get(date, ""),
    }


def centroids(table, dates: list[str], rest_of: dict[str, int]):
    """Two vectors, one vote per training date: mean of the checkpoint's DOW row of each date in the group."""
    import numpy as np

    groups = {0: [], 1: []}
    for date in dates:
        groups[int(rest_of[date])].append(table[weekday_of(date)])
    out = {}
    for label, rows in groups.items():
        out[label] = None if not rows else np.mean(np.stack(rows), axis=0)
    return out, {label: len(rows) for label, rows in groups.items()}
