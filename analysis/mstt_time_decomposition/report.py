"""Chinese report from the audit markers. It does not embed a commit SHA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.mstt_time_decomposition.common import FREQS, GROUPS


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    ops = Path(args.ops)
    light = {f"{group}_{frequency}": _read(ops / "audit" / "light" / f"{group}_{frequency}.json")
             for group in ("Control", *GROUPS) for frequency in FREQS}
    decompose = {f"{group}_{frequency}": _read(ops / "audit" / "decompose" / f"{group}_{frequency}.json")
                 for group in ("Control", *GROUPS) for frequency in FREQS}
    selection = _read(ops / "audit" / "selection.json")
    deep = {}
    for group in selection.get("groups", []):
        for frequency in FREQS:
            deep[f"{group}_{frequency}"] = _read(ops / "audit" / "deep" / f"{group}_{frequency}.json")
    identity = _read(ops / "audit" / "init_identity.json") if (ops / "audit" / "init_identity.json").is_file() else {}
    report_dir = Path("analysis/mstt_time_decomposition/report")
    report_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 时间表示分解",
        "",
        "对照问题用验证集五采样种子平均的 projected inflow MAE。Δ 是候选减 Control 或减另一候选，负数表示 MAE 下降。",
        "",
        "## 首屏",
        "",
        _answers(light, selection, deep, identity),
        "",
        "## 逐频验证 inflow MAE",
        "",
        _table(light),
        "",
        "## 表的成分",
        "",
        _energy(decompose),
        "",
        "## 深度替换",
        "",
        _deep(deep),
        "",
        "初始化说明：A–E 共用当前代码的 RNG 顺序。占位 TOD/DOW 消耗发生在 NID 的 trunc_normal 之前，因此 NID 初值不声称与 Control 相同。块、头和 Adaptive 是否相同以 init_identity.json 的哈希为准。",
        "",
        "本轮只覆盖宣城、当前划分和这一次训练初始化。",
    ]
    (report_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (report_dir / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def _read(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _mae(body: dict, split: str) -> float:
    return float(body["metrics"][split]["inflow_mae"])


def _answers(light, selection, deep, identity) -> str:
    chosen = selection.get("groups", [])
    lines = [f"自动选中的两组是 {' 和 '.join(chosen) or '尚未选出'}。"]
    if chosen:
        for group in chosen:
            values = [_mae(light[f"{group}_{frequency}"], "validation") for frequency in FREQS]
            lines.append(f"{group} 四频验证 inflow MAE 等权平均 {sum(values) / len(values):.6f}。")
    lines.append("A−Control 看官方两类日历替换七类星期。B−A 和 D−C 看小时化。C−A 和 D−B 看联合表相对分表。E−A 和 E−D 看混合。逐频数字在下表，不用一行总平均代替 day。")
    matches = identity.get("matches_control") or {}
    if matches:
        lines.append("与 Control 初始化哈希一致的模块：" + json.dumps(matches, ensure_ascii=False))
    if deep:
        lines.append("深度阶段的验证选择和测试只读数字见下一节。")
    return "\n".join(lines)


def _table(light) -> str:
    header = "|组|" + "|".join(FREQS) + "|"
    sep = "|---|" + "|".join("---:" for _ in FREQS) + "|"
    rows = [header, sep]
    for group in ("Control", *GROUPS):
        cells = []
        for frequency in FREQS:
            cells.append(f"{_mae(light[f'{group}_{frequency}'], 'validation'):.4f}")
        rows.append("|" + group + "|" + "|".join(cells) + "|")
    return "\n".join(rows)


def _energy(decompose) -> str:
    rows = ["|组|频率|交互能量|交互最大绝对值|小时内最大绝对值|", "|---|---|---:|---:|---:|"]
    for group in ("Control", *GROUPS):
        for frequency in FREQS:
            body = decompose[f"{group}_{frequency}"]
            rows.append(
                f"|{group}|{frequency}|{body['energy'].get('interaction', float('nan')):.4f}|"
                f"{body['interaction_max_abs']:.3e}|{body['within_hour_max_abs']:.3e}|"
            )
    return "\n".join(rows)


def _deep(deep) -> str:
    if not deep:
        return "没有深度结果。"
    rows = ["|键|验证上选定的替换|该替换的测试 MAE|恢复最大差|", "|---|---|---:|---:|"]
    for key, body in deep.items():
        rows.append(f"|{key}|{body.get('chosen_on_validation')}|{body.get('test_of_chosen')}|" f"{body.get('restore_max_abs')}|" )
    return "\n".join(rows)


if __name__ == "__main__":
    raise SystemExit(main())
