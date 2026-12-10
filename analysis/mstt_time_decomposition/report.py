"""Chinese report from the audit markers. It does not embed a commit SHA."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from analysis.mstt_time_decomposition.common import FREQS, GROUPS, mark_named

REPORT_DIR = Path(__file__).resolve().parent / "report"


def _inputs(ops: Path) -> tuple[dict, dict, dict, dict, dict]:
    identity_path = ops / "audit" / "init_identity.json"
    if not identity_path.is_file():
        raise SystemExit("report refused: identity summary is missing")
    light = {f"{group}_{frequency}": _read(ops / "audit" / "light" / f"{group}_{frequency}.json")
             for group in ("Control", *GROUPS) for frequency in FREQS}
    decompose = {f"{group}_{frequency}": _read(ops / "audit" / "decompose" / f"{group}_{frequency}.json")
                 for group in ("Control", *GROUPS) for frequency in FREQS}
    selection = _read(ops / "audit" / "selection.json")
    groups = list(selection.get("groups") or [])
    if len(groups) != 2:
        raise SystemExit("report refused: selection does not name two groups")
    deep = {}
    for group in groups:
        for frequency in FREQS:
            deep[f"{group}_{frequency}"] = _read(ops / "audit" / "deep" / f"{group}_{frequency}.json")
    if len(deep) != 8:
        raise SystemExit("report refused: deep outputs are incomplete")
    return light, decompose, selection, deep, _read(identity_path)


def write_report(ops: Path, *, report_dir: Path | None = None, appendix: str | None = None) -> None:
    """Write REPORT.md only after identity, 24 light, 24 decompose, selection, and 8 deep outputs exist."""
    light, decompose, selection, deep, identity = _inputs(ops)
    report_dir = Path(report_dir) if report_dir is not None else REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    if appendix:
        if "blob/" in appendix or appendix.lstrip().startswith("/") or "\n/" in appendix:
            raise SystemExit("report refused: appendix must use relative paths")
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
        "## 对照",
        "",
        _contrasts(light),
        "",
        "## 表的成分",
        "",
        _energy(decompose),
        "",
        _parameters(decompose),
        "",
        _support(ops),
        "",
        "## 深度替换",
        "",
        _deep(deep),
        "",
        "初始化说明：A–E 共用当前代码的 RNG 顺序。占位 TOD/DOW 消耗发生在 NID 的 trunc_normal 之前，因此 NID 初值不声称与 Control 相同。块、头和 Adaptive 是否相同以 init_identity.json 的哈希为准。",
        "",
        "本轮只覆盖宣城、当前划分和这一次训练初始化。",
    ]
    if appendix:
        lines.extend(["", appendix])
    text = "\n".join(lines) + "\n"
    if "blob/" in text or "## 深度替换" not in text or "## 表的成分" not in text:
        raise SystemExit("report refused: generated text is missing its required sections")
    _atomic_text(report_dir / "REPORT.md", text)
    _atomic_text(report_dir / "selection.json", json.dumps(selection, ensure_ascii=False, indent=2) + "\n")
    mark_named(ops, "report", {"groups": selection["groups"], "deep": len(deep), "light": len(light), "decompose": len(decompose)})


def report_ready(ops: Path) -> bool:
    from MSTT.queue_logic import publish_evidence_ok

    marker = Path(ops) / "audit" / "markers" / "report.json"
    report = REPORT_DIR / "REPORT.md"
    if not marker.is_file() or not report.is_file():
        return False
    try:
        body = json.loads(marker.read_text(encoding="utf-8"))
        selection = json.loads((Path(ops) / "audit" / "selection.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    markers = {"report": body}
    identity = Path(ops) / "audit" / "markers" / "identity.json"
    if identity.is_file():
        try:
            markers["identity"] = json.loads(identity.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
    for kind in ("light", "decompose", "deep"):
        folder = Path(ops) / "audit" / "markers"
        if not folder.is_dir():
            return False
        for path in folder.glob(f"{kind}_*.json"):
            stem = path.stem
            _prefix, group, frequency = stem.split("_", 2)
            try:
                markers[f"{kind}|{group}|{frequency}"] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return False
    ok, _reason = publish_evidence_ok(markers, selection)
    text = report.read_text(encoding="utf-8")
    return ok and "blob/" not in text and "## 深度替换" in text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    ops = Path(args.ops)
    if report_ready(ops):
        return 0
    write_report(ops)
    return 0


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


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


def _contrasts(light) -> str:
    """Δ is the candidate minus the reference. A negative value is a lower inflow MAE."""
    pairs = (
        ("A", "Control", "官方日型替换星期"),
        ("B", "A", "分表小时化"),
        ("D", "C", "联合表小时化"),
        ("C", "A", "同时刻的联合相对分表"),
        ("D", "B", "同小时的联合相对分表"),
        ("E", "A", "混合表相对日型分表"),
        ("E", "D", "混合表相对小时联合"),
    )
    header = "|对照|含义|" + "|".join(FREQS) + "|"
    sep = "|---|---|" + "|".join("---:" for _ in FREQS) + "|"
    rows = [
        "Δ = 候选 − 参照，单位是验证集五采样种子等权的 projected inflow MAE。负数表示误差下降。day 单独成列，不并进其它频率。",
        "",
        header,
        sep,
    ]
    for left, right, meaning in pairs:
        cells = []
        for frequency in FREQS:
            delta = _mae(light[f"{left}_{frequency}"], "validation") - _mae(light[f"{right}_{frequency}"], "validation")
            cells.append(f"{delta:.4f}")
        rows.append(f"|{left}−{right}|{meaning}|" + "|".join(cells) + "|")
    return "\n".join(rows)


def _parameters(decompose) -> str:
    rows = ["|组|频率|时间表参数量|预期参数量|", "|---|---|---:|---:|"]
    for group in ("Control", *GROUPS):
        for frequency in FREQS:
            body = decompose[f"{group}_{frequency}"]
            counted = body.get("time_parameter_count")
            expected = body.get("expected_time_parameter_count")
            rows.append(f"|{group}|{frequency}|{counted if counted is not None else ''}|{expected if expected is not None else ''}|")
    return "\n".join(rows)


def _support(ops: Path) -> str:
    path = Path(ops) / "audit" / "training_support.json"
    if not path.is_file():
        return ""
    body = json.loads(path.read_text(encoding="utf-8"))
    lines = ["## 训练日支持", ""]
    for frequency, item in body.get("frequencies", {}).items():
        lines.append(
            f"- {frequency}: 训练日 {item.get('train_days')} 天，安排休息 {item.get('arranged_rest')}，工作 {item.get('arranged_work')}。"
        )
    return "\n".join(lines)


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
