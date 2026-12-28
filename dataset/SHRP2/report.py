"""Chinese narrative built from the same counts as the archived tables."""
from .common import CFG, STATES, read


def pct(v):
    return "待核" if v is None else f"{100*v:.4f}%"


def table(head, rows):
    return "\n".join("| " + " | ".join(str(x) for x in row) + " |"
                     for row in [head, ["---"]*len(head), *rows])


def turn(t, k):
    stat = t.get(k, {})
    return f'{stat.get("types", 0):,}/{stat.get("occurrences", 0):,}'


def render(p, qc, extracts, network, api, summary, dest, marker, root):
    stats, pairs, groups, union, intersection = summary
    days = list(stats)
    all_days = groups["all"]
    blocks = []
    add = blocks.append
    history = read(root / "recovery_history.json")
    add(f'# SHRP2 Chicago 场景 {days[0]}–{days[-1]} 的轨迹、路网与五分钟四态审计')
    add(f'批次 `{p["batch"]}`，代次 `{p["generation"]}`。{p["start"]} 至 {qc["finished"]}（UTC，科学计算）。'
        f'执行状态 **{qc["execution"]}**，完成 {len(days)}/{len(qc["planned"])} 个场景，'
        f'{len(pairs)} 对。{qc["science"]}。')
    if len(days) == 10 and set(days) == {d for pair in CFG["hypotheses"].values() for d in pair}:
        early = [groups[k]["periods"][1]["mean_share"] for k in ("D","candidate")]
        midday = [groups[k]["periods"][3]["mean_share"] for k in ("D","candidate")]
        add(f'建议优先比较 [0,1080) 分钟内的连续完整片，共 {all_days["core_windows"]:,} 个末片重建候选窗口。'
            f'04 和 09 的早间占比与其他场景相差 {(early[0]-early[1])*100:+.2f} 个百分点，'
            f'午间相差 {(midday[0]-midday[1])*100:+.2f} 个百分点，建议单列。'
            '后续划分需检查候选需求组之间和组内的相似性。')
    add(table(["场景", "记录", "有效车 ID", "有向路段", "首入至末出/min", "异常车", "行匹配", "残差非零格",
               "全段片/窗口", "建议片/窗口"],
              ((d, f'{s["raw"]:,}', f'{s["vehicles"]:,}', s["network"]["links"],
                f'{s["start_tick"]/10:g}–{s["end_tick"]/10:g}', pct(s["abnormal_fraction"]),
                pct(s["network"]["row_rate"]), s["qc"]["nonzero"],
                f'{s["full"]["bins"]}/{s["full"]["windows"]}', f'{s["core"]["bins"]}/{s["core"]["windows"]}')
               for d, s in stats.items())))
    add(f'按有效记录可以统计路段流量和边界存量。{all_days["vehicles"]:,} 个场景内车辆 ID 中，'
        f'{all_days["abnormal"]:,} 个存在路径断点、时间不接续、正时长重叠或完全重复。'
        + ('建议先对异常 ID 做保留与整车隔离的敏感性对照，再确定抽样总体。' if all_days["abnormal"] else
           '现有证据支持按场景和车辆 ID 整车抽样。')
        + '单条记录有明确路段和时间即可计数。若一个 ID 混合了多条路径，按记录计算的占用可能高于实际唯一车辆数。'
          '本次保留全部场景，未执行抽样、建模、划分或生成训练窗口。')
    add("## 输入与精度")
    add('[USDOT 轨迹表](https://data.transportation.gov/Automobiles/SHRP2-L38-Simulated-Vehicle-Trajectory-Data-for-th/5js8-2ffg)'
        '提供仿真车辆的路段区间。按 CSV 逻辑记录计数，表头不占序号，首条数据为 1。每个源都读到 gzip EOF 并检查 CRC，'
        '核对压缩包处理前后摘要、解压流和落盘 CSV 的字节摘要。表中历史数来自 rowsUpdatedAt=1752008232 的先前快照。'
        '独立计数要求同版元数据和官方分组或单场景计数查询均成功。空缺以 — 标记。')
    add(table(["场景", "gzip 字节", "CSV 字节", "本代动作", "下载日志", "历史数", "独立计数", "隔离", "完整重复", "表头"],
              ((d, x["gzip"]["bytes"], x["csv"]["bytes"], "复用" if x["action"] == "reused" else x["action"], x["row_comparisons"]["log"] or "—",
                x["row_comparisons"]["historical"] or "—", api["counts"].get(d, "—"), stats[d]["quarantined"],
                stats[d]["anomalies"]["duplicate"]["rows"], "异" if stats[d]["schema"]["order_changed"] else "同")
               for d, x in sorted(extracts.items()) if d in stats)))
    add(f'官方目录同版缓存覆盖 {len(api.get("catalog", {}))} 个场景，'
        f'独立查询取得 {len(api["counts"])} 个场景的计数。'
        '即使行数一致，也不能证明与服务器逐字节相同。')
    if set(api["counts"]) != set(days):
        missing = sorted(set(days)-api["counts"].keys())
        add("没有单独聚合查询结果的场景为 " + "、".join(missing) +
            "。其中在同版官方目录有缓存计数的场景为 " +
            ("、".join(d for d in missing if d in api.get("catalog", {})) or "无") +
            "。缺少外部计数的场景为 " +
            ("、".join(d for d in missing if d not in api.get("catalog", {})) or "无") +
            "。下载日志只能证明与本地下载记录一致。")
    add(f'采用仿真分钟，出入时刻按 0.1 分钟刻度。最大偏差分别为 '
        f'{max(s["fields"]["start_time"]["0.1"]["deviation"]["max"] for s in stats.values()):.8g}、'
        f'{max(s["fields"]["end_time"]["0.1"]["deviation"]["max"] for s in stats.values()):.8g} 分钟。'
        f'舍入容差 {CFG["minute_tolerance"]} 分钟，超差原值保留并隔离。全程保留 link_tt 原精度。'
        '按时标跨度、行程时间差及模型长度交叉判断单位，公开表字段本身没有单位注释。')
    speeds = [s["time_scale"]["kmh_if_minute"] for s in stats.values() if "time_scale" in s]
    if speeds:
        add(f'将每次经过对应的模型长度求和，再除以所有记录的区间时长之和，各场景折算值为 '
            f'{min(speeds):.1f}–{max(speeds):.1f} km/h。若时标为秒则为 '
            f'{60*min(speeds):.0f}–{60*max(speeds):.0f} km/h。量级支持分钟口径，'
            '这项诊断假定每条记录覆盖整条模型路段，不能代替测速。')
    add(table(["场景", "末入/min", "首出/min", "时长中位/min", "P99", "最大", "零时长", "其中 tt>0", "负时长",
               "差绝对值>0.1+容差", "tt 偏离 0.01"],
              ((d, s["last_start_tick"]/10, s["first_end_tick"]/10,
                *[f'{s["duration_min"][k]:.4g}' for k in ("p50", "p99", "max")], s["zero_duration"],
                *[s["anomalies"][k]["rows"] for k in ("zero_with_positive_tt","negative_duration","tt_discrepancy_gt_tick")],
                s["fields"]["link_tt"]["0.01"]["above_tolerance"]) for d, s in stats.items())))
    add('对 11 列按列名读取，错宽、缺列、空值、非有限数、非整数路网标识、混入场景及非法出入区间按并集隔离。'
        '标记可重叠。每场景 audit.json 记录字段分布、异常分母、例子和隔离位组合，diagnostics/ 存全部命中记录号。'
        '车辆标识始终按原文建字典，路网标识另以十进制整数文本匹配。前导零和多对一分别检查。'
        '不能排除上游导出前已丢失的标识精度。')
    issues = [v for s in stats.values() for k,v in s["anomalies"].items() if v["quarantine"]]
    add(f'逐行身份、列宽、空值、数值和时间有效性合计命中 {sum(v["rows"] for v in issues):,} 次。'
        f'各场景路网 ID 规范化多对一合计 {sum(s["fields"][k]["many_to_one"] for s in stats.values() for k in ("upnode","downnode","link_id"))} 个。'
        f'共有 {sum(s["fields"]["link_tt"]["0.1"]["above_tolerance"] for s in stats.values()):,} 条 link_tt 偏离 0.1 刻度。'
        f'区间时长与 link_tt 差的绝对值最大 {max(s["tt_abs_delta_min"]["max"] for s in stats.values()):.3f} 分钟，'
        '超出一刻度的差异不能都归为浮点误差。四态只取区间端点。')
    add(f'在 {all_days["raw"]:,} 条记录中，零时长且 link_tt 为正的有 '
        f'{sum(s["anomalies"]["zero_with_positive_tt"]["rows"] for s in stats.values()):,} 条，'
        f'时长差绝对值超过 0.1 分钟加容差的有 '
        f'{sum(s["anomalies"]["tt_discrepancy_gt_tick"]["rows"] for s in stats.values()):,} 条。'
        '上述标记不用于剔除车辆。')
    for label, name in [("zero_with_positive_tt","零时长且 tt 为正"),("tt_discrepancy_gt_tick","差异超过一刻度及容差")]:
        cases = [(d, s["anomalies"][label]["examples"][0]) for d,s in stats.items() if s["anomalies"][label]["examples"]]
        if cases:
            d, case = cases[0]
            row = case["fields"]
            add(f'{name}的例子见 {d} 第 {case["record"]} 条。进入 {row[4]}，退出 {row[5]}，link_tt 为 {row[6]}。')
    add("## 车辆路径")
    add('按场景和 vehid 在全文件归并。对照文件原序与按进入、退出、原序号稳定排序的结果。异常对为前终点与后起点不一致或后进入减前退出非零的并集。'
        '正时长交叠用历史最晚退出筛选并枚举全部相交对，含嵌套区间。完全同刻的先后可能有歧义。重访、原路返回和零时长单独计数，不因这些现象删除行。')
    add(table(["场景","每车段数 P50/P95","车时长 P50/P95 分","单段车","重排车","相邻对","原序异常对","排序异常对",
               "断点","异常车","异常车所涉行","异路重叠对","重访车","同起讫车"],
              ((d, *[f'{s[k]["p50"]:g}/{s[k]["p95"]:g}' for k in ("segments_per_vehicle","observed_minutes")],
                pct(s["single_link"]/s["vehicles"]), s["reordered_vehicles"], s["pairs"],
                s["original"]["abnormal"]["pairs"], s["sorted"]["abnormal"]["pairs"], s["sorted"]["disconnected"]["pairs"],
                s["abnormal_vehicles"], s["abnormal_vehicle_rows"], s["positive_overlaps"]["different_link"],
                s["revisit_vehicles"], s["ambiguous_vehicles"]) for d, s in stats.items())))
    add(f'{sum(v["shared_ids"]>0 for v in pairs)} 对场景有完全相同的 ID 文本，单对最多 '
        f'{max((v["shared_ids"] for v in pairs), default=0):,} 个。跨场景不连接路径。'
        'vehicles.csv 提供逐车标记，positive_overlaps.csv 和 gaps_sorted.csv 可定位交叠和时间差。')
    add(f'原始文件次序下共 {sum(s["original"]["abnormal"]["pairs"] for s in stats.values()):,} 个异常对。'
        f'重排涉及 {sum(s["reordered_vehicles"] for s in stats.values()):,} 辆车。排序后共 '
        f'{sum(s["pairs"] for s in stats.values()):,} 对，其中进入时刻并列 '
        f'{sum(s["sorted"]["tied_start"]["pairs"] for s in stats.values()):,} 对，'
        f'连续零时长 {sum(s["sorted"]["zero_chain"]["pairs"] for s in stats.values())} 对。'
        '时间差和空间连接的结果只适用于这种稳定排序。')
    for d, s in stats.items():
        for kind, v in s["id_forms"].items():
            if kind != "digit_underscore_digit":
                label = {"digits":"纯数字","trailing_underscore":"以下划线结尾","other":"其他"}[kind]
                add(f'{d} 的{label}形式有 {v["vehicles"]:,} 个 ID，涉及 {v["rows"]:,} 条，'
                    f'其中路径异常车 {v["abnormal"]}。')
    if any(len(s["id_forms"]) > 1 for s in stats.values()):
        add('外观异常提示可能截断，不能据此推断原始编号。逐个原文见 unusual_ids.csv。'
            '单段车无法做相邻路段核对，零异常率也没有消除这一限制。')
    for d, s in stats.items():
        if s["sorted"]["abnormal"]["examples"]:
            add(f'{d} 的异常相邻记录号样例为 {s["sorted"]["abnormal"]["examples"]}。')
    if "01" in stats:
        s = stats["01"]
        values = (s["vehicles"], s["network"]["links"], s["pairs"])
        add(f'01 的车、路、相邻对复算为 {values}，'
            + ('与历史独立参照一致。' if values == (831070,4794,15417379) else '与历史参照存在差异，需检查版本与隔离记录。'))
    add("## 路网与转向")
    if network:
        n = network["checks"]
        add(f'[AMS Chicago](https://rosap.ntl.bts.gov/view/dot/32652) 的[原始 ZIP](https://doi.org/10.21949/1500856)'
            f' 中三份核心 DAT 已按参考 SHA-256 核验。{n["zones"]} 区、{n["nodes"]} 物理节点、{n["links"]} 有向路段。'
            '跳过节点块后按有向路段行号从 0 开始，逐条反查原始三元组。xy 的 x 除以百万，y 取负再除以百万，'
            f'经度 {n["lon"]["min"]} 至 {n["lon"]["max"]}，纬度 {n["lat"]["min"]} 至 {n["lat"]["max"]}。'
            '模型长度用英尺乘 0.3048，标示速度用 mph 乘 1.609344。车道、限速、信号和转向设置仅供参考。'
            '端点一致能支持路段索引与拓扑，无法证明仿真参数相同。')
        gis = n["geometry"]
        add((f'几何共 {gis["shapes"]} 条，两端都在 0.0001 度内的有 {gis["within_1e_4_deg"]} 条，'
             f'最近节点按正向命中 {gis["forward"]} 条。') if gis["available"] else "缺少 GIS 折线，几何仅核到节点及有向端点。")
        add(f'network.dat 路段块从 1 起数第 1、2 列为上下游，第 5、6、9 列为长度、车道和标示速度。'
            f'全网有 {n["topology"]:,} 对可接，movement.dat 每行前两列定义入路段，'
            f'余列非零节点给出 {n["movements"]:,} 对参考转向。全网保留 {len(union["missing"])} 条从未出现的路段，'
            f'其 ID 为 {", ".join(union["missing"][:20])}。逐场景未覆盖表见 unobserved.csv。')
        add(table(["静态图", "顶点", "有向边", "弱分量", "强分量", "孤立顶点"],
                  ((label, v["vertices"], v["arcs"], v["weak"], v["strong"], len(v["isolates"]))
                   for label,v in [("物理端点",union["ams_physical"]),("路段可接",union["topology"]),
                                   ("路段参考转向",union["movement"])])))
    else:
        add("AMS 尚未核验。此版用观测子图，未列转向与零流量覆盖均无法据此判定。")
    add('物理图以端点为顶点，有向路段为边。路段图以有向路段为顶点，仅当前路终点等于后路起点时连边。'
        '分量按弱/强次序。交集按共同路段及其端点计算，另有 '
        f'{intersection["common_physical_nodes"]} 个各场景共同出现的物理节点。低流量为全场景 1–10 次经过。')
    add(table(["范围","路段","端点","种类匹配","行匹配","冲突 ID","反向行","未知行","低流量","未出现","物理分量","路段分量","孤路"],
              ((d, v["links"], v["nodes"], pct(v["link_rate"]), pct(v["row_rate"]), len(v["conflicts"]),
                v["row_classes"].get("reverse",0), v["row_classes"].get("unknown",0), v["one_to_ten"], v["zero"],
                *[f'{v[k]["weak"]}/{v[k]["strong"]}' for k in ("physical","road")], len(v["road"]["isolates"]))
               for d,v in [(d,s["network"]) for d,s in stats.items()]+[("并集",union),("交集",intersection)])))
    add("转向按种类/次数列示，分母为稳定排序后全部相邻对。拓扑、movement 和实测分表。立即返回可与列出转向重叠。其余未列仅计可接且非立即返回的转向。未列出本身不能认定为错误。全量频次仅用于审计。")
    add(table(["范围","相邻","拓扑可接","movement 列出","立即返回","其余未列"],
              ((d, *[turn(t,k) for k in ("all","topology","listed","reverse","other_unlisted")])
               for d,t in [(d,s["turns"]) for d,s in stats.items()]+[("并集",union["turns"])])))
    if network:
        t = union["turns"]
        missing = t["all"]["occurrences"] - t.get("listed", {}).get("occurrences", 0)
        add(f'仅按 movement 表约束会遗漏 {missing:,} 次观测转向。后续可用静态端点可接关系定义上下游，'
            '把是否列入参考转向作为单独属性。涉及实测频率的特征应在将来的训练范围内重新统计。')
    add("## 五分钟数据与覆盖")
    add('每路每片 [a,b) 直接计进入、退出，含首次和末次事件。片首和片末分别数 s < a ≤ e、s < b ≤ e 的区间。'
        '零时长同片各进出一次，不占边界。宣城 independent_fcd_v1 另有逐秒 SUMO FCD 的边界前一秒实测快照。'
        '这里四态共用区间表，代数闭合只检验实现一致性。检查了非负整数、相邻存量连续、首尾存量为零和事件总数。'
        f'片末减片首减流入加流出的残差最大绝对值为 {max(s["qc"]["max_abs"] for s in stats.values())}，'
        f'共检查 {sum(s["qc"]["cells"] for s in stats.values()):,} 个逐路逐片单元。')
    add('以首入至末出的观测包络为限，首片容许一个刻度的加载延迟，只计有区间活动且终点已覆盖的整片。'
        '最后的部分片和无支持片保留原始计数并屏蔽。低流量不能单独说明缺失，包络内也无法证明没有遗漏。'
        '建议先用 [0,1080) 内完整片对照，另列尾段。12→1 指以连续 12 片重建末片，每段 L 片贡献 max(0,L−11)，不跨场景。')
    add(table(["场景","完整有效区间/min","首30分流入","1080 前流入","前段活跃路","跨界存量","尾部流入","尾部流出","尾部活跃路","尾部首入车","末次新车片首"],
              ((d,", ".join(f"[{a},{b})" for a,b in s["full"]["runs"]),s["initial"]["inflow"],
                s["before"]["inflow"],s["before"]["active_links"],s["cross_1080"],
                s["tail"]["inflow"],s["tail"]["outflow"],s["tail"]["active_links"],s["tail"]["first"],
                s["last_new_vehicle"]) for d,s in stats.items())))
    add(f'从首入到末出的时间轴中有 {sum(sum((b-a)//5 for a,b in s["unsupported"]) for s in stats.values())} 个无区间活动片。'
        f'完整片中仍有 {sum(s["loading"]["no_entries_full"] for s in stats.values())} 个零流入片。'
        '只要仍有跨片占用，就不能将这些片解释为全网空缺。末次退出所在片若不完整，保留其实际事件但不纳入窗口。')
    add(f'完整段共 {all_days["full_windows"]:,} 个候选窗口，建议段共 {all_days["core_windows"]:,} 个。'
        f'建议段有 {sum(s["loading"]["no_entries_core"] for s in stats.values())} 个零流入片。'
        f'全部场景最后一批首次出现的车最迟在第 {max(s["last_new_vehicle"] for s in stats.values())} 分钟开始的片进入。'
        f'1080 分钟以后仍有 {sum(s["tail"]["inflow"] for s in stats.values()):,} 次路段进入，'
        f'其中新车仅 {sum(s["tail"]["first"] for s in stats.values()):,} 辆。'
        '尾段表现为已有车辆陆续离开。建议段末部也包含部分收尾，分析加载期和收尾时应分别看首次和末次事件。'
        '末次离开只表明记录停止，不能排除仿真截断。')
    add("## 需求与天气假设")
    add('按共同有效片和固定路序穷举全部无序对。流入相关取逐片全网总量的 Pearson 系数，总量差取后者减前者。'
        '天气差为两者都有进入事件的同一刻度上 (vis,snow,prec) 原值集合不一致的刻度数。'
        '起始比较取首个共同有效片。完全相同要求所有路段四通道逐格一致，连续窗口必须还在原时间轴上相邻。')
    add(table(["组","对","共同片","天气差/共同时刻","首片流入不同路","相关","流入差","相同片","最长/min","重复窗口","相同区间/min"],
              ((v["hypothesis"],v["day1"]+"/"+v["day2"],v["common"]["bins"],
                f'{v["weather_mismatch"]}/{v["weather_ticks"]}',v["first_different_links"],
                f'{v["corr"]:.6f}' if v["corr"] is not None else "—",v["diff"],v["identical"]["bins"],
                v["identical"]["longest_min"],v["identical"]["windows"],v["identical"]["runs"])
               for v in pairs if v["hypothesis"] or v["identical"]["windows"])))
    add('下表顺序为流入、流出、片首、片末。全格分母为共同有效片数乘路段数，活跃格逐通道仅限至少一方非零。'
        '所有分子、分母、时间段和首个反例见 pairs.json。')
    add(table(["对","全格相同率","活跃格相同率"],
              ((v["day1"]+"/"+v["day2"],*[ " / ".join(pct(v[k][r]) for k in STATES)
                                         for r in ("rate","active_rate")]) for v in pairs if v["hypothesis"])))
    add(f'重点以外 {sum(not v["hypothesis"] and v["identical"]["windows"]>0 for v in pairs)} 对也有完整重复窗口。'
        '高相关不能证明 OD 相同。建议按候选需求组整组留出，并额外排查完全相同片段的泄漏。'
        '不据场景号赋予日期或星期，也不将天气字段赋予未经核实的单位。')
    for v in pairs:
        for u in v["duplicate_detail"]:
            add(f'{v["day1"]}/{v["day2"]} 在 [{u["start"]},{u["end"]}) 分钟逐路四态完全一致。'
                f'四通道沿时间和路段求和为 {u["sums"]}，涉及 {len(u["active_links"])} 条活跃路段'
                f'（前十条 ID 为 {", ".join(u["active_links"][:10])}）。')
    add(f'建议时段全部配对累计 {sum(v["identical_core"]["windows"] for v in pairs)} 个同刻重复窗口。'
        f'全部配对中有 {sum(v["first_in_equal"] for v in pairs)} 对首片逐路流入完全相同。')
    if set(days) == {d for pair in CFG["hypotheses"].values() for d in pair}:
        w1 = {a for a,b in CFG["hypotheses"].values()}
        within = [v for v in pairs if (v["day1"] in w1) == (v["day2"] in w1)]
        across = [v for v in pairs if v not in within]
        add(f'W1 内和 W2 内共 {len(within)} 对，天气在共同有记录时刻出现分歧的有 '
            f'{sum(v["weather_mismatch"]>0 for v in within)} 对。跨组 {len(across)} 对中有 '
            f'{sum(v["weather_mismatch"]>0 for v in across)} 对存在差异。'
            f'01 的起点 (vis,snow,prec) 为 {stats["01"]["weather_start"][0]}，'
            f'06 的起点为 {stats["06"]["weather_start"][0]}，末次进入时为 {stats["06"]["weather_end"][0]}。'
            '数据支持区分两组天气序列，不能仅按列名确定降水类型与演变方向。')
        focus = [v["corr"] for v in pairs if v["hypothesis"] and v["corr"] is not None]
        other = [v["corr"] for v in pairs if not v["hypothesis"] and v["corr"] is not None]
        if focus and other:
            add(f'五个候选对最小相关为 {min(focus):.6f}，其余对最大为 {max(other):.6f}。'
                '逐路流入和活跃格对照可用来区分日内形状相似与逐格重复。')
    add('各区间列给出每场景平均流入及其在该场景建议时段总量中的占比均值。使用区间内全部有效片。')
    add(table(["视图","场景","记录","建议窗口","0–360","360–540","540–660","660–840","840–1080"],
              ((name,len(g["days"]),g["raw"],g["core_windows"],
                *[f'{v["mean"]:,.0f} ({v["mean_share"]:.2%})' for v in g["periods"]]) for name,g in groups.items())))
    if "D" in groups:
        add(f'建议在接入层保留 04、09，工作日候选视图单列 D。单列会少 {groups["D"]["core_windows"]} 个建议窗口，'
            '完整十场景的候选需求组由五组降至四组。这是对照假设，不构成周末判定。')
        if "candidate" in groups:
            a, b = [groups[k]["periods"] for k in ("D","candidate")]
            add(f'D 的 360–540 分钟流入占比相对其余场景相差 {(a[1]["mean_share"]-b[1]["mean_share"])*100:+.2f} 个百分点，'
                f'660–840 分钟相差 {(a[3]["mean_share"]-b[3]["mean_share"])*100:+.2f} 个百分点。'
                '组间差异包括日内分布和规模两个方面。')
    add("## 证据与复现")
    for previous in history:
        old = previous["qc"]
        add(f'先前代次 {previous["generation"]} 为 {old["execution"]}，'
            f'新提取 {sum(v=="new" for v in old["extraction"].values())} 份，'
            f'异常阶段 {", ".join(old["failures"]) or "无"}。')
    if history:
        add("历次清单、官方查询和失败记录见 recovery_history.json。")
    if p.get("science_code"):
        add(f'路网反查、四态对齐和跨场景比较来自 {qc["supplied_by"]}，代码为 {p["science_code"]}。'
            f'本代在 {qc["supplement_finished"]} 完成计数补核并重新验收，沿用已核实的科学结果。')
    add(f'本代复用 {sum(v=="reused" for v in qc["scan_actions"].values())} 份逐场景扫描。'
        f'扫描提交为 {", ".join(sorted(set(qc["versions"].values())))}。')
    add(f'执行分支 `{p["branch"]}`，汇总代码 `{p["code"]}`。逐场景版本见 qc.json，原始回执记录首次提取版本。'
        f'源目录 `{p["source"]}`，解压见 extracted/manifest.json，路网见 network/manifest.json。'
        'CPU2 原件和回执分别位于下列位置。清单覆盖场景表、状态矩阵、有效掩码、日志、图和报告，并引用原位核验的输入。')
    add(f'- `{dest}/manifest.json`\n- `{marker}`\n- [入口与恢复](../../../dataset/SHRP2/README.md) · [实验索引](../../EXPERIMENT_INDEX.md)')
    if qc["failures"]:
        add("待解决项目为 " + "、".join(qc["failures"]) + "，详见 failures.json。")
    return "\n\n".join(blocks)+"\n"
