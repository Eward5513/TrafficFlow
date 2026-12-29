"""Chinese delivery narrative. Retain all precision and identities in the external tables."""
from .audit import PANELS
from .protocol import ARMS, BATCH, FREQ, GEN, audit_path
from ..inputs import p


def narrative(stats,qc,states):
    values = {(r["frequency"],r["arm"],r["split"],r["scene"]):r for r in stats}
    def get(f,a,split="test",scene="all"):
        return values[f,a,split,scene]
    def order(f):
        return sorted(ARMS,key=lambda a:get(f,a)["inflow_mae"])
    def relative(r):
        return f"{r['percent']:+.2f}%" if r["percent"] is not None else "零分母"
    def gap(r):
        return f"{r['difference']:+.6f}（{relative(r)}）"
    def rate(r):
        return f"{r['inflow_wape']:.4f}%" if r["inflow_wape"] is not None else "零分母"
    def count(xs):
        return "/".join(str(sum(int(v) for v in group)) for group in
                        ([x>0 for x in xs],[x==0 for x in xs],[x<0 for x in xs]))
    def worst(key):
        return max((r["checks"][key] for r in qc["runs"] if key in r["checks"]),key=lambda x:x["max"])
    lines = ["# SHRP2 Chicago 末片重建，TimeE 六通道与两条流入基线", "",
             "## 测试集全网流入 MAE", "",
             "每五分钟每条有向路段的经过次数，越低越好。表内为五次车辆采样均值 ± 样本标准差。"
             "差值按基线减 TimeE，括号为差值除以该基线均值的百分比，正值表示 TimeE 改善。", "",
             "| 频率 | TimeE-6 | STAEformer I2I | STID I2I | 对 STAEformer | 对 STID | 最低 MAE 与模型 |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for f in PANELS:
        cells = [f"{get(f,a)['inflow_mae']:.6f} ± {get(f,a)['sd']:.6f}" for a in ARMS]
        cells += [gap(get(f,a)) for a in ARMS[1:]]
        best = get(f,order(f)[0])["inflow_mae"]
        winners = "、".join(a for a in ARMS if get(f,a)["inflow_mae"]==best)
        lines.append(f"| {f} | "+" | ".join(cells)+f" | {best:.6f} {winners} |")
    lines += ["", "按 MAE 从低到高，"+"。".join(f"{f} 为 "+"、".join(order(f)) for f in PANELS)+"。",
              "", "## 两组配对与反例", "",
              "下表为相同频率、相同抽样的基线 MAE 减 TimeE MAE。胜、平、负以 TimeE 为准，按未舍入值计。", "",
              "| 频率 | 基线 | 42 | 43 | 44 | 45 | 46 | 胜/平/负 |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS[1:]:
        pooled, freq = [], []
        for f in PANELS:
            r = get(f,a)
            x = [r[f"diff_{s}"] for s in p.SEEDS]
            if f in FREQ:
                pooled.extend(x)
                freq.append(r["difference"])
            lines.append(f"| {f} | {a} | "+" | ".join(f"{v:+.6f}" for v in x)+f" | {count(x)} |")
        lines.append(f"| 合计 | {a} | 四频均值 | {count(freq)} | 20 对 | {count(pooled)} |  |  |")
    for a in ARMS[1:]:
        diffs = [(get(f,a)["difference"],f) for f in FREQ]
        scenes = [(get(f,a,scene=d)["difference"],f,d) for f in FREQ for d in p.SPLITS["test"]]
        draws = [(get(f,a)[f"diff_{s}"],f,s) for f in FREQ for s in p.SEEDS]
        exceptions = "、".join(f"{f}/{s}" for x,f,s in draws if x<=0) or "无"
        lines += ["",f"相对 {a}，频率均差范围从 {min(diffs)[1]} 的 {min(diffs)[0]:+.6f} 到 "
                  f"{max(diffs)[1]} 的 {max(diffs)[0]:+.6f}。最不利场景是 {min(scenes)[1]} "
                  f"{min(scenes)[2]}（{min(scenes)[0]:+.6f}），最不利抽样是 {min(draws)[1]} "
                  f"seed {min(draws)[2]}（{min(draws)[0]:+.6f}）。未改善的频率与采样组合为 {exceptions}。"]
    lines += ["","## 验证到测试及分场景表现","",
              "| 频率 | 模型 | 验证 MAE | 测试 MAE | 测试减验证 | 测试 RMSE | 测试 WAPE | 05 MAE | 10 MAE |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for f in PANELS:
        for a in ARMS:
            r = get(f,a)
            v = get(f,a,"validation")["inflow_mae"]
            lines.append(f"| {f} | {a} | {v:.6f} | {r['inflow_mae']:.6f} | {r['inflow_mae']-v:+.6f} | "
                         f"{r['inflow_rmse']:.6f} | {rate(r)} | {get(f,a,scene='day_05')['inflow_mae']:.6f} | "
                         f"{get(f,a,scene='day_10')['inflow_mae']:.6f} |")
    lines += ["","| 频率 | 场景 | 基线 | 差值及改善 | 胜/平/负 | 未改善采样 |","|---|---|---|---:|---:|---|"]
    for f in PANELS:
        for day in p.SPLITS["test"]:
            for a in ARMS[1:]:
                r = get(f,a,scene=day)
                miss = "、".join(str(s) for s in p.SEEDS if r[f"diff_{s}"]<=0) or "无"
                lines.append(f"| {f} | {day} | {a} | {gap(r)} | {r['wins']}/{r['ties']}/{r['losses']} | {miss} |")
    lines += ["","## TimeE 投影后四态测试 MAE","",
              "| 频率 | 流入 | 流出 | 期初存量 | 期末存量 | 四态均值 |","|---|---:|---:|---:|---:|---:|"]
    for f in PANELS:
        r = get(f,ARMS[0])
        lines.append(f"| {f} | "+" | ".join(f"{r[s+'_mae']:.6f}" for s in p.STATES)+f" | {r['mae']:.6f} |")
    lines += ["","## 实验口径与局限","",
              "原版 chicago_1000_v1/g01，shrp2_interval_v1、shrp2_completed_speed_v1、shrp2_chicago_variable_v1。"
              "保留 AMS 原序 4,805 条有向路段，渗透率 5%–15%。30min、1h、2h、day 每场景分别 34、17、9、1 段，"
              "末段分别 10、40、40、1000 分钟。各场景 200 片，每窗 12 片，重建末片 11–199。"
              "日历未知，day_index 保留 −1，day_type 取 0。TimeE 按历史片使用 TOD 与 JointHour，"
              "基线附逐片 TOD 和常量星期，STID 身份取末片。","",
              "模型、日程、拟合和训练采样种子均为 42。训练 A+C 的 01、03、06、08 共 756 窗，验证 B 的 02、07 与测试 E 的 05、10 各 378 窗。"
              "保留零值、尾批和负预测。验证与测试先按车辆抽样 42–46 各自评分。跨频在相同抽样内等权后计算均值和样本标准差（ddof=1）。"
              "相对改善用汇总后均值计算。WAPE 为绝对误差和除以真值绝对值和的百分比，分母为零单列。","",
              "TimeE-6 接收抽样四态及退出片有效经过的均速、计数，用投影后四态 MAE 加 0.5 倍投影前四态 MAE，"
              "批量 16，100 轮，保留按训练目标选出的副权重。三个残差分支按原整批重算激活，首批核对归一化、Dropout 输出与随机状态。"
              "两条基线只使用单通道观测流入并重建全量流入。"
              "STAEformer 用未掩码 Huber，微批 3 累积到 6，全局注意力只分查询，最多 300 轮，耐心 20。"
              "STID 用未掩码 MAE，批量 64，100 轮。主权重均为五采样验证流入 MAE 均值最小的最早轮，严格回载并复核后开放测试。","",
              "比较限于三种完整方案，输入信号、联合监督、架构和守恒投影同时有差异，无法从中识别单项贡献。"
              "每格只训练一次，五次抽样描述车辆抽样波动。测试仅有两个 E 组场景，与验证组需求不同，跨划分变化受流量水平影响。","",
              "## 权重、核验与归档","",
              "| 频率 | 模型 | 主轮/实际轮 | 峰值 MiB | 原生指标最大差 | 回载最大差 | 运行与训练版本 |",
              "|---|---|---:|---:|---:|---:|---|"]
    for r in qc["runs"]:
        lines.append(f"| {r['frequency']} | {r['arm']} | {r['main']['epoch_no']}/{r['epochs']} | {r['peak_mib']:.1f} | "
                     f"{r['checks']['native']['max']:.3g} | {r['checks']['reload']['max']:.3g} | "
                     f"{r['run']} @ {r['train_code']} |")
    lines += ["","12 项均从头训练，未使用 GPU2 旧批结果。12 次主权重回载，最终验证、测试各 60 组，每组 1,816,290 个流入点，"
              "每个划分 108,977,400 个模型流入点。同频输入流入、目标、时间及路序逐块一致，最大差 0，无非有限、错位、重复或缺失。"
              "真实四态守恒残差为 0。指标以 float64 分块独立复算。",""]
    for k,title in (("native","原生指标差"),("reload","回载差"),("inverse","预测反标准化差"),("conservation","投影守恒绝对残差")):
        m = worst(k)
        lines.append(f"- {title}最大值 {m['max']:.8g}，位置 "+" / ".join(map(str,m["at"])))
    gpu = qc["gpu"]
    lines += ["",f"GPU4 预留至退出的并发峰值为 {gpu['peak']} 张物理卡，共 {gpu['attempts']} 次派发。"
              f"锁争用 {gpu['contention']} 次，等待或锁内变忙记录 {gpu['waits']} 条。",""]
    for k,title in (("sharing","共卡"),("retreats","退让"),("retries","重派")):
        lines.append(f"- {title} {len(gpu[k])} 次，记录为 "+("、".join(gpu[k]) or "无"))
    for s in states.values():
        for a in s["attempts"]:
            if a.get("retreat"):
                lines.append(f"  - {a['token']} 在物理卡 {a['index']} 触发保护，原因 {a['retreat']}。")
    if states[BATCH+"_01"]["attempts"][0].get("retreat")=="insufficient remaining budget":
        lines += ["", "30min TimeE 首次在空卡训练时达到显存保护线，完成首轮前退让。"
                  "暂停新派发后启用可扩展显存段和残差分支重算，未降低安全余量，未调整训练协议。"
                  "其余存活任务保持原身份，按共享锁和进程启动时钟接回。",""]
    lines.append(f"- 中断或故障记录 {len(gpu['failures'])} 次，已验收全部 12 项。")
    for e in gpu["failures"]:
        lines.append(f"  - {e['time']} {e['code']}，{e['error'][:220]}")
    if any(e["code"].startswith("495b1c1ed") and e["error"]=="KeyboardInterrupt()" for e in gpu["failures"]):
        lines += ["", "第二次控制器交接用于读取同形状空卡 STAEformer 的完整训练轮、五采样验证和保存阶段峰值。"
                  "回载在 CPU 读取权重，最终验证和测试沿用每轮验证的无梯度前向。四卡硬上限、显存增长储备及安全余量均保留。"]
    lines += ["", f"批次 {BATCH}，代次 {GEN}。CPU2 联合审计见 {audit_path()}。"
              "draws.csv 存逐场景及逐采样值，paired.csv 存等权结果和差值，pairs.json 存车辆、日程与对齐证据。"
              "runs.csv、timeline.csv 与 execution/ 保留权重、派发、进程、退让、恢复和退出证据。"
              "sources.json、individual.json 关联下列训练与逐项审计，逐点预测和真值在各运行的 predictions/seed_*/。",""]
    for s in states.values():
        lines.append(f"- {s['receipt']['path']}，回执 {s['receipt']['receipt']}")
        lines.append(f"  - {s['audit']['path']}，回执 {s['audit']['receipt']}")
    return "\n".join(lines)+"\n"
