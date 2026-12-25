"""Frequency results and equal-frequency comparisons. Review the narrative before delivery."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import experiment_archive as ar
from MSTT.flow_stock_protocol import FREQ, OUT, PAIRS, generation, product, read, require, seal, write

LABELS = {"A":"TimeE","B":"双 FFN","C":"双 TSF","D":"D_native","D*":"D*"}
GROUP = dict(network="全网",S="S",Z="Z",top="前 422",rest="其余 984")


def number(x):
    return "—" if pd.isna(x) else f"{x:.7f}"


def table(head,rows):
    return ["", "| "+" | ".join(head.split())+" |","|"+"---|"*len(head.split()),
            *["| "+" | ".join(number(x) if isinstance(x,float) else str(x) for x in r)+" |" for r in rows],""]


def frequency(f, path, summary):
    receipt = product("score",f)
    root = ar.verify(receipt["archive"])
    probe = product("seal_probe",f)["archive"]
    frozen = read(ar.verify(probe)/"freeze.json")
    require(len(set(receipt["cells"]))==100 and read(root/"qc.json")["probe"]==probe,f)
    locks = frozen["locks"]
    def data(name):
        return pd.read_csv(root/(name+".csv"))
    metrics,sd = data("metrics_mean"),data("metrics_std")
    pairs,paired = data("paired"),data("paired_mean")
    days,blocks = data("daily_mean"),data("paired_daily")
    correction,active,grad = data("corrections"),data("reactivation"),data("gradients")
    lines = [f"# {f} 渗透率波动下的流量与存量","",
             "表内为车辆数，D 表示全部道路均由 Active1152 原生预测，D* 在训练四态全零道路采用同角色 TimeE。"
             "主、副轮次从 1 开始。卡时含训练过程中验证和收尾，历史设备可能不同。推理为同一张卡、同批 32 窗的 15 次中位数，含前向和投影。"]
    lines += table("模型 主轮 副轮 选轮分数 副损失 参数 可训 每轮秒 卡时 峰值MiB 推理ms",
                   [[a,v["inflow"]["epoch"]+1,v["by_loss"]["epoch"]+1,v["inflow"]["value"],v["by_loss"]["value"],
                     v["parameters"],v["trainable"],v["seconds"]/100,v["wall"]/3600,v["peak"],v["timing"]["ms"]]
                    for a,v in locks.items()])
    lines += ["D 的主轮分数为 S 上的验证流入 MAE，副轮损失也仅含 S。D* 独立推理顺序执行两模型的前向成本估算为 "
              f"{locks['A']['timing']['ms']+locks['D']['timing']['ms']:.3f} ms，复用 A 时只增加离线拼接。均未计磁盘读写。"]
    freq = summary[f] = dict(recovered=receipt["recovered"],replays=receipt["replays"],locks=locks,
                             results=receipt["archive"],probe=probe,panels={})
    for role,label in (("inflow","主选轮"),("by_loss","损失选轮")):
        for split,title in (("validation","验证"),("test","测试")):
            tag = role+"_"+split
            def choose(df):
                return df[(df.role==role)&(df.split==split)]
            m = choose(metrics)
            main = m[(m.group=="network")&(m.stage=="final")].set_index("arm")
            sigma = choose(sd)
            sigma = sigma[(sigma.group=="network")&(sigma.stage=="final")].set_index("arm")
            lines += [f"## {label} · {title}","",
                      "全网投影后 MAE 按五份采样等权。标准差使用样本分母 4。净变为 N1−N0，共移为两端误差均值的绝对值。"]
            lines += table("方案 I 标准差 O N0 N1 四态 净变 共移",
                [[a,main.loc[a,"mae_I"],sigma.loc[a,"mae_I"],*[main.loc[a,"mae_"+k] for k in ("O","N0","N1","four","net","common")]]
                 for a in LABELS])
            panel = freq["panels"][tag] = dict(mae=main.mae_I.to_dict(),pairs={})
            details = []
            for a,b in PAIRS:
                pair = a+"−"+b
                p = choose(pairs)
                v = p[(p.pair==pair)&(p.stage=="final")&(p.group=="network")].sort_values("seed").mae_I
                p = choose(days)
                d = p[(p.pair==pair)&(p.stage=="final")].sort_values("day")
                p = choose(blocks)
                x = p[(p.pair==pair)&(p.stage=="final")].I
                require(len(v)==5 and len(x)==5*len(d) and abs(v.mean()-x.mean())<1e-9,pair)
                stats = dict(delta=v.mean(),sd=v.std(),wins=int((x<0).sum()),losses=int((x>0).sum()),
                             blocks=len(x),day_wins=int((d.I<0).sum()),days=d.I.tolist(),seeds=v.tolist(),
                             leave_out=d.delete_day.tolist())
                panel["pairs"][pair] = stats
                details.append([pair,v.mean(),v.std()," / ".join(map(number,v))," / ".join(map(number,d.I)),
                                f"{stats['wins']}/{stats['losses']}", f"{stats['day_wins']}/{len(d)}",
                                f"{d.delete_day.min():+.7f} 至 {d.delete_day.max():+.7f}"])
            lines += ["左减右，负值改善。逐日差按当月日期排序。块为日与采样的组合，平局不计胜负。"]
            lines += table("配对 差均值 标准差 采样42至46 逐日 块胜/负 日胜/总日 删一日范围",details)
            lines += ["### 分路段的流入误差与整网贡献","",
                      "S、Z 互补，前 422 与其余 984 互补。两种划分彼此交叉。括号内为组均 MAE 乘该组路数占比。"]
            entries = []
            for g in GROUP:
                subset = m[(m.stage=="final")&(m.group==g)].set_index("arm")
                entries.append([GROUP[g],*[f"{subset.loc[a,'mae_I']:.7f} ({subset.loc[a,'contribution']:.7f})" for a in LABELS]])
            lines += table("组 A B C D D*",entries)
            lines += ["### 四态与守恒","",
                      "按 I、O、N0、N1、四态平均排列。偏差为预测减真值，低估为严格小于真值的比例。"
                      "残差列为均值、绝对均值、各采样最大绝对值的均值和超过 0.0001 辆的比例。"]
            entries = []
            for v in m[m.group=="network"].to_dict("records"):
                entries.append([v["arm"],v["stage"],*[" / ".join(number(v[k+"_"+c]) for c in ("I","O","N0","N1","four"))
                                for k in ("mae","bias","under")],
                                " / ".join(number(v["residual_"+k]) for k in ("mean","abs","max","over"))])
            lines += table("方案 阶段 MAE 偏差 低估 守恒",entries)
            c = choose(correction)
            c = c[c.group=="network"].groupby("arm").mean(numeric_only=True)
            lines += table("方案 平均绝对修正量 投影后减投影前MAE",[[a,*[" / ".join(number(c.loc[a,k+"_"+ch])
                            for ch in ("I","O","N0","N1")) for k in ("abs","cost")]] for a in LABELS])
            r = receipt["recovered"][split]
            lines += ["### 训练全零组的恢复流量","",
                      f"跨采样去重后有 {r['roads']} 条道路恢复流入，共 {r['windows']} 个道路窗口，"
                      f"分布在 {r['slots']} 个时间窗，合计 {r['inflow']:.0f} 辆。下表对每个采样分别求和或平均后再等权。"
                      "零时误报只计正值，正流漏估为正的真值减预测缺口。"]
            t = choose(active)
            t = t[(t.stage=="final")&t.arm.isin(["A","D","D*"])].groupby(["arm","truth"]).mean(numeric_only=True)
            lines += table("方案 真值 预测合计 偏差 MAE 误报总量 漏估总量",
                           [[a,k,v.prediction,v.bias,v.mae,v.false_positive,v.missed] for (a,k),v in t.iterrows()])
    lines += ["## 主轮同窗梯度","",
              "每个窗口分别反传两项任务。下表为窗口中位数以及负值比例。私有模块两项梯度都在表中同一套参数上计算。"
              "原始分支的跨任务梯度为零时余弦未定义。分时段、原始项、投影项和 A 的 S/Z 加权贡献见 gradients.csv。"]
    g = grad[(grad.slot=="all")&(grad.stage=="objective")]
    lines += table("方案 划分 参数 窗数 零范数 F范数 N范数 F/N 点积 余弦 负点积率 R_F R_N 负R_F率 负R_N率",
                   [[v[k] for k in ("arm","split","layer","windows","zero_norm","norm_F","norm_N","ratio","dot",
                    "cos","dot_negative","R_F","R_N","R_F_negative","R_N_negative")] for v in g.to_dict("records")])
    lines += ["## 来源","",f"逐点评分代次为 `{receipt['archive']['path']}`，梯度代次为 `{probe['path']}`。"]
    for a,v in locks.items():
        lines += ["",f"- {a} 使用 `{v['path']}`，主权重 `{v['inflow']['sha']}`，副权重 `{v['by_loss']['sha']}`。"]
    dest = path/f/"FULL_REPORT.md"
    dest.parent.mkdir(parents=True)
    dest.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return metrics,paired,grad


def run(batch,key,req):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = generation(req)
    results = {}
    frames = []
    for f in FREQ:
        frames.append([frame.assign(frequency=f) for frame in frequency(f,path,results)])
    for name,keys,rows in zip(("absolute","delta","gradient"),
                              (["role","split","stage","group","arm"],["role","split","stage","group","pair"],
                               ["arm","split","slot","stage","layer"]),zip(*frames)):
        table_all = pd.concat(rows)
        table_all.to_csv(path/(name+".csv"),index=False)
        table_all.groupby(keys).mean(numeric_only=True).reset_index().to_csv(path/(name+"_four.csv"),index=False)
    for split,n in (("validation",80),("test",100)):
        for a,b in PAIRS:
            pair = a+"−"+b
            require(sum(v["panels"]["inflow_"+split]["pairs"][pair]["blocks"] for v in results.values())==n,pair)
    fig,ax = plt.subplots(figsize=(10,4))
    for j,(a,b) in enumerate(PAIRS):
        name = a+"−"+b
        ax.bar(np.arange(4)+(j-2.5)*.13,[v["panels"]["inflow_test"]["pairs"][name]["delta"]
                                        for v in results.values()],width=.13,label=name)
    ax.set_xticks(range(4),FREQ)
    ax.set_ylabel("Test inflow MAE difference (vehicles)")
    ax.axhline(0,c="black",lw=.7)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(path/"inflow.png",dpi=180)
    plt.close(fig)
    write(path/"summary.json",results)
    items = [*batch["reuse"].values(),*batch["jobs"].values()]
    return dict(archive=seal(path,items,"四频同权汇总 · 240 新、80 复用、80 派生 · 完整性与科学核对通过"),
                replays=sum(len(v["replays"]) for v in results.values()))
