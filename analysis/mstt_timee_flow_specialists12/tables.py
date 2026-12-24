"""Chinese reports generated only from the accepted CPU2 inventory, with reviewed interpretation."""
import argparse
from datetime import datetime
import os
from pathlib import Path

import numpy as np
import experiment_archive as ar
import experiment_index as index
from MSTT.flow_specialists.delivery import receipt, verified
from MSTT.flow_specialists.protocol import (BRANCH, COUNTS_G, DAYS, FREQ, KEYS, MODULE, SEEDS, control, read,
                                           receipt_text, require, sha, update)
from .design import FOUR, PARTS, RULES, TIE
from .score import N, SIDES

ALL = "四频"
HOLDER = "编辑复核区"


def number(x):
    return f"{x:.8f}" if isinstance(x,(float,np.floating)) else str(x)


def vec(x):
    return " / ".join(map(number,x))


def span(v):
    return vec([np.min(v),np.max(v)])


class Report:
    def __init__(self,state,root,seal,checks,title,review_code):
        self.state, self.root, self.title = state, root, title
        self.freq = FREQ if title==ALL else [title]
        self.plan = state["plan"]
        self.freeze = read(seal/"freeze.json")
        self.checks = checks
        self.opening = read(seal/"opening.json")
        self.review_code = review_code
        self.data = {}
        self.lines = []
        for f in self.freq:
            for side in SIDES:
                with np.load(root/"tables"/f/(side+".npz")) as z:
                    self.data[f,side] = {k:z[k] for k in z.files}
        self.design=self.plan["design"][self.freq[-1]]
        self.names=sorted(self.design["methods"])

    def write(self,*lines):
        self.lines.extend(lines)

    def section(self,title):
        self.write("", "## "+title,"")

    def row(self,*values):
        self.write("|"+"|".join(map(number,values))+"|")

    def table(self,labels):
        self.write("")
        self.row(*labels.split())
        self.row(*(["---"]*len(labels.split())))

    def values(self,name,field="metrics",side="test"):
        return np.stack([self.data[f,side][field][:,:,self.data[f,side]["method"].tolist().index(name)]
                         for f in self.freq])

    def errors(self,name,side="test"):
        return self.values(name,side=side)[...,0].sum(3)/N

    def summary(self):
        batch=self.state["batch"]
        links = (" · ".join(f"[{f}]({f}/REPORT.md)" for f in FREQ) if self.title==ALL else "[总报告](../REPORT.md)")
        self.write(f"# TimeE 分流量专家与全参数微调 · {self.title}","",
                   f"宣城 3 秒 · 5%–15% · GPU1 · {batch} · {links}","",HOLDER,"",
                   "单位为辆／路／5 分钟。流入 MAE 越低越好，收益为同口径参照减候选，正数为改善。"
                   "主结论看连续 FIX 和直接系数迁移 transfer。recal 为修正基准上重新标定的敏感性检查。"
                   "↑ 表示参照与候选都施加观测下界，END-K、EQ-K 为端点和等权的同步修正。")
        self.write("", "[主表](#全网直接与修正结果) · [标定](#验证标定和留日稳定性) · "
                   "[条件误差](#责任范围内的条件误差与四状态诊断) · [稳定性](#固定系数下的稳定性与最差块) · "
                   "[诊断](#端点精度和误差抵消) · [训练](#选轮起点和实际更新) · "
                   "[成本](#实测成本) · [归档](#运行复核与归档)")
        self.section("口径和责任范围")
        self.write("E 是同频原始通用模型，S 是已完成的从头高半专家，F 从 E 主最佳全参数微调，L 从头监督低半。"
                   "A 为冻结全路专家，部署仅提取低半纯预测并在低半拟合。Aold 在低半使用旧全路比例。"
                   "AS、AoldS、LS、LF 分别拼合对应两半，其他道路直通 E 或修正基准 BK。"
                   "END 为纯端点，EQ 为半权。四状态共用标量，raw 单独混合。修正和下界只改流入。",
                   "", "每项均用全网 1,406 路连续 12 片部分观测，恢复末片。原生 TimeE 699,464 参数全量可训练。"
                   "训练 4 月 1–21 日去掉 9 日。每轮 5,540 窗，批量 16/32，347 次更新，100 轮。"
                   "AdamW 预热五轮、余弦衰减，峰值从头 0.001、微调 0.0001。"
                   "主副分别按责任路投影后流入 I、四状态 J 的五抽样验证均值取最早最小。J 为 final MAE 加半权 raw MAE。",
                   "", "模型、训练抽样与日程种子分别固定 42。验证 22–25 日、测试 26–30 日，每日目标片 11–287，"
                   "抽样 42–46 共享真值，频率共享日期。每频全网验证 7,789,240、测试 9,736,550 个流入点。"
                   "频率和抽样各自等权，比例按平均 MAE 之比计算。留日只检查后处理，选轮仍看过全部验证日。"
                   "历史已多次使用同一测试期，单模型种子、相同自然日不能视作独立重复。")
        self.write("", "每路只沿责任端点 T 的方向计算 P = E + a(T − E)。"
                   "历史量 H = A_hist + K[X − (1−c)A_hist]，X 为末片观测，A_hist 与冻结模型 A 分开。"
                   "BK = (1−λ)E + λH。迁移值为 BK + (1−λ)a(T − E)，未覆盖路直接保留 BK。"
                   "所有历史量仅用于离线审计。直接与修正的验证解均未使用测试期。")
        if self.title=="30min":
            self.write("","Q0–Q3 为四套独立训练的完整主干，每路只选责任类的一套。LS 与 Q2 按两半标定，LS4 与 Q4 按四类标定。"
                       "方案列的 Q2 指四专家两系数，纯端点表的 Q2 单指 C2 模型。"
                       "B、C 分别复用冻结双支和四支，按责任组重新标定。容量、初始化及选轮也有差异。")

    def main(self):
        self.section("全网直接与修正结果")
        self.write("验证、留日和测试均用未舍入误差和与真实计数。标准差在五份抽样的均值间按样本标准差计算。"
                   "下界列统一取观测流入与预测的较大者，保留原比例。低于观测的平均缺口等于抬高后的 MAE 降幅。")
        self.table("方案 规则 验证 留日 测试 标准差 收益 降幅% 下界MAE 下界收益 低于观测% 缺口 负值% 偏差 守恒绝对均差 下界后守恒")
        for name in self.names:
            val,oof,test=[self.errors(name,side) for side in SIDES]
            avg=self.values(name).sum(3).mean((0,1,2))/N
            for i,label in enumerate(RULES):
                if (i in (0,4)) != (name=="E"):
                    continue
                ref=test[...,0 if i<4 else 4,:].mean((0,1,2))
                score=test[...,i,:].mean((0,1,2))
                gain=ref-score
                v=avg[i,0]
                self.row(name,label,val[...,i,0].mean(),oof[...,i,0].mean(),score[0],
                         test[...,i,0].mean((0,1)).std(ddof=1),gain[0],100*gain[0]/ref[0],score[1],gain[1],
                         v[3]*100,v[4],v[2]*100,v[1],v[5],avg[i,1,5])
        self.section("配对差和各类全网贡献")
        self.write("每类贡献为该类绝对误差和之差除以全网点数。四类按 421、282、281、422 路加权，前两类与后两类各 703 路。")
        self.table("参照减候选 规则 参照 候选 差值 降幅% C0 C1 C2 C3")
        for pair in self.design["pairs"]:
            a,b=pair.split("-")
            for r in (1,2,3,5,6,7,8):
                i=0 if a=="E" and r<4 else 4 if a=="E" else r
                x,y=[self.values(n).mean((0,1,2))[:,j,0,0]/N for n,j in ((a,i),(b,r))]
                self.row(pair,RULES[r],x.sum(),y.sum(),(x-y).sum(),100*(x-y).sum()/x.sum(),*(x-y))
        if self.title=="30min":
            self.section("两个主干与四个主干的同预算比较")
            self.write("低半 L、高半 S 固定为主对照，F 只作独立参考。交互差取四系数替换收益减两系数替换收益。")
            self.table("口径 LS LS4 Q2 Q4 总差 两系数换模型 四系数换模型 LS多两系数 Q多两系数 交互差")
            for i in (1,2,3,5,6,7,8):
                a,b,c,d=[self.errors(n)[...,i,0].mean() for n in FOUR]
                self.row(RULES[i],a,b,c,d,a-d,a-c,b-d,a-b,c-d,(b-d)-(a-c))

    def groups(self):
        self.section("责任范围内的条件误差与四状态诊断")
        self.write("按类内流入点数计算条件 MAE，P 为按该行规则融合的预测。基准为 E 或 BK。"
                   "全网贡献将该类条件差乘实际道路占比，同一列四类可相加。"
                   "留日列逐日套用其余三天标定的权重，验证和测试列套用完整验证解。")
        self.table("方案 规则 组 验证 留日 测试 基准 差值 全网贡献")
        for name in self.names:
            if name == "E":
                continue
            sides = [self.values(name, side=side).mean((0,1,2)) for side in SIDES]
            for g, group in enumerate(self.design["methods"][name]):
                if not group:
                    continue
                for i in (1,2,3,5,6,7,8):
                    val,oof,test = [v[g,i,0,0] for v in sides]
                    ref = sides[-1][g,0 if i<4 else 4,0,0]
                    n = 277*COUNTS_G[g]
                    self.row(name,RULES[i],f"C{g}",val/n,oof/n,test/n,ref/n,(ref-test)/n,(ref-test)/N)
        if self.title=="30min":
            self.write("", "### 各类对专家替换的贡献", "",
                       "条件改善以该类点数作分母，其余贡献以全网点数作分母。逐日列 26–30 日的五抽样均值，删日时比例不变。"
                       "每行只替换对应类别的端点与预定系数。")
            self.table("参照减候选 规则 类 条件改善 全网贡献 各日贡献 删日范围")
            for left,right in (("LS","Q4"),("LS","Q2"),("LS4","Q4"),("C","Q4"),("E","Q4")):
                delta = (self.values(left)-self.values(right))[0,...,0,0].mean(1)/N
                for r in (1,2,3,5,6,7,8):
                    for g,width in enumerate(COUNTS_G):
                        d = delta[:,g,r]
                        self.row(f"{left}-{right}",RULES[r],f"C{g}",d.mean()*1406/width,
                                 d.mean(),vec(d),span((d.sum()-d)/4))
        self.write("", "### 直接混合的四状态", "",
                   "顺序为流入、流出、期初、期末。半网方案的责任范围只含覆盖的 703 路。"
                   "J 为四个 final 通道 MAE 的均值加 raw 均值的一半。修正和下界不在此表中套用。")
        self.table("方案 规则 样本 范围 final四状态MAE raw四状态MAE J 最大守恒残差")
        for name in self.names:
            covered = [g for g,k in enumerate(self.design["methods"][name]) if k]
            regions = {"全网":list(range(4))}
            if len(covered)==2:
                regions["责任"] = covered
            for side,title in (("full","验证"),("test","测试")):
                channels = self.values(name,"channels",side).mean((0,1,2))
                peak = self.values(name,"residuals",side)[...,1].max((0,1,2))
                for label,idx in regions.items():
                    n = 277*sum(COUNTS_G[g] for g in idx)
                    for r in ((0,) if name=="E" else (1,2,3)):
                        final,raw = channels[idx,r].sum(0)/n
                        self.row(name,RULES[r],title,label,vec(final),vec(raw),
                                 final.mean()+.5*raw.mean(),f"{peak[idx,r].max():.3e}")

    def paired(self):
        self.section("验证与测试的同点差值")
        self.write("本表按全网口径列出参照减候选。下界两端都与 X 取最大值。"
                   "对同一半网的替换，条件差为全网绝对差的两倍。")
        self.table("参照减候选 规则 验证 留日 测试 测试下界")
        for pair in self.design["pairs"]:
            left,right = pair.split("-")
            delta = [(self.errors(left,side)-self.errors(right,side)).mean((0,1,2)) for side in SIDES]
            for r in (1,2,3,5,6,7,8):
                self.row(pair,RULES[r],*(d[r,0] for d in delta),delta[-1][r,1])
        if self.title == ALL:
            self.write("", "### 对齐自然日与抽样后的四频均值", "",
                       "每行先等权平均相同测试日和抽样的四个频率，四个频率使用各自固定比例。")
            for r in (3,7):
                self.table("规则 日 抽样 "+" ".join(self.names))
                means = np.stack([self.errors(n)[...,r,0].mean(0) for n in self.names],-1)
                for d in range(5):
                    for j,seed in enumerate(SEEDS):
                        self.row(RULES[r],26+d,seed,*means[d,j])

    def fits(self):
        self.section("验证标定和留日稳定性")
        self.write("每折留出同一天全部五份抽样。按 22、23、24、25 日顺序列专家权重。完整解为方向绝对值加权的较低中位数，"
                   "裁至 0–1。零方向仍计入分母。I 为直接目标，K 为修正后目标。Aold 只引用原全路解。")
        for f in self.freq:
            c,k,lam=self.freeze["kalman"][f]
            self.write("",f"### {f}","","c、K、λ 分别为 "+vec((c,k,lam))+"。迁移和重校的有效权重按 E、专家、历史排列。")
            self.table("范围 目标 点数 E 专家 非零方向 并列 完整MAE 留日MAE 四折专家权重 修正有效权重")
            for name in sorted(self.freeze["fits"][f]["I"]):
                for t in ("I","K"):
                    series=self.freeze["fits"][f][t][name]
                    row=series["full"]
                    a=row["t"]
                    rest=[series[d] for d in DAYS["validation"]]
                    self.row(name,t,row["n"],1-a,a,row["used"],row["ties"],row["mae"],
                             np.mean([v["held"] for v in rest]),vec(v["t"] for v in rest),
                             vec(((1-lam)*(1-a),(1-lam)*a,lam)))

            self.table("范围 目标 零方向 总质量 最优区间 左右斜率 基准 端点 等权 四折留出MAE")
            for name in sorted(self.freeze["fits"][f]["I"]):
                for t in ("I","K"):
                    series = self.freeze["fits"][f][t][name]
                    row = series["full"]
                    self.row(name,t,row["zero"],row["mass"],vec(row["interval"]),
                             vec([row["lower_slope"],row["upper_slope"]]),row["left"],row["right"],
                             row["equal"],vec(series[d]["held"] for d in DAYS["validation"]))
        self.write("", "每个日期的留出块都包含 42–46 五份抽样。总质量为非零方向的绝对值之和。"
                   "最优区间已限制在 0–1，方向全零时取 0。上下界端点只要求相应单侧斜率。"
                   "逐折日期、计数、损失曲线、分位点和未舍入值保留在封存目录的 coefficients 内。")

    def stability(self):
        self.section("固定系数下的稳定性与最差块")
        self.write("胜平负按参照减候选，平局阈值 1e−10。依次列自然日 26–30 和抽样 42–46。删日、删频不重估。"
                   "合并块先对同日、同抽样的频率等权平均。")
        self.table("比较 规则 胜/平/负 最差频率/日/抽样 最差差值 合并块胜/平/负 日均差 抽样均差 删日范围 删频范围")
        def signs(z):
            return "/".join(str(int(x.sum())) for x in (z>TIE,abs(z)<=TIE,z< -TIE))
        for pair in self.design["pairs"]:
            left,right=pair.split("-")
            a,b=self.errors(left),self.errors(right)
            for i in (1,2,3,5,6,7,8):
                for floor in (0,1):
                    z=a[...,i,floor]-b[...,i,floor]
                    di,si=z.mean((0,2)),z.mean((0,1))
                    fi=z.mean((1,2))
                    k,d,s=np.unravel_index(z.argmin(),z.shape)
                    self.row(pair,RULES[i]+("↑" if floor else ""),signs(z),f"{self.freq[k]}/{26+d}/{42+s}",
                             z.min(),signs(z.mean(0)),vec(di),vec(si),span((di.sum()-di)/4),
                             span((fi.sum()-fi)/3) if len(fi)>1 else "—")
        self.section("逐块测试流入 MAE")
        for r in (3,7):
            self.write("",f"### {RULES[r]}","")
            self.table("频率 日 抽样 "+" ".join(self.names))
            a=np.stack([self.errors(n)[...,r,0] for n in self.names],-1)
            for i,f in enumerate(self.freq):
                for d in range(5):
                    for j in range(5):
                        self.row(f,26+d,j+42,*a[i,d,j])

    def diagnostic(self):
        self.section("端点精度和误差抵消")
        self.write("按各类实际点数折合全网。精度项为专家权重乘两端 MAE 差，抵消项为两端加权 MAE 减融合 MAE。"
                   "相关、夹真和同向比例按类内计算，零方差记无定义。")
        self.table("方案 规则 类 精度贡献 抵消贡献 残差相关 严格夹真% 同低% 同高% 端点间距 受益% 受益贡献 损害贡献")
        for name in self.names:
            geo=self.values(name,"geometry").mean((0,1,2))
            for g,group in enumerate(self.design["methods"][name]):
                if not group:
                    continue
                for row,r in zip(geo[g],(3,7,8)):
                    n=row[0]
                    den=np.sqrt(max(0,row[3]-row[1]**2/n)*max(0,row[4]-row[2]**2/n))
                    corr=(row[5]-row[1]*row[2]/n)/den if den>0 else "无定义"
                    self.row(name,RULES[r],g,row[13]/N,row[14]/N,corr,100*row[9]/n,100*row[7]/n,100*row[8]/n,
                             row[6]/n,100*row[15]/n,row[16]/N,row[18]/N)
        self.write("", "对每个系数共享范围合并其实际覆盖点，得到以下对全网的贡献。"
                   "各列先在频率内按验证权重计算，再对所列频率等权平均。")
        self.table("方案 规则 共享范围 覆盖路数 精度贡献 抵消贡献 总收益")
        for name in self.names:
            geo = self.values(name,"geometry").mean((0,1,2))
            groups = self.design["methods"][name]
            for group in sorted(set(groups)-{None}):
                idx = [g for g,k in enumerate(groups) if k==group]
                for row,r in zip(geo[idx].sum(0),(3,7,8)):
                    self.row(name,RULES[r],group,sum(COUNTS_G[g] for g in idx),
                             row[13]/N,row[14]/N,(row[13]+row[14])/N)
        self.section("修正后增量")
        self.write("q 为直接融合步长乘 1−λ。抵消和补回按原修正对 E 获益或受损、随后迁移发生反向变化计，列点数和全网贡献。")
        self.table("方案 E至FIX E至BK BK至迁移 E至迁移 E加q收益 步长效应 基准效应 抵消点数 损失 补回点数 改善")
        for name in self.names:
            n,e,p,b,t,q,er,loss,rec,gain=self.values(name,"cross").sum((0,1,2,3))
            self.row(name,(e-p)/n,(e-b)/n,(b-t)/n,(e-t)/n,(e-q)/n,(p-q)/n,((b-t)-(e-q))/n,
                     int(er),loss/n,int(rec),gain/n)
        self.section("零流量、漏观与高流量切片")
        self.write("Y0 为真零，miss 为真值正且观测为零。按测试真值分组只作解释。虚报看 Y0 高估，漏观低估看 miss。")
        self.table("方案 规则 条件 点数 MAE 偏差 高估率% 低估率% 全网贡献 下界后贡献")
        counts=self.values("E","counts").sum((0,1,2))
        for name in self.names:
            v=self.values(name,"parts").sum((0,1,2))
            for i in (3,7):
                for j,n in enumerate(counts):
                    a=v[i,j]
                    b=v[0 if i==3 else 4,j]
                    if n:
                        self.row(name,RULES[i],PARTS[j],int(n),a[0]/n,a[1]/n,100*a[2]/n,100*a[3]/n,
                                 (b[0]-a[0])/counts.sum(),(b[4]-a[4])/counts.sum())
        if self.title=="1h":
            self.write("","### 4 月 28、29 日高半贡献")
            self.table("日期 方案 规则 C2低观测 C2高观测 C3低观测 C3高观测")
            for name in ("S","F","LS","LF"):
                v=self.values(name,"parts")[0].mean(1)
                for day in (28,29):
                    for r,b in ((3,0),(7,4)):
                        self.row(day,name,RULES[r],*((v[day-26,b,6:,0]-v[day-26,r,6:,0])/N))
        self.section("道路、小时与尾部风险")
        self.table("频率 方案 规则 改善道路数 损害道路数 改善小时数 最差小时 最差小时贡献 P90 P99")
        for f in self.freq:
            data=self.data[f,"test"]
            for m,name in enumerate(data["method"]):
                for p,idx in enumerate((0,3,4,7)):
                    if (name=="E")!=(p in (0,2)):
                        continue
                    roads=data["roads"][:,:,m].mean((0,1))
                    hours=data["hours"][:,:,m].sum(2).mean((0,1))
                    delta=roads[p-p%2]-roads[p]
                    diff=(hours[p-p%2]-hours[p])/N
                    self.row(f,name,RULES[idx],int((delta>TIE).sum()),int((delta< -TIE).sum()),
                             int((diff>TIE).sum()),int(diff.argmin()),diff.min(),*data["tails"][m,p,0])

    def evidence(self):
        self.section("纯端点与四状态")
        self.write("四通道顺序为流入、流出、期初、期末，物理单位为辆。全路前向的责任外结果只作诊断。")
        self.table("频率 切分 模型 范围 final四状态MAE raw四状态MAE J")
        for f in self.freq:
            for side in ("full","test"):
                data=self.data[f,side]
                for m,label in enumerate(data["pure"]):
                    classes=([0,1] if label in ("A","L") else [2,3] if label in ("F","S") else
                             [int(label[1])] if label.startswith("Q") else [])
                    masks={"全网":list(range(4)),**{f"C{g}":[g] for g in range(4)}}
                    if classes:
                        masks.update(责任=classes,其他=[i for i in range(4) if i not in classes])
                    for part,indices in masks.items():
                        block=data["pure_errors"][:,m].mean(0)[indices].sum(0)/(277*sum(COUNTS_G[i] for i in indices))
                        self.row(f,side,label,part,vec(block[0]),vec(block[1]),block[0].mean()+.5*block[1].mean())
        self.section("选轮、起点和实际更新")
        self.write("主副轮从 1 起计。FT 第 0 轮仅核验复制，不参加选轮。I 与 J 在各自固定责任组计算。"
                   "S 与 F 同时改变了预训练经历和学习率。A 原来按全网训练和选轮，低半只统一了比例求解。")
        self.table("任务 道路 主轮 副轮 起点I 起点J 首胜起点轮 主轮I 末轮I 主测I 副测I 主测J 副测J 末轮首步位移 训练卡时")
        cpu=ar.cpu_root()
        training=[]
        for key in KEYS:
            job=self.state["jobs"][key]
            if job["freq"] not in self.freq:
                continue
            run=cpu/job["result_rel"]
            meta=read(run/"run_metadata.json")
            sel=meta["selection"]["epochs"]
            hist=read(run/"training_history.json")
            zero=read(run/"epoch_zero.json") if not job["from_scratch"] else {}
            first=next((row["epoch"]+1 for row in hist if zero and row["selection_value"]<zero["I"]),"—")
            probe=read(run/"monitoring/flow12/epoch_100.json")
            stats=read(cpu/job["audit_rel"]/"test.json")["stats"]
            drift=np.sqrt(sum(r["displacement"]**2 for r in probe["parameters"].values()))
            self.row(key,job["roads"],sel["I"]+1,sel["J"]+1,zero.get("I","—"),zero.get("J","—"),first,
                     hist[sel["I"]]["selection_value"],hist[-1]["selection_value"],stats["I"]["mean"][0],
                     stats["J"]["mean"][0],stats["I"]["mean"][1],stats["J"]["mean"][1],
                     drift,meta["train_wall_time_sec"]/3600)
            training.append((key,run))
        self.write("", "以下各模块列首步裁剪前梯度与实际更新，以及第 100 轮首步之后相对初值的位移，均用 L2 范数。"
                   "FT 的位移相对同频 E。嵌入的责任内外梯度是参数梯度，包含上下文路径，位移不作为梯度证据。")
        self.table("任务 模块 参数 可训练 优化器覆盖 首步梯度 首步更新 末轮位移 责任内梯度 责任外梯度")
        for key,run in training:
            init = read(run/"initialization.json")["parameters"]
            params = read(run/"monitoring/flow12/epoch_001.json")["parameters"]
            last = read(run/"monitoring/flow12/epoch_100.json")["parameters"]
            for group in sorted({v["group"] for v in params.values()}):
                names = [k for k,v in params.items() if v["group"]==group]
                sizes = [init[k] for k in names]
                def magnitude(source, field):
                    return np.sqrt(sum(source[k][field]**2 for k in names)) if field in source[names[0]] else "—"
                self.row(key,group,sum(v["count"] for v in sizes),sum(v["count"] for v in sizes if v["trainable"]),
                         sum(v["count"] for v in sizes if v["optimizer"] is not None),
                         magnitude(params,"gradient"),magnitude(params,"update"),magnitude(last,"displacement"),
                         magnitude(params,"inside"),magnitude(params,"outside"))
        self.write("", "探针均在指定轮的首个有效更新记录。下表按 final、raw 列出责任内非零数和责任外最大绝对值。"
                   "损失差为独立物理量复算和训练实现间 final、raw、J 三项最大差。")
        self.table("任务 轮次 四状态分母 责任内非零 责任外最大 损失差")
        for key,run in training:
            for epoch in (1,5,20,50,100):
                probe = read(run/f"monitoring/flow12/epoch_{epoch:03}.json")
                out = [probe["outputs"][k] for k in ("final_pred","raw_pred")]
                self.row(key,epoch,probe["n"],vec(r["inside_nonzero"] for r in out),
                         vec(r["outside_max"] for r in out),f"{max(probe['delta']):.3e}")
        self.write("", "按同一轮次和抽样对照真实回放，取各类核验项中最大绝对差。括号内给出对应抽样与核验项，"
                   "分片内位置与具体容差见各代次 validation.json 或 test.json 的 rows[].qc。")
        self.table("任务 切分 预测与权重差 指标与选模差 投影守恒残差")
        for key,run in training:
            job = self.state["jobs"][key]
            for split,field in (("validation","validation_rel"),("test","audit_rel")):
                proof = read(cpu/job[field]/(split+".json"))
                def worst(suffix):
                    values = [(v["max"],row["seed"],k) for row in proof["rows"] for k,v in row["qc"].items()
                              if isinstance(v,dict) and "max" in v and k.endswith(suffix)]
                    if not values:
                        return "—"
                    x,seed,kind = max(values)
                    return f"{x:.3e} ({seed} {kind})"
                self.row(key,split,worst(("_pair","_weights")),worst(("_metrics","_selection")),worst("_conservation"))
        self.section("实测成本")
        cost=read(cpu/self.state["timing_rel"]/"cost.json")
        self.write(f"同卡 {cost['device']}（{cost['uuid']}），各频验证抽样 42 首批 32 窗，FP32、eval、无梯度，"
                   "预热 5 次，同步 20 次。计入投影与固定融合，排除 I/O 与历史先验。冻结支共享一次时空前向。"
                   "峰值含设备上常驻张量，另列本次增量。训练卡时按各轮含验证时间累加。")
        self.table("频率 方案 参数 完整前向 私有分支 中位ms P95ms 窗/秒 峰值MiB 增量MiB")
        for f in self.freq:
            for n,v in cost["values"][f].items():
                self.row(f,n,v["parameters"],v["full"],v["private"],v["median"],v["p95"],
                         v["windows_per_second"],v["peak"]/2**20,v["incremental"]/2**20)
        self.write("","历史 E、S 取训练记录卡时，冻结支只计原专家阶段。历史成本不计入本批新增训练费用。")
        self.table("频率 历史模型 卡时 主轮 主检查点摘要")
        for f in self.freq:
            ref=self.state["inputs"][f]
            self.row(f,"E",read(Path(ref["file"]).parent/"run_metadata.json")["train_wall_time_sec"]/3600,
                     ref["epoch_zero_based"]+1,ref["checkpoint"][:16])
            for arm,v in ref["legacy"].items():
                base=cpu/v["job"]["result_rel"]
                seconds=(read(base/"run_metadata.json")["train_wall_time_sec"] if arm=="S" else
                         sum(r["seconds"] for r in read(base/"expert/training_history.json")))
                self.row(f,arm,seconds/3600,v["epoch"],v["sha256"][:16])

    def provenance(self):
        s=self.state
        self.section("运行、复核与归档")
        event=s["first_exit"]
        self.write(f"GPU1，分支 {BRANCH}，初始实现 {s['revision']}，收尾 {s['code']}。UTC 启动 {s['started']}，"
                   f"调度验收 {s['heartbeat']}。启动阶段预留和实占峰值 {s['initial_peak']}、{s['initial_observed']}。"
                   f"首个有效退出为 {event['token']}，第 {event['cycle']} 轮释放并重扫。全程峰值 {s['reservations_peak']}、"
                   f"{s['observed_peak']}。锁竞争次数 {s['contention']}。","",
                   "历史 S 批次 "+self.plan["sources"]["S"]+"，冻结 A/B/C 批次 "+self.plan["sources"]["frozen"]+
                   "。只读复用原件，冻结专家读取 assigned_replay 的 F 字段并与主检查点 pair 核对。"
                   "历史先验与修正参数的来源、完整权重及引用映射见封存代次 freeze.json。","",
                   f"独立复核 {self.checks['fits']} 个解，四频共 100 块，30min 专项为其中 25 块。"
                   "CPU2 逐点复算按日期与抽样显式配对。")
        for w in s["workers"].values():
            if w["status"]!="done":
                self.write("",f"- {w['token']}，{w['status']}，退出 {w.get('exit')}，日志随复核代次保留。")
        for fix in s["fixes"]:
            self.write("",f"- 兼容修复 {fix['before']} → {fix['after']}，UTC {fix['time']}。")
        self.write("", "模型与验证系数在同一份 freeze.json 封存，回读后再签发 opening.json。"
                   f"封存 UTC {self.freeze['utc']}，开放 UTC {self.opening['utc']}。"
                   f"SHA-256 为 `{self.opening['sha256']}`。CPU2 复核实现 {self.review_code}，制表实现 {index.head()}。")
        self.table("频率 验证块 留日块 测试块 复算解数 类贡献最大差")
        for f in self.freq:
            checked = self.checks["frequencies"][f]
            sizes = [sum(k.startswith(side+"/") for k in checked["paired"]) for side in SIDES]
            self.row(f,*sizes,sum(len(v) for v in checked["medians"].values()),f"{checked['max_delta']:.3e}")
        if self.title == ALL:
            start = datetime.fromisoformat(s["started"])
            elapsed = (datetime.fromisoformat(s["heartbeat"])-start).total_seconds()/3600
            fits = [w for w in s["workers"].values() if w["action"]=="fit" and w["status"]=="done"]
            duration = (datetime.fromisoformat(max(w["ended"] for w in fits))-
                        datetime.fromisoformat(min(w["started"] for w in fits))).total_seconds()/3600
            self.write("", f"首项训练派发至末项验证回放释放为 {duration:.4f} 小时，含排队和回放。"
                       f"批次启动至调度验收为 {elapsed:.4f} 小时，包含终评、发布与评分，另计后续独立复核和报告。"
                       "逐项训练卡时只累加各轮训练与当轮验证。下表为已验收的 GPU 进程。"
                       "每行按完整物理 UUID 在共享 gpu_uuid_locks 下定位同名 .lock，时间为 UTC。")
            self.table("任务 派发轮 PID 启动刻度 GPU设备 实际用卡 释放 退出")
            for token,w in sorted(s["workers"].items(),key=lambda kv:kv[1]["started"]):
                if w["gpu_uuid"] and w["status"]=="done":
                    self.row(token,w["cycle"],w["pid"],w["ticks"],w["gpu_uuid"],
                             w["device"]["time"],w["ended"],w["exit"])
            self.write("", "批次状态、进程及等待事件位于复核代次 state.json。"
                       "启动命令为 `python -B -u -m MSTT.run_timee_flow_specialists12 start`。"
                       "状态与接管见[运行说明](../../README.md)。")
        self.table("内容 件数 字节 CPU2相对路径 回执摘要")
        for key in members(self.freq):
            v=receipt(key)
            self.row(key,v["files"],v["bytes"],v["path"],v["sha256"])
        self.write("","完整回执路径和各项执行记录见[实验索引]("+("../"* (3 if self.title==ALL else 4))+"EXPERIMENT_INDEX.md)。")

    def render(self):
        for fn in (self.summary,self.main,self.fits,self.paired,self.groups,self.stability,
                   self.diagnostic,self.evidence,self.provenance):
            fn()
        return ("\n".join(self.lines)+"\n").encode()


def members(freqs):
    return [f"{k}_{stage}" for k in KEYS if k.rsplit("-",1)[1] in freqs
            for stage in ("training","validation","replay")]+["seal","timing","joint","acceptance"]


def deliver(state, reports, review_code):
    from experiment_delivery import training_event
    batch = state["batch"]
    prefix = Path("analysis")/MODULE/"report"/batch
    for key, job in state["jobs"].items():
        f = job["freq"]
        payload = {str(prefix/f/"REPORT.md"): reports[f]}
        run = ar.cpu_root()/job["result_rel"]
        sel = read(run/"selection.json")
        detail = (f"责任组主副轮 {sel['epochs']['I']+1}/{sel['epochs']['J']+1}，训练 {sel['code']}，"
                  f"测试 {read(run/'run_metadata.json')['test_code']}，复核 {review_code}，报告 {index.head()}")
        update(state, key, detail, stage="validation", receipt=receipt(key+"_validation"), reports=payload)
        update(state, key, detail, receipt=receipt(key+"_replay"), reports=payload)
        item = training_event(job["result_rel"], batch)
        with ar.locked(index.control()/(item["key"]+".lock")):
            item = training_event(job["result_rel"], batch)
            require(item["archive"] == receipt(key+"_training"), key)
            item["scope"] = (f"GPU1 {key}，C{job['groups']}，从头={job['from_scratch']}，"
                             f"掩码 {state['inputs'][f]['masks'][job['arm']]['mask']}。正式发布通过。{detail}。训练抽样及日程 42，对照 E {state['inputs'][f]['run']}。"
                             f"回放 {job['audit_rel']}"+receipt_text(item["archive"]))
            item["linked_audit_status"] = "独立回放与联合审计已验收"
            index.update(item, reports=payload, commit=False)
    general = {str(prefix/"REPORT.md"): reports["all"]}
    for stage, name in (("seal","seal"), ("timing","timing"), (None,"joint"), ("review","acceptance")):
        update(state, "joint", f"十二项训练、五抽样与历史修正已验收，独立复核 {review_code}，报告 {index.head()}",
               stage=stage, receipt=receipt(name), reports=general)


def confirm():
    """Bind the manually created Markdown commit only after repository acceptance."""
    from experiment_delivery import accepted

    state = read(control()/"state.json")
    batch = state["batch"]
    require(index.ref() == BRANCH and state["stage"] == "verified", batch)
    prefix = Path("analysis")/MODULE/"report"/batch
    paths = {index.INDEX, str(prefix/"REPORT.md"), *[str(prefix/f/"REPORT.md") for f in FREQ]}
    commit = index.head()
    files = index.git("diff-tree", "--no-commit-id", "-r", "--name-only", "-z", commit).decode().split("\0")[:-1]
    require(set(files) == paths and all(index.blob_at(commit, p) == (ar.dr.code_root()/p).read_bytes()
                                        for p in paths), "expected only this batch's Markdown commit")
    receipts = control()/"receipts"
    saved = {}
    for name in members(FREQ):
        receipt = read(receipts/(name+".json"))
        kind = "training" if name.endswith("_training") else "audit"
        item = index.event(kind, receipt["path"], batch)
        with ar.locked(index.control()/(item["key"]+".lock")):
            item = index.event(kind, receipt["path"], batch)
            require(index.head() == commit and item["archive"] == receipt and
                    item["commit"] in ("not requested", "pending", commit), name)
            item["commit"] = commit
            require(accepted(item, committed=True), name)
            index.save(item)
            saved[name] = item["key"]
            print(name, "verified", flush=True)
    ar.record(control()/"delivery.json", dict(batch=batch, commit=commit, rows=saved, verified=index.timestamp()))



def main():
    from .release import review, inventory
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("review", "draft", "deliver", "confirm"))
    action = parser.parse_args().action
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    if action == "confirm":
        return confirm()
    if action == "review":
        return review()
    state, root, sealed = inventory()
    folder = control()/"narratives"
    rec = receipt("acceptance")
    accepted = verified("acceptance", Path(state["joint_rel"]).with_name(state["generation"]+"_review"))
    checks = read(accepted/"checks.json")
    require(read(accepted/"manifest.json")["source"] == receipt("joint") and checks["passed"]
            and checks["fits"] == 360 and checks["special_blocks"] == 25 and checks["test_blocks"] == 100 and rec["files"] > 0, "acceptance")
    outputs = {}
    for title in (ALL, *FREQ):
        r = Report(state, root, sealed, checks, title, read(accepted/"manifest.json")["code"])
        key = "all" if title == ALL else title
        placeholder = HOLDER
        full = r.render()
        draft = folder/"draft"/(key+".md")
        text = index.report_bytes(full)
        require(text.count(placeholder) == 1, draft)
        if action == "draft":
            ar.atomic(draft, full)
            print(draft, len(full))
        else:
            require(draft.read_bytes() == full, draft)
            essay = (folder/"reviewed"/(key+".md")).read_text(encoding="utf-8").strip()
            require(essay and placeholder not in essay, key)
            data = text.replace(placeholder, essay).encode()
            index.report_bytes(data)
            outputs[key] = data
    if action == "deliver":
        deliver(state, outputs, read(accepted/"manifest.json")["code"])


if __name__ == "__main__":
    main()
