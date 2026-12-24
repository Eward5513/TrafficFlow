"""Read only verified generations. Draft outside Git and require a reviewed lead for each report."""
from pathlib import Path
import re

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from .protocol import (ALPHA, BETA, CELLS, DAYS, FIX, FOLDS, FREQ, METHODS, MODULE, N, ORIGINAL,
                       PAIRS, SEEDS, SPLITS, TIE, TRANSFER, gate, read, require, sha, win)

M = METHODS.index
C = CELLS.index
G = PAIRS.index
HOLDER = "<!-- reviewed-lead -->"
LABEL = ["完整验证","留日折外","测试"]
PAPER = "辆／路／5 分钟"


def fmt(v):
    if v is None:
        return "不适用"
    if isinstance(v,(float,np.floating)):
        return f"{v:.9f}"
    return str(v)


def vec(a):
    return " / ".join(map(fmt,a))


def span(a):
    return vec([min(a),max(a)])


def omit(a):
    return span(a)+(" 跨零" if min(a)<-TIE and max(a)>TIE else " 未跨零")


def ratio(x,y):
    return f"{x/y*100:.8f}%" if y>TIE else "不适用"


def means(a):
    return a.mean(axis=(0,1,2))


def location(i,freqs):
    f,d,s = i
    return f"{freqs[f]}·{26+d}日·{42+s}"


def extreme(a, high=False):
    return np.unravel_index((np.argmax if high else np.argmin)(a),a.shape)


def load(path):
    with np.load(path) as z:
        return {k:z[k] for k in z.files}


class Report:
    def __init__(self,batch,title):
        self.b = batch
        self.all = title=="all"
        self.title = "四频" if self.all else title
        self.freqs = FREQ if self.all else (title,)
        self.prefix = "../" if not self.all else ""
        self.seal = batch.folder("seal")
        self.score = batch.folder("score")
        self.frozen = gate(self.seal)
        self.fits = self.frozen["fits"]
        self.lines = []
        self.data,self.paired = {},{}
        for side in SPLITS:
            root = self.score if side=="test" else self.seal
            rows = [load(root/f/(side+".npz")) for f in self.freqs]
            self.data[side] = {k:np.stack([v[k] for v in rows]) for k in rows[0]}
            self.paired[side] = load((root if self.all else root/title)/(side+"_pairs.npz"))
        self.t = self.data["test"]
        self.mae = self.t["mae"]
        self.avg = means(self.mae)
        self.stat = self.t["sums"].sum((0,1,2))
        self.gains = self.t["gains"].sum((0,1,2))
        self.n = self.mae.shape[0]*25*N
        self.tail = load((self.score if self.all else self.score/title)/"tails.npz")["quantiles"]
        require(self.stat[0,0,0,0]==self.n and
                np.max(abs(self.stat[:,:,0,1]/self.n-self.avg))<=TIE,"main table")

    def write(self,*lines):
        self.lines.extend(lines)

    def section(self,title):
        self.write("","## "+title,"")

    def row(self,*items):
        self.write("|"+"|".join(map(fmt,items))+"|")

    def table(self,labels):
        self.write("")
        self.row(*labels.split())
        self.row(*(["---"]*len(labels.split())))

    def detail(self,title):
        self.write("","<details>","<summary>"+title+"</summary>","")

    def end(self):
        self.write("","</details>","")

    def initial(self):
        links = " · ".join(f"[{f}]({f}/REPORT.md)" for f in FREQ) if self.all else "[四频总报告](../REPORT.md)"
        self.write("# 低流量收缩能否替代冻结 A · "+self.title,"",links+" · CPU2 · "+self.b.batch,
                   "",f"测试流入 MAE，单位为{PAPER}。越低越好。收益为参照减候选，正值表示改善。","",HOLDER)
        for j,title in enumerate(("连续流入的替代结果","双方加观测下界后的替代结果")):
            self.write("",f"### {title}")
            self.table("频率 N_K A2_K B3_K R2_K G_A G_R A2−R2 保留率 B3−R2 β0 β1")
            rows = [(f,means(self.mae[i:i+1])[...,j]) for i,f in enumerate(self.freqs)]
            if self.all:
                rows.append(("四频等权",self.avg[:,j]))
            for f,v in rows:
                n,a,b,r = v[[7,8,9,12]]
                self.row(f,n,a,b,r,n-a,n-r,a-r,ratio(n-r,n-a),b-r,
                         *([self.fits[f][g]["full"]["t"] for g in BETA] if f in FREQ else ["—","—"]))
        self.write("","G_A 和 G_R 分别以 N_K 为参照，保留率为 G_R / G_A。四频先等权平均 MAE 再作差和相除。"
                   "分母不大于 1e−10 时只看绝对差。B3 和 R2 各有两个低半标量，前者在直接阶段标定，后者在卡尔曼后标定。"
                   "两套流程的差异不能全归给分支容量。")
        self.section("同点比较的范围和成本")
        self.write("宣城 3 秒仿真，5%–15% 波动渗透。频率指渗透率变化周期。AllSpC2All 读连续 12 片，恢复末片全量流入。"
                   "训练为 2023 年 4 月 1–21 日去掉 9 日，验证 22–25 日，测试 26–30 日。"
                   "每块 277 片（11–287）× 1,406 路，每频验证 7,789,240 点、测试 9,736,550 点。"
                   "抽样 42–46 等权。道路按训练期均值和原路序划为 D1–3、D4–5、D6–7、D8–10，对应 C0–C3 各 421、282、281、422 路。",
                   "","E 为同频通用模型。A 是冻结共享前部、全路监督的单支专家，只用低半输出。S 从头训练，只监督高半。"
                   "P = E + α(T − E)，低半 T=A，高半 T=S。主头 I 的 final 和 raw 分别按相同 α 混合四状态。"
                   "H = A_hist + K[X − (1−c)A_hist]，BK = (1−λ)E + λH，PK = BK + (1−λ)α(T−E)。"
                   "X 是末片物理观测，A_hist 是历史先验。K 后缀表示修正流入，R2K 还包含收缩。")
        self.table("路径 低半 高半 所需组件 每频拟合数")
        for m,low,high,n in [("N","E，修正后 BK","aH",1),("A2","aL","aH",2),("B3","a0、a1","aH",3),
                             ("C4","a0、a1","a2、a3",4),("D0","1","0.5",0),
                             ("R2","仅 X=0 时对 BK 乘 β0 或 β1","aH",3)]:
            self.row(m,low,high,"E、S、历史先验"+("、A" if m in ORIGINAL else ""),n)
        self.write("", "N 与 R2 的直接结果相同。β 是保留比例，只对低半零观测的带符号 BK 乘一次。"
                   "相同高半下，全网替代差等于低半条件差的一半。C4、D0 高半也变，只能用低半分解归因。"
                   "D0 仍用 A，只省融合系数拟合。免 A 可省私有 FFN 和预测头及其监督训练，既有固定 A2 不需要门控训练。"
                   "E 699,464 参数，固定 A 合计 754,860，差 55,396。批量 32 的 E、E 加固定 A 的历史时延中位数分别为 68.85、76.83 ms，"
                   f"见[冻结实验]({self.prefix}../../../mstt_timee_frozen/report/20261223T022723_bf4b21a1/REPORT.md)。"
                   f"[上轮联合审计]({self.prefix}../../../mstt_timee_flow_specialists12/report/20261224T024435_ce84f4cc/REPORT.md)"
                   "实测 E 加 S 四频批时延中位数的均值为 137.78 ms。没有实测本轮整条链的 GPU 加速。")
        self.write("","模型、训练抽样和调度种子分别固定为 42。抽样共享真值，频率共享日期。100 块不能当成独立训练或显著性试验。"
                   "同一测试期已多次查看，D0、R2 与诊断切片受历史观察启发。留日仅检查后处理，既有选轮和历史参数用过验证期。"
                   "没有预设非劣界，不能据此断言统计等效或新日期上的泛化。")

    def main(self):
        self.section("直接、修正和观测下界")
        self.write("连续值不截断、不取整。↑ 在最后对双方分别取 max(X,p)，不重拟合。R2 的直接列复用 N。"
                   "模型种子只有一个，测试抽样标准差按五个抽样的均值计算。")
        if self.all:
            self.table("频率 "+" ".join(METHODS))
            for j in (0,1):
                for f,v in zip([*FREQ,"等权"],[*self.mae.mean((1,2)),self.avg],strict=True):
                    self.row(f+"↑"*j,*v[:,j])
        self.write("","下表中的 N 到 NK 只增加卡尔曼修正，NK 到 R2K 只增加低半收缩。")
        self.table("路径 完整验证 留日折外 测试 测试抽样标准差 验证↑ 折外↑ 测试↑")
        for m in METHODS:
            vals = np.stack([means(self.data[k]["mae"])[M(m)] for k in SPLITS])
            self.row(m,*vals[:,0],self.mae[:,:,:,M(m),0].mean((0,1)).std(ddof=1),*vals[:,1])
        self.table("阶段 FIX从好到差 卡尔曼后从好到差")
        for side,label in zip(SPLITS,LABEL):
            for j in range(2):
                a = means(self.data[side]["mae"])[:,j]
                self.row(label+"↑"*j,*[" → ".join(sorted(names,key=lambda k:a[M(k)])) for names in (FIX,TRANSFER)])
        self.write("","每行从左向右读。相邻阶段顺序变化可由下表查到，带 ↑ 的行可与连续行比较。")
        self.table("比较 验证差 折外差 测试差 验证至折外或测试是否翻转")
        for k,(a,b) in enumerate(PAIRS):
            if a not in ("A2","B3","C4","A2K","B3K","C4K","NK","N"):
                continue
            for j in range(2):
                d = [self.paired[side]["mean"][k,j] for side in SPLITS]
                self.row(a+"→"+b+"↑"*j,*d,"是" if min(d)<-TIE and max(d)>TIE else "否")
        self.section("逐块替代证据")
        self.write("同一日期与抽样先平均所含频率。日期均为 2023 年 4 月。Δ 表示 A2K 减 R2K。")
        for j in range(2):
            self.table("日 抽样 N_K A2_K B3_K R2_K G_A G_R Δ B3−R2" if not j else
                       "日 抽样 N_K↑ A2_K↑ B3_K↑ R2_K↑ G_A↑ G_R↑ Δ↑ B3−R2↑")
            for (d,s),v in np.ndenumerate(self.mae.mean(0)[:,:,7,j]):
                a,b,r = self.mae.mean(0)[d,s,[8,9,12],j]
                self.row(d+26,s+42,v,a,b,r,v-a,v-r,a-r,b-r)
        if self.all:
            self.detail("按同日同抽样等权合并的直接与修正结果")
        average = self.mae.mean(0)
        for j in (0,6):
            self.write("","直接融合" if not j else "卡尔曼修正")
            self.table("日 抽样 "+" ".join(METHODS[j:j+6])+" A2−B3 B3−C4 A2−C4 A2−D0")
            for d,s in np.ndindex(5,5):
                v = average[d,s,j:j+6,0]
                self.row(d+26,s+42,*v,v[2]-v[3],v[3]-v[4],v[2]-v[4],v[2]-v[5])
        if self.all:
            self.end()

    def stability(self):
        self.section("固定系数的配对稳定性")
        self.write("胜平负按未舍入收益与 ±1e−10 比较。最好和最差均按收益排，依次列频率·日·抽样、参照 MAE、候选 MAE、差。"
                   "日序为 26–30，抽样序为 42–46。删除整日或整频都保持完整验证权重。"
                   "N 到 NK 才是无 A 路径的卡尔曼增量，NK 到 R2K 才是收缩增量。")
        z = self.paired["test"]
        for j in range(2):
            for focus in (True,False):
                if not focus:
                    self.detail("展开其他主比较与逐日、逐抽样差"+"↑"*j)
                else:
                    self.write("", "### 低半对照"+"↑"*j)
                names = [i for i,(a,b) in enumerate(PAIRS) if ((a=="NK" or b=="R2K" or (a,b)==("N","NK"))==focus)]
                self.table("参照→候选 差 相对降幅 胜/平/负 同日同抽样25块 同步删日范围 删频范围")
                for k in names:
                    self.row("→".join(PAIRS[k]),z["mean"][k,j],
                             f'{100*z["relative"][k,j]:.8f}%',vec(win(z["gain"][...,k,j])),
                             vec(win(z["synchronized"][...,k,j])) if self.all else "同左",
                             omit(z["omit_day"][:,k,j]),omit(z["omit_freq"][:,k,j]) if self.all else "—")
                self.table("参照→候选 最差块 最好块")
                for k in names:
                    d = z["gain"][...,k,j]
                    info = []
                    for high in (False,True):
                        pos = extreme(d,high)
                        info.append(location(pos,self.freqs)+" "+vec([z[v][pos+(k,j)] for v in ("left","right","gain")]))
                    self.row("→".join(PAIRS[k]),*info)
                self.table("参照→候选 逐日均差 逐抽样均差")
                for k in names:
                    self.row("→".join(PAIRS[k]),vec(z["daily"][:,k,j]),vec(z["draws"][:,k,j]))
                if not focus:
                    self.end()

    def weights(self):
        self.section("验证解与日期稳定性")
        self.write("按日同步排除五个抽样，其余三天合并逐点求解。直接 α 取 (Y−E)/(T−E) 按 |T−E| 加权的下中位数。"
                   "α 全部锁定后，β 对低半该类 X=0 的所有点取 Y/BK 按 |BK| 加权的上中位数，等价于 γ=1−β 取下中位数。"
                   "解限于 [0,1]。零方向仍计入 MAE，零总权重时 α 回退 0、β 回退 1。β 越接近 0 收缩越强，越接近 1 保留越多。"
                   "端点次数为含完整解的五次。折外按实际点数合并，列出等权减折外与右端点减折外。")
        self.table("频率 域 完整解 E权重 留22/23/24/25 范围 端点次数 折外MAE 0.5−折外 1−折外")
        for f in self.freqs:
            for name in ALPHA|BETA:
                rows = self.fits[f][name]
                held = [rows[k] for k in FOLDS[1:]]
                w = [r["t"] for r in held]
                vals = np.array([[r["held"],*r["held_grid"]] for r in held if r["held_n"]])
                n = [r["held_n"] for r in held if r["held_n"]]
                loss = np.average(vals,axis=0,weights=n) if n else None
                self.row(f,name,rows["full"]["t"],rows["full"]["E"],vec(w),span(w),
                         sum(r["boundary"] for r in rows.values()),
                         *([loss[0],loss[2]-loss[0],loss[3]-loss[0]] if n else [None]*3))
        self.table("频率 域 拟合点 零方向 权重总量 最优区间 0目标 0.5目标 1目标 精确目标 识别")
        for f in self.freqs:
            for name in ALPHA|BETA:
                row = self.fits[f][name]["full"]
                self.row(f,name,row["n"],row["zero"],row["mass"],vec(row["interval"]),row["left"],
                         row["equal"],row["right"],row["mae"],"有方向" if row["identifiable"] else "回退")
        self.detail("逐点验证目标曲线与局部变化")
        self.write("网格为 0 到 1、间隔 0.1，数值为该域条件 MAE。末列是精确解两侧最近的不同网格点相对最小值的损失，越小越平。")
        self.table("频率 域 0至1的11个网格目标 精确最小值 左/右损失")
        for f in self.freqs:
            for name in ALPHA|BETA:
                row = self.fits[f][name]["full"]
                t = row["t"]
                ix = [int(np.ceil(10*t))-1,int(np.floor(10*t))+1]
                self.row(f,name,vec(row["curve"]),row["mae"],
                         vec([row["curve"][k]-row["mae"] if 0<=k<=10 and row["n"] else None for k in ix]))
        self.end()
        self.table("频率 阶段 类 全类点数 触发数 触发率 实际修改数 β或折外逐日β")
        for i,f in enumerate(self.freqs):
            for side,label in zip(SPLITS,LABEL):
                t = self.data[side]
                for g in range(2):
                    total = int(t["sums"][i,:,:,0,0,3+g,0].sum())
                    n,changed = t["triggered"][i,:,:,g].sum((0,1))
                    self.row(f,label,"C"+str(g),total,n,ratio(n,total),changed,
                             vec([self.fits[f]["b"+str(g)][fold]["t"] for fold in
                                  (FOLDS[1:] if side=="oof" else ["full"])]))

    def contribution(self,u,v,cell,j=0):
        return (self.stat[M(u),j,cell,1]-self.stat[M(v),j,cell,1])/self.n

    def slices(self):
        self.section("真实零点、漏观与可触发范围")
        self.write("真零、漏观、X+ 分别指 Y=0、Y>0 且 X=0、X>0。偏差为预测减真值。"
                   "贡献用该切片绝对误差和之差除全网总点数，所有切片互斥时可相加。")
        self.table("类 P(Y=0给定X=0) P(Y=0给定类) 真零数 漏观数 X正数")
        for g in range(2):
            a,b,c = self.stat[0,0,7+g*3:10+g*3,0]
            self.row("C"+str(g),ratio(a,a+b),ratio(a,a+b+c),int(a),int(b),int(c))
        self.table("切片 类内比例 路径 点数 条件MAE 偏差 高估率 低估率 对NK贡献 对A2K贡献 对NK贡献↑ 对A2K贡献↑")
        for cell in range(7,13):
            for m in ["NK","A2K","B3K","R2K"]:
                n,ae,sg,over,under = self.stat[M(m),0,cell,:5]
                self.row(CELLS[cell],ratio(n,self.stat[0,0,3+int(cell>=10),0]),m,int(n),ae/n,sg/n,
                         ratio(over,n),ratio(under,n),*[self.contribution(base,m,cell,j)
                         for j in range(2) for base in ("NK","A2K")])
        self.write("","逐点绝对误差的降低量超过 1e−10 计获益，小于 −1e−10 计损害。正负贡献包括全部非零差。")
        self.table("零观测类 候选 相对NK获益点 损害点 正贡献 负贡献 净差")
        for g in (0,1):
            cell = C(f"C{g}:X0")
            for m in ("A2K","R2K"):
                good,bad,pos,neg = self.gains[G(("NK",m)),0,cell]
                self.row("C"+str(g),m,int(good),int(bad),pos/self.n,neg/self.n,(pos+neg)/self.n)
        self.write("","按收缩前 BK 的符号分解 X=0，再按 BK 与 Y 的关系分解漏观。两种分解不可重复相加。"
                   "真零逐点满足 |BK|−|R2K|=(1−β)|BK|。X=0 且 BK≤0 的两侧加下界都变成零，优势会消失。"
                   "MAE 的最优保留比例还取决于 |BK| 的权重。")
        self.table("类 范围 点数 NK条件MAE R2K条件MAE 收缩贡献 收缩贡献↑")
        for g in range(2):
            for name,label in zip(("negative","zero","positive","missUnder","missEqual","missOver"),
                                  ("BK负","BK零","BK正","漏观已低估","漏观相等","漏观已高估")):
                i = C(f"C{g}:"+name)
                n = self.stat[7,0,i,0]
                self.row("C"+str(g),label,int(n),*[self.stat[k,0,i,1]/n if n else None for k in (7,12)],
                         *[self.contribution("NK","R2K",i,j) for j in (0,1)])
        self.section("漏观的尾部和最差块")
        self.write("平均低估量为正部 max(Y−p,0) 除漏观点数。逐日与最差块为相对参照的全网贡献，每块分母 389,462，每日分母含当天全部抽样与所列频率。")
        self.table("类 路径 平均低估量 P90 P99 相对参照 逐日贡献 最差块 贡献")
        for g,cell in enumerate((8,11)):
            for u,m in [("NK","NK"),("NK","A2K"),("NK","B3K"),("NK","R2K"),("A2K","R2K")]:
                v = self.stat[M(m),0,cell]
                d = (self.t["sums"][:,:,:,M(u),0,cell,1]-self.t["sums"][:,:,:,M(m),0,cell,1])/N
                self.row("C"+str(g),m,v[5]/v[0],*self.tail[M(m),0,1+g],u,vec(d.mean((0,2))),
                         location(extreme(d),self.freqs) if m!=u else "—",d.min())
        self.section("低半系数拆分与固定端点")
        self.write("列出相对 E 或 BK 的全网贡献及边际差。C0、C1 分开给出，两类合计按点数加总。"
                   "Y0、miss、X+ 分别表示真零、正流量漏观和有观测。")
        self.table("阶段 切片 A2 B3 C4 D0 A2→B3 A2→D0")
        for k,ref in (("","E"),("K","BK")):
            for cells in [[i] for i in range(7,13)]+[[7,10],[8,11],[9,12]]:
                v = [sum(self.contribution(ref,m+k,i) for i in cells) for m in ORIGINAL]
                self.row(ref,CELLS[cells[0]] if len(cells)==1 else "低半"+CELLS[cells[0]][3:],*v,v[1]-v[0],v[3]-v[0])

    def classes(self):
        self.section("各类和两半的条件误差")
        self.write("基准行为自身。各组直接相对 E，修正后相对 BK。全网按真实点数汇总。分组条件 MAE 与偏差的分母为切片点数。")
        self.detail("全网、两半、四类的分母、偏差与贡献")
        self.table("路径 范围 点数 条件MAE 偏差 贡献 条件MAE↑ 偏差↑ 贡献↑")
        for i,m in enumerate(METHODS):
            for cell in range(7):
                n = self.stat[i,0,cell,0]
                a = []
                for j in (0,1):
                    a.extend([*list(self.stat[i,j,cell,1:3]/n),self.contribution("E" if i<6 else "BK",m,cell,j)])
                self.row(m,CELLS[cell],int(n),*a)
        self.end()
        self.detail("全网配对中获益与损害的抵消")
        self.table("配对 获益点 损害点 正贡献 负贡献 净差 获益点↑ 损害点↑ 正贡献↑ 负贡献↑ 净差↑")
        for k,(u,v) in enumerate(PAIRS):
            row = []
            for j in (0,1):
                a,b,x,y = self.gains[k,j,0]
                row.extend([int(a),int(b),x/self.n,y/self.n,(x+y)/self.n])
            self.row(u+"→"+v,*row)
        self.end()

    def high(self):
        self.section("高半共用 S 的风险")
        self.write("C2、C3 各按末片观测是否达到 5 辆拆分。A2 与 B3 高半完全相同。条件差折算时按切片点数除以全网点数加权。")
        self.table("范围 点数 全网比例 BK条件MAE A2K条件MAE C4K条件MAE BK→A2K B3K→C4K BK→C4K")
        for c in (2,5,6,13,14,15,16):
            n = self.stat[6,0,c,0]
            self.row(CELLS[c],int(n),ratio(n,self.n),*list(self.stat[[6,8,10],0,c,1]/n),
                     *[self.contribution(u,v,c) for u,v in (("BK","A2K"),("B3K","C4K"),("BK","C4K"))])
        self.table("频率 BK→A2高半 B3→C4高半 BK→C4高半 BK→A2大观测C3 B3→C4大观测C3 BK→C4大观测C3")
        for i,f in enumerate(self.freqs):
            s = self.t["sums"][i].mean((0,1))[:,0,:,1]/N
            self.row(f,*[s[a,c]-s[b,c] for c in (2,16) for a,b in ((6,8),(9,10),(6,10))])
        self.table("配对 日 C2小 C2大 C3小 C3大 高半合计 最差高半抽样 最差贡献")
        for a,b in ((6,8),(9,10),(6,10)):
            d = (self.t["sums"][:,:,:,a,0,:,1]-self.t["sums"][:,:,:,b,0,:,1])/N
            for i in range(5):
                vals = d[:,i].mean((0,1))
                f,s = extreme(d[:,i,:,2])
                self.row(METHODS[a]+"→"+METHODS[b],f"**{26+i}**" if i in (2,3) else 26+i,
                         *vals[13:17],vals[2],self.freqs[f]+"·"+str(42+s),d[f,i,s,2])
        self.write("","大观测 C3 指 X≥5，占比以全网为分母。下表小时与道路的胜负以该切片误差和相对 BK 的变化计算。")
        self.table("路径 占比 偏差 低估率 高估率 P90 P99 退化小时 退化路数 有样本道路")
        for m in ("BK","NK","A2K","C4K","D0K"):
            i = M(m)
            n,_,bias,over,under = self.stat[i,0,16,:5]
            road,hour = [self.t[k].sum((0,1,2))[1] for k in ("roads","hours")]
            self.row(m,ratio(n,self.n),bias/n,ratio(under,n),ratio(over,n),*self.tail[i,0,3],
                     ",".join(map(str,np.where(hour[i+1]>hour[7]+TIE)[0])) or "无",
                     int((road[i+1]>road[7]+TIE).sum()),int((road[0]>0).sum()))
        self.table("路径 范围 直接收益 缩短步长后收益 变更起点后收益 步长影响 起点影响")
        for m in ["N",*ORIGINAL]:
            i = M(m)
            q = self.t["qsum"].sum((0,1,2))[i]/self.n
            for c in (0,1,2,16):
                a = self.contribution("E",m,c)
                b = self.stat[0,0,c,1]/self.n-q[c]
                d = self.contribution("BK",m+"K",c)
                self.row(m,CELLS[c],a,b,d,b-a,d-b)
        self.write("","三列依次为 E−P、E−Q、BK−PK 的全网误差贡献。Q=E+(1−λ)α(T−E) 仅用来分解，不参加候选。")

    def risks(self):
        self.section("D0 的保留率和极端日期")
        self.write("直接以 E 为参照，修正后以 BK 为参照。保留率为 D0 收益除以 A2 收益，分母包含两半。"
                   "低半和高半分别给出从 A2 改成 D0 的贡献，正为改善。")
        self.table("频率 口径 A2收益 D0收益 保留率 低半变化 高半变化 净差")
        groups = [(f,self.t["sums"][i:i+1]) for i,f in enumerate(self.freqs)]
        if self.all:
            groups.append(("四频",self.t["sums"]))
        for f,arr in groups:
            s = means(arr)[:,0,:,1]/N
            for k,ref in ((0,"E"),(6,"BK")):
                a,b = s[k,0]-s[k+2,0],s[k,0]-s[k+5,0]
                self.row(f,ref,a,b,ratio(b,a),*(s[k+2,1:3]-s[k+5,1:3]),b-a)
        self.table("路径 最差日 MAE 最差块 MAE 相对同阶段基准最差日 收益 最差收益块 收益")
        for i,m in enumerate(METHODS):
            v = self.mae[...,i,0]
            g = self.mae[...,0 if i<6 else 6,0]-v
            self.row(m,int(v.mean((0,2)).argmax()+26),v.mean((0,2)).max(),location(extreme(v,True),self.freqs),
                     v.max(),int(g.mean((0,2)).argmin()+26),g.mean((0,2)).min(),location(extreme(g),self.freqs),g.min())
        self.section("物理下界、守恒与合并尾部")
        self.write("缺口是 max(X−p,0) 在全网的均值，逐点等于加下界前后绝对误差之差。残差按 final 的 "
                   "end−start−inflow+outflow 取绝对值。直接四量一起融合，卡尔曼、收缩和下界均只改流入。"
                   "改流入会破坏守恒。P90 和 P99 合并该范围全部逐点绝对误差后计算。")
        self.table("路径 负值率 低于X 缺口 MAE↑ 残差均值 残差最大 残差均值↑ 残差最大↑ P90 P99 P90↑ P99↑")
        for i,m in enumerate(METHODS):
            v = self.stat[i,:,0]
            mx = self.t["residual"][:,:,:,i].max((0,1,2))
            self.row(m,ratio(v[0,6],self.n),ratio(v[0,7],self.n),v[0,8]/self.n,v[1,1]/self.n,
                     v[0,9]/self.n,mx[0],v[1,9]/self.n,mx[1],*self.tail[i,:,0].ravel())
        self.write("","按路或小时累计误差和再比较。小时按 slot 整除 12，零时只有片 11。最差时段按全网贡献选取。")
        road,hour = [self.t[key].sum((0,1,2))[0] for key in ("roads","hours")]
        self.table("比较 改善路/平/损害路 改善时/平/损害时 最差小时 全网贡献")
        for u,v in PAIRS:
            a,b = M(u)+1,M(v)+1
            g = (hour[a]-hour[b])/self.n
            self.row(u+"→"+v,vec(win((road[a]-road[b])/road[0])),vec(win((hour[a]-hour[b])/hour[0])),
                     int(g.argmin()),g.min())
        self.detail("各小时的条件 MAE")
        self.table("小时 点数 "+" ".join(METHODS))
        for h in range(24):
            self.row(h,int(hour[0,h]),*(hour[1:,h]/hour[0,h]))
        self.end()

    def evidence(self):
        self.section("来源、复算和归档")
        b = self.b
        opening = read(self.seal/"opening.json")
        self.write(f"CPU2 · {b.batch} · [实验索引]({self.prefix}../../../EXPERIMENT_INDEX.md)。"
                   f"远端基线 {b.state['baseline']}，本地起点 {b.state['initial']}，计算版本 {self.frozen['code']}，制表版本 {b.code}。"
                   f"本轮封存 {self.frozen['utc']}，回读 SHA-256 为 `{opening['sha256']}`，测试开放 {opening['utc']}。",
                   "","同频 E 取上一轮 Low703 回放的通用 E，不读 L 预测。A 与 S 均取各自回放的纯 F，"
                   "分别与训练主最佳 pair 和投影后、raw 物理预测逐点相等。原路序按字符串核验，旧统计表通过 index 对齐。"
                   "独立复核重新读取训练输出，稳定排序加权累计，与主路径的分区中位数对照，再用凸组合复算。"
                   "未调用训练、模型前向或 GPU。")
        self.table("频率 运行 身份 主轮 主头SHA-256")
        for f in self.freqs:
            src = self.frozen["sources"][f]
            for path,info in src["runs"].items():
                self.row(f,info["run_id"],info["experiment_id"],info["epoch"],info["checkpoint"])
        self.table("频率 c K λ 解数 复算块数 最大解差或证书差 最大逐点或分块差 旧表最大差")
        for f in self.freqs:
            checks = read(b.folder("review")/f/"result.json")
            self.row(f,*self.frozen["parameters"]["kalman"][f],*checks["actual"][:2],
                     f'{max(r["errors"]["max"] for r in checks["fits"].values()):.3e}',
                     f'{max(x["max"] for r in checks["blocks"].values() for x in r.values()):.3e}',
                     f'{max(x["max"] for r in checks["legacy"].values() for x in r.values()):.3e}')
        self.write("","每频 20 个验证块分别用完整验证解、折外解复算，再计 25 个测试块，故复算 65 块次。"
                   "证书误差包括中位数、区间、端点、目标值、留日损失的绝对差与权重总量的相对差。"
                   "同源复算容差 1e−10。E 跨回放容差 2e−4，发布小数 2e−5，直接守恒最大残差 1e−3。"
                   "下表位置依次为划分、抽样、日期及块内零基片序、原路序、final/raw、四量。全零时列首个位置。")
        self.table("频率 对照 最大绝对差 位置")
        for f in self.freqs:
            rows = {k:v for root in (self.seal,self.score) for k,v in read(root/f/"pairing.json").items()}
            for name in ("official_E","A_E","S_E"):
                key = max(rows,key=lambda k:rows[k]["checks"][name]["max"])
                v = rows[key]["checks"][name]
                self.row(f,name,f'{v["max"]:.10g}',key+" "+vec(v["at"]))
        self.write("",f"原件根相对 CPU2 正式输出根为 `{b.parent}/`。下列各代次均有 manifest.json，"
                   "分频子目录的 members.json 为逐件清单，完整路径、字节与 SHA-256 另见各自 registry 回执。")
        self.table("代次 执行版本 文件数 字节 回执SHA-256")
        for key,rec in b.receipts.items():
            self.row(Path(rec["path"]).name,read(b.folder(key)/"manifest.json")["code"],rec["files"],
                     rec["bytes"],rec["sha256"])
        self.write("","各代次验收范围依次为来源、直接解、验证和联合封存、测试评分、独立复核。"
                   "来源按四频各复用 E、A、S 三个训练。检查详情与最大偏差位置在 review 的分频 result.json，联合验收见 acceptance.json。"
                   "封存后没有按测试表现更换系数、阈值、模型或按频率组合方案。")
        failures = [read(p) for p in sorted((b.control/"attempts").glob("*/failure.json"))]
        if failures:
            self.write("","曾中断的阶段及版本为 "+"、".join(r["stage"]+"@"+r["code"][:10] for r in failures)+
                       "。控制目录 attempts 保留故障与恢复记录。")
        else:
            self.write("","制表前各阶段未记录运行故障。")

    def render(self):
        for step in (self.initial,self.main,self.stability,self.weights,self.slices,self.classes,self.high,
                     self.risks,self.evidence):
            step()
        return ("\n".join(self.lines)+"\n").encode()


def report_path(batch,title):
    root = Path("analysis")/MODULE/"report"/batch
    return str((root if title=="all" else root/title)/"REPORT.md")


def publish(b,action):
    verified = read(b.folder("review")/"acceptance.json")
    require(verified["passed"] and verified["actual"]==verified["expected"],"QC")
    folder = b.control/"narratives"
    reports = {}
    for title in ("all",*FREQ):
        draft = folder/"draft"/(title+".md")
        rel = report_path(b.batch,title)
        if action=="confirm":
            reports[rel] = (dr.code_root()/rel).read_bytes()
            continue
        data = Report(b,title).render()
        require(data.count(HOLDER.encode())==1,title)
        if action=="draft":
            ar.atomic(draft,data)
            b.log("draft",title,len(data))
        else:
            lead = (folder/"reviewed"/(title+".md")).read_text(encoding="utf-8").strip()
            require(len(lead)>150 and draft.read_bytes()==data,"review latest draft "+title)
            reports[rel] = data.replace(HOLDER.encode(),lead.encode())
    if action=="draft":
        b.update("review","科学 QC、原件验收完成，五份草稿待审读")
        return
    paths = [*b.receipts,*("reuse_"+f for f in FREQ)]
    if action=="deliver":
        b.update("review","独立复核通过，160 个系数，20 个候选组合，80 验证块、100 测试块。五篇报告已审读",reports=reports)
        for key in paths:
            item = b.entry(key)
            item["reports"] = b.entry("review")["reports"]
            idx.update(item)
        ar.record(folder/"delivered.json",{p:sha(dr.code_root()/p) for p in reports})
        return
    commit = idx.head()
    changes = idx.git("diff","--name-only",commit+"^",commit).decode().splitlines()
    require(set(changes)=={idx.INDEX,*reports} and read(folder/"delivered.json")==
            {p:sha(dr.code_root()/p) for p in reports},"delivery files")
    before = idx.blob_at(commit+"^",idx.INDEX).decode()
    for key in paths:
        item = b.entry(key)
        before = idx.merge(before,item["key"],idx.describe(item))
    # Reuse and stage rows can be interleaved, but unrelated rows must remain byte-identical.
    after = idx.blob_at(commit,idx.INDEX).decode()
    require(sorted(before.splitlines())==sorted(after.splitlines()),"unexpected index edits")
    for rel,data in reports.items():
        text = idx.report_bytes(data)
        require(HOLDER not in text and data==idx.blob_at(commit,rel),rel)
        for link in re.findall(r'\]\(([^)]+)\)',text):
            require((dr.code_root()/rel).parent.joinpath(link).resolve().is_file(),link)
    for key in paths:
        item = b.entry(key)
        item["commit"] = commit
        require(delivery.accepted(item,committed=True),key)
        idx.save(item)
    ar.record(b.control/"delivery.json",dict(batch=b.batch,commit=commit,reports=read(folder/"delivered.json"),
              index=sha(dr.code_root()/idx.INDEX),records=paths,receipts=b.receipts,utc=idx.timestamp(),passed=True))
