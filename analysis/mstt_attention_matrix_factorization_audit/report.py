"""Build auditable Chinese evidence from complete receipts. Never choose on test."""
import gzip
import json
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd
import numpy as np

from .common import (HERE,FREQS,ALL,LAST,FAMILIES,BASE,SV,CE,NM,CL,TK,TT,HY,UV,PC,
                     require,read,write,sha,digest)
from .evidence import inventory,verify,coverage
from .tables import matrices,spectra,paired,mechanisms,export
from .figures import plots


def pct(v):
    return 'NA' if pd.isna(v) else f'{100*v:.3f}%'


def md(frame,columns):
    def val(x):
        if pd.isna(x):
            return 'NA'
        return f'{x:.6g}' if isinstance(x,float) else str(x)
    return ['| '+' | '.join(columns)+' |','|'+'---|'*len(columns)]+[
            '| '+' | '.join(map(val,row))+' |' for row in frame[columns].itertuples(index=False,name=None)]


def describe(report,results,freeze,dec,df,spec,cost,swaps,sens,runtime,status):
    primary=freeze['primary']
    test=dec[(dec.split=='test')&(dec.scope==ALL)]
    main=test[test.primary]
    supported=main[main.status=='SUPPORTED']
    common=sorted(set.intersection(*[set(supported[supported.frequency==f].candidate_id) for f in FREQS]))
    lines=['# 冻结时间表征 E 的空间注意力结构审计','',
       f'**{status}**　全部 MAE 都来自分层审计窗口。每个频率训练 60 窗、验证 60 窗、测试 75 窗。'
       '覆盖实际日期的早峰、日间平峰和晚峰，不代表官方全窗口分数。每个频率只有一个 model_seed 42。'
       '五个 sampling_seed 在同日内配对汇总。','',
       '## 覆盖与确认结果','',
       '以下是 test 全 12 步四头联合替换。表中 MAE 为投影后 inflow。变化量使用日期等权比例，正数表示变差。'
       'SUPPORTED 要求五种采样的验证与测试都守住精度门槛。物理、概率、求解收敛另列。','',
       '|频率|测试日期数|窗口|原生 MAE|主候选|支持|精度通过但物理未通过|',
       '|---|---|---|---|---|---|---|']
    summary={}
    for f in FREQS:
        g=main[main.frequency==f]
        base=float(g.native.iloc[0])
        n=int((g.accuracy_pass&~g.physical_nonworsening).sum())
        ok=g[g.status=='SUPPORTED'].candidate_id.tolist()
        lines.append(f'|{f}|5|75|{base:.6f}|{len(g)}|{len(ok)}|{n}|')
        summary[f]=dict(native=base,confirmed=ok,accuracy_physical_conflicts=n,
            primary=json.loads(g.to_json(orient='records',double_precision=14)))
    lines+=['','四频率同预算共同支持的主候选为 '+('、'.join(common) if common else '空集')+'。',
        '以下每行均为同频率 75 窗。分日期结果见 intervention_by_date.csv，预算、随机对照和作用域见 selection_decisions.csv。','']
    for f in FREQS:
        g=main[main.frequency==f].copy()
        lines+=['### '+f,'']
        bydate=pd.read_csv(report/'tables/intervention_by_date.csv')
        dates=bydate[(bydate.split=='test')&(bydate.scope==ALL)&(bydate.frequency==f)]
        worst=dates.loc[dates.groupby('candidate_id').fraction.idxmax()].set_index('candidate_id').date
        g['worst_day']=g.candidate_id.map(worst)
        for k in ['date_equal_relative_delta','worst_date_fraction','e_A','e_AV','out_proj']:
            g[k]=g[k].map(pct)
        lines+=md(g,['candidate_id','mae','date_equal_relative_delta','worst_day','worst_date_fraction',
                       'e_A','e_AV','out_proj','physical_nonworsening','attention_probability_valid','status'])+['']
    lines+=['## RQ1 单矩阵谱和背景','',
        'spectrum_summary.csv 中训练和验证首个完整日各取 seed 42 三时段、四头。每个频率每个视图 24 个完整谱。'
        '下表给出达到 95% 平方能量的维数及前 16 维能量。其余窗口的截断结果以原始 Frobenius 能量作分母。'
        '随机谱未达到阈值时不推断真实秩下界。','']
    exact=spec[spec.anchor].groupby(['frequency','view']).agg(
        min95=('r95','min'),median95=('r95','median'),max95=('r95','max'),
        energy16=('energy16','mean'),effective=('effective_rank','mean')).reset_index()
    lines+=md(exact,list(exact.columns))+['',
        '原始谱和去当前列均值谱之差衡量公共 key 偏好的贡献。减训练均值后剩下的是围绕冻结均值的样本变化。'
        '这些分解都不能给出交通因果关系。','',
        '## RQ2 从 A、AV 到任务','',
        '四频率确认表分别列出矩阵误差、当前 V 上的误差和 out_proj 误差。AV 只有 24 列，不能用其秩反推 A 的秩。'
        '下面逐频率比较验证选出的 signed SVD 代表，普通最后一步替换和全历史替换各覆盖 75 个 test 窗。','']
    def representatives(f,fam):
        return next(k for k in freeze['representatives'][f] if freeze['parameters'][k]['family']==fam)
    def get(f,k,scope=ALL):
        g=dec[(dec.split=='test')&(dec.frequency==f)&(dec.scope==scope)&(dec.candidate_id==k)]
        require(len(g)==1,'test row',f,k,scope)
        return g.iloc[0]
    for f in FREQS:
        k=representatives(f,SV)
        a,b=get(f,k),get(f,k,LAST)
        lines.append(f"- {f} {k} 的 A / AV 误差为 {pct(a.e_A)} / {pct(a.e_AV)}，"
                     f"最后一步与全历史的任务变化分别为 {pct(b.date_equal_relative_delta)} 和 {pct(a.date_equal_relative_delta)}。")
    lines+=['','## RQ3 概率约束','',
        '同预算比较固定在 validation seed 42 的 t11，12 窗/频率。下表固定 R=16，未过收敛检查的 NMF 只代表该次迭代。'
        '逐元素截断再归一化会失去原秩保证。有负值或行和不合法时不报告 TV。','']
    pre=df[(df.split=='validation')&(df.scope==LAST)&(df.sampling_seed==42)]
    keys=[x+'_16' for x in (SV,CL,NM)]
    same=pre[pre.candidate_id.isin(keys)].groupby(['frequency','candidate_id'])[
                ['e_A','e_AV','inflow','native','negative_mass','nonconverged']].mean().reset_index()
    lines+=md(same,list(same.columns))+['',
        'nonconverged 是每窗未收敛头数的均值。训练随机初值对照见 nmf_diagnostics.csv。'
        'NMF 的行缩放只在无零行回退时保留秩上界。','',
        '## RQ4 稀疏尾部、分块与低秩残差','',
        '以下均为 test 全历史 75 窗/频率。比较对象按验证选出的代表锁定，变化为配对的 inflow MAE 差，负值较好。','']
    for f in FREQS:
        k=representatives(f,TK)
        tail=TT+'_'+k.split('_')[-1]
        hy=representatives(f,HY)
        low=SV+'_'+hy.split('_')[-2]
        rnd=np.mean([get(f,hy+'~random'+i).mae for i in '12'])
        groups=[representatives(f,x) for x in FAMILIES[7:9]]
        lines.append(f"- {f} {tail} 相对 {k} 为 {get(f,tail).mae-get(f,k).mae:+.6f}。"
            f" {hy} 相对 {low} 为 {get(f,hy).mae-get(f,low).mae:+.6f}，相对两个随机支持均值为 {get(f,hy).mae-rnd:+.6f}。"
            +' '.join(f'{g} 的日期等权变化 {pct(get(f,g).date_equal_relative_delta)}。' for g in groups))
    pcp=pd.read_csv(report/'tables/pcp.csv')
    l=pcp[pcp.candidate_id=='pcp_L']
    lines+=['',f"PCP 的 96 个锚点中 {int(l.converged.sum())} 个达到原始残差阈值，L 的秩中位数 {l['rank'].median():.1f}，"
        f"S 的支持密度中位数 {pct(l.density.median())}。L+S 的近恒等结果不能证明节省。"
        '对照见 pcp.csv 和 intervention_windows.csv。残差支持的方向计数见 residual_support.csv，未做度数匹配，不作富集断言。','',
        '## RQ5 共享方向','',
        'shared_subspace_gaps.csv 使用同一窗口集合。下表是 test 全历史 75 窗的相对 AV 误差，随机列为两次正交基对照的平均。'
        '日期前后半稳定性及主角度见基底收据和 principal_distances.csv。','']
    for f in FREQS:
        k=representatives(f,UV)
        independent=CE+'_'+k.split('_')[-1]
        random=np.mean([get(f,k+'~random'+i).e_AV for i in '12'])
        lines.append(f"- {f} {independent} {pct(get(f,independent).e_AV)}，{k} {pct(get(f,k).e_AV)}，随机 {pct(random)}。")
    lines+=['','## RQ6 模式与系数错配','',
        'test seed 42 每频率 15 窗，all-history。own_native 是自身系数相对原生的 MAE 差，'
        '其余列是替换系数相对自身的额外 MAE 差。接收者的 V、时间位置、训练均值及标签均不变。','']
    s=swaps[(swaps.split=='test')&(swaps.scope==ALL)]
    piv=s.pivot_table(index=['frequency','candidate_id'],columns='variant',values='swap_own')
    piv['own_native']=s.groupby(['frequency','candidate_id']).own_native.mean()
    piv=piv.reset_index()
    lines+=md(piv,list(piv.columns))+['',
        '若自身与原生已有明显差距，交换差异仅在该受限表示中成立。训练中心化使 PCA 固定系数和训练均值等价。'
        '模式数 m 不限制单个矩阵的秩，系数相关性见 pattern_coefficients.csv。','',
        '## RQ7 头、历史位置与道路分层','',
        '以下按验证选出的 SVD 代表描述 test seed 42 的 15 窗单头、单位置扰动。道路层和观测层采用五个 seed 的全历史结果。'
        '各频率同编号头无语义对齐。','']
    for f in FREQS:
        cid=representatives(f,SV)
        g=sens[(sens.frequency==f)&(sens.split=='test')&(sens.candidate_id==cid)&(sens.scope!=ALL)]
        head=g[g.scope.str.startswith('all_history_single')]
        pos=g[~g.scope.str.startswith('all_history_single')]
        top=lambda x:x.loc[x.fraction.abs().idxmax()]
        a,b=top(head),top(pos)
        full=get(f,cid)
        lines.append(f"- {f} {cid} 绝对变化最大的是 {a.scope} {pct(a.fraction)} 和 {b.scope} {pct(b.fraction)}。"
                     f"高流量 {pct(full.high_fraction)}，无观测 {pct(full.unobserved_fraction)}，最差时段 {pct(full.worst_period_fraction)}。")
    lines+=['','intervention_by_stratum.csv 保留三时段、官方工作日/休息日、训练流量三分位和当前观测 inflow 分层。'
        '0 为无观测，1–2 为低观测，3 及以上为高观测。各层数量是道路窗口数。','',
        '## RQ8 成本与适用范围','',
        'cost_and_storage.csv 使用独立单进程 15 线程、batch 1，预热一次后测五次。native 全前向与空间段覆盖整窗。'
        '候选计时包含 t11 单头的 A 构造、近似、稠密 AV 和整窗后半段。因子 AV 另测，时间单位为秒。','']
    for f in FREQS:
        g=cost[(cost.frequency==f)&cost.uid.str.contains('validation')].set_index('candidate_id')
        cid=representatives(f,SV)
        lines.append(f"- {f} 原生空间段 {g.loc['native','spatial']*1000:.3f} ms，完整前向 {g.loc['native','full']*1000:.3f} ms。"
                     f"{cid} 单头构造 {g.loc[cid,'construct']*1000:.3f} ms，因子 AV {g.loc[cid,'factor']*1000:.3f} ms。")
    lines+=['','在因子已知时，低秩聚合成本为 O(NRd)，稀疏修正另需 O(NKd)，共享 UV 还含 O(r²d)。'
      'PCA 稠密模式聚合可达 O(mN²d)。clip 没有当前快速因子路径。训练基底成本见 basis_cost.csv。'
      '这里的动态系数、组质量和分解需要完整 A，不代表 CPU 端到端线性加速，也不外推 GPU 或重训收益。','',
      '## 判定与复核','',
      '门槛为日期等权退化 ≤1%，最差日期、高流量层和无观测层 ≤2%。近零分母不判通过。'
      '先在同日同 seed 平均三个时段，再等权平均 seed 和日期。四五个日期不足以作强统计推断。'
      '原始及投影后四通道的 MAE、RMSE、WAPE 与守恒、负预测、低于观测的计数和幅度见 physical_checks.csv，'
      '大表保留在本机任务目录。物理列要求每窗 raw 和 final 都不恶化。投影仅约束守恒，不保证非负或下界。','',
      '恒等门使用 FP32 atol=1e-5、rtol=1e-4，原始单位残差按训练标准差之和传播。'
      '显式原始守恒残差相对范数最大值略超 1e-5，逐元素检查通过。详细差值见 numerical_qc.csv。'
      '完成指证据交付，不等价于通过研究假设。各次迭代、参数与上游哈希见 ARTIFACT_MANIFEST.json 索引。']
    (report/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return dict(status=status,scope='stratified windows only',common=common,frequencies=summary,
                counts=runtime['counts'])


def cost_table(report,rows):
    records=[]
    for item in rows['cost']:
        v={k:item[k] for k in ['uid','frequency','candidate_id','storage_bytes']}
        for k,x in item['median'].items():
            v.update({k:x,k+'_min':item['ranges'][k][0],k+'_max':item['ranges'][k][1]})
        v.update(load_sec=item.get('load_sec'),max_relative_error=item.get('max_relative_error'))
        records.append(v)
    export(report,'basis_cost',pd.DataFrame([{k:v[k] for k in ['frequency','head','seconds','storage_bytes',
           'pca_orthogonality','pca_mean_max']} for v in rows['bases']]))
    return export(report,'cost_and_storage',pd.DataFrame(records))


def package(root,report):
    def files():
        return sorted(p for p in report.rglob('*') if p.is_file() and p.name!='ARTIFACT_MANIFEST.json')
    for p in sorted((report/'tables').glob('*.csv'),key=lambda x:-x.stat().st_size):
        if sum(x.stat().st_size for x in files())<48*(1<<20):
            break
        if p.stat().st_size<500000:
            continue
        dest=root/'large_tables'/p.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(p,dest)
        require(sha(dest)==sha(p),p)
        with p.open('rb') as src,gzip.GzipFile(str(p)+'.gz','wb',mtime=0) as out:
            shutil.copyfileobj(src,out)
        with gzip.open(str(p)+'.gz','rb') as f:
            import hashlib
            require(hashlib.file_digest(f,'sha256').hexdigest()==sha(p),p)
        p.unlink()
    index=[]
    for p in files()+[root/x for x in ['inventory.json','receipts.json','runtime.json','plan.json']]:
        count=None
        if '.csv' in p.suffixes:
            with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
                count=sum(1 for _ in f)-int('permutation' not in p.name)
        index.append(dict(path=str(p),size=p.stat().st_size,sha256=sha(p),rows=count))
    write(report/'ARTIFACT_MANIFEST.json',dict(files=index,detail_index=root/'inventory.json',
           receipts=root/'receipts.json',format='f32 aligns with JSONL, [matrix,1406,A_abs AV_abs AV_relative cosine]'))
    for r in index:
        require(sha(r['path'])==r['sha256'],r['path'])


def publish(root,report,incomplete=False):
    freeze,windows,anchors=inventory(root,report)
    rows,details,qc,runtime=verify(root,report,windows,freeze)
    records=coverage(rows,windows,freeze,anchors)
    n,coefs=matrices(details,windows,report,root)
    require(n==runtime['counts']['applications'],'matrix applications',n)
    qc_table=export(report,'numerical_qc',pd.DataFrame(qc))
    write(report/'QC.json',dict(maxima=qc_table.groupby('name')[['relative_frobenius','max_abs']].max().to_dict('index'),
            hashes_verified=True,nonconvergence='See matrix_approximation_summary and task JSONL'))
    spec=spectra(rows,windows,report)
    df,dec=paired(records,freeze,report)
    swaps,sens=mechanisms(df,dec,freeze,coefs,report)
    cost=cost_table(report,rows)
    plots(rows,read(root/'receipts.json'),df,dec,freeze,swaps,sens,cost,report)
    status='INCOMPLETE' if incomplete else 'COMPLETE'
    runtime.update(report_sources={k:sha(HERE/k) for k in ['report.py','tables.py','evidence.py','figures.py']},
        head_at_publication=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        through_report_sec=time.time()-runtime['first_start'])
    write(report/'RUNTIME.json',runtime)
    write(report/'COVERAGE.json',dict(windows=len(windows),cells=len(records),counts=runtime['counts'],
                                    missing=[],duplicate=[],complete=not incomplete))
    (report/'BLOCKERS.md').write_text('# 阻塞项\n\n'+('诊断模式。\n' if incomplete else '无未解决的输入或执行阻塞。未收敛项见结果表。\n'))
    summary=describe(report,rows,freeze,dec,df,spec,cost,swaps,sens,runtime,status)
    write(report/'SUMMARY.json',summary)
    package(root,report)
    write(root/'status.json',dict(stage='final_report',status=status,counts=runtime['counts'],
                                 last_heartbeat=time.time(),report=report))
    print(status,report,flush=True)
