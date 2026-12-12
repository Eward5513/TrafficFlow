"""Build auditable Chinese evidence from complete receipts. Never choose on test."""
import gzip
import json
import shutil
import subprocess
import time

import pandas as pd
import numpy as np

from .common import HERE,FREQS,ALL,LAST,FAMILIES,SV,CE,UV,require,read,write,sha
from .evidence import inventory,verify,coverage
from .tables import matrices,spectra,paired,mechanisms,export
from .figures import plots


def md(frame,columns):
    def val(x):
        if pd.isna(x):
            return 'NA'
        return f'{x:.6g}' if isinstance(x,float) else str(x)
    return ['| '+' | '.join(columns)+' |','|'+'---|'*len(columns)]+[
            '| '+' | '.join(map(val,row))+' |' for row in frame[columns].itertuples(index=False,name=None)]


def describe(report,results,freeze,dec,df,spec,cost,swaps,sens,runtime,status):
    test=dec[(dec.split=='test')&(dec.scope==ALL)]
    main=test[test.primary]
    def shared(field):
        return sorted(set.intersection(*(set(main[(main.frequency==f)&main[field]].candidate_id)
                                         for f in FREQS)))
    common={k:shared(k) for k in ['accuracy_supported','strict_supported','strict_low_rank_supported']}
    summary={}
    lines=['# 冻结时间表征 E 的空间注意力审计 r2','',f'**{status}**',
           '分层窗口结果。各频率固定一个 model seed 42，五个 sampling seed 在日期内配对。'
           '审计覆盖训练 240 窗、验证 240 窗、测试 300 窗，不能外推为官方全窗口 MAE。',
           '原生捕获、矩阵应用和求解次数按唯一证据计。r1 导入依据见 lineage.json 和 REUSE_RECEIPTS.json。'
           'rescore 只导入矩阵与中间量，重新执行后半段和评分。旧末步清零值排除。','']
    for name in ('reused_from_r1','measured_in_r2','total_evidence'):
        lines.append(f"- {name}　{json.dumps(runtime[name],sort_keys=True)}")
    lines+=['','## 全历史四头联合替换','',
        '仅验证冻结的同频率、同预算主候选进入确认。日期内窗口等权，再按日期等权平均相对变化，正值表示变差。'
        '阈值为总体 1%，最差日、训练高流量层、末步快照零记录层各 2%。空窗或零基准使必需比例不可判定。',
        'accuracy_supported 要求验证与测试两侧覆盖完整、数值与求解合格、精度达标。'
        'ACCURACY_ONLY_PASS 可包含 signed 近似。STRICT_SUPPORTED 还要求两侧均为合法概率、无回退、逐窗物理不恶化。'
        '严格低秩另需有效秩界和结构实现。COMPLETE 仅指证据齐备。','']
    for key,ids in common.items():
        lines.append(f"- 四频共同 {key} 共 {len(ids)} 项　"+('、'.join(ids) or '空集'))
    phys=pd.read_csv(report/'tables/physical_by_date.csv')
    for f in FREQS:
        g=main[main.frequency==f]
        baseline=test[(test.frequency==f)&(test.candidate_id=='native')]
        require(len(baseline)==1 and baseline.iloc[0].windows==75,'native coverage',f)
        base=float(baseline.iloc[0].mae)
        absent=[v['family'] for v in freeze['decision_log'] if v['frequency']==f and
                v['phase']=='mechanism' and not v['chosen']]
        ok={k:g[g[k]].candidate_id.tolist() for k in common}
        summary[f]=dict(native=base,**ok,no_eligible_candidate=absent,
            primary=json.loads(g.to_json(orient='records',double_precision=14)))
        lines+=['','### '+f,'',f'测试原生 inflow MAE 为 {base:.6f}。主候选 {len(g)} 项，'
                f'精度支持 {len(ok["accuracy_supported"])} 项，严格支持 {len(ok["strict_supported"])} 项。']
        if absent:
            lines+=['','NO_ELIGIBLE_CANDIDATE　'+'、'.join(absent)]
        if not g.empty:
            lines+=['']+md(g,['candidate_id','mae','date_equal_relative_delta','worst_date_fraction',
                'high_fraction','snapshot_zero_fraction_delta','legacy_inflow_zero_delta','solver_eligible',
                'attention_probability_valid','physical_nonworsening','strict_low_rank_supported','status'])
        conflicts=g[g.accuracy_supported&~g.strict_supported]
        if not conflicts.empty:
            lines+=['','精度通过但严格条件缺失。以下原因包括验证侧和测试侧。','']+md(
                conflicts.assign(reasons=conflicts.reasons.str.replace('|','，',regex=False)),['candidate_id','reasons'])
    lines+=['','物理变化按频率、候选、日期、状态和投影前后列在 physical_by_date.csv。'
            '下表列出精度通过项中各侧最大的逐窗恶化，计数单位为道路，幅度为全路均值。'
            '投影仅约束守恒，原生也可能违反非负或观测下界。','']
    changes=phys.merge(main[main.accuracy_supported][['frequency','candidate_id']],on=['frequency','candidate_id'])
    changes=changes[(changes.scope==ALL)&changes.split.isin(['validation','test'])]
    peaks=[]
    for key,group in changes.groupby(['frequency','split','side']):
        for kind in ('negative_count','negative_amount','below_count','below_amount','conservation'):
            cols=[k for k in group if k.startswith('max_change_'+kind)]
            values=group[cols].stack()
            if len(values) and values.max()>0:
                i,field=values.idxmax()
                peaks.append(dict(frequency=key[0],split=key[1],side=key[2],date=group.loc[i,'date'],
                                  candidate_id=group.loc[i,'candidate_id'],field=field,change=values.max()))
    if peaks:
        lines+=md(pd.DataFrame(peaks),list(peaks[0]))
    else:
        lines.append('无可列出的正变化。')
    lines+=['','## RQ1 单矩阵谱和背景','',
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
        'AV 仅有 24 列，不能反推 A 的秩。以下显示预指定 16 阶比较，分末步和全历史。'
        '固定参照只有独立进入主筛选时才可能获正式支持。','']
    keys=[SV+'_16',CE+'_16',UV+'_16',UV+'_16~constant']
    lines+=md(dec[(dec.split=='test')&dec.scope.isin([ALL,LAST])&dec.candidate_id.isin(keys)],
              ['frequency','scope','candidate_id','e_A','e_AV','out_proj','date_equal_relative_delta'])
    nmf=pd.read_csv(report/'tables/nmf_diagnostics.csv')
    solves=nmf.groupby(['origin','split']).agg(cells=('uid','size'),converged=('converged','sum'),
              fallback_rows=('fallback_count','sum')).reset_index()
    solves['nonconverged']=solves.cells-solves.converged
    lines+=['','## RQ3 概率与求解','',
        'NMF 按唯一窗口、时间、头、预算及初值计。达到 CD 停止标准不保证全局最优。'
        '任何所需位置未收敛或发生零行回退，该比较仅供诊断。clip 失去原始秩保证。','']
    lines+=md(solves,list(solves.columns))
    pcp=pd.read_csv(report/'tables/pcp.csv')
    l=pcp[pcp.candidate_id=='pcp_L']
    lines+=['','## RQ4 稀疏残差与分组','',
        f"PCP 共 {len(l)} 次，其中 {int(l.primal_feasible_at_tol.sum())} 次达到原始约束残差阈值。"
        f"L 秩中位数 {l['rank'].median():.1f}，S 密度中位数 {l.density.median():.3%}，"
        f"组合存储相对稠密 FP32 中位数 {l.actual_index_combined_bytes.median()/(1406**2*4):.3f}。"
        '迭代对偶残差只作诊断。旧证据缺少最优性证书，不能据此排除其他设置。','']
    cert=l.groupby('optimality_status').size().reset_index(name='solves')
    lines+=md(cert,list(cert.columns))+['',
        'matched_pairs.csv 列出分组与等组大小随机对照、稀疏和混合对照。未开展 NID 或历史流量分类对比。',
        '','## RQ5 共享方向','',
        'shared_subspace_gaps.csv 在同窗比较独立方向、共享方向、训练常数及随机基底。'
        'CE 与 UV 的总秩预算包含均匀背景。方向距离见 principal_distances.csv。','',
        '## RQ6 系数错配','',
        '下表为测试 seed 42 的日期均值。own_native 为自身相对原生的 MAE 差，swap_own 为替换相对自身的额外差。'
        '仅交换同头同位置的系数，保留接收方 V、标签、残差和训练基底。PCA 零系数与训练均值共用。','']
    s=swaps[(swaps.split=='test')&(swaps.scope==ALL)]
    swap=s.groupby(['frequency','candidate_id','variant'])[['own_native','swap_own','swap_av']].mean().reset_index()
    lines+=md(swap,list(swap.columns))+['','## RQ7 头、历史与观测层','',
        'head_history_sensitivity.csv 包含各代表单头和单时刻干预。不得相加推断联合效果。'
        'intervention_by_stratum.csv 区分 raw、final、日期内窗口等权和道路分母汇总 pooled 值。'
        'snapshot_zero 使用最后一步 speed_observation_count，计数为记录数。obs_inflow_zero 只表示没有入流事件。',
        '','## RQ8 后验成本','',
        'cost_and_storage.csv 的时间单位为秒，预热一次后取五次中位数。full、spatial、suffix 为整窗。'
        'logits、softmax、construct、dense、factor 为末步单头，分别覆盖生成 A 的两个步骤、分解、稠密 AV 和因子 AV。'
        'total 含 A、分解、稠密 AV 与整窗后半段。进程峰值 RSS 包含模型、缓存与工作区。'
        'dynamic_bytes 与固定部署资产分列。PCA 模式数不限制矩阵秩，UV 还要部署左右基底。'
        'Top-K、低秩加稀疏与分组均依赖已有 A，不能据此推断整窗加速。','']
    native_cost=cost[cost.candidate_id=='native']
    lines+=md(native_cost,['frequency','full','spatial','suffix','dense','logits','softmax','process_peak_rss_kib'])
    (report/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return dict(status=status,scope='stratified windows only',common=common,frequencies=summary,
                nmf=json.loads(solves.to_json(orient='records')),
                counts=runtime['counts'])


def cost_table(report,rows,freeze):
    records=[]
    coverage=[]
    for f in FREQS:
        representatives={freeze['parameters'][k]['family']:k for k in freeze['representatives'][f]}
        for fam in FAMILIES:
            coverage.append(dict(frequency=f,family=fam,representative=representatives.get(fam),
                            status='MEASURED' if fam in representatives else 'NO_ELIGIBLE_CANDIDATE'))
    export(report,'cost_coverage',pd.DataFrame(coverage))
    for item in rows['cost']:
        v={k:item.get(k) for k in ['uid','frequency','candidate_id','dynamic_bytes','fixed_bytes',
              'dense_A_bytes','one_use_bytes','legacy_pairing_bytes','sparse_index_dtype',
              'amortized_135_windows','process_peak_rss_kib']}
        v['role']='native' if item['candidate_id']=='native' else (
            'representative' if item['candidate_id'] in freeze['representatives'][item['frequency']]
            else 'diagnostic_grid')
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
    external=[]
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
        zipped=p.with_suffix('.csv.gz')
        if zipped.stat().st_size>40*(1<<20):
            external.append(dest)
            zipped.unlink()
        p.unlink()
    index=[]
    for p in files()+external+[root/x for x in ['inventory.json','receipts.json','runtime.json','plan.json']]:
        require(p.is_relative_to(root) or p.stat().st_size<=48*(1<<20),'report file too large',p)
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
    n,coefs=matrices(details,windows,report,root,records)
    require(n==runtime['counts']['applications'],'matrix applications',n)
    qc_table=export(report,'numerical_qc',pd.DataFrame(qc))
    write(report/'QC.json',dict(maxima=qc_table.groupby('name')[['relative_frobenius','max_abs']].max().to_dict('index'),
            hashes_verified=True,nonconvergence='See matrix_approximation_summary and task JSONL'))
    spec=spectra(rows,windows,report)
    df,dec=paired(records,freeze,report,windows)
    swaps,sens=mechanisms(df,dec,freeze,coefs,report)
    cost=cost_table(report,rows,freeze)
    plots(rows,read(root/'receipts.json'),df,dec,freeze,swaps,sens,cost,report,root)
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
