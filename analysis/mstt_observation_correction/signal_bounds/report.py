"""Build one self-contained generation on CPU2, then verify a lossless Git delivery."""
import shutil
import time
from analysis.mstt_auto_functional_routing.oracle_learnability.delivery import PART,deliver,verify_archive
from .common import *
from .summary import summarize,matches

def attach(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    require(source.is_file() and not dest.exists(),source)
    if source.stat().st_dev==dest.parent.stat().st_dev and source.is_relative_to(OUT):
        os.link(source,dest)
    else:
        shutil.copyfile(source,dest)
        require(sha(source)==sha(dest),source)

def overview(result,info,params,matched):
    s = info['summary']
    lines = ['# 宣城三秒信号周期、停车位置与冻结流入预测',
             '', '净降为输入 MAE 减动作后 MAE，单位为辆／路／5 分钟。表内动作收益按全网分母，覆盖只看下游受控路。',
             '', '| 问题 | 验证 | 测试 |','|---|---:|---:|']
    def add(title,fn):
        lines.append('| '+title+' | '+' | '.join(str(fn(r)) for r in result.values())+' |')
    add('每段都有采样进入的评分窗',lambda r:f"{r['rate']:.3%}")
    add('真实来车片段中漏观的车辆份额',lambda r:f"{r['hit']['missed_share']:.3%}")
    add('只认可新车停车证据时漏掉的车辆份额',lambda r:f"{r['park']['missed_share']:.3%}")
    for name,title in [('oracle_hit','命中片段完美恢复'),('oracle_stop','有停车片段完美恢复'),
                       ('oracle_queue','看见的队列内隐藏新车并集'),('B_geo_L','经验车距几何下界'),
                       ('B_position_L','位置统计下界'),('B_position_U','位置统计上界'),
                       ('B_position_LU','位置双边'),('B_position_increment','位置相对停走增量'),
                       ('H_position_LU','固定三分之一规则上再用位置双边')]:
        add(title,lambda r:f"{r['methods'][name]['net_mean']:+.7f}")
    add('位置区间实测覆盖',lambda r:f"{r['risk']['B_position']['coverage']:.3%}")
    add('位置双边损害的主要来源及全网代价',lambda r:
        ('方向错' if r['methods']['B_position_LU']['wrong_cost']>=r['methods']['B_position_LU']['overshoot_cost'] else '方向对但越界')+
        f" {max(r['methods']['B_position_LU'][k] for k in ('wrong_cost','overshoot_cost'))/r['qc']['n']:.7f}")
    lines.extend(['','## 范围与可识别性','',
        f"正式映射给出 {s['controllers']} 个控制器、{s['controlled']} 条唯一受控路、{len(s['unlit'])} 条无下游灯路、"
        f"{len(s['ambiguous'])} 条多控制器路，{s['switched']} 个峰时切换，周期 {s['min_cycle']}–{s['max_cycle']} 秒。"
        '三秒程序从同源文件及正式信号表双重核对。静态信号按 SUMO 1.19 逻辑复原，未记录逐秒实灯状态。'
        f"共隔离 {len(s['color_conflicts'])} 个程序相位连接灯色冲突，详见 mapping.json 的 color_conflicts。"
        '方向冲突时保留道路进入，排队需当前车道全部可能方向均红。切换两侧不完整的程序轮次只计入片段。',
        '','X 是同一正式抽车名单的进入子集，逐格验证 X≤Y。B=max(X,T) 是物理对照。分段加总严格还原 X。'
        '连续性、间距、可见放行都不证明整窗新增或容量。几何候选和所有经验区间均可能违约。'
        '只在唯一受控路上对 B 或 H 追加动作，未投影、未取整。理想下界只抬低估端。'
        f"训练全量稳定车头间距中位 {params['median']/100:.2f} m，保守间距 {params['h']/100:.2f} m，"
        f"前余量 {params['margin']/100:.2f} m。几何量每路窗最多采用一个区间。",
        '','## 物理约束与固定对照','','| 预测 | 验证 MAE | 测试 MAE |','|---|---:|---:|'])
    for m in ['T','nonnegative','B','H']:
        add(m,lambda r:f"{r['methods'][m]['after_mean']:.7f}")
    for title,methods in [('事后理想诊断',[k for k in result['test']['methods'] if k.startswith('oracle') or k in ('minT','minB','maxB')]),
                          ('有违约风险的动作',[k for k in result['test']['methods'] if k.startswith(('B_','H_'))])]:
        lines.extend(['','## '+title,'','| 方法 | 验证净降 | 测试净降 |','|---|---:|---:|'])
        for method in methods:
            add(method,lambda r:f"{r['methods'][method]['net_mean']:+.7f}")
    for split,r in result.items():
        z = r['methods']['B_position_LU']
        h = r['risk']['B_position']
        conc = r['concentration']
        lines.extend(['','## '+split,'',
            f"共 {r['qc']['n']:,} 点，X≥K 比例 {r['necessary']:.3%}，全命中 {r['rate']:.3%}。"
            f"有来车却无采样进入 {int(r['hit']['none']):,} 段，共 {int(r['hit']['missed']):,} 辆。"
            '全日完整周期、小时和试验期按采样种子分别统计，日期时段与最长串见 periods.csv。',
            '', '| 时段 | 种子 | 全命中 | 有完整周期的分母 | 无完整周期 |','|---|---:|---:|---:|---:|'])
        for p in r['period']:
            lines.append(f"| {p['period']} | {p['seed']} | {int(p['successes'])} | {int(p['n'])} | {int(p['empty'])} |")
        lines.extend(['',
            f"位置双边触发 {z['moved_mean']:.3%}，改善总量 {z['saved']:.1f}，损害 {z['harm']:.1f}。"
            f"区间平均宽 {h['mean_width']:.3f}，下界违约 {h['L_breach']:.3%}，上界违约 {h['U_breach']:.3%}。"
            f"逐日删除净降 [{z['loo_min']:+.7f}, {z['loo_max']:+.7f}]。"
            f"T≥20 全网贡献 {r['top']['contribution']:+.7f}，Y=0 贡献 {conc['zero_contribution']:+.7f}，"
            f"其余 {conc['nonzero_controlled']:+.7f}，正收益道路数 {conc['positive_roads']}，前十正收益份额 {conc['top10_positive']}。",
            '', '逐日净降为 '+ '，'.join(f"{d['date']} {d['net_mean']:+.7f}" for d in r['focus'])+'。'])
    lines.extend(['','## 未触发时的条件残差','',
        '在同频、同 T 和 X 档、训练流量层级及时间档内，比较有停车证据的远减近、G 正减零。'
        '仅取验证与测试每档两侧都至少 50 点的共同格，格间等权。表中是组内 Y−T 中位数差的均值。'
        '正值表示前组更容易低估的线索。样本不足及方向不一致保留，不能据此直接截断。','',
        '| 频率 | 特征 | 支持格／候选 | 验证差 | 测试差 | 同向份额 |','|---|---|---:|---:|---:|'])
    for r in matched:
        if r['mode']=='idle':
            lines.append(f"| {r['freq']} | {r['kind']} | {r['supported']}/{r['groups']} | {r['val_median_diff']} | {r['test_median_diff']} | {r['median_same_direction']} |")
    lines.extend(['','每个日块含零值与负预测。相同日期五采样共享物理真值，重叠窗和不同抽样均不能视作独立日期。'
                  '验证曾用于上游选轮，测试日已用于科研探索。区间只按训练日校准，测试不改规则。'
                  '不同 Oracle 的机会集合不同，不能直接相除。详见 [字段与重建](FIELDS.md) 和各 split 表。'])
    return '\n'.join(lines)

def report(folder):
    info = meta()
    manifest = read(product('inventory')/'inputs.json')
    params = read(product('spacing')/'parameters.json')
    require(not manifest['missing'],'missing inputs')
    results = {}
    for split in SPLITS[1:]:
        note(phase='summarize',split=split)
        results[split] = summarize(folder/split,split,info)
    matched = matches(sum((v.pop('resid') for v in results.values()),[]))
    table(folder/'matched.csv',matched)
    write(folder/'REPORT.md',overview(results,info,params,matched))
    attach(HERE/'FIELDS.md',folder/'FIELDS.md')
    for name in ('inputs.json','clock.npz','mapping.json','switches.csv'):
        attach(product('inventory')/name,folder/name)
    for name in ('parameters.json','training.npz'):
        attach(product('spacing')/name,folder/name)
    for f in FREQ:
        attach(product('fit',f)/'tables.npz',folder/'tables'/(f+'.npz'))
    attach(product('seal')/'seal.json',folder/'seal.json')
    write(folder/'BLOCKERS.md','# 可用性\n\n必需源均已通过验收。独立配置由压缩 FCD 内嵌配置核对。'
        '没有直接 TLS 逐秒日志，重建来源与正式表见 mapping.json。可选重复预测缺项见 inputs.json。\n\n'
        f"灯色冲突已置未知，不参与排队、放行和几何判定。周期长度已核对。{info['summary']['color_conflicts']}")
    counts = dict(days=0,obs=0,predictions=0)
    for date_row in manifest['blocks']:
        d,key = date_row['date'],date_row['key']
        dst = folder/'detail'/d
        day = product('extract',d)
        if not (dst/'physical.npz').exists():
            for name in ('physical.npz','qc.json','spacing.npz'):
                if (day/name).exists():
                    attach(day/name,dst/name)
            counts['days']+=1
        for stage,suffix in [('extract','.visible'),('extract','.score'),('features',''),('features','.geometry')]:
            path = key+suffix+'.npz'
            attach(product(stage,d)/path,dst/path)
        counts['obs']+=1
        if date_row['prediction']:
            src = product(date_row['split'],f"{date_row['freq']}_{date_row['seed']}")
            for k in ('coverage','periods'):
                attach(src/(key+'.'+k+'.npz'),dst/(key+'.'+k+'.npz'))
            attach(product('act',d)/(key+'.npz'),dst/(key+'.frozen.npz'))
            counts['predictions']+=1
    require(counts==dict(days=29,obs=260,predictions=180),counts)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for split,r in results.items():
        methods = ['local','cycle','motion','position']
        ax[0].plot(methods,[r['methods']['B_'+m+'_LU']['net_mean'] for m in methods],'o-',label=split)
        ax[1].plot(methods,[r['risk']['B_'+m]['coverage'] for m in methods],'o-',label=split)
    for a,line,title in zip(ax,[0,.9],['Network MAE reduction','Interval coverage on controlled roads']):
        a.set_title(title)
        a.axhline(line,color='gray',ls='--')
        a.legend()
    fig.savefig(folder/'gain.png',dpi=160)
    plt.close(fig)
    write(folder/'plan.json',read(OPS/'plan.json'))
    write(folder/'QC.json',dict(generation=folder.name,batch=BATCH,counts=counts,eligible=True,passed=False,
          delivery_verified=False,blockers=[],reference={k:v['qc'] for k,v in results.items()},
          seal=sha(folder/'seal.json'),per_day='detail/YYYY_MM_DD/qc.json',commit_receipt=str(OPS/'commit.json')))
    files = [dict(path=str(p.relative_to(folder)),bytes=p.stat().st_size,sha256=sha(p))
             for p in sorted(folder.rglob('*')) if p.is_file()]
    write(folder/'artifact_manifest.json',dict(batch=BATCH,generation=folder.name,files=files))

def delivery(folder):
    src = product('report')
    dst = DEST/src.name
    manifest = read(src/'artifact_manifest.json')
    size = sum(v['bytes'] for v in manifest['files'])
    require(shutil.disk_usage(ROOT).free>size*3+2**30 and os.statvfs(ROOT).f_favail>len(manifest['files'])*3,'checkout space')
    if not dst.exists():
        stage = dst.with_name('.'+dst.name+'-'+folder.name)
        note(phase='delivery',bytes=size,path=str(dst))
        deliver(src,stage)
        qc = read(stage/'QC.json')
        require(qc['eligible'] and not qc['blockers'],qc)
        write(stage/'QC.json',dict(qc,passed=True,delivery_verified=True))
        final = read(stage/'artifact_manifest.json')
        record = next(v for v in final['files'] if v['path']=='QC.json')
        record.update(bytes=(stage/'QC.json').stat().st_size,sha256=sha(stage/'QC.json'))
        write(stage/'artifact_manifest.json',final)
        verify_archive(stage,final['files'])
        stage.rename(dst)
    final = read(dst/'artifact_manifest.json')
    verify_archive(dst,final['files'])
    require({r['path']:r['sha256'] for r in final['files'] if r['path']!='QC.json'}==
            {r['path']:r['sha256'] for r in manifest['files'] if r['path']!='QC.json'} and
            read(dst/'QC.json')==dict(read(src/'QC.json'),passed=True,delivery_verified=True),dst)
    write(folder/'delivery.json',dict(path=str(dst),sha256=sha(dst/'artifact_manifest.json'),bytes=size))

def commit(folder):
    evidence = read(product('delivery')/'delivery.json')
    dst = Path(evidence['path'])
    require(dst==DEST/product('report').name and sha(dst/'artifact_manifest.json')==evidence['sha256']
            and read(dst/'QC.json')['passed'] and git('branch','--show-current')==BRANCH,dst)
    verify_archive(dst,read(dst/'artifact_manifest.json')['files'])
    rel = str(dst.relative_to(ROOT))
    names = sorted(str(p.relative_to(ROOT)) for p in dst.rglob('*') if p.is_file())
    require(all((ROOT/name).stat().st_size<=PART for name in names),'oversize')
    # Compress the verified files before taking the shared worktree's index lock.
    note(phase='writing verified blobs',files=len(names))
    expected = git('hash-object','-w','--no-filters','--stdin-paths',stdin='\n'.join(names)+'\n').splitlines()
    index_lock = ROOT/git('rev-parse','--git-path','index.lock')
    def wait_index(action):
        while index_lock.exists():
            note(phase='waiting for Git index',action=action,files=len(names))
            time.sleep(5)
        require(git('branch','--show-current')==BRANCH,BRANCH)
        note(phase=action,files=len(names))
    wait_index('staging verified delivery')
    git('add','-f','--',rel)
    index = git('ls-files','--stage','--',rel).splitlines()
    require([v.split('\t')[1] for v in index]==names,'staging scope')
    blobs = [i.split()[1] for i in index]
    require(blobs==expected
            and all(int(k)<=PART for k in git('cat-file','--batch-check=%(objectsize)',
                stdin='\n'.join(blobs)+'\n').splitlines()),'blob mismatch')
    if git('diff','--cached','--name-only','--',rel):
        wait_index('committing verified delivery')
        git('commit','--only','-m','Archive verified CPU2 signal bounds '+dst.name,'--',rel)
    head = git('log','-1','--format=%H','--',rel)
    require(head and not git('diff','HEAD','--',rel) and
            sorted(git('diff-tree','--no-commit-id','--name-only','-r',head).splitlines())==names,rel)
    receipt = dict(path=rel,commit=head,manifest=evidence['sha256'],files=len(names),at=now())
    write(OPS/'commit.json',receipt)
    write(folder/'commit.json',receipt)
