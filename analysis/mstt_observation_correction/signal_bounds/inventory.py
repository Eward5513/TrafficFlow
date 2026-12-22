"""Pin the historical E and A archives, signal plans, physical dates and sampling lists."""
import csv
import gzip
import json
import hashlib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

from dataset.xuancheng26.simulation import build_tls_3s as tls
from .common import *

def canonical(doc):
    return hashlib.sha256(json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(',',':')).encode()).hexdigest()

def signals(folder, nodes):
    # The small source is needed whole by the official pure transformer and its topology check.
    original = (SRC/'xuancheng_tls_rebuilt.net.xml').read_text()
    model, audit = tls.transform(original)
    tls.validate_pair(original, model, audit)
    extra = tls.write_peak_additional((SRC/'night_peak.add.xml').read_text())
    sources = {}
    scratch = TMP/'network'/folder.name
    scratch.mkdir(parents=True, exist_ok=True)
    for name, data in [('xuancheng_tls_3s.net.xml',model),('night_peak_3s.add.xml',extra)]:
        source = next((p/name for p in (SRC,SIM,SIM/'road_network') if (p/name).is_file()), None)
        if source:
            require(data == source.read_text(), source)
        else:
            (scratch/name).write_text(data)
        sources[name] = dict(source=str(source or 'reconstructed'),sha256=sha(source or scratch/name))
    plan = read(TRAIN/'graph/m_signal_programs.json')
    net, add = ET.fromstring(model), ET.fromstring(extra)
    w = add.find('WAUT')
    wd = plan['wauts'][0]
    require(w.attrib == {k:wd[k] for k in w.attrib} and w.get('refTime') == w.get('startProg') == '0'
            and [i.attrib for i in w] == wd['switches'] == [dict(time='54900',to='1'),dict(time='75000',to='0')]
            and [i.attrib for i in add.findall('wautJunction')] == wd['junctions']
            and all(set(v)=={'junctionID','wautID'} for v in wd['junctions']), 'WAUT')
    switched = set(plan['waut_junctions'])
    programs = {}
    for rec in plan['net_tl_logics']:
        key = (rec['id'],rec['programID'])
        programs[key] = [(int(p['duration']),p['state']) for p in rec['phases']]
        require(rec['type']=='static' and int(rec['offset'])==0, key)
    derived = {(l.get('id'),l.get('programID')):[(int(p.get('duration')),p.get('state')) for p in l]
               for l in net.findall('tlLogic')}
    require(derived.keys()==programs.keys(),'program identities')
    conflicts = []
    for key,seq in programs.items():
        require(len(seq)==len(derived[key]),key)
        for ph,((dt,state),(dt2,other)) in enumerate(zip(seq,derived[key])):
            require(dt==dt2 and len(state)==len(other),(key,ph,'cycle mismatch'))
            for link,(a,b) in enumerate(zip(state,other)):
                if a!=b:
                    require(key[0]=='34180200000215' and link==0 and ph in (2,6) and (a,b)==('G','r'),
                            (key,ph,link,a,b))
                    conflicts.append(dict(tls=key[0],program=key[1],phase=ph,link=link,
                                          graph=a,derived=b,used='?'))
            seq[ph] = (dt,''.join(a if a==b else '?' for a,b in zip(state,other)))
    require(switched == {k[0] for k in programs if k[1]=='1'} == {j['junctionID'] for j in wd['junctions']}, 'peak ids')
    require(not net.findall('.//stopOffset') and not net.findall('.//lane[@endOffset]'), 'stop lines')
    edges = [n['edge_id'] for n in nodes]
    edgeindex = {e:i for i,e in enumerate(edges)}
    connections, links = defaultdict(list), defaultdict(set)
    actual = Counter()
    for c in net.findall('connection'):
        x = c.attrib
        if x['from'] not in edgeindex:
            continue
        connections[x['from'],x['fromLane']].append(x)
        if 'tl' in x:
            links[x['from']].add(x['tl'])
            actual[tuple(x.get(k,'') for k in ('from','to','fromLane','toLane','via','tl','linkIndex','dir'))] += 1
    expected = Counter(tuple(r[k] for k in ('incoming_edge_id','outgoing_edge_id','from_lane','to_lane',
                       'via_lane_id','tls_id','link_index','dir'))
                       for r in records(TRAIN/'graph/m_signal_connections.csv') if r['connection_level']=='real')
    require(actual==expected, ('controlled links',list((actual-expected).items())[:3],list((expected-actual).items())[:3]))
    ids = [i for i,e in enumerate(edges) if len(links[e])==1]
    controlled = {edges[i]:j for j,i in enumerate(ids)}
    lanes, lines, internal = [], [], []
    for e in net.findall('edge'):
        edge = e.get('id')
        if edge.startswith(':') or e.get('function')=='internal':
            internal.extend(l.get('id') for l in e.findall('lane'))
            continue
        i = edgeindex[edge]
        require(len(e.findall('lane'))==int(nodes[i]['num_lanes']), edge)
        for l in e.findall('lane'):
            k = l.get('id')
            length = float(l.get('length'))
            require(abs(length-float(nodes[i]['length'])) < .02, k)
            cons = connections[edge,l.get('index')]
            tl = next(iter(links[edge])) if edge in controlled else ''
            unique = len(cons)==1 and 'tl' in cons[0]
            def colors(prog):
                seq = ''
                for duration, state in programs[tl,prog]:
                    opts = {state[int(c['linkIndex'])].lower() if 'tl' in c else '?' for c in cons}
                    seq += (next(iter(opts)) if len(opts)==1 else '?') * duration
                return seq
            base = colors('0') if tl else '?'
            peak = colors('1') if tl in switched else base
            lanes.append(dict(id=k,edge=i,length_m=length,stop_line=l.get('shape').split()[-1],
                              connections=cons, unique_direction=unique, base=base, peak=peak))
            lines.append(f'{k} {i} {controlled.get(edge,-1)} {round(length*100)} {int(unique)} {base} {peak}')
    require(set(edges)=={e.get('id') for e in net.findall('edge') if e.get('id') not in ('',None)
                          and not e.get('id').startswith(':') and e.get('function')!='internal'}, 'network edges')
    (folder/'lanes.txt').write_text('\n'.join(lines+[f'{k} -1 -1 0 0 ? ?' for k in internal])+'\n')
    pieces, cycles, switches = [], [], []
    for j,i in enumerate(ids):
        tl = next(iter(links[edges[i]]))
        regimes = [(0,54900,'0'),(54900,75000,'1'),(75000,86400,'0')] if tl in switched else [(0,86400,'0')]
        for lo,hi,program in regimes:
            phases = programs[tl,program]
            length = sum(v for v,_ in phases)
            if lo:
                for second in (lo-1,lo,lo+1):
                    pid = program if second>=lo else str(1-int(program))
                    ends = np.cumsum([v for v,_ in programs[tl,pid]])
                    offset = second % int(ends[-1])
                    ph = int(np.searchsorted(ends,offset,'right'))
                    switches.append(dict(tls=tl,second=second,program=pid,offset=offset,phase=ph,
                                         state=programs[tl,pid][ph][1]))
            for start in range(lo-lo%length,hi,length):
                a,b = max(lo,start),min(hi,start+length)
                c = len(cycles)
                cycles.append((j,a,b,start,length,int(program),int(b-a==length)))
                for s in range(a//300,(b-1)//300+1):
                    u,v = max(a,s*300),min(b,(s+1)*300)
                    pieces.append((s,j,u,v,c,v-u,int(u!=start),int(v!=start+length)))
    fr = np.array(sorted(pieces),dtype='i4')
    cy = np.array(cycles,dtype='i4')
    index = fr[:,0]*len(ids)+fr[:,1]
    require(np.all(fr[:,5]>0) and np.all(np.bincount(index,weights=fr[:,5])==300)
            and np.all(np.where(index[1:]==index[:-1],fr[1:,2]==fr[:-1,3],
                                (fr[1:,2]%300==0)&(fr[:-1,3]%300==0))), 'partition')
    save(folder/'clock.npz',fr=fr,cy=cy,ids=np.array(ids))
    fr.tofile(folder/'fragments.bin')
    table(folder/'switches.csv',list({(x['tls'],x['second']):x for x in switches}.values()))
    lengths = [sum(t for t,_ in p) for p in programs.values()]
    summary = dict(sources=sources, color_conflicts=conflicts,controllers=len({k[0] for k in programs}),programs=len(programs),
                   min_cycle=min(lengths),max_cycle=max(lengths),switched=len(switched),
                   controlled=len(ids),unlit=[e for e in edges if not links[e]],
                   ambiguous=[e for e in edges if len(links[e])>1],
                   shared_lanes=sum(len(l['connections'])>1 for l in lanes if l['edge'] in ids),
                   mixed=[e for e in controlled if any('tl' not in c for l in lanes if edges[l['edge']]==e for c in l['connections'])],
                   cycles=len(cycles), fragments=len(fr), complete=int(cy[:,6].sum()))
    write(folder/'mapping.json',dict(edges=edges,ids=ids,lanes=lanes,summary=summary,
                                    programs=plan['net_tl_logics'],waut=wd))
    return summary

def inventory(folder):
    days = dates()
    require(days=={k:[f'2023_04_{d:02d}' for d in r if d!=9] for k,r in
                    zip(SPLITS,(range(1,22),range(22,26),range(26,31)))},days)
    cal = {r['date']:int(r['arranged_rest']) for r in records(CAL)}
    require(cal['2023_04_23']==0 and cal['2023_04_05']==cal['2023_04_29']==1,cal)
    shared = TRAIN/'shared'
    nodes = list(records(shared/'node_mapping.csv'))
    edges = [r['edge_id'] for r in nodes]
    require(len(set(edges))==len(nodes)==N and [int(n['node_index']) for n in nodes]==list(range(N)), 'node order')
    with np.load(TRAIN/'graph/r_graph.npz') as g:
        require(g['edge_ids'].tolist()==edges, 'r_graph')
    files, missing, optional = {}, [], []
    def record(p, hashed=False, required=True):
        p = Path(p)
        if not p.is_file() or not p.stat().st_size:
            (missing if required else optional).append(str(p))
            return
        stat = p.stat()
        files[str(p)] = dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
        if hashed:
            files[str(p)]['sha256'] = sha(p)
    old = read(OLD/'manifest.json')
    def bound(p):
        key = str(p.relative_to(OLD))
        p = archived(p)
        record(p,True)
        require(old[key]==[p.stat().st_size,files[str(p)]['sha256']],p)
        return read(p)
    batch = bound(OLD/'batch.json')
    qc = bound(OLD/'QC.json')
    require(not qc['blockers'] and qc['batch']==batch['batch']==OLD.name and qc['audited']==list(FREQ),qc)
    for p in (archived(OLD/'manifest.json'),CAL,shared/'node_mapping.csv',shared/'split_manifest.json',
              shared/'physical_definition.json',TRAIN/'graph/m_signal_connections.csv',TRAIN/'graph/m_signal_programs.json',
              SRC/'xuancheng_tls_rebuilt.net.xml',SRC/'night_peak.add.xml'):
        record(p,True)
    definition = read(shared/'physical_definition.json')
    require(definition['physical_definition_version']==VERSION,VERSION)
    sources, vehicle, blocks, physical, windows = {}, {}, [], {}, {}
    for f in FREQ:
        info = batch['data'][f]
        require(info['edges']==edges and info['days']==days and info['split_manifest_sha256']==sha(shared/'split_manifest.json'),f)
        ds = TRAIN/'datasets'/dataset(f)
        for rel in ['dataset_manifest.json','penetration_schedule.json','shared/state_normalization.json',
                    'audit/stage_vehicles.json','audit/release.json','all_sp_c_ready.json','all_sp_c_normalization.json']:
            record(ds/rel,True)
        m = read(ds/'dataset_manifest.json')
        sched = read(ds/'penetration_schedule.json')
        schedule = canonical({k:v for k,v in sched.items() if k!='schedule_sha256'})
        require(m['dataset_id']==sched['dataset_id']==dataset(f) and m['sampling_seeds']==list(SEEDS)
                and m['schedule_seed']==42 and m['observation_keys']==[RATE] and m['dataset_status']=='ready'
                and m['physical_definition_version']==VERSION and m['definition_sha256']==canonical(definition)
                and m['schedule_sha256']==sched['schedule_sha256']==schedule
                and info['state_normalization_sha256']==sha(ds/'shared/state_normalization.json')
                and not read(ds/'audit/release.json')['failures'] and read(ds/'all_sp_c_ready.json')['status']=='ready',f)
        weights = bound(OLD/f/'weights.json')
        for part,archive in bound(OLD/f/'data.json').items():
            side = 'train' if part=='train' else part[:-2]
            seed = 42 if side=='train' else int(part[-2:])
            for item in archive['sources']:
                if item['path'].endswith('/all_sp_c.npz'):
                    d = Path(item['path']).parent.name
                    path = paths(f,seed,d,side)[3]/'all_sp_c.npz'
                    require(item['path'].endswith('/'+str(path.relative_to(dr.data_root()))),path)
                    windows[str(path)] = item
        sources[f] = {}
        for role,item in [('E',batch['controls'][f]),('A',batch['jobs']['A_'+f])]:
            cfg = item['config']
            run = item['run_id']
            exp = EXPERIMENT if role=='E' else 'timee_history_prior_v1'
            rel = f'xuancheng26/training_results_3s/datasets/{dataset(f)}/physical_{VERSION}/MSTT/in_all_sp_c__out_all/{RATE}/{exp}/seed_42/{run}'
            rel = str(dr.resolve_training(dr.output_root()/rel, item['relative_path']).relative_to(dr.output_root()))
            require(cfg['dataset_id']==dataset(f) and cfg['experiment_id']==exp and cfg['model_seed']==42
                    and cfg['train_sampling_seed']==42 and item['relative_path']==rel and weights[role]['run_id']==run
                    and (role!='E' or (run==RUNS[f] and weights[role]['sha256']==item['sha256']
                         and cfg['schedule_sha256']==schedule and cfg['physical_definition_version']==VERSION
                         and cfg['time_layout']=='tod_jointhour' and cfg['conservation_mode']=='projected')),(f,role))
            runpath = dr.output_root()/rel
            sources[f][role] = dict(run_id=run,path=rel,sha256=weights[role]['sha256'])
            for split in SPLITS[1:]:
                for seed in SEEDS:
                    p = runpath/'predictions'/f'seed_{seed}'/(split+'.npz')
                    record(p,required=False)
                    if p.exists():
                        q = p.with_suffix('.identity.json')
                        record(q,True)
                        ident = read(q)
                        require(ident['checkpoint_sha256']==weights[role]['sha256'] and ident['run_id']==run
                                and ident['checkpoint_role']=='inflow' and ident['split']==split and ident['seed']==seed
                                and ident['sample_count']==W*len(days[split]),q)
        for row in read(ds/'audit/stage_vehicles.json')['rows']:
            require(row['ok'],row['date'])
            for g in row['groups']:
                if g['dataset_id']==dataset(f):
                    vehicle[tag(f,g['sampling_seed'],row['date'])] = g['sha256']
    for split, dates_ in days.items():
        for date in dates_:
            p = fcd(date)
            root = p.parent
            trip = root/f'tripinfo_{date}.xml.gz'
            route = SIM/'trip_data/refined'/f'refined_routes_{date}.rou.xml'
            for path in [p,trip,route,root/'day_result.json',root/'sumo.log',TRAIN/f'full_flow/r-level/{date}/event_breakdown.json']:
                record(path,path.name.endswith(('.json','.log')))
            for k in STATES:
                record(TRAIN/f'full_flow/r-level/{date}/{k}.csv',True)
            if p.exists() and route.exists():
                a = read(root/'day_result.json')
                require(a['status']=='SUCCESS' and a['date']==date.replace('_','-') and a['statistics']['loaded_net']
                        and a['statistics']['loaded_additional'] and Path(a['net']).name in
                        ('xuancheng_tls_tmp.net.xml','xuancheng_tls_3s.net.xml') and Path(a['additional']).name=='night_peak_3s.add.xml'
                        and Path(a['route']).name==route.name and float(a['statistics']['end'])==86400
                        and (p.suffix!='.gz' or a['fcd_bytes']==p.stat().st_size),date)
                with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as file:
                    head = file.read(8192).split('-->')[0]
                log = (root/'sumo.log').read_text()
                require('Version 1.19.0' in head and all(a[k] in head for k in ('net','additional','route'))
                        and all(a[k] in log for k in ('net','additional'))
                        and all(f'<{k} value="{v}"' in head for k,v in [('begin',0),('end',86400),('step-length',1),
                               ('device.fcd.period',1),('seed',42)]),date)
                with route.open('rb') as file:
                    types = {}
                    for ev,e in ET.iterparse(file,events=['start']):
                        if e.tag in ('trip','vehicle'):
                            break
                        if e.tag=='vType':
                            types[e.get('id')] = [float(e.get('length')),float(e.get('minGap'))]
                require(types=={'passenger':[5.,2.5],'freight':[7.1,2.5]}, types)
                physical[date] = dict(path=str(p),types=types,rebinding=a['fcd'],simulation=a,
                     alternate_bytes=p.with_suffix('').stat().st_size if p.suffix=='.gz' and p.with_suffix('').exists() else None,
                     configuration=head.split('<configuration',1)[-1],daytype=cal[date])
            for f, seed in groups(split):
                key = tag(f,seed,date)
                ids,part,speed,win = paths(f,seed,date,split)
                record(ids,True)
                for ch in STATES:
                    record(part/(ch+'.csv'),True)
                record(speed)
                record(win/'day_identity.json',True)
                record(win/'all_sp_c.npz')
                p_win = str(win/'all_sp_c.npz')
                if p_win in files:
                    require(files[p_win]['bytes']==windows[p_win]['size'],p_win)
                    files[p_win]['sha256']=windows[p_win]['sha256']
                if ids.exists() and (win/'day_identity.json').exists():
                    identity = read(win/'day_identity.json')
                    need = dict(date=date,split=split,dataset_id=dataset(f),sampling_seed=seed,observation_key=RATE,
                                physical_definition_version=VERSION,node_order_sha256=sha(shared/'node_mapping.csv'),
                                schedule_sha256=batch['controls'][f]['config']['schedule_sha256'],
                                vehicle_list_sha256=vehicle[key],definition_sha256=canonical(definition))
                    require(all(identity.get(k)==v for k,v in need.items()) and files[str(ids)]['sha256']==vehicle[key],key)
                if split!='train':
                    z = block(f,seed,date,split)
                    record(z)
                    if z.exists():
                        require(z.stat().st_size==old[f'{f}/{split}_{date}_{seed}.npz'][0],z)
                        files[str(z)]['expected_sha256']=old[f'{f}/{split}_{date}_{seed}.npz'][1]
                blocks.append(dict(key=key,freq=f,split=split,date=date,seed=seed,prediction=split!='train',vehicle_sha256=vehicle[key]))
    evidence = dict(days=days,physical=physical,blocks=blocks,sources=sources,files=files,missing=missing,optional=optional,
                    recovery='按清单相对后缀从同源归档恢复，XML 可用同日原始明文，旧预测用原批清单校验。独立 sumocfg 用 FCD 内嵌配置替代。')
    write(folder/'inputs.json',evidence)
    require(not missing and len(blocks)==260 and sum(r['prediction'] for r in blocks)==180,missing)
    note(phase='inputs',days=len(physical),blocks=len(blocks),missing=missing,optional=optional)
    summary = signals(folder,nodes)
    note(phase='signals',**{k:v for k,v in summary.items() if isinstance(v,int)})
    subprocess.run(['g++','-O3','-std=c++17','-Wall','-Wextra',str(HERE/'scan.cpp'),'-lz','-o',str(folder/'scan')],check=True)
