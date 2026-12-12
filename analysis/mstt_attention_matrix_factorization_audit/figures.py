"""All plots use captured or scored rows. No synthetic example heatmaps."""
from .artifacts import view as artifact_view,artifact
from .protocol import shared_ids
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from .common import FREQS,ALL,LAST,SV,CE,CL,NM,TK,TT,HY,UV,PC,FAMILIES


def save(fig,report,name):
    fig.savefig(report/'figures'/(name+'.png'),dpi=130,bbox_inches='tight')
    plt.close(fig)


def panel(title):
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    fig.suptitle(title)
    for ax,f in zip(axs.flat,FREQS):
        ax.set_title(f)
        ax.grid(alpha=.15)
    return fig,axs.flat


def plots(rows,rec,df,dec,freeze,swaps,sens,cost,report,root):
    (report/'figures').mkdir(exist_ok=True)
    for mode in ['singular','energy']:
        fig,axes=panel('Exact train + validation anchors | first 128 of 1406')
        for ax,f in zip(axes,FREQS):
            for view in ['A','minus_J','minus_column','minus_train']:
                curves=[x['sigma' if mode=='singular' else 'cumulative'][:128]
                        for x in rows['spectral_anchors'] if x['view']==view and x['uid'].startswith(f+'_')]
                ax.plot(range(1,129),np.mean(curves,axis=0),label=view)
            ax.set(xscale='log',xlabel='Rank',ylabel=mode)
            if mode=='singular':
                ax.set_yscale('log')
            ax.legend(fontsize=8)
        save(fig,report,mode)
    primary=freeze['parameters']
    grid=df[(df.split=='validation')&(df.sampling_seed==42)&df.candidate_id.isin(primary)].copy()
    grid['family']=grid.candidate_id.map(lambda x:primary[x]['family'])
    grid['budget']=grid.candidate_id.map(lambda x:primary[x]['dynamic_bytes']/1024 if primary[x]['family']==HY
                                         else primary[x]['order'][1])
    grid['delta']=grid.inflow-grid.native
    points=grid.groupby(['frequency','scope','family','budget','candidate_id']).mean(numeric_only=True).reset_index()
    fig,axes=panel('Validation seed 42 | last history | marker area = |inflow MAE change|')
    for ax,f in zip(axes,FREQS):
        data=points[(points.frequency==f)&(points.scope==LAST)]
        for fam,g in data.groupby('family'):
            ax.scatter(g.e_A,g.e_AV,s=10+400*g.delta.abs(),label=fam,alpha=.65)
        ax.set(xscale='log',yscale='log',xlabel='relative A error',ylabel='relative AV error')
    axes[1].legend(fontsize=7,bbox_to_anchor=(1,1))
    save(fig,report,'matrix_function')
    for name,methods,scope in [('last_budget',FAMILIES,LAST),('all_budget',FAMILIES,ALL),
          ('probability',[SV,CL,NM],LAST),('tails',[TK,TT],LAST)]:
        fig,axes=panel('Stratified validation seed 42 | '+scope)
        for ax,f in zip(axes,FREQS):
            data=points[(points.frequency==f)&(points.scope==scope)&points.family.isin(methods)]
            for fam,g in data.groupby('family'):
                ax.plot(g.budget,g.delta,'.-',label=fam)
            ax.set(xscale='log',yscale='symlog',xlabel='Rank / groups / K / modes / hybrid KiB',
                   ylabel='Inflow MAE change')
        axes[1].legend(fontsize=7,bbox_to_anchor=(1,1))
        save(fig,report,name)
    fig,axes=panel('Stratified validation seed 42 | residual correction, last history')
    for ax,f in zip(axes,FREQS):
        data=points[(points.frequency==f)&(points.scope==LAST)].set_index('candidate_id')
        for cid,g in data[data.family==HY].iterrows():
            low=data.loc[SV+'_'+str(primary[cid]['order'][1])]
            ax.scatter(g.budget,g.inflow-low.inflow)
            ax.annotate(cid.split('residual_')[1],(g.budget,g.inflow-low.inflow),fontsize=7)
        ax.set(xlabel='Factors and signed support (KiB)',ylabel='Hybrid minus low rank MAE')
    save(fig,report,'residual')
    fig,axes=panel('Stratified test | all history, matched ranks')
    for ax,f in zip(axes,FREQS):
        g=dec[(dec.frequency==f)&(dec.split=='test')&(dec.scope==ALL)].set_index('candidate_id')
        ids=[i for i in shared_ids(primary,freeze['matched'][f]) if i.startswith(UV)]
        for j,k in enumerate(ids):
            keys=[CE+'_'+k.split('_')[-1],k,k+'~constant',k+'~random1',k+'~random2']
            ax.plot(['independent','shared','constant','random 1','random 2'],g.loc[keys].e_AV,'o-',label=k)
        ax.legend()
        ax.set_ylabel('Relative AV error')
    save(fig,report,'shared')
    fig,axes=panel('Stratified test seed 42 | all history, coefficients relative to own')
    for ax,f in zip(axes,FREQS):
        g=swaps[(swaps.frequency==f)&(swaps.split=='test')&(swaps.scope==ALL)]
        for k,z in g.groupby('candidate_id'):
            ax.plot(['own','constant','period','day'],[0,*z.groupby('variant',sort=False).swap_own.mean()],'o-',label=k)
        ax.legend(fontsize=7)
        ax.set_ylabel('Paired MAE change')
    save(fig,report,'coefficients')
    fig,axes=panel('Stratified test seed 42 | signed inflow change (%)')
    for ax,f in zip(axes,FREQS):
        g=sens[(sens.frequency==f)&(sens.split=='test')].pivot(index='candidate_id',columns='scope',values='fraction')
        cols=[f'all_history_single_head/{i}' for i in range(4)]+[f'single_history_all_heads/{t}' for t in (0,5)]+[LAST,ALL]
        if g.empty or not g.reindex(columns=cols).notna().any().any():
            ax.text(.1,.5,'NO_ELIGIBLE_CANDIDATE / NA')
            continue
        z=g.reindex(columns=cols).to_numpy(dtype=float)*100
        ax.grid(False)
        image=ax.imshow(z,cmap='RdBu_r',vmin=-np.nanmax(np.abs(z)),vmax=np.nanmax(np.abs(z)),aspect='auto')
        ax.set_yticks(range(len(g)),g.index,fontsize=7)
        ax.set_xticks(range(8),['h0','h1','h2','h3','t0','t5','t11','all'])
        fig.colorbar(image,ax=ax)
    save(fig,report,'sensitivity')
    fig,axes=panel('Test | all-history inflow MAE by target-step observation stratum')
    import pandas as pd
    strata=pd.read_csv(report/'tables/intervention_by_stratum.csv')
    for ax,f in zip(axes,FREQS):
        subset=strata[(strata.frequency==f)&(strata.scope==ALL)&(strata.side=='final')&
                      (strata.split=='test')&strata.candidate_id.isin(['native',UV+'_16',CE+'_16'])]
        for key,g in subset.groupby('candidate_id'):
            labels=['snapshot_zero','snapshot_positive','obs_inflow_zero']
            ax.plot(['zero snapshots','positive snapshots','zero inflow'],g.set_index('stratum').reindex(labels).inflow,
                    'o-',label=key)
        ax.legend(fontsize=7)
    save(fig,report,'observation_strata')
    fig,axes=panel('Validation eligibility | 1 = representative, 0 = NO_ELIGIBLE_CANDIDATE')
    for ax,f in zip(axes,FREQS):
        selected={primary[k]['family'] for k in freeze['representatives'][f]}
        ax.barh(FAMILIES,[int(k in selected) for k in FAMILIES])
        ax.tick_params(axis='y',labelsize=7)
        ax.set_xlim(0,1)
    save(fig,report,'family_coverage')
    fig,ax=plt.subplots(figsize=(9,5))
    data=cost[(cost.frequency=='30min')&cost.candidate_id.isin(primary)]
    for fam in FAMILIES:
        g=data[data.candidate_id.map(lambda k:primary[k]['family']==fam)]
        ax.scatter(g.dynamic_bytes,g.construct*1000,label=fam)
    best=np.inf
    frontier=[]
    for _,r in data.sort_values(['dynamic_bytes','construct']).iterrows():
        if r.construct<best:
            best=r.construct
            frontier.append((r.dynamic_bytes,r.construct*1000))
    ax.plot(*zip(*frontier),'k--',lw=.8)
    ax.set(xscale='log',yscale='log',xlabel='Operator bytes (shared assets excluded)',
           ylabel='Median oracle construction (ms)',title='30min validation, t11 h0 | storage vs construction only')
    ax.legend(bbox_to_anchor=(1,1),fontsize=7)
    save(fig,report,'cost')
    for f in FREQS:
        chosen=[]
        for r in rec.values():
            if r['stage']=='discovery' and r['frequency']==f:
                files=artifact_view(r,root)
                chosen.extend(artifact(files,k) for k in sorted(files) if k.endswith('.npz'))
        if not chosen:
            raise ValueError(('missing representative plots',f))
        for order in ['','_sorted']:
            fig,axes=plt.subplots(len(chosen),3,figsize=(9,len(chosen)*2.4),layout='constrained')
            items=[]
            for path in chosen:
                with np.load(path) as z:
                    a,b=z['native'+order],z['approx'+order]
                    items.append((a,b,b-a))
                    np.savetxt(report/'figures'/(f+'_permutation.csv'),z['permutation'],fmt='%d')
            lo=min(0,min(x.min() for a,b,_ in items for x in (a,b)))
            hi=max(x.max() for a,b,_ in items for x in (a,b))
            limit=max(abs(e).max() for _,_,e in items)
            for row,(a,b,e),file in zip(axes,items,chosen):
                for ax,x in zip(row[:2],[a,b]):
                    im=ax.imshow(x,vmin=lo,vmax=hi,cmap='viridis')
                err=row[-1].imshow(e,cmap='RdBu_r',vmin=-limit,vmax=limit)
                row[0].set_ylabel(file.stem.split('morning_')[-1],fontsize=6)
            for ax,title in zip(axes[0],['A','Approximation','Approximation - A']):
                ax.set_title(title)
            fig.colorbar(im,ax=axes[:,:2],shrink=.35)
            fig.colorbar(err,ax=axes[:,2],shrink=.35)
            fig.suptitle(f+' validation morning, t11 h0 | 128 x 128 pooled | '+('train order' if order else 'node order'))
            save(fig,report,f+'_matrices'+order)
