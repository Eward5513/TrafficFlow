"""Declared contrasts, full-resolution point evidence and paired comparisons."""
import numpy as np

from MSTT.fusion4.protocol import DAYS, SEEDS, ROLES, digest, product, progress, read, record, require
from analysis.mstt_timee_as_fusion4.protocol import pack
from .audit import TIE, block_values, paired
from .metrics import dimensions, physical

CORE = ("0","0_cal","A","A_cal","3_cal","3_old","3_alpha")
POST = ("","_R2","_Qbound","_bound")
LEVELS = ("U","L","H","C0","C1","C2","C3")
PARTITIONS = (("zero","miss","seen"),("zero","positive"),("L","H"),LEVELS[3:])
ANCHORS = {"30min":(2.443383252,2.387951471,2.380516586),
           "1h":(2.439955291,2.419584877,2.414321915),
           "2h":(2.409413702,2.368388242,2.366074029),
           "day":(2.354814982,2.281067753,2.279208294)}


def methods(z):
    def spec(group,src,swap="",omit=False,alpha=.5):
        if src=="old":
            c,k,w = z["historical"]["kalman"]
        else:
            c = z["c"]
            k,w = z["gains"][src] if src in ("0","A") else z["fits"][src[0]]["U"]["full"]["gains"]
        require(0<=k<=8 and 0<=w<=1 and 0<=alpha<=1 and 0<=c<=1,src)
        return dict(model=group,source=src,swap=swap,omit=omit,alpha=alpha,c=c,K=k,lam=w)
    return {"0":spec("0","0"),"0_cal":spec("0","0_cal"),"A":spec("A","A"),"A_cal":spec("A","A_cal"),
            "A_init":spec("A","0"),"A_parent":spec("0","A"),
            **{"A_back"+k:spec("A","A",k) for k in ("H","L","HL")},"A_omit":spec("A","A",omit=True),
            "3_cal":spec("0","3_cal",omit=True),"T_old":spec("0","old",omit=True,alpha=0.),
            "3_old":spec("0","old",omit=True),"3_alpha":spec("0","old",omit=True,alpha=z["historical"]["alpha"]),
            "old":spec("0","old")}


def slices(x,y,cls,split):
    low = cls<2
    yield "U",np.ones_like(x,bool)
    for name,mask in (("L",low),("H",~low),*((f"C{i}",cls==i) for i in range(4))):
        yield name,np.broadcast_to(mask,x.shape)
    for label,points in (("zero",y==0),("positive",y>0),("miss",(x==0)&(y>0)),("seen",x>0)):
        yield label,points
        for name,mask in (("L",low),("H",~low),("C0",cls==0),("C1",cls==1)):
            yield name+"_"+label,points&mask
    yield "C3small",(cls==3)&(x<5)
    yield "C3large",(cls==3)&(x>=5)
    index = np.arange(len(x))//277%len(DAYS[split])
    for i,day in enumerate(DAYS[split]):
        yield day,np.broadcast_to((index==i)[:,None],x.shape)
        yield day+"_C3",(index==i)[:,None]&(cls==3)


def measure(p,x,y,n):
    e = p-y
    a = abs(e)
    below = p<x
    require(e.size and np.isfinite(e).all(),"invalid slice")
    return dict(n=int(e.size),share=e.size/n,mae=a.mean(),contribution=a.sum()/n,bias=e.mean(),
                rmse=np.sqrt(np.mean(e*e)),volume=e.sum(),prediction=p.mean(),
                under=(e<0).mean(),over=(e>0).mean(),under10=(e<=-10).mean(),over10=(e>=10).mean(),
                big10=(a>=10).mean(),tail=np.percentile(a,[90,99]).tolist(),negative=(p<0).mean(),
                below=below.mean(),gap=np.maximum(x-p,0).mean())


def compare(plan,b,split):
    result = {}
    for l,r in plan["primary"]+plan["secondary"]:
        for suffix in ("","_R2"):
            a = b[l if l=="0_T" else l+suffix]
            v = paired(a,b[r+suffix],split)
            v.update(left=a.mean(),right=b[r+suffix].mean(),denominator=a.mean())
            result[l+"-"+r+suffix] = v
    return result


def analyze(s,out,split,z,loaded,old=None):
    data,x,y,cls,roads,slots,proof = loaded
    f = s["frequency"]
    high = cls>=2
    beta = z["historical"]["beta"]
    require(z["methods"]==methods(z) and tuple(s["plan"]["post"])==POST and np.all((x>=0)&(x<=y))
            and np.isfinite(y).all() and roads.dtype.kind=="U" and len(set(roads))==1406,f)
    out.mkdir(exist_ok=True)
    record(out/"alignment.json",proof)
    pack(out/"axes.npz",x=x,y=y,cls=cls,road_id=roads,slot=slots,days=DAYS[split],seeds=SEEDS,
         axis="seed,day,slot (flattened),road",source_axis="window,road,[final,raw],[in,out,start,end]")
    shrink = np.where((x==0)&~high,np.take(beta,np.minimum(cls,1)),1.)
    blocks,physics,metrics,dims,cancel = {},{}, {},{},{}
    groups = dict(slices(x,y,cls,split))
    require(all(m.any() for m in groups.values()),"empty group")
    def report(key,p,scope=None,full=True):
        blocks[key] = block_values(p-y,split)
        if scope is not None:
            blocks[key] = abs((p-y)[:,scope]).reshape(5,len(DAYS[split]),-1).mean(2).T
        if not full:
            return
        values = metrics[key] = {}
        for label,mask in groups.items():
            if scope is not None:
                mask = mask&scope
                if not mask.any():
                    continue
            values[label] = measure(p[mask],x[mask],y[mask],y.size)
        require(abs(blocks[key].mean()-values["U"]["mae"])<TIE,key)
        for part in PARTITIONS:
            require(abs(sum(values[k]["contribution"] for k in part if k in values)
                        -values["U"]["contribution"])<TIE,(key,part))
        if key in CORE or key.removesuffix("_R2") in CORE or scope is not None:
            axis = np.ones(1406,bool) if scope is None else scope
            for dim,d in zip(("roads","hours","days"),dimensions(p,y,slots,axis)):
                dims[key+"_"+dim] = d
    def physics_rows(key,a,projected=False):
        cells = physics[key] = {}
        for name in LEVELS:
            ix = groups[name][0]
            cells[name] = physical(a[:,ix].reshape(-1,4),x[:,ix].ravel())
        if projected:
            require(cells["U"]["maximum"]<1e-3,key)
    for g in "0A":
        require(all(proof[g+str(i)]["gains"]==z["gains"][g] for i in SEEDS),g)
        for k in ROLES:
            pair = data[g][k]
            report(g+"_"+k,pair[...,0,0].astype(float),high if k=="H" else ~high if k=="L" else None)
            for j,suffix in enumerate(("","_raw")):
                physics_rows(g+"_"+k+suffix,pair[...,j,:].astype(float),j==0)
        for key in ("C0_zero","C0_miss","C0_seen","C1_zero","C1_miss","C1_seen","L"):
            ix = groups[key]
            t,l = (data[g][k][...,0,0][ix].astype(float) for k in "TL")
            et,el = t-y[ix],l-y[ix]
            cancel[g+"_"+key] = dict(n=len(t),T=t.mean(),L=l.mean(),negative=(l<0).mean(),
                signs=((t>0)&(l<0)).mean(),bracket=(et*el<0).mean(),
                triangle=(.5*(abs(et)+abs(el))-abs(.5*(et+el))).mean())
    for k in "TR":
        require(np.array_equal(data["0"][k],data["A"][k]),(f,split,k))
    for name,m in z["methods"].items():
        t,r,h,l = (data["0" if k in m["swap"] else m["model"]][k][...,0,:].astype(float) for k in ROLES)
        p4 = t+m["alpha"]*(np.where(high[None,:,None],h,t if m["omit"] else l)-t)
        p = p4[...,0]
        prior = r[...,0]+m["K"]*(x-(1-m["c"])*r[...,0])
        q = (1-m["lam"])*p+m["lam"]*prior
        full = name in CORE
        if full:
            progress("all",phase="point evidence",split=split,method=name)
            report(name+"_P",p)
            report(name+"_Z",prior)
            physics_rows(name+"_P",p4,True)
            pack(out/(name+".npz"),P=p,Z=prior,Q=q,R2=q*shrink,frequency=f,split=split,
                 seed=SEEDS,epoch=z["selected"]["A"]["epochs"]["I"] if m["model"]=="A" else 0)
        for suffix,pred in zip(POST,(q,q*shrink,np.maximum(x,q),np.maximum(x,q*shrink))):
            key = name+suffix
            report(key,pred,full=full and suffix in ("","_R2"))
            if full:
                states = p4.copy()
                states[...,0] = pred
                physics_rows(key,states)
    for g in "0A":
        if split=="validation":
            path = product(s,"A_training")/("validation.json" if g=="A" else "epoch_zero.json")
        else:
            path = product(s,"A_test" if g=="A" else "origin")/"test.json"
        results = read(path)
        require(abs(blocks[g].mean()-results["I"])<TIE and
                abs(blocks[g].mean(0).std(ddof=1)-results["I_std"])<TIE,path)
    require(np.array_equal(blocks["A_backHL"],blocks["A_parent"]),"both parents")
    checks = {}
    if old:
        with np.load(old/"blocks.npz") as original:
            for name in (*z["methods"],"0_T","0_R"):
                for suffix in POST if name in z["methods"] else ("",):
                    key = name+suffix
                    checks[key] = float(abs(blocks[key]-original[key]).max())
                    require(checks[key]<TIE,(key,checks[key]))
    if split=="test":
        for key,ref in zip(("0_T","3_alpha","3_alpha_R2"),ANCHORS[f]):
            checks[key+"_anchor"] = float(blocks[key].mean()-ref)
            require(abs(checks[key+"_anchor"])<2e-5,(f,key,ref,blocks[key].mean()))
    pairs = compare(s["plan"],blocks,split)
    rows = {}
    for left,right in s["plan"]["primary"]+[["0","A"],["3_cal","0_cal"],["3_cal","A_cal"]]:
        for post in ("","_R2"):
            u,v = left+post,right+post
            dr = (dims[u+"_roads"][:,2]-dims[v+"_roads"][:,2])/len(y)
            dh = (dims[u+"_hours"][:,2]-dims[v+"_hours"][:,2])/dims[u+"_hours"][:,0]
            key = left+"-"+right+post
            rows[key] = dict(improved=int((dr>TIE).sum()),degraded=int((dr< -TIE).sum()),
                             tied=int((abs(dr)<=TIE).sum()),worst=str(roads[dr.argmin()]),minimum=dr.min(),
                             hours=dh.tolist(),worst_hour=int(dh.argmin()),best_hour=int(dh.argmax()))
            require(abs(dr.mean()-pairs[key]["mean"])<TIE,key)
    pack(out/"blocks.npz",**blocks)
    pack(out/"dimensions.npz",**dims)
    record(out/"statistics.json",dict(cells=metrics,physics=physics,cancellation=cancel,roads=rows))
    record(out/"pairs.json",pairs)
    record(out/"checks.json",checks)
    result = {k:float(v.mean()) for k,v in blocks.items()}
    record(out/"results.json",result)
    return result
