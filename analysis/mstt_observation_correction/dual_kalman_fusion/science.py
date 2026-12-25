"""One physical day, state × (slot, road). The parent owns U,H,X,y,F,delta."""
import numpy as np

from experiment_archive import require
from ..kalman_io_bounds.science import digest, errors, fingerprints, lift, residual
from . import ARMS, FOCUS, GROUPS, MODES, N, PAIRS, STATES, TOL
from .sources import terms

STRATA = {"observed": ("00","01","10","11"), "DX": ("负","零","正"),
          "sign": ("同号","反号","含零"), "spread": ("0","(0,.01]","(.01,.1]","(.1,1]",">1"),
          "truth": ("0","1–4","5–19","≥20"), "A": ("低估","准确","高估")}
MOVES = ("向真值未越过","过冲","反向","原对移错","不动")
CELLS = tuple(i+o for i in "+=−" for o in "+=−")
PARTS = {"D": ("g","s"), "E": ("uI","vI","g","s")}
CASE = ("最大改善","最大损害","入好出坏","仅出有观测")
SIGNALS = ("Uerr","Aerr","delta","needed","net","features_hist","features_obs")
METRICS = ("I","O","four")


def pair_digest(a,b,y):
    e = a-y
    v = b-y
    return digest(abs(e)-abs(v),e*e-v*v)


def endpoint(u, delta, F=None):
    v = u.copy()
    v[:2] += delta
    if F is not None:
        v[0] = F
    return v


def sign_class(a,b):
    return np.select([(a==0)|(b==0), (a>0)==(b>0)], [2,0], 1)


def masked_sums(code, count, arrays):
    return {k: np.bincount(code, weights=v, minlength=count).tolist() for k,v in arrays.items()}


def gains(v):
    return dict(plus=np.maximum(v,0), minus=np.maximum(-v,0), net=v)


def at_index(key, edges, j):
    return dict(key=key, slot=11+j//1406, road=edges[j%1406], index=j)


class Day:
    def __init__(self, entry, edges, lock, inputs):
        self.key, self.edges, self.lock = entry["key"], edges, lock
        (u,h,x,y,F,di), parent = inputs
        self.u,self.h,self.x,self.y,self.F,self.di = u,h,x,y,F,di
        self.ref = parent
        self.sums, self.qc, self.tails, self.cases, self.hashes = {}, {}, {}, {}, {}
        self.saved, self.outputs, self.parts, self.panels = {}, {}, {}, {}
        require(lock["frequency"] == self.key[0] and self.key == parent["key"], self.key)
        self.hashes["inputs"] = parent["hashes"]["inputs"]
        for name, value in [("X",x),("y",y)]:
            require((value>=0).all() and np.array_equal(value,np.rint(value)), self.key)
            self.check(name+".conservation", residual(value), 0.)
        for j,st in enumerate(STATES):
            self.check("X<=y."+st, np.maximum(x[j]-y[j],0),0.)
        c = lock["constants"]
        self.a,self.b,self.p = c["alpha"],c["beta"],c["p"]
        self.z = ui,vi,uo,vo = terms(u,h,x,self.p)
        self.check("F", u[0]+self.a*ui+self.b*vi-F)
        self.check("delta", F-u[0]-di, 0.)
        self.do = do = self.a*uo+self.b*vo
        self.d = d = do-di
        w = lock["D"]["weight"]
        a,b,ao,bo = lock["E"]["q"]
        self.delta = dict(A=di,B=do,C=(di+do)/2,D=di+w*d,E=a*ui+b*vi+ao*uo+bo*vo)
        self.saved.update({k:v for k,v in self.delta.items() if k!="A"})
        self.DU,self.DH,self.DX = (v[0]-v[1] for v in (u,h,x))
        g,s = self.DU-self.DH, self.p*self.DH-self.DX
        self.check("g", uo-ui-g)
        self.check("s", vo-vi-s)
        self.g,self.s = self.a*g, self.b*s
        self.check("d", d-(self.g+self.s))
        self.parts["D"] = (w*self.g, w*self.s)
        self.parts["E"] = ((a+ao-self.a)*ui,(b+bo-self.b)*vi,ao*g,bo*s)
        self.e = F-y[0]
        self.layers = dict(observed=2*(x[0]>0)+(x[1]>0), DX=np.sign(self.DX).astype(int)+1,
                           sign=sign_class(di,do), spread=np.searchsorted([0,.01,.1,1],abs(d)),
                           truth=np.searchsorted([0,4,19],y[0]), A=np.sign(self.e).astype(int)+1)

    def check(self, k, err, atol=TOL, scale=None):
        v = abs(err)
        if v.ndim == 2:
            v = v.max(0)
        j = int(v.argmax())
        over = int((~(v <= (atol if scale is None else atol+2e-13*scale))).sum())
        self.qc[k] = dict(max=float(v[j]), over=over, mean=float(v.mean()), atol=atol,
                          **at_index(self.key,self.edges,j))
        require(not over, (k,self.qc[k]))

    def stat(self, key, value):
        self.sums[key] = float(np.sum(value))

    def measure(self, name, p):
        self.outputs[name] = p
        fp = self.hashes[name] = fingerprints(p,self.u,self.y)
        self.tails[name+".r"] = r = abs(residual(p))
        self.stat(name+".r",r)
        self.stat(name+".over",r>1e-4)
        e = p-self.y
        for k,v in errors(e).items():
            self.stat(name+"."+k,v)
        for j,st in enumerate(STATES):
            self.stat(name+".bias."+st,e[j])
            self.stat(name+".negative."+st,p[j]<0)
            self.stat(name+".below."+st,p[j]<self.x[j])
        if name in ("U","A","A-X4"):
            ref = name.replace("A","KIO")
            require(fp == self.ref["hashes"][ref], (name,self.key))
            for field in (*STATES,"I2","O2","four","mse","M","r"):
                require(abs(self.sums[name+"."+field]-self.ref["sums"][ref+"."+field])/N <= TOL,
                        (name,field,self.key))

    def score(self, a):
        delta = self.delta[a]
        raw = self.F if a=="A" or (a=="D" and self.lock["D"]["weight"]==0) else None
        p = endpoint(self.u,delta,raw)
        self.measure(a,p)
        self.check(a+".sync",p[:2]-self.u[:2]-delta)
        self.check(a+".stock",p[2:]-self.u[2:],0.)
        self.check(a+".net",p[0]-p[1]-self.DU)
        self.check(a+".balance",residual(p)-residual(self.u))
        b,d,rho,q = lift(p,self.x)
        name = a+"-X4"
        self.measure(name,q)
        self.hashes[name+".lift"] = digest(b,d,rho)
        if a=="A":
            require(fingerprints(b,self.u,self.y) == self.ref["hashes"]["KIO-X4.b"],self.key)
        self.check(name+".floor",np.minimum(q-self.x,0),0.)
        self.check(name+".balance",residual(q)-residual(p))
        self.check(name+".native",residual(q)-residual(self.u))
        change = abs(q-self.y)-abs(p-self.y)
        self.check(name+".flow",change[:2]+d[:2])
        self.check(name+".four",np.maximum(change.mean(0),0))
        self.stat(name+".worse_strict", change.mean(0)>0)
        self.stat(name+".active",d.sum(0)>0)
        for k,v in zip((*STATES,"start","end"),(*d,np.maximum(rho,0),np.maximum(-rho,0))):
            self.stat(name+".rate."+k,v>0)
            self.stat(name+".lift."+k,v)
        for j,k in enumerate(STATES[2:],2):
            self.stat(name+".comp."+k,abs(q[j]-self.y[j])-abs(b[j]-self.y[j]))

    def diagnostics(self):
        u,h,x,y,di,do,d,e = self.u,self.h,self.x,self.y,self.di,self.do,self.d,self.e
        for k,t,net in zip(("U","H","X"),(u,h,x),(self.DU,self.DH,self.DX)):
            gap = abs(net-(t[3]-t[2]))
            self.stat(k+".stock_gap",gap)
            self.stat(k+".stock_over",gap>1e-4)
            self.tails[k+".stock_gap"] = gap
        ui,vi,uo,vo = self.z
        for k,(a,b) in zip(SIGNALS,[(u[0]-y[0],u[1]-y[1]),(e,self.outputs["A"][1]-y[1]),
                                    (di,do),(d,-e),(self.g,self.s),(ui,uo),(vi,vo)]):
            for field,v in zip(("x","y","xx","yy","xy","ax","ay"),(a,b,a*a,b*b,a*b,abs(a),abs(b))):
                self.stat(k+"."+field,v)
        self.tails.update(d=d, abs_d=abs(d))
        valid = (d!=0)&(e!=0)
        hit = valid & ((d>0)!=(e>0))
        for k,v in dict(zero_d=d==0,zero_e=e==0,both_zero=(d==0)&(e==0),valid=valid,hit=hit,
                        hit_amp=abs(d[hit]),miss_amp=abs(d[valid&~hit]),hit_need=abs(e[hit]),
                        miss_need=abs(e[valid&~hit]),opposite=sign_class(self.g,self.s)==1,
                        slope=np.where(e==0,abs(d),np.sign(e)*d)).items():
            self.stat(k,v)
        for j,label in enumerate(STRATA["sign"]):
            self.stat("sign."+label,self.layers["sign"]==j)

    def movement(self, a):
        m = self.delta[a]-self.di
        terms_ = self.parts[a]
        e = self.e
        actual = self.outputs[a][0]-self.y[0]
        gain = abs(e)-abs(actual)
        sq = e*e-actual*actual
        self.check(a+".parts", m-sum(terms_))
        self.check(a+".mae", gain-(abs(e)-abs(e+m)))
        self.check(a+".mse", sq-(-2*e*m-m*m),scale=e*e+actual*actual)
        code = np.select([m==0,e==0,(m>0)==(e>0),abs(m)>abs(e)],[4,3,2,1],0)
        self.panels["moves.A"+a] = masked_sums(code,5,dict(n=None,**gains(gain),square=sq))
        cross = ((e>0)&(e+m<0)) | ((e<0)&(e+m>0)) | ((e==0)&(m!=0))
        coef = -np.sign(e)
        coef[cross] = (abs(e[cross])-abs((e+m)[cross]))/m[cross]
        total = np.zeros_like(m)
        magnitude = sum(abs(v) for v in terms_)
        cancel = (m==0)&(magnitude>0)
        self.stat(a+".cancel",cancel)
        self.stat(a+".cancel_size",magnitude[cancel])
        self.stat(a+".move",abs(m))
        for k,v in zip(PARTS[a],terms_):
            assigned = coef*v
            total += assigned
            for field,val in dict(mean=v,abs=abs(v),**gains(assigned)).items():
                self.stat(a+".part."+k+"."+field,val)
        self.check(a+".path",total-gain)

    def example(self, label, val, mask):
        if not mask.any():
            return
        i = int(np.where(mask,val,-np.inf).argmax())
        self.cases[label] = dict(**at_index(self.key,self.edges,i),value=float(val[i]),
            H=self.h[:,i].tolist(), X=self.x[:,i].tolist(), y=self.y[:,i].tolist(),
            delta={a:float(v[i]) for a,v in self.delta.items()},
            parts={a:[float(v[i]) for v in vs] for a,vs in self.parts.items()},
            outputs={a:p[:,i].tolist() for a,p in self.outputs.items()})

    def compare(self, pair, mode):
        a,b = [k+mode for k in pair]
        ref,alt = self.outputs[a],self.outputs[b]
        self.hashes[pair+mode] = pair_digest(ref,alt,self.y)
        if pair not in FOCUS:
            return
        left,right = abs(ref-self.y),abs(alt-self.y)
        gain = left-right
        i,o = gain[:2]
        ix = 1-np.sign(i).astype(int)
        ox = 1-np.sign(o).astype(int)
        self.panels["joint."+pair+mode] = masked_sums(3*ix+ox,9,dict(n=None,I=i,O=o))
        series = dict(n=None)
        for metric,j in zip(METRICS,[0,1,None]):
            v,w = (left[j],right[j]) if j is not None else (left.mean(0),right.mean(0))
            for field,value in dict(left=v,right=w,**gains(v-w)).items():
                series[metric+"."+field] = value
        for k,code in self.layers.items():
            self.panels[k+"."+pair+mode] = masked_sums(code,len(STRATA[k]),series)
        for key,(v,mask) in zip(CASE, [(i,i>0),(-i,i<0),(-o,(i>0)&(o<0)),(i,(i>0)&(self.layers["observed"]==1))]):
            self.example(pair+mode+"."+key,v,mask)

    def compute(self):
        self.measure("U",self.u)
        for a in GROUPS:
            self.score(a)
        self.diagnostics()
        for a in PARTS:
            self.movement(a)
        for pair in PAIRS:
            for mode in MODES:
                self.compare(pair,mode)
        require(set(self.outputs)=={"U",*ARMS}, self.key)
        return dict(key=self.key,n=N,sums=self.sums,hashes=self.hashes,qc=self.qc,panels=self.panels,cases=self.cases)

    def save(self, path, row):
        np.savez(path/"points.npz",**self.saved)
        row["offsets"] = {}
        with (path/"tails.f64").open("wb") as out:
            for k,v in self.tails.items():
                row["offsets"][k] = [out.tell()//8,v.size]
                v.astype("<f8",copy=False).tofile(out)


def readback(path, inputs, row, lock):
    (u,h,x,y,F,di), parent = inputs
    fp = row["hashes"]
    require(fp["inputs"] == parent["hashes"]["inputs"] and np.array_equal(F-u[0],di),path)
    c = lock["constants"]
    ui,vi,uo,vo = terms(u,h,x,c["p"])
    do = c["alpha"]*uo+c["beta"]*vo
    w = lock["D"]["weight"]
    a,b,ao,bo = lock["E"]["q"]
    expected = dict(B=do,C=(di+do)/2,D=di+w*(do-di),E=a*ui+b*vi+ao*uo+bo*vo)
    out = {}
    with np.load(path/"points.npz", allow_pickle=False) as data:
        require(set(data.files)==set(expected), path)
        for k in GROUPS:
            delta = di if k=="A" else data[k]
            if k!="A":
                require(np.array_equal(delta,expected[k]), (path,k))
            p = u.copy()
            p[0] = F if k=="A" or (k=="D" and w==0) else u[0]+delta
            p[1] = u[1]+delta
            out[k] = p
            q = np.maximum(p,x)
            v = q-p
            r = v[3]-v[2]-v[0]+v[1]
            require(digest(q,v,r)==fp[k+"-X4.lift"],k)
            q[2,r>0] += r[r>0]
            q[3,r<0] -= r[r<0]
            out[k+"-X4"] = q
    for name,v in out.items():
        require(fingerprints(v,u,y) == fp[name], (path,name))
    for pair in PAIRS:
        for mode in MODES:
            require(pair_digest(*(out[k+mode] for k in pair),y) == fp[pair+mode], (path,pair))
    return digest(y)
