// No fast-math. All objectives, contrasts and sufficient statistics use binary64.
#include <algorithm>
#include <cmath>
#include <vector>

using std::abs;
using std::max;
using std::min;
struct Pair { double x, w; };

// Lower weighted median, with a three-way split for atoms.
extern "C" void line(int n, const double *y, const double *d, double fallback, double *out) {
    std::vector<Pair> v;
    v.reserve(n);
    double mass=0, a=0, b=0, loss=0;
    for (int i=0; i<n; i++) {
        a+=abs(y[i]); b+=abs(y[i]-d[i]);
        if (d[i]!=0) {
            mass+=abs(d[i]);
            v.push_back({y[i]/d[i],abs(d[i])});
        }
    }
    double mid=mass/2, t=fallback;
    auto l=v.begin(), h=v.end();
    while (l<h) {
        auto m=l+(h-l)/2;
        std::nth_element(l,m,h,[](Pair a, Pair b){return a.x<b.x;});
        t=m->x;
        auto p=std::partition(l,m,[t](Pair a){return a.x<t;});
        auto q=std::partition(m,h,[t](Pair a){return a.x==t;});
        double left=0, equal=0;
        for(auto i=l;i<p;i++) left+=i->w;
        for(auto i=p;i<q;i++) equal+=i->w;
        if(mid<=left && p>l) h=p;
        else if(mid>left+equal && q<h) {l=q; mid-=left+equal;}
        else break;
    }
    t=std::clamp(t,0.,1.);
    for(int i=0;i<n;i++) loss+=abs(y[i]-d[i]*t);
    out[0]=t; out[1]=loss; out[2]=a; out[3]=b; out[4]=mass; out[5]=v.size();
}

// True LAD value and a supporting hyperplane. At residual zero use subgradient 0.
extern "C" void tangent(int n, int k, const double *y, const double *x, const double *w, double *out) {
    double s=0, a=0, b=0, c=0;
    for(int i=0;i<n;i++) {
        double r=w[0]*x[i]+w[1]*x[i+n]-y[i];
        if (k==3) r+=w[2]*x[i+2*n];
        double sign=(r>0)-(r<0);
        s+=abs(r); a+=sign*x[i]; b+=sign*x[i+n];
        if (k==3) c+=sign*x[i+2*n];
    }
    out[0]=s/n; out[1]=a/n; out[2]=b/n; out[3]=c/n;
}

// Block reduction. Arguments and all axes are declared in score.py.
// group is [point, partition], stored with disjoint offsets, zero for unused cells.
static int sign(double x){return x>0 ? 0 : x==0 ? 1 : 2;}

extern "C" void reduce_block(int n, int target, int detail, int count, int byclass, int scalar,
                             int offset, double scale,
                             const double *x, const float *vec, const double *w, const double *a,
                             const double *r0, const double *r1, const unsigned short *group,
                             double *s, double *errors, double *roads, double *cells, double *cross,
                             double *direction, double *use, double *oracle) {
    const int m=byclass ? 4 : n;
    for(int i=0; i<n; i++){
        int c=int(x[7*n+i]), j=byclass ? c : i;
        const double y=x[i], obs=x[n+i], e=x[3*n+i], h=x[5*n+i], b=x[6*n+i];
        const double o=target==2 ? b : e;
        double u=w[j], v=w[m+j], z=w[2*m+j], t=a[scalar ? 0 : i];
        double f=x[10*n+i], g=x[11*n+i], l=x[12*n+i];
        double mix=u*f+v*g+z*l;
        double q=offset ? t : scale*t*(mix-e);
        double pred=target==0 ? mix : o+q;
        double err=abs(pred-y), base=abs(o-y), gain=base-err;
        double mid=offset ? base : abs(o+scale*t*(x[22*n+i]-e)-y);
        if(!std::isfinite(pred)) {s[0]=NAN;return;}
        errors[i]=err;
        s[0]+=err; s[1]+=base; s[2]+=r0[i]-err; s[3]+=r1[i]-err;
        s[4]+=max(gain,0.); s[5]+=max(-gain,0.); s[6+sign(gain)]++;
        s[9]+=pred-y; s[10]+=err*err; s[11]+=pred<0; s[12]+=pred<obs; s[13]+=max(obs-pred,0.);
        s[14]+=r0[i]-mid; s[15]+=mid-err; s[16]+=t; s[17]+=q;
        if(!i || gain>s[18]) {s[18]=gain;s[19]=i;}
        if(!i || gain<s[20]) {s[20]=gain;s[21]=i;}
        double *r=roads+3*(i%1406);
        r[0]+=gain;r[1]+=max(gain,0.);r[2]+=max(-gain,0.);
        for(int p=0; p<count; p++){
            int bin=group[i*count+p];
            if(bin) cells[bin]+=gain;
        }
        if(!offset){
            const double weights[3]={u,v,z};
            int used=(u>0)+(v>0)+(z>0);
            s[22+(t>0 ? used : 0)]++;
            s[26]+=max({u,v,z});
            s[27]+=used ? 1/(u*u+v*v+z*z) : 0.;
            for(int p=0;p<3;p++){
                int expert=p+(p>=c);
                double *stat=use+4*expert;
                stat[0]+=weights[p]>0 && t>0;
                stat[1]+=weights[p];stat[2]+=weights[p]*scale*t;
                stat[3]+=weights[p]<1e-6;
            }
            double alt=scale*((1-t)*e+t*mix)+(1-scale)*h;
            s[28]=max(s[28],abs(alt-pred));
            s[29]=max(s[29],abs(o+scale*(mix-e)-(scale*mix+(1-scale)*h)));
            s[30]=max(s[30],abs(u+v+z-1)*(t>0));
            if(target!=2) {
                const float *p=vec+36*i;
                double con=0.;
                for(int k=0;k<8;k++){
                    double mixed=u*p[12+k]+v*p[20+k]+z*p[28+k];
                    double state=target==0 ? mixed : p[4+k]+t*(mixed-p[4+k]);
                    s[31+k]+=abs(state-p[k%4]);
                    if(k<4) con+=(k==0 || k==2) ? -state : state;
                }
                s[39]+=con;s[40]=max(s[40],abs(con));s[41]+=abs(con)>1e-3;
                s[42]+=abs(con);
            }
        }
        if(!detail) continue;
        const double kal=abs(e-y)-abs(b-y);
        const double same=abs(e-y)-abs(e+q-y);
        const int main=c+(c==3 && obs>=5);
        if(target==2) {
            double *p=cross+9*(3*sign(kal)+sign(gain));
            p[0]++; p[1]+=kal; p[2]+=gain; p[3]+=same;
            p[4]+=min(max(kal,0.),max(-gain,0.));
            p[5]+=min(max(-kal,0.),max(gain,0.));
            p[6]+=err<abs(e-y); p[7]+=err>abs(e-y); p[8]+=gain-same;
            bool crossed=(y-o)*(y-pred)<0;
            int bin=sign(y-o)*9+sign(q)*3+(crossed ? (gain>=0 ? 1 : 2) : 0);
            p=direction+4*(main*27+bin);
            p[0]++; p[1]+=max(gain,0.);p[2]+=max(-gain,0.);p[3]+=gain;
        }
        if(offset) continue;
        for(int fixed=0;fixed<=(target!=0);fixed++) {
            bool origin=target!=0 && !fixed;
            double lo=origin ? o : 1e30, hi=origin ? o : -1e30, vertex=origin ? base : 1e30;
            double step=scale*(fixed ? t : 1.);
            const double ff[]={f,g,l}, ww[]={u,v,z};
            for(int k=0;k<3;k++) if(ww[k]>0){
                double endpoint=target==0 ? ff[k] : o+step*(ff[k]-e);
                lo=min(lo,endpoint);hi=max(hi,endpoint);vertex=min(vertex,abs(endpoint-y));
            }
            if(lo>hi) lo=hi=o,vertex=base;
            double below=max(lo-y,0.), above=max(y-hi,0.);
            double *p=oracle+(fixed*5+main)*10;
            p[0]++;p[1]+=vertex;p[2]+=below+above;p[3]+=y<lo;p[4]+=y>hi;
            p[5]+=below;p[6]+=above;p[7]+=hi-lo;p[8]+=err;p[9]+=err-below-above;
        }
    }
}
