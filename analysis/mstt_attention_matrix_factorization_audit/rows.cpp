// Streaming row diagnostics. One scratch buffer per OpenMP thread.
// Stable byte radix order on the bit patterns of nonnegative IEEE floats.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <limits>

static void descending(float *x, float *tmp, int n) {
    for (int shift=0;shift<32;shift+=8) {
        int bin[256]={};
        auto key=[shift](float v) {
            uint32_t b;
            std::memcpy(&b,&v,sizeof(b));
            return 255-((b>>shift)&255);
        };
        for (int i=0;i<n;++i) ++bin[key(x[i])];
        int start=0;
        for (auto &v:bin) {
            int old=v;
            v=start;
            start+=old;
        }
        for(int i=0;i<n;++i) tmp[bin[key(x[i])]++]=x[i];
        std::swap(x,tmp);
    }
}

extern "C" void stats(const float* a,const float *b,double* out,int n,int threads,double tolerance) {
    #pragma omp parallel num_threads(threads)
    {
        std::vector<float> x(n),tmp(n);
        #pragma omp for schedule(static)
        for(int i=0;i<n;++i) {
            const float* row=b+i*n;
            auto dst=out+i*22;
            double sum=0,negative=0,err=0,tv=0,neg=0;
            float lo=1e30f,hi=-1e30f;
            for(int j=0;j<n;++j) {
                float v=row[j];
                if(!std::isfinite(v)) dst[21]+=1;
                lo=std::min(v,lo);
                hi=std::max(v,hi);
                neg+=v<0;
                negative+=std::max(0.f,-v);
                sum+=v;
                double d=double(v)-a[i*n+j];
                err+=d*d;
                tv+=std::abs(d);
            }
            dst[0]=std::sqrt(err);
            dst[1]=std::abs(sum-1);
            dst[2]=lo;
            dst[3]=hi;
            dst[4]=neg/n;
            dst[5]=negative;
            dst[6]=row[i];
            dst[7]=tv*.5;
            if(lo<0 || dst[1]>tolerance || dst[21]) continue;
            double entropy=0;
            for(int j=0;j<n;++j) {
                float v=row[j];
                if(v>0) entropy-=v*std::log(v);
                x[j]=v+0.f;
            }
            dst[8]=entropy/std::log(n);
            descending(x.data(),tmp.data(),n);
            double acc=0;
            const double thresholds[]={.5,.8,.9,.95,.99};
            int m=0;
            for(int j=0;j<n;++j) {
                acc+=x[j];
                if(j==0) dst[9]=acc;
                for(int k=0;k<6;++k) if(j+1==(8<<k)) dst[10+k]=acc;
                while(m<5 && acc>=thresholds[m]) dst[16+m++]=j+1;
                if(m==5 && j>=255) break;
            }
        }
    }
}
