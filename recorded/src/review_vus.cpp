// V1 rank cache, all 250 thresholds with ties, one score vector per call.
// Implements only the VUS-PR output. Inclusive anomaly intervals and radius floor(w/2).
#include <algorithm>
#include <cmath>
#include <vector>
#include <utility>
using namespace std;
extern "C" double vus_pr(int n,int wmax,const int* first,const int* y){
    const int K=250;
    int pos=0, tot[K]={}, tp[K]={};
    vector<pair<int,int>> intervals;
    for(int i=0;i<n;++i){
        pos+=y[i];++tot[first[i]];tp[first[i]]+=y[i];
        if(y[i] && (i==0 || !y[i-1]))intervals.emplace_back(i,i);
        if(y[i])intervals.back().second=i;
    }
    if(!pos || pos==n)return -1;
    for(int i=1;i<K;++i){tot[i]+=tot[i-1];tp[i]+=tp[i-1];}
    vector<double> weights(n,0.), shoulder(wmax/2+1);
    vector<int> ids;
    for(auto seg:intervals){
        for(int j=1;j<=wmax/2;++j){
            int l=seg.first-j,r=seg.second+j;
            if(l>=0 && !y[l])ids.push_back(l);
            if(r<n && !y[r])ids.push_back(r);
        }
    }
    sort(ids.begin(),ids.end());
    ids.erase(unique(ids.begin(),ids.end()),ids.end());
    double sum=0.;
    for(int w=0;w<=wmax;++w){
        const int rad=w/2;
        int hit[K]={}, ng=0;
        double delta[K]={};
        for(int j=1;j<=rad;++j)shoulder[j]=sqrt(1.-double(j)/w);
        int a=max(0,intervals[0].first-rad),b=0;
        for(int i=0;i<int(intervals.size());++i){
            auto seg=intervals[i];
            for(int j=1;j<=rad;++j){
                int l=seg.first-j,r=seg.second+j;
                if(l>=0 && !y[l])weights[l]+=shoulder[j];
                if(r<n && !y[r])weights[r]+=shoulder[j];
            }
            b=min(n-1,seg.second+rad);
            if(i==int(intervals.size())-1 || b<intervals[i+1].first-rad){
                int first_hit=*min_element(first+a,first+b+1);
                ++hit[first_hit];++ng;
                if(i<int(intervals.size())-1)a=intervals[i+1].first-rad;
            }
        }
        for(int j:ids){
            delta[first[j]]+=min(1.,weights[j]);weights[j]=0.;
        }
        double acc=0, prev=0, ap=0;
        int existence=0;
        for(int i=0;i<K;++i){
            acc+=delta[i];existence+=hit[i];
            double t=tp[i]+acc;
            double recall=min(1.,t/((pos+(pos+acc))*0.5))*(double(existence)/ng);
            ap+=(recall-prev)*(t/tot[i]);prev=recall;
        }
        sum+=ap;
    }
    return sum/(wmax+1);
}
