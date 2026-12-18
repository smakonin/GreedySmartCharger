/* Known-price version of the opportunity-value recursion, specialized to
   a behind-the-meter plant. The state is continuous. A stage is specified by
   ordered slopes on the inverse-change variable u=s-y. Convex convolution
   merges slopes and clips to 0<=s<=C. All quantities in AC kWh or stored kWh.
   Each call prepares continuation segments for the first action. */
#include <math.h>
#include <stdlib.h>
typedef struct {double length; double slope;} segment;
static int stage(double load,double pv,double price,double in,double out,double ec,double ed,segment *a){
    if(price<0){a[0]=(segment){in,-price/ec};return 1;}
    int i=0;
    double free=fmin(in,fmax(0.,(pv-load)*ec));
    double d=fmin(out,fmax(0.,load-pv)/ed);
    if(in>free)a[i++]=(segment){in-free,-price/ec};
    if(free>0)a[i++]=(segment){free,0.};
    if(d>0)a[i++]=(segment){d,-price*ed};
    return i;
}
static int merged(segment *a,int n,segment *c,int m,double shift,double cap,segment *out){
    int i=0,j=0,k=0;
    double pos=-shift;
    while((i<n||j<m) && pos<cap){
        segment z=(j>=m || (i<n && a[i].slope<=c[j].slope)) ? a[i++] : c[j++];
        double e=pos+z.length,h=fmin(cap,e)-fmax(0.,pos);
        if(h>0){
            if(k>0 && out[k-1].slope==z.slope)out[k-1].length+=h;
            else out[k++]=(segment){h,z.slope};
        }
        pos=e;
    }
    double total=0.;for(int l=0;l<k;l++) total+=out[l].length;
    if(k==0||fabs(total-cap)>1e-8)return -1;
    out[k-1].length+=cap-total;
    return k;
}
int prepare(const double *xs,int steps,double capacity,double powerin,double powerout,double ec,double ed,segment *answer){
    if(steps<0 || capacity<=0 || powerin<=0 || powerout<=0 || ec<=0 || ed<=0)return -1;
    segment *temp=malloc((3*steps+4)*sizeof(segment));
    if(!temp)return -2;
    segment a[3],*x=answer,*y=temp,*z;
    x[0]=(segment){capacity,0.};int n=1;
    for(int k=steps-1;k>=0;k--){
        double h=xs[k*4+3];
        int l=stage(xs[4*k],xs[4*k+1],xs[4*k+2],h*powerin*ec,h*powerout/ed,ec,ed,a);
        n=merged(x,n,a,l,h*powerin*ec,capacity,y);
        if(n<1){free(temp);return -3;}
        z=x;x=y;y=z;
    }
    if(x!=answer){for(int i=0;i<n;i++)answer[i]=x[i];}
    free(temp);return n;
}
double signed_target(segment *x,int n,double load,double pv,double price,double h,double ec,double ed,double pin,double pout,double s){
    segment a[3];
    int l=stage(load,pv,price,h*pin*ec,h*pout/ed,ec,ed,a);
    double left=s+h*pin*ec,y=0.;
    int i=0,j=0;
    while(left>0 && (i<n || j<l)){
        if(j>=l||(i<n && x[i].slope<=a[j].slope)){y+=fmin(left,x[i].length);left-=x[i++].length;}
        else left-=a[j++].length;
    }
    return y;
}
