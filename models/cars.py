"""Everyday cars: 5-door hatchback, compact SUV, small panel van.  numpy + meshlib only.
Body = implicit function built from hand-tuned side / plan / section curves; meshed with surface nets, vertices projected
exactly onto the surface (analytic-quality normals), then cut along the exact outlines of windows, lamps, shut lines, arches.
Run: python3 cars.py [name ...]  -> ../mesh/car_*.msh and ../mesh/plate_*.ppm"""
import numpy as np, os, sys, copy
from meshlib import *
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,'..','mesh')
# ---------------------------------------------------------------- curves / implicit helpers
class Curve:
    """control points -> polyline -> gaussian smoothed table (C2 looking), linear extrapolation"""
    def __init__(s,pts,sig=.08,n=1600):
        p=np.array(sorted(pts),float);x,y=p.T;lo,hi=x[0]-6*sig-.3,x[-1]+6*sig+.3;s.x=np.linspace(lo,hi,n);d=s.x[1]-s.x[0]
        yy=np.interp(s.x,x,y);a=(y[1]-y[0])/(x[1]-x[0]);b=(y[-1]-y[-2])/(x[-1]-x[-2])
        yy=np.where(s.x<x[0],y[0]+a*(s.x-x[0]),yy);yy=np.where(s.x>x[-1],y[-1]+b*(s.x-x[-1]),yy)
        k=int(np.ceil(4*sig/d))
        if k>=1:
            g=np.exp(-.5*(np.arange(-k,k+1)*d/sig)**2);g/=g.sum()
            e=np.concatenate([yy[0]+(yy[1]-yy[0])*np.arange(-k,0),yy,yy[-1]+(yy[-1]-yy[-2])*np.arange(1,k+1)]);yy=np.convolve(e,g,'valid')
        s.y=yy
    def __call__(s,t): return np.interp(t,s.x,s.y)
def smax(a,b,k): h=np.maximum(k-np.abs(a-b),0)/k; return np.maximum(a,b)+h*h*h*k/6
def smin(a,b,k): return -smax(-a,-b,k)
def sstep(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def lim_(f,l): return np.where(l>0,9.,f) # hard limit without creating an extra cut line
def sdpoly(pts,r=0):
    """signed distance to polygon with corners rounded to radius r (negative inside)"""
    P=np.array(pts,float);A=np.sum(P[:,0]*np.roll(P[:,1],-1)-np.roll(P[:,0],-1)*P[:,1])
    if A<0:P=P[::-1]
    if r>0:
        d=np.roll(P,-1,0)-P;d/=np.linalg.norm(d,axis=1)[:,None];n=np.stack([-d[:,1],d[:,0]],1);Q=[]
        for i in range(len(P)):
            M=np.array([n[i-1],n[i]]);c=np.array([n[i-1]@P[i]+r,n[i]@P[i]+r])
            Q.append(np.linalg.solve(M,c) if abs(np.linalg.det(M))>1e-3 else P[i]+n[i]*r)
        P=np.array(Q)
    E=np.roll(P,-1,0)-P
    def f(x,y):
        x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float));far=np.maximum(np.maximum(lo[0]-x,x-hi[0]),np.maximum(lo[1]-y,y-hi[1]));near=far<.1
        out=far.copy();out[near]=g(x[near],y[near]);return out
    lo,hi=P.min(0)-r,P.max(0)+r
    def g(x,y):
        d=np.full(x.shape,1e9);ins=np.zeros(x.shape,bool)
        for (px,py),(ex,ey) in zip(P,E):
            wx,wy=x-px,y-py;t=np.clip((wx*ex+wy*ey)/(ex*ex+ey*ey),0,1);d=np.minimum(d,(wx-ex*t)**2+(wy-ey*t)**2)
            c=(py<=y)!=(py+ey<=y)
            if ey!=0: ins^=c&(x<px+(y-py)*ex/ey)
        return np.sqrt(d)*np.where(ins,-1,1)-r
    return f
# ---------------------------------------------------------------- implicit surface -> triangles
def grad(F,p,e=.0025):
    g=np.empty_like(p)
    for k in range(3):
        q=p.copy();q[:,k]+=e;a=F(q);q[:,k]-=2*e;g[:,k]=(a-F(q))/(2*e)
    return g
def project(F,p,it=5):
    for _ in range(it):
        g=grad(F,p);f=F(p);s=f/np.maximum((g*g).sum(1),.05);s=np.clip(s,-.03,.03);p=p-g*s[:,None]
    return p
def surfnets(F,lo,hi,h):
    ny=int(np.ceil(hi[1]/h));ax=[np.arange(lo[0],hi[0]+h,h),np.arange(-ny,ny+1)*h,np.arange(lo[2],hi[2]+h,h)]
    n=[len(a) for a in ax];half=ax[1][ny:];X,Y,Z=np.meshgrid(ax[0],half,ax[2],indexing='ij')
    f=np.empty(X.shape)
    for i in range(n[0]): f[i]=F(np.stack([X[i].ravel(),Y[i].ravel(),Z[i].ravel()],1)).reshape(X.shape[1:])
    f=np.concatenate([f[:,:0:-1],f],1);s=f<0
    cs=np.zeros([k-1 for k in n]);cnt=np.zeros_like(cs);acc=np.zeros(cs.shape+(3,))
    for a in range(3):
        sl=[slice(None)]*3;sh=[slice(None)]*3;sl[a]=slice(0,-1);sh[a]=slice(1,None);f0,f1=f[tuple(sl)],f[tuple(sh)];x=(f0<0)!=(f1<0)
        t=np.where(x,f0/np.where(x,f0-f1,1),0)
        o=[b for b in range(3) if b!=a]
        for i in(0,1):
            for j in(0,1):
                q=[None]*3;q[a]=slice(None);q[o[0]]=slice(i,n[o[0]]-1+i);q[o[1]]=slice(j,n[o[1]]-1+j);xx=x[tuple(q)];tt=t[tuple(q)]
                cnt+=xx;acc[...,a]+=np.where(xx,tt,0);acc[...,o[0]]+=xx*i;acc[...,o[1]]+=xx*j
    act=cnt>0;idx=np.full(act.shape,-1);idx[act]=np.arange(act.sum());c=np.argwhere(act)
    P=np.stack([ax[k][c[:,k]] for k in range(3)],1)+acc[act]/cnt[act][:,None]*h
    Fs=[]
    for a in range(3):
        b,cx=(a+1)%3,(a+2)%3;sl=[slice(1,-1)]*3;sh=[slice(1,-1)]*3;sl[a]=slice(0,-1);sh[a]=slice(1,None)
        s0,s1=s[tuple(sl)],s[tuple(sh)];w=np.argwhere(s0!=s1);fl=s0[s0!=s1];w[:,b]+=1;w[:,cx]+=1
        def I(db,dc):
            q=w.copy();q[:,b]-=db;q[:,cx]-=dc;return idx[q[:,0],q[:,1],q[:,2]]
        q=np.stack([I(1,1),I(0,1),I(0,0),I(1,0)],1);q[~fl]=q[~fl][:,::-1];Fs.append(q)
    return P,np.concatenate(Fs)
def quads2tris(P,Q):
    d1=np.linalg.norm(P[Q[:,0]]-P[Q[:,2]],axis=1);d2=np.linalg.norm(P[Q[:,1]]-P[Q[:,3]],axis=1);k=d1<=d2
    return np.concatenate([Q[k][:,[0,1,2]],Q[k][:,[0,2,3]],Q[~k][:,[0,1,3]],Q[~k][:,[1,2,3]]])
def edges(F):
    e=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);e=np.sort(e,1);u,inv=np.unique(e[:,0]*(1<<32)+e[:,1],return_inverse=True)
    return np.stack([u>>32,u&0xffffffff],1),inv.reshape(3,-1).T
def relax(P,F):
    E,_=edges(F);s=np.zeros_like(P);c=np.zeros(len(P))
    for a,b in((0,1),(1,0)): np.add.at(s,E[:,a],P[E[:,b]]);np.add.at(c,E[:,a],1)
    return .4*P+.6*s/np.maximum(c,1)[:,None]
def split(F,inv,mid):
    """mid[edge]=new vertex id or -1. conforming 1-4 split"""
    m=mid[inv];k=(m>=0).sum(1);out=[F[k==0]]
    f,q=F[k==3],m[k==3];out+=[np.stack([f[:,0],q[:,0],q[:,2]],1),np.stack([q[:,0],f[:,1],q[:,1]],1),np.stack([q[:,2],q[:,1],f[:,2]],1),q]
    for r in range(3):
        a,b,c=r,(r+1)%3,(r+2)%3
        s=(k==1)&(m[:,a]>=0);f,q=F[s],m[s];out+=[np.stack([f[:,a],q[:,a],f[:,c]],1),np.stack([q[:,a],f[:,b],f[:,c]],1)]
        s=(k==2)&(m[:,a]<0);f,q=F[s],m[s] # edges b (b-c) and c (c-a) split
        out+=[np.stack([q[:,c],q[:,b],f[:,c]],1),np.stack([f[:,a],f[:,b],q[:,b]],1),np.stack([f[:,a],q[:,b],q[:,c]],1)]
    return np.concatenate(out)
def refine(Fn,P,F,crit,it=2):
    for _ in range(it):
        E,inv=edges(F);k=crit(P[E[:,0]],P[E[:,1]]);mid=np.where(k,len(P)+np.cumsum(k)-1,-1)
        P=np.concatenate([P,project(Fn,.5*(P[E[k,0]]+P[E[k,1]]),2)]);F=split(F,inv,mid)
    return P,F
def cut(P,F,fn):
    v=fn(P);v=np.where(np.abs(v)<1e-5,1e-5,v);g=(v<0)[F];mx=g.any(1)&~g.all(1);R=F[~mx];F=F[mx]
    if not len(F): return P,R
    E,inv=edges(F);a,b=v[E[:,0]],v[E[:,1]];k=(a<0)!=(b<0);t=(a[k]/(a[k]-b[k]))[:,None]
    mid=np.where(k,len(P)+np.cumsum(k)-1,-1);return np.concatenate([P,P[E[k,0]]*(1-t)+P[E[k,1]]*t]),np.concatenate([R,split(F,inv,mid)])
# ---------------------------------------------------------------- car definition
def XYZ(p): return p[:,0],np.abs(p[:,1]),p[:,2]
class Car:
    def __init__(s,**k):
        s.__dict__.update(k)
        for n,(pts,sig) in k['curves'].items(): setattr(s,n,Curve(pts,sig))
        s.TX,s.TZ=s.xf-s.xr,s.Rt
    def shift(s,x): return s.slope*(x-.2)
    def lin(s,x): return s.belt(x)-.30
    def W(s,x,z):
        """half width of the lower body"""
        w=s.plan(x)+s.sect(z-s.shift(x)*sstep(.35,.75,z))
        for ax in(s.xf,s.xr):
            r=np.hypot(x-ax,z-s.Rt);w=w+s.flare*np.exp(-(np.maximum(r-s.Ra,0)/.055)**2)*sstep(s.Rt-.35,s.Rt+.05,z)
        return w
    def Wg(s,x,z): return s.gplan(x)-s.tumble(z-s.belt(x))
    def H(s,x,a): return s.hood(x)-(s.hood(x)-s.belt(x))*np.minimum(a/.8,1.15)**2.6+s.creaseH*np.exp(-((a-(.50+.06*(1.5-x)))/.05)**2)*sstep(.75,.95,x)*sstep(2.0,1.7,x)
    def Zc(s,x,a): return s.roof(x+s.bow*a*a*sstep(.0,.6,x))-s.crown*(a/.6)**2.2
    def XF(s,a,z): return s.nose(z)-s.fdrop(a)
    def XR(s,a,z): return s.tail(z)+s.rdrop(a)
    def XG(s,a,z): return s.gtail(z)+s.gdrop(a)
    def lower(s,x,a,z):
        f=smax(a-s.W(x,z),z-s.H(x,a),s.kshoulder);e=smax(x-s.XF(a,z),s.XR(a,z)-x,.01)
        f=smax(f,e,s.kend);return smax(f,s.floor(x)-z,.05)
    def cabin(s,x,a,z):
        f=smax(a-s.Wg(x,z),z-s.Zc(x,a),s.krail);f=smax(f,s.XG(a,z)-x,s.kback);return smax(f,np.maximum(s.belt(x)-.08-z,x-s.cowlx-.12),.02)
    def F(s,p):
        x,a,z=XYZ(p);f=smin(s.lower(x,a,z),s.cabin(x,a,z),s.kbelt)
        if s.spoiler:
            x0,w,th=s.spoiler;zc=s.Zc(x,a);t=smax(z-zc-.003,zc-th-z,.012);g=smax(smax(x0+.12*(a/.6)**2-x,x-(x0+.35),.02),t,.015);f=smin(f,smax(g,a-w,.05),.012)
        return f
    def cast(s,o,d,L=1.5,n=300):
        """first hit from outside along d; returns points (nan if miss)"""
        o=np.atleast_2d(np.asarray(o,float));d=np.asarray(d,float);t=np.linspace(0,L,n);f=np.stack([s.F(o+d*k) for k in t],1);h=f<0
        i=np.argmax(h,1);ok=h.any(1)&(i>0);lo=t[np.maximum(i-1,0)];hi=t[i]
        for _ in range(25):
            m=.5*(lo+hi);q=s.F(o+d*m[:,None])<0;hi=np.where(q,m,hi);lo=np.where(q,lo,m)
        p=o+d*hi[:,None];p[~ok]=np.nan;return p
    def side(s,x,z,sg=1): x,z=np.broadcast_arrays(np.asarray(x,float),np.asarray(z,float));return s.cast(np.stack([x.ravel(),np.full(x.size,1.3*sg),z.ravel()],1),(0,-sg,0),1.1)
    def front(s,y,z): y,z=np.broadcast_arrays(np.asarray(y,float),np.asarray(z,float));return s.cast(np.stack([np.full(y.size,2.6),y.ravel(),z.ravel()],1),(-1,0,0),2)
    def rear(s,y,z): y,z=np.broadcast_arrays(np.asarray(y,float),np.asarray(z,float));return s.cast(np.stack([np.full(y.size,-2.6),y.ravel(),z.ravel()],1),(1,0,0),2)
    def top(s,x,y): x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float));return s.cast(np.stack([x.ravel(),y.ravel(),np.full(x.size,2.2)],1),(0,0,-1),1.8)
    # ------------------------------------------------------------ regions: name -> f(p) <0 inside
    def regions(s):
        R={};c=s;s.seams=[];s.soft=[];V=s.var
        def rs(n,fn): R[n]=lambda p,fn=fn:fn(*XYZ(p))
        def band(n,fn,lim=lambda x,a,z:-9+0*x,w=.0024):
            rs(n+'+',lambda x,a,z:lim_(fn(x,a,z)-w,lim(x,a,z)));rs(n+'-',lambda x,a,z:lim_(fn(x,a,z)+w,lim(x,a,z)));s.seams.append((lambda p:lim_(fn(*XYZ(p)),lim(*XYZ(p))),w))
        for n,ax in(('archF',c.xf),('archR',c.xr)):
            rs(n,lambda x,a,z,ax=ax:np.maximum(np.hypot(x-ax,z-c.Rt)-c.Ra,.60-a))
            if c.clad: rs('clad'+n,lambda x,a,z,ax=ax:np.maximum(np.hypot(x-ax,(z-c.Rt)*(1-.10*(z>c.Rt)))-c.Ra-c.clad,.60-a))
        lim=lambda x,a,z:.42-a
        for i,(pts,r) in enumerate(c.doors):
            f=sdpoly(pts,r);band('door%d'%i,lambda x,a,z,f=f:np.maximum(f(x,z),.055+c.Ra-np.hypot(x-c.xr,z-c.Rt)),lim)
        f=sdpoly(*c.dlo);rs('dlo',lambda x,a,z,f=f:lim_(f(x,z),.42-a));rs('rub',lambda x,a,z,f=f:lim_(f(x,z)-.011,.42-a))
        for i,q in enumerate(c.wins): f=sdpoly(*q);rs('win%d'%i,lambda x,a,z,f=f:lim_(f(x,z),.42-a))
        def ws(x,a,z): return smax(smax(a-(c.Wg(x,z)-c.wsin),z-c.wstop+.06*a*a,.06),smax(c.H(x,a)+c.wsbot-z,.0-x,.02),.05)
        rs('ws',ws);rs('wsi',lambda x,a,z:ws(x,a,z)+.028+.03*np.exp(-(a/.09)**2)*sstep(c.wstop-.12,c.wstop-.05,z))
        rs('cowl',lambda x,a,z:np.maximum(np.maximum(np.abs(x+c.bow*a*a-c.cowlx+.10)-.10,a-c.cowla),np.maximum(z-c.H(x,a)-c.wsbot,.3-x)))
        if c.rg:
            def rg(x,a,z,q=c.rg): z0,z1,inn=q;return smax(smax(a-(c.Wg(x,z)-inn),z-z1,.06),smax(z0+c.rgcurve*a*a-z,x-(c.XG(0,z0)+.45),.02),.07)
            rs('rg',rg);rs('rgi',lambda x,a,z:rg(x,a,z)+.03)
        f=sdpoly(*c.bonnet);band('bon',lambda x,a,z,f=f:f(x,a),lambda x,a,z:c.H(x,a)-.045-z+9*(x<.8))
        pf=lambda x,a:a+.9*(c.L-x);pr=lambda x,a:a+.9*(x+c.L)
        for n,q in c.fregs.items():
            f=sdpoly(*q)
            if n=='lampF': rs(n,lambda x,a,z,f=f:lim_(f(pf(x,a),z)-.005,1.0-x));rs(n+'_i',lambda x,a,z,f=f:lim_(f(pf(x,a),z),1.0-x))
            else: rs(n,lambda x,a,z,f=f:lim_(f(pf(x,a),z),1.0-x))
        for n,q in c.rregs.items():
            f=sdpoly(*q)
            if n=='tail': rs(n,lambda x,a,z,f=f:lim_(f(pr(x,a),z)-.004,x+1.0));rs(n+'_i',lambda x,a,z,f=f:lim_(f(pr(x,a),z),x+1.0))
            else: rs(n,lambda x,a,z,f=f:lim_(f(pr(x,a),z),x+1.0))
        for n,q in c.ffreg.items(): f=sdpoly(*q);rs(n,lambda x,a,z,f=f:lim_(f(a,z),1.5-x))
        for n,q in c.rrreg.items(): f=sdpoly(*q);rs(n,lambda x,a,z,f=f:lim_(f(a,z),x+1.5))
        f=sdpoly(*c.gate);band('gate',lambda x,a,z,f=f:f(a,z),lambda x,a,z:x+1.45)
        for i,(x0,z0,x1,z1) in enumerate(c.lines): # short straight shut lines in side view
            band('ln%d'%i,lambda x,a,z,q=(x0,z0,x1,z1):((x-q[0])*(q[3]-q[1])-(z-q[1])*(q[2]-q[0]))/np.hypot(q[2]-q[0],q[3]-q[1]),
                lambda x,a,z,q=(x0,z0,x1,z1):np.maximum(np.abs(((x-q[0])*(q[2]-q[0])+(z-q[1])*(q[3]-q[1]))/np.hypot(q[2]-q[0],q[3]-q[1])-.5*np.hypot(q[2]-q[0],q[3]-q[1]))-.5*np.hypot(q[2]-q[0],q[3]-q[1])-.0015,.42-a))
        if c.ditch: band('ditch',lambda x,a,z:a-c.ditch(x),lambda x,a,z:np.maximum(c.Zc(x,a)-.05-z,np.maximum(x-c.ditchx[1],c.ditchx[0]-x)),.005)
        if c.barn: rs('split',lambda x,a,z:np.maximum(a-.003,np.maximum(x+1.5,c.barn-z)))
        rs('sill',lambda x,a,z:z-c.sill(x))
        for i,(x0,z0) in enumerate(c.handles): rs('cup%d'%i,lambda x,a,z,x0=x0,z0=z0:lim_((np.hypot((x-x0)/.062,(z-z0-.004)/.030)-1)*.03,.5-a))
        x0,z0=c.fuel;f=sdpoly([(x0-.08,z0-.075),(x0+.08,z0-.075),(x0+.08,z0+.075),(x0-.08,z0+.075)],.035);
        for e,w in(('+',-.0018),('-',.0018)): R['fuel'+e]=lambda p,w=w,f=f:lim_(f(p[:,0],p[:,2])+w,.5+p[:,1])
        if V.get('wtrim'): f=sdpoly(*c.dlo);rs('wtrim',lambda x,a,z,f=f:lim_(f(x,z)-.026,.42-a))
        if V.get('strip'): f=sdpoly(*V['strip']);rs('strip',lambda x,a,z,f=f:lim_(f(x,z-c.shift(x)),.42-a))
        if V.get('livery'): (x0,z0,x1,z1)=V['livery'][1];f=sdpoly([(x0,z0),(x1,z0),(x1,z1),(x0,z1)]);rs('livery',lambda x,a,z,f=f:lim_(f(x,z),.42-a))
        if V.get('roofpaint'): rs('roofin',lambda x,a,z:np.maximum(np.maximum(a-c.ditch(x),x-.45),c.Zc(x,a)-.075-z))
        if V.get('pano'): f=sdpoly(*V['pano']);band('pano',lambda x,a,z,f=f:f(x,a),lambda x,a,z:c.Zc(x,a)-.05-z,.0018)
        for k,w in s.seams:
            for q in(w+.0025,-w-.0025): s.soft.append(lambda p,k=k,q=q:k(p)+q)
        return R
    def body(s,m,h):
        lo,hi=(-s.L-.06,0,.1),(s.L+.06,1.0,s.Ht+.06)
        P,Q=surfnets(s.F,lo,hi,h);F=quads2tris(P,Q)
        for _ in range(3): P=project(s.F,P,3);P=relax(P,F)
        P=project(s.F,P,6);s.P0,s.F0=P,F;R=s.regions();s.R=R;fs=list(R.values())
        def crit(a,b):
            out=np.zeros(len(a),bool);l=np.linalg.norm(a-b,axis=1);j=l>s.fine;a,b,l=a[j],b[j],l[j];mid=.5*(a+b);k=np.zeros(len(a),bool)
            for f in fs: k|=np.abs(f(mid))<.5*l
            na,nb=grad(s.F,a),grad(s.F,b);na/=np.linalg.norm(na,axis=1)[:,None];nb/=np.linalg.norm(nb,axis=1)[:,None]
            out[j]=((na[:,2]>-.8)|(mid[:,2]>.5))&(k|((na*nb).sum(1)<np.cos(np.radians(16)))|(np.abs(s.F(mid))>.0018));return out
        # put mesh lines exactly on the body-side crease so that it stays clean
        cr=[lambda p,t=t:lim_(p[:,2]-s.shift(p[:,0])-t,.6-np.abs(p[:,1])) for t in s.crease]
        for f in cr: P,F=cut(P,F,f)
        P=project(s.F,P,3);P,F=refine(s.F,P,F,crit,2)
        for f in fs+s.soft: P,F=cut(P,F,f)
        used=np.unique(F);lut=np.full(len(P),-1);lut[used]=np.arange(len(used));P=P[used];F=lut[F]
        ar=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1);F=F[ar>1e-10]
        N=grad(s.F,P);N/=np.linalg.norm(N,axis=1)[:,None];c=P[F].mean(1);I={n:f(c)<0 for n,f in R.items()};nf=N[F].mean(1)
        # ---- classify: later rules win
        lab=np.full(len(F),'paint',dtype='U12')
        def put(k,l): lab[k]=l
        any_=lambda pre:[n[:-1] for n in I if n.startswith(pre) and n.endswith('+')]
        gap=np.zeros(len(F),bool)
        for pre in('door','bon','gate','ln','fuel','pano'):
            for n in any_(pre): gap|=I[n+'+']&~I[n+'-']
        if s.barn: gap|=I['split']
        V=s.var
        if 'roofin' in I: put(I['roofin'],'roofp')
        if 'pano-' in I: put(I['pano-'],'gloss')
        put(I['sill'],'trim');put((nf[:,2]<-.75)&(c[:,2]<.35),'under')
        if s.clad: put(I['cladarchF']|I['cladarchR'],'clad')
        for i in range(len(s.handles)): put(I['cup%d'%i],'cup')
        for n in sorted(s.ffreg,key=lambda n:n!='lip')+list(s.rrreg)+list(s.fregs)+list(s.rregs): 
            if n+'_i' in I: put(I[n],'seal');put(I[n+'_i'],s.regmat[n])
            elif n in s.regmat: put(I[n],s.regmat[n])
        if 'livery' in I: put(I['livery']&(lab=='paint'),'livery')
        if 'strip' in I: put(I['strip']&(lab=='paint'),'strip')
        if s.ditch: put(I['ditch+']&~I['ditch-'],'ditch')
        put(gap&(lab!='lampF')&(lab!='grille')&(lab!='pocket'),'gap')
        put(I['cowl'],'cowl');put(I['ws'],'frit');put(I['wsi'],'glassw')
        if s.rg: put(I['rg'],'frit');put(I['rgi'],'glassr')
        'wtrim' in I and put(I['wtrim']&~gap&(lab=='paint'),'wtrim');put(I['rub']&~gap,'rubber');put(I['dlo']&~gap,'dlo')
        for i in range(len(s.wins)): put(I['win%d'%i],'glassp' if V.get('privacy') and i%2 else 'glass')
        keep=~(I['archF']|I['archR']);keep&=~((lab=='under')&(np.abs(c[:,1])<.57)&(c[:,0]>s.xr-.08)&(c[:,0]<s.xf+.28)) # hidden by the undertray
        F=F[keep];lab=lab[keep]
        s.P,s.N,s.Fc,s.lab=P,N,F,lab
        # rolled panel edges, 2.5 mm radius: bend the paint normals towards every shut line
        s.Np=N.copy()
        for k,w in s.seams:
            v=k(P);j=np.flatnonzero(np.abs(np.abs(v)-w)<1.2e-4)
            if len(j): g=grad(k,P[j],1e-3);g-=N[j]*(g*N[j]).sum(1)[:,None];l=np.linalg.norm(g,axis=1);ok=(l>.3)&(l<3);t=s.Np[j]-g/np.maximum(l,1e-9)[:,None]*(np.sign(v[j])*.85*ok)[:,None];s.Np[j]=t/np.linalg.norm(t,axis=1)[:,None]
        s.emit_shell(m)
    def emit_shell(s,m):
        P,N,F,lab=s.P,s.N,s.Fc,s.lab;Z2=np.zeros((0,3))
        sg=lambda p:np.where(p[:,1:2]>=0,1.,-1.)
        def inset(names,mat,off,wall,cover=None):
            """move a face region by off(P,N) and close the rim with walls"""
            k=np.isin(lab,names)
            if not k.any(): return
            f=F[k];u,fi=np.unique(f,return_inverse=True);fi=fi.reshape(-1,3);p,n=P[u],N[u];q=p+off(p,n)
            m.add(q,fi,mat,n=n if mat not in('car_lampback','car_lampin') else None,uv=p[:,[0,2]],smooth=True)
            if cover: m.add(p,fi,cover,n=n,uv=p[:,[0,2]])
            e=np.concatenate([fi[:,[0,1]],fi[:,[1,2]],fi[:,[2,0]]]);key=np.sort(e,1);_,ix,ct=np.unique(key[:,0]*(1<<32)+key[:,1],return_index=True,return_counts=True)
            b=e[ix[ct==1]]
            if len(b):
                v=np.concatenate([p[b[:,0]],p[b[:,1]],q[b[:,1]],q[b[:,0]]]);K=len(b);i=np.arange(K);m.add(v,np.concatenate([np.stack([i,i+K,i+2*K],1),np.stack([i,i+2*K,i+3*K],1)]),wall)
        flat=lambda names,mat:inset_flat(names,mat)
        def inset_flat(names,mat,N=N,uvf=None):
            k=np.isin(lab,names)
            if k.any():
                u,fi=np.unique(F[k],return_inverse=True);m.add(P[u],fi.reshape(-1,3),mat,n=N[u],uv=P[u][:,[0,2]] if uvf is None else uvf(P[u]))
        V=s.var;inset_flat(['paint'],s.paint,s.Np);inset_flat(['roofp'],V.get('roofpaint') or s.paint,s.Np);flat(['seal'],'car_gloss');inset(['wtrim'],V.get('wtrim') or 'car_satin',lambda p,n:n*.0018,V.get('wtrim') or 'car_satin');inset(['strip'],'car_blacktrim',lambda p,n:n*.007,'car_blacktrim')
        if V.get('livery'): (x0,z0,x1,z1)=V['livery'][1];inset_flat(['livery'],V['livery'][0],s.Np,lambda p:np.stack([.5+(.499*2)*((p[:,0]-x0)/(x1-x0)-.5)*np.where(p[:,1]<0,1,-1),.001+.998*(p[:,2]-z0)/(z1-z0)],1))
        flat(['trim','under'],'car_blacktrim');flat(['cowl'],'car_blacktrim');flat(['frit'],'car_gloss');flat(['ditch'],'car_gap')
        flat(['rubber'],'car_rubber');flat(['dlo','gloss'],'car_gloss');flat(['glassw'],'car_glass');flat(['glassr'],s.rearglass);flat(['refl'],'car_reflector');flat(['silver'],'car_satin')
        nrm=lambda d:(lambda p,n:-n*d)
        inset(['glass'],s.sideglass,nrm(.0035),'car_rubber');inset(['glassp'],'car_glass_priv',nrm(.0035),'car_rubber');inset(['gap'],'car_gap',nrm(.016),'car_gap');inset(['clad'],'car_blacktrim',nrm(-.007),'car_blacktrim')
        inset(['grille'],'car_grille',lambda p,n:np.tile([-.05,0,0],(len(p),1)),'car_blacktrim');inset(['pocket'],'car_blacktrim',lambda p,n:np.tile([-.04,0,0],(len(p),1)),'car_gloss')
        inset(['cup'],s.paint,lambda p,n:-n*.016*np.clip(1-min_cup(s,p),0,1)[:,None],s.paint)
        inset(['prec'],s.paint,lambda p,n:np.tile([.014,0,0],(len(p),1)),s.paint)
        inset(['lampF'],V.get('lampin','car_lampin'),lambda p,n:np.concatenate([np.full((len(p),1),-.075)-.05*np.clip(p[:,1:2]*sg(p)-.70,0,.2)/.2,-sg(p)*(.02+.07*np.clip(np.abs(p[:,1:2])-.6,0,.25)/.25),0*p[:,:1]],1),'car_lampin',cover='car_glass')
        inset(['drl'],'car_drl',nrm(-.0005),'car_gloss')
        inset(['tail'],'car_tail',nrm(.026),'car_tail',cover='car_glass')
        for l,mt,d in(('taillit','car_taillit',.007),('tailind','car_indicator',.010),('tailclear','car_tailclear',.012)): inset([l],mt,nrm(d),'car_tail',cover='car_glass')
        inset(['chmsl'],'car_tail',nrm(-.002),'car_tail')
        # dark inner skin so that the inside of the pillars/doors is trim, not paint
        P,F=s.P0,s.F0;x,a,z=XYZ(P);v=(z>.55)&(x<s.cowlx+.05)&(s.R['ws'](P)>0)&(z>s.lin(x))
        for n in('dlo','rg'):
            if n in s.R: v&=s.R[n](P)>0
        k=v[F].all(1);u,fi=np.unique(F[k],return_inverse=True);p=P[u];n=grad(s.F,p);n/=np.linalg.norm(n,axis=1)[:,None];q=fi.reshape(-1,3);hd=(p[:,2]>s.belt(p[:,0])+.12)[q].all(1);m.add(p-n*.022,q[hd],'car_headliner',n=-n);m.add(p-n*.022,q[~hd],'car_liner',n=-n)
def min_cup(s,p):
    d=np.full(len(p),9.)
    for x0,z0 in s.handles: d=np.minimum(d,np.hypot((p[:,0]-x0)/.062,(p[:,2]-z0-.004)/.030)**2)
    return d
# ---------------------------------------------------------------- wheels
def rev(m,c,sg,prof,mat,n=96,dfm=None):
    """surface of revolution about the axle: profile [(r, y offset outward)]; wheel uv = metres from the axle"""
    a=np.arange(n)*2*np.pi/n;pr=np.asarray(prof,float);r=pr[:,0:1];P=np.stack([r*np.sin(a),np.repeat(pr[:,1:2],n,1),r*np.cos(a)],-1);uv=P[...,[0,2]].copy()
    if dfm is not None:P=dfm(P)
    P=P*[1,sg,1];grid(m,P+np.asarray(c),mat,uv=uv,closed_v=True,flip=sg>0)
def arc(cx,cy,r,a0,a1,n=6): t=np.radians(np.linspace(a0,a1,n));return [(cx+r*np.cos(q),cy+r*np.sin(q)) for q in t]
# wheel styles: spoke material stem, dish depth, stack depth, rim lip material, caliper, plastic trim
WHEELS=dict(twin=('car_sp_twin',.030,.030,'car_rim','car_caliper_red'),cover=('car_sp_cover',.006,.012,'car_rimpaint','car_caliper'),turb=('car_sp_turb',.024,.030,'car_rim','car_caliper'),
 five=('car_sp_five',.034,.036,'car_rimdark','car_caliper'),steel=('car_sp_steel',.030,.010,'car_rimsteel','car_caliper'))
def wheel(m,c,sg,R,Rr,w,style):
    """tyre outer face at y=+w/2 (sg side). R axle height, Rr rim radius. Rotation comes from the renderer: spokes, tread blocks and wheel nuts are see-through
    'spokes' patterns on stacked surfaces of revolution; the tyre is flattened where it meets the road."""
    h=w/2;R1=R+.0045;spk,dish,deep,lip,cal=WHEELS[style]
    def dfm(P):
        r=np.hypot(P[...,0],P[...,2]);a=np.arctan2(P[...,0],-P[...,2]);k=np.exp(-(a/.42)**2)*np.clip((r-Rr)/(R1-Rr),0,1);q=P.copy()
        q[...,1]+=np.sign(P[...,1])*.0085*k*np.sin(np.pi*np.clip((r-Rr)/(R1-Rr),0,1)**1.3)*(np.abs(P[...,1])>h*.7);q[...,2]=np.maximum(P[...,2],-R+.0004+.0012*np.maximum(R1-r,0)/.03);return q
    def side(s): # bead, rim protector, bulging wall with moulded steps, shoulder
        p=[(Rr-.004,h-.014),(Rr+.007,h-.005),(Rr+.012,h+.0015),(Rr+.015,h+.0045),(Rr+.0185,h+.0045),(Rr+.021,h+.0025),(Rr+.030,h+.0050),((R1+Rr)/2+.004,h+.0066),((R1+Rr)/2+.0045,h+.0074),((R1+Rr)/2+.0065,h+.0074),((R1+Rr)/2+.007,h+.0064),(R1-.034,h+.0040),(R1-.0335,h+.0050),(R1-.031,h+.0047),(R1-.0305,h+.0034),(R1-.026,h+.0005),(R1-.024,h-.0040),(R1-.0160,h-.0095),(R1-.0075,h-.0215),(R1-.0058,h-.034)]
        return [(r,s*y) for r,y in p][::s]
    rev(m,c,sg,side(1),'car_tyre',dfm=dfm);rev(m,c,sg,side(-1)[::2]+side(-1)[-1:],'car_tyre',n=72,dfm=dfm);rev(m,c,sg,[(R1-.0058,h-.034),(R1-.0058,0),(R1-.0058,-h+.034)],'car_gapw',dfm=dfm)
    # moulded lettering-like blocks on the sidewall
    rm=(R1+Rr)/2+.018;yb=np.interp(rm,[(R1+Rr)/2+.007,R1-.034],[h+.0064,h+.0040]);rev(m,c,sg,[(rm-.0055,yb+.0012),(rm+.0055,yb+.0002)],'car_tyre_let',dfm=dfm)
    # tread blocks: shoulders and two outer ribs with cross grooves, solid centre rib
    for s in(1,-1):
        b=[(R1-.0150,h-.0092),(R1-.0085,h-.0165),(R1-.0025,h-.027),(R1,h-.038),(R1,.0385),(R1-.004,.0375)]
        rev(m,c,sg,[(r,s*y) for r,y in b][::s],'car_tread64',dfm=dfm)
        if s>0: rev(m,c,sg,[(r-.0027,y-.0015) for r,y in b[:4]],'car_tread64b',dfm=dfm)
        rev(m,c,sg,[(r,s*y) for r,y in((R1-.004,.0325),(R1,.0315),(R1,.0125),(R1-.004,.0115))][::s],'car_tread72',dfm=dfm)
    rev(m,c,sg,[(R1-.004,.0072),(R1,.0062),(R1,-.0062),(R1-.004,-.0072)],'car_tyre',dfm=dfm)
    # rim: rounded flange, stepped well, barrel
    rev(m,c,sg,[(Rr-.006,h-.022)]+arc(Rr-.001,h-.012,.008,0,180,10)+[(Rr-.011,h-.017)],lip)
    rev(m,c,sg,[(Rr-.0105,h-.014),(Rr-.013,h-.022),(Rr-.018,h-.028),(Rr-.020,h-.045),(Rr-.026,h-.06),(Rr-.03,-h+.03)],'car_rimin' if lip!='car_rimsteel' else lip)
    # spoke face: dished, stacked so that the spokes have depth; edges are rounded in the shader (amp)
    f=lambda r:h-.017-dish*(1-(np.asarray(r)/Rr)**2)**1.0-(.010*np.exp(-(np.asarray(r)/.045)**2) if style!='cover' else -.012*np.exp(-(np.asarray(r)/.07)**2))
    r0,r1=.050,Rr-.010;rs=np.linspace(r0,r1,11)
    rev(m,c,sg,[(r,f(r)) for r in rs],spk);rev(m,c,sg,[(r,f(r)-.0028) for r in rs],spk+'_e');n=max(2,int(round((deep-.0028)/.0045)))
    for k in range(1,n+1): rev(m,c,sg,[(r,f(r)-.0028-(deep-.0028)*k/n*(1.0-.45*(r/Rr)**2 if style=='five' else 1)) for r in rs[::2]],spk+'_s',n=72)
    # hub, nuts, cap
    y0=float(f(.052));hm='car_rimsteel' if style=='steel' else lip
    if style=='steel':
        rev(m,c,sg,[(.054,y0+.001),(.050,y0+.016),(.044,y0+.021),(.020,y0+.023),(.0005,y0+.024)],'car_gloss_w')
        for d in(0,.004,.008): rev(m,c,sg,[(.076,y0+.004+d),(.060,y0+.002+d)],'car_nuts',n=48)
    else:
        rev(m,c,sg,[(.062,y0+.0006),(.060,y0+.002),(.054,y0+.0025),(.0535,y0-.012)],hm);rev(m,c,sg,[(.0535,y0-.012),(.031,y0-.013)],'car_rimin',n=48)
        for d in(-.010,-.006,-.002): rev(m,c,sg,[(.0515,y0+d),(.0365,y0+d)],'car_nuts',n=48)
        rev(m,c,sg,[(.033,y0-.013),(.0325,y0+.003),(.031,y0+.0045),(.027,y0+.0048)],hm);rev(m,c,sg,[(.027,y0+.0042),(.018,y0+.0062),(.0005,y0+.0075)],'car_gloss_w')
    # brake disc with hat, caliper with carrier and pads, dark backing
    yd=float(f(.12))-deep-.018;rd=min(.150,Rr-.055);rev(m,c,sg,[(rd,yd-.022),(rd,yd-.014),(rd-.002,yd-.013),(rd-.002,yd-.009),(rd,yd-.008),(rd,yd),(rd-.001,yd+.0006)],'car_disc_e',n=48);rev(m,c,sg,[(rd-.001,yd+.0006),(.085,yd+.0004)],'car_disc',n=48);rev(m,c,sg,[(.085,yd),(.080,yd+.002),(.074,yd+.022),(.068,yd+.026),(.001,yd+.027)],'car_hubd',n=48)
    disc(m,(c[0],c[1]+sg*(yd-.03),c[2]),Rr-.02,'y','car_well')
    t0=0 if c[0]<0 else np.pi;t=np.linspace(-1,1,17);hh=np.array([[-.045,0],[-.045,.7],[-.040,.95],[-.02,1],[.010,1],[.016,.93],[.018,.6],[.018,.1],[.014,0]]) # caliper cross-section: (y offset, 0..1 between inner and outer radius)
    e=np.sqrt(np.clip(1-np.abs(t)**5,0,1));P=[]
    for tt,ee in zip(t,e):
        r=(rd-.052)+(.070)*hh[:,1]*(.6+.4*ee);an=t0+tt*.50;P.append(np.stack([r*np.cos(an),sg*(yd+hh[:,0]*(.75+.25*ee)+.004),r*np.sin(an)],1)+np.array(c))
    grid(m,np.array(P),cal)
    for tt in(-.30,.30): an=t0+tt;q=np.array(c)+[(rd-.012)*np.cos(an),sg*(yd+.022),(rd-.012)*np.sin(an)];tube(m,[q-[0,sg*.006,0],q+[0,sg*.003,0]],.009,'car_hubd',8)
def wells(s,m):
    for ax in(s.xf,s.xr):
        for sg in(1,-1):
            t=np.radians(np.linspace(-20,200,90));x=ax+s.Ra*np.cos(t);z=s.Rt+s.Ra*np.sin(t);p=s.side(x,z,sg);y=np.abs(p[:,1]);bad=~np.isfinite(y)|(y<.6)
            y[bad]=np.interp(t[bad],t[~bad],y[~bad]);y=y+(.0065 if s.clad else 0)
            A=lambda yy:np.stack([x,sg*yy,z],-1);lip='car_blacktrim' if s.clad else s.paint
            nn=np.stack([-np.cos(t),0*t,-np.sin(t)],-1)
            for a,b,mt in((y,y-.014,lip),(y,y-.014,'car_blacktrim'),(y-.014,np.full_like(y,.60),'car_well')):
                P=np.stack([A(a),A(b)]);I=np.arange(2*len(t)).reshape(2,-1);j=np.flatnonzero((~(bad[1:]|bad[:-1])&((z[1:]>.31)==(mt==lip)))|(mt=='car_well'));I=np.stack([I[:,j],I[:,j+1]],2);f=np.concatenate([np.stack([I[0,:,0],I[1,:,0],I[1,:,1]],1),np.stack([I[0,:,0],I[1,:,1],I[0,:,1]],1)]);m.add(P.reshape(-1,3),f,mt,n=np.concatenate([nn,nn]))
            v=np.vstack([A(np.full_like(y,.60)),[ax,sg*.60,s.Rt]]);n=len(t);m.add(v,[[n,i,i+1] for i in range(n-1)],'car_well')
    # full dark undertray between the wells hides daylight
    box(m,(s.xr-.1,-.60,s.fl-.0),(s.xf+.3,.60,s.fl+.03),'car_well')
    for ax in(s.xf,s.xr): box(m,(ax-.30,-.59,s.fl+.03),(ax+.30,.59,.60),'car_well')
# ---------------------------------------------------------------- small parts
def sbox(m,c,r,mat,e=.35,n=14,R=None,taper=None):
    """superellipsoid (rounded box), half sizes r; e small = boxier"""
    t=np.linspace(-np.pi/2,np.pi/2,n);a=np.linspace(0,2*np.pi,2*n+1)[:-1];pw=lambda v:np.sign(v)*np.abs(v)**e
    P=np.stack([pw(np.cos(t))[:,None]*pw(np.cos(a)),pw(np.cos(t))[:,None]*pw(np.sin(a)),np.repeat(pw(np.sin(t))[:,None],2*n,1)],-1)*np.asarray(r,float)
    if taper is not None: P=taper(P)
    if R is not None:P=P@np.asarray(R).T
    grid(m,P+np.asarray(c),mat,closed_v=True,flip=True)
def capsule(m,a,b,r,mat,n=10,r2=None):
    a,b=np.asarray(a,float),np.asarray(b,float);d=(b-a)/np.linalg.norm(b-a);r2=r if r2 is None else r2;q=np.linspace(0,np.pi/2,5)
    path=np.concatenate([a-d*r*np.cos(q)[:,None]*.999,b+d*r2*np.sin(q)[:,None]*.999]);rad=np.concatenate([r*np.sin(q),r2*np.cos(q)])+1e-4;tube(m,path,rad,mat,n,cap=False)
def ribbon(m,path,side,wd,mat,uv=1):
    """flat strap of width wd along path; side = width direction(s)"""
    p=np.asarray(path,float);d=np.broadcast_to(np.asarray(side,float),p.shape);d=d/np.linalg.norm(d,axis=1)[:,None];L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))])
    t=np.array([-.5,-.42,.42,.5]);P=p[:,None]+d[:,None]*t[None,:,None]*wd;grid(m,P,mat,uv=np.stack(np.meshgrid(L,t*wd,indexing='ij'),-1))
def seat(m,hx,y,hz,mats=('car_seat','car_seat2','car_seatpipe'),rec=19,hw=.245,head=1):
    """front seat built around the hip joint of its occupant: fluted centre panels, side bolsters, piping, headrest on two posts"""
    b,c,pp=mats;R=roty(-rec);o=np.array([hx-.125,y,hz-.02]);U=lambda *p:o+R@np.array(p,float)
    # cushion: centre panel with stitched flutes, bolsters, front roll
    sbox(m,(hx+.13,y,hz-.150),(.30,hw-.01,.075),b,.4,n=16)
    u=np.linspace(-.13,.40,90);v=np.linspace(-1,1,15);X,Y=np.meshgrid(u,v,indexing='ij');Z=-.088+.055*np.clip(X/.40,0,1)**1.5-.05*np.clip((X-.33)/.07,0,1)**2+.012*np.abs(Y)**3-.0045*np.exp(-((X*1000/62)%1-.5)**2/.004)
    grid(m,np.stack([hx+X,y+Y*.165,hz+Z],-1),c,uv=np.stack([X,Y*.165],-1))
    for g in(1,-1): sbox(m,(hx+.13,y+g*.205,hz-.082),(.285,.046,.052),b,.75,n=14);tube(m,np.stack([hx+u[::9],0*u[::9]+y+g*.166,hz-.070+.052*np.clip(u[::9]/.4,0,1)**1.5-.05*np.clip((u[::9]-.33)/.07,0,1)**2],1),.0032,pp,6)
    # back: shell, fluted centre, bolsters, shoulders
    sbox(m,U(-.045,0,.30),(.045,hw-.005,.325),b,.5,n=20,R=R)
    s=np.linspace(.02,.60,90);X,Y=np.meshgrid(s,v,indexing='ij');D=.004+.022*np.exp(-((X-.16)/.10)**2)+.018*np.abs(Y)**3-.0045*np.exp(-((X*1000/62)%1-.5)**2/.004)-.03*np.clip((X-.54)/.06,0,1)**2
    grid(m,o+np.stack([D,Y*(.165-.02*X),X],-1)@R.T,c,uv=np.stack([X,Y*.165],-1))
    for g in(1,-1): sbox(m,U(.012,g*.200,.27),(.050,.044,.26),b,.8,n=14,R=R);tube(m,[U(.020-.03*np.clip((k-.54)/.06,0,1)**2,g*(.167-.02*k),k) for k in s[::9]],.0032,pp,6)
    if head:
        sbox(m,U(-.005,0,.755),(.050,.130,.090),b,.62,n=18,R=roty(-rec+9));tube(m,[U(-.004+.012*np.cos(k),.1305*np.cos(k),.755+.088*np.sin(k)) for k in np.linspace(0,2*np.pi,33)],.003,pp,6,cap=False)
        for d in(-.055,.055): tube(m,[U(-.03,d,.58),U(-.02,d,.70)],.0065,'car_satin',8)
    box(m,(hx-.12,y-.19,.30),(hx+.36,y+.19,hz-.20),'car_dash')
_DRV={}
def read_msh(name):
    f=open(os.path.join(HERE,'..','mesh',name+'.msh'),'rb');f.read(4);T,V,F,M=[int(k) for k in np.frombuffer(f.read(16),'<i4')];nm=[f.read(64).rstrip(b'\0').decode() for _ in range(M)]
    rd=lambda n,t:np.frombuffer(f.read(n*4),t);v=rd(T*V*3,'<f4').reshape(T,V,3)[0];n=rd(T*V*3,'<f4').reshape(T,V,3)[0];uv=rd(V*2,'<f4').reshape(V,2);fc=rd(F*3,'<i4').reshape(-1,3);return v.astype(float),n.astype(float),uv,fc,rd(F,'<i4'),nm
def load_person(name):
    """upper body of a modelled cyclist (people.py output): stand-in while mesh/driver_*.msh do not exist"""
    if name in _DRV:return _DRV[name]
    v,n,_,fc,m,nm=read_msh(name)
    ok=np.array([not any(k in q for k in('bike','sneaker','sole','lace','boot','trouser','denim','helmet','cloth')) for q in nm]);keep=ok[m]&(v[fc][:,:,2].min(1)>.93);fc=fc[keep];m=m[keep]
    u,inv=np.unique(fc,return_inverse=True);_DRV[name]=(v[u],n[u],inv.reshape(-1,3),[nm[i] for i in m]);return _DRV[name]
def driver(m,hip,wc,Rw,who,fall):
    """seat the driver: hip = hip joint centre, wc = steering-wheel centre. Returns the torso vertices (for the seat belt)."""
    if os.path.exists(os.path.join(HERE,'..','mesh',who+'.msh')):
        v,n,uv,f,mi,nm=read_msh(who);k=v[f][:,:,2].max(1)>-.12;f=f[k];mi=mi[k] # shins and shoes can never be seen
        u,f=np.unique(f,return_inverse=True);f=f.reshape(-1,3);v=v[u]+hip;m.add(v,f,[nm[i] for i in mi],n=n[u],uv=uv[u]);return v
    who,top=fall;v,n,f,mt=load_person(who);hip0=np.array([-.27,0,.95]);R=roty(-24);v=(v-hip0)@R.T;hd=v[:,2]>.60 # torso reclined, head brought back upright about the neck
    nk=np.array([v[(v[:,2]>.55)&(v[:,2]<.62)&(np.abs(v[:,1])<.07)][:,0].mean() if hd.any() else 0,0,.60]);R2=roty(26);k=sstep(.55,.66,v[:,2])[:,None]*(np.abs(v[:,1:2])<.14);w=(v-nk)@R2.T+nk;v=v*(1-k)+w*k;n=n@R.T;n2=n@R2.T;n=n*(1-k)+n2*k;v[:,2]*=min(1,.80/v[:,2].max());v=v+hip;y=hip[1]
    hs=(np.abs(v[:,1]-y)>.12)&(v[:,0]>hip[0]+.12);h=v[hs];t=np.clip((v[:,0]-(hip[0]+.12))/(h[:,0].max()-hip[0]-.12),0,1)*(np.abs(v[:,1]-y)>.10)*(v[:,2]<hip[2]+.60)
    tp=h[h[:,0]>h[:,0].max()-.10];tip=tp.mean(0);v=v+t[:,None]**1.3*np.array([wc[0]-tip[0],0,wc[2]+.02-tip[2]]);sg=np.sign(v[:,1]-y);v[:,1]-=t**1.3*sg*np.maximum(np.abs(tp[:,1]-y).mean()-Rw*.98,0)
    m.add(v,f,[top if any(k in q for k in('jumper','shell','zip','reflective')) else q for q in mt],n=n)
    for g in(-1,1): capsule(m,hip+[.0,g*.09,-.01],hip+[.42,g*.13,.06],.082,'car_trouser',r2=.062);capsule(m,hip+[.42,g*.13,.06],hip+[.70,g*.11,-.26],.058,'car_trouser')
    return v
def belts(s,m,hip,v):
    """three-point belts: worn by the driver, hanging from the pillar on the other seat"""
    hx,hy,hz=hip;ya=s.beltY;A=np.array([hx-.30,-ya,hz+.60]);B=np.array([hx-.03,hy+.20,hz-.05]);t=np.linspace(0,1,26);S=np.array([0,hy-.13,hz+.47])
    yz=S[1:]*(1-t[:,None])+B[1:]*t[:,None];X=np.full(len(t),np.nan)
    for i,(yy,zz) in enumerate(yz):
        k=(np.abs(v[:,1]-yy)<.03)&(np.abs(v[:,2]-zz)<.025)&(v[:,0]<hx+.17);X[i]=v[k,0].max() if k.sum()>3 else np.nan
    ok=np.isfinite(X)
    if ok.sum()>8:
        q=np.polyfit(t[ok],X[ok],4);x=np.polyval(q,np.clip(t,t[ok].min(),t[ok].max()));x+=max(0,np.max((X-x)[ok]))*.7+.006
        P=np.column_stack([x,yz]);sh=P[0]+[-.10,-.02,.025];P=np.vstack([A,.5*(A+sh)+[0,0,.004],sh,P]);d=np.array([0,B[2]-S[2],-(B[1]-S[1])]);ribbon(m,P,d+[.0,0,0],.046,'car_belt')
    for g in(1,-1):
        A2=np.array([hx-.30,g*ya,hz+.60]);sbox(m,A2+[0,g*.012,.0],(.022,.012,.042),'car_dash',.6,n=8)
        ribbon(m,[A2+[.006,0,-.01],A2+[.004,g*.004,-.3],A2+[0,g*.006,-.72]],[1,0,0],.046,'car_belt')
        tube(m,[(hx-.02,g*.14,hz-.16),(hx-.03,g*.155,hz-.03)],.012,'car_dash',8);sbox(m,(hx-.032,g*.157,hz-.015),(.010,.014,.028),'car_dash',.5,n=8);box(m,(hx-.037,g*.157-.008,hz+.012),(hx-.027,g*.157+.008,hz+.016),'car_reflector')
def swheel(m,wc):
    """steering wheel: leather rim, airbag boss, three spokes with bright inlays, column shroud and stalks"""
    R=roty(24);W=lambda *p:wc+R@np.array(p,float);t=np.linspace(0,2*np.pi,65)[:-1];Rr=.182;a=np.arange(12)*2*np.pi/12
    P=np.stack([np.stack([.0145*np.sin(a),(Rr+.0135*np.cos(a))*np.sin(q),(Rr+.0135*np.cos(a))*np.cos(q)],1) for q in t]);grid(m,P@R.T+wc,'car_wheelrim',closed_u=True,closed_v=True)
    sbox(m,W(.022,0,-.004),(.034,.078,.060),'car_dash',.7,n=16,R=R)
    for q in(90,270,180): u=np.array([0,np.sin(np.radians(q)),np.cos(np.radians(q))]);sbox(m,W(*(u*.118+[.012,0,0])),(.010,.055 if q!=180 else .024,.022 if q!=180 else .055),'car_dash',.6,n=10,R=R);sbox(m,W(*(u*.120+[.003,0,0])),(.005,.034 if q!=180 else .010,.010 if q!=180 else .034),'car_satin',.6,n=8,R=R)
    tube(m,[W(.03,0,0),W(.09,0,-.004),W(.32,0,0)],[.045,.055,.05],'car_dash',16)
    for g in(1,-1): tube(m,[W(.055,g*.045,.01),W(.05,g*.12,.035),W(.05,g*.165,.045)],[.007,.006,.0085],'car_dash',8)
def interior(s,m,drv=True):
    hx,hz=s.hip;fl=.30;x1=s.cowlx;V=s.var;sm=V['seats'];dr=np.array([hx,-.36,hz]);wc=dr+[.43,0,.27];s.beltY=.70
    box(m,(s.rearw,-.70,fl-.02),(x1-.12,.70,fl),'car_carpet')
    for y in(-.36,.36): seat(m,hx,y,hz,sm)
    if s.rows:
        xr=s.rearx;zr=hz+.02;R=roty(-24);b=np.array([xr-.17,0,zr-.05]);sbox(m,(xr+.05,0,zr-.13),(.27,.62,.095),sm[0],.35,n=18);sbox(m,b+R@np.array([-.06,0,.29]),(.075,.62,.32),sm[0],.35,n=20,R=R)
        for y in(-.40,.40): # outer places: fluted centre panels
            u=np.linspace(-.18,.28,60);v=np.linspace(-1,1,9);X,Y=np.meshgrid(u,v,indexing='ij');grid(m,np.stack([xr+X,y+Y*.17,zr-.030-.05*np.clip((X-.2)/.1,0,1)**2-.004*np.exp(-((X*1000/62)%1-.5)**2/.004)],-1),sm[1])
            X,Y=np.meshgrid(np.linspace(.05,.56,60),v,indexing='ij');grid(m,b+np.stack([.018-.004*np.exp(-((X*1000/62)%1-.5)**2/.004),y+Y*.17,X],-1)@R.T,sm[1])
        for y in(-.40,0,.40):
            q=b+R@np.array([-.05,y,.70]);sbox(m,q,(.045,.125,.070 if y else .05),sm[0],.6,n=14,R=R)
            for d in(-.05,.05): tube(m,[q+R@np.array([0,d,-.12]),q+R@np.array([0,d,-.03])],.006,'car_satin',6)
        for y in(-.40,.40): ribbon(m,[(xr-.33,y*1.45,zr+.50),(xr-.20,y*1.4,zr+.28),(xr-.10,y*1.25,zr-.0)],[1,0,.3],.044,'car_belt')
        zs=s.belt(-1.5)-.035;sbox(m,(.5*(s.rearw+xr-.40),0,zs),(.5*(xr-.40-s.rearw)-.02,.60,.012),'car_liner',.25,n=10)
    else: box(m,(hx-.52,-.78,fl),(hx-.50,.78,s.Ht-.12),'car_ply')
    # dashboard: soft top with defroster slot, padded lower half in a second tone, trim strip, vents, instrument hood, screen, glovebox lines
    d=wc[0]+.17;zt=s.dashz;e=max(x1+.0-d,.30);n=.62;yy=np.linspace(-1,1,41)
    pr=np.array([(e,-.085),(e*.8,-.035),(e*.5,-.006),(.10,.012),(.03,.010),(.004,-.004),(-.008,-.022),(-.012,-.045)]);pl=np.array([(-.006,-.050),(-.018,-.060),(-.022,-.075),(-.018,-.12),(.0,-.16),(.045,-.24),(.10,-.42)])
    hw=lambda x:np.minimum(s.Wg(np.asarray(x),s.belt(np.asarray(x))+.0)-.075,.76)
    for q,mt in((pr,'car_dash'),(pl,V['dash2'])):
        x=d+q[:,0];P=np.stack([np.stack([x-.055*k**4,hw(x)*k,zt+q[:,1]],-1) for k in yy]);grid(m,P,mt)
    ys=np.linspace(-.93,.93,41);xs=d-.013-.055*ys**4;w0=float(hw(d));ribbon(m,np.stack([xs,ys*w0,0*ys+zt-.048],1),[0,0,1],.012,'car_satin')
    for y in(-.66,-.115,.115,.66): # vents with vanes
        xv=d-.016-.055*(y/w0)**4;sbox(m,(xv+.012,y,zt-.095),(.018,.062 if abs(y)>.3 else .055,.028),'car_gloss',.35,n=10)
        for k in range(4): box(m,(xv-.0075,y-.050,zt-.114+.0115*k),(xv+.004,y+.050,zt-.1105+.0115*k),'car_dash')
    sbox(m,(d+.06,-.36,zt+.006),(.115,.165,.052),'car_dash',.75,n=18);disc(m,(d-.030,-.36,zt+.012),.060,'x','car_gloss',32,flipn=True) # instrument hood
    box(m,(d-.045,-.135,zt-.008),(d-.030,.135,zt+.112),'car_gloss');box(m,(d-.0462,-.125,zt+.006),(d-.0448,.125,zt+.105),'car_screen',) # centre screen
    for k in range(5): box(m,(d-.032,-.09+.04*k,zt-.150),(d-.012,-.066+.04*k,zt-.140),'car_satin')
    box(m,(d-.0245,.18,zt-.128),(d-.018,.60,zt-.126),'car_gap') # glovebox seam
    sbox(m,(.5*(hx-.05+d),0,hz-.10),(.5*(d-hx+.05),.095,.115),'car_liner2',.3);sbox(m,(hx-.02,0,hz+.055),(.16,.075,.030),sm[0],.5) # tunnel, armrest
    q=np.array([hx+.34,0,hz+.02]);tube(m,[q,q+[.03,0,.10]],[.012,.009],'car_satin',8);sphere(m,q+[.034,0,.115],(.022,.022,.028),'car_gloss',10)
    if V.get('cup'): c=np.array([hx+.22,.035,hz+.015]);lathe(m,[(.030,0),(.040,.105),(.0405,.108),(.036,.112),(.034,.118),(.0005,.119)],'car_cup',c=c)
    swheel(m,wc)
    if drv: v=driver(m,dr,wc,.182,*s.drv);belts(s,m,dr,v)
    # door cards: waist roll, coloured insert, armrest with pull and switches
    doors=[(hx-.30,d+.02)]+([(s.rearx-.05,hx-.44)] if s.rows else [])
    for g in(1,-1):
        for a,b in doors:
            xm=.5*(a+b);r=.5*(b-a);x=np.linspace(a,b,14);w=np.array([float(s.W(np.array([k]),np.array([s.belt(k)-.12]))[0]) for k in x])-.085;zb=s.belt(x)
            P=np.stack([np.stack([x,g*(w+dy),zb+dz],1) for dy,dz in((.030,.006),(.008,.004),(-.012,-.006),(-.020,-.022),(-.018,-.045),(.0,-.065))],1);grid(m,P,'car_dash')
            P=np.stack([np.stack([x,g*(w+dy),zb+dz],1) for dy,dz in((.0,-.065),(-.004,-.10),(.0,-.19))],1);grid(m,P,sm[1])
            P=np.stack([np.stack([x,g*(w+dy),zb+dz],1) for dy,dz in((.0,-.19),(-.045,-.197),(-.060,-.207),(-.060,-.225),(-.02,-.25),(.01,-.55))],1);grid(m,P,'car_liner2')
            sbox(m,(xm+.55*r,g*(w[9]-.012),zb[9]-.085),(.055,.012,.014),'car_satin',.6,n=8)
            for k in range(3): sbox(m,(xm+(.30+.10*k)*r,g*(w[8]-.050),zb[8]-.200),(.012,.010,.005),'car_gloss',.6,n=6)
    # mirror with rain-sensor housing, sun visors, grab handles, roof lamp
    q=s.cast([[1.6,0,s.wstop-.055]],(-1,0,0),2)[0];sbox(m,q+[-.075,0,-.025],(.014,.118,.033),'car_dash',.5,n=14);tube(m,[q+[-.004,0,.01],q+[-.070,0,-.01]],.009,'car_dash',8);sbox(m,q+[-.022,0,-.005],(.030,.035,.030),'car_gloss',.5,n=10)
    for g in(1,-1): p=s.top([q[0]-.17],[g*.36])[0];sbox(m,p-[0,0,.050],(.075,.17,.009),'car_headliner',.4,n=10,R=roty(8))
    # things people leave in cars
    for k in V.get('clutter',()):
        if k=='bag': # tote bag slumped on the passenger seat
            def tp(P): Q=P.copy();t=(P[...,2]/.16+1)/2;Q[...,0]*=1-.35*t;Q[...,1]*=1-.12*t;Q[...,2]+=.02*np.sin(P[...,1]*30)*t;return Q
            c=np.array([hx+.10,.35,hz+.07]);sbox(m,c,(.13,.19,.16),'car_bag',.5,n=18,R=rotz(12),taper=tp);u=np.linspace(0,np.pi,15)
            for e in(-.03,.05): tube(m,np.stack([c[0]+e+0*u,c[1]+.08*np.cos(u),c[2]+.13+.11*np.sin(u)],1),.006,'car_bag',6)
        elif k=='child': # child seat behind the passenger
            c=np.array([s.rearx+.02,.40,hz+.05]);R=roty(-26);sbox(m,c+[.03,0,0],(.21,.20,.07),'car_child',.6,n=14);sbox(m,c+R@np.array([-.10,0,.32]),(.05,.20,.33),'car_child',.5,n=16,R=R);sbox(m,c+R@np.array([-.045,0,.28]),(.02,.13,.25),'car_child2',.6,n=12,R=R)
            for g in(1,-1): sbox(m,c+R@np.array([-.02,g*.17,.50]),(.09,.030,.13),'car_child',.6,n=12,R=R);sbox(m,c+[.05,g*.19,.09],(.15,.025,.05),'car_child',.6,n=10);ribbon(m,[c+R@np.array([-.018,g*.05,k]) for k in(.50,.30,.10)],[0,1,0],.030,'car_belt')
        elif k=='box': sbox(m,(s.rearx+.02,-.36,hz+.09),(.15,.20,.12),'car_carton',.12,n=10,R=rotz(8));box(m,(-.15,-.024,0),(.15,.024,.0012),'car_tape',R=rotz(8),t=(s.rearx+.02,-.36,hz+.2105))
        elif k=='coat': # jacket over the passenger seat back
            R=roty(-19);o=np.array([hx-.125,.36,hz-.02]);u=np.linspace(-1,1,25);t=np.linspace(0,1,20);T,Q=np.meshgrid(t,u,indexing='ij');X=np.where(T<.5,.035+.014*np.sin(Q*9+4*T)*(.4+T),-.100-.010*np.sin(Q*8));z=np.where(T<.5,.30+.66*T,.63-.7*(T-.5));z=z+.0*Q;grid(m,o+np.stack([X,Q*(.235+.03*np.sin(5*T)),z],-1)@R.T,'car_coat')
        elif k=='dash': # van dashboard: delivery papers, hard hat, hi-vis vest on the passenger seat
            for i,(yy,a) in enumerate(((.18,8),(.24,-14),(.50,22))): box(m,(-.105,-.148,0),(.105,.148,.002+.0),('car_paper','car_carton','car_paper')[i],R=rotz(90+a),t=(d+.20,yy,zt+.004+.004*i))
            lathe(m,dome(.105,0,.125,10)[::-1][::-1],'car_hat',c=(hx+.10,.40,hz-.02));disc(m,(hx+.115,.40,hz-.022),.135,'z','car_hat',32)
            sbox(m,(hx-.02,.36,hz+.16),(.05,.19,.20),'car_hivis',.7,n=14,R=roty(-20));sbox(m,(hx-.018,.36,hz+.17),(.052,.192,.022),'car_silvertape',.7,n=8,R=roty(-20))
FONT={ # strokes in a 0..1 x 0..1.6 cell
 'A':[[(0,0),(.5,1.6),(1,0)],[(.2,.5),(.8,.5)]],'B':[[(0,0),(0,1.6),(.7,1.6),(.92,1.4),(.92,1.05),(.7,.85),(0,.85)],[(.7,.85),(1,.62),(1,.22),(.75,0),(0,0)]],'C':[[(1,1.2),(.85,1.5),(.5,1.6),(.15,1.5),(0,1.1),(0,.5),(.15,.1),(.5,0),(.85,.1),(1,.4)]],
 'D':[[(0,0),(0,1.6),(.6,1.6),(1,1.2),(1,.4),(.6,0),(0,0)]],'E':[[(1,1.6),(0,1.6),(0,0),(1,0)],[(0,.85),(.85,.85)]],'H':[[(0,0),(0,1.6)],[(1,0),(1,1.6)],[(0,.8),(1,.8)]],'K':[[(0,0),(0,1.6)],[(1,1.6),(0,.62)],[(.32,.92),(1,0)]],
 'L':[[(0,1.6),(0,0),(.95,0)]],'N':[[(0,0),(0,1.6),(1,0),(1,1.6)]],'P':[[(0,0),(0,1.6),(.7,1.6),(1,1.35),(1,.95),(.7,.7),(0,.7)]],'R':[[(0,0),(0,1.6),(.7,1.6),(1,1.35),(1,1.0),(.7,.78),(0,.78)],[(.55,.78),(1,0)]],'T':[[(0,1.6),(1,1.6)],[(.5,1.6),(.5,0)]],
 '9':[[(.1,.15),(.5,0),(.85,.2),(1,.7),(1,1.2),(.8,1.52),(.5,1.6),(.15,1.5),(0,1.15),(.15,.75),(.5,.65),(.85,.8),(1,1.1)]],'V':[[(0,1.6),(.5,0),(1,1.6)]],'X':[[(0,0),(1,1.6)],[(0,1.6),(1,0)]],'Q':[[(.5,0),(.15,.1),(0,.5),(0,1.1),(.15,1.5),(.5,1.6),(.85,1.5),(1,1.1),(1,.5),(.85,.1),(.5,0)],[(.6,.4),(1.02,-.05)]],
 '0':[[(.5,0),(.15,.1),(0,.45),(0,1.15),(.15,1.5),(.5,1.6),(.85,1.5),(1,1.15),(1,.45),(.85,.1),(.5,0)]],'1':[[(.2,1.25),(.55,1.6),(.55,0)]],'2':[[(0,1.2),(.15,1.5),(.5,1.6),(.85,1.5),(1,1.15),(.85,.85),(0,0),(1,0)]],'4':[[(.75,0),(.75,1.6),(0,.45),(1.05,.45)]],
 '7':[[(0,1.6),(1,1.6),(.4,0)]],'6':[[(.9,1.45),(.5,1.6),(.15,1.4),(0,.9),(0,.4),(.2,.08),(.5,0),(.85,.1),(1,.45),(.85,.85),(.5,.95),(.15,.8),(0,.5)]],'3':[[(0,1.3),(.2,1.55),(.5,1.6),(.85,1.45),(.95,1.2),(.8,.92),(.4,.85),(.8,.78),(1,.45),(.85,.12),(.5,0),(.15,.08),(0,.35)]]}
def plate(fn,txt,bg):
    W,H=1040,222;yy,xx=np.mgrid[0:H,0:W];X=(xx+.5)/2;Y=(H-yy-.5)/2 # mm, 520x111
    d=np.full((H,W),1e3);cw,ch,st=36.,65.,14.;n=len(txt);tw=sum(28 if c==' ' else 50+11 for c in txt)-11;x=(520-tw)/2
    for c in txt:
        if c==' ':x+=28;continue
        for poly in FONT[c]:
            q=np.array(poly)*[cw,ch/1.6]+[x+7,23+7*0]
            for a,b in zip(q[:-1],q[1:]):
                e=b-a;t=np.clip(((X-a[0])*e[0]+(Y-a[1])*e[1])/(e@e),0,1);d=np.minimum(d,np.hypot(X-a[0]-e[0]*t,Y-a[1]-e[1]*t))
        x+=61
    k=np.clip((d-st/2)*2+.5,0,1)[...,None];edge=np.minimum(np.minimum(X,520-X),np.minimum(Y,111-Y));k=np.minimum(k,np.clip((np.abs(edge-3.2)-.7)*2+.5,.55,1)[...,None])
    im=np.array([14,14,16])*(1-k)+np.array(bg)*k
    with open(fn,'wb') as f: f.write(b'P6\n%d %d\n255\n'%(W,H));f.write(np.clip(im,0,255).astype(np.uint8).tobytes())
def unitn(s,p):
    n=grad(s.F,np.atleast_2d(p));return n/np.linalg.norm(n,axis=1)[:,None]
def stud(m,p,n,r,h,mat,k=16):
    """small domed disc on the surface at p, axis n"""
    n=n/np.linalg.norm(n);u=np.cross([0,0,1.],n);u/=np.linalg.norm(u);w=np.cross(n,u);a=np.arange(k)*2*np.pi/k;pr=np.array([(r,-.003),(r,h*.5),(r*.9,h*.85),(r*.6,h),(1e-4,h*1.04)])
    grid(m,np.asarray(p)+pr[:,0][:,None,None]*(np.cos(a)[None,:,None]*u+np.sin(a)[None,:,None]*w)+pr[:,1][:,None,None]*n,mat,closed_v=True)
def edgepath(s,poly,front,side,ins,a0=None,a1=None,n=40):
    """points on the lamp surface that follow the top (+1) or bottom (-1) edge of a wrap-around lamp outline, ins metres inside"""
    P=np.array(poly[0]);f=sdpoly(*poly);zz=np.linspace(P[:,1].min()-.01,P[:,1].max()+.01,240);sx=1 if front else -1;cs=s.front if front else s.rear
    a=np.linspace(a0 if a0 else P[:,0].min()+ins,a1 if a1 else .86,n);z=np.full(n,P[:,1].mean());ok=np.ones(n,bool)
    for _ in range(6):
        q=cs(a,z);u=a+.9*(s.L-sx*q[:,0]);d=np.stack([f(u,np.full(n,t)) for t in zz],1)<-ins;g=d.any(1)&np.isfinite(u);ok&=g|(_<2)
        z=np.where(g,zz[d.shape[1]-1-np.argmax(d[:,::-1],1)] if side>0 else zz[np.argmax(d,1)],z)
    q=cs(a,z);k=ok&np.isfinite(q[:,0]);return q[k]
def guide(s,m,poly,front,mat,r=.0045,ins=.012,depth=.012,sides=(1,),a0=None,a1=None,loop=False):
    """light guide: a clear rod following the edge of a lamp, just behind the cover"""
    L=[]
    for sd in sides:
        q=edgepath(s,poly,front,sd,ins,a0,a1)
        if len(q)<4: continue
        L.append(q-unitn(s,q)*depth)
    if loop and len(L)==2:
        k=min(len(L[0]),len(L[1]));L=[np.vstack([L[0][::-1],L[1]])]
    for q in L:
        for g in(1,-1): tube(m,q*[1,g,1],r,mat,10)
def ring(m,c,r0,r1,x0,x1,mat,n=40):
    """trim ring about an axis along x"""
    pr=[(r0,x0),(r0,x1-.001),(r0+.001,x1),(r1-.001,x1),(r1,x1-.001),(r1,x0)];lathe(m,pr,mat,n=n,axis='x',c=c)
def headunit(m,c,r,kind,g):
    """c = centre of the unit's front plane; kind 1 projector, 2 faceted reflector, 3 LED block"""
    n=48;a=np.arange(n)*2*np.pi/n
    if kind==1:
        ring(m,c,r*.98,r*1.10,-.05,.004,'car_gloss');ring(m,c,r*.80,r*.90,-.03,-.006,'car_chrome')
        lathe(m,[(r*.98,-.020),(r*.90,-.014)],'car_lampin',axis='x',c=c);lathe(m,[(r*.80,-.012)]+[(max(r*.80*np.cos(q),1e-4),-.012+r*.42*np.sin(q)) for q in np.linspace(.12,np.pi/2,14)],'car_lens',n=48,axis='x',c=c)
        disc(m,c+np.array([-.012+r*.425,0,0]),r*.26,'x','car_lamp',24)
    elif kind==2:
        t=np.linspace(.22,1,7);k=np.arange(24)*2*np.pi/24;pr=np.stack([r*t,.9*r*t**2-.9*r],1);P=np.stack([np.repeat(pr[:,1:2],24,1),pr[:,0:1]*np.cos(k),pr[:,0:1]*np.sin(k)],-1);grid(m,P+c,'car_chrome',closed_v=True,smooth=False)
        ring(m,c,r,r*1.07,-.04,.003,'car_satin');lathe(m,[(r*.17,-.9*r),(r*.17,-.42*r)]+[(r*.17*np.cos(q),-.42*r+r*.12*np.sin(q)) for q in np.linspace(.2,1.57,6)],'car_bulb',n=20,axis='x',c=c);lathe(m,[(r*.22,-.9*r),(r*.22,-.80*r),(r*.17,-.79*r)],'car_satin',n=20,axis='x',c=c)
    else:
        for j,dy in enumerate((-.042,0,.042)):
            q=c+np.array([-.010*g*dy/.042*np.sign(1),g*dy,0]);sbox(m,q+[-.02,0,0],(.022,.0185,r),'car_gloss',.25,n=12);sbox(m,q+[-.006,0,0],(.0105,.0145,r*.80),'car_lens',.45,n=14);disc(m,q+[.0048,0,0],.0045,'x','car_lamp',12)
            for dz in(1,-1): box(m,q+[-.004,-.0165,dz*r*.92-.0012],q+[.0035,.0165,dz*r*.92+.0012],'car_chrome')
def honey(s,m,poly,cell,mat,t=.0022,back=.022,front=True,rec=.010):
    """honeycomb grille mesh inside a front-view outline |y|,z"""
    f=sdpoly(*poly);P=np.array(poly[0]);w,z0,z1=P[:,0].max(),P[:,1].min(),P[:,1].max();b=cell/np.sqrt(3);E={}
    for i in range(-int(w/(1.5*b))-2,int(w/(1.5*b))+3):
        for j in range(int((z1-z0)/cell)+3):
            c=np.array([1.5*b*i,z0+cell*(j+.5*(i&1))]);h=[c+b*np.array([np.cos(k*np.pi/3),np.sin(k*np.pi/3)]) for k in range(6)]
            for k in range(6): p,q=h[k],h[(k+1)%6];key=tuple(np.round((p+q)*2e3).astype(int));E[key]=(p,q)
    e=np.array(list(E.values()));mid=e.mean(1);k=(f(np.abs(mid[:,0]),mid[:,1])<.003);e=e[k];x=s.front(e[:,:,0].ravel(),e[:,:,1].ravel())[:,0].reshape(-1,2);g=np.isfinite(x).all(1);e,x=e[g],x[g]-rec
    d=e[:,1]-e[:,0];d/=np.linalg.norm(d,axis=1)[:,None];n=np.stack([-d[:,1],d[:,0]],1)*t;V=[];K=len(e)
    for i,sg,dx in((0,-1,0),(1,-1,0),(1,1,0),(0,1,0),(0,-1.4,-back),(1,-1.4,-back),(1,1.4,-back),(0,1.4,-back)): q=e[:,i]+n*sg;V.append(np.column_stack([x[:,i]+dx,q]))
    i=np.arange(K);Q=lambda a,b,c,d:np.concatenate([np.stack([i+a*K,i+b*K,i+c*K],1),np.stack([i+a*K,i+c*K,i+d*K],1)]);m.add(np.concatenate(V),np.concatenate([Q(0,1,2,3),Q(0,4,5,1),Q(3,2,6,7)]),mat)
def slat(s,m,z,w,mat,h=.008,rec=.018,deep=.035,edge=None):
    y=np.linspace(-w,w,33);x=s.front(y,np.full(33,z))[:,0]-rec;hh=h/2
    P=np.stack([np.stack([x+dx,y,0*y+z+dz],-1) for dx,dz in((-deep,-hh*.4),(-.004,-hh),(-.001,-hh*.7),(0,0),(-.001,hh*.7),(-.004,hh),(-deep,hh*.6))],1);grid(m,P,mat)
    if edge: P=np.stack([np.stack([x+dx,y,0*y+z+dz],-1) for dx,dz in((-.001,-hh*.62),(.0015,-hh*.3),(.0015,hh*.3),(-.001,hh*.62))],1);grid(m,P,edge)
def livery(fn):
    """hand-lettered looking panel for the van (invented business, Ofcom drama number)"""
    W,H=2048,512;yy,xx=np.mgrid[0:H,0:W].astype(float);yy=H-yy;im=np.empty((H,W,3));im[:]=(222,222,219)
    def text(t,x,y,h,st,col,slant=0,gap=.36):
        for c in t:
            if c==' ':x+=h*.42;continue
            d=np.full((H,W),1e9);w=h*.56;i0,i1=int(max(0,x-2*st)),int(min(W,x+w+h*slant+2*st));j0,j1=int(H-y-h-2*st),int(H-y+2*st);X,Y=xx[j0:j1,i0:i1],yy[j0:j1,i0:i1];d=np.full(X.shape,1e9)
            for poly in FONT[c]:
                q=np.array(poly)*[w,h/1.6];q=q+np.column_stack([x+q[:,1]*slant,np.full(len(q),y)])
                for a,b in zip(q[:-1],q[1:]): e=b-a;k=np.clip(((X-a[0])*e[0]+(Y-a[1])*e[1])/(e@e),0,1);d=np.minimum(d,np.hypot(X-a[0]-e[0]*k,Y-a[1]-e[1]*k))
            k=np.clip(st/2-d+.5,0,1)[...,None];im[j0:j1,i0:i1]=im[j0:j1,i0:i1]*(1-k)+np.array(col)*k;x+=w+h*gap
        return x
    g=(24,74,58);r=(176,62,36);text('THE BREAD VAN',70,215,196,28,g,.10,.27);im[H-165:H-153,90:1900]=r;text('BAKED HERE DAILY',92,48,72,9,r) if all(c in FONT or c==' ' for c in 'BAKED HERE DAILY') else text('BAKER AND LARDER',92,48,72,9,r);text('01632 960274',1230,48,72,9,g)
    with open(fn,'wb') as f: f.write(b'P6\n%d %d\n255\n'%(W,H));f.write(np.clip(im+.5,0,255).astype(np.uint8).tobytes())
def parts(s,m):
    key=s.key;V=s.var;cap=V.get('mirrorcap',s.paint)
    # number plates on black plinths, slightly proud, with fixing caps
    for front in(1,0):
        y0,z0=(0 if front else s.pry),(s.pfz if front else s.prz);w,h=.26,.0555;f=s.front if front else s.rear;sx=1 if front else -1
        q=f([y0,y0],[z0-h,z0+h]);xs=q[:,0]+sx*(.012 if front else (-.004 if 'prec' in s.rrreg else .012));off=.004
        a,b=(-w,w) if front else(w,-w)
        c=[(xs[0]+sx*off,y0+a,z0-h),(xs[0]+sx*off,y0+b,z0-h),(xs[1]+sx*off,y0+b,z0+h),(xs[1]+sx*off,y0+a,z0+h)]
        quad(m,*c,'car_plate_%s_%s'%('f' if front else 'r',key),uv=[(0,0),(1,0),(1,1),(0,1)])
        for ex,dx,mt in((.0012,.0032,'car_plateedge'),(.010,.006,'car_blacktrim')):
            B=[np.array(p)+[-sx*(dx if mt!='car_plateedge' else .0004),np.sign(p[1]-y0)*ex,(-ex if i<2 else ex)] for i,p in enumerate(c)];C=[p-[sx*(.004 if mt=='car_plateedge' else .035),0,0] for p in B];quad(m,*B,mt)
            for i in range(4): quad(m,B[i],C[i],C[(i+1)%4],B[(i+1)%4],mt)
        for g in(1,-1): stud(m,[.5*(xs[0]+xs[1])+sx*off,y0+g*.170,z0+.028],np.array([sx,0,0.]),.0055,.0018,'car_capw' if front else 'car_capy',10)
        if not front:
            for g in(1,-1): q=s.rear([y0+g*.10],[z0+h+.030])[0];sbox(m,q+[.004,0,0],(.010,.030,.008),'car_lens',.5,n=8)
    # door handles
    for x0,z0 in s.handles:
        for g in(1,-1):
            t=np.linspace(-1,1,21);x=x0-.025+.115*t;p=s.side(x,np.full(21,z0)+.004*t,g);p[:,1]=np.interp(x,x[[0,-1]],p[[0,-1],1])+g*(.030*np.sqrt(np.clip(1-t**6,0,1))-.004)
            k=np.arange(16)*2*np.pi/16;P=np.stack([p+np.array([0,g*.0085*np.sign(np.cos(b))*abs(np.cos(b))**.7,.0145*np.sin(b)])*np.sqrt(np.clip(1-.8*t**8,.05,1))[:,None] for b in k],1);grid(m,P,V.get('handle',s.paint),closed_v=True,flip=g<0)
    # mirrors: painted cap over black base, lit repeater, recessed glass
    mx,mz=s.mirror
    for g in(1,-1):
        b=s.side([mx],[mz-.045],g)[0];c=np.array([mx-.03,b[1]+g*.150,mz+.045])
        def tp(P,g=g):
            Q=P.copy();Q[...,2]*=1+.12*g*P[...,1]/.115*-1;Q[...,0]=np.where(P[...,0]<0,P[...,0]*.45,P[...,0]*(1-.25*(P[...,1]/.115)**2));return Q
        sbox(m,c,(.085,.118,.076),cap,.62,n=26,taper=tp);sbox(m,c+[.002,0,-.022],(.0845,.1185,.060),'car_blacktrim',.62,n=18,taper=tp);sbox(m,c+[.004,g*.002,-.004],(.0855,.1195,.003),'car_indicator_off',.5,n=10,taper=tp)
        yy=np.linspace(0,2*np.pi,49)[:-1];pw=lambda v,e:np.sign(v)*np.abs(v)**e;E=np.stack([0*yy,pw(np.cos(yy),.6)*.100,pw(np.sin(yy),.6)*.060],1);R=rotz(-g*6);cc=c+[-.0385,0,.001]
        v=np.vstack([E@R.T+cc,cc]);m.add(v,[[48,i,(i+1)%48] for i in range(48)],'car_mirror')
        P=np.stack([E*k@R.T+cc+[dx,0,0] for k,dx in((1.0,0),(1.005,-.0045),(1.05,-.0055),(1.10,-.002),(1.12,.006))]);grid(m,P,'car_blacktrim',closed_v=True)
        P=[b-[0,g*.02,0],b+[0,g*.03,.012],c+[.012,-g*.06,-.055]];tube(m,P,[.036,.027,.022],'car_blacktrim',14);sbox(m,b+[.0,g*.002,.002],(.060,.012,.030),'car_blacktrim',.6,n=10)
    # wipers: flat blade with rubber lip, cranked arm, pivot cap; washer jets
    for y0,y1 in s.wipers:
        t=np.linspace(0,1,25);y=y0+(y1-y0)*t;x=s.cowlx-s.bow*y*y-.04-.055*np.sin(t*np.pi*.5)-.02*t;p=s.top(x,y);nn=unitn(s,p);p=p+nn*.0025;fw=np.cross(nn,np.gradient(p,axis=0));fw/=np.linalg.norm(fw,axis=1)[:,None];k=.35+.65*np.sin(np.pi*np.clip(t,.03,.97))**.5
        P=np.stack([p,p+nn*.008,p+nn*.0085+fw*.006*k[:,None],p+nn*(.0085+.008*k[:,None]),p+nn*.0085-fw*.006*k[:,None],p+nn*.008],1);grid(m,P,'car_rubber',closed_v=False)
        h=s.top([s.cowlx-.02-s.bow*y0*y0],[y0*.98-.02])[0]+[0,0,.012];e=p[12]+nn[12]*.020;d=(e-h);path=np.array([h+[0,0,.004],h+d*.22+[0,0,.012],h+d*.6+[0,0,.012],e]);sd=np.cross(d,nn[12]);sd/=np.linalg.norm(sd)
        w=np.array([.011,.010,.0065,.005])[:,None];th=np.array([.006,.005,.004,.003])[:,None];P=np.stack([path+sd*w-nn[12]*th,path+sd*w*.8+nn[12]*th,path-sd*w*.8+nn[12]*th,path-sd*w-nn[12]*th],1);grid(m,P,'car_blacktrim',closed_v=True,smooth=False)
        lathe(m,[(.016,-.012),(.015,.008),(.011,.013),(.0005,.014)],'car_blacktrim',n=20,c=h);sbox(m,e-nn[12]*.005,(.009,.020,.006),'car_blacktrim',.5,n=8)
    if s.rg and s.rwiper:
        z0=s.rg[0]-.012;y=np.linspace(0,.30,11);z=z0+.055+.02*(y/.3);p=s.rear(y-.02,z);tube(m,p+[-.010,0,0],.005,'car_rubber',8);h=s.rear([.0],[z0-.012])[0];tube(m,[h+[-.022,0,0],.5*(h+p[5])+[-.026,0,.004],p[5]+[-.018,0,0]],[.011,.008,.005],'car_blacktrim',8);sbox(m,h+[-.008,0,0],(.018,.022,.022),'car_blacktrim',.8,12)
    for y in(-.28,.28): p=s.top([s.cowlx+.06-s.bow*y*y],[y]);p[0,2]=max(p[0,2],float(s.H(np.array([s.cowlx+.06]),np.array([.28]))[0]));sbox(m,p[0]+[0,0,.003],(.012,.010,.005),'car_blacktrim',.6,n=8)
    # head lamps: units behind the clear cover, light guides
    for (ya,z0,r,kind) in s.lamps:
        for g in(1,-1): q=s.front([g*ya],[z0])[0];headunit(m,q+[-.020-r*.35,0,0],r,kind,g)
    for a in V.get('guides',()): guide(s,m,s.fregs['lampF'],True,**a)
    for a in V.get('rguides',()): guide(s,m,s.rregs['tail'],False,**a)
    # fog lamps in the bumper pockets
    if V.get('fog'):
        ya,z0,r=s.fogpos
        for g in(1,-1): q=s.front([g*ya],[z0])[0]+[-.012,0,0];headunit(m,q,r,V['fog'],g)
    # parking sensors
    for front in(1,0):
        for y in((-.62,-.24,.24,.62) if V.get('sensors',1) else ()):
            z=s.senz[0 if front else 1];q=(s.front if front else s.rear)([y],[z])[0];nn=unitn(s,q)[0];stud(m,q,nn,.0125,.0006,'car_gap',20);stud(m,q,nn,.0108,.0016,V.get('senmat',s.paint),20)
    # grilles
    for (w0,w1,z0,z1,nb) in s.slats:
        for i in range(nb): slat(s,m,z0+(z1-z0)*(i+.5)/nb,w0+(w1-w0)*(i+.5)/nb,'car_gloss' if nb<3 else 'car_blacktrim',edge=V.get('slatedge'))
    for n,cell,mt in V.get('honey',()): honey(s,m,s.ffreg[n],cell,mt)
    if V.get('slatedge') or V.get('honey'): q=s.front([0],[s.radz])[0];stud(m,q+[-.012,0,0],np.array([1.,0,0]),.040,.004,'car_gloss',28) # radar cover, no badge
    # roof
    if s.rails:
        x=np.linspace(s.rails[0],s.rails[1],40);t=np.linspace(-1,1,40)
        for g in(1,-1):
            p=s.top(x,g*(s.ditch(x)-.005));p[:,2]+=.036*np.clip((1-t**8),0,1)-.004;tube(m,p,.0125,V.get('rail','car_satin'),14)
            for u in(1,13,26,38): tube(m,[p[u]-[0,0,.035],p[u]],.012,'car_blacktrim',8)
    if V.get('roofbox'):
        zr=float(s.top([-.7],[0])[0][2]);
        for x in(-1.15,-.30):
            y=np.linspace(-1,1,15);P=np.stack([np.stack([0*y+x+dx,.665*y,zr+.044-.030*y**8+dz],1) for dx,dz in((-.035,0),(-.028,.012),(.028,.012),(.035,0),(.028,-.010),(-.028,-.010))],1);grid(m,P,'car_satin',closed_v=True)
        def tp(P): Q=P.copy();u=P[...,0]/.98;Q[...,2]*=1-.42*np.clip(u,0,1)**2*(P[...,2]>0)-.10*(P[...,2]>0)*np.clip(-u,0,1)**3;Q[...,1]*=1-.10*np.clip(u,0,1)**2;return Q
        c=np.array([-.72,.0,zr+.205]);sbox(m,c,(.98,.385,.165),'car_boxtop',.30,n=40,taper=tp);sbox(m,c-[0,0,.052],(.972,.3805,.115),'car_blacktrim',.26,n=30,taper=lambda P:np.where(np.array([1,0,0])>0,P,P));sbox(m,c-[0,0,.004],(.985,.3885,.0035),'car_gap',.26,n=24,taper=lambda P:P*[1,1,1])
        for x in(-.55,.40): sbox(m,c+[x,-.386,-.03],(.030,.006,.012),'car_satin',.5,n=8)
    if V.get('rack'): # van roof bars, ladder and conduit tube
        for x in(-1.80,-1.00,-.20):
            zr=float(s.top([x],[0])[0][2]);tube(m,[(x,-.735,zr-.035),(x,-.70,zr+.085),(x,.70,zr+.085),(x,.735,zr-.035)],.016,'car_alu',10)
            for g in(1,-1): box(m,(x-.035,g*.735-.03,zr-.075),(x+.035,g*.735+.03,zr-.030),'car_blacktrim')
        zr=float(s.top([-1.],[0])[0][2])+.135
        for y in(-.45,-.08): sbox(m,(-.92,y,zr),(1.22,.014,.034),'car_alu',.12,n=8)
        for x in np.arange(-2.0,.20,.27): tube(m,[(x,-.45,zr),(x,-.08,zr)],.014,'car_alu',8)
        for y in(-.40,-.13): sbox(m,(-.80,y,zr+.062),(1.12,.013,.030),'car_alu',.12,n=8)
        for x in np.arange(-1.8,.25,.27): tube(m,[(x,-.40,zr+.062),(x,-.13,zr+.062)],.013,'car_alu',8)
        tube(m,[(-2.02,.42,zr+.03),(.05,.42,zr+.03)],.060,'car_pipe',24);tube(m,[(-2.03,.42,zr+.03),(-1.98,.42,zr+.03)],.065,'car_gloss',24)
        for x in(-1.72,-.35): ribbon(m,[(x,-.50,zr-.045),(x,-.47,zr+.036),(x,-.42,zr+.095),(x,-.11,zr+.095),(x,-.05,zr+.036),(x,-.03,zr-.045)],[1,0,0],.026,'car_strap')
    if s.fin:
        x0=s.fin;t=np.linspace(0,1,13);b=s.top([x0],[0])[0];P=[]
        for k in t: L=.075*(1-k**1.5)+.012;xo=-.045*k;a=np.arange(20)*2*np.pi/20;P.append(np.stack([x0+xo+L*np.cos(a),.018*(1-k*.8)*np.sin(a),0*a+b[2]-.006+.062*k],1))
        grid(m,np.array(P),V.get('finmat',s.paint),closed_v=True,flip=True)
    if V.get('towbar'): q=s.rear([0],[.42])[0];tube(m,[q+[.10,0,-.03],q+[-.05,0,-.03],q+[-.085,0,.0],q+[-.09,0,.05]],.016,'car_blacktrim',12);sphere(m,q+[-.09,0,.075],.025,'car_chrome',16);box(m,q+[-.012,-.07,-.075],q+[.05,.07,-.02],'car_blacktrim')
    for yy,rr in V.get('exhaust',()): q=s.rear([yy],[s.exz])[0];tube(m,[q+[.12,0,0],q+[-.010,0,0]],rr,'car_satin',28,cap=False);tube(m,[q+[.12,0,0],q+[-.0105,0,0]],rr*.90,'car_gap',28,cap=False);disc(m,q+[.05,0,0],rr*.95,'x','car_gap',16)
def build(key):
    base,over,var,drv=VARIANT[key];cfg=copy.deepcopy(CONF[base])
    for k,v in over.items(): # nested dictionaries are merged; None deletes an entry
        if isinstance(v,dict): cfg[k]={a:b for a,b in {**cfg[k],**v}.items() if b is not None}
        else: cfg[k]=v
    c=Car(**cfg);c.key=key;c.var=var;c.drv=drv;c.paint='car_paint_'+key.split('_')[1];m=Mesh()
    c.body(m,c.h);wells(c,m);interior(c,m);parts(c,m)
    for ax in(c.xf,c.xr):
        for sg in(1,-1): wheel(m,(ax,sg*(c.track-c.tw/2),c.Rt),sg,c.Rt,c.Rrim,c.tw,var['wheel'])
    V=np.concatenate(m.V);print('%s  size x %.3f y(body) %.3f z %.3f  lo %s hi %s  Rw=%.3f'%(key,*(np.array([c.P[:,0].max()-c.P[:,0].min(),2*c.P[:,1].max(),c.P[:,2].max()])),V.min(0).round(3),V.max(0).round(3),c.Rt))
    if '-v' in os.environ.get('CARS',''):
        for i,n in enumerate(m.names): print('   ',n,sum(int((a==i).sum()) for a in m.M))
    m.save(os.path.join(OUT,'car_%s.msh'%key))
PLATES={'hatch_red':'QX24 HVE','hatch_blue':'QC71 LKT','suv_white':'QN73 PDR','suv_grey':'QE22 BXA','van_white':'QA70 TRK'}
# ---------------------------------------------------------------- the three bodies
def bonnet(x1,k,a1,side,xb):
    """bonnet outline (x,|y|): front edge x1-k*a^2 out to a1, side control points [(x,a)], back edge hidden under the cowl"""
    c=Curve(side,.06);xs=np.linspace(side[0][0],xb,12);f=[(x1-k*a*a,a) for a in np.linspace(0,a1,12)]
    return ([(xb,-.3),(x1,-.3)]+f+[(x,float(c(x))) for x in xs],.03)
REG=dict(grl2='grille',lampF='lampF',drl='drl',grl='grille',upg='gloss',pock='pocket',lip='trim',tail='tail',taillit='taillit',tailind='tailind',tailclear='tailclear',prec='prec',diff='trim',refl='refl',chmsl='chmsl',pgl='gloss',skid='silver')
CONF={}
CONF['hatch']=dict(pry=0,crease=(.791,.805,.819),rearglass='car_glass',barn=0,rails=None,h=.0290,xf=1.235,xr=-1.345,Rt=.32,Rrim=.222,tw=.205,Ra=.358,fine=.0195,track=.872,L=2.05,Ht=1.47,fl=.17,slope=.035,flare=.016,bow=.30,crown=.045,creaseH=.007,
 kshoulder=.09,kend=.16,krail=.13,kback=.05,kbelt=.045,clad=0,regmat=REG,sideglass='car_glass',
 curves=dict(
  plan=([(-2.05,.835),(-1.75,.868),(-1.35,.886),(-.9,.878),(-.3,.874),(.4,.873),(.85,.878),(1.23,.884),(1.6,.868),(1.9,.835),(2.05,.80)],.12),
  sect=([(.10,-.10),(.17,-.040),(.23,-.012),(.30,-.006),(.345,-.012),(.40,-.027),(.52,-.018),(.64,-.012),(.74,-.016),(.785,-.010),(.805,.000),(.83,-.012),(.90,-.036),(1.0,-.085),(1.1,-.15)],.0085),
  belt=([(-2.05,.985),(-1.6,.985),(-1.0,.965),(-.4,.940),(.3,.918),(.9,.900),(1.3,.880),(1.6,.852),(1.85,.812),(2.05,.755)],.10),
  hood=([(-2.05,.99),(-1.0,.99),(.6,1.01),(.95,1.008),(1.25,.982),(1.55,.940),(1.8,.888),(1.93,.835),(2.05,.755)],.06),
  gplan=([(-2.1,.60),(-1.8,.668),(-1.5,.720),(-1.0,.775),(-.5,.800),(.1,.808),(.5,.800),(.9,.775),(1.2,.735)],.12),
  tumble=([(-.2,-.05),(0,0),(.1,.026),(.2,.060),(.3,.104),(.4,.160),(.5,.235),(.6,.33)],.03),
  roof=([(-2.2,1.235),(-1.8,1.335),(-1.4,1.405),(-.9,1.452),(-.4,1.470),(.0,1.458),(.25,1.425),(.62,1.245),(.95,1.070),(1.2,.935)],.075),
  nose=([(.12,1.90),(.18,1.965),(.24,2.005),(.32,2.025),(.45,2.040),(.58,2.045),(.68,2.030),(.75,2.000),(.83,1.94),(.95,1.82)],.022),
  fdrop=([(0,0),(.2,.006),(.4,.032),(.6,.085),(.75,.160),(.85,.26),(.95,.42)],.05),
  tail=([(.2,-1.93),(.30,-2.005),(.42,-2.040),(.56,-2.045),(.63,-2.035),(.665,-2.000),(.75,-1.985),(.9,-1.965),(1.05,-1.935)],.012),
  rdrop=([(0,0),(.3,.008),(.5,.030),(.7,.090),(.85,.20),(.95,.36)],.05),
  gtail=([(.8,-1.92),(.98,-1.945),(1.10,-1.890),(1.25,-1.785),(1.36,-1.695),(1.5,-1.55)],.03),
  gdrop=([(0,0),(.3,.010),(.5,.040),(.65,.09),(.8,.19)],.04),
  floor=([(-2.1,.30),(-1.9,.25),(-1.6,.19),(-1,.165),(1.5,.165),(1.8,.175),(2.1,.19)],.05),
  sill=([(-2.05,.235),(2.05,.235)],.02),
  ditch=([(-1.75,.545),(-1.2,.572),(-.5,.585),(0,.582),(.3,.575)],.05)),
 ditchx=(-1.66,.05),spoiler=(-1.845,.585,.026),fin=-1.42,
 doors=[([(.985,.285),(1.015,.60),(.985,.86),(.93,.955),(.20,1.375),(-.10,1.425),(-.085,1.0),(-.085,.285)],.035),([(-.085,.285),(-.085,1.0),(-.10,1.425),(-.80,1.415),(-1.21,1.345),(-1.31,1.02),(-1.13,.80),(-.92,.60),(-.90,.285)],.035)],
 dlo=([(.865,.943),(.785,1.005),(.155,1.340),(-.30,1.372),(-.80,1.360),(-1.18,1.300),(-1.46,1.090),(-1.40,1.040),(-.90,.992),(.0,.962)],.022),
 wins=[([(.605,.968),(.605,1.080),(.13,1.330),(-.045,1.342),(-.030,.976)],.016),([(-.140,.978),(-.155,1.345),(-.30,1.358),(-.80,1.347),(-1.00,1.322),(-1.075,1.02),(-.90,1.006)],.016),([(.79,.962),(.74,1.008),(.640,1.060),(.640,.967)],.012),([(-1.055,1.300),(-1.165,1.286),(-1.40,1.095),(-1.35,1.058),(-1.125,1.030)],.014)],
 wsin=.052,wstop=1.385,wsbot=.016,cowlx=1.13,cowla=.69,
 rg=(1.015,1.325,.080),rgcurve=.03,rwiper=1,
 bonnet=bonnet(1.93,.30,.575,[(1.72,.655),(1.5,.70),(1.25,.715),(1.05,.695),(.90,.665)],.90),
 fregs=dict(lampF=([(.555,.690),(.530,.742),(.62,.788),(.90,.840),(1.24,.880),(1.29,.874),(1.18,.808),(.95,.728),(.80,.690)],.014),drl=([(.575,.697),(.80,.697),(.95,.734),(1.10,.788),(1.095,.800),(.94,.747),(.80,.710),(.57,.710)],.003)),
 rregs=dict(tail=([(.585,.800),(.600,.935),(.80,.955),(1.05,.965),(1.13,.945),(1.06,.850),(.90,.785),(.66,.770)],.018),taillit=([(.62,.905),(.625,.925),(.82,.940),(1.04,.946),(1.03,.925),(.83,.915)],.006),tailind=([(.62,.80),(.625,.835),(.80,.845),(.80,.808)],.006),tailclear=([(.62,.848),(.625,.872),(.80,.882),(.80,.857)],.006),refl=([(.62,.445),(.62,.475),(.82,.480),(.82,.45)],.006)),
 ffreg=dict(grl=([(0,.265),(.44,.265),(.56,.300),(.50,.455),(.44,.490),(0,.490),(-.3,.49),(-.3,.265)],.03),upg=([(0,.668),(.45,.676),(.548,.697),(.522,.742),(.42,.738),(0,.735),(-.3,.735),(-.3,.668)],.008),pock=([(.625,.290),(.76,.310),(.765,.44),(.70,.475),(.665,.46)],.025),lip=([(-.3,0),(.95,0),(.95,.232),(.60,.236),(.52,.246),(-.3,.246)],.004)),
 rrreg=dict(prec=([(-.3,.745),(.29,.745),(.31,.765),(.285,.905),(.27,.915),(-.3,.915)],.012),diff=([(-.3,0),(.95,0),(.95,.32),(.62,.335),(.52,.405),(-.3,.405)],.02),chmsl=([(-.1,1.351),(.17,1.351),(.17,1.363),(-.1,1.363)],.003)),
 gate=([(-.3,.690),(.54,.690),(.60,.725),(.575,.80),(.592,.95),(.60,1.02),(.55,1.36),(.50,1.50),(-.3,1.5)],.03),
 lines=[(1.455,.520,1.655,.812),(-1.62,.585,-1.76,.690),(-1.76,.690,-1.99,.690)],
 handles=[(.055,.862),(-.955,.892)],fuel=(-1.60,.80),mirror=(.70,.985),pfz=.590,prz=.828,exz=.3,
 lamps=[(.645,.753,.037,1),(.740,.768,.035,2)],slats=[(.50,.50,.27,.485,6)],wipers=[(.52,-.10),(-.04,-.60)],
 rearx=-.92,rearw=-1.70,rows=1,hip=(.04,.54),dashz=.955,senz=(.545,.505),radz=.380,fogpos=(.702,.385,.030))
CONF['suv']=dict(pry=0,crease=(.920,.935,.950),rearglass='car_glass',barn=0,rails=(-1.62,.10),h=.0336,xf=1.36,xr=-1.27,Rt=.34,Rrim=.232,tw=.22,Ra=.383,fine=.0230,track=.905,L=2.2,Ht=1.63,fl=.24,slope=.028,flare=.020,bow=.28,crown=.045,creaseH=.012,
 kshoulder=.08,kend=.15,krail=.12,kback=.05,kbelt=.04,clad=.045,regmat=REG,sideglass='car_glass',
 curves=dict(
  plan=([(-2.2,.850),(-1.85,.885),(-1.4,.902),(-.9,.892),(-.3,.888),(.4,.888),(.9,.892),(1.35,.900),(1.75,.888),(2.05,.855),(2.2,.82)],.12),
  sect=([(.18,-.09),(.24,-.036),(.32,-.012),(.42,-.004),(.47,-.012),(.53,-.030),(.65,-.020),(.78,-.012),(.875,-.017),(.915,-.010),(.935,.000),(.96,-.012),(1.03,-.036),(1.12,-.085),(1.22,-.15)],.0085),
  belt=([(-2.2,1.115),(-1.6,1.110),(-1.0,1.085),(-.4,1.060),(.3,1.040),(.9,1.030),(1.35,1.015),(1.7,.990),(1.95,.955),(2.2,.900)],.10),
  hood=([(-2.2,1.12),(-1.0,1.12),(.6,1.135),(.95,1.135),(1.3,1.118),(1.65,1.085),(1.92,1.035),(2.06,.975),(2.2,.86)],.055),
  gplan=([(-2.2,.655),(-1.9,.715),(-1.5,.765),(-1.0,.805),(-.5,.822),(.1,.828),(.5,.822),(.9,.800),(1.25,.765)],.12),
  tumble=([(-.2,-.05),(0,0),(.1,.024),(.2,.056),(.3,.097),(.4,.150),(.5,.220),(.6,.31)],.03),
  roof=([(-2.3,1.46),(-1.9,1.545),(-1.4,1.602),(-.9,1.628),(-.4,1.633),(.02,1.612),(.27,1.572),(.66,1.375),(1.0,1.205),(1.3,1.050)],.075),
  nose=([(.18,2.03),(.24,2.10),(.32,2.15),(.42,2.175),(.55,2.190),(.72,2.198),(.84,2.185),(.91,2.150),(.98,2.09),(1.1,1.96)],.022),
  fdrop=([(0,0),(.2,.005),(.4,.026),(.6,.072),(.75,.145),(.86,.25),(.96,.42)],.05),
  tail=([(.26,-2.07),(.36,-2.15),(.48,-2.185),(.66,-2.192),(.73,-2.180),(.765,-2.140),(.86,-2.128),(1.0,-2.110),(1.2,-2.07)],.012),
  rdrop=([(0,0),(.3,.007),(.5,.026),(.7,.080),(.86,.19),(.97,.36)],.05),
  gtail=([(.9,-2.09),(1.10,-2.085),(1.24,-2.030),(1.40,-1.945),(1.52,-1.870),(1.7,-1.75)],.03),
  gdrop=([(0,0),(.3,.010),(.5,.038),(.65,.085),(.8,.18)],.04),
  floor=([(-2.2,.38),(-2.0,.33),(-1.7,.26),(-1,.225),(1.5,.225),(1.9,.245),(2.2,.27)],.05),
  sill=([(-2.2,.375),(-.9,.335),(.9,.335),(2.2,.375)],.05),
  ditch=([(-1.75,.585),(-1.2,.610),(-.5,.622),(0,.618),(.3,.605)],.05)),
 ditchx=(-1.80,.10),spoiler=(-2.01,.62,.030),fin=-1.50,
 doors=[([(1.06,.375),(1.095,.70),(1.065,.97),(1.00,1.075),(.24,1.52),(-.08,1.585),(-.065,1.1),(-.065,.375)],.035),([(-.065,.375),(-.065,1.1),(-.08,1.585),(-.80,1.580),(-1.21,1.505),(-1.32,1.16),(-1.12,.90),(-.90,.70),(-.86,.375)],.035)],
 dlo=([(.945,1.066),(.865,1.130),(.200,1.492),(-.30,1.530),(-.90,1.524),(-1.45,1.468),(-1.76,1.250),(-1.70,1.180),(-.90,1.112),(.0,1.082)],.022),
 wins=[([(.665,1.090),(.665,1.212),(.17,1.480),(-.025,1.496),(-.010,1.098)],.016),([(-.120,1.100),(-.135,1.500),(-.30,1.516),(-.85,1.510),(-1.07,1.488),(-1.12,1.150),(-.90,1.128)],.016),([(.865,1.084),(.815,1.132),(.700,1.194),(.700,1.089)],.012),([(-1.125,1.472),(-1.42,1.442),(-1.70,1.250),(-1.65,1.206),(-1.175,1.160)],.014)],
 wsin=.050,wstop=1.535,wsbot=.016,cowlx=1.215,cowla=.715,
 rg=(1.160,1.485,.075),rgcurve=.03,rwiper=1,
 bonnet=bonnet(2.085,.27,.62,[(1.86,.695),(1.62,.730),(1.35,.742),(1.10,.722),(.95,.695)],.95),
 fregs=dict(lampF=([(.600,.820),(.575,.905),(.66,.930),(.95,.965),(1.22,.992),(1.26,.980),(1.16,.915),(.96,.838),(.86,.820)],.012),drl=([(.615,.913),(.66,.918),(.95,.952),(1.17,.975),(1.17,.963),(.95,.940),(.66,.905),(.612,.899)],.003)),
 rregs=dict(tail=([(.605,.935),(.605,1.070),(.80,1.085),(1.13,1.095),(1.20,1.075),(1.12,.985),(.95,.925),(.68,.915)],.014),taillit=([(.63,1.030),(.63,1.052),(.82,1.066),(1.09,1.074),(1.07,1.052),(.83,1.045)],.005),tailind=([(.63,.938),(.63,.968),(.83,.976),(.83,.946)],.004),tailclear=([(.63,.982),(.63,1.010),(.83,1.018),(.83,.990)],.004),refl=([(.64,.545),(.64,.572),(.86,.576),(.86,.549)],.005)),
 ffreg=dict(grl=([(0,.455),(.60,.455),(.64,.480),(.57,.590),(.52,.612),(0,.612),(-.3,.612),(-.3,.455)],.02),grl2=([(0,.712),(.42,.712),(.500,.765),(.560,.835),(.585,.905),(.52,.918),(0,.912),(-.3,.912),(-.3,.712)],.018),pock=([(.665,.60),(.80,.62),(.80,.715),(.73,.735),(.675,.70)],.02),lip=([(-.3,0),(.95,0),(.95,.395),(.70,.402),(.62,.432),(-.3,.432)],.004),skid=([(-.3,.30),(.40,.30),(.46,.372),(-.3,.372)],.02)),
 rrreg=dict(prec=([(-.3,.855),(.29,.855),(.31,.875),(.285,1.015),(.27,1.025),(-.3,1.025)],.012),diff=([(-.3,0),(.95,0),(.95,.50),(.62,.51),(.56,.575),(-.3,.575)],.02),skid=([(-.3,.36),(.42,.36),(.38,.445),(-.3,.445)],.02),chmsl=([(-.1,1.519),(.17,1.519),(.17,1.531),(-.1,1.531)],.003)),
 gate=([(-.3,.795),(.55,.795),(.615,.83),(.595,.92),(.612,1.08),(.62,1.15),(.575,1.52),(.53,1.66),(-.3,1.66)],.03),
 lines=[(1.615,.600,1.80,.905),(-1.60,.635,-1.80,.795),(-1.80,.795,-2.10,.795)],
 handles=[(.075,.995),(-.925,1.020)],fuel=(-1.60,.93),mirror=(.79,1.110),pfz=.665,prz=.938,exz=.4,
 lamps=[(.690,.868,.032,1),(.780,.880,.030,2)],slats=[(.40,.53,.725,.905,4),(.58,.55,.465,.605,4)],wipers=[(.54,-.10),(-.04,-.62)],
 rearx=-.93,rearw=-1.80,rows=1,hip=(.06,.70),dashz=1.075,senz=(.655,.640),radz=.810,fogpos=(.735,.668,.030))
CONF['van']=dict(pry=.36,crease=(),rearglass='car_glass_priv',barn=.52,rails=None,h=.0310,xf=1.33,xr=-1.42,Rt=.32,Rrim=.205,tw=.20,Ra=.362,fine=.0195,track=.895,L=2.2,Ht=1.80,fl=.18,slope=.010,flare=.016,bow=.26,crown=.030,creaseH=.008,
 kshoulder=.09,kend=.13,krail=.10,kback=.06,kbelt=.05,clad=0,regmat=REG,sideglass='car_glass',
 curves=dict(
  plan=([(-2.2,.885),(-1.85,.900),(-1.4,.906),(-.9,.906),(-.3,.903),(.4,.898),(.9,.894),(1.35,.898),(1.75,.880),(2.05,.850),(2.2,.82)],.12),
  sect=([(.12,-.10),(.18,-.036),(.25,-.010),(.33,-.004),(.38,-.010),(.44,-.022),(.60,-.014),(.72,-.006),(.80,-.004),(.90,-.010),(1.0,-.020),(1.10,-.040),(1.2,-.08)],.012),
  belt=([(-2.2,1.06),(-1.0,1.06),(-.4,1.055),(.3,1.045),(.8,1.03),(1.35,.985),(1.7,.945),(1.95,.895),(2.2,.820)],.10),
  hood=([(-2.2,1.05),(.6,1.09),(.95,1.110),(1.25,1.105),(1.6,1.055),(1.88,.985),(2.05,.905),(2.2,.79)],.06),
  gplan=([(-2.3,.862),(-1.9,.872),(-1.0,.876),(-.3,.874),(.2,.862),(.6,.845),(.95,.815),(1.35,.770)],.12),
  tumble=([(-.2,-.01),(0,0),(.1,.006),(.2,.014),(.3,.026),(.4,.042),(.5,.062),(.6,.086),(.7,.12),(.8,.16)],.03),
  roof=([(-2.4,1.770),(-1.8,1.790),(-1.0,1.800),(-.3,1.798),(.25,1.770),(.52,1.715),(.90,1.440),(1.25,1.185),(1.45,1.04)],.075),
  nose=([(.13,2.03),(.19,2.10),(.27,2.15),(.36,2.180),(.50,2.196),(.66,2.196),(.76,2.175),(.83,2.140),(.92,2.08),(1.05,1.95)],.025),
  fdrop=([(0,0),(.2,.006),(.4,.032),(.6,.090),(.75,.170),(.86,.28),(.96,.45)],.05),
  tail=([(.22,-2.12),(.32,-2.17),(.44,-2.195),(.50,-2.195),(.535,-2.165),(.58,-2.150),(.9,-2.145),(1.2,-2.13)],.012),
  rdrop=([(0,0),(.3,.004),(.5,.012),(.7,.030),(.85,.075),(.95,.16)],.05),
  gtail=([(.9,-2.12),(1.10,-2.135),(1.4,-2.110),(1.6,-2.080),(1.8,-2.03)],.05),
  gdrop=([(0,0),(.3,.004),(.5,.012),(.7,.030),(.85,.075),(.95,.16)],.05),
  floor=([(-2.2,.30),(-2.0,.25),(-1.7,.20),(-1,.175),(1.5,.175),(1.9,.19),(2.2,.21)],.05),
  sill=([(-2.2,.255),(2.2,.255)],.05),
  ditch=([(-2.1,.70),(-1.2,.712),(-.5,.712),(0,.705),(.3,.690)],.05)),
 ditchx=(-2.05,.20),spoiler=None,fin=-.10,
 doors=[([(1.03,.30),(1.055,.62),(1.03,.95),(.98,1.06),(.52,1.545),(.38,1.655),(.10,1.690),(.055,1.60),(.055,.30)],.04),([(.035,.30),(.035,1.690),(-.85,1.700),(-.85,.30)],.045)],
 dlo=([(1.000,1.055),(.930,1.130),(.510,1.500),(.385,1.565),(.135,1.580),(.135,1.030),(.6,1.030)],.03),
 wins=[([(.735,1.062),(.735,1.265),(.480,1.495),(.375,1.540),(.165,1.552),(.165,1.058)],.02),([(.920,1.076),(.880,1.128),(.770,1.225),(.770,1.070)],.012)],
 wsin=.055,wstop=1.665,wsbot=.016,cowlx=1.345,cowla=.70,
 rg=(1.100,1.560,.125),rgcurve=0,rwiper=0,
 bonnet=bonnet(2.075,.30,.60,[(1.84,.675),(1.60,.715),(1.35,.725),(1.18,.705),(1.05,.680)],1.05),
 fregs=dict(lampF=([(.590,.700),(.560,.830),(.66,.880),(.90,.935),(1.16,.975),(1.21,.960),(1.14,.880),(.95,.760),(.84,.700)],.016)),
 rregs=dict(tail=([(.775,.68),(.775,1.10),(.795,1.12),(.92,1.13),(.985,1.10),(.970,.70),(.93,.665),(.80,.665)],.014),taillit=([(.80,1.03),(.80,1.075),(.93,1.075),(.93,1.03)],.006),tailind=([(.80,.90),(.80,.97),(.94,.97),(.94,.90)],.006),tailclear=([(.80,.80),(.80,.87),(.94,.87),(.94,.80)],.006),refl=([(.64,.385),(.64,.412),(.84,.416),(.84,.389)],.005)),
 ffreg=dict(grl=([(0,.285),(.52,.285),(.60,.315),(.55,.465),(.50,.495),(0,.495),(-.3,.495),(-.3,.285)],.03),upg=([(0,.715),(.42,.715),(.530,.735),(.555,.80),(.52,.822),(0,.812),(-.3,.812),(-.3,.715)],.015),pock=([(.675,.32),(.82,.34),(.82,.45),(.74,.485),(.69,.465)],.02),lip=([(-.3,0),(.95,0),(.95,.262),(.62,.264),(.55,.272),(-.3,.272)],.004)),
 rrreg=dict(diff=([(-.3,0),(.95,0),(.95,.32),(-.3,.32)],.01),step=([(-.3,.440),(.70,.440),(.70,.515),(-.3,.515)],.01),chmsl=([(-.1,1.700),(.12,1.700),(.12,1.715),(-.1,1.715)],.003)),
 gate=([(-.3,.545),(.72,.545),(.755,.60),(.755,1.60),(.70,1.715),(-.3,1.715)],.04),
 lines=[(1.575,.590,1.785,.880),(-1.75,.52,-2.12,.545)],
 handles=[(.215,.915),(-.62,.915)],fuel=(-1.05,.80),mirror=(.86,1.130),pfz=.600,prz=.70,exz=.3,
 lamps=[(.665,.775,.042,1),(.752,.850,.034,2)],slats=[(.56,.57,.295,.485,5),(.45,.52,.725,.805,2)],wipers=[(.56,-.10),(-.04,-.62)],
 rearx=-.93,rearw=-.45,rows=0,hip=(.21,.84),dashz=1.130,senz=(.55,.48),radz=.380,fogpos=(.752,.400,.032))
CONF['van']['regmat']=dict(REG,step='trim')
# five characters on three bodies: (body, geometry overrides, equipment, driver (mesh/driver_*.msh, stand-in))
VARIANT=dict(
 hatch_red=('hatch',dict(fregs=dict(drl=None),lamps=[(.645,.750,.034,1),(.745,.768,.032,1)]), # warm hatch: black roof, honeycomb grille, twin-spoke wheels, privacy glass
  dict(wheel='twin',seats=('car_seat','car_seat2','car_pipered'),dash2='car_dash',roofpaint='car_paint_black',finmat='car_paint_black',mirrorcap='car_paint_black',honey=[('grl',.026,'car_gloss')],guides=[dict(front=1)][:0]+[dict(sides=(1,),mat='car_drl',ins=.010)],
   rguides=[dict(sides=(1,-1),mat='car_tailguide',ins=.012,loop=True)],fog=2,privacy=1,exhaust=[(.50,.034),(.42,.034)],clutter=('coat',)),('driver_a',('cyc_b','car_shirt'))),
 hatch_blue=('hatch',dict(fregs=dict(drl=None,lampF=([(.575,.682),(.545,.775),(.66,.815),(.92,.858),(1.17,.884),(1.21,.868),(1.10,.785),(.92,.712),(.80,.682)],.022)),lamps=[(.640,.748,.041,2),(.742,.776,.036,2)], # older family runabout: wheel trims, halogen lamps, black mirrors, rubbing strips
   rregs=dict(tail=([(.585,.770),(.600,.945),(.70,.985),(.86,.980),(.98,.90),(.92,.80),(.80,.765)],.02),taillit=([(.62,.915),(.625,.950),(.79,.958),(.81,.922)],.006),tailind=([(.62,.855),(.625,.895),(.81,.905),(.81,.865)],.006),tailclear=([(.62,.795),(.625,.835),(.80,.845),(.80,.805)],.006)),slats=[(.50,.50,.27,.485,7)]),
  dict(wheel='cover',seats=('car_seat','car_seat3','car_seat'),dash2='car_liner2',lampin='car_lampback',mirrorcap='car_blacktrim',handle='car_blacktrim',strip=([(-.93,.505),(.83,.505),(.85,.530),(.83,.562),(-.93,.562),(-.95,.53)],.012),fog=0,sensors=0,clutter=('child','box')),('driver_b',('cyc_a','car_shirt2'))),
 suv_white=('suv',dict(fregs=dict(drl=None),lamps=[(.715,.874,.021,3)]), # smart SUV: bright trim, glass roof, turbine wheels, pale leather
  dict(wheel='turb',seats=('car_leather','car_leather','car_seat'),dash2='car_leather2',wtrim='car_satin',pano=([(-1.35,-.3),(-1.35,.50),(.03,.50),(.03,-.3)],.05),slatedge='car_chrome',guides=[dict(sides=(1,),mat='car_drl',ins=.012),dict(sides=(-1,),mat='car_drl',ins=.012,a1=.80)],
   rguides=[dict(sides=(1,-1),mat='car_tailguide',ins=.010,loop=True)],fog=1,cup=1,clutter=('bag',)),('driver_b',('cyc_b','car_shirt3'))),
 suv_grey=('suv',dict(fregs=dict(drl=None),slats=[]), # outdoor SUV: roof box, tow ball, black mesh grilles, dark wheels, road dirt
  dict(wheel='five',seats=('car_seat','car_seat3','car_seat'),dash2='car_dash',honey=[('grl2',.034,'car_blacktrim'),('grl',.034,'car_blacktrim')],guides=[dict(sides=(-1,),mat='car_drl',ins=.012)],rguides=[dict(sides=(-1,),mat='car_tailguide',ins=.012)],rail='car_blacktrim',mirrorcap='car_paint_black',
   roofbox=1,towbar=1,fog=1,clutter=('box','coat')),('driver_a',('cyc_a','car_shirt'))),
 van_white=('van',dict(ffreg=dict(lip=([(-.3,0),(.98,0),(.98,.583),(-.3,.583)],.004)),rrreg=dict(diff=([(-.3,0),(.98,0),(.98,.44),(-.3,.44)],.01)),lamps=[(.665,.775,.044,2),(.752,.850,.036,2)]), # working van: black bumpers, steel wheels, ladders, sign-written side
  dict(wheel='steel',seats=('car_seat','car_seat3','car_seat'),dash2='car_liner2',mirrorcap='car_blacktrim',handle='car_blacktrim',finmat='car_blacktrim',strip=([(-.98,.480),(.90,.480),(.90,.560),(-.98,.560)],.012),livery=('car_livery',(-1.98,.98,-.02,1.47)),
   rack=1,fog=0,sensors=0,clutter=('dash',),cup=1),('driver_a',('cyc_a','car_shirt3'))))
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True);keys=sys.argv[1:] or list(PLATES)
    for k,txt in PLATES.items(): plate(os.path.join(OUT,'plate_f_%s.ppm'%k),txt,(243,243,240));plate(os.path.join(OUT,'plate_r_%s.ppm'%k),txt,(250,200,20))
    livery(os.path.join(OUT,'livery_van.ppm'));n=min(len(keys),max(1,(os.cpu_count() or 1)//2),4)
    if n>1:
        import multiprocessing as mp
        with mp.Pool(n) as p: p.map(build,keys,1)
    else:
        for k in keys: build(k)
