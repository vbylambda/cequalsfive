import os,numpy as np
from kit import *
import shops
HERE=os.path.dirname(os.path.abspath(__file__));OUT=os.path.join(HERE,'..','mesh')
for k,v in np.load(os.path.join(HERE,'signs.npz')).items():
    with open(os.path.join(OUT,k+'.ppm'),'wb') as f:f.write(b'P6\n%d %d\n255\n'%(v.shape[1],v.shape[0])+v.tobytes())
rng=np.random.default_rng(11);U=rng.uniform
# --- street cross-section (y): left facade 2.1, kerb -1.8, road to -8.8, parking bay to -10.9, right facade -14.2
YL,YK,YC,YR,YB,YF=2.1,-1.8,-5.3,-8.8,-10.9,-14.2;KH=.12;X0,X1=-45,118
def wall(m,x0,x1,z0,z1,holes,mat,y=0.):
    xs=sorted({x0,x1,*[h[0] for h in holes],*[h[1] for h in holes]});zs=sorted({z0,z1,*[h[2] for h in holes],*[h[3] for h in holes]})
    for a,b in zip(xs,xs[1:]):
        for c,d in zip(zs,zs[1:]):
            if any(h[0]<=a+1e-9 and b<=h[1]+1e-9 and h[2]<=c+1e-9 and d<=h[3]+1e-9 for h in holes):continue
            quad(m,(a,y,c),(b,y,c),(b,y,d),(a,y,d),mat,uv=[(a,c),(b,c),(b,d),(a,d)])
def reveal(m,h,dep,mat,y=0.):
    a,b,c,d=h;Y=y+dep
    quad(m,(a,y,c),(a,Y,c),(a,Y,d),(a,y,d),mat);quad(m,(b,Y,c),(b,y,c),(b,y,d),(b,Y,d),mat);quad(m,(a,y,d),(a,Y,d),(b,Y,d),(b,y,d),mat);quad(m,(a,Y,c),(a,y,c),(b,y,c),(b,Y,c),mat)
def room(m,a,b,c,d,y,dep,mat,floor='st_floor'):
    Y=y+dep;quad(m,(a,Y,c),(b,Y,c),(b,Y,d),(a,Y,d),mat);quad(m,(a,y,c),(a,Y,c),(a,Y,d),(a,y,d),mat);quad(m,(b,Y,c),(b,y,c),(b,y,d),(b,Y,d),mat);quad(m,(a,y,d),(a,Y,d),(b,Y,d),(b,y,d),'st_roomlt');quad(m,(a,Y,c),(a,y,c),(b,y,c),(b,Y,c),floor)
def fbox(m,a,b,c,d,y0,y1,mat,bev=.006): m.bx((a,y0,c),(b,y1,d),mat,b=bev)
def box(m,lo,hi,mat,R=None,t=(0,0,0),b=.006): m.bx(lo,hi,mat,b=b,R=R,t=t)
def drape(m,a,b,c,d,y,mat,tie=0):
    """hanging cloth with uneven folds; tie=-1/1 gathers it towards a or b two fifths of the way up"""
    w=b-a;n=max(10,int(w/.022));u=np.linspace(0,1,n);zz=np.linspace(0,1,8 if tie else 4);ph=U(0,6,3);f=w/.10;P=[]
    for q in zz:
        g=1-.62*np.exp(-((q-.42)/.2)**2) if tie else 1;x=a+w*u*g if tie<0 else b-w*(1-u)*g if tie>0 else a+w*u
        P.append(np.stack([x,y+.020*(1.1-.4*q)*np.sin(2*np.pi*f*u+ph[0]+.8*np.sin(3*u+ph[1])+.25*q)+.007*np.sin(2*np.pi*f*.37*u+ph[2]),np.full(n,c+(d-c)*q)],-1))
    P=np.stack(P,1);uv=np.stack([np.repeat(u[:,None]*w,len(zz),1),P[...,2]],-1);grid(m,P,mat,uv=uv)
def sash(m,h,dep,frame,style,sillmat,near=1):
    """window in the opening h=(x0,x1,z0,z1): bevelled joinery, two panes at different depths, a room and what people keep in it"""
    a,b,c,d=h;y=dep;f=.055;w=b-a;mz=(c+d)/2
    fbox(m,a,a+f,c,d,y-.03,y+.09,frame);fbox(m,b-f,b,c,d,y-.03,y+.09,frame);fbox(m,a+f,b-f,d-f,d,y-.03,y+.09,frame);fbox(m,a+f,b-f,c,c+f,y-.03,y+.09,frame)
    def pane(z0,z1,yy,k,rows):
        A,B=a+f,b-f;s=.038
        for lo,hi in(((A,z0),(A+s,z1)),((B-s,z0),(B,z1)),((A+s,z0),(B-s,z0+s*1.2)),((A+s,z1-s),(B-s,z1))):fbox(m,lo[0],hi[0],lo[1],hi[1],yy,yy+.035,frame,.005)
        for i in range(1,k):x=A+(B-A)*i/k;fbox(m,x-.010,x+.010,z0+s,z1-s,yy+.004,yy+.03,frame,.005)
        for i in range(1,rows):z=z0+(z1-z0)*i/rows;fbox(m,A+s,B-s,z-.010,z+.010,yy+.004,yy+.03,frame,.005)
        xs=np.linspace(A,B,(k if near else 1)+1);zs=np.linspace(z0,z1,(rows if near else 1)+1)
        for x0,x1 in zip(xs,xs[1:]):
            for q0,q1 in zip(zs,zs[1:]):t=U(-.0022,.0022,4);quad(m,(x0,yy+.016+t[0],q0),(x1,yy+.016+t[1],q0),(x1,yy+.016+t[2],q1),(x0,yy+.016+t[3],q1),'st_glass')
    if style=='sash':
        k=max(1,round(w/.42));op=U(.08,.42) if U()<.22 else 0;dr=U(.05,.2) if U()<.08 else 0 # lower sash raised, or upper one dropped
        pane(mz-.02-dr,d-f+.01-dr,y-.012,k,2);pane(c+f-.01+op,mz+.02+op,y+.027,k,2)
    else:
        k=max(2,round(w/.7));q=(w-2*f)/k
        for i in range(k):
            A=K();x=a+f+i*q;s=.035;top=U()<.0
            for lo,hi in(((0,c+f),(s,d-f)),((q-s,c+f),(q,d-f)),((s,c+f),(q-s,c+f+s)),((s,d-f-s),(q-s,d-f))):fbox(A,lo[0],hi[0],lo[1],hi[1],0,.04,frame,.005)
            t=U(-.002,.002,4);quad(A,(0,.018+t[0],c+f),(q,.018+t[1],c+f),(q,.018+t[2],d-f),(0,.018+t[3],d-f),'st_glass');op=-U(12,45) if U()<.14 else 0;m.merge(A,rotz(op),(x,y-.0,0))
    # the room behind
    dp=U(2.4,4.2);wl=str(rng.choice(['wl_cream','wl_white','wl_green','wl_blue','wl_dark','st_roomlt','wl_red','wl_yel'],p=[.25,.25,.1,.1,.06,.16,.04,.04]));ra,rb,rc,rd=a-U(.3,.9),b+U(.3,.9),c-.7,d+.3
    y0=y+.10;Y=y0+dp;quad(m,(ra,Y,rc),(rb,Y,rc),(rb,Y,rd),(ra,Y,rd),wl);quad(m,(ra,y0,rc),(ra,Y,rc),(ra,Y,rd),(ra,y0,rd),wl);quad(m,(rb,Y,rc),(rb,y0,rc),(rb,y0,rd),(rb,Y,rd),wl);quad(m,(ra,y0,rd),(ra,Y,rd),(rb,Y,rd),(rb,y0,rd),'wl_ceil');quad(m,(ra,Y,rc),(ra,y0,rc),(rb,y0,rc),(rb,Y,rc),'st_floor')
    for lo,hi in(((ra,rc),(a,rd)),((b,rc),(rb,rd)),((a,rc),(b,c)),((a,d),(b,rd))):quad(m,(lo[0],y0,lo[1]),(hi[0],y0,lo[1]),(hi[0],y0,hi[1]),(lo[0],y0,hi[1]),wl) # inner face of the wall
    fbox(m,a-.03,b+.03,c-.03,c+.012,y+.09,y+.27,'wd_white') # window board
    if near:
        x=U(a,b-.6);fbox(m,x,x+U(.35,.8),mz-U(0,.2),mz+U(.25,.6),Y-.03,Y-.005,['wd_dark','bk_i','wd_oak','bk_g','mt_brass'][rng.integers(5)])
        if U()<.45:x=U(a-.2,b-.5);fbox(m,x,x+U(.5,.9),rc,c+U(.3,1.1),Y-.5,Y-.02,['wd_oak','wd_dark','wd_white'][rng.integers(3)])
        if U()<.35:lathe(m,[(.03,d-.25),(.17,d-.43),(.172,d-.44),(.165,d-.44),(.03,d-.27)],['cl_cam','pl_white','bk_i'][rng.integers(3)],16,c=((a+b)/2+U(-.2,.2),y0+dp*.45,0));tube(m,[((a+b)/2,y0+dp*.45,rd),((a+b)/2,y0+dp*.45,d),((a+b)/2,y0+dp*.45,d-.25)],.004,'pl_black',5)
    r=U();cm=str(rng.choice(['st_curtain','st_curtainb','cl_cam','cl_grey','cl_red','cl_grn','cl_pat','cl_wht']));yc=y+.17;tube(m,[(a-.1,yc,d+.02),((a+b)/2,yc,d+.02),(b+.1,yc,d+.02)],.011,'mt_brass',6)
    if r<.34:k=U(.20,.34);t=U()<.45;drape(m,a-.06,a+w*k*(1.5 if t else 1),c+.03,d+.03,yc,cm,-1 if t else 0);drape(m,b-w*k*(1.5 if t else 1)*U(.8,1.1),b+.06,c+.03,d+.03,yc,cm,1 if t else 0)
    elif r<.44:drape(m,a,b,c+.02,mz+U(-.05,.1),y+.12,'cl_net') # half net
    elif r<.54:drape(m,a,b,c+.02,d,y+.13,'cl_net');k=U(.14,.22);drape(m,a-.06,a+w*k,c+.03,d+.03,yc+.05,cm);drape(m,b-w*k,b+.06,c+.03,d+.03,yc+.05,cm)
    elif r<.74:z=d-(d-c)*U(.15,.7);t=U(-.006,.006);quad(m,(a+.03,y+.12,z+t),(b-.03,y+.12,z-t),(b-.03,y+.115,d),(a+.03,y+.115,d),['st_blind','cl_cam','cl_grey','bk_e'][rng.integers(4)]);fbox(m,a+.03,b-.03,z-.012,z+.012,y+.11,y+.13,'pl_white');lathe(m,[(.001,a+.02),(.022,a+.02),(.022,b-.02),(.001,b-.02)],'pl_white',12,axis='x',c=(0,y+.125,d-.01))
    elif r<.84: # venetian blind
        z1=c+.05 if U()<.6 else c+(d-c)*U(.2,.6);n=int((d-z1)/(.035 if near else .09));t=U(.2,1.1);zs=d-np.arange(n)*(d-z1)/n;boxes(m,np.zeros((n,3)),(w/2-.04,.016 if near else .05,.0012),'pl_white',R=rx(np.full(n,t)),t=np.stack([np.full(n,(a+b)/2),np.full(n,y+.15),zs],1))
        for x in(a+.2,b-.2):fbox(m,x-.002,x+.002,z1,d,y+.14,y+.144,'pl_white',0)
    elif r<.88:drape(m,a-.03,b+.03,c+.02,d+.02,yc,cm)
    if near and U()<.34: # things on the window board
        x=U(a+.2,b-.2);q=rng.integers(4)
        if q<2:shops.plant(m,(x,y+.19,c+.012),rng,U(.9,1.5))
        elif q==2:lathe(m,[(.03,0),(.055,.06),(.05,.14),(.025,.19),(.03,.21)],['bk_i','pl_white','mt_copper'][rng.integers(3)],14,c=(x,y+.19,c+.012));shops.bunch(m,(x,y+.19,c+.03),rng,.8,9)
        else:shops.fill(m,'book',x-.12,x+.12,y+.11,c+.012,.3,.15,rng)
    if near and U()<.10:shops.sphere(m,((a+b)/2+U(-.3,.3),y+1.2,c+.55),(.11,.11,.09),'lm_globe',n=9)
    shops.mould(m,a-.09,b+.09,[(.10,c-.10),(-.045,c-.10),(-.05,c-.06),(-.085,c-.055),(-.095,c-.045),(-.095,c-.022),(-.085,c-.012),(.02,c+.004),(.10,c+.006)],sillmat)
def windowbox(m,a,b,c):
    """trough of flowers standing on the sill"""
    fbox(m,a+.06,b-.06,c+.005,c+.16,-.13,.02,['pl_black','wd_ply','st_green'][rng.integers(3)],.01);n=170;p=np.stack([U(a+.08,b-.08,n),U(-.17,.02,n),c+U(.13,.34,n)],1);k=U(size=n)<.3;p[k,1]-=U(.0,.08,k.sum());p[k,2]-=U(.05,.25,k.sum());leafs(m,p,.04,['pl_leaf','pl_leafb'],rng)
    col=['flw_r','flw_p','flw_w','flw_v','flw_o'];n=60;p=np.stack([U(a+.08,b-.08,n),U(-.19,.0,n),c+U(.16,.38,n)],1);inst(m,shops.PETAL,p,U(.02,.034,(n,1))*[1,1,.8],[col[(i//20+rng.integers(2))%5] for i in range(n)],rrand(rng,n,.4),U(.3,1,(n,2)))
NO=[0]
def building(w,fl,wallm,trim,sign,paint,style='sash',frame='st_white',fh=3.1,gh=3.6,ww=1.05,awn=None,flat=True,dep=9.,quoin=False,projsign=True,near=1,dl=None,ol=None):
    LODB[0]=near;m=K();H=gh+.15+fl*fh;n=max(2,int(w//2.0));holes=[];pit=w/n;wh=1.75 if fh>3 else 1.45
    for f in range(fl):
        zb=gh+.15+f*fh+.75;hh=wh*(1-.10*f)
        for i in range(n):c=pit*(i+.5);holes.append((c-ww/2,c+ww/2,zb,zb+hh))
    top=H+.9;wall(m,0,w,gh,top,holes,wallm);wbx=near and wallm[:8] in('st_stucc','st_brick') and U()<.4
    for j,h in enumerate(holes):
        reveal(m,h,.13,wallm if style=='case' else trim);sash(m,h,.13,frame,style,trim,near);a,b,c,d=h
        if style=='sash':
            fbox(m,a-.12,b+.12,d,d+.2,-.035,.02,trim,.01);fbox(m,(a+b)/2-.09,(a+b)/2+.09,d-.02,d+.24,-.06,.02,trim,.012)
        if wbx and j<n:windowbox(m,a,b,c)
    NO[0]+=1;S=shops.shopfront(m,0,w,gh-.07,paint,sign,awn,rng,near if w<12 else 1,drape,NO[0],dl,ol);S.projz=0
    fbox(m,0,w,gh+.05,gh+.17,-.12,.02,trim,.02);fbox(m,0,w,H-.02,H+.06,-.12,.02,trim,.012);shops.mould(m,-.01,w+.01,[(.02,H+.09),(-.25,H+.09),(-.25,H+.13),(-.27,H+.14)]+[(-.27-.10*np.sin(t),H+.14+.12*(1-np.cos(t))) for t in np.linspace(0,np.pi/2,6)]+[(-.39,H+.26),(-.39,H+.325),(.02,H+.37)],trim)
    x=.15
    while x<w-.2:fbox(m,x,x+.11,H-.06,H+.1,-.24,0,trim,.008);x+=.36 # dentils
    fbox(m,-.02,w+.02,top,top+.09,-.08,.35,trim,.015)
    if quoin:
        for i,z in enumerate(np.arange(gh+.2,H-.1,.33)):
            q=(.42 if i%2 else .26)+U(-.008,.008);fbox(m,0,q,z,z+.31,-.03,.02,trim,.014);fbox(m,w-q,w,z,z+.31,-.03,.02,trim,.014)
    # body
    for A,B in(((0,dep,0),(0,0,0)),((w,0,0),(w,dep,0))):up=np.array([0,0,top]);quad(m,A,B,np.array(B)+up,np.array(A)+up,wallm)
    quad(m,(w,dep,0),(0,dep,0),(0,dep,top),(w,dep,top),wallm)
    if flat:quad(m,(0,.3,top-.7),(w,.3,top-.7),(w,dep,top-.7),(0,dep,top-.7),'st_lead')
    else:
        r=2.4;quad(m,(0,.3,top-.5),(w,.3,top-.5),(w,dep/2,top+r),(0,dep/2,top+r),'st_slate');quad(m,(w,dep,top-.5),(0,dep,top-.5),(0,dep/2,top+r),(w,dep/2,top+r),'st_slate')
        for x,s in((0,-1),(w,1)):m.add([(x,.3,top-.5),(x,dep,top-.5),(x,dep/2,top+r)],[[0,1,2]] if s>0 else [[0,2,1]],wallm)
        lathe(m,[(.001,-.01),(.09,-.01),(.09,w+.01),(.001,w+.01)],'st_brickred',10,axis='x',c=(0,dep/2,top+r-.02)) # ridge tiles
    xs=.05;zt=top+(3.5 if not flat else 1.6);fbox(m,xs,xs+.55,top-.8,zt,dep/2-1.1,dep/2+.9,wallm,.008);fbox(m,xs-.05,xs+.6,zt,zt+.12,dep/2-1.15,dep/2+.95,trim,.015)
    for k in range(4):lathe(m,[(.11,zt+.1),(.13,zt+.4),(.10,zt+.52),(.07,zt+.52)],'st_brickred',12,c=(xs+.28,dep/2-.85+k*.5,0))
    if near and U()<.6: # television aerial strapped to the stack
        X=xs+.6;Yq=dep/2;zz=zt+1.5;tube(m,[(X,Yq,zt-.9),(X,Yq,zt+.3),(X,Yq,zz)],.016,'mt_steel',6);e=U(-.5,.5);u=np.array([np.cos(e),np.sin(e),0]);q=np.array([-u[1],u[0],0]);o=np.array([X,Yq,zz]);tube(m,[o-u*.35,o,o+u*.75],.009,'mt_steel',5)
        for k in range(9):p=o+u*(-.25+k*.115);tube(m,[p-q*.16,p,p+q*.16],.004,'mt_steel',4)
    px=w-.1;tube(m,[(px,-.08,z) for z in np.linspace(gh+.1,H-.1,12)],.045,'st_black',10);lathe(m,[(.05,H-.42),(.11,H-.30),(.125,H-.12),(.13,H-.10)],'st_black',14,c=(px,-.09,0))
    for z in np.arange(gh+.5,H,1.8):lathe(m,[(.045,z),(.062,z+.01),(.062,z+.07),(.045,z+.08)],'st_black',12,c=(px,-.08,0));fbox(m,px-.09,px+.09,z+.02,z+.06,-.06,.0,'st_black')
    if near: # telephone cable stapled along the front, a junction box
        z=gh+.42;n_=9;x=np.linspace(.1,w-.2,n_);tube(m,np.stack([x,0*x-.012,z+.012*np.sin(x*2.1)],1),.006,'pl_black',5);q=U(.6,w-1);fbox(m,q,q+.11,z-.05,z+.07,-.05,.0,'pl_black',.008);tube(m,[(q+.05,-.012,z),(q+.06,-.012,z+.7),(q+.055,-.012,z+1.4)],.005,'pl_black',5)
    if projsign:
        zz=gh+.75;x=.35;tube(m,[(x,0,zz+.54),(x,-.5,zz+.54),(x,-.95,zz+.54)],.016,'st_black',8);sphere(m,(x,-.96,zz+.54),.028,'st_black',8);t=np.linspace(0,np.pi/2,8);tube(m,np.stack([0*t+x,-.45*np.sin(t),zz+.92-.36*(1-np.cos(t))],1),.009,'st_black',6);fbox(m,x-.06,x+.06,zz+.42,zz+1.0,-.012,0,'st_black')
        A=K();fbox(A,-.022,.022,-.62,-.07,-.88,-.12,paint,.01)
        for s in(-1,1):
            fbox(A,s*.024-.006,s*.024+.006,-.62,-.585,-.88,-.12,'mt_brass',.004);fbox(A,s*.024-.006,s*.024+.006,-.105,-.07,-.88,-.12,'mt_brass',.004)
            X=s*.026;q=[(X,-.14,-.40),(X,-.86,-.40),(X,-.86,-.295),(X,-.14,-.295)] if s<0 else [(X,-.86,-.40),(X,-.14,-.40),(X,-.14,-.295),(X,-.86,-.295)];quad(A,*q,sign,uv=[(0,0),(1,0),(1,1),(0,1)])
        for yy in(-.2,-.8):tube(A,[(0,yy,-.07),(0,yy,-.03),(0,yy,.0)],.007,'st_black',6)
        m.merge(A,roty(U(-4,4)),(x,0,zz+.53))
    LODB[0]=1;return warp(m,rng,.007 if w<12 else .003)
W=K()
NEAR=lambda x:-6<x<60 # full detail only where the camera can make it out
def right(b,a,w): W.merge(b,rotz(180),(a+w,YF,KH))
def left(b,a,w): W.merge(b,rotz(0),(a,YL,KH))
B=building
R=[(8.0,3,'st_brickyel','st_stone','sign_hard','st_navy',{}),(6.4,2,'st_stucco','st_white','sign_flor','st_teal',dict(awn='st_awnteal',flat=False)),(7.6,3,'st_brickred','st_stone','sign_books','st_burg',dict(quoin=True)),(6.0,3,'st_stuccob','st_white','sign_coffee','st_grey',dict(awn='st_awnnavy')),(9.0,2,'st_brickbrn','st_stone','sign_groc','st_green',dict(flat=False,awn='st_awngreen')),(7.0,3,'st_stone','st_stone','sign_opt','st_navy',dict(quoin=True)),(6.6,3,'st_brickred','st_white','sign_bakery','st_navy',{}),(8.4,4,'st_conc','st_conc','sign_pharm','st_white',dict(style='case',frame='st_grey',ww=1.5,fh=2.9)),(6.2,2,'st_stuccop','st_white','sign_toy','st_teal',dict(flat=False)),(7.4,3,'st_brickyel','st_stone','sign_bar','st_black',dict(quoin=True)),(8.0,3,'st_stucco','st_stone','sign_rec','st_black',{}),(7,3,'st_brickred','st_stone','sign_clea','st_burg',dict(flat=False)),(8,4,'st_brickbrn','st_stone','sign_bike','st_cream',{})]
# right terrace
x=-34.;i=0
while x<96:
    w,f,wm,tr,sg,pt,k=R[(i+9)%len(R)];
    if 40<x<41.5: x+=5.5 # side street
    right(B(w,f,wm,tr,sg,pt,**k,near=int(NEAR(x)),dl=True if 4<x<33 else None,ol=(3.5,5.9) if sg=='sign_flor' else None),x,w);x+=w;i+=1
L=[(7.2,1,'st_brickred','st_stone','sign_bar','st_black',dict(flat=False)),(6.4,1,'st_stucco','st_white','sign_bakery','st_navy',dict(awn='st_awnnavy')),(6.8,1,'st_brickyel','st_stone','sign_bike','st_cream',{}),(7.4,2,'st_stuccob','st_white','sign_rec','st_grey',{}),(6.0,1,'st_brickbrn','st_stone','sign_clea','st_burg',dict(flat=False)),(8.0,2,'st_brickred','st_stone','sign_opt','st_green',dict(quoin=True)),(7.0,2,'st_stone','st_stone','sign_toy','st_teal',{})]
x=-32.4;i=0
while x<96:
    w,f,wm,tr,sg,pt,k=L[i%len(L)]
    if i in(4,):x+=3.
    left(B(w,f,wm,tr,sg,pt,**k,near=int(NEAR(x) and x<50),dl={5:True,6:False,7:True}.get(i)),x,w);x+=w;i+=1
# end of street: civic building with clock tower facing us
def clockface(m,c,R,flip=False,mat='st_clock',rim='st_black',dep=.07):
    """clock in the local facade frame: facing -Y, right = +X"""
    n=64;a=np.arange(n)*2*np.pi/n;P=np.stack([np.cos(a)*R,0*a,np.sin(a)*R],1);v=np.vstack([P,[0,0,0]])+np.asarray(c)+[0,-dep,0];uv=np.vstack([np.stack([np.cos(a),np.sin(a)],1),[0,0]]);m.add(v,[[n,j,(j+1)%n] for j in range(n)],mat,uv=uv)
    r=np.array([(R*.99,-dep),(R*1.0,-dep-.03),(R*1.06,-dep-.035),(R*1.10,-dep),(R*1.10,.02)]);lathe(m,r,rim,64,axis='y',c=c)
# A gatehouse: the road runs on underneath the clock tower, so traffic arrives through an opening. Local frame: facing -Y, x -> world -y.
E=K();GA,GB=8.6,17.2;AA,AB=9.1,16.7 # gate block, archway (world y -1.6 to -9.2)
for w_,x_ in((GA,0.),(26-GB,GB)):E.merge(B(w_,3,'st_stone','st_stone','sign_street','st_grey',projsign=False,quoin=True,flat=True,near=0),None,(x_,0,0))
def gate(m,a,b,A,Bq,top,dep,zs=4.1,rise=1.7,n=28):
    """block with a segmental archway through it"""
    h=(Bq-A)/2;cx=(A+Bq)/2;R=(h*h+rise*rise)/(2*rise);t=np.linspace(-np.arcsin(h/R),np.arcsin(h/R),n+1);X=cx+R*np.sin(t);Z=zs+rise-R+R*np.cos(t);y0=-.18;y1=dep
    holes=[(A,Bq,0-KH,zs+rise+.9)]+[(a+(b-a)*(i+.5)/3-.55,a+(b-a)*(i+.5)/3+.55,8.6,10.6) for i in range(3)]
    wall(m,a,b,-KH,top,holes,'st_stone',y=y0)
    for f,yy in((1,y0),(-1,y1)):
        for i in range(n):
            q=[(X[i],yy,Z[i]),(X[i+1],yy,Z[i+1]),(X[i+1],yy,zs+rise+.9),(X[i],yy,zs+rise+.9)];q=q if f>0 else [q[1],q[0],q[3],q[2]];quad(m,*q,'st_stone',uv=[(p[0],p[2]) for p in q])
    for x0,x1 in((a,A),(Bq,b)):quad(m,(x1,y1,-KH),(x0,y1,-KH),(x0,y1,top),(x1,y1,top),'st_stone')
    quad(m,(Bq,y1,zs+rise+.9),(A,y1,zs+rise+.9),(A,y1,top),(Bq,y1,top),'st_stone')
    quad(m,(A,y0,-KH),(A,y1,-KH),(A,y1,zs),(A,y0,zs),'st_stone');quad(m,(Bq,y1,-KH),(Bq,y0,-KH),(Bq,y0,zs),(Bq,y1,zs),'st_stone')
    for i in range(n):quad(m,(X[i],y0,Z[i]),(X[i],y1,Z[i]),(X[i+1],y1,Z[i+1]),(X[i+1],y0,Z[i+1]),'st_stone')
    for i in range(n):          # voussoirs, every other one standing a little proud
        o=np.array([np.sin(t),0*t,np.cos(t)]).T;p=np.stack([X,0*X,Z],1);r1=.62+(.10 if i%2 else 0);y_=y0-.05-(.03 if i%2 else 0);q=[p[i],p[i+1],p[i+1]+o[i+1]*r1,p[i]+o[i]*r1];q=[tuple(v+[0,y_,0]) for v in q];quad(m,*q,'st_stone')
        quad(m,q[3],q[2],(q[2][0],y0,q[2][2]),(q[3][0],y0,q[3][2]),'st_stone');quad(m,q[1],q[0],(q[0][0],y0,q[0][2]),(q[1][0],y0,q[1][2]),'st_stone')
    for hh in holes[1:]:reveal(m,hh,.31,'st_stone',y=y0);sash(m,hh,.13,'st_white','sash','st_stone',0)
    for x0,x1 in((a,A),(Bq,b)):fbox(m,x0-.04,x1+.04,zs-.12,zs+.10,y0-.07,y0,'st_stone',.02);fbox(m,x0-.04,x1+.04,-KH,.45,y0-.07,y0,'st_stone',.02)
    fbox(m,a-.05,b+.05,7.35,7.6,y0-.14,y0,'st_stone',.02);quad(m,(a,y0,top),(b,y0,top),(b,y1,top),(a,y1,top),'st_lead')
gate(E,GA,GB,AA,AB,13.6,9.)
T=K();tw=5.2;tz=25.;t0_=13.5
for A,Bb in(((0,0),(tw,0)),((tw,0),(tw,tw)),((tw,tw),(0,tw)),((0,tw),(0,0))):quad(T,(*A,t0_),(*Bb,t0_),(*Bb,tz),(*A,tz),'st_stone')
box(T,(-1.9,-.12,13.6),(tw+1.9,tw+3.5,13.9),'st_stone')
for z,s in((17,.25),(tz,.4),(tz+.3,.55)):box(T,(-s,-s,z),(tw+s,tw+s,z+.3),'st_stone')
for xx in(0,tw-.7):fbox(T,xx,xx+.7,13.9,tz,-.15,0,'st_stone')
clockface(T,(tw/2,-.05,20.8),1.7,rim='st_clockgold',dep=.12)
for k in(-1,1):fbox(T,tw/2+k*.9-.35,tw/2+k*.9+.35,14.3,16.4,-.02,.0,'st_black')
p=np.array([(-.3,-.3),(tw+.3,-.3),(tw+.3,tw+.3),(-.3,tw+.3)]);ap=(tw/2,tw/2,tz+8)
for k in range(4):T.add([(*p[k],tz+.6),(*p[(k+1)%4],tz+.6),ap],[[0,1,2]],'st_slate',uv=[(0,0),(6,0),(3,8)])
E.merge(T,None,(10.3,.1,0));W.merge(E,rotz(-90),(106,7.5,KH))
# the street beyond the gate: only its far side can be seen through the archway
x=122.;i=3
while x<300:
    w,f,wm,tr,sg,pt,k=R[i%len(R)];right(B(w,f,wm,tr,sg,pt,**dict(k,awn=None),near=0),x,w);x+=w;i+=1
while x<980:
    w=U(9,16);h=U(6,12);mm=['st_brickred','st_brickyel','st_brickbrn','st_stucco','st_stone'][rng.integers(5)]
    for y0_,y1_ in((YF-9,YF),(YL,YL+9)):
        box(W,(x,y0_,0),(x+w-.0,y1_,h),mm,b=0);ym=(y0_+y1_)/2;quad(W,(x,y0_,h),(x+w,y0_,h),(x+w,ym,h+2.4),(x,ym,h+2.4),'st_slate');quad(W,(x+w,y1_,h),(x,y1_,h),(x,ym,h+2.4),(x+w,ym,h+2.4),'st_slate');quad(W,(x-.01,y0_,h),(x-.01,ym,h+2.4),(x-.01,y1_,h),(x-.01,y1_,h),mm)
    x+=w
# distant rooftops, seen only when gravity folds the skyline overhead
for yy in list(np.arange(-88,-30,11.))+list(np.arange(18,58,11.)):
    for xx in np.arange(-95,112,9.5):
        h=U(6,11);w=U(7,9);mm=['st_brickred','st_brickyel','st_brickbrn','st_stucco'][rng.integers(4)];box(W,(xx,yy,0),(xx+w,yy+7.5,h),mm,b=0)
        A=(xx-.2,yy-.2,h);Bq=(xx+w+.2,yy-.2,h);Cq=(xx+w+.2,yy+3.75,h+2.6);Dq=(xx-.2,yy+3.75,h+2.6);quad(W,A,Bq,Cq,Dq,'st_slate');quad(W,(xx+w+.2,yy+7.7,h),(xx-.2,yy+7.7,h),Dq,Cq,'st_slate')
# ground
def gq(a,b,c,d,z,mat):quad(W,(a,c,z),(b,c,z),(b,d,z),(a,d,z),mat,uv=[(a,c),(b,c),(b,d),(a,d)])
gq(X0-120,1400,-400,400,-.02,'st_grass');gq(106,1000,YR,YK,0,'st_asphalt');gq(106,1000,YK,YL+.8,KH,'st_pave');gq(115,1000,YF-.8,YR,KH,'st_pave');[gq(q,q+4,YC-.05,YC+.05,.004,'st_line') for q in np.arange(117,700,6.)];gq(X0,101,YR,YK,0,'st_asphalt');gq(X0,101,YB,YR,.001,'st_asphalt');gq(101,106,-60,40,.0,'st_asphalt')
gq(X0,100,YK-.0+.15,YL+.8,KH,'st_pave')
def kerb(a,b,y,s):
    """separate stones, each settled by a millimetre or two"""
    e=np.concatenate([[a],np.arange(np.floor(a/.915)+1,b/.915-1e-6)*.915,[b]]);n=len(e)-1;c=np.stack([(e[1:]+e[:-1])/2,np.full(n,y+s*.075),np.full(n,(KH-.05)/2)],1);c[:,1]+=rng.normal(size=n)*.0015;c[:,2]+=rng.normal(size=n)*.0012
    boxes(W,0*c,np.stack([(e[1:]-e[:-1])/2-.0015,np.full(n,.075),np.full(n,(KH+.05)/2)],1),'st_kerb',b=.014,R=ry(rng.normal(size=n)*.0012),t=c);W.U[-1]=np.stack([W.V[-1][:,0],W.V[-1][:,2]+W.V[-1][:,1]],1)
kerb(X0,100,YK,1)
bays=[(-14,3),(9,27),(45,62)];xs=[X0]
for a,b in bays:
    gq(xs[-1],a,YF-.8,YR-.15,KH,'st_pave');kerb(xs[-1],a,YR,-1);gq(a,b,YF-.8,YB-.15,KH,'st_pave');kerb(a,b,YB,-1);box(W,(a-.15,YB-.15,-.05),(a,YR,KH),'st_kerb');box(W,(b,YB-.15,-.05),(b+.15,YR,KH),'st_kerb');xs.append(b)
    for q in np.arange(a+.6,b-.5,1.2):gq(q,q+.6,YR-.05,YR+.05,.004,'st_line')
gq(xs[-1],100,YF-.8,YR-.15,KH,'st_pave');kerb(xs[-1],100,YR,-1);gq(100,101,YR,YK,.003,'st_line')
for q in np.arange(X0,97,6.):gq(q,q+4,YC-.05,YC+.05,.004,'st_line')
for y in(YK-.28,YK-.46):gq(X0,99,y-.05,y+.05,.004,'st_yellow')
def mhole(x,y,r=.32):
    a=np.arange(40)*2*np.pi/40;W.add(np.vstack([np.stack([x+r*np.cos(a),y+r*np.sin(a),0*a+.005],1),[x,y,.005]]),[[40,j,(j+1)%40] for j in range(40)],'st_iron')
    for k in range(-3,4):h=np.sqrt(r*r-(k*.08)**2)*.85;box(W,(x-h,y+k*.08-.015,.005),(x+h,y+k*.08+.015,.010),'st_iron')
for x,y in((6.3,-4.6),(14,-7.6),(29,-3.2)):mhole(x,y)
for x in(3.2,21,39,60):box(W,(x,YK-.2,.001),(x+.45,YK-.01,.006),'st_iron')
# furniture
def lamp(x,y,s):
    tube(W,[(x,y,KH),(x,y,KH+.7),(x,y,KH+.75),(x,y,3),(x,y,5.6)],[.10,.10,.06,.05,.04],'st_black',14);lathe(W,[(.16,KH),(.16,KH+.12),(.11,KH+.2)],'st_black',16,c=(x,y,0))
    t=np.linspace(0,np.pi,14);tube(W,np.stack([0*t+x,y+s*(.45-.45*np.cos(t)),5.6+.5*np.sin(t)],1),.022,'st_black',10);yy=y+s*.9;lathe(W,[(.03,5.62),(.10,5.58),(.26,5.42),(.27,5.38),(.02,5.40)],'st_black',24,c=(x,yy,0));sphere(W,(x,yy,5.37),(.12,.12,.09),'st_white',12)
for x in(12.5,36,58,80):lamp(x,YK+.42,-1)
for x in(-3,30.5,68):lamp(x,YR-.5,1)
def postclock(x,y,z=3.35,R=.46):
    tube(W,[(x,y,KH),(x,y,KH+.9),(x,y,KH+.95),(x,y,2),(x,y,z-R-.05)],[.13,.13,.075,.065,.055],'st_green',18);lathe(W,[(.24,KH),(.24,KH+.15),(.15,KH+.25),(.15,KH+.3)],'st_green',20,c=(x,y,0));lathe(W,[(.05,z-R-.3),(.13,z-R-.2),(.06,z-R-.08),(.12,z-R-.02)],'st_clockgold',20,c=(x,y,0))
    c=K();lathe(c,[(R*1.0,-.1),(R*1.1,-.1),(R*1.1,.1),(R*1.0,.1)],'st_green',64,axis='y');clockface(c,(0,-.06,0),R,rim='st_clockgold',dep=.05);W.merge(c,rotz(-90),(x,y,z));W.merge(c,rotz(90),(x,y,z));lathe(W,[(.10,z+R*1.08),(.05,z+R*1.2),(.07,z+R*1.3),(.0,z+R*1.5)],'st_clockgold',16,c=(x,y,0))
postclock(8.6,YK+.4);postclock(33.,YR-.75,3.7,.6);
def bin_(x,y):
    lathe(W,[(.0,KH+.0),(.24,KH),(.26,KH+.05),(.26,KH+.8),(.29,KH+.82),(.29,KH+.9),*dome(.275,KH+.9,.19)],'st_black',28,c=(x,y,0));lathe(W,[(.263,KH+.6),(.267,KH+.62),(.263,KH+.64)],'st_clockgold',28,c=(x,y,0))
bin_(15.6,YK+.45);bin_(6.2,YR-.6);bin_(42,YR-.6)
def bollard(x,y):o=K();lathe(o,[(.095,0),(.095,.07),(.088,.10),(.066,.13),(.060,.16),(.054,.68),(.056,.70),(.070,.715),(.074,.73),(.070,.745),(.056,.76),(.056,.79),(.066,.80),(.072,.82),*dome(.072,.83,.12)],'st_black',18);W.merge(o,rotx(rng.normal()*.8)@roty(rng.normal()*.8),(x,y,KH))
for x in(4.3,5.6,18.5,20,21.5,23):bollard(x,YK+.32)
for x in(28.5,-1.2,4.6,34.5,36):bollard(x,YR-.4)
def postbox(x,y):
    lathe(W,[(.25,KH),(.25,KH+.12),(.22,KH+.14),(.22,KH+1.35),(.26,KH+1.37),(.26,KH+1.42),*dome(.245,KH+1.42,.17)],'st_redpaint',36,c=(x,y,0));a=np.arctan2(-y,-x);box(W,(-.09,-.232,1.32),(.09,-.2,1.345),'st_black',t=(x,y,0),R=rotz(np.degrees(a)+90));box(W,(-.07,-.228,1.0),(.07,-.2,1.2),'st_white',t=(x,y,0),R=rotz(np.degrees(a)+90))
postbox(7.4,YR-.75)
def bench(x,y,s):
    t=rng.normal(size=9)*.0012
    for k in range(5):box(W,(x,y+k*.088-.21,KH+.44+t[k]),(x+1.6,y+k*.088-.13,KH+.47+t[k]),'st_wood',b=.009)
    for k in range(4):box(W,(0,-.013,-.04),(1.6,.013,.04),'st_wood',b=.009,R=rotx(-s*-8),t=(x,y-s*(.27+.014*k),KH+.56+k*.098))
    for q in(x+.12,x+1.42):
        a=np.array([(0,-.24,0),(0,-.21,.20),(0,-.22,.40),(0,-.26,.56),(0,-.315,.93)])*[1,s,1];tube(W,a+[q,y,KH],[.026,.020,.022,.020,.018],'st_black',10);a=np.array([(0,.22,0),(0,.19,.20),(0,.21,.42),(0,.23,.62),(0,.14,.66),(0,-.10,.655),(0,-.275,.65)])*[1,s,1];tube(W,a+[q,y,KH],[.026,.020,.020,.020,.020,.018,.016],'st_black',10);tube(W,np.array([(0,-.22,.415),(0,0,.41),(0,.21,.42)])*[1,s,1]+[q,y,KH],.018,'st_black',8)
bench(29.2,YR-1.0+.2,-1);bench(38,YR-.9,-1)
def aboard(x,y,yaw,mat='sign_board',i=0,cols=1,rows=1):
    A=K()
    for s in(-1,1):
        B_=K()
        for lo,hi in(((-.31,0),(-.265,.97)),((.265,0),(.31,.97)),((-.265,.09),(.265,.135)),((-.265,.925),(.265,.97))):B_.bx((lo[0],-.012,lo[1]),(hi[0],.012,hi[1]),'st_wood',b=.006)
        B_.bx((-.265,-.004,.135),(.265,.004,.925),'pl_black',b=0);shops.flat(B_,0,.53,.525,.785,-.006,mat,i,cols,rows);t=rotx(-12.5);A.merge(B_,t if s<0 else rotz(180)@t,(0,s*.215,0))
    W.merge(A,rotz(yaw),(x,y,KH))
aboard(6.7,YL-.42,-80,'sg_bills',7,8,2);aboard(15.7,YF+.55,165,'sg_bills',14,8,2);aboard(22.4,YF+.55,168)
def tlight(x,y,yaw):
    tube(W,[(x,y,KH),(x,y,1.5),(x,y,3.3)],.05,'st_black',12);A=K();box(A,(-.15,-.09,2.35),(.15,.1,3.3),'st_black')
    for z,mm in((3.12,'st_tlred'),(2.82,'st_tlamb'),(2.52,'st_tlg')):
        disc(A,(0,-.092,z),.1,'y',mm,24);disc(A,(0,-.0925,z),.1,'y',mm,24,flipn=True);t=np.linspace(0,np.pi,10);P=np.stack([np.stack([.11*np.cos(t),0*t+q,z+.11*np.sin(t)],-1) for q in(-.09,-.27)],0);grid(A,P,'st_black')
    W.merge(A,rotz(yaw),(x,y,0))
tlight(40.2,YK+.35,-90);tlight(44.8,YR-.35,-90);tlight(72.2,YK+.35,-90);tlight(76.,YR-.35,-90) # both crossings change at the same street time; the farther is seen to change 6.4 s later
# --- ordinary clutter, kept to the kerb strip and the foot of the buildings
def plate(x,y,z,i,yaw=90,h=.30,post=False):
    """road-sign plate facing the camera end of the street, with its back and clips"""
    A=K();w=h*160/224
    if i==3: # roundel, cut from the fourth picture of the sheet
        a=np.arange(32)*2*np.pi/32;r_=w*.47;A.add(np.vstack([np.stack([r_*np.cos(a),0*a-.004,r_*np.sin(a)],1),[0,-.004,0]]),[[32,j,(j+1)%32] for j in range(32)],'sg_road',uv=np.vstack([np.stack([.875+.1145*np.cos(a),.5+.327*np.sin(a)],1),[.875,.5]]));lathe(A,[(r_,-.003),(r_,.0),(.001,.0)],'st_grey',32,axis='y')
    else:shops.flat(A,0,0,w,h,-.004,'sg_road',i,4,1);A.bx((-w/2,-.003,-h/2),(w/2,.003,h/2),'st_grey',b=.001)
    for q in(-.3,.3):A.bx((-.05,.003,q*h-.012),(.05,.03,q*h+.012),'mt_steel',b=.003)
    W.merge(A,rotz(-yaw+rng.normal()*2),(x-.075,y,z))
    if post:tube(W,[(x,y,KH),(x,y,1.5),(x,y,z+h*.62)],.036,'st_grey',12);lathe(W,[(.036,0),(.037,.012),(.001,.018)],'pl_black',12,c=(x,y,z+h*.62))
plate(12.5,YK+.42,2.45,3,h=.38);plate(30.5,YR-.5,2.5,3,h=.42);plate(9.2,YB-.35,2.35,1,post=True);plate(26.6,YB-.4,2.35,2,post=True);plate(20.9,YK+.36,2.35,0,post=True)
def nameplate(x,y,z,yaw):A=K();quad(A,(-.45,-.013,-.112),(.45,-.013,-.112),(.45,-.013,.112),(-.45,-.013,.112),'sign_street',uv=[(0,0),(1,0),(1,1),(0,1)]);A.bx((-.46,-.012,-.122),(.46,.0,.122),'st_black',b=.003);W.merge(A,rotz(yaw),(x,y,z))
nameplate(38.9,YF+.005,KH+4.02,180);nameplate(-.2+4.9,YL-.005,KH+4.02,0)
def stand(x,y,bikecol=None):
    """Sheffield stand along the kerb, optionally with a bicycle locked to it"""
    t=np.linspace(0,np.pi/2,6);q=.12;p=[(-.38,0,0),(-.38,0,.4)]+[(-.38+q*(1-np.cos(a)),0,.65+q*np.sin(a)) for a in t]+[(.38-q*(1-np.cos(a)),0,.65+q*np.sin(a)) for a in t[::-1]]+[(.38,0,.4),(.38,0,0)];tube(W,np.array(p)+[x,y,KH],.024,'mt_steel',12)
    for a in(-.38,.38):lathe(W,[(.001,.012),(.055,.012),(.06,.004),(.06,0)],'mt_steel',16,c=(x+a,y,KH))
    if bikecol:shops.bike(W,bikecol,rotz(2)@rotx(-4),(x-.55,y+.105,KH));a=np.linspace(0,2*np.pi,17);tube(W,np.stack([x-.15+.13*np.cos(a),y+.06+.07*np.sin(a),KH+.62+.10*np.sin(a+.6)],1),.009,'pl_blue',7,cap=False)
stand(24.8,YK+.42,'st_teal');stand(26.0,YK+.42);stand(32.0,YR-.55,'pl_red');stand(33.9+.4,YR-.55)
def cabinet(x,y,l,d,h,yaw):
    A=K();A.bx((0,0,0),(l,d,.08),'st_conc',b=.01);A.bx((.01,.01,.08),(l-.01,d-.01,h),'cabinet',b=.012);A.bx((-.01,-.015,h),(l+.01,d+.01,h+.035),'cabinet',b=.014)
    for i in range(2):
        u=.03+i*(l-.06)/2;A.bx((u,.0,.12),(u+(l-.08)/2,.014,h-.03),'cabinet',b=.006);A.bx((u+(.05 if i else (l-.08)/2-.07),-.01,h*.55),(u+(.07 if i else (l-.08)/2-.05),.002,h*.55+.1),'mt_steel',b=.004)
        for k in range(6):A.bx((u+.08,-.004,.2+k*.03),(u+(l-.08)/2-.08,.002,.212+k*.03),'pl_black',b=0)
    shops.flat(A,l*.27,h*.62,.17,.234,-.002,'sg_bills',2,8,2,.04);shops.flat(A,l*.72,h*.66,.12,.165,-.002,'sg_bills',10,8,2,-.06);W.merge(A,rotz(yaw),(x,y,KH))
cabinet(26.75,YL-.36,1.0,.34,1.15,0);cabinet(42.4,YR-.35,1.2,.42,1.3,180)
def cover(x,y,w,d,z,mat='st_iron'):
    """inspection cover: frame and chequered lid"""
    box(W,(x,y,z-.03),(x+w,y+d,z+.003),mat,b=.002);box(W,(x+.02,y+.02,z),(x+w-.02,y+d-.02,z+.005),mat,b=.002);nx,ny=int((w-.08)/.045),int((d-.08)/.045);g=np.stack(np.meshgrid(np.arange(nx),np.arange(ny),indexing='ij'),-1).reshape(-1,2);boxes(W,0*np.zeros((len(g),3)),(.016,.004,.0015),mat,R=rz(np.where(g.sum(1)%2,.785,-.785)),t=np.stack([x+.05+(g[:,0]+.3)*.045,y+.05+(g[:,1]+.3)*.045,np.full(len(g),z+.0062)],1))
for x,y in((5.0,-.9),(11.3,-1.0),(23.2,-.6),(9.9,-12.2),(17.5,-11.8),(30.9,-10.6)):cover(x,y,.62,.46,KH)
for x,y in((7.1,.55),(16.4,.8),(13.7,-13.0),(25.4,-12.9)):box(W,(x,y,KH-.02),(x+.16,y+.11,KH+.004),'mt_steel',b=.002) # stopcock lids
def tactile(x0,x1,y0,y1):
    """blister paving at the crossing"""
    nx,ny=round((x1-x0)/.4),round((y1-y0)/.4);g=np.stack(np.meshgrid(np.arange(nx),np.arange(ny),indexing='ij'),-1).reshape(-1,2);boxes(W,np.column_stack([x0+(g[:,0]+.5)*.4,y0+(g[:,1]+.5)*.4,np.full(len(g),KH-.012)+rng.normal(size=len(g))*.0008]),(.1985,.1985,.0155),'tactile',b=.003)
    g=np.stack(np.meshgrid(np.arange(nx*6),np.arange(ny*6),indexing='ij'),-1).reshape(-1,2);inst(W,turn([(.0125,0),(.0115,.003),(.007,.0052),(.0001,.0056)],8),np.column_stack([x0+(g+.5)*.4/6+[0,y0-x0],np.full(len(g),KH+.0035)]),1.,'tactile')
tactile(37.4,39.8,YK+.15,YK+.95);tactile(37.4,39.8,YR-.95,YR-.15)
# leaves and scraps that collect in the gutters and against the kerbs
def fallen(n,f,s,mats):p=f(n);p=np.column_stack([p,U(.004,.014,n)+(0 if p.shape[1]==2 else 0)]) if p.shape[1]==2 else p;a=U(0,6.3,n);inst(W,LEAF,p,(s*U(.6,1.3,n))[:,None]*[1,1,.5],[mats[i] for i in rng.integers(len(mats),size=n)],rz(a)@rx(rng.normal(size=n)*.16)@ry(rng.normal(size=n)*.16),U(0,1,(n,2)))
fallen(420,lambda n:np.column_stack([U(-3,60,n)+rng.normal(size=n)*1.5,YK-.03-np.abs(rng.normal(size=n))*.10]),.030,['lf_dry','lf_dry','pl_leafb'])
fallen(420,lambda n:np.column_stack([U(-3,60,n),YR+.03+np.abs(rng.normal(size=n))*.10]),.030,['lf_dry','lf_dry','pl_leafb'])
for tx in(5.3,28.2,43.6):fallen(110,lambda n:np.column_stack([tx+rng.normal(size=n)*1.3,np.clip(YB+.9+rng.normal(size=n)*.8,YB-1.2,YR-.2),KH+U(.004,.012,n)]),.032,['lf_dry','pl_leafb','pl_leaf'])
def scrap(x,y,z):
    q=rng.integers(4)
    if q<2: # crumpled paper or a till receipt
        g=np.stack(np.meshgrid(np.linspace(-1,1,5),np.linspace(-1,1,5),indexing='ij'),-1)*[U(.03,.06),U(.02,.05)];P=np.concatenate([g,np.abs(rng.normal(size=(5,5,1)))*.012+.004],-1)@rotz(U(0,360)).T+[x,y,z];grid(W,P,['paper','pl_white','bk_a'][q if U()<.7 else 2])
    elif q==2:A=K();lathe(A,[(.001,0),(.028,0),(.038,.095),(.041,.097)],['pl_white','card'][rng.integers(2)],14);W.merge(A,rotz(U(0,360))@rotx(90),(x,y,z+.036))
    else:box(W,(-.02,-.006,0),(.02,.006,.004),['pl_red','pl_yel','bk_i'][rng.integers(3)],b=.001,R=rotz(U(0,360)),t=(x,y,z+.001))
for _ in range(16):scrap(U(1,45),YK-.06-abs(rng.normal())*.08,.001)
for _ in range(16):scrap(U(1,45),YR+.06+abs(rng.normal())*.08,.001)
for _ in range(7):scrap(U(5,40),YL-U(.05,.2),KH)
def pigeon(x,y,z,yaw,peck=False):
    A=K();t=np.linspace(0,1,9);r_=np.array([.006,.032,.052,.062,.060,.050,.036,.024,.010]);p=np.stack([.13-.27*t,0*t,.115+.035*(1-t)-.02*t],1);tube(A,p,r_,'pig_g',12);tube(A,[(-.10,0,.100),(-.17,0,.088),(-.215,0,.080)],[.024,.022,.020],'pig_d',8)
    h=[(.095,0,.145),(.135,0,.150),(.165,0,.085),(.175,0,.045)] if peck else [(.09,0,.145),(.115,0,.185),(.122,0,.222),(.128,0,.245)];tube(A,h,[.040,.027,.019,.019],'pig_d',10);e=np.array(h[-1]);sphere(A,e,(.023,.018,.019),'pig_g',9);tube(A,[e+[.018,0,0],e+[.035,0,-.006 if not peck else -.02],e+[.044,0,-.010 if not peck else -.03]],[.007,.004,.001],'pl_black',6)
    for s in(-1,1):A.bx((-.10,-.004,-.028),(.07,.004,.022),'pig_g',b=.003,R=rotz(s*7)@roty(6),t=(-.02,s*.055,.128));A.bx((-.13,s*.055-.005,.10),(-.07,s*.055+.005,.112),'pig_d',b=.002);tube(A,[(.0,s*.022,.07),(.004,s*.024,.03),(.0,s*.024,.004)],.004,'pl_red',5);A.bx((-.012,s*.024-.014,0),(.034,s*.024+.014,.004),'pl_red',b=.001)
    W.merge(A,rotz(yaw),(x,y,z))
for x,y,a,q in((7.0,YR-1.35,200,1),(7.35,YR-1.62,140,0),(6.75,YR-1.85,20,1),(7.7,YR-1.2,250,1),(10.4,YK+.33,30,0),(10.85,YK+.55,170,1),(19.2,YK+.36,60,1),(31.2,YR-1.5,300,1),(24.2,YL-.30,10,0)):pigeon(x,y,KH,a,q)
# flowers hung from the lamp columns further along
def basket(x,y,z):
    lathe(W,[(.001,-.20),(.10,-.17),(.17,-.08),(.19,0),(.001,.0)],'st_soil',18,c=(x,y,z))
    for a in(0,2.09,4.19):tube(W,[(x+.19*np.cos(a),y+.19*np.sin(a),z),(x+.1*np.cos(a),y+.1*np.sin(a),z+.24),(x,y,z+.46)],.003,'st_black',4)
    n=420;t=U(0,2*np.pi,n);q=U(-.9,1,n);e=np.sqrt(1-q*q)*U(.7,1,n);p=np.stack([x+.30*e*np.cos(t),y+.30*e*np.sin(t),z-.02+.24*q-.10*(q<-.2)],1);leafs(W,p,.045,['pl_leaf','pl_leafb'],rng);k=U(size=n)<.4;inst(W,shops.PETAL,(p+(p-[x,y,z])*.12)[k],.034,[['flw_r','flw_p','flw_w','flw_v'][i] for i in rng.integers(4,size=k.sum())],rrand(rng,k.sum(),.5),U(.3,1,(k.sum(),2)))
for x,y in((36,YK+.42),(58,YK+.42),(30.5,YR-.5),(68,YR-.5)):
    for s in(-1,1):tube(W,[(x,y,3.72),(x,y+s*.2,3.76),(x,y+s*.42,3.74)],.012,'st_black',7);basket(x,y+s*.42,3.26)
W.save(os.path.join(OUT,'street.msh'))
