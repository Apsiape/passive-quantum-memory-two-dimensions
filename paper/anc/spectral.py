"""Mixed physical and energy coordinates.
Run as python -I -B spectral.py. Only the standard library is needed."""
from itertools import product
from math import sqrt, log, exp, isclose
from fractions import Fraction
import json

def strip(n):
    # Cells are ordered from least significant to most significant.
    # Each energy label i has low bit for the tested spin, high bit for the collar.
    m=1<<n
    d=4**n
    def cell(i):
        p=i%2
        vals=[]
        for a in range(2):
            if p:
                h=(-1)**(a*(i//2))/sqrt(2)
            else:
                h=int(i==2*a)
            if h:
                vals.extend([(p,a,3*h/5),(1-p,1-a,4j*h/5)])
        return vals
    psi=[[0j]*(m*d) for _ in range(m)]
    mass=[]
    bare=[[] for _ in range(n-1)]
    for e in range(d):
        c=[(e>>(2*j))%4 for j in range(n)]
        for term in product(*(cell(i) for i in c)):
            val=1.
            t=s=0
            for j,(a,b,g) in enumerate(term):
                val*=g
                t+=a<<j
                s+=b<<j
            psi[s][e*m+t]=val
        node=1
        for q in c:
            node*=[12,4,6,2][q]
        bonds=[]
        for k in range(1,n):
            diff=c[k]^c[k-1]
            b=[3,1][diff%2]*[3,1][(diff//2)^((k-1)%2)]
            if k==1:
                b*=[2,4][diff%2]
            bonds.append(b)
        val=node
        for b in bonds:
            val*=b
        mass.append(val)
        for j,b in enumerate(bonds):
            bare[j].append((2 if j==0 else 1)*val//b)
    total=sum(mass)
    def model(vec,part):
        # One row for each spectator output s, columns (e,t) = energy input, tested output.
        out=[]
        for s in range(m):
            r=[0j]*(m*d)
            for u in range(m):
                if not part and u!=s: continue
                a=1
                if part:
                    for j in range(n):
                        a*=[1.25,.5j,.5j,.75][2*((s>>j)%2)+((u>>j)%2)]
                for k,z in enumerate(psi[u]):
                    r[k]+=a*z
            out.append([z*(-1 if k&vec else 1) for k,z in enumerate(r)])
        return out
    def dot(a,b,w):
        return sum(x.conjugate()*y*w[k//m] for k,(x,y) in enumerate(zip(a,b)))/total
    def overlap(a,b,w=mass):
        return sum(dot(u,v,w) for u,v in zip(a,b))
    def frame(w):
        res=[]
        for v in psi:
            for u in res:
                a=dot(u,v,w)
                v=[x-a*y for x,y in zip(v,u)]
            length=sqrt(dot(v,v,w).real)
            res.append([x/length for x in v])
        return res
    def center_rows(a,fr,w=mass):
        out=[]
        for v in a:
            for u in fr:
                z=dot(u,v,w)
                v=[x-z*y for x,y in zip(v,u)]
            out.append(v)
        return out
    def from_energy(a):
        # Apply the local change of coordinates back to physical input labels.
        ret=[]
        for row in a:
            r=row
            for j in range(n):
                p=m*(4**j)
                nxt=[0j]*len(r)
                for k,z in enumerate(r):
                    v=(k//p)%4
                    for t,s,x in cell(v):
                        nxt[k+(t+2*s-v)*p]+=z*x.conjugate()
                r=nxt
            ret.append(r)
        return ret
    fr=frame(mass)
    y=center_rows(model(1,True),fr)
    x=center_rows(model(m//2,True),fr)
    cr=overlap(x,y)
    assert abs(cr)>1.e-6
    herm=from_energy(center_rows(model(1,False),fr))
    loc=[sum(((t>>j&1)+2*(s>>j&1))*4**j for j in range(n))
         for s in range(m) for t in range(m)]
    skew=[[0j]*(m*d) for _ in range(m)]
    for i,out in enumerate(loc):
        for j,inp in enumerate(loc):
            v=herm[i//m][inp*m+i%m]-herm[j//m][out*m+j%m].conjugate()
            if v:
                for k in range(d):
                    skew[i//m][k*m+i%m]+=v*psi[j//m][k*m+j%m]
    skew2=overlap(skew,skew).real
    assert skew2>1.e-6
    norms=[overlap(y,y).real]
    losses=[]
    for j,cut in enumerate(bare):
        val=center_rows(y,frame(cut),cut)
        assert abs(overlap(x,val,cut))<1.e-10
        loss=overlap(val,val,cut).real
        losses.append(loss)
        y=[[v-u*cut[k//m]/mass[k//m] for k,(v,u) in enumerate(zip(a,b))]
           for a,b in zip(y,val)]
        assert max(abs(dot(p,v,mass)) for p in psi for v in y)<1.e-9
        assert abs(overlap(x,y)-cr)<1.e-9
        physical=from_energy(y)
        for bit in range(j+2,n):
            h=1<<bit
            f=4**bit
            for row in physical:
                for k,z in enumerate(row):
                    assert abs(z-row[k^(m*f+h)])<1.e-9
                    if bool(k&h)!=bool((k//m)&f):
                        assert abs(z)<1.e-9
        norms.append(overlap(y,y).real)
        assert norms[-1]+loss<=norms[-2]+1.e-8 and 18*loss>=norms[-2]-1.e-8
    cosine=abs(cr)/sqrt(overlap(x,x).real*norms[0])
    assert cosine<=(17/18)**((n-2)/2)
    return dict(cross=[cr.real,cr.imag],norms=norms,loss=losses,skew2=skew2,cosine=cosine)

def center():
    # Condition on flag L, average the two diagonal spin-R entries for each flag R.
    # For flags equal the weight from the bonds is 6, otherwise 4.
    w=[[18,36],[4,18]]
    n=sum(map(sum,w))
    total=0
    kept=0
    z=[]
    for l in range(2):
        m=sum(w[l])
        p=Fraction(w[l][1],m)
        # Average reference matrix [[1+p, i-1/2],[p+i, 1/2+3i/2]].
        z.append(float(1+p))
        kept+=m*((1+p)**2+Fraction(5,4)+p*p+1+Fraction(10,4))
        for r,s,t in product(range(2),repeat=3):
            total+=w[l][r]*((1+r)**2+4*s+t+r+1+t+9*s)
    a=kept/(2*n)
    return [float(a),float(Fraction(total,4*n)-a)]+z

def bath():
    # Population relaxation rate 4/3 and coherence decay rate 5/3.
    # Compute production exclusively from transitions between eigenvectors of rho.
    def test(t):
        u,v=exp(-4*t/3),exp(-5*t/3)
        l=[.375+.095*u,.375-.095*u]
        spec=[]
        for b,c in enumerate([(.24+.18j)*v,.06j*v]):
            i,j=b,3-b
            a,d=l[b],.5-l[1-b]
            p=(a+d+sqrt((a-d)**2+4*abs(c)**2))/2
            for prob in (p,a+d-p):
                vec=[0j]*4
                vec[i],vec[j]=c,prob-a
                size=sqrt(sum(abs(x)**2 for x in vec))
                spec.append((prob,[x/size for x in vec]))
        assert all(p>0 for p,x in spec)
        D=P=L=0.
        for pj,x in spec:
            D+=pj*(log(pj)-sum(abs(z)**2*log(3/8 if j<2 else 1/8)
                               for j,z in enumerate(x)))
            for pi,y in spec:
                y=[z.conjugate() for z in y]
                down=x[2]*y[0]+x[3]*y[1]
                up=x[0]*y[2]+x[1]*y[3]
                ph=(x[0]*y[0]+x[1]*y[1]-x[2]*y[2]-x[3]*y[3])/sqrt(2)
                for amp,q in ((down,1/3),(up,3),(ph,1)):
                    w=abs(amp)**2/max(1,q)
                    P+=.5*w*(pj-q*pi)*log(pj/(q*pi))
                    L+=2*w*(sqrt(pj)-sqrt(q*pi))**2
        assert P>L>0
        return [D,P,L]
    t=.11
    score=.25+.095*exp(-4*t/3)+.3*exp(-5*t/3)
    start,end=test(0),test(t)
    assert .5<score<1 and t*(score-.5)**2<start[0]-end[0]
    return start+end+[score]

if __name__=="__main__":
    result=dict(strip3=strip(3),strip4=strip(4),center=center(),bath=bath())
    print(json.dumps(result,indent=2))
