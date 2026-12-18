"""Physical matrices, direct partial traces and a Lindblad generator.
Run as python -I -B physical.py. No external packages."""
import math
import json
from itertools import product

def mat(n,f):
    return [[f(i,j) for j in range(n)] for i in range(n)]

def adj(a):
    return [[v.conjugate() for v in row] for row in zip(*a)]

def mul(a,b):
    # Skip structural zeros in the left factor.
    out=[]
    for row in a:
        temp=[0j]*len(b[0])
        for k,x in enumerate(row):
            if x:
                for j,y in enumerate(b[k]):
                    temp[j]+=x*y
        out.append(temp)
    return out

def add(a,b,z=1):
    return mat(len(a),lambda i,j:a[i][j]+z*b[i][j])

def scale(a,z):
    return [[x*z for x in row] for row in a]

def norm2(a):
    return sum(abs(x)**2 for row in a for x in row)

def ip(a,b):
    return sum(x.conjugate()*y for row,col in zip(a,b) for x,y in zip(row,col))

def inverse(a):
    n=len(a)
    t=[row+[float(k==i) for k in range(n)] for i,row in enumerate(a)]
    for i in range(n):
        p=max(range(i,n),key=lambda j:abs(t[j][i]))
        t[p],t[i]=t[i],t[p]
        x=t[i][i]
        assert abs(x)>1.e-11
        t[i]=[v/x for v in t[i]]
        for j in range(n):
            if i!=j:
                t[j]=[a-t[j][i]*b for a,b in zip(t[j],t[i])]
    return [row[n:] for row in t]

def tensor(a,b):
    return [[x*y for x in r for y in s] for r in a for s in b]

def real(x):
    assert abs(x.imag)<2.e-8
    return x.real

def strip(n):
    # Group all tested bits first and all spectator bits last, both big endian.
    m=2**n
    d=m*m
    words=list(product((1,-1),repeat=n))
    def local(t,s,p,q):
        # First rotate s by H when the sign p=-1, then apply (3I+4i XX)/5.
        if t==p:
            v,a=0.6,s
        else:
            v,a=0.8j,-s
        if p==1:
            return v*(a==q)
        return v*(-1 if q==a==-1 else 1)/math.sqrt(2)
    u=mat(d,lambda i,j:math.prod(local(*coords) for coords in zip(
        words[i//m],words[i%m],words[j//m],words[j%m])))
    ud=adj(u)
    assert norm2(add(mul(ud,u),mat(d,lambda i,j:i==j),-1))<1.e-19
    def diag_conj(values):
        return mul([[a*b for a,b in zip(row,values)] for row in u],ud)
    def bond(t,s,j):
        w=t[j]*t[j+1]
        return (2+w)*(2+(-1)**j*s[j]*s[j+1])*((3-w) if j==0 else 1)
    pairs=list(product(words,repeat=2))
    mass=[math.prod(2+z for z in t)*math.prod(3+z for z in s)*
          math.prod(bond(t,s,j) for j in range(n-1)) for t,s in pairs]
    w=diag_conj([v/sum(mass) for v in mass])
    def partial(a):
        return mat(m,lambda i,j:sum(a[m*k+i][m*k+j] for k in range(m)))
    def residual(a,weight):
        reduced=partial(weight)
        coeff=mul(partial(mul(a,weight)),inverse(reduced))
        return add(a,tensor(mat(m,lambda i,j:i==j),coeff),-1)
    def cost(a,b,weight=w):
        return ip(a,mul(b,weight))
    sp=[[1]]
    for _ in range(n):
        sp=tensor(sp,[[1.25,0.5j],[0.5j,.75]])
    def observable(bit,s):
        return tensor(mat(m,lambda i,j:(i==j)*words[i][bit]),s)
    x=residual(observable(-1,sp),w)
    y=residual(observable(0,sp),w)
    herm=residual(observable(0,mat(m,lambda i,j:i==j)),w)
    skew=add(herm,adj(herm),-1)
    skew2=real(cost(skew,skew))
    cross=cost(x,y)
    assert abs(cross)>1.e-7 and skew2>1.e-7
    norms=[real(cost(y,y))]
    costs=[]
    eta=1/18
    for j in range(n-1):
        # Delete all terms on this cut with a scalar chosen to give F <= I.
        f=diag_conj([(2 if j==0 else 1)/bond(t,s,j) for t,s in pairs])
        w0=mul(f,w)
        e=residual(y,w0)
        assert abs(cost(x,e,w0))<1.e-8
        loss=real(cost(e,e,w0))
        df=mul(e,f)
        assert real(cost(df,df))<=loss+1.e-8 and eta*norms[-1]<=loss+1.e-8
        y=add(y,df,-1)
        assert abs(cost(x,y)-cross)<1.e-8 and norm2(partial(mul(y,w)))<1.e-17
        for k in range(j+2,n):
            bit=1<<(2*n-k-1)
            for a,row in enumerate(y):
                for b,v in enumerate(row):
                    if (a^b)&bit:
                        assert abs(v)<1.e-8
                    assert abs(v-y[a^bit][b^bit])<1.e-8
        norms.append(real(cost(y,y)))
        costs.append(loss)
        assert norms[-1]+loss<=norms[-2]+1.e-8
    ratio=abs(cross)/math.sqrt(real(cost(x,x))*norms[0])
    assert ratio <= (1-eta)**((n-2)/2)
    return dict(cross=[cross.real,cross.imag],norms=norms,loss=costs,skew2=skew2,cosine=ratio)

def center():
    # Order flag L, spin L, flag R, spin R, reference. Flags are in energy basis.
    # Each of two 4-level sites has a free qubit. Test a non-Hermitian D1 operator.
    n=32
    def pop(i):
        l,r=1-2*(i>>4),1-2*((i>>2)&1)
        return (2+l*r)*(3-l*r)*(2+l)*(2-r)
    probs=list(map(pop,range(n)))
    def wt(a,b):
        return sum(x.conjugate()*y*probs[j] for row,col in zip(a,b)
                   for j,(x,y) in enumerate(zip(row,col)))/sum(probs)
    def block(r,s,t):
        return [[1+r,2j*s-t],[r+1j,t+3j*s]]
    v=mat(n,lambda i,j:((i>>2)==(j>>2))*block((i>>2)&1,(i>>1)&1,(j>>1)&1)[i%2][j%2])
    basis=[]
    for l,a,b,p,q in product(range(2),repeat=5):
        e=mat(n,lambda i,j:(i>>3==2*l+a and j>>3==2*l+b and i%2==p and j%2==q
                            and i&6==j&6))
        basis.append(e)
    y=mat(n,lambda i,j:0j)
    for e in basis:
        y=add(y,e,wt(e,v)/wt(e,e))
    assert max(abs(wt(e,add(v,y,-1))) for e in basis)<1.e-10
    for i,row in enumerate(y):
        for j,val in enumerate(row):
            if i>>1!=j>>1: assert abs(val)<1.e-10
            assert abs(val-y[i^8][j^8])<1.e-10
    assert abs(y[0][0]-y[16][16])>1.e-5 and abs(y[0][1])>0.1
    return [real(wt(y,y)),real(wt(add(v,y,-1),add(v,y,-1))),y[0][0].real,y[16][16].real]

def bath():
    # E=0,log 3. Group rows by material then reference. Leading input is faithful.
    rho=[[.47,0,0,.24+.18j],[0,.28,.06j,0],[0,-.06j,.03,0],[.24-.18j,0,0,.22]]
    tau=mat(4,lambda i,j:(i==j)*(.375 if i<2 else .125))
    basis=[[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]]
    moves=[]
    for b in basis:
        for gap in (-1,0,1):
            op=mat(2,lambda i,j:(j-i==gap)*b[i][j]/math.sqrt(2))
            if norm2(op):
                moves.append((tensor(op,[[1,0],[0,1]]),min(1,3.**gap)))
    def generator(a):
        out=mat(4,lambda i,j:0j)
        for jump,rate in moves:
            h=mul(adj(jump),jump)
            out=add(out,add(mul(mul(jump,a),adj(jump)),add(mul(h,a),mul(a,h)),-.5),rate)
        return out
    assert norm2(generator(tau))<1.e-24
    def evolve(a,t):
        term=out=a
        for k in range(1,24):
            term=scale(generator(term),t/k)
            out=add(out,term)
        return out
    def fun(a,f):
        # Polynomial interpolation in each invariant pair
        r=mat(4,lambda i,j:0j)
        for i,j in ((0,3),(1,2)):
            c=(a[i][i]+a[j][j]).real/2
            d=math.hypot((a[i][i]-a[j][j]).real/2,abs(a[i][j]))
            assert c>d>0
            v,u=f(c+d),f(c-d)
            for x,y in product((i,j),repeat=2):
                r[x][y]=(x==y)*(v+u)/2+(v-u)/(2*d)*(a[x][y]-c*(x==y))
        return r
    def data(a):
        logdiff=add(fun(a,math.log),fun(tau,math.log),-1)
        entropy=real(ip(a,logdiff))
        prod=-real(ip(generator(a),logdiff))
        z=mul(fun(a,math.sqrt),fun(tau,lambda x:1/math.sqrt(x)))
        lower=0
        for op,rate in moves:
            comm=add(mul(op,z),mul(z,op),-1)
            lower+=2*rate*real(ip(comm,mul(comm,tau)))
        assert prod>=lower>0
        return [entropy,prod,lower]
    t=.11
    v=evolve(rho,t)
    # A material phase gate chosen to make the recovered entry real.
    score=real((v[0][0]+v[3][3])/2)+abs(v[0][3])
    assert score>.5
    a,b=data(rho),data(v)
    assert t*(score-.5)**2<=a[0]-b[0]
    return a+b+[score]

if __name__=="__main__":
    print(json.dumps({'strip3':strip(3),'strip4':strip(4),'center':center(),'bath':bath()},indent=2))
