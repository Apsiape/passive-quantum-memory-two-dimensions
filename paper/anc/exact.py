"""Exact computation in the real Pauli algebra. Standard library, python -I -B exact.py."""
from fractions import Fraction as F
import json

# Coordinates a,b,s,c,d.  Each key is X^x Z^z, including real skew factors J=XZ.
def plus(*vs):
    d = {}
    for v in vs:
        for k, x in v.items():
            d[k] = d.get(k, 0) + x
    return {k: x for k, x in d.items() if x}

def scale(a, v):
    return {k: a*x for k, x in v.items() if a*x}

one = {(0, 0): F(1)}
def prod(*vs):
    out = one
    for v in vs:
        temp = {}
        for (x, z), a in out.items():
            for (u, t), b in v.items():
                k = x ^ u, z ^ t
                temp[k] = temp.get(k, 0) + (-1)**((z & u).bit_count()) * a*b
        out = {k: t for k, t in temp.items() if t}
    return out

def adj(v):
    return {(x,z): (-1)**((x & z).bit_count())*t for (x,z),t in v.items()}

def dot(w, x, y):
    return prod(adj(x), y, w).get((0, 0), F(0))  # normalized trace

def m(v):
    return {k:t for k,t in v.items() if (k[0] | k[1]) & ~4 == 0}

def project(w, y):
    # Right orthogonality is E_A[(Y-P)W]=0. Invert the two by two marginal.
    v = m(w)
    dual = plus(scale(2*v[0,0], one), scale(-1,v))
    det = prod(dual, v)
    assert len(det) == 1 and det[0,0] > 0
    return scale(1/det[0,0], prod(m(prod(y,w)), dual))

def centered(w, y):
    return plus(y,scale(-1,project(w,y)))

def factor(n,p):
    return plus(scale(n,one),p)

a,b,s,c,d = [{(0,1<<k):F(1)} for k in range(5)]
B = scale(F(1,5),plus(scale(3,b),scale(4,{(6,0):1})))
S = scale(F(1,5),plus(scale(3,s),scale(4,{(6,6):1})))
edges = [prod(a,B),prod(B,c),prod(c,d)]
ops = edges + [S,B]
assert all(prod(p,p)==one and adj(p)==p for p in ops)
assert all(prod(p,q)==prod(q,p) for p in ops for q in ops)
w = prod(*(factor(n,p) for n,p in zip([2,2,2,3,2],ops)))
j = {(4,4):F(1)}
left = prod(a,plus(one,j))
right = prod(d,plus(one,j))
y = centered(w,left)
x = centered(w,right)
cor = dot(w,x,y)
assert cor and not m(prod(y,w))
norms = [dot(w,y,y)]
losses = []
for i,e in enumerate(edges):
    f = scale(F(1,3),factor(2,scale(-1,e)))
    cut = prod(f,w)
    u = centered(cut,y)
    g = prod(u,f)
    assert dot(cut,x,u)==dot(w,x,g)==0
    t = dot(cut,u,u)
    assert dot(w,g,g) <= t and 3*t >= norms[-1]
    y = plus(y,scale(-1,g))
    assert dot(w,x,y)==cor and not m(prod(y,w))
    mask = [7,15,31][i]
    assert all((k[0]|k[1]) & ~mask == 0 for k in y)
    norms.append(dot(w,y,y))
    assert norms[-1] <= norms[-2]-t
    losses.append(t)

# Single-site spectator projection is generally not a *-map.
witness = centered(w, {(2,0):F(1)})
skew = plus(witness,scale(-1,adj(witness)))
if not skew:
    witness = centered(w, {(2,4):F(1)})
    skew = plus(witness,scale(-1,adj(witness)))
assert skew

# Independent check of the rectangle sizes used for alternating core intervals.
cases = 0
for r in range(1,10):
    u = 4*r+2
    for l in range(2*u,2*u+80):
        count = 2*(l//(2*u))
        points = [j*l//count for j in range(count+1)]
        cores = [set(range(a+r,b-r)) for a,b in zip(points,points[1:])]
        for color in [0,1]:
            keep = set().union(*cores[color::2])
            thick = {(p+i)%l for p in keep for i in range(-r,r+1)}
            assert thick == set().union(*(set(range(points[j],points[j+1]))
                                          for j in range(color,count,2)))
            assert all(u<=b-a<=2*u for a,b in zip(points,points[1:]))
        cases += 1
values = [dot(w,one,one),cor,dot(w,x,x),*norms,*losses,dot(w,skew,skew)]
print(json.dumps(dict(engine="rational Pauli coefficients",ring_cases=cases,
    order="mean weight, cross, right norm^2, four left norms^2, three cut costs, skew norm^2",
    exact=[str(v) for v in values], numeric=[round(float(v),9) for v in values]),indent=2))
