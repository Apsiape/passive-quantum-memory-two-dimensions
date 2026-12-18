"""Real-matrix computation. Standard library, python -I -B dense.py."""
import json
from math import sqrt

n = 32
def matrix(fn):
    return [[float(fn(i,j)) for j in range(n)] for i in range(n)]

def multiply(A,B):
    cols = list(zip(*B))
    return [[sum(a*b for a,b in zip(row,col)) for col in cols] for row in A]

def transpose(A):
    return [list(row) for row in zip(*A)]

def minus(A,B):
    return matrix(lambda i,j: A[i][j]-B[i][j])

def overlap(A,B):
    return sum(a*b for ra,rb in zip(A,B) for a,b in zip(ra,rb))/n

def ip(A,B,W):
    return overlap(A,multiply(B,W))

def spin(k,mask):
    return 1-2*bool(k&mask)

# Build an orthogonal basis by a rotation entangling the second and third qubits.
Id = matrix(lambda i,j:i==j)
U = matrix(lambda i,j:(2*(i==j)+spin(j,2)*(i==j^6))/sqrt(5))
assert overlap(U,U)>0.9999999
def spectral(fn):
    return multiply(matrix(lambda i,j: U[i][j]*fn(j)),transpose(U))

def population(k,skip=None):
    a,b,s,c,d = (spin(k,1<<j) for j in range(5))
    p = (3+s)*(2+b)
    for index,bond in enumerate((a*b,b*c,c*d)):
        if index!=skip:
            p *= 2+bond
    return p

W = spectral(population)
# Use a weighted Gram-Schmidt basis of the spectator algebra. No partial trace.
spectator = [matrix(lambda i,j: i&~4==j&~4 and i&4==p and j&4==q)
             for p in (0,4) for q in (0,4)]
def residual(A,V):
    frame = []
    for G in spectator:
        for D in frame:
            k = ip(D,G,V)
            G = matrix(lambda i,j:G[i][j]-k*D[i][j])
        size = sqrt(ip(G,G,V))
        frame.append(matrix(lambda i,j:G[i][j]/size))
    for D in frame:
        k = ip(D,A,V)
        A = matrix(lambda i,j:A[i][j]-k*D[i][j])
    return A

def initial(bit):
    return matrix(lambda i,j:spin(i,bit)*((i==j)+spin(j,4)*(i==j^4)))

X = residual(initial(16),W)
Y = residual(initial(1),W)
cross = ip(X,Y,W)
assert abs(cross)>1e-5
norms = [ip(Y,Y,W)]
costs = []
Winv = spectral(lambda k:1/population(k))
for b in range(3):
    V = spectral(lambda k:population(k,b))
    R = residual(Y,V)
    G = multiply(multiply(R,V),Winv)
    assert abs(ip(X,G,W))<1e-9
    costs.append(ip(R,R,V))
    Y = minus(Y,G)
    assert max(abs(ip(D,Y,W)) for D in spectator)<1e-9
    assert abs(ip(X,Y,W)-cross)<1e-9
    norms.append(ip(Y,Y,W))
    assert norms[-1]<=norms[-2]*2/3+1e-9
    off = [24,16,0][b]
    for flip in [8,16]:
        if flip&off:
            assert max(abs(Y[i][j]-Y[i^flip][j^flip]) for i in range(n)
                       for j in range(n))<1e-9
            assert max(abs(Y[i][j]) for i in range(n)
                       for j in range(n) if (i^j)&flip)<1e-9

for mask in [0,4]:
    Z = residual(matrix(lambda i,j:spin(j,mask)*(i==j^2)),W)
    skew = minus(Z,transpose(Z))
    if ip(skew,skew,W)>1e-8:
        break
assert ip(skew,skew,W)>1e-8
# Verify the two dilations on rings by reconstructing the site colours.
cases = 0
for radius in range(1,10):
    width = 4*radius+2
    for length in range(2*width,2*width+80):
        parts = length//width
        parts -= parts%2
        labels = [(((p+1)*parts-1)//length) % 2 for p in range(length)]
        cores = [i for i in range(length)
                 if all(labels[(i+j)%length]==labels[i] for j in range(-radius,radius+1))]
        reached = [set() for _ in labels]
        for i in cores:
            for j in range(-radius,radius+1):
                reached[(i+j)%length].add(labels[i])
        assert all(s=={c} for s,c in zip(reached,labels))
        cases += 1
values = [ip(Id,Id,W),cross,ip(X,X,W),*norms,*costs,ip(skew,skew,W)]
print(json.dumps(dict(engine="dense eigenvectors and weighted Gram-Schmidt",ring_cases=cases,
    order="mean weight, cross, right norm^2, four left norms^2, three cut costs, skew norm^2",
    numeric=[round(v,9) for v in values]),indent=2))
