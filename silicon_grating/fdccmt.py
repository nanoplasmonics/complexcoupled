
"""Finite-difference (Yee) full-vector reference modes with PML, plus local-change sections.
exp(+jwt - j beta z).  All outer walls PEC; a lateral mirror with E normal to it is the wall x=0.
V = edge voltages of E_t, I = Y V = H_t.   K Y V = beta^2 V,  K, Y complex symmetric, V^T Y V = 1.
Grid lines lie on every wall, so each unknown is a tangential E and eps is a plain area average."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
def grid(xb, n, eta):
    """Nodes; xb walls, n cells per segment, eta = wall spacing / mean spacing (same at every wall)."""
    xb=np.array(xb,float); n=np.array(n); w=eta*(xb[-1]-xb[0])/n.sum(); out=[xb[:1]]; ns=len(n)
    for i in range(ns):
        t=np.arange(1,n[i]+1)/n[i]; d=xb[i+1]-xb[i]; A=d/n[i]; B=A-w
        f,ph=(.5,np.pi) if i==0 else ((.5,0.) if i==ns-1 else (1.,0.)); b=2*np.pi*f
        out.append(xb[i]+n[i]*(A*t-B*(np.sin(b*t+ph)-np.sin(ph))/b))
    x=np.concatenate(out); assert (np.diff(x)>0).all(); return x
def cplx(x,pml,sig):
    X=x.astype(complex); lo,hi=pml
    if lo: f=np.maximum(0,(x[0]+lo-x)/lo); X+=1j*sig*lo*f**3/3
    if hi: f=np.maximum(0,(x-x[-1]+hi)/hi); X-=1j*sig*hi*f**3/3
    return np.diff(X)
class FD:
    def __init__(s,x,y,pmlx=(0,0),pmly=(0,0),sig=4.):
        s.x,s.y=x,y; dx,dy=cplx(x,pmlx,sig),cplx(y,pmly,sig); s.dx,s.dy=dx,dy
        nx,ny=len(dx),len(dy); s.nx,s.ny=nx,ny
        dd=lambda n: sp.diags([np.ones(n),-np.ones(n)],[0,1],shape=(n,n+1)).tocsr()*-1     # node->cell difference
        Dx,Dy=dd(nx),dd(ny); Ix,Iy=sp.eye(nx),sp.eye(ny); Jx,Jy=sp.eye(nx-1),sp.eye(ny-1)
        Dxi,Dyi=Dx[:,1:-1],Dy[:,1:-1]
        s.G=sp.vstack([sp.kron(Dxi,Jy),sp.kron(Jx,Dyi)]).tocsr()         # interior nodes -> (ex,ey)
        s.C=sp.hstack([-sp.kron(Ix,Dyi),sp.kron(Dxi,Iy)]).tocsr()        # (ex,ey) -> cells
        dxd,dyd=(dx[1:]+dx[:-1])/2,(dy[1:]+dy[:-1])/2
        s.mu=np.r_[np.outer(dx,1/dyd).ravel(),np.outer(1/dxd,dy).ravel()]
        s.CC=(s.C.T@sp.diags(1/np.outer(dx,dy).ravel())@s.C).tocsr()
    def cells(s,f):
        xc,yc=(s.x[1:]+s.x[:-1])/2,(s.y[1:]+s.y[:-1])/2; return f(xc[:,None],yc[None,:])*np.ones((s.nx,s.ny))
    def mat(s,e):
        dx,dy=s.dx,s.dy
        ex=(e[:,:-1]*dy[:-1]+e[:,1:]*dy[1:])/2/dx[:,None]
        ey=(e[:-1]*dx[:-1,None]+e[1:]*dx[1:,None])/2/dy
        q=e*np.outer(dx,dy)/4; ez=q[1:,1:]+q[1:,:-1]+q[:-1,1:]+q[:-1,:-1]
        return np.r_[ex.ravel(),ey.ravel()], ez.ravel()
    def ops(s,e,k0):
        et,ez=s.mat(e)
        return (k0**2*sp.diags(s.mu)-s.G@sp.diags(1/ez)@s.G.T).tocsr(), (sp.diags(et)-s.CC/k0**2).tocsr()
    def modes(s,e,k0,n0,k):
        K,Y=s.ops(e,k0); A=(K@Y).tocsc(); lu=sla.splu(A-(n0*k0)**2*sp.eye(A.shape[0],format='csc'))
        op=sla.LinearOperator(A.shape,lu.solve,dtype=complex)
        w,V=sla.eigs(op,k=k,v0=np.random.default_rng(0).standard_normal(A.shape[0])+0j)
        V=V/np.sqrt(np.sum(V*(Y@V),0)); I=Y@V; b2=np.sum(I*(K@I),0)
        o=np.argsort(abs(b2-(n0*k0)**2)); return b2[o],V[:,o],I[:,o]
class Section:
    """Local change of the reference: only edges/nodes where eps differs are touched."""
    def __init__(s,fd,e0,e1,V,I):
        (t0,z0),(t1,z1)=fd.mat(e0),fd.mat(e1); r=np.flatnonzero(abs(t1-t0)>1e-14*abs(t0)); q=np.flatnonzero(abs(z1-z0)>1e-14*abs(z0))
        v=V[r]; g=fd.G.T.tocsr()[q]@I
        s.dY=v.T@((t1-t0)[r,None]*v); s.dK=-g.T@((1/z1-1/z0)[q,None]*g); s.nloc=len(r)+len(q)
    def solve(s,b2,K=None):
        K=K or len(b2); Y=np.eye(K)+s.dY[:K,:K]; Z=np.diag(b2[:K])+s.dK[:K,:K]
        w,a=np.linalg.eig(Z@Y); return w,a,Y@a
