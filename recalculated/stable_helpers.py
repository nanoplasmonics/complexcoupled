from besselmm import *
from scipy.linalg import sqrtm,solve

def adm(S):
 g=np.sqrt(np.diag(S.b.G))
 M=S.M/g[:,None]/g[None,:]; K=S.K/g[:,None]/g[None,:]
 A=solve(M,K); Z=np.exp(1j*np.pi/4)*sqrtm(-1j*A).astype(complex)
 return (M@Z/S.k0)*g[:,None]*g[None,:]
def stable_match(W,F,c,beta):
 Yw,Yf=adm(W),adm(F)
 h=solve(Yw+Yf,Yw@c+beta/W.k0*W.M@c)
 return h
