"""Penalized linear least squares solved by Golub-Kahan LSQR, not gradient descent."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from sklearn.preprocessing import normalize
class CountRatioRidge:
 def fit(self,x,y,alpha=1.,ratio=True):
  self.classes=np.unique(y);self.models=[];self.alpha=alpha
  for label in (self.classes[-1:] if len(self.classes)==2 else self.classes):
   z=y==label
   if ratio:
    p=np.asarray(x[z].sum(axis=0)).ravel()+1.;q=np.asarray(x[~z].sum(axis=0)).ravel()+1.
    r=np.log(p/p.sum())-np.log(q/q.sum());r=np.clip(np.abs(r),.15,6.)
   else:r=np.ones(x.shape[1])
   a=normalize(x.multiply(r).tocsr(),copy=False);a=sparse.hstack([a,np.ones((a.shape[0],1))],format='csr')
   target=z.astype(float)*2-1
   sol=lsqr(a,target,damp=np.sqrt(alpha),atol=2e-4,btol=2e-4,iter_lim=120)
   self.models.append((r,sol[0],{'stop':int(sol[1]),'iterations':int(sol[2]),'residual':float(sol[3])}))
  return self
 def decision_function(self,x):
  out=[]
  for r,w,_ in self.models:
   a=normalize(x.multiply(r).tocsr(),copy=False);out.append(np.asarray(a@w[:-1]).ravel()+w[-1])
  out=np.column_stack(out)
  return np.c_[-out[:,0],out[:,0]] if len(self.classes)==2 else out
 def predict(self,x):return self.classes[self.decision_function(x).argmax(axis=1)]
