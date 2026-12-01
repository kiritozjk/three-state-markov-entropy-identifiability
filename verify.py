import itertools as it
import math
from fractions import Fraction as F
import numpy as np
import sympy as sp
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment, milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

# B03: exact characteristic polynomial, rate and entropy tests.
x,y,z,c,T=sp.symbols('x y z c T', real=True)
L=sp.Matrix([[-x-z,x+c,z-c],[x-c,-x-y,y+c],[z+c,y-c,-y-z]])
H=x+y+z
V=((x-y)**2+(x-z)**2+(y-z)**2)/2
cp=L.charpoly(); t=cp.gen; assert sp.expand(cp.as_expr()-t*((t+H)**2-V+3*c*c))==0
for H in [11,12,20,60]:
 s=H/3;c0=2*math.pi/math.sqrt(3);tstar=(s*s-c0*c0)/(2*s);P=np.ones((3,3))/3+math.exp(-H)*(np.eye(3)-np.ones((3,3))/3)
 for k in [1,2,3]:
  if s<=k*c0:continue
  tstar=(s*s-(k*c0)**2)/(2*s)
  prev=-1
  for a in [0,.5,.9,.99,.99999]:
   t=a*tstar; cc=math.hypot(k*c0,t); ss=np.array([s-t,s,s+t]);A=np.array(L.subs({x:ss[0],y:ss[1],z:ss[2],c:cc})).astype(float)
   assert np.all(A[~np.eye(3,dtype=bool)]>0)
   assert np.max(abs(expm(A)-P))<1e-12
   S=2*cc/3*np.log((ss+cc)/(ss-cc)).sum()
   assert S>prev;prev=S
   if H==12 and k==1:print('B03',a,S)
print('B03 exact characteristic polynomial and branch tests PASS')

