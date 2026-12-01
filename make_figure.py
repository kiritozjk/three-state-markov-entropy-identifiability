import numpy as np, matplotlib.pyplot as plt
s=4.; c0=2*np.pi/np.sqrt(3); tstar=(s*s-c0*c0)/(2*s); a=np.linspace(0,.99999,450); t=a*tstar; c=np.hypot(c0,t); ss=np.array([s-t,np.full_like(t,s),s+t]); y=2*c/3*np.log((ss+c)/(ss-c)).sum(axis=0)
fig,ax=plt.subplots(figsize=(6.5,3.3)); ax.plot(a,y,color='#265d97'); ax.axhline(y[0],ls='--',color='#999'); ax.set(xlabel='Fraction of feasible path, t / t*',ylabel='Entropy per sampling interval',xlim=(0,1));ax.grid(alpha=.2);fig.tight_layout();fig.savefig('figure.pdf');plt.close(fig)
