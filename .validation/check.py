import numpy as np
from sklearn.datasets import make_moons, make_blobs
from sklearn.metrics import log_loss
from reticulum import AdaptiveBayesianReticulum as M
def data(s):
    g=np.random.RandomState(s); k=s%3
    if k==0: X=g.normal(size=(300,2)); y=(X[:,0]*X[:,1]>0).astype(int)
    elif k==1: X,y=make_moons(300,noise=.25,random_state=s)
    else: X,y=make_blobs(300,centers=5,n_features=3,cluster_std=2.,random_state=s); y=y%3
    return X,y
tot=bad=0; worst=0; ll=[[],[]]; miss=[]
for s in range(30):
    X,y=data(s); Xt,yt=X[200:],y[200:]; X,y=X[:200],y[:200]; c=len(np.unique(y)); p=np.ones(c)
    m=M(prior=tuple(p),n_iter=15,learning_rate_init=1e-1,n_gradient_descent_steps=200,initial_relative_stiffness=2,random_state=s).fit(X,y)
    if m.root_ is None: continue
    Xa=np.c_[np.ones(len(X)),X]; Xb=np.c_[np.ones(len(Xt)),Xt]; q=np.zeros((len(Xt),c)); shown=0.
    def go(n,w,v):
        global tot,bad,worst,shown,q
        a=1/(1+np.exp(-Xa@n.weights)); b=1/(1+np.exp(-Xb@n.weights))
        for ch,post,k,w1,v1 in ((n.left__child,n.posterior_left_,n.k_left_,w*a,v*b),(n.right_child,n.posterior_right,n.k_right,w*(1-a),v*(1-b))):
            if ch is not None: go(ch,w1,v1); continue
            true=p+np.array([w1[y==i].sum() for i in range(c)]); e=np.abs(true-post).max(); tot+=1; bad+=e>1e-6; worst=max(worst,e); shown+=k.sum(); q+=np.outer(v1,true/true.sum())
    go(m.root_,np.ones(len(X)),np.ones(len(Xt)))
    miss.append(abs(shown-len(X))); ll[0].append(log_loss(yt,m.predict_proba(Xt),labels=range(c))); ll[1].append(log_loss(yt,q,labels=range(c)))
print("CHECK models",len(miss),"leaves",tot,"wrong posterior",bad,"largest count error %.3f"%worst,"models whose leaf counts do not add up to n",sum(x>1e-6 for x in miss),"max gap %.2f"%max(miss))
print("LOGLOSS predict_proba %.4f with recomputed leaves %.4f"%tuple(map(np.mean,ll)))
X=np.array([[0.,0],[0,1],[1,2],[1,3],[1,4]]); m=M(prior=(1,1),pruning_factor=2).fit(X,[1,2,1,2,1]); print("LABEL",m.root_,m.predict([[0,0]]))
for seed in range(4):
    np.random.seed(seed); X=np.random.uniform(0,3,[90,2]); y=((X[:,0]>1)&(X[:,0]<2)).astype(int)
    m=M(prior=(1,1),n_iter=10,learning_rate_init=1e-1,n_gradient_descent_steps=200,initial_relative_stiffness=2).fit(X,y); r=m.root_
    if r is None: print("REPRO",seed,"pruned"); continue
    print("REPRO",seed,"leaf counts add up to %.4f for %d points; depth %d"%(sum(n.k_left_.sum() for n in r.collect_terminal_nodes(True))+sum(n.k_right.sum() for n in r.collect_terminal_nodes(False)),len(X),m.get_depth()))
print(m)
