"""Group 9 research benchmark. Run in a fresh process for each experiment."""
import argparse
import hashlib
import io
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CSV_NAME = 'risk_factors_cervical_cancer.csv'
UCI_ZIP_URL = 'https://archive.ics.uci.edu/static/public/383/cervical+cancer+risk+factors.zip'
ARCHIVE_RAW_SHA256 = '8df193ad5c9ff4288fb4c401eef70dcd2cbda404ce7f82ac74c68cfc960ab063'

NUMERIC=['Age','Number of sexual partners','First sexual intercourse','Num of pregnancies',
         'Smokes (years)','Smokes (packs/year)','Hormonal Contraceptives (years)','IUD (years)',
         'STDs (number)','STDs: Number of diagnosis','Years sexually active']
BINARY_A=['Smokes','Hormonal Contraceptives','IUD','STDs','STDs:condylomatosis',
          'STDs:vulvo-perineal condylomatosis','STDs:syphilis','STDs:HIV',
          'STD questionnaire missing']
XCOLS=NUMERIC+BINARY_A
EXTRA=['smk_miss','horm_miss','iud_miss']
def clean_from_raw(raw_df):
    df=raw_df.drop_duplicates(keep='first').reset_index(drop=True).copy()
    df.loc[df['First sexual intercourse']>df['Age'],'First sexual intercourse']=np.nan
    df['Years sexually active']=df['Age']-df['First sexual intercourse']
    df['STD questionnaire missing']=df['STDs'].isna().astype(int)
    return df

class GaussianQuantileMembership(BaseEstimator, TransformerMixin):
    """3 fixed Gaussian functions per scaled continuous variable; preserve binary inputs.

    Quantiles and widths are fitted on training rows only. With zero-inflation, duplicate
    center functions are possible by design. Does not learn memberships or search rules.
    """
    def __init__(self, n_numeric=11, min_sigma=0.5):
        self.n_numeric = n_numeric
        self.min_sigma = min_sigma
    def fit(self, X, y=None):
        x = np.asarray(X, dtype=float)
        self.centers_ = np.nanpercentile(x[:, :self.n_numeric], [20,50,80], axis=0).T
        span = self.centers_[:, 2] - self.centers_[:, 0]
        self.sigmas_ = np.maximum(span / 2, self.min_sigma)
        return self
    def transform(self, X):
        x = np.asarray(X, dtype=float)
        z = (x[:, :self.n_numeric, None] - self.centers_[None, :, :]) / self.sigmas_[None, :, None]
        mu = np.exp(-0.5 * z*z).reshape(len(x), 3 * self.n_numeric)
        return np.concatenate([mu, x[:,self.n_numeric:]], axis=1)

def rfprep(t,v,flags):
    raw=np.c_[X,FLAGS] if flags else X
    a,b=raw[t].copy(),raw[v].copy()
    cls=IterativeImputer
    imp=cls(estimator=RandomForestRegressor(n_estimators=20,min_samples_leaf=3,n_jobs=1,random_state=0),
        max_iter=3,random_state=0,initial_strategy='median',keep_empty_features=True,skip_complete=True)
    aa=imp.fit_transform(a)

    bb=imp.transform(b)
    aa[:,11:]=np.clip(aa[:,11:],0,1);bb[:,11:]=np.clip(bb[:,11:],0,1)
    sc=StandardScaler().fit(aa[:,:11])
    aa[:,:11]=sc.transform(aa[:,:11]);bb[:,:11]=sc.transform(bb[:,:11])
    fm=GaussianQuantileMembership().fit(aa)
    u,vv=fm.transform(aa),fm.transform(bb)

    return u,vv,fm

def medianprep(t,v):
    a,b=X[t],X[v]
    ni=SimpleImputer(strategy='median',keep_empty_features=True).fit(a[:,:11])
    bi=SimpleImputer(strategy='most_frequent',keep_empty_features=True).fit(a[:,11:])
    aa,bb=np.c_[ni.transform(a[:,:11]),bi.transform(a[:,11:])],np.c_[ni.transform(b[:,:11]),bi.transform(b[:,11:])]
    sc=StandardScaler().fit(aa[:,:11]);aa[:,:11]=sc.transform(aa[:,:11]);bb[:,:11]=sc.transform(bb[:,:11])
    fm=GaussianQuantileMembership().fit(aa);return fm.transform(aa),fm.transform(bb),fm

def ridge(a,b,y):
    return LogisticRegression(C=1,solver='liblinear',max_iter=1000,class_weight=None).fit(a,y).predict_proba(b)[:,1]

def unique_cols(fm,dim):
    keep=[];mult=[]
    for j in range(11):
        for k in range(3):
            if k==0 or fm.centers_[j,k]!=fm.centers_[j,k-1]:
                keep.append(j*3+k);mult.append(1)
            else: mult[-1]+=1
    keep.extend(range(33,dim));mult.extend([1]*(dim-33))
    return np.array(keep),np.array(mult)

def standard(a,b):
    mean=a.mean(0); sd=a.std(0); sd[sd<1e-12]=1
    return (a-mean)/sd,(b-mean)/sd

def posterior(a,b,y,seed,prior=None):
    # same standardization, priors, objective and antithetic draws as Phase 5
    a,b=standard(a,b)
    A=np.c_[np.ones(len(a)),a];B=np.c_[np.ones(len(b)),b]
    if prior is None:prior=np.full(a.shape[1],.35)
    prec=np.r_[1/2.5**2,1/np.asarray(prior)**2]
    def obj(w):
        z=A@w
        return np.sum(np.logaddexp(0,z)-y*z)+.5*np.sum(prec*w*w),A.T@(expit(z)-y)+prec*w
    fit=minimize(obj,np.zeros(A.shape[1]),jac=True,method='L-BFGS-B',options={'gtol':1e-7,'ftol':1e-13,'maxiter':2000})
    assert max(abs(fit.jac))<1e-3
    p=expit(A@fit.x);H=A.T@((p*(1-p))[:,None]*A)+np.diag(prec)
    L=np.linalg.cholesky(np.linalg.inv(H));rng=np.random.default_rng(seed)
    z=rng.standard_normal((1024,A.shape[1]))
    draws=expit(B@(fit.x+np.r_[z,-z]@L.T).T)
    lo,hi=np.quantile(draws,[.05,.95],axis=1)
    return dict(map=expit(B@fit.x),mean=draws.mean(1),sd=draws.std(1),lo=lo,hi=hi)

def calibrator(p,y,slope):
    z=logit(np.clip(p,1e-10,1-1e-10))
    if not slope:
        from scipy.optimize import brentq
        c=brentq(lambda c:expit(z+c).mean()-y.mean(),-30,30)
        return c,1.
    # regularized slope toward 1; avoid negative slopes; prespecified weak penalty
    def obj(w):
        eta=w[0]+w[1]*z
        e=expit(eta)-y
        return np.sum(np.logaddexp(0,eta)-y*eta)+.5*(w[1]-1)**2,np.array([e.sum(),e@z+w[1]-1])
    fit=minimize(obj,[0.,1.],jac=True,method='L-BFGS-B',bounds=[(None,None),(0.,None)])
    assert fit.success or max(abs(fit.jac))<1e-3
    return tuple(fit.x)


RED=[i for i in range(20) if i not in [5,9,10,15,16,17,18]]

def hgb(t,v,prop=False,reference_n=None):
    nleaf=30 if not prop else max(2,int(np.ceil(30*len(t)/reference_n)))
    model=HistGradientBoostingClassifier(max_iter=60,max_depth=2,min_samples_leaf=nleaf,l2_regularization=5,learning_rate=.05,early_stopping=False,random_state=42)
    return model.fit(X[t][:,RED],Y[t]).predict_proba(X[v][:,RED])[:,1]


def corr(a):
 z=a-a.mean(0);s=np.sqrt((z*z).sum(0));z=np.divide(z,s,out=np.zeros_like(z),where=s>1e-12);R=z.T@z;np.fill_diagonal(R,1);return R

def features(a,b,y):
 pos,neg=a[y==1],a[y==0];rp,rn=corr(pos),corr(neg);d=a.shape[1];I=np.eye(d);ip=np.linalg.inv(.5*rp+.5*I);ineg=np.linalg.inv(.5*rn+.5*I)
 w=np.abs(rp-rn).sum(1)/(d-1);w=.5+w/(w.max()+1e-12);w/=w.mean();dp,dn=b-pos.mean(0),b-neg.mean(0)
 def dist(z,Q):return np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',z,Q,z)/d,0))
 return {'RMS':np.c_[dist(dp,I),dist(dn,I)],'Pearson_common':np.c_[dist(dp,ip),dist(dn,ip)],'Pearson_class':np.c_[dist(dp,ip),dist(dn,ineg)],'Pearson_difference':np.c_[dist(dp,np.diag(w)),dist(dn,np.diag(w))]}

def fit(a,b,y):
 sc=StandardScaler().fit(a);return LogisticRegression(C=1,solver='lbfgs',max_iter=1000).fit(sc.transform(a),y).predict_proba(sc.transform(b))[:,1]

def fit_fuzzy_track(r,f,t,v,extended=False):
    # Phase 5/6 exact component definitions above; identical archived seeds.
    y=Y[t]; seed=100*r+f
    a,b,_=medianprep(t,v)
    P={'FrozenFuzzy_original':ridge(a,b,y)}
    a,b,fa=rfprep(t,v,False)

    c,d,fb=rfprep(t,v,True)
    P['A_RF42']=ridge(a,b,y)
    P['B_RF45']=ridge(c,d,y)

    P['HGB']=hgb(t,v)
    if not extended:
        return P
    ix,m=unique_cols(fb,c.shape[1]); A,B=c[:,ix],d[:,ix]
    P['B_dedup_ridge']=ridge(A,B,y)

    post=posterior(A,B,y,seed)

    P['C3_MAP']=post['map']
    P['C4_Laplace']=post['mean']

    # Strict inner cross-fitting of the same deduplicated RF-Laplace pipeline.
    inner_oof=np.empty(len(t))
    inner=StratifiedKFold(3,shuffle=True,random_state=62000+seed)
    for j,(it,iv) in enumerate(inner.split(t,y)):
        u,q,ff=rfprep(t[it],t[iv],True)
        k,_=unique_cols(ff,u.shape[1])
        inner_oof[iv]=posterior(u[:,k],q[:,k],y[it],seed*10+j)['mean']
    for slope,name in [(False,'C5_intercept'),(True,'C6_intercept_slope')]:
        intercept,beta=calibrator(inner_oof,y,slope)
        P[name]=expit(intercept+beta*logit(np.clip(post['mean'],1e-10,1-1e-10)))


    # Generate training distances out of fold to avoid self-comparisons.
    outer = features(c,d,y)
    keys = ('RMS', 'Pearson_class')
    stacked = {k: np.zeros((len(t), 2)) for k in keys}
    split = StratifiedKFold(3, shuffle=True, random_state=180231+((r-1)*5+f-1)*9871)
    for it, iv in split.split(t,y):
        left,right,_ = rfprep(t[it],t[iv],True)
        dist = features(left,right,y[it])
        for k in keys:
            stacked[k][iv] = dist[k]
    for k in keys:
        P[k] = fit(stacked[k], outer[k], y)
    sc = StandardScaler().fit(stacked['Pearson_class'])
    P['RF45_Pearson'] = ridge(np.c_[c,sc.transform(stacked['Pearson_class'])],
                              np.c_[d,sc.transform(outer['Pearson_class'])], y)
    return P

def read_input(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            data = archive.read(next(n for n in archive.namelist() if Path(n).name == CSV_NAME))
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_RAW_SHA256:
        warnings.warn("Input differs from the original UCI file. Check version and row order.")
    return clean_from_raw(pd.read_csv(io.BytesIO(data), na_values="?"))


def evaluate(frame, repeats=1, extended=False, restricted=False):
    """Return repeat-averaged metrics. The original fold functions share X, Y and FLAGS."""
    global X, Y, FLAGS
    if len(frame) != 835 or frame.Biopsy.sum() != 54 or not frame.Biopsy.isin([0,1]).all():
        raise ValueError("Expected 835 unique questionnaires with 54 positive biopsy labels.")
    if restricted:
        frame = frame.dropna(subset=['Hormonal Contraceptives'])
    X = frame[XCOLS].to_numpy(float)
    Y = frame.Biopsy.to_numpy(int)
    FLAGS = np.isnan(X[:, [11,12,13]]).astype(float)
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42)
    rows = []
    with threadpool_limits(limits=1):
        for j,(train,test) in enumerate(folds.split(X,Y)):
            r, f = j//5+1, j%5+1
            if f == 1:
                predictions = {}
            for name, scores in fit_fuzzy_track(r,f,train,test,extended).items():
                predictions.setdefault(name, np.full(len(Y), np.nan))[test] = scores
            if f == 5:
                for name, scores in predictions.items():
                    rows.append(dict(model=name, auc=roc_auc_score(Y,scores),
                                     ap=average_precision_score(Y,scores),
                                     brier=brier_score_loss(Y,scores)))
                print(f"Completed repeat {r}/{repeats}", flush=True)
    return pd.DataFrame(rows).groupby("model",sort=False).mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path,help="Local UCI dataset 383 ZIP or original CSV")
    parser.add_argument("--repeats",type=int,default=1)
    parser.add_argument("--extended",action="store_true",help="Also run calibration and similarity models")
    parser.add_argument("--restricted",action="store_true",help="Retrain with documented contraception histories")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    print(evaluate(read_input(args.data),args.repeats,args.extended,args.restricted).round(6))
