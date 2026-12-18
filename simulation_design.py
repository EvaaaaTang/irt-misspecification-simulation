"""Expanded Stewart-anchored simulation; no response matrices saved.

The default notebook executes generator checks only. Production fitting requires
an explicit call. Source banks are global pooled populations: domain labels are
assigned proportionally, independently of parameter draws in both bank families.
"""
from dataclasses import dataclass,asdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import gaussian_kde,spearmanr

ROOT=Path(__file__).resolve().parent
MASTER_SEED=20261209
BANK_SEED=20261210
N_LEVELS=(10,20,40,80)
P_LEVELS=(100,250,500,1000)
SHORT_P_LEVELS=(20,50) # follow-up short-benchmark levels; draws stay prefixes of the max(P_LEVELS) streams
ECV_LEVELS=(1.,.9,.7,.5)
EXPOSURES=((0.,0.),(.1,.1),(.1,.3),(.3,.1),(.3,.3))
# Stylized missingness (Dec 11 meeting). All non-'none' mechanisms target the same
# expected 10% of cells. 'mar' and 'refusal' share a logit propensity that rises with
# standardized capability and difficulty standardized by the item bank's own spread
# (so both terms have SD 1); 'refusal' withholds only
# correct responses (a capable system solves a hard item but does not reveal it).
MISSINGNESS=('none','mcar','mar','refusal')
MISSING_RATE=.10
MISSING_SLOPE=1.
items=pd.read_csv(ROOT/'data/item_parameters_combined.csv')
theta_saved=pd.read_csv(ROOT/'data/theta_scores.csv').theta.to_numpy()
Z=np.vstack([np.log(items.slope_a),items.difficulty_b]) # row order: log(a), b
item_kde=gaussian_kde(Z,bw_method=.5*Z.shape[1]**(-1/6))
ITEM_MEAN=Z.mean(1)
ITEM_COV=np.cov(Z,bias=True)+item_kde.covariance
capability_kde=gaussian_kde(theta_saved,bw_method=.5*len(theta_saved)**(-1/5))
CAPABILITY_MEAN=float(theta_saved.mean())
CAPABILITY_KERNEL_SD=float(np.sqrt(capability_kde.covariance[0,0]))
CAPABILITY_SD=float(np.sqrt(theta_saved.var(ddof=0)+CAPABILITY_KERNEL_SD**2))
DOMAIN_NAMES=sorted(items.domain.unique())
DOMAIN_WEIGHTS=items.domain.value_counts().reindex(DOMAIN_NAMES).to_numpy()/len(items)

def rng(rep,stream,seed=MASTER_SEED):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,int(rep),int(stream)])))

def digest(array):return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def matrix_digest(data):
    # Missing cells coded 255; identical to digest(Y) when nothing is missing.
    return digest(np.where(data['missing'],255,data['Y_full']).astype(np.uint8))

def proportional_domains(pmax):
    counts=np.zeros(len(DOMAIN_NAMES),int);labels=[]
    for k in range(pmax):
        index=int(np.argmax((k+1)*DOMAIN_WEIGHTS-counts))
        labels.append(index);counts[index]+=1
    return np.asarray(labels)

@lru_cache(maxsize=2)
def bank(name):
    r=rng(0,300 if name=='kde' else 301,seed=BANK_SEED)
    if name=='kde':
        centers=Z[:,r.integers(0,Z.shape[1],max(P_LEVELS))].T
        z=centers+r.multivariate_normal(np.zeros(2),item_kde.covariance,max(P_LEVELS))
    elif name=='gaussian':z=r.multivariate_normal(ITEM_MEAN,ITEM_COV,max(P_LEVELS))
    else:raise ValueError(name)
    result={'a':np.exp(z[:,0]),'b':z[:,1],'domain':proportional_domains(max(P_LEVELS))}
    assert np.isfinite(result['a']).all() and (result['a']>0).all()
    for value in result.values():value.flags.writeable=False
    return result

@dataclass(frozen=True)
class Condition:
    n:int
    p:int
    capability_source:str
    item_population:str
    ecv:float
    selected_system_fraction:float=0.
    selected_item_fraction:float=0.
    missingness:str='none'
    def __post_init__(self):
        if self.n not in N_LEVELS or self.p not in P_LEVELS+SHORT_P_LEVELS:raise ValueError('Choose declared sample sizes')
        if self.capability_source not in ('normal','stewart_kde'):raise ValueError('Unknown capability population')
        if self.item_population not in ('kde','gaussian'):raise ValueError('Unknown item population')
        if self.ecv not in ECV_LEVELS:raise ValueError('Unknown ECV')
        if (self.selected_system_fraction,self.selected_item_fraction) not in EXPOSURES:raise ValueError('Unknown contamination setting')
        if self.missingness not in MISSINGNESS:raise ValueError('Unknown missingness mechanism')
    @property
    def name(self):
        return f'n{self.n}_p{self.p}_{self.capability_source}_{self.item_population}_ecv{round(100*self.ecv)}_exposure{round(100*self.selected_system_fraction)}x{round(100*self.selected_item_fraction)}'+('' if self.missingness=='none' else '_miss'+self.missingness)

def conditions(missingness=('none',)):
    return [Condition(n,p,t,b,e,r,q,m) for n,p,t,b,e,(r,q),m in product(N_LEVELS,P_LEVELS,('normal','stewart_kde'),('kde','gaussian'),ECV_LEVELS,EXPOSURES,missingness)]

@lru_cache(maxsize=None)
def missing_intercept(capability_source,item_population,mechanism):
    """Population-calibrated logit intercept giving MISSING_RATE expected missing cells.

    Calibrated once on the clean unidimensional generator (ECV 1, no exposure), so the
    same propensity surface is used in every n/p/ECV/exposure cell."""
    from scipy.optimize import brentq
    r=rng(0,900,seed=BANK_SEED);m=20000
    if capability_source=='normal':g=r.normal(size=m)
    else:g=(theta_saved[r.integers(0,len(theta_saved),m)]+r.normal(0,CAPABILITY_KERNEL_SD,m)-CAPABILITY_MEAN)/CAPABILITY_SD
    mu,s=(0.,1.) if capability_source=='normal' else (CAPABILITY_MEAN,CAPABILITY_SD)
    saved=bank(item_population);j=r.integers(0,max(P_LEVELS),m)
    A=s*saved['a'][j];B=(saved['b'][j]-mu)/s
    linear=MISSING_SLOPE*(g+difficulty_z(item_population,saved['b'][j]));correct=expit(A*(g-B)) if mechanism=='refusal' else np.ones(m)
    return float(brentq(lambda c:np.mean(correct*expit(c+linear))-MISSING_RATE,-30,30))

def difficulty_z(item_population,b):
    saved=bank(item_population)['b'];return (b-saved.mean())/saved.std()

def missing_mask(c,g,b,Y,replication):
    n,p=Y.shape
    if c.missingness=='none':return np.zeros((n,p),bool)
    uniforms=rng(replication,80).random((max(N_LEVELS),max(P_LEVELS)))[:n,:p]
    if c.missingness=='mcar':mask=uniforms<MISSING_RATE
    else:
        propensity=expit(missing_intercept(c.capability_source,c.item_population,c.missingness)+MISSING_SLOPE*(g[:,None]+difficulty_z(c.item_population,b)[None,:]))
        mask=uniforms<propensity
        if c.missingness=='refusal':mask&=Y==1
    # Estimators need every system and item observed at least once; restore the
    # first cell of any empty row/column and count the repairs.
    for i in np.flatnonzero(mask.all(1)):mask[i,0]=False
    for j in np.flatnonzero(mask.all(0)):mask[0,j]=False
    return mask

def generate(c,replication=0):
    n,p=c.n,c.p;r=rng(replication,10)
    if c.capability_source=='normal':theta=r.normal(size=max(N_LEVELS));mu,s=0.,1.
    else:
        theta=theta_saved[r.integers(0,len(theta_saved),max(N_LEVELS))]+r.normal(0,CAPABILITY_KERNEL_SD,max(N_LEVELS))
        mu,s=CAPABILITY_MEAN,CAPABILITY_SD
    theta=theta[:n];g=(theta-mu)/s
    saved=bank(c.item_population);a,b,domain=(saved[k][:p] for k in ['a','b','domain'])
    A=s*a;B=(b-mu)/s;v=np.pi**2/3
    loading=A/np.sqrt(A*A+v)
    lg=np.sqrt(c.ecv)*loading;ls=np.sqrt(1-c.ecv)*loading
    denominator=np.sqrt(1-lg*lg-ls*ls)
    Ag=np.sqrt(v)*lg/denominator;As=np.sqrt(v)*ls/denominator
    specific=rng(replication,20).normal(size=(max(N_LEVELS),len(DOMAIN_NAMES)))[:n]
    eta=Ag[None,:]*g[:,None]+As[None,:]*specific[:,domain]-(A*B)[None,:]
    P_clean=expit(eta)
    uniforms=rng(replication,50).random((max(N_LEVELS),max(P_LEVELS)))[:n,:p]
    Y_clean=(uniforms<P_clean).astype(np.uint8)
    # Fixed priorities pair cases; exact counts are computed within each n/p.
    sr=rng(replication,60).random(max(N_LEVELS))[:n]
    ir=rng(replication,70).random(max(P_LEVELS))[:p]
    sm=np.zeros(n,bool);im=np.zeros(p,bool)
    sm[np.argsort(sr)[:round(n*c.selected_system_fraction)]]=True
    im[np.argsort(ir)[:round(p*c.selected_item_fraction)]]=True
    exposure=sm[:,None]&im[None,:]
    P=np.where(exposure,1.,P_clean);Y=np.where(exposure,1,Y_clean).astype(np.uint8)
    # Missingness acts on the post-exposure outcome; Y_full keeps the unmasked responses.
    missing=missing_mask(c,g,b,Y,replication)
    Y_observed=np.where(missing,np.nan,Y.astype(float))
    return dict(theta=theta,a=a,b=b,domain=domain,mu=mu,scale=s,A=A,Ag=Ag,As=As,
                lambda_g=lg,lambda_s=ls,P_clean=P_clean,P=P,Y_clean=Y_clean,Y_full=Y,Y=Y_observed,
                missing=missing,exposure=exposure,system_mask=sm,item_mask=im,
                a_common=Ag/s,b_common=mu+(b-mu)/np.sqrt(c.ecv))

def generation_smoke(replications=(0,1,99)):
    count=0;hashes=hashlib.sha256();t=time.monotonic()
    for rep in replications:
        for c in conditions():
            d=generate(c,rep);count+=1
            assert d['Y'].shape==(c.n,c.p) and np.isin(d['Y_full'],[0,1]).all() and not d['missing'].any()
            assert np.isfinite(d['P']).all() and np.all((d['P']>=0)&(d['P']<=1))
            assert d['exposure'].sum()==round(c.n*c.selected_system_fraction)*round(c.p*c.selected_item_fraction)
            assert np.all(d['Y_full'][d['exposure']]==1)
            assert np.array_equal(d['Y_full'][~d['exposure']],d['Y_clean'][~d['exposure']])
            assert np.array_equal(d['P'][~d['exposure']],d['P_clean'][~d['exposure']])
            assert np.allclose(d['Ag']**2+d['As']**2,d['A']**2)
            e=np.sum(d['lambda_g']**2)/np.sum(d['lambda_g']**2+d['lambda_s']**2)
            assert np.isclose(e,c.ecv)
            if c.ecv==1:
                assert np.allclose(d['P_clean'],expit(d['a'][None,:]*(d['theta'][:,None]-d['b'][None,:])))
            hashes.update(matrix_digest(d).encode())
    # Nested samples, exposure fractions, and seed reproducibility are separate checks.
    for source,pop in product(('normal','stewart_kde'),('kde','gaussian')):
        small=generate(Condition(10,100,source,pop,.7),0)
        large=generate(Condition(80,1000,source,pop,.7),0)
        assert np.array_equal(small['theta'],large['theta'][:10])
        assert np.array_equal(small['Y'],large['Y'][:10,:100])
        contaminated=generate(Condition(80,1000,source,pop,.7,.3,.3),0)
        lesser=generate(Condition(80,1000,source,pop,.7,.1,.1),0)
        assert np.all(~lesser['exposure']|contaminated['exposure'])
        assert np.array_equal(contaminated['Y'],generate(Condition(80,1000,source,pop,.7,.3,.3),0)['Y'])
        assert not np.array_equal(contaminated['Y'],generate(Condition(80,1000,source,pop,.7,.3,.3),1)['Y'])
    return dict(conditions=1280,replication_ids=list(replications),datasets_checked=count,
                generator_assertions_passed=True,response_matrices_saved=0,
                aggregate_response_hash=hashes.hexdigest(),seconds=time.monotonic()-t)

def fit_aims(data,replication=0,starts=3,epochs=6000):
    from src.aims_estimator import fit_aims as historical_fit
    Y=data['Y'];n,p=Y.shape;observed=np.isfinite(Y)
    rate=(np.nansum(Y,1)+.5)/(observed.sum(1)+1);theta=np.log(rate/(1-rate));theta=(theta-theta.mean())/max(theta.std(),.25)
    rate=(np.nansum(Y,0)+.5)/(observed.sum(0)+1);b=np.clip(-np.log(rate/(1-rate)),-1.5,1.5)
    fits=[];logs=[]
    for start in range(starts):
        seed=int(rng(replication,500+start).integers(1,2**31-1));r=np.random.default_rng(seed)
        initial={'theta':theta.copy(),'b':b.copy(),'log_a':np.zeros(p)}
        if start:
            for key,sd in [('theta',.2),('b',.15),('log_a',.15)]:initial[key]+=r.normal(0,sd,len(initial[key]))
        try:
            f=historical_fit(Y,seed,epochs=epochs,initialization='reasonable',initial_locations=initial)
            fits.append((len(logs),f));logs.append(dict(start=start,seed=seed,ll=f['ll'],eligible=True,seconds=f['seconds'],criterion='finite VI export; numerical stability not certified'))
        except Exception as error:logs.append(dict(start=start,seed=seed,eligible=False,error=repr(error)))
    if not fits:raise RuntimeError('All AIMS restarts failed: '+str(logs))
    idx,best=max(fits,key=lambda pair:pair[1]['ll'])
    for j,f in fits:logs[j]['theta_rms_from_selected']=float(np.sqrt(np.mean((f['theta']-best['theta'])**2)))
    return dict(theta=best['theta'],a=best['a'],b=best['b'],logs=logs,selected_start=idx,
                numerical_status='finite_export_only',unresolved=any(not x['eligible'] for x in logs))

def fit_tbaem(data,replication=0,starts=3,max_iterations=1000):
    sys.path.insert(0,str(ROOT/'vendor'))
    from transposed_em import LaplaceIRT
    from transposed_em.data import theta_start
    Y=data['Y'];initial=theta_start(Y);fits=[];logs=[]
    for start in range(starts):
        seed=int(rng(replication,700+start).integers(1,2**31-1));jitter=0. if start==0 else (.2 if start==1 else .7)
        try:
            t=time.monotonic();m=LaplaceIRT(model='2pl',covariance='full',max_iterations=max_iterations)
            m.fit(Y,theta_init=initial+np.random.default_rng(seed).normal(0,jitter,len(initial)))
            frame=m.item_frame();s=np.exp(ITEM_MEAN[0]);shift=ITEM_MEAN[1]
            # Prespecified generating-population identification; no fitted-to-true theta regression.
            theta=m.theta_/s+shift;a=frame.a.to_numpy()*s;b=frame.b.to_numpy()/s+shift
            assert np.isfinite(theta).all() and np.isfinite(a).all() and np.isfinite(b).all() and np.all(a>0)
            eta=a[None,:]*(theta[:,None]-b[None,:]);ll=float(np.nansum(Y*eta-np.logaddexp(0,eta)))
            eligible=m.stopping_reason_=='fixed_point_criteria'
            f=dict(theta=theta,a=a,b=b,ll=ll);fits.append((len(logs),f))
            logs.append(dict(start=start,seed=seed,ll=ll,eligible=eligible,seconds=time.monotonic()-t,
                             stopping_reason=m.stopping_reason_,diagnostics=m.diagnostics_))
        except Exception as error:logs.append(dict(start=start,seed=seed,eligible=False,error=repr(error)))
    if not fits:raise RuntimeError('All TBAEM restarts failed: '+str(logs))
    pool=[(i,f) for i,f in fits if logs[i]['eligible']] or fits
    idx,best=max(pool,key=lambda pair:pair[1]['ll'])
    for j,f in fits:logs[j]['theta_rms_from_selected']=float(np.sqrt(np.mean((f['theta']-best['theta'])**2)))
    return dict(theta=best['theta'],a=best['a'],b=best['b'],logs=logs,selected_start=idx,
                numerical_status=logs[idx]['stopping_reason'],unresolved=not logs[idx]['eligible'])

def metrics(data,fit):
    out={}
    for label,truth,est in [('theta',data['theta'],fit['theta']),('a_baseline',data['a'],fit['a']),('b_baseline',data['b'],fit['b']),('a_common',data['a_common'],fit['a']),('b_common',data['b_common'],fit['b'])]:
        err=est-truth;out[label+'_bias']=float(err.mean());out[label+'_rmse']=float(np.sqrt(np.mean(err**2)))
    out['theta_pearson']=float(np.corrcoef(data['theta'],fit['theta'])[0,1])
    out['theta_spearman']=float(spearmanr(data['theta'],fit['theta']).statistic)
    eta=fit['a'][None,:]*(fit['theta'][:,None]-fit['b'][None,:]);phat=expit(eta)
    out['probability_rmse']=float(np.sqrt(np.mean((phat-data['P'])**2)))
    out['clean_probability_rmse']=float(np.sqrt(np.mean((phat-data['P_clean'])**2)))
    # In-sample fit uses observed cells only.
    out['brier_in_sample']=float(np.nanmean((phat-data['Y'])**2))
    out['logloss_in_sample']=float(np.nanmean(np.logaddexp(0,eta)-data['Y']*eta))
    for label,mask in [('theta_ge2',data['theta']>=2),('theta_ge3',data['theta']>=3),('theta_ge4',data['theta']>=4),('exposed_systems',data['system_mask']),('protected_systems',~data['system_mask'])]:
        error=(fit['theta']-data['theta'])[mask];out[label+'_n']=int(mask.sum())
        out[label+'_bias']=float(error.mean()) if len(error) else None
        out[label+'_rmse']=float(np.sqrt(np.mean(error**2))) if len(error) else None
    observed=~data['missing'];Y=np.where(observed,data['Y_full'],0)
    col=Y.sum(0);row=Y.sum(1);minority=np.minimum(col,observed.sum(0)-col)
    out.update(saturated_items=int(np.sum(minority==0)),items_minority_1_to_5=int(np.sum((minority>=1)&(minority<=5))),
               saturated_systems=int(np.sum((row==0)|(row==observed.sum(1)))),exposed_cells=int(data['exposure'].sum()),
               missing_rate=float(data['missing'].mean()),missing_rate_among_correct=float(data['missing'][data['Y_full']==1].mean()) if (data['Y_full']==1).any() else None)
    return out

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def safe(x):
        if isinstance(x,dict):return {str(k):safe(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [safe(v) for v in x]
        if isinstance(x,np.ndarray):return safe(x.tolist())
        if isinstance(x,np.generic):return safe(x.item())
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(safe(value),indent=2,allow_nan=False)+'\n');temp.replace(path)

def case(c,rep,estimator,out,starts=3,epochs=6000,max_iterations=1000):
    data=generate(c,rep);path=Path(out)/estimator/f'rep{rep:03d}_{c.name}';path.mkdir(parents=True,exist_ok=True)
    if (path/'summary.json').exists():
        old=json.loads((path/'summary.json').read_text());assert old['matrix_sha256']==matrix_digest(data);return old
    try:
        fit=fit_aims(data,rep,starts,epochs) if estimator=='aims' else fit_tbaem(data,rep,starts,max_iterations)
        np.savez_compressed(path/'selected_parameters.npz',theta_hat=fit['theta'],a_hat=fit['a'],b_hat=fit['b'])
        atomic_json(path/'restarts.json',fit['logs'])
        summary=dict(condition=asdict(c),replication=rep,estimator=estimator,matrix_sha256=matrix_digest(data),
                     selected_start=fit['selected_start'],numerical_status=fit['numerical_status'],unresolved=fit['unresolved'],**metrics(data,fit))
        atomic_json(path/'summary.json',summary);return summary
    except Exception as e:
        atomic_json(path/'failure.json',dict(condition=asdict(c),replication=rep,estimator=estimator,matrix_sha256=matrix_digest(data),error=repr(e)))
        raise

def run_study(out,replications=100,selected_conditions=None,estimators=('aims','tbaem'),starts=3,epochs=6000,max_iterations=1000):
    """Sequential/resumable. Explicit call required; never invoked at import."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    selected_conditions=conditions() if selected_conditions is None else list(selected_conditions)
    if replications<1 or starts<1:raise ValueError('Positive replications and restarts required')
    if not set(estimators)<=set(('aims','tbaem')):raise ValueError('Unknown estimator')
    import importlib.metadata as md,platform
    files=[ROOT/'simulation_design.py',ROOT/'src/aims_estimator.py',*sorted((ROOT/'data').glob('*.csv')),*sorted((ROOT/'vendor').rglob('*.py'))]
    packages={}
    for name in ['numpy','scipy','pandas','torch','pyro-ppl','py-irt','jax','jaxlib']:
        try:packages[name]=md.version(name)
        except md.PackageNotFoundError:packages[name]=None
    config=dict(master_seed=MASTER_SEED,bank_seed=BANK_SEED,replications=replications,
                conditions=[asdict(c) for c in selected_conditions],estimators=list(estimators),starts=starts,epochs=epochs,max_iterations=max_iterations,
                packages=packages,python=platform.python_version(),files={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    if (out/'manifest.json').exists():
        if json.loads((out/'manifest.json').read_text())!=config:raise ValueError('Configuration/code/environment changed; use a new output directory')
    else:atomic_json(out/'manifest.json',config)
    for name in ('kde','gaussian'):
        if not (out/f'fixed_bank_{name}.npz').exists():np.savez_compressed(out/f'fixed_bank_{name}.npz',**bank(name))
    rows=[];failed=0
    for rep in range(replications):
        for c in selected_conditions:
            for estimator in estimators:
                try:rows.append(case(c,rep,estimator,out,starts,epochs,max_iterations))
                except Exception:failed+=1
                atomic_json(out/'progress.json',dict(completed=len(rows),failed=failed,total=replications*len(selected_conditions)*len(estimators)))
    # Failures stay in the denominator and on disk; success summaries are not an all-case mean.
    atomic_json(out/'run_summary.json',dict(completed=len(rows),failed=failed,total=replications*len(selected_conditions)*len(estimators)))
    return rows
