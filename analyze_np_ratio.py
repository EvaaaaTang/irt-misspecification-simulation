"""n/p ratio vs separate n and p: R² comparison and log-slope test on the 3,840-row none/MAR factorial."""
import sys, numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
sys.path.insert(0,'.'); import simulation_design as sim
f=pd.read_csv('outputs/short_p_1rep/analysis_mar/case_summaries_none_mar.csv')
f['sd']=np.where(f.capability=='normal',1,sim.CAPABILITY_SD); f['rmse_sd']=f.theta_rmse/f.sd
f['ratio']=(f.n/f.p).round(4); f['log2r']=np.log2(f.n/f.p); f['np']=f.n.astype(str)+'x'+f.p.astype(str)
other="C(capability)+C(item_population)+C(ecv)+C(contamination)+C(missingness)"
models={'separate':"C(n)+C(p)",'ratio_cat':"C(ratio)",'ratio_log':"log2r",'cells':"C(np)"}
print('unique ratios',sorted(f.ratio.unique()))
rows=[]
for est,d in f.groupby('estimator'):
  for y in ['theta_rmse','rmse_sd','theta_spearman']:
    for k,m in models.items():
      fit=smf.ols(f"{y} ~ {m} + {other}",d).fit(); a=anova_lm(fit,typ=2); res=a.loc['Residual','sum_sq']
      terms=[t for t in a.index if t.startswith(('C(n)','C(p)','C(ratio)','log2r','C(np)'))]
      eta={t:a.loc[t,'sum_sq']/(a.loc[t,'sum_sq']+res) for t in terms}
      rows.append(dict(est=est,y=y,model=k,k=int(fit.df_model),r2=fit.rsquared,aic=fit.aic,**{('eta_'+t):v for t,v in eta.items()}, slope=fit.params.get('log2r',np.nan)))
R=pd.DataFrame(rows); pd.set_option('display.width',250); print(R.round(3).to_string())
# ratio level means (marginal) and within-ratio spread
for est,d in f.groupby('estimator'):
  print(est); print(d.pivot_table(index='p',columns='n',values='rmse_sd').round(3)); print(d.pivot_table(index='p',columns='n',values='theta_spearman').round(3))
  fit=smf.ols(f"rmse_sd ~ C(ratio) + {other}",d).fit(); print(fit.params.filter(like='ratio').round(3))
print('---- log-linear tests')
f['log2n']=np.log2(f.n); f['log2p']=np.log2(f.p)
for est,d in f.groupby('estimator'):
  for y in ['theta_rmse','theta_spearman']:
    m=smf.ols(f"{y} ~ log2n + log2p + {other}",d).fit(cov_type='HC3')
    t=m.t_test('log2n + log2p = 0')
    mp=smf.ols(f"{y} ~ C(p) + {other}",d).fit()
    print(est,y,'bn=%.4f bp=%.4f  sum=%.4f p=%.2g  R2 log-both=%.3f  R2 p-only=%.3f'%(m.params.log2n,m.params.log2p,m.params.log2n+m.params.log2p,float(t.pvalue),m.rsquared,mp.rsquared))
