"""Optional historical AIMS estimator adapter for the teaching notebook.

Adapted from the local audited simulation fit_aims implementation.
Uses the installed py-irt library; no library source is vendored.
The statistical priors here reproduce the historical AIMS procedure.
See README.md for the distinction from the fast known-item scoring lesson.
"""
import contextlib
import io
import random
import time

import numpy as np

def fit_aims(y, seed, epochs=2000, lr=.01, prior='aims', initialization='aims', initial_locations=None):
    """Use the installed trainer, in-memory Dataset, explicit RNG seeding, last epoch."""
    if prior not in ['aims','broader'] or initialization not in ['aims','reasonable']:
        raise ValueError('Unknown prior or initialization setting')
    import torch, pyro
    from ordered_set import OrderedSet
    from py_irt.config import IrtConfig
    from py_irt.dataset import Dataset
    import py_irt.training as training
    from py_irt.models.two_param_logistic import TwoParamLog
    torch.set_num_threads(1)
    random.seed(seed);np.random.seed(seed);pyro.set_rng_seed(seed)
    torch.use_deterministic_algorithms(True)
    n,p=y.shape
    # NaN cells are unobserved and omitted from the likelihood.
    y=np.asarray(y,dtype=float);subjects,item_index=np.nonzero(np.isfinite(y))
    dataset=Dataset(item_ids=OrderedSet(map(str,range(p))),subject_ids=OrderedSet(map(str,range(n))),
        item_id_to_ix={str(j):j for j in range(p)},ix_to_item_id={j:str(j) for j in range(p)},
        subject_id_to_ix={str(i):i for i in range(n)},ix_to_subject_id={i:str(i) for i in range(n)},
        observation_subjects=subjects.tolist(),
        observation_items=item_index.tolist(),observations=y[subjects,item_index].tolist(),
        training_example=[True]*len(subjects))
    class BroaderPrior2PL(TwoParamLog):
        def model_vague(self,subjects,items,obs):
            import pyro.distributions as dist
            with pyro.plate('thetas',self.num_subjects):
                theta=pyro.sample('theta',dist.Normal(torch.tensor(0.),torch.tensor(1.)))
            with pyro.plate('bs',self.num_items):
                b=pyro.sample('b',dist.Normal(torch.tensor(0.),torch.tensor(1.)))
                a=pyro.sample('a',dist.LogNormal(torch.tensor(0.),torch.tensor(.5)))
            with pyro.plate('observe_data',obs.size(0)):
                pyro.sample('obs',dist.Bernoulli(logits=a[items]*(theta[subjects]-b[items])),obs=obs)
    base_model=TwoParamLog if prior=='aims' else BroaderPrior2PL
    class Initialized2PL(base_model):
        def guide_vague(self,subjects,items,obs):
            result=super().guide_vague(subjects,items,obs)
            if not getattr(self,'_initialized_scales',False):
                with torch.no_grad():
                    pyro.param('scale_diff').unconstrained().fill_(np.log(.1 if prior=='aims' else .5))
                    pyro.param('scale_slope').unconstrained().fill_(np.log(.05))
                    pyro.param('scale_ability').unconstrained().fill_(np.log(.3))
                    if initial_locations is not None:
                        for parameter,key in [('loc_ability','theta'),('loc_diff','b'),('loc_slope','log_a')]:
                            value=np.asarray(initial_locations[key])
                            if value.shape!=tuple(pyro.param(parameter).shape):
                                raise ValueError('Wrong initialization shape for '+parameter)
                            pyro.param(parameter).copy_(torch.as_tensor(value,dtype=pyro.param(parameter).dtype))
                self._initialized_scales=True
            return result
    losses=[];records=[];original_svi=training.SVI
    class RecordingSVI(original_svi):
        def step(self,*args,**kwargs):
            value=super().step(*args,**kwargs);losses.append(float(value))
            if not np.isfinite(value):raise FloatingPointError('Nonfinite variational loss')
            if len(losses)%100==0:
                model=self.model.__self__
                pars=model.export()
                th=np.array(pars['ability']);a=np.array(pars['disc']);b=np.array(pars['diff'])
                eta=a[None,:]*(th[:,None]-b[None,:])
                ll=float(np.nansum(y*eta-np.logaddexp(0,eta)))
                records.append(dict(epoch=len(losses),mean_last_100_loss=float(np.mean(losses[-100:])),log_likelihood=ll))
            return value
    training.SVI=RecordingSVI
    t=time.monotonic()
    try:
        model_type=('2pl' if prior=='aims' else BroaderPrior2PL) if initialization=='aims' else Initialized2PL
        config=IrtConfig(model_type=model_type,
                         epochs=epochs,lr=lr,lr_decay=.9999,priors='vague',seed=seed)
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            trainer=training.IrtModelTrainer(data_path=None,dataset=dataset,config=config,verbose=False)
            trainer.train()
        fit=trainer.last_params
        theta=np.array(fit['ability']);a=np.array(fit['disc']);b=np.array(fit['diff'])
        assert all(np.isfinite(x).all() for x in [theta,a,b]) and np.all(a>0)
        eta=a[None,:]*(theta[:,None]-b[None,:]);ll=float(np.nansum(y*eta-np.logaddexp(0,eta)))
        sd_theta=pyro.param('scale_ability').detach().cpu().numpy().copy()
        sd_b=pyro.param('scale_diff').detach().cpu().numpy().copy()
        sd_log_a=pyro.param('scale_slope').detach().cpu().numpy().copy()
        return dict(theta=theta,a=a,b=b,sd_theta=sd_theta,sd_b=sd_b,sd_log_a=sd_log_a,
                    ll=ll,seconds=time.monotonic()-t,
                    final_loss=losses[-1],loss_tail_mean=float(np.mean(losses[-100:])),trace=records)
    finally:
        training.SVI=original_svi
