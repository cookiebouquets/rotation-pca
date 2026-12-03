from __future__ import annotations

import argparse
import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
import itertools
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

try:
    from .controlled_rotation_robustness import config_grid, estimator, sustained_recovery, run_jobs, atomic_csv
except ImportError:
    from controlled_rotation_robustness import config_grid, estimator, sustained_recovery, run_jobs, atomic_csv


def sample_curve(dataset, state, n, rng, noise):
    state = np.broadcast_to(state, (n,))
    label = rng.integers(0, 2, n)
    if dataset == 'circles':
        t = rng.uniform(0, 2*np.pi, n)
        radius = np.where(label == 0, 0.65 + .55*state, 1.8 - .2*state)
        X = np.column_stack((radius*np.cos(t), radius*np.sin(t)))
    else:
        t = rng.uniform(0, np.pi, n)
        X = np.column_stack((np.where(label == 0, np.cos(t), 1-np.cos(t)),
                             np.where(label == 0, np.sin(t), .5-np.sin(t))))
        X[:, 0] -= .5
        X[:, 1] -= .25
        a = state*np.pi/3
        x, y = X.T.copy()
        X = np.column_stack((np.cos(a)*x-np.sin(a)*y, np.sin(a)*x+np.cos(a)*y))
    return X + noise*rng.normal(size=X.shape)


def features(X, dictionary, bandwidth):
    dist2 = ((X[:, None, :] - dictionary[None, :, :])**2).sum(axis=2)
    return np.exp(-dist2/(2*bandwidth**2))


def setup(args, dataset):
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 991]))
    dictionary = rng.uniform(-2.6, 2.6, size=(args.M, 2))
    states = np.linspace(0, 1, args.reference_knots)
    bases, means, gaps = [], [], []
    for s in states:
        X = sample_curve(dataset, s, args.reference_samples, rng, args.noise)
        H = features(X, dictionary, args.bandwidth)
        mu = H.mean(axis=0)
        H -= mu
        vals, Q = np.linalg.eigh(H.T@H/len(H))
        bases.append(Q[:, -args.d:][:, ::-1])
        means.append(mu)
        gaps.append(vals[-args.d]-vals[-args.d-1])
    # Fixed calibration mean, available before streaming; no future regime centering.
    return dictionary, np.asarray(means)[0], np.asarray(bases), np.asarray(gaps)


def stream(args, dataset, shift, mode, prob, scale, seed, calibration):
    dictionary, center, bases, _ = calibration
    rng, events, directions = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    states = np.zeros(args.n_pre+args.n_post)
    states[args.n_pre:] = 1 if shift == 'abrupt' else np.linspace(0, 1, args.n_post)
    X = sample_curve(dataset, states, len(states), rng, args.noise)
    mask = events.random(len(X)) < prob
    if mode == 'fixed':
        v = directions.normal(size=2)
        v /= np.linalg.norm(v)
        V = directions.choice([-1., 1.], size=len(X))[:, None]*v
    else:
        V = directions.normal(size=X.shape)
        V /= np.maximum(np.linalg.norm(V, axis=1)[:, None], 1e-15)
    X[mask] += scale*V[mask]
    H = features(X, dictionary, args.bandwidth)
    # Shared causal centering, updated after each observation.
    mu = center.copy()
    for t in range(len(H)):
        h = H[t].copy()
        H[t] -= mu
        mu += args.center_rate*(h-mu)
    indices = np.rint(states*(len(bases)-1)).astype(int)
    return H, bases[indices], float(mask.mean())


def grid(args):
    return config_grid(SimpleNamespace(psitypes=[0,1,2], rotation_etas=args.etas,
        rotation_factors=args.rotations, rb_betas=args.rb_betas, rb_ksis=args.rb_ksis,
        oja_rates=args.oja_rates, grouse_rates=args.grouse_rates, grasta_scales=args.grasta_scales, grasta_iters=args.grasta_iters, past_betas=args.past_betas, past_deltas=[1.],
        robust_xis=[1.96,3.], robust_lambda_mu=[.95], robust_lambda_sigma=[.95],
        robust_windows=[9], methods=args.methods))


def evaluate(args, data, config, seed, shift):
    H, truth, fraction = data
    it = estimator(H,args.M,args.d,config,seed)
    errors = np.ones(args.n_post)
    elapsed = 0.
    failed = False
    try:
        for t in range(len(H)):
            start = time.perf_counter()
            Q = next(it)
            elapsed += time.perf_counter()-start
            if not np.isfinite(Q).all():
                raise FloatingPointError('nonfinite basis')
            if t >= args.n_pre:
                Q, R = np.linalg.qr(Q, mode='reduced')
                if np.min(np.abs(np.diag(R))) < 1e-12:
                    raise FloatingPointError('rank deficient basis')
                errors[t-args.n_pre] = np.sqrt(np.clip(1-np.sum((truth[t].T@Q)**2)/args.d,0,1))
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError, StopIteration):
        failed = True
    finally:
        it.close()
    recovery = sustained_recovery(errors,args.threshold,args.persistence) if shift == 'abrupt' and not failed else np.nan
    return dict(mean_post_error=errors.mean(), q95_tracking_error=np.quantile(errors,.95),
        steady_state_error=errors[-max(1,len(errors)//4):].mean() if shift=='abrupt' else np.nan,
        restricted_recovery=(recovery if np.isfinite(recovery) else len(errors)+1) if shift=='abrupt' else np.nan,
        converged=float(np.isfinite(recovery)) if shift=='abrupt' else np.nan,
        failed=failed, iterator_us_per_sample=elapsed*1e6/len(H) if not failed else np.nan,
        contamination_fraction=fraction)


_stream_cache = (None, None)


def _nonlinear_job(job):
    global _stream_cache
    args,dataset,shift,mode,prob,scale,calibration,i,seed,c = job
    key=(dataset,shift,mode,prob,scale,seed)
    if _stream_cache[0] != key:
        _stream_cache=(key,stream(args,dataset,shift,mode,prob,scale,seed,calibration))
    data=_stream_cache[1]
    return dict(trial=i,seed=seed,**c,**evaluate(args,data,c,seed,shift))


def phase(args, folder, dataset, shift, mode, prob, scale, calibration, configs, name, count):
    global _stream_cache
    _stream_cache=(None,None)
    rows=[]
    start=last=time.monotonic()
    jobs=[]
    for i in range(count):
        seed=args.seed+i+(1_000_000_000 if name=='test' else 0)
        for c in configs:
            jobs.append((args,dataset,shift,mode,prob,scale,calibration,i,seed,c))
    total=len(jobs)
    for row in run_jobs(_nonlinear_job,jobs,args.workers):
        rows.append(row)
        done=len(rows)
        now=time.monotonic()
        if done==total or done%args.log_every==0 or now-last>=30:
            df=pd.DataFrame(rows).sort_values(['trial','config_id'])
            atomic_csv(df,folder/f'{name}_trials.csv')
            elapsed=now-start
            logging.info('%s %s: %d/%d runs | %.1fs elapsed | %.1fs ETA',folder.name,name,done,total,elapsed,elapsed*(total-done)/done)
            last=now
    return pd.DataFrame(rows).sort_values(['trial','config_id']).reset_index(drop=True)


def select(dev, shift):
    cols = ['mean_post_error'] if shift=='gradual' else ['steady_state_error','restricted_recovery']
    scores = dev.groupby(['method','config_id'],as_index=False)[cols+['failed']].mean()
    ids = set()
    for _, g in scores.groupby('method'):
        g = g[g.failed==g.failed.min()]
        x = g[cols].to_numpy()
        for i, v in enumerate(x):
            if not np.any(np.all(x<=v,axis=1)&np.any(x<v,axis=1)):
                ids.add(g.iloc[i].config_id)
    return ids,scores.assign(selected=scores.config_id.isin(ids))


def bootstrap(df,args,shift):
    metrics=['mean_post_error','q95_tracking_error']
    if shift=='abrupt':
        metrics+=['steady_state_error','restricted_recovery','converged']
    rng=np.random.default_rng(args.seed)
    rows=[]
    groups=list(df.groupby(['method','config_id']))
    for ((ma,ca),a),((mb,cb),b) in itertools.combinations(groups,2):
        if ma==mb: continue
        a,b=a.set_index('seed').sort_index(),b.set_index('seed').sort_index()
        if not a.index.equals(b.index): raise ValueError('Unpaired trials')
        diff=a[metrics].to_numpy()-b[metrics].to_numpy()
        idx=rng.integers(len(diff),size=(args.bootstrap,len(diff)))
        lo,hi=np.quantile(diff[idx].mean(axis=1),[.025,.975],axis=0)
        for j,m in enumerate(metrics):
            rows.append(dict(method_a=ma,config_a=ca,method_b=mb,config_b=cb,metric=m,mean_difference=diff[:,j].mean(),ci_low=lo[j],ci_high=hi[j],n_pairs=len(diff)))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',choices=['circles','moons'],default=['circles','moons'])
    p.add_argument('--shifts',nargs='+',choices=['abrupt','gradual'],default=['abrupt','gradual'])
    p.add_argument('--methods',nargs='+',default=['Oja (QR)','GROUSE','GRASTA','PAST','Residual-gated PAST','RBST (psi=0)','RBST (psi=1)','RBST (psi=2)'])
    for name,value in [('M',32),('d',5),('n-pre',1000),('n-post',1500),('dev-trials',3),('test-trials',10),('seed',42),('persistence',20),('bootstrap',1000),('reference-knots',21),('reference-samples',20000)]:
        p.add_argument('--'+name,type=int,default=value)
    for name,value in [('noise',.05),('center-rate',.01),('bandwidth',.6),('threshold',.1),('outlier-prob',.1)]:
        p.add_argument('--'+name,type=float,default=value)
    for name,value in [('outlier-scales',[1.,3.]),('etas',[.2,.8,2.]),('rotations',[.002,.01]),('rb-betas',[.1,1.,10.]),('rb-ksis',[.1,1.]),('oja-rates',[.01,.05,.2]),('past-betas',[.95,.99,.995]),('grouse-rates',[.001,.003,.01,.03,.1])]:
        p.add_argument('--'+name,nargs='+',type=float,default=value)
    p.add_argument('--grasta-scales',nargs='+',type=float,default=[.03,.1,.3])
    p.add_argument('--grasta-iters',nargs='+',type=int,default=[30])
    p.add_argument('--output',type=Path,default=Path('results/rbst_nonlinear'))
    p.add_argument('--quick',action='store_true')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--log-every',type=int,default=10)
    args=p.parse_args()
    if min(args.workers,args.log_every)<1:
        p.error("workers and log-every must be positive")
    if args.quick:
        args.M,args.d=12,2
        args.n_pre,args.n_post=40,50
        args.dev_trials,args.test_trials=1,2
        args.reference_knots,args.reference_samples=5,500
        args.etas,args.rotations,args.rb_betas,args.rb_ksis=[.8],[.002],[1.],[.1]
        args.oja_rates,args.past_betas,args.outlier_scales=[.05],[.99],[1.]
        args.grouse_rates=[.01]
        args.grasta_scales=[.1]
        args.grasta_iters=[30]
        args.bootstrap=100
    if not (0<args.d<args.M and args.reference_knots>=2 and args.reference_samples>args.M and args.n_pre>0 and args.n_post>=args.persistence>0 and args.dev_trials>0 and args.test_trials>=2 and args.bootstrap>0 and args.bandwidth>0 and 0<args.center_rate<=1 and 0<=args.outlier_prob<=1 and args.noise>=0 and all(a>0 for a in args.outlier_scales)):
        p.error('Invalid dimensions, reference size, trial counts, or noise settings')
    if any(not np.isfinite(r) or r<=0 for r in args.grouse_rates):
        p.error('GROUSE learning rates must be finite and positive')
    if any(not np.isfinite(x) or x<=0 for x in args.grasta_scales) or min(args.grasta_iters)<1:
        p.error("Invalid GRASTA grid")
    configs=grid(args)
    if not configs or set(args.methods)!=set(c['method'] for c in configs): p.error('Invalid methods or empty grid')
    args.output.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(args.output/'run.log',mode='w')])
    (args.output/'settings.json').write_text(json.dumps(vars(args),default=str,indent=2))
    logging.info('Workers: %d; timings under parallel execution include contention',args.workers)
    summaries=[]
    for dataset in args.datasets:
        calibration=setup(args,dataset)
        np.savez(args.output/f'{dataset}_reference.npz',dictionary=calibration[0],center=calibration[1],bases=calibration[2],eigengaps=calibration[3])
        logging.info('%s reference endpoint distance %.4f; min eigengap %.6g',dataset,np.sqrt(np.clip(1-np.sum((calibration[2][0].T@calibration[2][-1])**2)/args.d,0,1)),min(calibration[3]))
        conditions=[('none',0.,0.)]+[(m,args.outlier_prob,a) for m,a in itertools.product(['isotropic','fixed'],args.outlier_scales) if args.outlier_prob > 0]
        for shift,(mode,prob,scale) in itertools.product(args.shifts,conditions):
            folder=args.output/f'{dataset}_{shift}_{mode}_p{prob:g}_a{scale:g}'
            folder.mkdir(exist_ok=True)
            dev=phase(args,folder,dataset,shift,mode,prob,scale,calibration,configs,'development',args.dev_trials)
            ids,scores=select(dev,shift)
            scores.to_csv(folder/'selection.csv',index=False)
            test=phase(args,folder,dataset,shift,mode,prob,scale,calibration,[c for c in configs if c['config_id'] in ids],'test',args.test_trials)
            metrics=['mean_post_error','q95_tracking_error','steady_state_error','restricted_recovery','converged','failed','iterator_us_per_sample']
            summary=test.groupby(['method','config_id'],as_index=False)[metrics].mean()
            summary.to_csv(folder/'summary.csv',index=False)
            bootstrap(test,args,shift).to_csv(folder/'paired_bootstrap.csv',index=False)
            summaries.append(summary.assign(dataset=dataset,shift=shift,mode=mode,prob=prob,scale=scale))
            pd.concat(summaries,ignore_index=True).to_csv(args.output/'summary.csv',index=False)
            print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
