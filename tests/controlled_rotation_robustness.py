from __future__ import annotations
import argparse
import os
import time
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from functools import lru_cache
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from LokerePraxis import dorkPCA, grassmann_distance
try:
    from .grasta import iterate_grasta
except ImportError:
    try:
        from grasta import iterate_grasta
    except ImportError:
        iterate_grasta = None


def make_bases(D, d, angle, rng):
    if D < 2*d:
        raise ValueError('Require D >= 2*d for equal principal angles')
    Q, _ = np.linalg.qr(rng.normal(size=(D, 2*d)))
    B0, C = Q[:, :d], Q[:, d:2*d]
    a = np.deg2rad(angle)
    return B0, np.cos(a)*B0 + np.sin(a)*C


def spectrum_values(d, spectrum='linear', lambda_max=5., lambda_min=2., normalize_spectrum=False):
    if not (np.isfinite(lambda_max) and np.isfinite(lambda_min) and lambda_max >= lambda_min > 0):
        raise ValueError('Require finite lambda_max >= lambda_min > 0')
    if spectrum not in ('linear', 'geometric'):
        raise ValueError('Unknown spectrum')
    values = (np.geomspace if spectrum == 'geometric' else np.linspace)(lambda_max, lambda_min, d)
    if normalize_spectrum:
        values *= np.linspace(5, 2, d).sum() / values.sum()
    return values


def run_jobs(worker, jobs, workers):
    if workers == 1:
        for job in jobs:
            yield worker(job)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(worker, job) for job in jobs]
            for future in as_completed(futures):
                yield future.result()


def atomic_csv(df, path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def make_data(D, d, angle, seed, n_pre, n_post, noise,
              outlier_prob=0., outlier_scale=0., outlier_mode='isotropic',
              spectrum='linear', lambda_max=5., lambda_min=2., normalize_spectrum=False):
    base_rng, signal_rng, noise_rng, event_rng, direction_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    B0, B1 = make_bases(D, d, angle, base_rng)
    n = n_pre + n_post
    eigenvalues = spectrum_values(d, spectrum, lambda_max, lambda_min, normalize_spectrum)
    signal = signal_rng.normal(size=(n,d))*np.sqrt(eigenvalues)
    X = np.empty((n,D))
    X[:n_pre] = signal[:n_pre] @ B0.T
    X[n_pre:] = signal[n_pre:] @ B1.T
    X += noise*noise_rng.normal(size=(n,D))
    if outlier_prob > 0 and outlier_scale > 0:
        event = event_rng.uniform(size=n) < outlier_prob
        if outlier_mode == 'isotropic':
            vec = direction_rng.normal(size=(n,D))
            vec /= np.maximum(np.linalg.norm(vec,axis=1)[:,None],np.finfo(float).tiny)
        elif outlier_mode == 'fixed':
            direction = direction_rng.normal(size=D)
            direction /= np.linalg.norm(direction)
            vec = direction_rng.choice([-1.,1.],size=n)[:,None]*direction
        else:
            raise ValueError(f'Unknown outlier mode: {outlier_mode}')
        X[event] += outlier_scale*vec[event]
    return X,B0,B1


def scenarios(args):
    for noise in args.noise_sigmas:
        yield dict(scenario_id=f'gaussian_sigma{noise:g}',noise_sigma=noise,
                   outlier_prob=0.,outlier_scale=0.,outlier_mode='none')
        for prob,scale,mode in itertools.product(args.outlier_probs,args.outlier_scales,args.outlier_modes):
            if prob > 0 and scale > 0:
                yield dict(scenario_id=f'{mode}_sigma{noise:g}_p{prob:g}_a{scale:g}',
                           noise_sigma=noise,outlier_prob=prob,outlier_scale=scale,outlier_mode=mode)


def iterate_oja(X,D,d,rate):
    Q = np.eye(D,d)
    for x in X:
        Q,_ = np.linalg.qr(Q + rate*np.outer(x,x@Q))
        yield Q


def iterate_grouse(X,D,d,rate):
    U = np.eye(D,d)
    for x in X:
        w = U.T @ x
        p = U @ w
        r = x-p
        pn = np.linalg.norm(p)
        rn = np.linalg.norm(r)
        if pn > 1e-12 and rn > 1e-12:
            theta = rate*pn*rn
            U = U + np.outer((np.cos(theta)-1)*p/pn + np.sin(theta)*r/rn,
                             w/np.linalg.norm(w))
        yield U


def iterate_rotation(X,D,d,eta,rotation_factor,seed,Psitype=0,beta=.1,ksi=.1):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        model = dorkPCA(D=D,d=d,eta=eta,rotation_factor=rotation_factor,
                        mu_learning_factor=0.,Psitype=Psitype,beta=beta,ksi=ksi)
        for x in X:
            model.fit(x)
            yield model.Gamma_
    finally:
        np.random.set_state(state)


def iterate_past(X,D,d,beta=.99,delta=1.):
    W = np.eye(D,d)
    P = np.eye(d)/delta
    for x in X:
        y = W.T@x
        e = x-W@y
        h = P@y
        g = h/(beta+y@h)
        P = (P-np.outer(g,h))/beta
        W = W+np.outer(e,g)
        Q,_ = np.linalg.qr(W)
        yield Q


def iterate_robust_past(X,D,d,beta=.99,xi=1.96,lambda_mu=.95,
                        lambda_sigma=.95,window=9,delta=1.):
    W = np.eye(D,d)
    P = np.eye(d)/delta
    mu,sigma2 = 0.,0.
    residuals,deviations = [],[]
    for x in X:
        y = W.T@x
        e = x-W@y
        r = np.linalg.norm(e)
        residuals.append(r)
        deviations.append((r-mu)**2)
        residuals = residuals[-window:]
        deviations = deviations[-window:]
        if len(residuals)==1:
            mu,sigma2 = r,r*r
        mu = lambda_mu*mu+(1-lambda_mu)*np.median(residuals)
        sigma2 = (lambda_sigma*sigma2+1.483*(1+5/(window-1))
                  *(1-lambda_sigma)*np.median(deviations))
        if abs(r-mu)<=xi*np.sqrt(max(sigma2,0.)):
            h = P@y
            g = h/(beta+y@h)
            P = (P-np.outer(g,h))/beta
            W = W+np.outer(e,g)
        Q,_ = np.linalg.qr(W)
        yield Q


PARAMS = ['eta','rotation_factor','oja_rate','Psitype','rb_beta','rb_ksi',
          'past_beta','delta','xi','lambda_mu','lambda_sigma','window','grouse_rate','grasta_scale','grasta_iters']


def config_grid(args):
    grid=[]
    def add(method,prefix,**kw):
        i=sum(c['method']==method for c in grid)
        grid.append(dict(config_id=f'{prefix}_{i:04}',method=method,
                         **{k:kw.get(k,np.nan) for k in PARAMS}))
    for psi in args.psitypes:
        betas = args.rb_betas if psi else [np.nan]
        ksis = args.rb_ksis if psi==2 else [np.nan]
        for eta,rot,beta,ksi in itertools.product(args.rotation_etas,args.rotation_factors,betas,ksis):
            add(f'RBST (psi={psi})',f'rbst{psi}',eta=eta,rotation_factor=rot,
                Psitype=psi,rb_beta=beta,rb_ksi=ksi)
    for rate in args.oja_rates:
        add('Oja (QR)','oja',oja_rate=rate)
    for rate in getattr(args,'grouse_rates',[.001,.003,.01,.03,.1]):
        add('GROUSE','grouse',grouse_rate=rate)
    for scale,iters in itertools.product(getattr(args,'grasta_scales',[.03,.1,.3]),getattr(args,'grasta_iters',[30])):
        add('GRASTA','grasta',grasta_scale=scale,grasta_iters=iters)
    for beta,delta in itertools.product(args.past_betas,args.past_deltas):
        add('PAST','past',past_beta=beta,delta=delta)
        for xi,lmu,lsig,window in itertools.product(args.robust_xis,args.robust_lambda_mu,
                                                    args.robust_lambda_sigma,args.robust_windows):
            add('Residual-gated PAST','rpast',past_beta=beta,delta=delta,xi=xi,
                lambda_mu=lmu,lambda_sigma=lsig,window=window)
    return [c for c in grid if c['method'] in args.methods]


def estimator(X,D,d,c,seed):
    method=c['method']
    if method=='Oja (QR)':
        return iterate_oja(X,D,d,c['oja_rate'])
    if method=='GRASTA':
        if iterate_grasta is None:
            raise ImportError('GRASTA selected but grasta.py is unavailable')
        return iterate_grasta(X,D,d,c['grasta_scale'],int(c['grasta_iters']))
    if method=='GROUSE':
        return iterate_grouse(X,D,d,c['grouse_rate'])
    if method.startswith('RBST'):
        return iterate_rotation(X,D,d,c['eta'],c['rotation_factor'],seed,int(c['Psitype']),
                                c['rb_beta'] if np.isfinite(c['rb_beta']) else .1,
                                c['rb_ksi'] if np.isfinite(c['rb_ksi']) else .1)
    if method=='PAST':
        return iterate_past(X,D,d,c['past_beta'],c['delta'])
    if method=='Residual-gated PAST':
        return iterate_robust_past(X,D,d,c['past_beta'],c['xi'],c['lambda_mu'],
                                   c['lambda_sigma'],int(c['window']),c['delta'])
    raise ValueError(method)


def sustained_recovery(post_error,threshold,persistence):
    count=0
    for i,hit in enumerate(np.asarray(post_error)<threshold):
        count=count+1 if hit else 0
        if count>=persistence:
            return i-persistence+2
    return np.nan


def one_trial(X,B0,B1,n_pre,config,D,d,seed,threshold,persistence,keep_trace=False):
    iterator=estimator(X,D,d,config,seed)
    post=np.empty(len(X)-n_pre)
    for k,Q in enumerate(iterator):
        if not np.all(np.isfinite(Q)):
            raise FloatingPointError(f"Nonfinite basis: {config['config_id']} at t={k}")
        if k>=n_pre:
            post[k-n_pre]=grassmann_distance(Q,B1)
    recovery=sustained_recovery(post,threshold,persistence)
    n_post=len(post)
    result=dict(mean_post_error=float(post.mean()),steady_state_error=float(post[-max(1,n_post//4):].mean()),
                recovery_samples=recovery,restricted_recovery=float(recovery if np.isfinite(recovery) else n_post+1),
                converged=bool(np.isfinite(recovery)),final_error=float(post[-1]))
    return result,post if keep_trace else None


@lru_cache(maxsize=1)
def _linear_data(D,d,angle,seed,n_pre,n_post,noise,prob,scale,mode,spectrum,lambda_max,lambda_min,normalize):
    return make_data(D,d,angle,seed,n_pre,n_post,noise,prob,scale,mode,spectrum,lambda_max,lambda_min,normalize)


def _linear_job(job):
    args,phase,angle,trial,seed,scenario,config,keep = job
    X,B0,B1 = _linear_data(args.D,args.d,angle,seed,args.n_pre,args.n_post,
                           scenario['noise_sigma'],scenario['outlier_prob'],scenario['outlier_scale'],scenario['outlier_mode'],
                           args.spectrum,args.lambda_max,args.lambda_min,args.normalize_spectrum)
    result,post = one_trial(X,B0,B1,args.n_pre,config,args.D,args.d,seed,args.threshold,args.persistence,keep)
    record = dict(phase=phase,**scenario,angle=angle,trial=trial,seed=seed,**config,**result)
    traces = [] if not keep else [dict(**scenario,angle=angle,trial=trial,config_id=config['config_id'],
                                       method=config['method'],post_t=t+1,error=float(v)) for t,v in enumerate(post)]
    return record,traces


def run_phase(args,phase,angles,configs,trials,seed_offset,scenario,save_trajectories=False):
    records,traces=[],[]
    jobs=[]
    for angle in angles:
        for trial in range(trials):
            seed=args.seed+seed_offset+100000*int(round(angle*100))+trial
            for config in configs:
                jobs.append((args,phase,angle,trial,seed,scenario,config,save_trajectories and trial<args.trajectory_trials))
    total=len(jobs)
    start=last=time.monotonic()
    folder=args.results_dir/'checkpoints'/scenario['scenario_id']
    folder.mkdir(parents=True,exist_ok=True)
    for record,trace in run_jobs(_linear_job,jobs,args.workers):
        records.append(record)
        traces.extend(trace)
        done=len(records)
        now=time.monotonic()
        if done==total or done%args.log_every==0 or now-last>=30:
            atomic_csv(pd.DataFrame(records).sort_values(['angle','trial','config_id']),folder/f'{phase}_trials.csv')
            if traces:
                atomic_csv(pd.DataFrame(traces).sort_values(['angle','trial','config_id','post_t']),folder/f'{phase}_trajectories.csv')
            elapsed=now-start
            print(f"{scenario['scenario_id']} {phase}: {done}/{total} runs | {elapsed:.1f}s elapsed | {elapsed*(total-done)/done:.1f}s ETA",flush=True)
            last=now
    df=pd.DataFrame(records).sort_values(['angle','trial','config_id']).reset_index(drop=True)
    trace_df=pd.DataFrame(traces)
    if not trace_df.empty:
        trace_df=trace_df.sort_values(['angle','trial','config_id','post_t']).reset_index(drop=True)
    return df,trace_df


def aggregate(df,keys):
    return df.groupby(keys,dropna=False,as_index=False).agg(
        mean_steady=('steady_state_error','mean'),median_steady=('steady_state_error','median'),
        mean_restricted_recovery=('restricted_recovery','mean'),median_restricted_recovery=('restricted_recovery','median'),
        success_rate=('converged','mean'),mean_post_error=('mean_post_error','mean'),
        median_post_error=('mean_post_error','median'),median_recovery_successful=('recovery_samples','median'))


def pareto_members(df):
    keep=[]
    for _,group in df.groupby('method'):
        values=group[['mean_steady','mean_restricted_recovery']].to_numpy()
        for i,(err,rec) in enumerate(values):
            dominated=np.any((values[:,0]<=err)&(values[:,1]<=rec)&((values[:,0]<err)|(values[:,1]<rec)))
            if not dominated:
                keep.append(group.iloc[i]['config_id'])
    return set(keep)


def paired_bootstrap(df,n_resamples,seed):
    rows=[]
    rng=np.random.default_rng(seed)
    metrics=['steady_state_error','restricted_recovery','mean_post_error','converged']
    for (scenario,angle),group in df.groupby(['scenario_id','angle']):
        configs=group[['config_id','method']].drop_duplicates().sort_values('config_id')
        for a,b in itertools.combinations(configs.itertuples(index=False),2):
            if a.method==b.method:
                continue
            left=group[group.config_id==a.config_id].set_index('seed')[metrics].sort_index()
            right=group[group.config_id==b.config_id].set_index('seed')[metrics].sort_index()
            if not left.index.is_unique or not left.index.equals(right.index):
                raise ValueError('Unmatched bootstrap trials')
            diff=left.to_numpy(dtype=float)-right.to_numpy(dtype=float)
            draws=rng.integers(len(diff),size=(n_resamples,len(diff)))
            boot=diff[draws].mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for j,metric in enumerate(metrics):
                rows.append(dict(scenario_id=scenario,angle=angle,config_a=a.config_id,config_b=b.config_id,
                                 method_a=a.method,method_b=b.method,metric=metric,n_pairs=len(diff),
                                 mean_difference=diff[:,j].mean(),ci_low=lo[j],ci_high=hi[j]))
    return pd.DataFrame(rows)


def plot_frontier(agg,path,title):
    fig,ax=plt.subplots(figsize=(8,5))
    for method,group in agg.groupby('method'):
        group=group.sort_values('mean_restricted_recovery')
        ax.scatter(group.mean_restricted_recovery,group.mean_steady,label=method,s=40)
        ax.plot(group.mean_restricted_recovery,group.mean_steady,alpha=.6)
    ax.set(xlabel='Mean restricted recovery (samples; failures = n_post + 1)',
           ylabel='Mean steady-state normalized chordal distance',title=title)
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path,dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    for name,default in [('D',20),('d',5),('dev-trials',5),('test-trials',20),('n-pre',1000),('n-post',2000),
                         ('persistence',20),('seed',42),('trajectory-trials',2),('bootstrap-resamples',0)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('angles',[15,45,75]),('tune-angles',[45,75]),('noise-sigmas',[.1]),
                         ('outlier-probs',[]),('outlier-scales',[]),('rotation-etas',[.2,.4,.6,.8]),
                         ('rotation-factors',[.001,.002,.005]),('oja-rates',[.003,.01,.03,.08]),
                         ('grouse-rates',[.001,.003,.01,.03,.1]),('rb-betas',[.01,.1]),('rb-ksis',[.1,1.]),('past-betas',[.95,.98,.99,.995]),
                         ('past-deltas',[1.]),('robust-xis',[1.96,3.]),('robust-lambda-mu',[.95]),('robust-lambda-sigma',[.95])]:
        p.add_argument('--'+name,nargs='+',type=float,default=default)
    p.add_argument('--psitypes',nargs='+',type=int,choices=[0,1,2],default=[0,1,2])
    p.add_argument('--robust-windows',nargs='+',type=int,default=[9])
    p.add_argument('--outlier-modes',nargs='+',choices=['isotropic','fixed'],default=['isotropic'])
    p.add_argument('--grasta-scales',nargs='+',type=float,default=[.03,.1,.3])
    p.add_argument('--grasta-iters',nargs='+',type=int,default=[30])
    methods=['Oja (QR)','GROUSE','GRASTA','PAST','Residual-gated PAST']+[f'RBST (psi={i})' for i in range(3)]
    p.add_argument('--methods',nargs='+',choices=methods,default=methods)
    p.add_argument('--threshold',type=float,default=.1)
    p.add_argument('--results-dir',type=Path,default=Path('results/controlled_rotation_pareto'))
    p.add_argument('--plots-dir',type=Path,default=Path('plots/controlled_rotation_pareto'))
    p.add_argument('--spectrum',choices=['linear','geometric'],default='linear')
    p.add_argument('--lambda-max',type=float,default=5.)
    p.add_argument('--lambda-min',type=float,default=2.)
    p.add_argument('--normalize-spectrum',action='store_true')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--log-every',type=int,default=10)
    args=p.parse_args()
    if min(args.workers,args.log_every)<1:
        p.error('workers and log-every must be positive')
    try:
        eigenvalues=spectrum_values(args.d,args.spectrum,args.lambda_max,args.lambda_min,args.normalize_spectrum)
    except ValueError as exc:
        p.error(str(exc))
    if args.d<1 or args.D<2*args.d:
        p.error('Require D >= 2*d and d >= 1')
    if min(args.dev_trials,args.test_trials,args.n_pre,args.persistence)<1 or args.n_post<args.persistence or max(args.dev_trials,args.test_trials)>=100000:
        p.error('Invalid trial/sample count or persistence')
    if any(not 0<=a<=90 for a in args.angles+args.tune_angles):
        p.error('Angles must be between 0 and 90 degrees')
    if any(x<=0 for x in args.rotation_etas+args.rotation_factors+args.oja_rates+args.grouse_rates+args.rb_betas+args.past_deltas+args.robust_xis):
        p.error('Positive hyperparameters required')
    if any(not 0<x<=1 for x in args.past_betas) or any(not 0<=x<1 for x in args.robust_lambda_mu+args.robust_lambda_sigma):
        p.error('Invalid forgetting factors')
    if any(x<2 for x in args.robust_windows) or any(x<0 for x in args.rb_ksis+args.noise_sigmas+args.outlier_scales):
        p.error('Invalid window, cutoff, or noise scale')
    if any(not 0<=x<=1 for x in args.outlier_probs) or bool(args.outlier_probs)!=bool(args.outlier_scales):
        p.error('Specify valid contamination probabilities and scales together')
    if args.bootstrap_resamples<0 or (args.bootstrap_resamples and args.test_trials<2):
        p.error('Bootstrap requires at least two test trials')
    if any(not np.isfinite(x) or x<=0 for x in args.grasta_scales) or min(args.grasta_iters)<1:
        p.error("Invalid GRASTA grid")
    configs=config_grid(args)
    if not configs:
        p.error('No configurations selected')
    args.results_dir.mkdir(parents=True,exist_ok=True)
    args.plots_dir.mkdir(parents=True,exist_ok=True)
    (args.results_dir/"settings.json").write_text(json.dumps(dict(vars(args),eigenvalues=eigenvalues.tolist()),default=str,indent=2))
    print(f"Workers: {args.workers}; eigenvalues: {eigenvalues.tolist()}",flush=True)
    outputs={k:[] for k in ['development_trials','development_selection','test_trials','test_summary','test_by_angle','test_trajectories']}
    keys=['method','config_id']+PARAMS
    for scenario in scenarios(args):
        name=scenario['scenario_id']
        dev,_=run_phase(args,'development',args.tune_angles,configs,args.dev_trials,0,scenario)
        dev_agg=aggregate(dev,keys)
        chosen_ids=pareto_members(dev_agg)
        chosen=[c for c in configs if c['config_id'] in chosen_ids]
        selection=dev_agg.assign(**scenario,pareto_selected=dev_agg.config_id.isin(chosen_ids))
        test,trace=run_phase(args,'test',args.angles,chosen,args.test_trials,1_000_000_000,scenario,args.trajectory_trials>0)
        test_agg=aggregate(test,keys).assign(**scenario)
        by_angle=aggregate(test,['angle']+keys).assign(**scenario)
        for k,v in zip(outputs,[dev,selection,test,test_agg,by_angle,trace]):
            if not v.empty:
                outputs[k].append(v)
        path=args.plots_dir/name
        path.mkdir(parents=True,exist_ok=True)
        plot_frontier(dev_agg,path/'development_grid.png',f'{name}: development grid (selection only)')
        plot_frontier(test_agg,path/'heldout_tradeoff.png',f'{name}: held-out accuracy/recovery')
        for k,frames in outputs.items():
            if frames:
                atomic_csv(pd.concat(frames,ignore_index=True),args.results_dir/(k+'.csv'))
        print(test_agg[['method','config_id','mean_steady','mean_restricted_recovery','success_rate','mean_post_error']].to_string(index=False),flush=True)
    for k,frames in outputs.items():
        if frames:
            pd.concat(frames,ignore_index=True).to_csv(args.results_dir/(k+'.csv'),index=False)
    if args.bootstrap_resamples:
        paired_bootstrap(pd.concat(outputs['test_trials'],ignore_index=True),args.bootstrap_resamples,args.seed).to_csv(args.results_dir/'paired_bootstrap.csv',index=False)


if __name__=='__main__':
    main()
