"""Paired bootstrap evaluation of Rotation-PCA versus QR stochastic subspace iteration.

Input is the three CSVs emitted by controlled_rotation_robustness.py.
Selections are made on DEVELOPMENT data only; held-out values never choose settings.
Paired trial bootstrap resamples trial IDs (all angles together), rather than time steps.

"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = {'steady_state_error': 'Steady-state Grassmann distance',
           'mean_post_error': 'Mean post-shift Grassmann distance',
           'restricted_recovery': 'Restricted recovery (samples)',
           'converged': 'Recovery success rate'}
LOWER_BETTER = {'steady_state_error','mean_post_error','restricted_recovery'}
METHODS = ['Oja (QR)', 'Rotation-PCA']
SCENARIO_META = ['scenario_id','noise_sigma','outlier_prob','outlier_scale','outlier_mode']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--trials', default='test_trials.csv')
    p.add_argument('--development', default='development_selection.csv')
    p.add_argument('--summary', default='test_summary.csv')
    p.add_argument('--outdir', default='results/rotation_robustness_inference')
    p.add_argument('--bootstrap-reps', type=int, default=5000)
    p.add_argument('--confidence', type=float, default=0.95)
    p.add_argument('--seed', type=int, default=2027)
    p.add_argument('--policies', nargs='+', choices=['min_steady','min_post','fastest'],
                   default=['min_steady','min_post','fastest'])
    return p.parse_args()


def validate(trials, dev, summary):
    required_trials = SCENARIO_META + ['angle','trial','seed','config_id','method'] + list(METRICS)
    required_dev = ['scenario_id','config_id','method','mean_steady','mean_post_error','mean_restricted_recovery','pareto_selected']
    for name,frame,required in [('trials',trials,required_trials),('development',dev,required_dev),
                                ('summary',summary,['scenario_id','config_id','method'])]:
        absent = set(required)-set(frame.columns)
        if absent: raise ValueError(f'{name} missing columns: {sorted(absent)}')
    if len(trials) == 0: raise ValueError('Empty trials file')
    if not 0 < args.confidence < 1: raise ValueError('Confidence must be in (0,1)')
    if args.bootstrap_reps < 100: raise ValueError('Use at least 100 bootstrap replicates')
    if trials.duplicated(['scenario_id','angle','trial','seed','method','config_id']).any():
        raise ValueError('Duplicate held-out rows for scenario/angle/trial/seed/method/config')
    if (trials['phase'] != 'test').any():
        raise ValueError('Expected only held-out test rows in test_trials.csv')
    if not set(METHODS).issubset(set(trials.method)):
        raise ValueError(f'Expected methods {METHODS}; found {sorted(trials.method.unique())}')
    # Validate trial seeds correspond one-to-one within scenario/trial, including angles.
    if trials.groupby(['scenario_id','angle','trial'])['seed'].nunique().max()!=1:
        raise ValueError('Mismatched seeds across methods/configurations')


def select_configs(dev, policies, available):
    # Select from ALL development configurations, not only Pareto-flagged entries,
    # ensuring we never optimize with held-out labels.
    objective = {'min_steady':'mean_steady','min_post':'mean_post_error','fastest':'mean_restricted_recovery'}
    rows=[]
    # Restrict to configurations the experiment actually carried to held-out testing.
    # This is design-based filtering, not a selection using held-out outcomes.
    eligible=dev.merge(available, on=['scenario_id','method','config_id'],how='inner',validate='one_to_one')
    for (sc,method),g in eligible.groupby(['scenario_id','method'],sort=True):
        for policy in policies:
            best = g.sort_values([objective[policy],'config_id'],kind='stable').iloc[0]
            rows.append({'scenario_id':sc,'method':method,'policy':policy,'config_id':best.config_id,
                         'development_objective':objective[policy],
                         'development_value':float(best[objective[policy]]),
                         'development_pareto_selected':bool(best.pareto_selected)})
    return pd.DataFrame(rows)


def bootstrap_pair(g, reps, alpha, rng):
    # A paired bootstrap uses exactly the same resampled trial indices for both methods.
    # g holds one row per scenario/angle/trial/seed and both method metrics in columns.
    values = {}
    for k in METRICS:
        a=g[f'{k}__Rotation-PCA'].to_numpy(dtype=float)
        b=g[f'{k}__Oja (QR)'].to_numpy(dtype=float)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f'Nonfinite data for metric {k}')
        values[k]=(a,b)
    n=len(g)
    # Batch the bootstrap to cap peak RAM for large numbers of trials.
    intervals={}
    qs = [alpha/2,1-alpha/2]
    for metric,(a,b) in values.items():
        rot_samples=[]; oja_samples=[]; diff_samples=[]
        for start in range(0,reps,512):
            m=min(512,reps-start)
            ix=rng.integers(0,n,size=(m,n))
            r=a[ix].mean(axis=1); o=b[ix].mean(axis=1)
            rot_samples.append(r); oja_samples.append(o); diff_samples.append(r-o)
        rr=np.concatenate(rot_samples); oo=np.concatenate(oja_samples); dd=np.concatenate(diff_samples)
        # Difference is Rotation-PCA minus Oja; negative means Rotation-PCA better for errors/recovery.
        for label,orig,boot in [('Rotation-PCA',a.mean(),rr),('Oja (QR)',b.mean(),oo),('Rotation-minus-Oja',a.mean()-b.mean(),dd)]:
            lo,hi=np.quantile(boot,qs)
            intervals[(metric,label)]=(float(orig),float(lo),float(hi))
    return intervals


def prepare_paired(trials, selections):
    chosen=trials.merge(selections[['scenario_id','method','policy','config_id']],
                         on=['scenario_id','method','config_id'],how='inner',validate='many_to_many')
    if chosen.empty: raise ValueError('No matching held-out rows for development-selected configurations')
    paired=[]
    keys=['scenario_id','policy','angle','trial','seed']
    for (sc,pol),g in chosen.groupby(['scenario_id','policy'],sort=True):
        if g.duplicated(keys+['method']).any():
            raise ValueError(f'Duplicate method rows for scenario={sc}, policy={pol}')
        left=g[g.method==METHODS[0]][keys+list(METRICS)]
        right=g[g.method==METHODS[1]][keys+list(METRICS)]
        q=left.merge(right,on=keys,suffixes=('__Oja (QR)','__Rotation-PCA'),validate='one_to_one',indicator=True)
        if len(q)!=len(left) or len(q)!=len(right):
            raise ValueError(f'Incomplete paired data in {sc}, {pol}; do not silently drop missing trials')
        paired.append(q.drop(columns=['_merge']))
    return pd.concat(paired,ignore_index=True)


def build_stats(paired, trials, reps, confidence, seed):
    rng=np.random.default_rng(seed)
    rows=[]
    # Group by trial (not individual angle), preserving within-trial dependence across angles.
    for (sc,pol),g in paired.groupby(['scenario_id','policy'],sort=True):
        for angle,subset in [('pooled',g)]+[(str(x),v) for x,v in g.groupby('angle',sort=True)]:
            if angle=='pooled':
                # Average metrics over angles within trial before resampling.
                t=subset.groupby('trial',as_index=False).agg({c:'mean' for c in subset.columns if '__' in c})
            else:
                t=subset
            ci=bootstrap_pair(t,reps,1-confidence,rng)
            for metric in METRICS:
                rot=ci[(metric,'Rotation-PCA')]; oja=ci[(metric,'Oja (QR)')]; diff=ci[(metric,'Rotation-minus-Oja')]
                rows.append({'scenario_id':sc,'policy':pol,'angle':angle,'metric':metric,
                             'n_independent_trials':len(t),
                             'rotation_mean':rot[0],'rotation_ci_low':rot[1],'rotation_ci_high':rot[2],
                             'oja_mean':oja[0],'oja_ci_low':oja[1],'oja_ci_high':oja[2],
                             'difference_rotation_minus_oja':diff[0],
                             'difference_ci_low':diff[1],'difference_ci_high':diff[2],
                             'ci_excludes_zero':bool(diff[1]>0 or diff[2]<0),
                             'rotation_better':bool(diff[0]<0 if metric in LOWER_BETTER else diff[0]>0)})
    out=pd.DataFrame(rows)
    return out.merge(trials[SCENARIO_META].drop_duplicates('scenario_id'),on='scenario_id',validate='many_to_one')


def plot_bars(stats,outdir,confidence):
    # One plot per metric/policy, with independent points and percentile uncertainty bars.
    for policy in stats.policy.unique():
        for metric in METRICS:
            df=stats[(stats.policy==policy)&(stats.metric==metric)&(stats.angle=='pooled')].copy()
            df=df.sort_values(['outlier_mode','outlier_prob','outlier_scale'])
            labels=[('Clean' if p==0 else f'{mode} p={p:g} a={a:g}') for mode,p,a in zip(df.outlier_mode,df.outlier_prob,df.outlier_scale)]
            fig,ax=plt.subplots(figsize=(max(9,len(df)*1.2),5.3))
            x=np.arange(len(df),dtype=float)
            for method,delta,prefix in [(METHODS[0],-0.16,'oja'),(METHODS[1],0.16,'rotation')]:
                y=df[f'{prefix}_mean'].to_numpy()
                lo=df[f'{prefix}_ci_low'].to_numpy(); hi=df[f'{prefix}_ci_high'].to_numpy()
                ax.errorbar(x+delta,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],
                            fmt='o',capsize=3,label=method)
            ax.set_xticks(x,labels,rotation=35,ha='right')
            ax.set_ylabel(METRICS[metric]); ax.set_title(f'{policy}: {confidence:.0%} trial-bootstrap confidence intervals')
            ax.legend(); ax.grid(axis='y',alpha=0.25)
            fig.tight_layout()
            fig.savefig(outdir/f'{policy}_{metric}_by_scenario.png',dpi=200)
            plt.close(fig)


def plot_difference(stats,outdir,confidence):
    for policy in stats.policy.unique():
        for metric in METRICS:
            df=stats[(stats.policy==policy)&(stats.metric==metric)&(stats.angle=='pooled')].copy()
            df=df.sort_values(['outlier_mode','outlier_prob','outlier_scale'])
            labels=[('Clean' if p==0 else f'{mode} p={p:g} a={a:g}') for mode,p,a in zip(df.outlier_mode,df.outlier_prob,df.outlier_scale)]
            y=df.difference_rotation_minus_oja.to_numpy(); lo=df.difference_ci_low.to_numpy(); hi=df.difference_ci_high.to_numpy()
            fig,ax=plt.subplots(figsize=(max(9,len(df)*1.2),5.3))
            ax.errorbar(range(len(df)),y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt='o',capsize=3)
            ax.axhline(0,linestyle='--',linewidth=1)
            ax.set_xticks(range(len(df)),labels,rotation=35,ha='right')
            ax.set_ylabel('Rotation-PCA minus Oja (paired mean difference)')
            ax.set_title(f'{policy}: {METRICS[metric]} — {confidence:.0%} paired CI')
            ax.grid(axis='y',alpha=0.25)
            fig.tight_layout(); fig.savefig(outdir/f'{policy}_{metric}_paired_difference.png',dpi=200);plt.close(fig)


def main(args):
    trials=pd.read_csv(args.trials);dev=pd.read_csv(args.development);summary=pd.read_csv(args.summary)
    validate(trials,dev,summary)
    outdir=Path(args.outdir);outdir.mkdir(parents=True,exist_ok=True)
    available=trials[['scenario_id','method','config_id']].drop_duplicates()
    selections=select_configs(dev,args.policies,available)
    # Explicit verification: every selected config must have held-out data.
    missing=selections.merge(available,on=['scenario_id','method','config_id'],how='left',indicator=True)
    if len(selections)!=2*len(args.policies)*trials.scenario_id.nunique():
        raise ValueError('Missing method/scenario/policy configuration selections')
    if (missing._merge!='both').any():
        raise ValueError('Development-selected configurations missing from held-out results:\n'+str(missing[missing._merge!='both']))
    selections.to_csv(outdir/'development_chosen_configs.csv',index=False)
    paired=prepare_paired(trials,selections)
    stats=build_stats(paired,trials,args.bootstrap_reps,args.confidence,args.seed)
    stats.to_csv(outdir/'bootstrap_intervals.csv',index=False)
    pooled=stats[stats.angle=='pooled'].copy()
    pooled.to_csv(outdir/'pooled_comparison.csv',index=False)
    plot_bars(stats,outdir,args.confidence)
    plot_difference(stats,outdir,args.confidence)
    with open(outdir/'README.txt','w',encoding='utf-8') as f:
        f.write('Methods: Oja (QR) versus Rotation-PCA.\n')
        f.write('Config selection: per scenario and method using development objective among configurations actually carried to held-out testing.\n')
        f.write('min_steady, min_post, fastest denote development objectives, not test-set best cases.\n')
        f.write('Bootstrap: percentile CI; paired whole-trial resampling, pooling angles as per-trial means.\n')
        f.write('Differences: Rotation-PCA minus Oja; negative favors Rotation-PCA for errors and recovery.\n')
        f.write('Recovery uses restricted_recovery to include unsuccessful recoveries.\n')
        f.write('CIs characterize test-trial sampling variability conditional on chosen hyperparameters;\n')
        f.write('they do not account for development selection or multiple testing.\n')
        f.write('Scenario-specific retuning may overestimate deployment robustness: use clean-tuned transfer as follow-up.\n')
        f.write(f'Bootstrap reps={args.bootstrap_reps}; confidence={args.confidence}; seed={args.seed}.\n')
    print(f'Wrote {len(stats)} bootstrap rows; results at: {outdir.resolve()}')
    display=pooled[(pooled.policy=='min_steady')&(pooled.metric=='steady_state_error')]
    print('\nSteady-state error (development-chosen minimum steady error):')
    print(display[['scenario_id','rotation_mean','oja_mean','difference_rotation_minus_oja','difference_ci_low','difference_ci_high']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))

if __name__=='__main__':
    args=parse_args()
    main(args)
