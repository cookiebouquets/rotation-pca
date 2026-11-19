"""Held-out robustness and accuracy/recovery comparisons for Rotation-PCA vs QR-Oja.

Save as tests/controlled_rotation_pareto.py in the rotation-pca repository.
Example (small exploratory run):
    uv run python -m tests.controlled_rotation_pareto \
      --D 20 --d 5 --dev-trials 5 --test-trials 20 \
      --angles 15 45 75 --tune-angles 45 75 \
      --n-pre 1000 --n-post 2000

Development seeds choose a Pareto frontier across (steady-state error,
*restricted* recovery time); only those configurations are tested on new seeds.
No test-set tuning. Different angles share matched streams across estimators.

The original script's Grassmann metric and 20-sample sustained recovery rule
are preserved. The censored recovery metric counts failures as n_post+1;
median_recovery_successful is shown only as a descriptive supplement.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from LokerePraxis import dorkPCA, grassmann_distance


def make_bases(D, d, angle, rng):
    if D < 2 * d:
        raise ValueError('Require D >= 2*d for equal principal angles')
    Q, _ = np.linalg.qr(rng.normal(size=(D, 2*d)))
    B0, C = Q[:, :d], Q[:, d:2*d]
    a = np.deg2rad(angle)
    return B0, np.cos(a) * B0 + np.sin(a) * C


def make_data(D, d, angle, seed, n_pre, n_post, noise,
              outlier_prob=0.0, outlier_scale=0.0, outlier_mode='isotropic'):
    """Generate paired clean/noisy streams using independent RNG substreams.

    Setting the same seed and changing noise/probability/scale preserves the
    underlying latent observations, base Gaussian noise, and potential outliers.
    Outlier scale is the Euclidean length of an additive contamination vector,
    not a per-coordinate standard deviation. A fixed-direction outlier has a
    random sign, inducing a spurious covariance direction without a mean shift.
    """
    ss = np.random.SeedSequence(seed)
    base_rng, signal_rng, noise_rng, event_rng, direction_rng = [
        np.random.default_rng(x) for x in ss.spawn(5)]
    B0, B1 = make_bases(D, d, angle, base_rng)
    n = n_pre + n_post
    eigenvalues = np.linspace(5, 2, d)
    signal = signal_rng.normal(size=(n, d)) * np.sqrt(eigenvalues)
    X = np.empty((n, D), dtype=float)
    X[:n_pre] = signal[:n_pre] @ B0.T
    X[n_pre:] = signal[n_pre:] @ B1.T
    X += noise * noise_rng.normal(size=(n, D))
    if outlier_prob > 0 and outlier_scale > 0:
        event = event_rng.uniform(size=n) < outlier_prob
        if outlier_mode == 'isotropic':
            vec = direction_rng.normal(size=(n, D))
            norms = np.linalg.norm(vec, axis=1)
            vec /= np.maximum(norms[:, None], np.finfo(float).tiny)
        elif outlier_mode == 'fixed':
            direction = direction_rng.normal(size=D)
            direction /= np.linalg.norm(direction)
            signs = direction_rng.choice([-1., 1.], size=n)
            vec = signs[:, None] * direction
        else:
            raise ValueError(f'Unknown outlier mode: {outlier_mode}')
        X[event] += outlier_scale * vec[event]
    return X, B0, B1


def scenarios(args):
    # Zero contamination is represented once, regardless of provided scales.
    for noise in args.noise_sigmas:
        yield {'scenario_id': f'gaussian_sigma{noise:g}', 'noise_sigma': noise,
               'outlier_prob': 0., 'outlier_scale': 0., 'outlier_mode': 'none'}
        for prob, scale, mode in itertools.product(
                args.outlier_probs, args.outlier_scales, args.outlier_modes):
            if prob > 0 and scale > 0:
                yield {'scenario_id': f'{mode}_sigma{noise:g}_p{prob:g}_a{scale:g}',
                       'noise_sigma': noise, 'outlier_prob': prob,
                       'outlier_scale': scale, 'outlier_mode': mode}


def iterate_oja(X, D, d, rate):
    Q = np.eye(D, d)
    for x in X:
        Q, _ = np.linalg.qr(Q + rate * np.outer(x, x @ Q))
        yield Q


def iterate_rotation(X, D, d, eta, rotation_factor, seed):
    # Seed before initialization (and updates) and restore global RNG afterward.
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        model = dorkPCA(D=D, d=d, eta=eta, rotation_factor=rotation_factor,
                        mu_learning_factor=0.0)
        for x in X:
            model.fit(x)
            yield model.Gamma_
    finally:
        np.random.set_state(state)


def sustained_recovery(post_error, threshold, persistence):
    below = np.asarray(post_error) < threshold
    # run-length, stops at the first window with `persistence` successes.
    count = 0
    for i, hit in enumerate(below):
        count = count + 1 if hit else 0
        if count >= persistence:
            return i - persistence + 2  # 1-indexed start of first window
    return np.nan


def one_trial(X, B0, B1, n_pre, config, D, d, seed, threshold, persistence,
              keep_trace=False):
    if config['method'] == 'Oja (QR)':
        iterator = iterate_oja(X, D, d, config['oja_rate'])
    else:
        iterator = iterate_rotation(X, D, d, config['eta'], config['rotation_factor'], seed)
    post = np.empty(len(X) - n_pre, dtype=float)
    for k, Q in enumerate(iterator):
        if not np.all(np.isfinite(Q)):
            raise FloatingPointError(f"Nonfinite basis: {config['config_id']} at t={k}")
        if k >= n_pre:
            post[k - n_pre] = grassmann_distance(Q, B1)
    recovery = sustained_recovery(post, threshold, persistence)
    n_post = len(post)
    result = {
        'mean_post_error': float(post.mean()),
        'steady_state_error': float(post[-max(1, n_post//4):].mean()),
        'recovery_samples': recovery,
        'restricted_recovery': float(recovery if np.isfinite(recovery) else n_post + 1),
        'converged': bool(np.isfinite(recovery)),
        'final_error': float(post[-1]),
    }
    return result, post if keep_trace else None


def config_grid(args):
    grid = []
    for i, (eta, rot) in enumerate(itertools.product(args.rotation_etas, args.rotation_factors)):
        grid.append({'config_id': f'rotation_{i:03}', 'method': 'Rotation-PCA',
                     'eta': eta, 'rotation_factor': rot, 'oja_rate': np.nan})
    for i, rate in enumerate(args.oja_rates):
        grid.append({'config_id': f'oja_{i:03}', 'method': 'Oja (QR)',
                     'eta': np.nan, 'rotation_factor': np.nan, 'oja_rate': rate})
    return grid


def run_phase(args, phase, angles, configs, trials, seed_offset, scenario, save_trajectories=False):
    records, traces = [], []
    for angle in angles:
        for trial in range(trials):
            # Distinct seeds for development and evaluation; same stream across configs.
            seed = args.seed + seed_offset + 100000*int(round(angle*100)) + trial
            X, B0, B1 = make_data(args.D, args.d, angle, seed, args.n_pre,
                                  args.n_post, scenario['noise_sigma'],
                                  scenario['outlier_prob'], scenario['outlier_scale'],
                                  scenario['outlier_mode'])
            for config in configs:
                keep = save_trajectories and trial < args.trajectory_trials
                result, post = one_trial(X, B0, B1, args.n_pre, config,
                                         args.D, args.d, seed,
                                         args.threshold, args.persistence, keep)
                records.append({'phase': phase, **scenario, 'angle': angle, 'trial': trial,
                                'seed': seed, **config, **result})
                if keep:
                    traces.extend({**scenario, 'angle': angle, 'trial': trial,
                                   'config_id': config['config_id'],
                                   'method': config['method'], 'post_t': t+1,
                                   'error': float(v)} for t, v in enumerate(post))
        print(f"{scenario['scenario_id']} {phase}: completed angle {angle:g}° × {trials} trials × {len(configs)} configs", flush=True)
    return pd.DataFrame.from_records(records), pd.DataFrame.from_records(traces)


def aggregate(df, keys):
    return df.groupby(keys, dropna=False, as_index=False).agg(
        mean_steady=('steady_state_error', 'mean'),
        median_steady=('steady_state_error', 'median'),
        mean_restricted_recovery=('restricted_recovery', 'mean'),
        median_restricted_recovery=('restricted_recovery', 'median'),
        success_rate=('converged', 'mean'),
        mean_post_error=('mean_post_error', 'mean'),
        median_post_error=('mean_post_error', 'median'),
        median_recovery_successful=('recovery_samples', 'median'))


def pareto_members(df):
    # Select using *development* mean error and restricted recovery, minimizing both.
    # Independently select a frontier within each algorithm to avoid dropping
    # one method from the held-out evaluation entirely.
    keep = []
    for _, group in df.groupby('method'):
        values = group[['mean_steady', 'mean_restricted_recovery']].to_numpy()
        for i, (err, rec) in enumerate(values):
            dominated = np.any((values[:,0] <= err) & (values[:,1] <= rec) &
                               ((values[:,0] < err) | (values[:,1] < rec)))
            if not dominated:
                keep.append(group.iloc[i]['config_id'])
    return set(keep)


def plot_frontier(agg, path, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, group in agg.groupby('method'):
        group = group.sort_values('mean_restricted_recovery')
        ax.scatter(group['mean_restricted_recovery'], group['mean_steady'],
                   label=method, s=40)
        ax.plot(group['mean_restricted_recovery'], group['mean_steady'], alpha=.6)
    ax.set(xlabel='Mean restricted recovery (samples; failures = n_post + 1)',
           ylabel='Mean steady-state Grassmann distance', title=title)
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--D', type=int, default=20)
    p.add_argument('--d', type=int, default=5)
    p.add_argument('--angles', nargs='+', type=float, default=[15, 45, 75])
    p.add_argument('--tune-angles', nargs='+', type=float, default=[45, 75],
                   help='Angles used on development seeds to select hyperparameters')
    p.add_argument('--dev-trials', type=int, default=5)
    p.add_argument('--test-trials', type=int, default=20)
    p.add_argument('--n-pre', type=int, default=1000)
    p.add_argument('--n-post', type=int, default=2000)
    p.add_argument('--noise-sigmas', nargs='+', type=float, default=[.1],
                   help='Isotropic Gaussian observation noise standard deviations')
    p.add_argument('--outlier-probs', nargs='+', type=float, default=[],
                   help='Per-observation probability of impulsive contamination (e.g. .01 .05 .1)')
    p.add_argument('--outlier-scales', nargs='+', type=float, default=[],
                   help='L2 magnitudes of additive outliers (e.g. 5 10 20)')
    p.add_argument('--outlier-modes', nargs='+', choices=['isotropic', 'fixed'],
                   default=['isotropic'], help='Random directions or one persistent direction with random sign')
    p.add_argument('--rotation-etas', nargs='+', type=float, default=[.2, .4, .6, .8])
    p.add_argument('--rotation-factors', nargs='+', type=float, default=[.001, .002, .005])
    p.add_argument('--oja-rates', nargs='+', type=float, default=[.003, .01, .03, .08])
    p.add_argument('--threshold', type=float, default=.1)
    p.add_argument('--persistence', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--trajectory-trials', type=int, default=2)
    p.add_argument('--results-dir', type=Path, default=Path('results/controlled_rotation_pareto'))
    p.add_argument('--plots-dir', type=Path, default=Path('plots/controlled_rotation_pareto'))
    args = p.parse_args()
    if args.d < 1 or args.D < 2*args.d:
        p.error('Require D >= 2*d and d >= 1')
    if args.dev_trials < 1 or args.test_trials < 1 or args.n_pre < 1 or args.n_post < args.persistence:
        p.error('Invalid trial/sample count or persistence')
    if any(a < 0 or a > 90 for a in args.angles + args.tune_angles):
        p.error('Angles must be between 0 and 90 degrees')
    if any(x <= 0 for x in args.rotation_etas + args.rotation_factors + args.oja_rates):
        p.error('All hyperparameters must be positive')
    if any(x < 0 for x in args.noise_sigmas + args.outlier_scales):
        p.error('Noise sigmas and outlier scales must be nonnegative')
    if any(x < 0 or x > 1 for x in args.outlier_probs):
        p.error('Outlier probabilities must be in [0,1]')
    if bool(args.outlier_probs) != bool(args.outlier_scales):
        p.error('Specify both --outlier-probs and --outlier-scales, or neither')
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    configs = config_grid(args)
    config_lookup = {c['config_id']: c for c in configs}
    all_dev, all_test, all_selection, all_test_agg, all_test_angle, all_traces = [], [], [], [], [], []
    for scenario in scenarios(args):
        name = scenario['scenario_id']
        print(f'\nScenario {name}: {len(configs)} development configs; '
              f'{args.dev_trials} dev / {args.test_trials} held-out trials', flush=True)
        dev, _ = run_phase(args, 'development', args.tune_angles, configs,
                           args.dev_trials, seed_offset=0, scenario=scenario)
        dev_agg = aggregate(dev, ['method', 'config_id', 'eta', 'rotation_factor', 'oja_rate'])
        chosen_ids = pareto_members(dev_agg)
        chosen = [config_lookup[i] for i in sorted(chosen_ids)]
        selection = dev_agg.assign(**scenario, pareto_selected=dev_agg.config_id.isin(chosen_ids))
        print(f'Selected {len(chosen)} development-Pareto configs: '
              + ', '.join(sorted(chosen_ids)), flush=True)
        test, trace = run_phase(args, 'test', args.angles, chosen,
                                args.test_trials, seed_offset=1_000_000_000,
                                scenario=scenario,
                                save_trajectories=args.trajectory_trials > 0)
        test_agg = aggregate(test, ['method', 'config_id', 'eta', 'rotation_factor', 'oja_rate'])
        test_agg = test_agg.assign(**scenario)
        by_angle = aggregate(test, ['angle', 'method', 'config_id']).assign(**scenario)
        all_dev.append(dev)
        all_test.append(test)
        all_selection.append(selection)
        all_test_agg.append(test_agg)
        all_test_angle.append(by_angle)
        if not trace.empty:
            all_traces.append(trace)
        scenario_plot_dir = args.plots_dir / name
        scenario_plot_dir.mkdir(parents=True, exist_ok=True)
        plot_frontier(dev_agg, scenario_plot_dir / 'development_grid.png',
                      f'{name}: development grid (selection only)')
        plot_frontier(test_agg, scenario_plot_dir / 'heldout_tradeoff.png',
                      f'{name}: held-out accuracy/recovery')
        print(test_agg[['method', 'config_id', 'mean_steady',
                        'mean_restricted_recovery', 'success_rate',
                        'mean_post_error']].to_string(index=False), flush=True)

    pd.concat(all_dev, ignore_index=True).to_csv(args.results_dir/'development_trials.csv', index=False)
    pd.concat(all_selection, ignore_index=True).to_csv(args.results_dir/'development_selection.csv', index=False)
    pd.concat(all_test, ignore_index=True).to_csv(args.results_dir/'test_trials.csv', index=False)
    pd.concat(all_test_agg, ignore_index=True).to_csv(args.results_dir/'test_summary.csv', index=False)
    pd.concat(all_test_angle, ignore_index=True).to_csv(args.results_dir/'test_by_angle.csv', index=False)
    if all_traces:
        pd.concat(all_traces, ignore_index=True).to_csv(
            args.results_dir/'test_trajectories.csv', index=False)
    print('\nOutputs:', args.results_dir, 'and', args.plots_dir)


if __name__ == '__main__':
    main()
