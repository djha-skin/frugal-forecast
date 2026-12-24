#!/usr/bin/env python3
"""Bounded large-lineage exploration of weekly sunspot forecasts."""
import argparse, fcntl, hashlib, json, resource, signal, time
from pathlib import Path

import benchmark as b
import evolve_sunspots as e
import growth_sunspots as g
import numpy as np
from ratchet import forward

WIDTH = 16
MIN_PARAMS = 150
MAX_PARAMS = 200
VERSION = 1


def clean_data(path):
    data, digest, origins, targets, dates = g.weekly_data(path)
    x, labels, tr, dev, actual, mu, sd = data
    dev = dev[dates[origins[dev]] >= np.datetime64('2000-01-01')]
    assert dates[targets[tr]].max() <= dates[origins[dev]].min()
    return (x, labels, tr, dev, actual, mu, sd), digest


def score(model, data, ids):
    x, _, _, _, actual, mu, sd = data
    pred, _ = forward(x[ids], model[0])
    return b.rmse(actual[ids], np.maximum(pred * sd + mu, 0))


def parameter_count(model):
    p, mask = model
    return int(mask.sum()) + 3 * len(p[2]) + 1


def resize_mask(model, rng, target):
    """Adjust edge count with zero-initialized new weights."""
    p, mask = model
    wanted = target - 3 * len(p[2]) - 1
    if not 0 <= wanted <= mask.size:
        raise ValueError('impossible parameter target')
    delta = wanted - int(mask.sum())
    if delta:
        candidates = np.flatnonzero((~mask if delta > 0 else mask).ravel())
        ids = rng.choice(candidates, abs(delta), replace=False)
        mask.flat[ids] = delta > 0
        p[1].flat[ids] = 0
    return model


def grow(model, rng, target):
    """Expand the frozen parent without changing its forecasts at initialization."""
    old, old_mask = model
    n = len(old[2])
    p, mask = e.new_model(rng, WIDTH)
    p[0][:, :n] = old[0]
    p[2][:n] = old[2]
    p[3][:n] = old[3]
    p[3][n:] = 0.
    p[4][:] = old[4]
    p[1][:] = 0.
    p[1][:n, :n] = old[1]
    mask[:] = False
    mask[:n, :n] = old_mask
    resize_mask((p, mask), rng, target)
    # New neurons may receive input without influencing the old network yet.
    p[1][:, n:] = rng.normal(0., .1, (WIDTH, WIDTH-n)) * mask[:, n:]
    return p, mask


def fresh(rng, target):
    model = e.new_model(rng, WIDTH)
    resize_mask(model, rng, target)
    p, mask = model
    p[1][:] = rng.normal(0., .1, mask.shape) * mask
    return model


def mutate(model, rng, disruptive=False):
    p, mask = e.copy_model(model)
    # Keep the larger lineage in its own capacity bracket.
    flips = int(rng.integers(12, 25)) if disruptive else int(rng.integers(1, 4))
    for _ in range(flips):
        i, j = rng.integers(WIDTH, size=2)
        mask[i, j] = not mask[i, j]
        p[1][i, j] = rng.normal(0., .1) if mask[i, j] else 0.
    for a in p:
        a += rng.normal(0., .025, a.shape) * (rng.random(a.shape) < .25)
    p[1] *= mask
    resize_mask((p, mask), rng, int(np.clip(parameter_count((p, mask)), MIN_PARAMS, MAX_PARAMS)))
    return p, mask


def select(pop, child, capacity):
    """Raw-error elitism plus distinct connectivity; independent of small champion."""
    result = []
    seen = set()
    for c in sorted(pop + [child], key=e.rank):
        key = g.topology_key(c)
        if key not in seen:
            result.append(c)
            seen.add(key)
        if len(result) == capacity:
            break
    return result


def run(a):
    e.STOP = False
    signal.signal(signal.SIGTERM, e.stop)
    signal.signal(signal.SIGINT, e.stop)
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data, digest = clean_data(b.ROOT/'data/sunspots-daily.csv')
        x, y, tr, dev, actual, mu, sd = data
        source_raw = a.source.read_bytes()
        source = json.loads(source_raw)
        if source['config']['digest'] != digest or source['config']['dataset'] != 'weekly':
            raise ValueError('source checkpoint data mismatch')
        frozen = e.unpack(source['champion'])
        baseline = score(frozen, data, dev)
        ridge = b.regression(x[tr], y[tr], 1.)
        stats = dict(frozen_dev_rmse=baseline, ridge_dev_rmse=b.rmse(actual[dev],
                     np.maximum(b.apply_reg(x[dev], ridge)*sd+mu, 0)),
                     train_examples=len(tr), dev_examples=len(dev))
        config = dict(version=VERSION, digest=digest, source_sha256=hashlib.sha256(source_raw).hexdigest(),
                      seed=a.seed, population=a.population, epochs=a.epochs, patience=a.patience)
        rng = np.random.default_rng(a.seed)
        path = a.run/'checkpoint.json'
        if path.exists():
            state = json.loads(path.read_text())
            if state['config'] != config:
                raise ValueError('incompatible run')
            rng.bit_generator.state = state['rng']
        else:
            state = dict(config=config, population=[], evaluated=0, total_epochs=0,
                         train_seconds=0., history=[])
        start = time.monotonic()
        previous = state['train_seconds']
        stop_at = state['evaluated'] + a.trials
        def publish():
            champion = state['population'][0] if state['population'] else None
            result = dict(**stats, evaluated=state['evaluated'], total_epochs=state['total_epochs'],
                          train_seconds=state['train_seconds'], peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                          data_sha256=digest, population_parameters=[g.params(c) for c in state['population']],
                          population_scores=[c['score'] for c in state['population']], history=state['history'])
            if champion:
                result.update(best_large_dev_rmse=champion['score'], champion_parameters=g.params(champion),
                              champion_nodes=e.complexity(champion)[0], champion_edges=e.complexity(champion)[1])
            e.atomic(a.run/'progress.json', result)
        print('Frozen champion %.6f; ridge %.6f; %d corrected dev examples' %
              (baseline, stats['ridge_dev_rmse'], len(dev)), flush=True)
        publish()
        while state['evaluated'] < stop_at and not e.STOP and time.monotonic()-start < a.seconds:
            i = state['evaluated']
            if i < 3:
                model, move = grow(frozen, rng, [150, 175, 200][i]), 'expanded'
            elif i % 6 == 3:
                model, move = fresh(rng, int(rng.integers(MIN_PARAMS, MAX_PARAMS+1))), 'fresh'
            else:
                pop = state['population']
                parent = min((pop[j] for j in rng.integers(len(pop), size=2)), key=e.rank)
                model, move = mutate(e.unpack(parent), rng, i%6==5), ('rewire' if i%6==5 else 'mutate')
            assert MIN_PARAMS <= parameter_count(model) <= MAX_PARAMS
            result = e.learn(model, data, rng, a.epochs, a.patience)
            if result is None:
                break
            dev_score, epochs, loss = result
            child = e.packed(model, dev_score, epochs, loss, move)
            state['population'] = select(state['population'], child, a.population)
            state['evaluated'] += 1
            state['total_epochs'] += epochs
            state['train_seconds'] = previous + time.monotonic()-start
            state['rng'] = rng.bit_generator.state
            best = state['population'][0]
            state['history'].append(dict(trial=state['evaluated'], move=move, child_dev_rmse=dev_score,
                 child_parameters=g.params(child), best_large_dev_rmse=best['score'],
                 champion_parameters=g.params(best), train_seconds=state['train_seconds']))
            e.atomic(path, state)
            publish()
            print(f"trial {i+1}: {move} {g.params(child)} params score {dev_score:.6f}; best {best['score']:.6f} ({g.params(best)} params)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--seed', type=int, default=20261224)
    p.add_argument('--population', type=int, default=4, choices=range(2, 9))
    p.add_argument('--epochs', type=int, default=180)
    p.add_argument('--patience', type=int, default=40)
    p.add_argument('--seconds', type=float, default=3600)
    p.add_argument('--trials', type=int, default=1000)
    a = p.parse_args()
    if min(a.epochs,a.patience,a.seconds,a.trials) <= 0:
        p.error('positive budgets required')
    run(a)


if __name__ == '__main__':
    main()
