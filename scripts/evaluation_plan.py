"""Optional, per-split evaluation schedules for the simulation loop."""
import json
import os
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

GROUPS = {'full', 'predictions', 'target', 'classification', 'ranking', 'hierarchy'}


def validate_rule(rule):
    if not isinstance(rule, dict) or not rule or set(rule) - {'every', 'rounds', 'final'}:
        raise ValueError('Schedules accept every, rounds and final')
    if 'every' in rule and (type(rule['every']) is not int or rule['every'] < 1):
        raise ValueError('every must be a positive integer')
    rounds = rule.get('rounds', [])
    if not isinstance(rounds, list) or any(type(r) is not int or r < 0 for r in rounds):
        raise ValueError('rounds must be a list of nonnegative integers')
    if type(rule.get('final', False)) is not bool:
        raise ValueError('final must be true or false')


def load_plan(filename, paths, target):
    names = [Path(p).name.split('.csv')[0] for p in paths or []]
    if filename == 'auto':
        tests = {}
        for name in names:
            tests[name] = {'full': {'rounds': [0], 'final': True}}
            if target:
                tests[name]['target'] = {'every': 1}
            else:
                tests[name]['classification'] = {'every': 10}
        plan = {'snapshots': {'every': 1}, 'tests': tests}
    else:
        plan = json.loads(Path(filename).read_text())
    if not isinstance(plan, dict) or not plan or set(plan) - {'tests', 'snapshots'}:
        raise ValueError('Expected a JSON object with tests or snapshots')
    if len(names) != len(set(names)):
        raise ValueError('Test file stems must be unique')
    tests = plan.get('tests', {})
    if not isinstance(tests, dict) or set(tests) != set(names):
        raise ValueError('List every --test_data_path stem exactly once in tests')
    for name, groups in tests.items():
        if not isinstance(groups, dict) or not groups or set(groups) - GROUPS:
            raise ValueError(f'Invalid groups for {name}. Choose from {sorted(GROUPS)}')
        if 'target' in groups and not target:
            raise ValueError('Target metrics require --target_ec')
        for rule in groups.values():
            validate_rule(rule)
    if 'snapshots' in plan:
        validate_rule(plan['snapshots'])
    return plan


def due(rule, round_id, final):
    return (round_id in rule.get('rounds', []) or
            (rule.get('final', False) and final) or
            ('every' in rule and round_id % rule['every'] == 0))


def save_snapshot(plan, round_id, final, folder, model, pool):
    """Use the original SNAP_ROUNDS policy only when no explicit plan is active."""
    if plan is None:
        rounds = os.environ.get('SNAP_ROUNDS', '0,10,20,40').split(',')
        if not final and round_id not in {int(s) for s in rounds if s.strip().isdigit()}:
            return
    elif not due(plan.get('snapshots', {}), round_id, final):
        return

    try:
        inner = getattr(model, 'model', model)
        torch.save(inner.state_dict(), os.path.join(folder, 'CLEAN_round.pth'))
        if plan is not None:
            ids = [pool.query_dataset.full_list[i] for i in pool.labeled_indices]
            (Path(folder) / 'labeled_ids.json').write_text(json.dumps(ids))
        print(f'[ckpt] round {round_id} snapshot -> {folder}/CLEAN_round.pth', flush=True)
    except Exception as exc:
        if plan is not None:
            raise
        # Preserve the best-effort behavior of legacy simulations.
        print(f'[ckpt] round {round_id} snapshot failed: {exc}', flush=True)


def groups_for(plan, name, round_id, final):
    groups = {k for k, rule in plan['tests'][name].items() if due(rule, round_id, final)}
    if 'full' in groups:
        groups.update({'classification', 'ranking', 'hierarchy'})
    return groups


@contextmanager
def evaluation_context(model):
    """Legacy inference reseeds global RNGs. Keep evaluation out of acquisition."""
    state = random.getstate(), np.random.get_state(), os.environ.get('PYTHONHASHSEED')
    flags = torch.backends.cudnn.deterministic
    modes = [(module, module.training) for module in model.modules()]
    try:
        with torch.random.fork_rng(), torch.no_grad():
            model.eval()
            yield
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        if state[2] is None:
            os.environ.pop('PYTHONHASHSEED', None)
        else:
            os.environ['PYTHONHASHSEED'] = state[2]
        torch.backends.cudnn.deterministic = flags
        for module, training in modes:
            module.training = training


def target_metrics(truth, predicted, target):
    tp = fp = fn = 0
    for actual, calls in zip(truth, predicted):
        yes = target in actual
        called = target in calls
        tp += int(yes and called)
        fp += int(not yes and called)
        fn += int(yes and not called)
    return dict(ec=target, tp=tp, fp=fp, fn=fn, tn=len(truth)-tp-fp-fn,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if tp+fn else None)


def evaluate(groups, target, model, ref, test, folder, emb_dir, format_esm,
             inference, maxsep, model_name):
    """One prediction pass per split. Reuse the existing CLEAN metric definitions."""
    from clean_app.src.CLEAN.infer import infer_maxsep, infer_pvalue
    from clean_app.src.CLEAN.evaluate import (get_pred_labels, get_true_labels,
                                              get_pred_probs, get_eval_metrics)
    from hiclass.metrics import precision, recall, f1
    from utils import convert_string_to_list, save_metrics
    ref_path, ref_name, ref_tensor = ref
    name, path, _ = test
    infer = infer_maxsep if maxsep else infer_pvalue
    with evaluation_context(model):
        infer(ref_name, name, model=model, train_path=ref_path, test_path=path,
              out_dir=folder, train_emb=ref_tensor, emb_out_dir=emb_dir,
              model_name=model_name, _format_esm=format_esm, report_metrics=False,
              **({'inference': inference} if maxsep else {}))
        if groups == {'predictions'}:
            return
        base = os.path.join(folder, name)
        kind = '_maxsep' if maxsep else '_pvalue'
        truth, labels = get_true_labels(os.path.join(path, name))
        predicted = get_pred_labels(base, pred_type=kind)
        if len(truth) != len(predicted):
            raise ValueError(f'Prediction count mismatch for {name}')
        result = {}
        if 'target' in groups:
            result['target'] = target_metrics(truth, predicted, target)
        if groups & {'classification', 'ranking'}:
            probs = get_pred_probs(base, pred_type=kind) if 'ranking' in groups else None
            values = get_eval_metrics(predicted, probs, truth, labels, groups=groups)
            names = ['precision', 'recall', 'f1-score', 'auc', 'prc', 'accuracy', 'balanced-accuracy']
            result.update({k: v for k, v in zip(names, values) if v is not None})
        if 'hierarchy' in groups:
            actual = [convert_string_to_list(v[0]) for v in truth]
            calls = [convert_string_to_list(v[0]) for v in predicted]
            result.update({'h-precision': precision(actual, calls), 'h-recall': recall(actual, calls),
                           'h-f1-score': f1(actual, calls)})
        save_metrics(result, base + '_metrics.json')
