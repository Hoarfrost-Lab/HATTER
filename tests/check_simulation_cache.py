"""Run real driver.py in isolated processes on synthetic precomputed embeddings.

Usage: python tests/check_simulation_cache.py [path-to-unmodified-scripts]
With no argument, compare zero cache to the current default.
"""
from pathlib import Path
import os, pickle, subprocess, sys, tempfile, time
import torch

CURRENT = Path(__file__).resolve().parents[1] / 'scripts'
ORIGINAL = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else CURRENT


def fixture(root):
    torch.manual_seed(151)
    (root/'esm_data').mkdir()
    (root/'distance_map').mkdir()
    centers = torch.randn(16, 64)
    for name, size in [('train', 12), ('pool', 80), ('closed', 20), ('open', 8)]:
        ids, vectors = [], []
        ecs = {}
        with (root/(name+'.csv')).open('w') as fh:
            print('Entry\tEC number\tSequence', file=fh)
            for j in range(int(name == 'train'), 16):
                ec = f'1.1.1.{j+1}'
                ecs[ec] = j
                for i in range(size):
                    accession = f'{name}_{j}_{i}'
                    vec = centers[j] + .4*torch.randn(64)
                    ids.append(accession)
                    vectors.append(vec)
                    print(accession, ec, 'X'*10, sep='\t', file=fh)
                    pt = root/'esm_data'/(accession+'.pt')
                    torch.save(vec, pt)
                    if name == 'pool':
                        os.link(pt, pt.with_name(accession+'_1.pt'))
        dist = {a: {b: abs(ecs[a]-ecs[b]) for b in ecs} for a in ecs}
        if name in ('train', 'pool'):
            for suffix, obj in [('ids', ids), ('emb', torch.stack(vectors)), ('dist', dist)]:
                with (root/'distance_map'/(name+'_'+suffix+'.pkl')).open('wb') as f:
                    pickle.dump(obj, f)


def simulate(root, scripts, output, strategy, disable=False, plan=None):
    args = [sys.executable, str(scripts/'driver.py'), '--mode', 'simulation',
            '--active_type', strategy, '--input_size', '64', '--hidden_size', '32',
            '--output_embedding_size', '16', '--embedding_type', 'esmc',
            '--precomputed', '--train_csv_path', str(root/'train.csv'),
            '--pool_csv_path', str(root/'pool.csv'), '--save_path', str(output),
            '--test_data_path', str(root/'closed.csv'), str(root/'open.csv'),
            '--acquisition_space', 'distance', '--reference_set', 'train_plus_acquired',
            '--filter_ref', 'row', '--target_ec', '1.1.1.1', '--n_seed_target', '3',
            '--seed', '1234', '--num_queries', '4', '--num_instances', '8']
    if plan is not None:
        args.extend(['--eval_plan', str(plan)])
    if disable:
        args.extend(['--embedding_cache_mib', '0'])
    env = dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CUBLAS_WORKSPACE_CONFIG=':4096:8')
    # The normal CUDA scatter reduction is order-dependent. Use the same
    # deterministic kernels for both subprocesses when checking exact output.
    if torch.cuda.is_available() and os.getenv('HATTER_TEST_NATIVE_CUDA') != '1':
        args[1:1] = ['-c', 'import os,sys,torch,runpy;sys.argv=sys.argv[1:];'
                     'sys.path.insert(0,os.path.dirname(sys.argv[0]));'
                     'torch.use_deterministic_algorithms(True);'
                     'runpy.run_path(sys.argv[0],run_name="__main__")']
    start = time.perf_counter()
    proc = subprocess.run(args, cwd=root, env=env, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-1500:] + proc.stderr[-2500:])
    print(output.name, 'seconds including startup', round(time.perf_counter()-start, 3), flush=True)


def compare(left, right):
    def files(d):
        return {f.relative_to(d) for f in d.rglob('*') if f.is_file()}
    outputs = files(left)
    assert outputs == files(right)
    assert 'CLEAN_final.pth' in map(str, outputs)
    for i in range(1, 5):
        assert Path(f'round_{i}/oracle.json') in outputs
        for name in ('open', 'closed'):
            assert Path(f'round_{i}/{name}_maxsep.csv') in outputs
    for rel in outputs:
        if rel.suffix == '.pth':
            a,b = [torch.load(d/rel, map_location='cpu', weights_only=True) for d in (left,right)]
            assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a), rel
        else:
            assert (left/rel).read_bytes()==(right/rel).read_bytes(), rel
    print('PASS',left.name,len(outputs),'outputs',flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        fixture(root)
        for strategy in ('uncertainty_sampling','random_sampling','typiclust'):
            left, right = root/(strategy+'_baseline'), root/(strategy+'_cache')
            simulate(root, ORIGINAL, left, strategy, disable=ORIGINAL == CURRENT)
            simulate(root, CURRENT, right, strategy)
            compare(left, right)
