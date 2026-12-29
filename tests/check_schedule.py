"""Exercise scheduled simulation tests and independent snapshot cadence."""
import json
from pathlib import Path
import tempfile
import torch
from check_simulation_cache import CURRENT, fixture, simulate

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    fixture(root)
    selective = {'tests': {
        'closed': {'target': {'every': 1}, 'full': {'final': True}},
        'open': {'predictions': {'rounds': [0]}, 'hierarchy': {'rounds': [2]},
                 'classification': {'rounds': [3]}, 'ranking': {'final': True}}},
        'snapshots': {'every': 1}}
    dense = {'tests': {name: {'full': {'every': 1}} for name in ('closed', 'open')},
             'snapshots': {'every': 1}}
    # A custom plan takes precedence over even an all-round legacy setting.
    import os
    os.environ['SNAP_ROUNDS'] = '0,1,2,3,4'
    for label, plan in [('selective',selective), ('dense',dense)]:
        path = root/(label+'.json')
        path.write_text(json.dumps(plan))
        simulate(root, CURRENT, root/label, 'uncertainty_sampling', plan=path)
    simulate(root, CURRENT, root/'auto', 'uncertainty_sampling', plan='auto')
    sparse = dict(selective, snapshots={'rounds': [2]})
    path = root/'sparse.json'
    path.write_text(json.dumps(sparse))
    simulate(root, CURRENT, root/'sparse', 'uncertainty_sampling', plan=path)
    for filename in ('CLEAN_round.pth', 'labeled_ids.json'):
        assert list((root/'sparse').rglob(filename)) == [root/'sparse'/'round_2'/filename]
    def read(d, name):
        return json.loads((d/(name+'_metrics.json')).read_text())
    for i in range(5):
        a,b = [root/tag/f'round_{i}' for tag in ['selective','dense']]
        if i:
            assert (a/'oracle.json').read_bytes()==(b/'oracle.json').read_bytes()
        assert (a/'labeled_ids.json').read_bytes()==(b/'labeled_ids.json').read_bytes()
        states = [torch.load(d/'CLEAN_round.pth',map_location='cpu',weights_only=True) for d in [a,b]]
        assert all(torch.equal(v, states[1][k]) for k,v in states[0].items())
        assert (a/'closed_maxsep.csv').read_bytes()==(b/'closed_maxsep.csv').read_bytes()
        assert (a/'open_maxsep.csv').exists() == (i!=1)
        if i<2:
            assert not (a/'open_metrics.json').exists()
        else:
            metrics = read(a,'open')
            keys = {2:{'h-precision','h-recall','h-f1-score'},
                    3:{'accuracy','balanced-accuracy','precision','recall','f1-score'},
                    4:{'auc','prc'}}[i]
            assert set(metrics)==keys
            assert all(read(b,'open')[k]==v for k,v in metrics.items())
        metrics = read(a,'closed')
        auto = root/'auto'/f'round_{i}'
        assert (auto/'CLEAN_round.pth').is_file()
        assert (auto/'labeled_ids.json').read_bytes() == (a/'labeled_ids.json').read_bytes()
        for split in ['closed','open']:
            preset = read(auto, split)
            assert preset.pop('target')['ec'] == '1.1.1.1'
            assert preset == (read(b, split) if i in (0, 4) else {})
        assert metrics.pop('target')['ec']=='1.1.1.1'
        assert metrics==(read(b,'closed') if i==4 else {})
    assert not (root/'selective'/'open_metrics.json').exists()
    print('PASS selective vs dense schedules, every checkpoint and every query')
