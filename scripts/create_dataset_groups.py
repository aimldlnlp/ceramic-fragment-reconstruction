"""Create the fixed group split before authoring assets or making observations."""
import json
from pathlib import Path


if __name__ == '__main__':
    out = Path('outputs/compatibility_study')
    out.mkdir(parents=True,exist_ok=True)
    groups = []
    for index in range(24):
        split = 'train' if index < 14 else 'validation' if index < 19 else 'test'
        groups.append(dict(group=f'plate_pilot_{index:02d}',seed=5000+index,split=split,
                           count=5+index%3,symmetric=index in (4,15,21),
                           case=('nominal','missing','distractor','nominal')[index%4]))
    with (out/'groups.json').open('x',encoding='utf8') as stream:
        json.dump(groups,stream,indent=2)
