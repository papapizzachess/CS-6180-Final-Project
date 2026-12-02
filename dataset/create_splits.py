import argparse
import csv
import random
from pathlib import Path
from collections import Counter


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def build(inventory, annotations, seed):
    rng = random.Random(seed)
    index = {r['sample_id']: r for r in inventory}
    if len(index) != len(inventory):
        raise ValueError('Duplicate inventory IDs')
    seen = set()
    pools = {'train': [], 'test': []}
    for a in annotations:
        sid = a['sample_id']
        if sid in seen:
            raise ValueError(f'Duplicate annotation: {sid}')
        seen.add(sid)
        r = index[sid]
        if any(a[k] != r[k] for k in ('split', 'filename')):
            raise ValueError(f'Annotation mismatch: {sid}')
        if r['valid'] != '1':
            continue
        if a['occluded'] != 'no':
            raise ValueError(f'Unexpected occlusion label: {sid}')
        pools[r['split']].append({**r, **a})
    results = {}
    for split, prefix, n, p in [('train', 'dev', 10, 10), ('test', 'test', 50, 100)]:
        pool = sorted(pools[split], key=lambda r: r['sample_id'])
        rows = []
        def make(src, tgt, paired, i):
            return dict(case_id=f'{prefix}_{"paired" if paired else "unpaired"}_{i:04d}', split=split,
                        person_id=src['sample_id'], target_id=tgt['sample_id'],
                        person_image=src['person_image'], source_cloth=src['cloth_image'],
                        target_cloth=tgt['cloth_image'], target_cloth_mask=tgt['cloth_mask'],
                        parse_image=src['parse_image'], pose_json=src['pose_json'],
                        source_sleeve=src['person_sleeve'], target_sleeve=tgt['cloth_sleeve'],
                        category='paired' if paired else f'{src["person_sleeve"]}_to_{tgt["cloth_sleeve"]}',
                        paired=int(paired), occluded=src['occluded'])
        for source in ('short', 'long'):
            persons = rng.sample([r for r in pool if r['person_sleeve'] == source], n)
            for target in ('short', 'long'):
                garments = [r for r in pool if r['cloth_sleeve'] == target]
                # Randomized bipartite matching: unique target per category, no self-pair.
                match = {}
                options = {}
                for src in persons:
                    candidates = [r['sample_id'] for r in garments if r['cloth_image'] != src['cloth_image']]
                    rng.shuffle(candidates)
                    options[src['sample_id']] = candidates
                def assign(sid, visited):
                    for tid in options[sid]:
                        if tid in visited:
                            continue
                        visited.add(tid)
                        if tid not in match or assign(match[tid], visited):
                            match[tid] = sid
                            return True
                    return False
                for src in persons:
                    if not assign(src['sample_id'], set()):
                        raise ValueError(f'Insufficient distinct targets: {split} {source}->{target}')
                targets = {sid: tid for tid, sid in match.items()}
                by_id = {r['sample_id']: r for r in garments}
                for src in persons:
                    rows.append(make(src, by_id[targets[src['sample_id']]], False, len(rows)+1))
        assert len({(r['person_image'], r['target_cloth']) for r in rows}) == len(rows)
        results[f'{prefix}_unpaired.csv'] = rows
        # Paired reconstruction includes all sleeve types, sampled from annotated originals.
        paired = rng.sample(pool, p)
        results[f'{prefix}_paired.csv'] = [make(r, r, True, i) for i, r in enumerate(paired, 1)]
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inventory', type=Path, default=Path('annotations/dataset_inventory.csv'))
    parser.add_argument('--annotations', type=Path, default=Path('annotations/garment_annotations.csv'))
    parser.add_argument('--output', type=Path, default=Path('splits'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    results = build(read(args.inventory), read(args.annotations), args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        path = args.output / name
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'{path}: {len(rows)} cases; {dict(Counter(r["category"] for r in rows))}')

if __name__ == '__main__':
    main()
