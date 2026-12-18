import io, json, os, numpy as np, pyarrow.parquet as pq
from PIL import Image
src = open('extract.py').read().split("sess = ort.InferenceSession")[0]
g = {}; exec(src, g)
plan, classes = g['plan'], g['classes']
tc = lambda s: ' '.join(w if (w in {'of','and','or'} or w.startswith('(') or w == '/') else w[0].upper()+w[1:] for w in s.split())
rng = np.random.default_rng(7)
# test items per plant (prefer a diseased example, PlantVillage first source)
by_plant = {}
for f, items in plan.items():
    for r, c, sp, s in items:
        if sp == 'test': by_plant.setdefault(classes[c][0], []).append((f, r, c, s))
want = []
for p in sorted(by_plant):
    its = by_plant[p]; dis = [x for x in its if classes[x[2]][1].lower() != 'healthy'] or its
    want.append(dis[rng.integers(len(dis))])
# a few extra healthy examples
for p in ['Tomato', 'Rice']:
    h = [x for x in by_plant[p] if classes[x[2]][1].lower() == 'healthy']; want.append(h[rng.integers(len(h))])
os.makedirs('../samples', exist_ok=True); out = []
for k, (f, r, c, s) in enumerate(want):
    pf = pq.ParquetFile(f); off = 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        if off <= r < off + n:
            b = pf.read_row_group(rg, columns=['image']).column('image')[r - off].as_py()['bytes']; break
        off += n
    im = Image.open(io.BytesIO(b)).convert('RGB'); w, h = im.size; sc = 320 / min(w, h)
    if sc < 1: im = im.resize((round(w * sc), round(h * sc)), Image.BICUBIC)
    name = f"{k:02d}-{classes[c][0].split()[0].lower()}.jpg"; im.save('../samples/' + name, quality=88)
    out.append(dict(file=name, plant=classes[c][0], disease=tc(classes[c][1]), source=s))
json.dump(out, open('../samples/samples.json', 'w'), indent=1); print(out)
