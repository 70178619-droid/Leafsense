"""Build the sampled train/test manifest from all sources and extract DINOv2 features."""
import glob, io, json, time, sys
import numpy as np, pyarrow.parquet as pq, onnxruntime as ort
from PIL import Image

import os
RNG = np.random.default_rng(42)
RNG_M = np.random.default_rng(43)  # separate stream for mango so other plants' sampling is unchanged
ONLY = os.environ.get('ONLY')  # e.g. ONLY=Mango re-extracts one plant
TRAIN_CAP, TEST_CAP = 350, 100
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

PV_NAMES = ['Apple___Apple_scab','Apple___Black_rot','Apple___Cedar_apple_rust','Apple___healthy','Blueberry___healthy','Cherry_(including_sour)___Powdery_mildew','Cherry_(including_sour)___healthy','Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot','Corn_(maize)___Common_rust_','Corn_(maize)___Northern_Leaf_Blight','Corn_(maize)___healthy','Grape___Black_rot','Grape___Esca_(Black_Measles)','Grape___Leaf_blight_(Isariopsis_Leaf_Spot)','Grape___healthy','Orange___Haunglongbing_(Citrus_greening)','Peach___Bacterial_spot','Peach___healthy','Pepper,_bell___Bacterial_spot','Pepper,_bell___healthy','Potato___Early_blight','Potato___Late_blight','Potato___healthy','Raspberry___healthy','Soybean___healthy','Squash___Powdery_mildew','Strawberry___Leaf_scorch','Strawberry___healthy','Tomato___Bacterial_spot','Tomato___Early_blight','Tomato___Late_blight','Tomato___Leaf_Mold','Tomato___Septoria_leaf_spot','Tomato___Spider_mites Two-spotted_spider_mite','Tomato___Target_Spot','Tomato___Tomato_Yellow_Leaf_Curl_Virus','Tomato___Tomato_mosaic_virus','Tomato___healthy']
PLANT_FIX = {'Cherry_(including_sour)': 'Cherry', 'Corn_(maize)': 'Corn (Maize)', 'Pepper,_bell': 'Bell Pepper'}

def pv_class(n):
    p, d = n.split('___'); p = PLANT_FIX.get(p, p)
    d = d.replace('_', ' ').strip()
    d = {'healthy': 'Healthy', 'Cercospora leaf spot Gray leaf spot': 'Cercospora / Gray Leaf Spot',
         'Spider mites Two-spotted spider mite': 'Spider Mites', 'Haunglongbing (Citrus greening)': 'Huanglongbing (Citrus Greening)',
         'Esca (Black Measles)': 'Esca (Black Measles)', 'Leaf blight (Isariopsis Leaf Spot)': 'Leaf Blight (Isariopsis)',
         'Tomato Yellow Leaf Curl Virus': 'Yellow Leaf Curl Virus', 'Tomato mosaic virus': 'Mosaic Virus'}.get(d, d)
    return p, d[0].upper() + d[1:]

# entries: (plant, disease, source, file_glob, label_id, split_rule)
# split_rule: 'pv_train'/'pv_test' -> fixed split; 'own' -> column split; 'random' -> random 75/25
SRC = []
for i, n in enumerate(PV_NAMES):
    p, d = pv_class(n)
    SRC.append((p, d, 'PlantVillage', 'data/Plant-Diseases-PlantVillage-Dataset/data/train-*', i, 'train'))
    SRC.append((p, d, 'PlantVillage', 'data/Plant-Diseases-PlantVillage-Dataset/data/test-*', i, 'test'))
E = 'data/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification/data/*'
I = 'data/bread_wheat_wheat_nitrogen_deficiency_and_leaf_rust_classifi/data/*'
Y = 'data/bread_wheat_yellow_rust_19_wheat_classification/data/*'
SRC += [('Wheat', 'Healthy', 'Ethiopia', E, 0, 'random'), ('Wheat', 'Septoria Leaf Blotch', 'Ethiopia', E, 1, 'random'),
        ('Wheat', 'Stripe (Yellow) Rust', 'Ethiopia', E, 2, 'random'),
        ('Wheat', 'Healthy', 'IARI', I, 0, 'own'), ('Wheat', 'Nitrogen Deficiency', 'IARI', I, 1, 'own'), ('Wheat', 'Leaf (Brown) Rust', 'IARI', I, 2, 'own'),
        ('Wheat', 'Healthy', 'YellowRust19', Y, 0, 'random'), ('Wheat', 'Stripe (Yellow) Rust', 'YellowRust19', Y, 5, 'random'),
        ('Wheat', 'Stripe (Yellow) Rust', 'YellowRust19', Y, 3, 'random')]
R = 'data/rice_leaf_disease_classification/data/*'
for i, d in enumerate(['Bacterial Leaf Blight', 'Brown Spot', 'Healthy', 'Leaf Blast', 'Leaf Scald', 'Sheath Blight']):
    SRC.append(('Rice', d, 'Rice-AgML', R, i, 'random'))
C = 'data/cotton_leaf_disease_classification/raw/*'
for i, d in enumerate(['Alternaria Leaf Spot', 'Bacterial Blight', 'Fusarium Wilt', 'Healthy', 'Verticillium Wilt']):
    SRC.append(('Cotton', d, 'Cotton-AgML', C, i, 'random'))
# MangoLeafBD's published train/test split puts whole classes in one split (Sooty Mould has no train images), so re-split randomly
for i, d in enumerate(['Anthracnose', 'Bacterial Canker', 'Cutting Weevil', 'Die Back', 'Gall Midge', 'Healthy', 'Powdery Mildew', 'Sooty Mould']):
    SRC.append(('Mango', d, 'MangoLeafBD', 'data/mango-leaf-disease/data/*', i, 'random_m'))

classes = sorted({(p, d) for p, d, *_ in SRC})
cidx = {c: i for i, c in enumerate(classes)}

# ---- plan: for every file, which rows go to train/test
plan = {}  # file -> list of (row, class, split, source)
labels_cache = {}
def labels(f):
    if f not in labels_cache:
        cols = [c for c in pq.read_schema(f).names if c in ('label', 'split')]
        labels_cache[f] = pq.read_table(f, columns=cols).to_pandas()
    return labels_cache[f]

pool = {}  # (class, split) -> list of (file,row,source)
for p, d, src, g, lab, rule in SRC:
    for f in sorted(glob.glob(g)):
        df = labels(f)
        rows = np.where(df['label'].values == lab)[0]
        for r in rows:
            if rule in ('train', 'test'): sp = rule
            elif rule == 'own': sp = 'test' if df['split'].values[r] == 'test' else 'train'
            elif rule == 'random_m': sp = 'test' if RNG_M.random() < 0.25 else 'train'
            else: sp = 'test' if RNG.random() < 0.25 else 'train'
            pool.setdefault((cidx[(p, d)], sp), []).append((f, int(r), src))

for (c, sp), items in pool.items():
    cap = TRAIN_CAP if sp == 'train' else TEST_CAP
    # balance multiple sources within a class: shuffle and take cap
    sel = (RNG_M if classes[c][0] == 'Mango' else RNG).permutation(len(items))[:cap]
    for k in sel:
        f, r, src = items[k]
        plan.setdefault(f, []).append((r, c, sp, src))

if ONLY: plan = {f: [x for x in v if classes[x[1]][0] == ONLY] for f, v in plan.items()}; plan = {f: v for f, v in plan.items() if v}
total = sum(len(v) for v in plan.values())
print('classes', len(classes), 'images', total, flush=True)

sess = ort.InferenceSession('../model/dinov2-small-int8.onnx', providers=['CPUExecutionProvider'])

def prep(b):
    im = Image.open(io.BytesIO(b)).convert('RGB')
    w, h = im.size; s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BICUBIC)
    w, h = im.size; l, t = (w - 224) // 2, (h - 224) // 2
    a = (np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32) / 255 - MEAN) / STD
    return a.transpose(2, 0, 1)

X, Yc, S, SRCS = [], [], [], []
done, t0 = 0, time.time()
for f, items in plan.items():
    items.sort()
    rowset = {r: (c, sp, src) for r, c, sp, src in items}
    pf = pq.ParquetFile(f); off = 0
    batch, meta = [], []
    def flush():
        global done
        if not batch: return
        out = sess.run(None, {'pixel_values': np.stack(batch)})[0]
        feat = np.concatenate([out[:, 0], out[:, 1:].mean(1)], 1)
        X.append(feat.astype(np.float32));
        for c, sp, src in meta: Yc.append(c); S.append(sp); SRCS.append(src)
        done += len(batch); batch.clear(); meta.clear()
        el = time.time() - t0
        print(f'{done}/{total} {el/60:.1f}min eta {(total-done)*el/done/60:.1f}min', flush=True)
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        need = [r for r in range(off, off + n) if r in rowset]
        if need:
            col = pf.read_row_group(rg, columns=['image']).column('image').to_pylist()
            for r in need:
                try: batch.append(prep(col[r - off]['bytes'])); meta.append(rowset[r])
                except Exception as e: print('bad', f, r, e)
                if len(batch) == 32: flush()
        off += n
    flush()

np.savez_compressed(f'features_{ONLY.lower()}.npz' if ONLY else 'features.npz', X=np.concatenate(X), y=np.array(Yc), split=np.array(S), source=np.array(SRCS))
json.dump([{'plant': p, 'disease': d} for p, d in classes], open('classes.json', 'w'), indent=1)
print('DONE', time.time() - t0)
