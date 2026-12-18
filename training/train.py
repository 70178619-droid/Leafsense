"""Train the classification head on DINOv2 features, evaluate, export for the web app."""
import json, re, numpy as np, time
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from kb import KB

SMALL = {'of', 'and', 'or'}
def tc(s): return ' '.join(w if (w in SMALL or w.startswith('(') or w == '/') else w[0].upper() + w[1:] for w in s.split())

d = np.load('features.npz'); X, y, sp, src = d['X'], d['y'], d['split'], d['source']
import os
if os.path.exists('features_mango.npz'):  # the original run re-extracted mango separately (ONLY=Mango python extract.py)
    keep = src != 'MangoLeafBD'; m = np.load('features_mango.npz')
    X, y, sp, src = (np.concatenate([a[keep], b]) for a, b in ((X, m['X']), (y, m['y']), (sp, m['split']), (src, m['source'])))
classes = [{'plant': c['plant'], 'disease': tc(c['disease'])} for c in json.load(open('classes.json'))]
for c in classes: assert f"{c['plant']}|{c['disease']}" in KB, c
plants = sorted({c['plant'] for c in classes}); pidx = np.array([plants.index(c['plant']) for c in classes])
tr, te = sp == 'train', sp == 'test'
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
Z = (X - mu) / sd
res = {'n_train': int(tr.sum()), 'n_test': int(te.sum()), 'n_classes': len(classes), 'n_plants': len(plants)}

# --- choose C on a validation split carved from train
rng = np.random.default_rng(0); idx = np.where(tr)[0]; rng.shuffle(idx)
va, trn = idx[:len(idx) // 5], idx[len(idx) // 5:]
sweep = {}
for C in [0.01, 0.03, 0.1, 0.3]:
    m = LogisticRegression(C=C, max_iter=2000).fit(Z[trn], y[trn]); sweep[C] = accuracy_score(y[va], m.predict(Z[va])); print('C', C, sweep[C], flush=True)
bestC = max(sweep, key=sweep.get); res['C_sweep'] = sweep; res['C'] = bestC
t = time.time(); clf = LogisticRegression(C=bestC, max_iter=3000).fit(Z[tr], y[tr]); res['train_seconds'] = round(time.time() - t, 1)

P = clf.predict_proba(Z[te]); yt = y[te]; pred = P.argmax(1)
res['top1'] = accuracy_score(yt, pred); res['top3'] = float(np.mean([yt[i] in np.argsort(-P[i])[:3] for i in range(len(yt))]))
res['macro_f1'] = f1_score(yt, pred, average='macro'); res['train_acc'] = accuracy_score(y[tr], clf.predict(Z[tr]))
# plant id = sum of class probs per plant
PP = np.zeros((len(P), len(plants)))
for k in range(len(classes)): PP[:, pidx[k]] += P[:, k]
res['plant_id_acc'] = accuracy_score(pidx[yt], PP.argmax(1))
# disease accuracy when plant is known (masked)
Pm = P.copy(); Pm[pidx[None, :] != pidx[yt][:, None]] = 0; res['known_plant_acc'] = accuracy_score(yt, Pm.argmax(1))
# per plant
res['per_plant'] = {}
for p in plants:
    m = pidx[yt] == plants.index(p)
    res['per_plant'][p] = dict(n=int(m.sum()), classes=int((pidx == plants.index(p)).sum()), acc=accuracy_score(yt[m], pred[m]), known_acc=accuracy_score(yt[m], Pm[m].argmax(1)), plant_id=accuracy_score(pidx[yt[m]], PP[m].argmax(1)))
res['per_source'] = {s: dict(n=int((src[te] == s).sum()), acc=accuracy_score(yt[src[te] == s], pred[src[te] == s])) for s in np.unique(src[te])}
rep = classification_report(yt, pred, output_dict=True, zero_division=0)
res['per_class'] = [dict(plant=c['plant'], disease=c['disease'], n_train=int((y[tr] == k).sum()), n_test=int((yt == k).sum()), precision=rep[str(k)]['precision'], recall=rep[str(k)]['recall'], f1=rep[str(k)]['f1-score']) for k, c in enumerate(classes)]

# baselines for the report
knn = KNeighborsClassifier(5, metric='cosine').fit(X[tr], y[tr]); res['baseline_knn5'] = accuracy_score(yt, knn.predict(X[te]))
Zc = Z[:, :384]; res['baseline_cls_only'] = accuracy_score(yt, LogisticRegression(C=bestC, max_iter=2000).fit(Zc[tr], y[tr]).predict(Zc[te]))
# learning curve
lc = {}
for n in [25, 50, 100, 200, 350]:
    sel = np.concatenate([np.where(tr & (y == k))[0][:n] for k in range(len(classes))])
    lc[n] = accuracy_score(yt, LogisticRegression(C=bestC, max_iter=2000).fit(Z[sel], y[sel]).predict(Z[te])); print('lc', n, lc[n], flush=True)
res['learning_curve'] = lc

# --- out-of-scope check: cosine similarity to class prototypes
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
proto = np.stack([Xn[tr & (y == k)].mean(0) for k in range(len(classes))]); proto /= np.linalg.norm(proto, axis=1, keepdims=True)
sim_te = (Xn[te] @ proto.T).max(1)
res['ood_threshold'] = float(np.percentile(sim_te, 1)); res['ood_sim_test_pct'] = {p: float(np.percentile(sim_te, p)) for p in (1, 5, 50)}
# confidence calibration
conf = P.max(1); res['conf_bins'] = []
for lo, hi in [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]:
    m = (conf >= lo) & (conf < hi); res['conf_bins'].append(dict(range=f'{lo:.1f}-{min(hi,1):.1f}', share=float(m.mean()), acc=float((pred[m] == yt[m]).mean()) if m.any() else None))
json.dump(res, open('../results/results.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k not in ('per_class',)}, indent=1, default=float))

# --- figures
import os; os.makedirs('../results/figs', exist_ok=True)
cm = confusion_matrix(yt, pred, labels=range(len(classes))); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(15, 15)); ax.imshow(cmn, cmap='Greens', vmin=0, vmax=1)
lab = [f"{c['plant']}: {c['disease']}" for c in classes]
ax.set_xticks(range(len(lab))); ax.set_yticks(range(len(lab))); ax.set_xticklabels(lab, rotation=90, fontsize=6.5); ax.set_yticklabels(lab, fontsize=6.5)
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title('Normalised confusion matrix (test set, 62 classes)')
for b in np.where(np.diff(pidx))[0]: ax.axhline(b + .5, color='#999', lw=.4); ax.axvline(b + .5, color='#999', lw=.4)
plt.tight_layout(); plt.savefig('../results/figs/confusion_matrix.png', dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(8, 5)); pp = res['per_plant']
order = sorted(plants, key=lambda p: pp[p]['acc'])
ax.barh(order, [pp[p]['acc'] * 100 for p in order], color='#2f7d4f'); ax.set_xlim(min(80, min(pp[p]['acc'] * 100 for p in plants) - 5), 100)
for i, p in enumerate(order): ax.text(pp[p]['acc'] * 100 + .2, i, f"{pp[p]['acc']*100:.1f}%", va='center', fontsize=8)
ax.set_xlabel('Disease accuracy on test set (%)'); ax.set_title('Accuracy by plant'); plt.tight_layout(); plt.savefig('../results/figs/per_plant.png', dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(6, 4)); ks = list(lc); ax.plot(ks, [lc[k] * 100 for k in ks], 'o-', color='#2f7d4f')
ax.set_xlabel('Training images per class'); ax.set_ylabel('Test accuracy (%)'); ax.set_title('Learning curve'); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig('../results/figs/learning_curve.png', dpi=160); plt.close()

# --- export for the web app
r = lambda a: np.round(a.astype(np.float64), 5).tolist()
out = dict(version=1, backbone='onnx-community/dinov2-small (int8 ONNX)', feature='CLS token + mean of patch tokens (768-d)',
    plants=plants, classes=[dict(**c, info=KB[f"{c['plant']}|{c['disease']}"]) for c in classes],
    mean=r(mu), std=r(sd), W=r(clf.coef_), b=r(clf.intercept_), prototypes=r(proto), ood_threshold=res['ood_threshold'],
    metrics=dict(top1=res['top1'], top3=res['top3'], known_plant_acc=res['known_plant_acc'], plant_id_acc=res['plant_id_acc'], n_test=res['n_test'], n_train=res['n_train'],
                 per_plant={p: res['per_plant'][p]['known_acc'] for p in plants}))
os.makedirs('../model', exist_ok=True); json.dump(out, open('../model/head.json', 'w'), separators=(',', ':'))
print('exported')
