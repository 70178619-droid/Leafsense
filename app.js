{
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = x => (x * 100).toFixed(1) + '%';
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
let head = null, session = null, busy = false;

const status = (t, frac) => {
  $('#status').textContent = t;
  const bar = $('#loadbar');
  if (frac == null) bar.style.display = 'none'; else { bar.style.display = ''; bar.firstElementChild.style.width = (frac * 100).toFixed(1) + '%'; }
};

async function fetchWithProgress(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error('Could not load ' + url);
  const total = +r.headers.get('Content-Length') || 0;
  if (!r.body || !total) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader(), chunks = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; onProgress(got, total); }
  const out = new Uint8Array(got); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; } return out;
}

// The model normally loads as one .onnx file. Hosts that refuse .onnx get it as base64 text parts listed in model/parts.json.
async function loadModel() {
  const show = (g, t) => status(`Downloading the AI model: ${(g / 1048576).toFixed(1)} of ${(t / 1048576).toFixed(1)} MB`, g / t);
  try { return await fetchWithProgress('model/dinov2-small-int8.onnx', show); } catch (e) { /* fall back to text parts */ }
  const parts = await (await fetch('model/parts.json')).json();
  const total = parts.files.reduce((a, f) => a + f.chars, 0); let done = 0; const out = new Uint8Array(parts.bytes); let o = 0;
  for (const f of parts.files) {
    const txt = new TextDecoder().decode(await fetchWithProgress('model/' + f.name, g => show((done + g) * 0.75, total * 0.75)));
    done += f.chars; const bin = atob(txt.trim());
    for (let i = 0; i < bin.length; i++) out[o++] = bin.charCodeAt(i);
  }
  return out;
}

function renderStatic() {
  const byPlant = {};
  head.classes.forEach((c, i) => (byPlant[c.plant] ||= []).push(i));
  $('#plant').insertAdjacentHTML('beforeend', head.plants.map(p => `<option value="${esc(p)}">${esc(p)}</option>`).join(''));
  $('#k-plants').textContent = head.plants.length;
  $('#k-classes').textContent = head.classes.length;
  const m = head.metrics;
  $('#k-acc').textContent = (m.known_plant_acc * 100).toFixed(1) + '%';
  $('#plantgrid').innerHTML = head.plants.map(p => {
    const ix = byPlant[p];
    return `<div class="pl"><h3>${esc(p)}</h3><small>${ix.length} condition${ix.length > 1 ? 's' : ''}</small><ul>${ix.map(i => {
      const d = head.classes[i].disease; return `<li class="${d === 'Healthy' ? 'h' : ''}">${esc(d)}</li>`; }).join('')}</ul></div>`;
  }).join('');
  $('#bigs').innerHTML = [[m.top1, 'Top-1 accuracy, auto-detect'], [m.known_plant_acc, 'Accuracy, known plant'], [m.plant_id_acc, 'Plant ID accuracy']]
    .map(([v, l]) => `<div><b>${pct(v)}</b><span>${l}</span></div>`).join('');
  const pp = Object.entries(m.per_plant).sort((a, b) => b[1] - a[1]);
  $('#pbars').innerHTML = pp.map(([p, v]) => `<div class="pbar"><span>${esc(p)}</span><div class="bar"><i style="width:${(v * 100).toFixed(1)}%"></i></div><span>${pct(v)}</span></div>`).join('');
  $('#perf-title').textContent = `${pct(m.known_plant_acc)} correct when the plant is known`;
}

async function loadSamples() {
  try {
    const s = await (await fetch('samples/samples.json')).json();
    $('#strip').innerHTML = s.map((x, i) => `<button type="button" data-i="${i}" title="${esc(x.plant + ': ' + x.disease)}" aria-label="Sample: ${esc(x.plant + ', ' + x.disease)}"><img src="samples/${esc(x.file)}" alt="" loading="lazy"></button>`).join('');
    $('#strip').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      document.querySelectorAll('#strip button').forEach(x => x.classList.toggle('on', x === b));
      const x = s[+b.dataset.i]; run($('#strip').children[+b.dataset.i].querySelector('img').src, `Sample from the test set. True label: ${x.plant}, ${x.disease}.`);
    });
  } catch (e) { $('.samples').hidden = true; }
}

async function init() {
  try {
    status('Loading the AI model…', 0);
    head = await (await fetch('model/head.json')).json();
    renderStatic(); loadSamples();
    ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const bytes = await loadModel();
    status('Starting the AI model…', 1);
    session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    status('Ready. Choose a leaf photo or try a sample.');
  } catch (e) {
    console.error(e); status('The AI model could not load in this browser: ' + e.message);
  }
}

function loadImage(src) {
  return new Promise((ok, bad) => { const im = new Image(); im.onload = () => ok(im); im.onerror = () => bad(new Error('That file is not an image this browser can read.')); im.src = src; });
}

function toTensor(im) {
  const w = im.naturalWidth, h = im.naturalHeight, s = 256 / Math.min(w, h);
  const W = Math.max(256, Math.round(w * s)), H = Math.max(256, Math.round(h * s));
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d', { willReadFrequently: true }); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
  g.drawImage(im, 0, 0, W, H);
  const px = g.getImageData(Math.floor((W - 224) / 2), Math.floor((H - 224) / 2), 224, 224).data;
  const t = new Float32Array(3 * 224 * 224), N = 224 * 224;
  for (let i = 0; i < N; i++) for (let k = 0; k < 3; k++) t[k * N + i] = (px[i * 4 + k] / 255 - MEAN[k]) / STD[k];
  return new ort.Tensor('float32', t, [1, 3, 224, 224]);
}

function classify(feat) {
  const { mean, std, W, b, prototypes } = head, C = W.length, D = feat.length;
  const z = feat.map((v, i) => (v - mean[i]) / std[i]);
  const logits = W.map((w, k) => { let s = b[k]; for (let i = 0; i < D; i++) s += w[i] * z[i]; return s; });
  const mx = Math.max(...logits), ex = logits.map(l => Math.exp(l - mx)), sum = ex.reduce((a, x) => a + x, 0);
  const prob = ex.map(x => x / sum);
  let n = 0; for (const v of feat) n += v * v; n = Math.sqrt(n);
  let sim = -1; for (let k = 0; k < C; k++) { let s = 0; for (let i = 0; i < D; i++) s += prototypes[k][i] * feat[i]; sim = Math.max(sim, s / n); }
  return { prob, sim };
}

async function run(src, note) {
  if (!session) { status('The model is still loading, please wait a moment.'); return; }
  if (busy) return; busy = true;
  try {
    status('Analysing the leaf…');
    const im = await loadImage(src);
    $('#drop').innerHTML = `<img src="${src}" alt="Selected leaf photo">`;
    const t0 = performance.now();
    const out = await session.run({ pixel_values: toTensor(im) });
    const hs = out.last_hidden_state.data, T = out.last_hidden_state.dims[1], Dm = 384;
    const feat = new Array(2 * Dm).fill(0);
    for (let i = 0; i < Dm; i++) feat[i] = hs[i];
    for (let t = 1; t < T; t++) for (let i = 0; i < Dm; i++) feat[Dm + i] += hs[t * Dm + i] / (T - 1);
    window.LeafSense = { lastFeature: feat };
    const { prob, sim } = classify(feat);
    show(src, prob, sim, note, performance.now() - t0);
    status('Done. Try another photo any time.');
  } catch (e) { console.error(e); status(e.message); }
  busy = false;
}

function show(src, prob, sim, note, ms) {
  const chosen = $('#plant').value, cls = head.classes;
  const plantP = {}; cls.forEach((c, i) => plantP[c.plant] = (plantP[c.plant] || 0) + prob[i]);
  const plantRank = Object.entries(plantP).sort((a, b) => b[1] - a[1]);
  const plant = chosen || plantRank[0][0];
  const idx = cls.map((c, i) => i).filter(i => cls[i].plant === plant);
  const tot = idx.reduce((a, i) => a + prob[i], 0);
  const ranked = idx.map(i => [i, prob[i] / tot]).sort((a, b) => b[1] - a[1]);
  const [top, conf] = ranked[0], c = cls[top], info = c.info;
  const warn = [];
  if (sim < head.ood_threshold) warn.push('This photo looks unlike the leaf images the model was trained on. It may not be a leaf of a supported plant, or it may be blurry, dark or show several leaves. Treat the result with caution.');
  if (chosen && plantRank[0][0] !== chosen && plantRank[0][1] > 0.6) warn.push(`You chose ${chosen}, but the image looks more like ${plantRank[0][0]} (${pct(plantRank[0][1])}). Check the plant selection.`);
  if (conf < 0.5) warn.push('The model is unsure between several conditions. Compare the alternatives below with what you see, or take a closer, well-lit photo of a single leaf.');
  $('#r-img').src = src;
  if (sim < head.ood_threshold) {
    $('#r-plant').textContent = `Analysed in ${Math.round(ms)} ms on this device.` + (note ? ' ' + note : '');
    $('#r-dx').innerHTML = `
      <span class="tag Bacterial">Not recognised</span>
      <h3>This doesn’t look like a supported leaf</h3>
      <p class="sub">The photo is unlike any of the ${head.classes.length} leaf types the model was trained on, so no diagnosis is shown.</p>
      <div class="alert">Closest match, for reference only: ${esc(plant)}, ${esc(c.disease)}. Results on photos like this are unreliable.</div>
      <div class="info"><div><h4>For a better result</h4><ul><li>Photograph one leaf, filling most of the frame.</li><li>Use daylight or even light, without strong shadows.</li><li>Keep the leaf in focus and avoid hands or busy backgrounds.</li><li>Check that the plant is one of the ${head.plants.length} supported plants listed below.</li></ul></div>
      <div><h4>Supported plants</h4><p>${head.plants.map(esc).join(', ')}.</p></div></div>`;
    const r = $('#result'); r.hidden = false; r.scrollIntoView({ behavior: 'auto', block: 'start' });
    return;
  }
  $('#r-plant').textContent = (chosen ? `Plant chosen: ${chosen}.` : `Detected plant: ${plant} (${pct(plantRank[0][1])} sure).`) + ` Analysed in ${Math.round(ms)} ms on this device.` + (note ? ' ' + note : '');
  const list = a => `<ul>${a.map(x => `<li>${esc(x)}</li>`).join('')}</ul>`;
  $('#r-dx').innerHTML = `
    <span class="tag ${esc(info.type)}">${esc(info.type)}</span><span class="tag">${esc(plant)}</span>
    <h3>${esc(c.disease === 'Healthy' ? 'Healthy leaf' : c.disease)}</h3>
    <p class="sub">Most likely diagnosis for ${esc(plant.toLowerCase())}</p>
    <div class="conf"><div class="bar"><i style="width:${(conf * 100).toFixed(1)}%;background:${conf < .5 ? 'var(--warn)' : '#2f7d4f'}"></i></div><b>${pct(conf)}</b></div>
    ${warn.map(w => `<div class="alert">${esc(w)}</div>`).join('')}
    <div class="alts"><h4>Other possibilities</h4>${ranked.slice(1, 4).map(([i, p]) => `<div class="alt"><span>${esc(cls[i].disease)}</span><div class="bar"><i style="width:${(p * 100).toFixed(1)}%"></i></div><span>${pct(p)}</span></div>`).join('') || '<p class="fine">None, this plant has one condition in the model.</p>'}</div>
    <div class="info">
      <div><h4>Symptoms</h4><p>${esc(info.symptoms)}</p></div>
      <div><h4>Cause</h4><p>${esc(info.cause)}</p></div>
      <div><h4>What to do now</h4>${list(info.treatment)}</div>
      <div><h4>Prevention</h4>${list(info.prevention)}</div>
    </div>
    <p class="fine">General guidance only. Confirm with a local agriculture expert and follow product labels.</p>`;
  const r = $('#result'); r.hidden = false; r.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
}

function pickFile(f) {
  if (!f) return;
  if (!f.type.startsWith('image/')) { status('Please choose an image file.'); return; }
  document.querySelectorAll('#strip button').forEach(x => x.classList.remove('on'));
  const rd = new FileReader(); rd.onload = () => run(rd.result); rd.readAsDataURL(f);
}

const drop = $('#drop'), file = $('#file');
drop.addEventListener('click', () => file.click());
drop.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } });
file.addEventListener('change', () => { pickFile(file.files[0]); file.value = ''; });
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => pickFile(e.dataTransfer.files[0]));
$('#plant').addEventListener('change', () => { const img = $('#drop img'); if (img && session) run(img.src); });
init();
}
