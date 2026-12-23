// The page around miniAI: takes an image, has every model read it, and shows what each one found
{
  const $ = id => document.getElementById(id);
  const EXAMPLES = [['phrase', 'Simple phrase'], ['touching', 'Touching letters'], ['shop', 'Web page'], ['noticias', 'Portuguese news']];
  const MAX_PIXELS = 12e6, TIME_LIMIT = 60000;
  let models = [], truths = {}, chosen = 'ctc', image = null, answers = {}, round = 0, worker = null, count = 0;
  const files = {};

  const el = (tag, text, name) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (name) e.className = name; return e; };
  const wordsOf = text => text.match(/[\p{L}\p{N}]+(?:[.,:\/'-][\p{L}\p{N}]+)*|[^\s\p{L}\p{N}]+/gu) || [];
  const nameOf = id => models.find(m => m.id === id).name;

  // How many words of the example were read, and which words read are not in it
  function check(lines, truth) {
    const left = new Map(), total = wordsOf(truth);
    for (const w of total) left.set(w, (left.get(w) || 0) + 1);
    let right = 0;
    const marked = lines.map(line => {
      const parts = [];
      let end = 0;
      for (const w of wordsOf(line.text)) {
        const at = line.text.indexOf(w, end), good = left.get(w) > 0;
        if (good) { left.set(w, left.get(w) - 1); right++; }
        parts.push([line.text.slice(end, at), true], [w, good]);
        end = at + w.length;
      }
      return [...parts, [line.text.slice(end), true]];
    });
    return { marked, share: Math.floor(100 * right / total.length) };
  }

  async function modelFile(id) {
    if (!files[id]) files[id] = fetch(`models/${id}.bin`).then(r => { if (!r.ok) throw new Error('The model could not be loaded. Check your connection.'); return r.arrayBuffer(); })
      .catch(e => { files[id] = null; throw e; });
    return files[id];
  }

  function ask(message) {
    if (!worker) worker = new Worker('worker.js');
    const own = worker, id = ++count;
    return new Promise((resolve, reject) => {
      const stop = text => { own.terminate(); if (worker === own) worker = null; reject(new Error(text)); };
      const timer = setTimeout(() => stop('Gave up after a minute.'), TIME_LIMIT);
      own.onmessage = ({ data }) => { if (data.id !== id) return; clearTimeout(timer); data.error ? reject(new Error(data.error)) : resolve(data); };
      own.onerror = () => { clearTimeout(timer); stop('miniAI could not start in this browser.'); };
      ask.cancel = () => { clearTimeout(timer); stop('cancelled'); };
      own.postMessage({ id, ...message });
    });
  }

  // The chosen model first, then the others to compare
  async function readAll() {
    const mine = ++round;
    if (ask.cancel) { ask.cancel(); ask.cancel = null; }
    answers = {};
    show();
    const order = [chosen, ...models.map(m => m.id).filter(id => id !== chosen)];
    for (const id of order) {
      let answer;
      try {
        const bytes = await modelFile(id);
        if (mine !== round) return;
        const { result, time } = await ask({ model: id, bytes, pixels: image.pixels, width: image.width, height: image.height, photo: $('photo').checked });
        ask.cancel = null;
        const lines = result.lines || result.text.split('\n').filter(Boolean).map(text => ({ text }));
        answer = { lines, time, ...(image.truth ? check(lines, image.truth) : {}) };
      } catch (error) { answer = { error: error.message }; }
      if (mine !== round) return;
      answers[id] = answer;
      show();
    }
  }

  function show() {
    for (const m of models) {
      const a = answers[m.id], here = $('here-' + m.id);
      here.textContent = !a ? 'Reading this image…' : a.error ? a.error :
        a.share != null ? `This image: ${a.share}% of words and marks, ${(a.time / 1000).toFixed(1)} s` : `This image: ${a.lines.length} line${a.lines.length === 1 ? '' : 's'}, ${(a.time / 1000).toFixed(1)} s`;
    }
    const a = answers[chosen], list = $('lines'), boxes = $('boxes');
    list.replaceChildren();
    boxes.replaceChildren();
    $('key').hidden = !(a && a.marked);
    $('copy').disabled = !a || !!a.error || !a.lines.length;
    $('status').textContent = !a ? 'Reading…' : a.error || (a.lines.length ? `Read by ${nameOf(chosen)}` : 'No text found in this image');
    if (!a || a.error) return;
    a.lines.forEach((line, i) => {
      const item = el('li');
      (a.marked ? a.marked[i] : [[line.text, true]]).forEach(([text, good]) => item.append(good ? text : el('u', text)));
      list.append(item);
      if (line.width == null) return;
      const box = el('i'), part = (v, of) => 100 * v / of + '%';
      Object.assign(box.style, { left: part(line.x - 2, image.width), top: part(line.y - 2, image.height), width: part(line.width + 4, image.width), height: part(line.height + 4, image.height) });
      boxes.append(box);
      const light = on => () => { item.classList.toggle('on', on); box.classList.toggle('on', on); };
      for (const e of [item, box]) { e.onpointerenter = light(true); e.onpointerleave = light(false); }
      box.onclick = () => item.scrollIntoView({ block: 'nearest' });
    });
  }

  async function open(blob, truth, example) {
    let picture;
    try { picture = await createImageBitmap(blob); } catch { $('status').textContent = 'This file is not an image the browser can open.'; return; }
    const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (picture.width * picture.height))), canvas = $('canvas');
    canvas.width = Math.round(picture.width * scale);
    canvas.height = Math.round(picture.height * scale);
    const pen = canvas.getContext('2d', { willReadFrequently: true });
    pen.fillStyle = '#fff';
    pen.fillRect(0, 0, canvas.width, canvas.height);
    pen.drawImage(picture, 0, 0, canvas.width, canvas.height);
    const pixels = pen.getImageData(0, 0, canvas.width, canvas.height).data;
    let light = 0, seen = 0;
    for (let i = 0; i < pixels.length; i += 4000) { light += pixels[i + 1]; seen++; }
    $('boxes').className = light / seen < 110 ? 'dark' : '';
    image = { pixels: pixels.buffer, width: canvas.width, height: canvas.height, truth };
    for (const b of $('examples').children) b.setAttribute('aria-pressed', b.dataset.id === example);
    readAll();
  }

  const openExample = async id => { $('photo').checked = false; open(await (await fetch(`examples/${id}.png`)).blob(), truths[id], id); };
  const openFile = file => { if (file) open(file, null, null); };

  $('file').onchange = e => { openFile(e.target.files[0]); e.target.value = ''; };
  $('photo').onchange = () => image && readAll();
  $('copy').onclick = async () => {
    const text = answers[chosen].lines.map(l => l.text).join('\n');
    try { await navigator.clipboard.writeText(text); $('copy').textContent = 'Copied'; } catch { $('copy').textContent = 'Copy failed'; }
    setTimeout(() => $('copy').textContent = 'Copy text', 1500);
  };
  addEventListener('paste', e => openFile([...e.clipboardData.files].find(f => f.type.startsWith('image/'))));
  addEventListener('dragover', e => { e.preventDefault(); document.body.classList.add('drop'); });
  addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('drop'); });
  addEventListener('drop', e => { e.preventDefault(); document.body.classList.remove('drop'); openFile(e.dataTransfer.files[0]); });

  (async () => {
    try {
      const [info, texts] = await Promise.all(['models.json', 'examples/texts.json'].map(f => fetch(f).then(r => r.json())));
      models = info.models;
      truths = texts;
      $('basis').textContent = models.some(m => m.right != null) ? `${info.test}.` : '';
      for (const m of models) {
        const card = el('label', null, 'model'), input = el('input'), meter = el('span', null, 'meter'), bar = el('i'), score = el('span', null, 'score'), here = el('span', null, 'here');
        Object.assign(input, { type: 'radio', name: 'model', id: 'model-' + m.id, value: m.id, checked: m.id === chosen });
        input.onchange = () => { chosen = m.id; show(); };
        bar.style.width = (m.right ?? 0) + '%';
        meter.append(bar);
        score.append(el('b', m.right + '%'), ' of characters right');
        here.id = 'here-' + m.id;
        card.append(input, el('strong', m.name), el('small', m.size), el('p', m.note), ...(m.right != null ? [meter, score] : []), here);
        $('models').append(card);
      }
      for (const [id, name] of EXAMPLES) {
        const b = el('button', name);
        Object.assign(b, { type: 'button', onclick: () => openExample(id) });
        b.dataset.id = id;
        $('examples').append(b);
      }
      await openExample('shop');
    } catch { $('status').textContent = 'The page could not load its files. Reload to try again.'; }
  })();
}
