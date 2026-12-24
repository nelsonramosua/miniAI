// The page around miniAI: takes an image, marks the text found on it and writes it out beside it
{
  const $ = id => document.getElementById(id);
  const EXAMPLES = [['shop', 'Web page'], ['noticias', 'Portuguese'], ['touching', 'Tight letters'], ['phrase', 'Plain phrase']];
  const MAX_PIXELS = 12e6, TIME_LIMIT = 90000, MARKER = [255, 228, 92];
  let worker = null, count = 0, round = 0, opening = 0, image = null, found = [], title = '';
  const waiting = new Map();
  const el = (tag, text) => { const e = document.createElement(tag); if (text != null) e.textContent = text; return e; };

  function stop(reason) {
    if (worker) worker.terminate();
    worker = null;
    for (const w of waiting.values()) { clearTimeout(w.timer); w.reject(new Error(reason)); }
    waiting.clear();
  }

  function ask(request) {
    if (!worker) {
      worker = new Worker('worker.js');
      worker.onmessage = ({ data }) => {
        const w = waiting.get(data.id);
        if (!w) return;
        // Downloads and earlier requests do not count: the limit is for reading alone
        if (data.started) { w.timer = setTimeout(() => stop('This took too long, so miniAI gave up.'), TIME_LIMIT); return; }
        waiting.delete(data.id);
        clearTimeout(w.timer);
        data.error ? w.reject(new Error(data.error)) : w.resolve(data);
        if (data.broken) stop('miniAI stopped. The image may be too large for this device.');   // a new one starts with the next image
      };
      worker.onerror = () => stop('miniAI could not start in this browser.');
    }
    return new Promise((resolve, reject) => {
      const id = ++count;
      waiting.set(id, { resolve, reject });
      worker.postMessage({ id, ...request });
    });
  }

  // Draws a picture on a canvas and returns its pixels
  function pixelsOf(picture, canvas, limit) {
    const scale = Math.min(1, Math.sqrt(limit / (picture.width * picture.height)));
    canvas.width = Math.round(picture.width * scale);
    canvas.height = Math.round(picture.height * scale);
    const pen = canvas.getContext('2d', { willReadFrequently: true });
    pen.fillStyle = '#fff';
    pen.fillRect(0, 0, canvas.width, canvas.height);
    pen.drawImage(picture, 0, 0, canvas.width, canvas.height);
    return { data: pen.getImageData(0, 0, canvas.width, canvas.height).data, width: canvas.width, height: canvas.height };
  }
  const request = (img, model, more) => ask({ model, pixels: img.data.buffer, width: img.width, height: img.height, ...more });

  const place = (e, [x, y, w, h], img) => Object.assign(e.style, { left: 100 * x / img.width + '%', top: 100 * y / img.height + '%', width: 100 * w / img.width + '%', height: 100 * h / img.height + '%' });

  // A stroke of highlighter over part of an image. A real one cannot mark light text on dark, so there
  // the text is turned dark first.
  function highlight(img, [px, py, pw, ph]) {
    const pad = Math.max(2, Math.round(ph * 0.16)), x = Math.max(0, px - 2 * pad), y = Math.max(0, py - pad);
    const w = Math.min(img.width, px + pw + 2 * pad) - x, h = Math.min(img.height, py + ph + pad) - y;
    const canvas = el('canvas'), light = new Uint8Array(w * h), seen = new Uint32Array(256);
    for (let i = 0; i < w * h; i++) {
      const at = 4 * ((y + Math.floor(i / w)) * img.width + x + i % w);
      seen[light[i] = Math.round(0.3 * img.data[at] + 0.59 * img.data[at + 1] + 0.11 * img.data[at + 2])]++;
    }
    const share = part => { let sum = 0, v = 0; while (v < 255 && (sum += seen[v]) < part * w * h) v++; return v; };
    const low = share(0.02), high = share(0.98), paper = share(0.5), dark = paper < (low + high) / 2, range = Math.max(24, dark ? high - paper : paper - low);
    canvas.width = w;
    canvas.height = h;
    const pen = canvas.getContext('2d'), out = pen.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const ink = Math.min(1, Math.max(0, (dark ? light[i] - paper : paper - light[i]) / range));
      for (let c = 0; c < 3; c++) out.data[4 * i + c] = MARKER[c] + (10 - MARKER[c]) * ink;
      out.data[4 * i + 3] = 255;
    }
    pen.putImageData(out, 0, 0);
    canvas.className = 'part';
    place(canvas, [x, y, w, h], img);
    return canvas;
  }

  // On a photograph lines slope and bend, and the light changes along them: paper is measured piece by piece
  function highlightPhoto(img, box, edges) {
    const pad = Math.max(2, Math.round(0.16 * (edges[4][3] - edges[4][1])));
    const x = Math.max(0, box[0] - 2 * pad), y = Math.max(0, box[1] - pad), w = Math.min(img.width, box[0] + box[2] + 2 * pad) - x, h = Math.min(img.height, box[1] + box[3] + pad) - y;
    const canvas = el('canvas'), pen = Object.assign(canvas, { width: w, height: h }).getContext('2d'), out = pen.createImageData(w, h);
    const light = (i, j) => { const at = 4 * (j * img.width + i); return 0.3 * img.data[at] + 0.59 * img.data[at + 1] + 0.11 * img.data[at + 2]; };
    const step = Math.max(8, Math.round((edges[4][3] - edges[4][1]) * 1.5)), rows = [], levels = [];
    for (let i = 0; i < w; i++) {   // upper and lower edge in this column
      const at = Math.min(7.999, Math.max(0, 8 * (x + i - edges[0][0]) / Math.max(1, edges[8][0] - edges[0][0]))), k = Math.floor(at), f = at - k;
      const mix = n => edges[k][n] * (1 - f) + edges[k + 1][n] * f;
      rows.push([Math.max(0, Math.round(mix(1)) - pad - y), Math.min(h, Math.round(mix(3)) + pad + 1 - y)]);
    }
    for (let i = 0; i < w; i += step) {
      const values = [];
      for (let k = i; k < Math.min(w, i + step); k++) for (let j = rows[k][0]; j < rows[k][1]; j++) values.push(light(x + k, y + j));
      values.sort((a, b) => a - b);
      levels.push([values[Math.floor(values.length * 0.03)] || 0, values[Math.floor(values.length * 0.75)] || 255]);
    }
    for (let i = 0; i < w; i++) {
      const at = Math.min(levels.length - 1, Math.max(0, (i + 0.5) / step - 0.5)), k = Math.floor(at), f = at - k, a = levels[k], b = levels[Math.min(levels.length - 1, k + 1)];
      const low = a[0] * (1 - f) + b[0] * f, paper = a[1] * (1 - f) + b[1] * f;
      for (let j = rows[i][0]; j < rows[i][1]; j++) {
        const ink = Math.min(1, Math.max(0, (paper - light(x + i, y + j)) / Math.max(24, paper - low))), to = 4 * (j * w + i);
        for (let c = 0; c < 3; c++) out.data[to + c] = MARKER[c] + (10 - MARKER[c]) * ink;
        out.data[to + 3] = 255;
      }
    }
    pen.putImageData(out, 0, 0);
    canvas.className = 'part bent';
    place(canvas, [x, y, w, h], img);
    return canvas;
  }

  function show(lines, time) {
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches, list = $('lines'), marks = $('marks');
    const total = lines.reduce((n, l) => n + (l.parts || []).length, 0), step = Math.min(0.06, 1.4 / Math.max(1, total));
    let n = 0;
    found = lines;
    $('copy').disabled = $('save').disabled = !lines.length;
    $('status').textContent = lines.length ? `${lines.length} line${lines.length === 1 ? '' : 's'} in ${(time / 1000).toFixed(1)}\u00a0s` : 'No text found';
    list.replaceChildren();
    marks.replaceChildren();
    for (const line of lines) {
      const item = el('li'), button = el('button', line.text), strokes = (line.parts || []).map((p, i) => line.edges ? highlightPhoto(image, p, line.edges[i]) : highlight(image, p));
      button.type = 'button';
      button.title = 'Copy this line';
      for (const s of strokes) if (!still) s.style.setProperty('--wait', (n++ * step).toFixed(3) + 's');
      const pick = on => () => { marks.classList.toggle('pick', on && strokes.length > 0); for (const e of [button, ...strokes]) e.classList.toggle('on', on); };
      for (const e of [button, ...strokes]) { e.onpointerenter = pick(true); e.onpointerleave = pick(false); }
      button.onfocus = pick(true);
      button.onblur = pick(false);
      button.onclick = () => copy(line.text, 'Line copied');
      for (const s of strokes) s.onclick = () => { button.scrollIntoView({ block: 'nearest' }); copy(line.text, 'Line copied'); };
      item.append(button);
      list.append(item);
      marks.append(...strokes);
    }
  }

  // Lists of known words: ours by address, the visitor's own with their text
  const own = new Map();
  const lists = () => [...$('lists').querySelectorAll('input:checked')].map(box => own.has(box.value) ? { name: box.value, text: own.get(box.value) } : { name: box.value });
  const LETTERS = /^[a-zàáâãçéêíóôõúü]+$/;

  async function addList(file) {
    if (file.size > 30e6) { $('words-status').textContent = `${file.name} is larger than 30 MB, so it was not added.`; return; }
    const bytes = await file.arrayBuffer();
    let text;
    try { text = new TextDecoder('utf-8', { fatal: true }).decode(bytes); } catch { text = new TextDecoder('windows-1252').decode(bytes); }
    // In a .dic file, what follows a slash or a tab is not part of the word
    const all = new Set(text.split(/\r?\n/).map(l => l.split(/[\/\t]/)[0].trim().toLowerCase().normalize('NFC')).filter(w => w && !/^\d+$/.test(w)));
    const good = [...all].filter(w => w.length > 3 && w.length <= 24 && LETTERS.test(w)), strange = [...all].filter(w => /[^\s\d\p{P}\p{S}a-zàáâãçéêíóôõúü]/u.test(w)).length;
    const count = n => n.toLocaleString('en');
    if (!good.length) { $('words-status').textContent = `${file.name} has no words that miniAI can use, so it was not added.`; return; }
    const name = `${file.name} ${own.size + 1}`, label = el('label'), box = el('input');
    own.set(name, good.join('\n'));
    Object.assign(box, { type: 'checkbox', value: name, checked: true });
    label.className = 'check';
    label.append(box, ' ' + file.name);
    $('list-file').before(label);
    $('words-status').textContent = `Added ${count(good.length)} words from ${file.name}.` + (strange ? ` Skipped ${count(strange)} with letters it has not learned.` : '');
    if (image) read();
  }
  $('lists').onchange = async e => {
    if (e.target.id !== 'list-file') { if (image) read(); return; }
    const file = e.target.files[0];
    if (file) await addList(file);
    e.target.value = '';
  };

  let settle = 0;
  async function copy(text, done) {
    const status = $('status'), before = settle ? status.dataset.before : status.textContent;
    status.dataset.before = before;
    try { await navigator.clipboard.writeText(text); status.textContent = done; } catch { status.textContent = 'Copying is blocked here'; }
    clearTimeout(settle);
    settle = setTimeout(() => { settle = 0; status.textContent = before; }, 1400);
  }

  async function read() {
    const mine = ++round;
    clearTimeout(settle);
    settle = 0;
    $('marks').replaceChildren();
    $('marks').className = '';
    $('lines').replaceChildren();
    $('copy').disabled = $('save').disabled = true;
    $('status').textContent = 'Reading';
    try {
      const { result, time } = await request(image, 'ctc', { lists: lists() });
      if (mine === round) show(result.lines || result.text.split('\n').filter(Boolean).map(text => ({ text })), time);
    } catch (error) { if (mine === round) $('status').textContent = error.message; }
  }

  // The image with its text on it, invisible, as a PDF in which it can be searched and copied
  async function save() {
    const mine = round, status = $('status'), before = settle ? status.dataset.before : status.textContent, page = paper && paper.doc.numPages > 1 ? `-page-${paper.number}` : '';
    clearTimeout(settle);
    settle = 0;
    $('save').disabled = true;
    status.textContent = 'Making the PDF';
    let said = 'PDF saved';
    try {
      const { pdf } = await request(image, 'ctc', { save: { dpi: paper ? paper.dpi : 0 } });
      if (mine !== round) return;
      const link = el('a'), url = URL.createObjectURL(new Blob([pdf], { type: 'application/pdf' }));
      link.href = url;
      link.download = (title.replace(/\.[^.]*$/, '') || 'image') + page + '.pdf';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
    } catch (error) { said = error.message; }
    if (mine !== round) return;   // another image is being read
    $('save').disabled = false;
    status.dataset.before = before;
    status.textContent = said;
    settle = setTimeout(() => { settle = 0; status.textContent = before; }, 2500);
  }

  // An error with a message for the visitor
  const problem = text => Object.assign(new Error(text), { shown: true });

  // PDF documents: pdf.js, which draws their pages, is only downloaded for the first one
  let paper = null, tries = 0;   // the document on show and its page
  async function pdfjs() {
    try {
      const lib = await import('./pdf/pdf.min.mjs' + (tries ? '?again=' + tries : ''));
      lib.GlobalWorkerOptions.workerSrc = 'pdf/pdf.worker.min.mjs';
      return lib;
    } catch { tries++; throw problem('PDF support could not be loaded. Check your connection'); }
  }
  async function openDocument(file) {
    const lib = await pdfjs(), data = new Uint8Array(await file.arrayBuffer());
    try { return await lib.getDocument({ data, wasmUrl: 'pdf/wasm/', standardFontDataUrl: 'pdf/standard_fonts/' }).promise; }
    catch (error) { throw problem(error.name === 'PasswordException' ? 'This PDF needs a password, so it cannot be opened here' : 'This file cannot be opened as a PDF'); }
  }
  // A page as printed at 200 dots per inch, or fewer if it is very large
  async function drawPage(next) {
    const page = await next.doc.getPage(next.number), size = page.getViewport({ scale: 1 }), canvas = el('canvas');
    const viewport = page.getViewport({ scale: Math.min(200 / 72, Math.sqrt(MAX_PIXELS / (size.width * size.height))) });
    canvas.width = Math.max(1, Math.floor(viewport.width));
    canvas.height = Math.max(1, Math.floor(viewport.height));
    next.dpi = 72 * viewport.scale;
    try { await page.render({ canvas, viewport, intent: 'print' }).promise; } catch { throw problem('This page cannot be drawn'); }
    page.cleanup();
    return canvas;
  }
  function showPages(next) {
    if (paper && paper.doc !== next?.doc) paper.doc.loadingTask.destroy();
    paper = next;
    $('pages').hidden = !paper || paper.doc.numPages < 2;
    if (!paper) return;
    $('page').textContent = `Page ${paper.number} of ${paper.doc.numPages}`;
    $('previous').disabled = paper.number < 2;
    $('next').disabled = paper.number >= paper.doc.numPages;
  }
  const isPdf = file => file.type === 'application/pdf' || /\.pdf$/i.test(file.name || '');
  function openPdf(file) {
    const next = { number: 1 };
    open(async () => { next.doc = await openDocument(file); return drawPage(next); }, null, next, file.name);
  }
  function turnTo(number) {
    if (!paper || number < 1 || number > paper.doc.numPages) return;
    const next = { doc: paper.doc, number };
    showPages(next);   // so that a second click goes on from here
    open(() => drawPage(next), null, next, title);
  }
  $('previous').onclick = () => paper && turnTo(paper.number - 1);
  $('next').onclick = () => paper && turnTo(paper.number + 1);

  // Takes the image itself, or a function that fetches or draws it. Only the last one asked for is shown.
  // For a page of a document, `next` says which.
  async function open(source, example, next = null, name = '') {
    const mine = ++opening;
    let picture;
    if (next) { ++round; clearTimeout(settle); settle = 0; $('status').textContent = 'Loading the page'; }
    try {
      const blob = typeof source === 'function' ? await source() : source;
      picture = await createImageBitmap(blob);
      if (mine !== opening) {
        picture.close();
        if (next && next.doc !== paper?.doc) next.doc.loadingTask.destroy();
        return;
      }
      showPages(next);
      title = name;
      image = pixelsOf(picture, $('canvas'), MAX_PIXELS);
      picture.close();
    } catch (error) {
      if (mine !== opening) return;
      ++round;   // nor may an earlier reading replace the message
      clearTimeout(settle);
      settle = 0;
      $('status').textContent = error.shown ? error.message : typeof source === 'function' ? 'The example could not be loaded. Check your connection' : 'The browser cannot open this file as an image';
      return;
    }
    document.querySelector('.stage').classList.toggle('tall', image.height > 1.2 * image.width);
    for (const b of $('examples').children) b.setAttribute('aria-pressed', b.dataset.id === example);
    read();
  }
  const fetchImage = async id => {
    const answer = await fetch(`examples/${id}.png`);
    if (!answer.ok) throw new Error('The example could not be loaded.');
    return answer.blob();
  };
  const openFile = file => { if (file) { isPdf(file) ? openPdf(file) : open(file, null, null, file.name); scrollTo({ top: 0 }); } };

  $('file').onchange = e => { openFile(e.target.files[0]); e.target.value = ''; };
  $('save').onclick = save;
  $('copy').onclick = () => copy(found.map(l => l.text).join('\n'), 'All text copied');
  addEventListener('paste', e => openFile([...e.clipboardData.files].find(f => f.type.startsWith('image/') || isPdf(f))));
  addEventListener('dragover', e => { e.preventDefault(); document.body.classList.add('drop'); });
  addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('drop'); });
  addEventListener('drop', e => { e.preventDefault(); document.body.classList.remove('drop'); openFile(e.dataTransfer.files[0]); });
  for (const [id, name] of EXAMPLES) {
    const button = el('button'), thumb = el('img');
    thumb.src = `examples/${id}.png`;
    thumb.alt = '';
    button.type = 'button';
    button.dataset.id = id;
    button.append(thumb, name);
    button.onclick = () => open(() => fetchImage(id), id, null, id);
    $('examples').append(button);
  }

  // Cutting into letters against reading the line, on the same picture
  async function compareCuts() {
    let picture;
    try { picture = await createImageBitmap(await fetchImage('touching')); } catch (error) { for (const id of ['cut', 'whole']) $(id + '-text').textContent = 'The example could not be loaded.'; return; }
    for (const [id, model] of [['cut', 'cnn'], ['whole', 'ctc']]) {
      const canvas = el('canvas'), img = pixelsOf(picture, canvas, MAX_PIXELS);
      $(id).append(canvas);
      try {
        const { result } = await request(img, model);
        if (result.cuts) for (const box of result.cuts) { const i = el('i'); place(i, box, img); $(id).append(i); }
        else for (const line of result.lines) for (const p of line.parts) $(id).append(highlight(img, p));
        $(id + '-text').textContent = result.lines ? result.lines.map(l => l.text).join('\n') : result.text;
      } catch (error) { $(id + '-text').textContent = error.message; }
    }
  }

  // One letter, named by both networks
  const pad = $('pad'), pen = pad.getContext('2d', { willReadFrequently: true });
  let drawing = null, letterRound = 0;
  const wipe = () => { pen.fillStyle = '#fff'; pen.fillRect(0, 0, pad.width, pad.height); };

  async function nameLetter() {
    const mine = ++letterRound, img = { data: pen.getImageData(0, 0, pad.width, pad.height).data, width: pad.width, height: pad.height };
    const empty = !img.data.some((v, i) => i % 4 === 0 && v < 128);
    for (const card of document.querySelectorAll('[data-net]')) {
      const seen = card.querySelector('.seen').getContext('2d'), guesses = card.querySelector('.guesses');
      if (empty) { seen.clearRect(0, 0, 16, 16); guesses.replaceChildren(el('li', 'Draw a letter')); continue; }
      try {
        const { result } = await request(img, card.dataset.net, { letter: true });
        if (mine !== letterRound) return;
        const view = seen.createImageData(16, 16);
        [...result.input].forEach((v, i) => { view.data.fill(255 - v * 27, 4 * i, 4 * i + 3); view.data[4 * i + 3] = 255; });
        seen.putImageData(view, 0, 0);
        guesses.replaceChildren(...result.guesses.map(([letter, sure]) => { const li = el('li'); li.append(el('b', letter), sure < 0.01 ? 'under 1%' : Math.round(100 * sure) + '%'); return li; }));
      } catch (error) { guesses.replaceChildren(el('li', error.message)); }
    }
  }

  function typeLetter() {
    const letter = $('typed').value.trim();
    if (!letter) return;
    wipe();
    pen.fillStyle = '#0a0a0a';
    pen.font = '200px Georgia, "Times New Roman", serif';
    pen.textAlign = 'center';
    pen.textBaseline = 'alphabetic';
    pen.fillText(letter, pad.width / 2, 200);
    nameLetter();
  }
  const spot = e => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height]; };
  pad.onpointerdown = e => { pad.setPointerCapture(e.pointerId); if ($('typed').value) { wipe(); $('typed').value = ''; } drawing = spot(e); pad.onpointermove(e); };
  pad.onpointermove = e => {
    if (!drawing) return;
    const to = spot(e);
    Object.assign(pen, { lineWidth: 24, lineCap: 'round', strokeStyle: '#0a0a0a' });
    pen.beginPath();
    pen.moveTo(...drawing);
    pen.lineTo(to[0], to[1] + 0.01);
    pen.stroke();
    drawing = to;
  };
  pad.onpointerup = pad.onpointercancel = () => { if (drawing) { drawing = null; nameLetter(); } };
  $('typed').oninput = typeLetter;
  $('clear').onclick = () => { $('typed').value = ''; wipe(); nameLetter(); };

  (async () => {
    await open(() => fetchImage('shop'), 'shop', null, 'shop');
    compareCuts();
    typeLetter();
  })();
}
