// Runs miniAI away from the page, so the page stays usable while it reads
importScripts('miniai.js');
const ready = createMiniAI();
const files = {};
let open = null, words = null, language = null;

async function use(ai, model) {
  if (open === model) return;
  if (!files[model]) {
    const answer = await fetch(`models/${model}.bin`);
    if (!answer.ok) throw new Error('The network could not be loaded. Check your connection.');
    files[model] = new Uint8Array(await answer.arrayBuffer());
  }
  ai.FS.writeFile('/model', files[model]);
  open = null;
  if (!ai.ccall('webOpenModel', 'number', ['string'], ['/model'])) throw new Error('This network does not fit this version of miniAI.');
  open = model;
}

// The words that settle doubtful readings: any number of lists as one file
async function useWords(ai, lists) {
  const key = lists.map(l => l.name).join('|');
  if (words === key) return;
  const texts = await Promise.all(lists.map(async l => {
    if (l.text != null) return l.text;
    const answer = await fetch(l.name);
    if (!answer.ok) throw new Error('A list of words could not be loaded.');
    return answer.text();
  }));
  ai.FS.writeFile('/words', texts.join('\n'));
  ai.ccall('webLoadWords', 'number', ['string'], ['/words']);
  ai.FS.unlink('/words');
  words = key;
}

async function useLanguage(ai) {
  const answer = await fetch('models/language.bin');
  if (!answer.ok) throw new Error('The language could not be loaded.');
  ai.FS.writeFile('/language', new Uint8Array(await answer.arrayBuffer()));
  ai.ccall('webLoadLanguage', 'number', ['string'], ['/language']);
  ai.FS.unlink('/language');
}

// One request at a time: they share the memory of one miniAI
let last = Promise.resolve(), newest = 0;
onmessage = ({ data }) => {
  if (data.lists) newest = data.id;   // a reading for the page: only the last one asked for matters
  last = last.then(() => new Promise(next => setTimeout(next))).then(() => answer(data));   // hears newer requests first
};

async function answer({ id, model, pixels, width, height, letter, lists, save }) {
  let running = false;
  try {
    if (lists && id < newest) throw new Error('A newer image took its place.');
    const ai = await ready;
    if (!save) await use(ai, model);
    if (!letter && !save) await (language ??= useLanguage(ai)).catch(() => { language = null; });   // as with words, reading works without it; tried again next time
    if (lists) await useWords(ai, lists).catch(() => {});   // reading works without them
    const input = ai._malloc(width * height * 4);
    if (!input) throw new Error('This image is too large for this device.');
    postMessage({ id, started: true });
    running = true;
    ai.HEAPU8.set(new Uint8Array(pixels), input);
    if (save) {   // the image read last for the page, as a document
      const saved = ai.ccall('webSavePdf', 'number', ['string', 'number', 'number', 'number', 'number'], ['/page.pdf', input, width, height, save.dpi]);
      ai._free(input);
      running = false;
      if (!saved) throw new Error('The PDF could not be made.');
      const pdf = ai.FS.readFile('/page.pdf');
      ai.FS.unlink('/page.pdf');
      postMessage({ id, pdf }, [pdf.buffer]);
      return;
    }
    const started = performance.now();
    const output = letter ? ai._webNameLetter(input, width, height) : ai._webRead(input, width, height, lists ? 1 : 0);
    const time = performance.now() - started, result = output ? JSON.parse(ai.UTF8ToString(output)) : null;
    ai._free(output);
    ai._free(input);
    running = false;
    if (!result) throw new Error('miniAI could not read this image.');
    postMessage({ id, result, time });
  } catch (error) {
    postMessage({ id, error: running || !error.message ? 'miniAI stopped. The image may be too large for this device.' : error.message, broken: running });
  }
}
