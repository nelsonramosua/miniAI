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
  const texts = await Promise.all(lists.map(async l => l.text ?? (await fetch(l.name)).text()));
  ai.FS.writeFile('/words', texts.join('\n'));
  ai.ccall('webLoadWords', 'number', ['string'], ['/words']);
  ai.FS.unlink('/words');
  words = key;
}

async function useLanguage(ai) {
  const answer = await fetch('models/language.bin');
  if (!answer.ok) return;
  ai.FS.writeFile('/language', new Uint8Array(await answer.arrayBuffer()));
  ai.ccall('webLoadLanguage', 'number', ['string'], ['/language']);
  ai.FS.unlink('/language');
}

// One request at a time: they share the memory of one miniAI
let last = Promise.resolve();
onmessage = ({ data }) => { last = last.then(() => answer(data)); };

async function answer({ id, model, pixels, width, height, letter, lists }) {
  try {
    const ai = await ready;
    await use(ai, model);
    if (!letter) await (language ??= useLanguage(ai).catch(() => {}));   // as with words, reading works without it
    if (lists) await useWords(ai, lists).catch(() => {});   // reading works without them
    const input = ai._malloc(width * height * 4);
    ai.HEAPU8.set(new Uint8Array(pixels), input);
    const started = performance.now();
    const output = letter ? ai._webNameLetter(input, width, height) : ai._webRead(input, width, height);
    const time = performance.now() - started, result = output ? JSON.parse(ai.UTF8ToString(output)) : null;
    ai._free(output);
    ai._free(input);
    if (!result) throw new Error('miniAI could not read this image.');
    postMessage({ id, result, time });
  } catch (error) {
    postMessage({ id, error: error.message || 'miniAI stopped. The image may be too large for this device.' });
  }
}
