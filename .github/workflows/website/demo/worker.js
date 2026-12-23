// Runs miniAI away from the page, so the page stays usable while it reads
importScripts('miniai.js');
const ready = createMiniAI();
let open = null;

onmessage = async ({ data: { id, model, bytes, pixels, width, height, photo } }) => {
  try {
    const ai = await ready;
    if (open !== model) {
      ai.FS.writeFile('/model', new Uint8Array(bytes));
      if (!ai.ccall('webOpenModel', 'number', ['string'], ['/model'])) throw new Error('This model does not fit this version of miniAI.');
      open = model;
    }
    const input = ai._malloc(width * height * 4);
    ai.HEAPU8.set(new Uint8Array(pixels), input);
    const started = performance.now(), output = ai._webRead(input, width, height, photo ? 1 : 0);
    const time = performance.now() - started, result = output ? JSON.parse(ai.UTF8ToString(output)) : null;
    ai._free(output);
    ai._free(input);
    if (!result) throw new Error('miniAI could not read this image.');
    postMessage({ id, result, time });
  } catch (error) {
    open = null;
    postMessage({ id, error: error.message || 'miniAI stopped. The image may be too large for this device.' });
  }
};
