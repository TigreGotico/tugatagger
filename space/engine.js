// Loads one tugatagger ONNX model with onnxruntime-web and tags words. No DOM access.
import { WordPiece, windowV1, wordpieceV1 } from "./features.js";

async function fetchBytes(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const parts = [];
  let done = 0;
  for (;;) {
    const { value, done: end } = await reader.read();
    if (end) break;
    parts.push(value);
    done += value.length;
    onProgress?.(done, total);
  }
  const bytes = new Uint8Array(done);
  let at = 0;
  for (const p of parts) { bytes.set(p, at); at += p.length; }
  return bytes;
}

const fetchJson = async (url) => JSON.parse(new TextDecoder().decode(await fetchBytes(url)));

function argmax(data, offset, k) {
  let best = 0;
  for (let j = 1; j < k; j++) if (data[offset + j] > data[offset + best]) best = j;
  return best;
}

// `base` is the URL of the models repo at a pinned revision. Returns { config, tagWords(words) }.
export async function loadModel(ort, base, folder, onProgress) {
  const config = await fetchJson(`${base}/${folder}/tagger.json`);
  const { name, params } = config.features;
  if (name !== "window-v1" && name !== "wordpiece-v1") throw new Error(`Feature spec ${name} needs Python`);
  const tokenizer = name === "wordpiece-v1"
    ? new WordPiece(await fetchJson(`${base}/${folder}/${params.tokenizer}`)) : null;
  const bytes = await fetchBytes(`${base}/${folder}/model.onnx`, onProgress);
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  const { labels } = config;
  const k = labels.length;

  async function tagWindow(words) {
    const rows = windowV1(words, params.dim);
    const feeds = { features: new ort.Tensor("int64", BigInt64Array.from(rows.flat(), BigInt), [rows.length, rows[0].length]) };
    const { logits } = await session.run(feeds);
    return words.map((_, i) => labels[argmax(logits.data, i * k, k)]);
  }

  async function tagWordpiece(words) {
    const tags = [];
    for (const chunk of wordpieceV1(words, tokenizer, params.max_positions)) {
      const n = chunk.inputIds.length;
      const { logits } = await session.run({
        input_ids: new ort.Tensor("int64", BigInt64Array.from(chunk.inputIds, BigInt), [1, n]),
        attention_mask: new ort.Tensor("int64", new BigInt64Array(n).fill(1n), [1, n]),
      });
      tags.push(...chunk.first.map((p) => labels[argmax(logits.data, p * k, k)]));
    }
    return tags;
  }

  return { config, tagWords: name === "window-v1" ? tagWindow : tagWordpiece };
}

// Like loadModel for a spec that needs Python. `glue` is the pytagger module of Pyodide: it builds the
// model inputs and decodes the logits; onnxruntime-web runs the model.
export async function loadPythonModel(ort, glue, base, folder, onProgress) {
  const taggerJson = new TextDecoder().decode(await fetchBytes(`${base}/${folder}/tagger.json`));
  const model = glue.PyModel(taggerJson);
  const bytes = await fetchBytes(`${base}/${folder}/model.onnx`, onProgress);
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });

  async function tagWords(words) {
    const inputs = model.inputs(words, session.inputNames);
    const feeds = {};
    for (const [name, shape, raw] of inputs.toJs()) {
      feeds[name] = new ort.Tensor("int64", new BigInt64Array(raw.slice().buffer), shape);
    }
    inputs.destroy();
    const { logits } = await session.run(feeds);
    const labels = model.labels_of(logits.data);
    const tags = labels.toJs();
    labels.destroy();
    return tags;
  }

  return { config: JSON.parse(taggerJson), tagWords };
}
