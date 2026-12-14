// Parity of the JavaScript port with Python: node space/test_parity.mjs
// Tokens, syntactic words, window-v1 ids and WordPiece ids must be identical to space/fixture.json.
// With onnxruntime-node (ORT_NODE=<path to the package>, or installed) the model tags are compared too;
// the model files come from the pinned revision and are cached in $TUGATAGGER_SPACE_CACHE (default: tmp dir).
import { readFileSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import assert from "node:assert/strict";
import {
  makeTokenizer, makeSplitWords, tagSurface, windowV1, WordPiece, wordpieceV1,
} from "./features.js";

const here = (f) => new URL(f, import.meta.url);
const fixture = JSON.parse(readFileSync(here("fixture.json"), "utf8"));
const data = JSON.parse(readFileSync(here("data.json"), "utf8"));
const version = JSON.parse(readFileSync(here("version.json"), "utf8"));
const tokenize = makeTokenizer(data.abbreviations);
const splitWords = makeSplitWords(data.contractions);
const cache = process.env.TUGATAGGER_SPACE_CACHE ?? join(tmpdir(), "tugatagger-space-cache");
const base = `https://huggingface.co/${version.models_repo}/resolve/${version.models_revision}`;

async function fetched(folder, name) {
  const path = join(cache, version.models_revision, folder, name);
  if (!existsSync(path)) {
    const r = await fetch(`${base}/${folder}/${name}`);
    assert.ok(r.ok, `${folder}/${name}: HTTP ${r.status}`);
    mkdirSync(join(cache, version.models_revision, folder), { recursive: true });
    writeFileSync(path, Buffer.from(await r.arrayBuffer()));
  }
  return path;
}

assert.equal(version.models_revision, fixture.revision, "fixture was made for another models revision");
const counts = { sentences: 0, tokens: 0, words: 0, windowIds: 0, chunks: 0, pieces: 0, windowTags: 0, bertTags: 0 };

const wordpiece = new WordPiece(JSON.parse(readFileSync(await fetched(fixture.bert_model, "tokenizer.json"), "utf8")));

for (const s of fixture.sentences) {
  counts.sentences++;
  const tokens = tokenize(s.text);
  assert.deepEqual(tokens, s.tokens, `tokens of ${JSON.stringify(s.text)}`);
  counts.tokens += tokens.length;
  const words = tokens.flatMap(splitWords);
  assert.deepEqual(words, s.words, `words of ${JSON.stringify(s.text)}`);
  counts.words += words.length;
  const ids = windowV1(words, fixture.window_dim);
  assert.deepEqual(ids, s.window_ids, `window-v1 ids of ${JSON.stringify(s.text)}`);
  counts.windowIds += ids.flat().length;
  const chunks = wordpieceV1(words, wordpiece, fixture.max_positions)
    .map((c) => ({ input_ids: c.inputIds, first: c.first }));
  assert.deepEqual(chunks, s.wordpiece, `WordPiece chunks of ${JSON.stringify(s.text)}`);
  counts.chunks += chunks.length;
  counts.pieces += chunks.reduce((n, c) => n + c.input_ids.length, 0);
}

let ort = null;
try {
  const spec = process.env.ORT_NODE ? pathToFileURL(join(process.env.ORT_NODE, "dist", "index.js")).href : "onnxruntime-node";
  ort = await import(spec);
} catch (e) {
  console.log(`onnxruntime-node not available (${e.code}); model tags not checked`);
}

if (ort) {
  const { InferenceSession, Tensor } = ort;
  const load = async (folder) => ({
    config: JSON.parse(readFileSync(await fetched(folder, "tagger.json"), "utf8")),
    session: await InferenceSession.create(await fetched(folder, "model.onnx")),
  });
  const win = await load(fixture.window_model);
  const bert = await load(fixture.bert_model);
  const tagWindow = async (words) => {
    const rows = windowV1(words, win.config.features.params.dim);
    const flat = BigInt64Array.from(rows.flat(), BigInt);
    const out = await win.session.run({ features: new Tensor("int64", flat, [rows.length, rows[0].length]) });
    return argmaxRows(out.logits).map((i) => win.config.labels[i]);
  };
  const tagBert = async (words) => {
    const labels = [];
    for (const c of wordpieceV1(words, wordpiece, bert.config.features.params.max_positions)) {
      const n = c.inputIds.length;
      const out = await bert.session.run({
        input_ids: new Tensor("int64", BigInt64Array.from(c.inputIds, BigInt), [1, n]),
        attention_mask: new Tensor("int64", BigInt64Array.from({ length: n }, () => 1n), [1, n]),
      });
      const rows = argmaxRows(out.logits, n);
      labels.push(...c.first.map((k) => bert.config.labels[rows[k]]));
    }
    return labels;
  };
  for (const s of fixture.sentences) {
    const tokens = tokenize(s.text);
    for (const [name, tagWords, expected] of [["window", tagWindow, s.window_tags], ["bert", tagBert, s.bert_tags]]) {
      const got = await tagSurface(tokens, splitWords, (words) => (words.length ? tagWords(words) : []));
      assert.deepEqual(got, expected, `${name} tags of ${JSON.stringify(s.text)}`);
      counts[name === "window" ? "windowTags" : "bertTags"] += got.length;
    }
  }
}

function argmaxRows(tensor, rowsOverride) {
  const dims = tensor.dims, k = dims[dims.length - 1], n = rowsOverride ?? dims[dims.length - 2] ?? dims[0];
  const out = [];
  for (let i = 0; i < n; i++) {
    let best = 0;
    for (let j = 1; j < k; j++) if (tensor.data[i * k + j] > tensor.data[i * k + best]) best = j;
    out.push(best);
  }
  return out;
}

console.log("parity OK", JSON.stringify(counts));
