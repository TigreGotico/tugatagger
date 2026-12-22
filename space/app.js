import { makeTokenizer, makeSplitWords, tagSurface } from "./features.js";
import { loadModel, loadPythonModel } from "./engine.js";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
// Pyodide and the PyPI packages of the models that need Python. Pyodide has no onnxruntime: the page runs the model.
const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const PY_PACKAGES = ["silabificador==3.0.0a2", "tugamorph==1.4.0a1", "tugatagger==3.17.1a2"];

const DEMOS = {
  "pt-PT": [
    "Vi-o ontem no mercado da Ribeira, mas não lhe falei.",
    "Os miúdos foram ao jardim e comeram os pastéis de nata.",
    "Eu como o que tu cozinhas, como sempre.",
    "Disseram-nos que o comboio das oito chegava com atraso.",
  ],
  "pt-BR": [
    "A gente vai pegar o ônibus às oito da manhã.",
    "Você viu o jogo no Maracanã? Foi muito legal!",
    "Ela quer vê-lo hoje, mas ele não pode atendê-la.",
    "Eu como o que você cozinha, como sempre.",
  ],
};

// Folder of the models repo, label and download size in MB.
const MODELS = [
  { folder: "linearsvc-window-v1-clean-2e16-int16", label: "Linear SVM, window features, 2^16 slots", mb: 2.2 },
  { folder: "linearsvc-window-v1-full-int16", label: "Linear SVM, window features, 2^18 slots", mb: 8.9 },
  { folder: "bertimbau-base-ud-int8", label: "BERTimbau base, UD treebanks, int8", mb: 109 },
  { folder: "bertimbau-base-full-int8", label: "BERTimbau base, all corpora, int8", mb: 109 },
  { folder: "bertimbau-base-pt-br-int8", label: "BERTimbau base, pt-BR corpora, int8", mb: 109 },
  { folder: "bertimbau-base-pt-pt-int8", label: "BERTimbau base, pt-PT corpora, int8", mb: 179 },
  { folder: "linearsvc-morph-v1-clean-2e16-int16", label: "Linear SVM, morphology features, 2^16 slots", mb: 2.2, py: true },
  { folder: "bilstm-morph-v1-clean-int8", label: "Character BiLSTM, morphology features, int8", mb: 36.6, py: true },
  { folder: "nupyml-hashed-linear-morph-v1-clean-int8", label: "nupyml hashed linear, morphology features, int8", mb: 4.5, py: true },
  { folder: "nupyml-perceptron-morph-v1-clean-int8", label: "nupyml perceptron with Viterbi, morphology features, int8", mb: 4.5, py: true },
  { folder: "nupyml-memm-morph-v1-clean-int8", label: "nupyml MEMM with Viterbi, morphology features, int8", mb: 4.5, py: true },
  { folder: "nupyml-hmm-morph-v1-clean-int8", label: "nupyml HMM with Viterbi, morphology features, int8", mb: 9.2, py: true },
];
// tugalex loads datasets from Hugging Face at run time, which the Python runtime of the page cannot do.
const PYTHON_ONLY = ["linearsvc-lex-v1-full-int16 (tugamorph, tugalex)"];
const PY_RUNTIME_MB = 10;

// One hue for each UPOS tag.
const HUES = { ADJ: 30, ADP: 200, ADV: 50, AUX: 280, CCONJ: 170, DET: 330, INTJ: 0, NOUN: 215, NUM: 100,
  PART: 250, PRON: 310, PROPN: 190, PUNCT: 0, SCONJ: 150, SYM: 20, VERB: 130, X: 0 };
const GREY = new Set(["PUNCT", "X", "INTJ"]);

const $ = (id) => document.getElementById(id);
const status = (text, error = false) => { $("status").textContent = text; $("status").classList.toggle("error", error); };

const [version, data] = await Promise.all(["version.json", "data.json"].map((f) => fetch(f).then((r) => r.json())));
const tokenize = makeTokenizer(data.abbreviations);
const splitWords = makeSplitWords(data.contractions);
const base = `https://huggingface.co/${version.models_repo}/resolve/${version.models_revision}`;
$("version").textContent = version.tugatagger;
$("revision").textContent = version.models_revision.slice(0, 10);

for (const m of MODELS) {
  $("model").add(new Option(`${m.label} (${m.mb} MB)`, m.folder));
}
const group = document.createElement("optgroup");
group.label = "Python only";
for (const name of PYTHON_ONLY) { const o = new Option(name, ""); o.disabled = true; group.append(o); }
$("model").append(group);

function showNote() {
  const m = MODELS.find((x) => x.folder === $("model").value);
  const python = m.py ? ` It runs Python in the browser (Pyodide, ${PY_RUNTIME_MB} MB on the first load of any such model).` : "";
  $("model-note").textContent = (m.mb > 20
    ? `Download of ${m.mb} MB on first use; the browser keeps it afterwards. The first tag is slower than the next ones.`
    : `Download of ${m.mb} MB.`) + python;
}
$("model").addEventListener("change", showNote);
showNote();

function fillDemos() {
  const box = $("demos");
  box.replaceChildren();
  DEMOS[$("lang").value].forEach((sentence, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = String(i + 1);
    b.title = sentence;
    b.addEventListener("click", () => { $("text").value = sentence; });
    box.append(b);
  });
  $("text").value = DEMOS[$("lang").value][0];
}
$("lang").addEventListener("change", fillDemos);
fillDemos();

let ort = null;
let glue = null;
const models = new Map();

// Pyodide with numpy, the pinned packages and `space/pytagger.py`, loaded at the first model that needs Python.
async function getPython() {
  if (!glue) {
    status("Loading Python runtime…");
    const { loadPyodide } = await import(`${PYODIDE_URL}pyodide.mjs`);
    const pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
    status("Installing numpy…");
    await pyodide.loadPackage(["numpy", "micropip"]);
    status("Installing tugatagger…");
    await pyodide.pyimport("micropip").install(PY_PACKAGES);
    pyodide.FS.writeFile("pytagger.py", await fetch("pytagger.py").then((r) => r.text()));
    glue = pyodide.pyimport("pytagger");
  }
  return glue;
}

async function getModel(folder) {
  if (!models.has(folder)) {
    if (!ort) {
      ort = await import(`${ORT_URL}ort.wasm.min.mjs`);
      ort.env.wasm.wasmPaths = ORT_URL;
      ort.env.wasm.numThreads = 1;
    }
    const start = performance.now();
    const spec = MODELS.find((m) => m.folder === folder);
    const load = spec.py ? (...args) => getPython().then((g) => loadPythonModel(ort, g, ...args)) : (...args) => loadModel(ort, ...args);
    const model = await load(base, folder, (done, total) =>
      status(total ? `Downloading ${(done / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB` : `Downloading ${(done / 1e6).toFixed(1)} MB`));
    status("Starting the model");
    models.set(folder, { model, loadMs: performance.now() - start });
  }
  return models.get(folder);
}

function chip(token, upos) {
  const el = document.createElement("span");
  el.className = "chip";
  const hue = HUES[upos] ?? 0;
  const sat = GREY.has(upos) ? 0 : 70;
  el.style.background = `hsl(${hue} ${sat}% 90%)`;
  el.style.borderColor = `hsl(${hue} ${sat}% 45%)`;
  el.style.color = "#1d2330";
  el.innerHTML = "<b></b><small></small>";
  el.firstChild.textContent = token;
  el.lastChild.textContent = upos;
  return el;
}

function show(tokens, tagged, wordCount, ms, loadMs) {
  $("chips").replaceChildren(...tagged.map(([t, u]) => chip(t, u)));
  const rows = tagged.map(([t, u], i) => {
    const tr = document.createElement("tr");
    const cells = [String(i + 1), t, u, splitWords(t).join(" ")];
    for (const c of cells) { const td = document.createElement("td"); td.textContent = c; tr.append(td); }
    return tr;
  });
  $("table").tBodies[0].replaceChildren(...rows);
  $("table").hidden = false;
  $("stats").textContent =
    `${tokens.length} tokens (${wordCount} words) in ${ms.toFixed(1)} ms, ${(tokens.length / (ms / 1000)).toFixed(0)} tokens/s. ` +
    `Model load: ${(loadMs / 1000).toFixed(2)} s.`;
}

async function run() {
  const text = $("text").value;
  const tokens = tokenize(text);
  if (!tokens.length) { status("Type a sentence first.", true); return; }
  $("tag").disabled = true;
  try {
    const { model, loadMs } = await getModel($("model").value);
    const words = tokens.flatMap(splitWords);
    const start = performance.now();
    const tagged = await tagSurface(tokens, splitWords, (w) => model.tagWords(w));
    show(tokens, tagged, words.length, performance.now() - start, loadMs);
    status("");
  } catch (e) {
    status(`Error: ${e.message}`, true);
  } finally {
    $("tag").disabled = false;
  }
}
$("tag").addEventListener("click", run);

// ?model=<folder>&text=<text> prefills the form and tags at once.
const query = new URLSearchParams(location.search);
if (query.has("model") && MODELS.some((m) => m.folder === query.get("model"))) { $("model").value = query.get("model"); showNote(); }
if (query.has("text")) { $("text").value = query.get("text"); run(); }
