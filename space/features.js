// JavaScript port of tugatagger/span.py (tokenizer, syntactic-word split), tugatagger/features.py
// (window-v1) and tugatagger/wordpiece.py. space/test_parity.mjs checks it against space/fixture.json.

const LETTER = "[\\p{L}\\p{Nl}\\p{No}]"; // Python [^\W\d_]
const WORD_CHAR = "[\\p{L}\\p{N}_]"; // Python \w
const ALNUM_CHAR = "[\\p{L}\\p{N}]"; // Python [^\W_]
const NOT_WORD_SPACE = "[^\\p{L}\\p{N}_\\s]"; // Python [^\w\s]
const UPPER = "A-ZÀ-ÖØ-Þ";
const DIGITS = "\\p{Nd}"; // Python \d
const NUMBER = `${DIGITS}+(?:[.,:/-]${DIGITS}+)*`;
const ADDRESS =
  "(?:https?://|www\\.)\\S*[^\\s.,;:!?)\\]}'\"»]|[\\p{L}\\p{N}_.+-]+@[\\p{L}\\p{N}_][\\p{L}\\p{N}_-]*(?:\\.[\\p{L}\\p{N}_-]+)+";
const SOCIAL = `[#@]${LETTER}${WORD_CHAR}*|\\$${LETTER}+${DIGITS}{1,2}(?!${WORD_CHAR})`;
const EMOTICON = `(?<!\\S)(?:[:;=]-?[()DPp]|,\\)|=>)(?!${WORD_CHAR})|\\(\\.\\.\\.\\)|\\[\\.\\.\\.\\]`;
const CURRENCY = `(?<!${WORD_CHAR})(?:US|CR|Cr|R)\\$`;
const ALNUM =
  `${DIGITS}+(?:[.,]${DIGITS}+)*(?:${LETTER}|°)${ALNUM_CHAR}*(?:,${DIGITS}+${ALNUM_CHAR}*)*` +
  `|${LETTER}+(?:-${LETTER}+)*-?${DIGITS}${ALNUM_CHAR}*(?:-${ALNUM_CHAR}+)*(?![.,]${DIGITS})`;

const escapeRe = (s) => s.replace(/[\\^$.*+?()[\]{}|/]/g, "\\$&");

// Same alternatives, in the same order, as _TOKEN of tugatagger/span.py.
export function makeTokenizer(abbreviations) {
  const abbr = Object.keys(abbreviations).sort((a, b) => b.length - a.length).map(escapeRe);
  const source = [
    ADDRESS, SOCIAL, EMOTICON, CURRENCY, ALNUM, NUMBER,
    `(?<!${ALNUM_CHAR})(?:` +
      `${LETTER}{1,3}(?:\\.(?![${UPPER}]${LETTER})${LETTER}{1,3})+\\.?` +
      "|" + abbr.join("|") +
      `|[${UPPER}]\\.(?=\\s+(?:${LETTER}|--?\\s))` +
    ")",
    `${LETTER}+(?:/${LETTER}+)+`,
    `(?<!${WORD_CHAR})[cp]/(?!${WORD_CHAR})`,
    `^[a-z]\\)`,
    `${LETTER}+-(?=\\s)`,
    `${LETTER}+(?:[-'’]${LETTER}+)*`,
    `(?<=\\s)-${LETTER}+`,
    `(${NOT_WORD_SPACE})\\1+`,
    NOT_WORD_SPACE, "_",
  ].join("|");
  const re = new RegExp(source, "gu");
  return (text) => Array.from(text.matchAll(re), (m) => m[0]);
}

// ---- syntactic words ------------------------------------------------------------------------

const INFINITIVE_ENDINGS = { "á": "ar", "ê": "er", "í": "ir", "ô": "or" };
const COMBINED = {};
for (const full of ["lhe", "me", "te"]) {
  for (const art of ["o", "a", "os", "as"]) COMBINED[(full === "lhe" ? "lh" : full[0]) + art] = [full, art];
}
const ENCLITIC_FORMS = new Set(
  "me te se o a os as lo la los las lhe lhes nos vos no na nas".split(" ").concat(Object.keys(COMBINED)));

const cp = (s) => Array.from(s);
const isUpperChar = (c) => /^\p{Uppercase}$/u.test(c);
// Python str.isupper: some cased character and no lower-case one.
const isUpperStr = (s) => s !== s.toLowerCase() && s === s.toUpperCase();
const capitalize = (s) => { const [h, ...t] = cp(s); return h.toUpperCase() + t.join(""); };

function splitClitics(token) {
  const [head0, ...tail] = token.split("-");
  if (!head0 || !tail.length || !tail.every((t) => ENCLITIC_FORMS.has(t.toLowerCase()))) return [];
  let head = head0;
  if (["lo", "la", "los", "las"].includes(tail[0].toLowerCase())) {
    const h = cp(head);
    if (head.toLowerCase() === "pô") head = h.slice(0, -1).join("") + "ôr";
    else if (h.length > 2 && h[h.length - 1].toLowerCase() in INFINITIVE_ENDINGS) {
      head = h.slice(0, -1).join("") + INFINITIVE_ENDINGS[h[h.length - 1].toLowerCase()];
    }
  }
  const words = [head];
  for (const t of tail) words.push(...(COMBINED[t.toLowerCase()] ?? [t.toLowerCase()]));
  return words;
}

export function makeSplitWords(contractions) {
  return function splitWords(token) {
    const parts = Object.hasOwn(contractions, token.toLowerCase()) ? contractions[token.toLowerCase()] : null;
    if (parts === null) {
      const words = splitClitics(token);
      return words.length ? words : [token];
    }
    if (cp(token).length > 1 && isUpperStr(token)) return parts.map((p) => p.toUpperCase());
    return [isUpperChar(cp(token)[0]) ? capitalize(parts[0]) : parts[0], ...parts.slice(1)];
  };
}

// (surface token, tag) pairs: a token keeps the tag of its first syntactic word.
export async function tagSurface(tokens, splitWords, tagWords) {
  const words = [], first = [];
  for (const t of tokens) { first.push(words.length); words.push(...splitWords(t)); }
  const tags = await tagWords(words);
  return tokens.map((t, i) => [t, tags[first[i]]]);
}

// ---- window-v1 ------------------------------------------------------------------------------

const TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  TABLE[n] = c >>> 0;
}
const ENCODER = new TextEncoder();

// CRC-32 of the UTF-8 bytes, as Python zlib.crc32.
export function crc32(str) {
  let c = 0xffffffff;
  for (const b of ENCODER.encode(str)) c = TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

// Python str.isdigit: decimal digits and the other characters with numeric type Digit.
const DIGIT = `[\\p{Nd}\\u{b2}-\\u{b3}\\u{b9}\\u{1369}-\\u{1371}\\u{19da}\\u{2070}\\u{2074}-\\u{2079}\\u{2080}-\\u{2089}\\u{2460}-\\u{2468}\\u{2474}-\\u{247c}\\u{2488}-\\u{2490}\\u{24ea}\\u{24f5}-\\u{24fd}\\u{24ff}\\u{2776}-\\u{277e}\\u{2780}-\\u{2788}\\u{278a}-\\u{2792}\\u{10a40}-\\u{10a43}\\u{10e60}-\\u{10e68}\\u{11052}-\\u{1105a}\\u{1f100}-\\u{1f10a}]`;
const DIGIT_RE = new RegExp(`^${DIGIT}$`, "u");
const isDigitChar = (c) => DIGIT_RE.test(c);
const isDigitStr = (w) => w.length > 0 && [...w].every(isDigitChar);
const isAlnumChar = (c) => /^[\p{L}\p{N}]$/u.test(c);
// Python str.istitle.
function isTitle(w) {
  let prevCased = false, any = false;
  for (const c of w) {
    if (/^[\p{Uppercase}\p{Lt}]$/u.test(c)) { if (prevCased) return false; prevCased = any = true; }
    else if (/^\p{Lowercase}$/u.test(c)) { if (!prevCased) return false; prevCased = any = true; }
    else prevCased = false;
  }
  return any;
}

function shape(word) {
  const out = [];
  for (const ch of word) {
    const c = /^\p{Uppercase}$/u.test(ch) ? "X" : /^\p{L}$/u.test(ch) ? "x" : isDigitChar(ch) ? "d" : ch;
    if (!out.length || out[out.length - 1] !== c) out.push(c);
  }
  return out.join("");
}

const PAD_LEFT = ["<s2>", "<s1>"];
const PAD_RIGHT = ["</s1>", "</s2>"];
const pyBool = (b) => (b ? "True" : "False");

export function tokenFeatures(lower, words, i) {
  const word = words[i], low = cp(lower[i]), n = lower.length;
  return [
    "bias",
    `w-2=${i >= 2 ? lower[i - 2] : PAD_LEFT[i]}`,
    `w-1=${i >= 1 ? lower[i - 1] : PAD_LEFT[1]}`,
    `w0=${lower[i]}`,
    `w+1=${i + 1 < n ? lower[i + 1] : PAD_RIGHT[0]}`,
    `w+2=${i + 2 < n ? lower[i + 2] : PAD_RIGHT[i + 2 - n]}`,
    ...[1, 2, 3, 4].map((k) => `p${k}=${low.slice(0, k).join("")}`),
    ...[1, 2, 3, 4].map((k) => `s${k}=${low.slice(-k).join("")}`),
    `shape=${shape(word)}`,
    `digit=${pyBool(isDigitStr(word))}`,
    `punct=${pyBool(!cp(word).some(isAlnumChar))}`,
    `title=${pyBool(isTitle(word))}`,
    `bos=${pyBool(i === 0)}`,
    `eos=${pyBool(i === words.length - 1)}`,
  ];
}

// Hashed feature ids, one row of 20 per token.
export function windowV1(tokens, dim) {
  const lower = tokens.map((t) => t.toLowerCase());
  return tokens.map((_, i) => tokenFeatures(lower, tokens, i).map((f) => crc32(f) % dim));
}

// ---- WordPiece (BertNormalizer, BertPreTokenizer, WordPiece) --------------------------------

const WHITESPACE = new Set([0x9, 0xa, 0xb, 0xc, 0xd, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003,
  0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000]);
const KEPT = new Set([0x890, 0x891, 0x8e2, 0x110cd, ...Array.from({ length: 16 }, (_, k) => 0x13430 + k)]);
const CJK = [[0x4e00, 0x9fff], [0x3400, 0x4dbf], [0x20000, 0x2a6df], [0x2a700, 0x2b73f], [0x2b740, 0x2b81f],
  [0x2b920, 0x2ceaf], [0xf900, 0xfaff], [0x2f800, 0x2fa1f]];
const isCjk = (n) => CJK.some(([lo, hi]) => lo <= n && n <= hi);
const isOther = (c) => /^[\p{Cc}\p{Cf}\p{Cs}\p{Co}]$/u.test(c);
const isPunct = (c) => {
  const n = c.codePointAt(0);
  return (n < 128 && !/[0-9A-Za-z]/.test(c) && c > " " && n !== 0x7f) || /^\p{P}$/u.test(c);
};

export class WordPiece {
  constructor(spec) {
    const { normalizer: norm, pre_tokenizer: pre, model } = spec;
    if (norm.type !== "BertNormalizer" || pre.type !== "BertPreTokenizer" || model.type !== "WordPiece") {
      throw new Error("Only BertNormalizer, BertPreTokenizer and WordPiece are supported");
    }
    this.cleanText = norm.clean_text;
    this.chinese = norm.handle_chinese_chars;
    this.lowercase = norm.lowercase;
    this.stripAccents = norm.strip_accents ?? this.lowercase;
    this.vocab = new Map(Object.entries(model.vocab));
    this.prefix = model.continuing_subword_prefix;
    this.maxChars = model.max_input_chars_per_word;
    this.unk = this.vocab.get(model.unk_token);
    this.added = new Map(spec.added_tokens.map((t) => [t.content, t.id]));
    const names = [...this.added.keys()].sort((a, b) => b.length - a.length).map(escapeRe);
    this.addedRe = names.length ? new RegExp(names.join("|"), "gu") : null;
    this.cache = new Map();
  }

  tokenToId(token) { return this.added.get(token) ?? this.vocab.get(token); }

  normalize(text) {
    let out = "";
    for (let c of text) {
      const n = c.codePointAt(0);
      if (this.cleanText) {
        if (n === 0 || n === 0xfffd || (!"\t\n\r".includes(c) && isOther(c) && !KEPT.has(n))) continue;
        if (WHITESPACE.has(n)) c = " ";
      }
      if (this.chinese && isCjk(n)) c = ` ${c} `;
      out += c;
    }
    if (this.stripAccents) out = out.normalize("NFD").replace(/\p{Mn}/gu, "");
    return this.lowercase ? out.toLowerCase() : out;
  }

  preTokenize(text) {
    const pieces = [];
    let cur = "";
    for (const c of text) {
      if (WHITESPACE.has(c.codePointAt(0)) || isPunct(c)) {
        if (cur) { pieces.push(cur); cur = ""; }
        if (!WHITESPACE.has(c.codePointAt(0))) pieces.push(c);
      } else cur += c;
    }
    if (cur) pieces.push(cur);
    return pieces;
  }

  wordpiece(word) {
    const w = cp(word);
    if (w.length > this.maxChars) return [this.unk];
    const ids = [];
    let start = 0;
    while (start < w.length) {
      let end = w.length, found = null;
      while (end > start) {
        const piece = (start === 0 ? "" : this.prefix) + w.slice(start, end).join("");
        if (this.vocab.has(piece)) { found = this.vocab.get(piece); break; }
        end--;
      }
      if (found === null) return [this.unk];
      ids.push(found);
      start = end;
    }
    return ids;
  }

  // Ids of one word without [CLS] and [SEP].
  encode(word) {
    if (this.cache.has(word)) return this.cache.get(word);
    const ids = [];
    let last = 0;
    const spans = this.addedRe ? [...word.matchAll(this.addedRe)] : [];
    for (const m of [...spans, null]) {
      const plain = word.slice(last, m ? m.index : word.length);
      for (const piece of this.preTokenize(this.normalize(plain))) ids.push(...this.wordpiece(piece));
      if (m) { ids.push(this.added.get(m[0])); last = m.index + m[0].length; }
    }
    this.cache.set(word, ids);
    return ids;
  }
}

// Chunks of whole words that fit in maxPositions pieces: { inputIds, first }.
export function wordpieceV1(tokens, tokenizer, maxPositions) {
  const [cls, sep, unk] = ["[CLS]", "[SEP]", "[UNK]"].map((t) => tokenizer.tokenToId(t));
  const room = maxPositions - 2;
  const chunks = [];
  let ids = [], first = [];
  const close = () => { if (first.length) chunks.push({ inputIds: [cls, ...ids, sep], first }); };
  for (const word of tokens) {
    let pieces = tokenizer.encode(word);
    if (!pieces.length) pieces = [unk];
    pieces = pieces.slice(0, room);
    if (ids.length + pieces.length > room) { close(); ids = []; first = []; }
    first.push(ids.length + 1);
    ids.push(...pieces);
  }
  close();
  return chunks;
}
