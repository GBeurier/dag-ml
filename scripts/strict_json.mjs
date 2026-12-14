const MAX_PAYLOAD = 134217728;
const requireCondition = (ok, message) => { if (!ok) throw new Error(message); };
const boundedText = (value, bound) => typeof value === "string" && new TextEncoder().encode(value).length > 0 && new TextEncoder().encode(value).length <= bound;
/** Reject duplicate fields and nonfinite numbers before ordinary JSON decoding. */
export function strictJson(text, rawMember = null) {
  requireCondition(boundedText(text, MAX_PAYLOAD), "Bounded UTF-8 JSON required");
  let i = 0, memberToken;
  const whitespace = () => { while (/\s/.test(text[i] ?? "") && i < text.length) i++; };
  const string = () => {
    const start = i++;
    while (i < text.length) { const c = text[i++]; if (c === "\\") i++; else if (c === '"') return JSON.parse(text.slice(start, i)); }
    throw new Error("Unterminated JSON string");
  };
  const value = depth => {
    requireCondition(depth <= 128, "JSON nesting budget exceeded"); whitespace();
    if (text[i] === '"') { string(); return; }
    if (text[i] === "{" || text[i] === "[") {
      const isObject = text[i++] === "{", end = isObject ? "}" : "]", seen = new Set();
      whitespace(); if (text[i] === end) { i++; return; }
      while (i < text.length) {
        let key;
        if (isObject) { requireCondition(text[i] === '"', "Expected JSON key"); key = string(); requireCondition(!seen.has(key), "Duplicate JSON key"); seen.add(key); whitespace(); requireCondition(text[i++] === ":", "Expected colon"); }
        whitespace(); const first = i; value(depth + 1);
        if (isObject && depth === 0 && key === rawMember) memberToken = text.slice(first, i);
        whitespace(); if (text[i] === end) { i++; return; }
        requireCondition(text[i++] === ",", "Expected comma"); whitespace();
      }
      throw new Error("Incomplete JSON container");
    }
    const match = /^(?:null|true|false|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)/.exec(text.slice(i));
    requireCondition(match !== null, "Invalid JSON value");
    if (!/^(null|true|false)$/.test(match[0])) requireCondition(Number.isFinite(Number(match[0])), "Nonfinite JSON number");
    i += match[0].length;
  };
  value(0); whitespace(); requireCondition(i === text.length, "Trailing JSON data");
  if (rawMember !== null) { requireCondition(typeof rawMember === "string" && memberToken !== undefined, "Missing raw JSON member"); return memberToken; }
  return JSON.parse(text);
}
