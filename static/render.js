(() => {
  "use strict";

  // Safe Markdown + LaTeX renderer for text that comes from AI models.
  // Order matters: math is taken out first (so Markdown cannot break it), the HTML is
  // sanitized, and only then is math drawn into plain text nodes.

  const ALLOWED_TAGS = [
    "p", "br", "hr", "h1", "h2", "h3", "h4", "h5", "h6", "div", "span",
    "strong", "b", "em", "i", "u", "s", "del", "sub", "sup", "mark", "small",
    "ul", "ol", "li", "blockquote", "pre", "code", "a",
    "table", "thead", "tbody", "tr", "th", "td", "caption",
  ];
  const ALLOWED_ATTR = ["href", "class", "align", "colspan", "rowspan", "start"];

  // Fenced code (also while still streaming, i.e. not closed yet) and inline code
  const CODE_RE = /(^[ \t]*```[\s\S]*?(?:^[ \t]*```[ \t]*$|$(?![\s\S]))|`[^`\n]+`)/gm;

  const ENVIRONMENTS =
    "equation|align|aligned|alignat|gather|gathered|split|cases|rcases|array|matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix|CD";

  const MATH_RE = new RegExp(
    [
      "\\$\\$([\\s\\S]+?)\\$\\$",
      "\\\\\\[([\\s\\S]+?)\\\\\\]",
      `(\\\\begin\\{(${ENVIRONMENTS})(\\*?)\\}[\\s\\S]+?\\\\end\\{\\4\\5\\})`,
      "\\\\\\(([\\s\\S]+?)\\\\\\)",
      // A closing $ is not followed by a digit, so "$5-$10" stays as money
      "(?<![\\\\$])\\$(?![\\s$])((?:\\\\.|[^\\n$\\\\])+?)(?<!\\s)\\$(?!\\d)",
      // Chemistry / units written without $...$
      "(\\\\(?:ce|pu)\\{(?:[^{}]|\\{(?:[^{}]|\\{[^{}]*\\})*\\})*\\})",
    ].join("|"),
    "g"
  );

  // Invisible characters around the parts to highlight; they survive Markdown and sanitizing
  const OPEN = "\uE000";
  const CLOSE = "\uE001";

  function addMarks(text, parts) {
    const ranges = [];
    parts.forEach((part) => {
      for (let i = text.indexOf(part); part && i >= 0; i = text.indexOf(part, i + part.length)) {
        // At the start of a line, stay behind list, heading and table signs so they keep working
        const lead = i === 0 || text[i - 1] === "\n" ? /^\s*(?:(?:#+|[-*+>]|\d+[.)])\s+|\|\s*)?/.exec(part)[0].length : 0;
        if (lead < part.length) ranges.push([i + lead, i + part.length]);
      }
    });
    ranges.sort((a, b) => a[0] - b[0]);
    let out = "";
    let at = 0;
    for (const [start, end] of ranges) {
      if (start < at) continue; // overlaps the previous one
      out += text.slice(at, start) + OPEN + text.slice(start, end) + CLOSE;
      at = end;
    }
    return out + text.slice(at);
  }

  function drawMarks(root) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    let open = false; // a part can run through several nodes, e.g. when it is half bold
    nodes.forEach((node) => {
      if (!open && !node.data.includes(OPEN)) return;
      const frag = document.createDocumentFragment();
      node.data.split(/([\uE000\uE001])/).forEach((piece) => {
        if (piece === OPEN || piece === CLOSE) open = piece === OPEN;
        else if (open && piece.trim()) {
          const mark = document.createElement("mark");
          mark.className = "unsure";
          mark.textContent = piece;
          frag.append(mark);
        } else frag.append(piece);
      });
      node.replaceWith(frag);
    });
  }

  function isInMath(text, index) {
    return [...text.matchAll(MATH_RE)].some((m) => m.index <= index && index < m.index + m[0].length);
  }

  function extractMath(text, store) {
    return text.replace(MATH_RE, (all, dollars, brackets, env, _name, _star, parens, inline, chem) => {
      const display = dollars ?? brackets ?? env;
      const clean = (t) => t.replace(/[\uE000\uE001]/g, "");
      const opens = all.split(OPEN).length;
      const closes = all.split(CLOSE).length;
      store.push({
        tex: clean(display ?? parens ?? inline ?? chem),
        display: display !== undefined,
        raw: clean(all),
        unsure: opens > 1 || closes > 1, // colours inside a formula can break it, so all of it is marked
      });
      // A part that starts or ends inside this formula continues in the text around it
      return `${opens > closes ? OPEN : ""}@@MATH_${store.length - 1}@@${closes > opens ? CLOSE : ""}`;
    });
  }

  function protectMath(text, store) {
    // split() with one capture group: odd items are code and must stay untouched
    return text
      .split(CODE_RE)
      .map((part, i) => (i % 2 ? part : extractMath(part || "", store)))
      .join("");
  }

  function drawMath(root, store, forceInline = false) {
    if (!store.length) return;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) {
      if (walker.currentNode.data.includes("@@MATH_")) nodes.push(walker.currentNode);
    }
    nodes.forEach((node) => {
      const frag = document.createDocumentFragment();
      node.data.split(/@@MATH_(\d+)@@/).forEach((part, i) => {
        const item = i % 2 ? store[Number(part)] : null;
        if (!item) {
          if (part) frag.append(i % 2 ? `@@MATH_${part}@@` : part);
          return;
        }
        const span = document.createElement("span");
        if (item.unsure) span.className = item.display && !forceInline ? "unsure unsure-block" : "unsure";
        try {
          window.katex.render(item.tex, span, {
            displayMode: item.display && !forceInline,
            throwOnError: false,
            strict: false,
            trust: false,
          });
        } catch {
          span.textContent = item.raw;
        }
        frag.append(span);
      });
      node.replaceWith(frag);
    });
  }

  let hooksReady = false;
  function initHooks() {
    if (hooksReady) return;
    hooksReady = true;
    window.DOMPurify.addHook("uponSanitizeAttribute", (_node, data) => {
      // Model output must not be able to reuse the app's own CSS classes
      if (data.attrName === "class" && !/^language-[\w+#-]+$/.test(data.attrValue)) data.keepAttr = false;
    });
    window.DOMPurify.addHook("afterSanitizeAttributes", (node) => {
      if (node.tagName === "A") {
        node.setAttribute("target", "_blank");
        node.setAttribute("rel", "noopener noreferrer");
      }
    });
  }

  // highlight: parts of the source to mark in yellow
  function renderRich(targetEl, source, { highlight = [] } = {}) {
    const text = String(source || "").replace(/[\uE000\uE001]/g, "");
    if (!window.marked || !window.DOMPurify) {
      // Library blocked or offline: plain text is safe, raw HTML is not
      targetEl.textContent = text;
      targetEl.style.whiteSpace = "pre-wrap";
      return;
    }
    targetEl.style.whiteSpace = "";
    initHooks();

    const store = [];
    const html = window.marked.parse(protectMath(highlight.length ? addMarks(text, highlight) : text, store), { breaks: true });
    const frag = window.DOMPurify.sanitize(html, {
      ALLOWED_TAGS,
      ALLOWED_ATTR,
      ALLOW_DATA_ATTR: false,
      ALLOW_ARIA_ATTR: false,
      RETURN_DOM_FRAGMENT: true,
    });

    if (highlight.length) drawMarks(frag);
    drawMath(frag, store);

    frag.querySelectorAll("table").forEach((table) => {
      const wrap = document.createElement("div");
      wrap.className = "table-scroll";
      table.replaceWith(wrap);
      wrap.append(table);
    });
    if (window.hljs) {
      frag.querySelectorAll("pre code[class^='language-']").forEach((el) => {
        const lang = el.className.slice("language-".length);
        if (window.hljs.getLanguage(lang)) window.hljs.highlightElement(el);
      });
    }
    targetEl.replaceChildren(frag);
  }

  // One-line preview (history titles): math only, no Markdown
  function renderInline(targetEl, source) {
    const store = [];
    targetEl.textContent = extractMath(String(source || ""), store);
    drawMath(targetEl, store, true);
  }

  window.ISearchRender = { renderRich, renderInline, protectMath, isInMath };
})();
