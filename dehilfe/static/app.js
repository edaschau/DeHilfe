// DeHilfe Zero-Build Vanilla ES Module Client
import { PRACTICE_TEXTS } from "/static/practice_texts.js";
const editor = document.getElementById("editor");
const editorBackdrop = document.getElementById("editorBackdrop");
const caretMirror = document.getElementById("caretMirror");
const editorWrapper = document.getElementById("editorWrapper");
const suggestPopup = document.getElementById("suggestPopup");
const enInputRow = document.getElementById("enInputRow");
const enQueryInput = document.getElementById("enQueryInput");
const suggestHeader = document.getElementById("suggestHeader");
const suggestList = document.getElementById("suggestList");

const casePopup = document.getElementById("casePopup");
const enModeBtn = document.getElementById("enModeBtn");
const caseMenuBtn = document.getElementById("caseMenuBtn");
const caseBaseInfo = document.getElementById("caseBaseInfo");
const caseConstituentTabs = document.getElementById("caseConstituentTabs");
const caseOptionsList = document.getElementById("caseOptionsList");
const scopeConstituentBtn = document.getElementById("scopeConstituentBtn");
const scopeSentenceBtn = document.getElementById("scopeSentenceBtn");

const rewritePopup = document.getElementById("rewritePopup");
const rewriteHeader = document.getElementById("rewriteHeader");
const rewriteList = document.getElementById("rewriteList");
const rewriteModelInfo = document.getElementById("rewriteModelInfo");
const rewriteBtn = document.getElementById("rewriteBtn");

const syntaxEngineSelect = document.getElementById("syntaxEngineSelect");
const promptModelSelect = document.getElementById("promptModelSelect");
const enRankerSelect = document.getElementById("enRankerSelect");
const compareBtn = document.getElementById("compareBtn");
const articlesRefBtn = document.getElementById("articlesRefBtn");
const closeCompareBtn = document.getElementById("closeCompareBtn");

const modeIndicator = document.getElementById("modeIndicator");
const modeLabel = document.getElementById("modeLabel");
const slotReasonText = document.getElementById("slotReasonText");
const detCheckBadge = document.getElementById("detCheckBadge");
const promptLatencyPill = document.getElementById("promptLatencyPill");
const syntaxLatencyPill = document.getElementById("syntaxLatencyPill");
const ltLatencyPill = document.getElementById("ltLatencyPill");

const annotatedTokens = document.getElementById("annotatedTokens");
const ltCountBadge = document.getElementById("ltCountBadge");
const ltIssuesList = document.getElementById("ltIssuesList");

const lexiconSearchForm = document.getElementById("lexiconSearchForm");
const paradigmInput = document.getElementById("paradigmInput");
const paradigmContent = document.getElementById("paradigmContent");
const comparePanel = document.getElementById("comparePanel");
const compareContent = document.getElementById("compareContent");

let englishMode = false;
let currentSuggestions = [];
let selectedIndex = 0;
let userNavigatedSuggestions = false;
let replaceRange = [0, 0];
let savedCursorPos = 0;

// Live highlight state merged into #editorBackdrop
let sentenceDetChecks = [];
let livePromptDetCheck = null;
let ltMatchesCache = [];
let ltSnapshotText = ""; // text the cached LanguageTool offsets belong to
let detSnapshotText = ""; // text the cached determiner checks belong to
let ltFocusPending = false; // caret moved into a flagged span -> show corrections first
let latestSyntaxPayload = { engine: "spacy_valency", tokens: [], latency_ms: 0 };

// Case Switcher (Alt+K / Alt+C) state
let caseMenuOpen = false;
let caseMenuScope = "constituent"; // "constituent" | "sentence"
let caseState = null;
let selectedCaseIndex = 0;
let caseAbort = null;

// Rewrite (Alt+R) state
let rewriteOpen = false;
let rewriteState = null;
let rewriteIndex = 0;
let rewriteAbort = null;

let promptTimer = null;
let fastSyntaxTimer = null;
let grammarTimer = null;
let promptAbort = null;
let fastSyntaxAbort = null;
let grammarAbort = null;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function syncBackdropGeometry() {
  editorBackdrop.scrollTop = editor.scrollTop;
  editorBackdrop.scrollLeft = editor.scrollLeft;
}

function renderEditorBackdrop() {
  const text = editor.value || "";
  if (!text) {
    editorBackdrop.innerHTML = "";
    return;
  }

  // Build prioritized highlight intervals:
  // priority 4 = active constituent in Alt+K menu
  // priority 3 = live typing determiner check (green valid / red invalid while typing noun)
  // priority 2 = completed NP determiner checks across text
  // priority 1 = LanguageTool wavy error spans
  const rawIntervals = [];

  if (caseMenuOpen && caseState?.active_constituent?.span) {
    const [s, e] = caseState.active_constituent.span;
    if (e > s && e <= text.length) {
      rawIntervals.push({ start: s, end: e, cls: "hl-active-constituent", priority: 4 });
    }
  }

  if (livePromptDetCheck?.span) {
    const [s, e] = livePromptDetCheck.span;
    if (e > s && e <= text.length) {
      rawIntervals.push({
        start: s,
        end: e,
        cls: livePromptDetCheck.status === "valid" ? "hl-det-valid" : "hl-det-invalid",
        priority: 3,
      });
    }
  }

  for (const dc of sentenceDetChecks) {
    const [s, e] = dc.span || [0, 0];
    if (e > s && e <= text.length) {
      rawIntervals.push({
        start: s,
        end: e,
        cls: dc.status === "valid" ? "hl-det-valid" : "hl-det-invalid",
        priority: 2,
      });
    }
  }

  for (const m of ltMatchesCache) {
    const s = Number(m.offset || 0);
    const e = Number(m.end || s + Number(m.length || 0));
    if (e > s && e <= text.length) {
      rawIntervals.push({ start: s, end: e, cls: "hl-lt-error", priority: 1 });
    }
  }

  // Select non-overlapping intervals cleanly (highest priority wins)
  rawIntervals.sort((a, b) => b.priority - a.priority || a.start - b.start);
  const chosen = [];
  for (const iv of rawIntervals) {
    if (!chosen.some((c) => iv.start < c.end && iv.end > c.start)) {
      chosen.push(iv);
    }
  }
  chosen.sort((a, b) => a.start - b.start);

  let html = "";
  let cursor = 0;
  for (const iv of chosen) {
    if (iv.start > cursor) {
      html += escapeHtml(text.slice(cursor, iv.start));
    }
    html += `<mark class="${iv.cls}">${escapeHtml(text.slice(iv.start, iv.end))}</mark>`;
    cursor = iv.end;
  }
  if (cursor < text.length) {
    html += escapeHtml(text.slice(cursor));
  }
  if (text.endsWith("\n")) {
    html += " ";
  }
  editorBackdrop.innerHTML = html;
  syncBackdropGeometry();
}

function updateDetCheckBanner(checkObj) {
  livePromptDetCheck = checkObj || null;
  if (!checkObj) {
    detCheckBadge.classList.add("hidden");
    detCheckBadge.textContent = "";
    renderEditorBackdrop();
    return;
  }
  detCheckBadge.textContent = checkObj.message;
  detCheckBadge.className = `det-check-badge ${
    checkObj.status === "valid" ? "det-check-valid" : "det-check-invalid"
  }`;
  renderEditorBackdrop();
}

function computeCaretCoordinates(textarea, pos) {
  const before = textarea.value.slice(0, pos);
  caretMirror.innerHTML = escapeHtml(before).replace(/\n/g, "<br/>") + '<span id="caretPin">|</span>';
  const pin = document.getElementById("caretPin");
  const top = (pin ? pin.offsetTop : 24) - textarea.scrollTop + 28;
  const left = Math.min(
    Math.max(12, pin ? pin.offsetLeft : 16),
    Math.max(12, editorWrapper.clientWidth - 620)
  );
  return { top: Math.min(top, textarea.clientHeight + 6), left };
}

function setModeUI(isEnglish) {
  if (caseMenuOpen) closeCaseMenu();
  englishMode = isEnglish;
  const dot = modeIndicator.querySelector(".dot");
  if (isEnglish) {
    dot.className = "dot dot-en";
    modeLabel.textContent = "EN → DE Lookup Mode (Ctrl+E)";
    enInputRow.classList.remove("hidden");
    savedCursorPos = editor.selectionStart;
    positionPopup(suggestPopup, savedCursorPos);
    suggestPopup.classList.remove("hidden");
    enQueryInput.value = "";
    enQueryInput.focus();
    suggestHeader.textContent =
      "Type an English meaning — Tab or Enter applies top German suggestion ranked in context";
    suggestList.innerHTML = "";
    currentSuggestions = [];
    userNavigatedSuggestions = false;
  } else {
    dot.className = "dot dot-de";
    modeLabel.textContent = "DE Live Mode";
    enInputRow.classList.add("hidden");
    editor.focus();
  }
}

function positionPopup(popupEl, pos) {
  const coords = computeCaretCoordinates(editor, pos);
  popupEl.style.top = `${coords.top}px`;
  popupEl.style.left = `${coords.left}px`;
}

function closePopup() {
  suggestPopup.classList.add("hidden");
  currentSuggestions = [];
  userNavigatedSuggestions = false;
  if (englishMode) {
    setModeUI(false);
  }
}

// LanguageTool / determiner-check issues whose span contains the caret
function collectIssuesAtCaret(pos) {
  const text = editor.value;
  const issues = [];
  if (ltSnapshotText === text) {
    for (const m of ltMatchesCache) {
      const s = Number(m.offset || 0);
      const e = Number(m.end ?? s + Number(m.length || 0));
      if (e > s && pos >= s && pos <= e) {
        issues.push({ start: s, end: e, message: m.message || "", rule: m.rule_id || "", replacements: m.replacements || [] });
      }
    }
  }
  if (detSnapshotText === text) {
    for (const dc of sentenceDetChecks) {
      const [s, e] = dc.np_span || dc.span || [0, 0];
      if (dc.status === "invalid" && e > s && pos >= s && pos <= e) {
        issues.push({ start: s, end: e, message: dc.message || "", rule: "DEHILFE_DET", replacements: dc.replacements || [] });
      }
    }
  }
  return issues;
}

function buildLtItems(issues) {
  const seen = new Set();
  const items = [];
  for (const iss of issues) {
    for (const rep of iss.replacements.slice(0, 5)) {
      const key = `${iss.start}:${iss.end}:${rep}`;
      if (seen.has(key)) continue;
      seen.add(key);
      items.push({
        insert_text: rep,
        display_word: rep || "(entfernen)",
        replace_range: [iss.start, iss.end],
        gloss_en: iss.message,
        grammar_badge: `✎ ${iss.rule || "LanguageTool"}`,
        pos: "lt_fix",
        lemma: "",
        base_article: null,
        score: "",
        exact: true,
      });
    }
  }
  return items.slice(0, 8);
}

// English lookup status line: what was corrected and whether the embedding index is ready
function englishMatcherHeader(matcher) {
  const fixes = (matcher.changes || []).map((c) => `${c.from} → ${c.to}`).join(", ");
  const parts = [];
  if (fixes) parts.push(`Tippfehler korrigiert: ${fixes}`);
  parts.push(`Suche: ${matcher.corrected_query || "—"}`);
  if (matcher.index_status && matcher.index_status !== "ready") parts.push("Semantik-Index wird aufgebaut …");
  return parts.join(" · ");
}

function renderSuggestions(payload) {
  const regular = payload.suggestions || [];
  const ltFocus = ltFocusPending;
  ltFocusPending = false;
  let ltItems = [];
  let ltMessage = "";
  if (!englishMode && !caseMenuOpen) {
    const issues = collectIssuesAtCaret(editor.selectionStart);
    ltItems = buildLtItems(issues);
    ltMessage = issues.find((i) => i.replacements.length)?.message || "";
  }
  currentSuggestions = ltFocus ? [...ltItems, ...regular] : [...regular, ...ltItems];
  replaceRange = payload.replace_range || [editor.selectionStart, editor.selectionStart];
  selectedIndex = 0;
  userNavigatedSuggestions = false;

  updateDetCheckBanner(payload.prev_determiner_check || null);

  if (payload.slot && payload.slot.reason) {
    slotReasonText.textContent = payload.slot.reason;
  }
  if (typeof payload.latency_ms === "number") {
    promptLatencyPill.textContent = `Prompt (${payload.model}): ${payload.latency_ms} ms`;
  }

  if (!currentSuggestions.length) {
    if (englishMode) {
      suggestHeader.textContent = enQueryInput.value.trim()
        ? `No matches for "${enQueryInput.value.trim()}"`
        : "Type an English meaning above (e.g. car, help, student, give, read, dog)…";
      suggestList.innerHTML = "";
      suggestPopup.classList.remove("hidden");
    } else {
      suggestPopup.classList.add("hidden");
    }
    return;
  }

  positionPopup(suggestPopup, englishMode ? savedCursorPos : editor.selectionStart);
  if (ltFocus && ltItems.length) {
    suggestHeader.textContent = `✎ ${ltMessage}`;
  } else if (englishMode && payload.matcher) {
    suggestHeader.textContent = englishMatcherHeader(payload.matcher);
  } else if (payload.prev_determiner_check?.status === "invalid") {
    suggestHeader.textContent = payload.prev_determiner_check.message;
  } else {
    suggestHeader.textContent = payload.slot?.reason || "Context & grammar-ranked suggestions";
  }

  suggestList.innerHTML = currentSuggestions
    .map((item, idx) => {
      const activeCls = (idx === selectedIndex ? "active" : "") + (item.pos === "lt_fix" ? " lt-fix" : "");
      const basePill = item.base_article
        ? `<span class="base-gender-pill" title="Grundform (Nominativ Singular)">${escapeHtml(item.base_article)}</span>`
        : "";
      return `
        <li class="suggest-item ${activeCls}" data-index="${idx}">
          <span class="sug-word">${escapeHtml(item.display_word)}</span>
          <span class="sug-gloss" title="${escapeHtml(item.gloss_en)}">${escapeHtml(item.gloss_en)}</span>
          <span class="sug-meta">
            ${basePill}
            <span class="sug-badge">${escapeHtml(item.grammar_badge || item.pos)}</span>
            ${item.score === "" ? "" : `<span class="sug-score">${item.score}</span>`}
          </span>
        </li>
      `;
    })
    .join("");

  suggestPopup.classList.remove("hidden");
}

function updateActiveSuggestionHighlight() {
  const nodes = suggestList.querySelectorAll(".suggest-item");
  nodes.forEach((el, idx) => {
    el.classList.toggle("active", idx === selectedIndex);
    if (idx === selectedIndex) {
      el.scrollIntoView({ block: "nearest" });
    }
  });
}

function acceptSuggestion(index) {
  const item = currentSuggestions[index];
  if (!item) return;

  const text = editor.value;
  const fallbackRange = englishMode ? [savedCursorPos, savedCursorPos] : replaceRange;
  const [start, end] = Array.isArray(item.replace_range) ? item.replace_range : fallbackRange;
  const before = text.slice(0, start);
  const after = text.slice(end);

  const exact = item.exact === true; // LanguageTool fixes replace precisely their span
  const needsLeadSpace = !exact && before.length > 0 && !/\s$/.test(before) && !/[([{„"']$/.test(before);
  const needsTrailSpace = !exact && (after.length === 0 || (!/^\s/.test(after) && !/^[.,!?;:)\]}]/.test(after)));

  const inserted = `${needsLeadSpace ? " " : ""}${item.insert_text}${needsTrailSpace ? " " : ""}`;
  editor.value = before + inserted + after;
  const newPos = before.length + inserted.length;

  if (englishMode) {
    setModeUI(false);
  }
  suggestPopup.classList.add("hidden");
  currentSuggestions = [];
  ltMatchesCache = [];
  sentenceDetChecks = [];
  updateDetCheckBanner(null);
  editor.focus();
  editor.setSelectionRange(newPos, newPos);

  if (!exact) inspectWord(item.lemma || item.insert_text);
  scheduleFastSyntax(25);
  scheduleGrammarCheck(220);
  schedulePrompt(95);
}

async function fetchPrompt() {
  if (caseMenuOpen || rewriteOpen) return;
  if (promptAbort) promptAbort.abort();
  promptAbort = new AbortController();

  const isEn = englishMode;
  const enQ = enQueryInput.value.trim();
  if (isEn && !enQ) {
    renderSuggestions({ suggestions: [], replace_range: [savedCursorPos, savedCursorPos] });
    return;
  }

  const reqText = editor.value;
  const cursorPos = isEn ? savedCursorPos : editor.selectionStart;
  try {
    const resp = await fetch("/api/prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: promptAbort.signal,
      body: JSON.stringify({
        text: reqText,
        cursor_pos: cursorPos,
        mode: isEn ? "english" : "german",
        english_query: enQ,
        model: isEn ? enRankerSelect.value : promptModelSelect.value,
        limit: 8,
      }),
    });
    if (!resp.ok || editor.value !== reqText || caseMenuOpen) return;
    const data = await resp.json();
    renderSuggestions(data);
  } catch (err) {
    if (err.name !== "AbortError") console.error(err);
  }
}

function schedulePrompt(delayMs = 85) {
  clearTimeout(promptTimer);
  promptTimer = setTimeout(fetchPrompt, delayMs);
}

// Tier 1 (~5 ms): Fast Syntax + Determiner Green/Red Verification
async function fetchFastSyntax() {
  if (fastSyntaxAbort) fastSyntaxAbort.abort();
  fastSyntaxAbort = new AbortController();

  const reqText = editor.value;
  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: fastSyntaxAbort.signal,
      body: JSON.stringify({
        text: reqText,
        syntax_engine: syntaxEngineSelect.value,
        check_grammar: false,
      }),
    });
    if (!resp.ok || editor.value !== reqText) return;
    const data = await resp.json();
    latestSyntaxPayload = data.syntax || { tokens: [], latency_ms: 0 };
    sentenceDetChecks = data.determiner_checks || [];
    detSnapshotText = reqText;
    renderTokensChips(latestSyntaxPayload, ltMatchesCache);
    renderEditorBackdrop();
  } catch (err) {
    if (err.name !== "AbortError") console.error(err);
  }
}

function scheduleFastSyntax(delayMs = 60) {
  clearTimeout(fastSyntaxTimer);
  fastSyntaxTimer = setTimeout(fetchFastSyntax, delayMs);
}

// Tier 2 (~450 ms): Full LanguageTool + Valency Grammar Diagnostics
async function fetchGrammarCheck() {
  if (grammarAbort) grammarAbort.abort();
  grammarAbort = new AbortController();

  const reqText = editor.value;
  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: grammarAbort.signal,
      body: JSON.stringify({
        text: reqText,
        syntax_engine: syntaxEngineSelect.value,
        check_grammar: true,
      }),
    });
    if (!resp.ok || editor.value !== reqText) return;
    const data = await resp.json();
    latestSyntaxPayload = data.syntax || latestSyntaxPayload;
    sentenceDetChecks = data.determiner_checks || sentenceDetChecks;
    detSnapshotText = reqText;
    const gram = data.grammar || { matches: [], latency_ms: 0 };
    ltMatchesCache = gram.matches || [];
    ltSnapshotText = reqText;
    ltLatencyPill.textContent = `LT: ${gram.latency_ms} ms`;
    renderTokensChips(latestSyntaxPayload, ltMatchesCache);
    renderLtIssues(ltMatchesCache);
    renderEditorBackdrop();
    if (!englishMode && !caseMenuOpen && document.activeElement === editor && collectIssuesAtCaret(editor.selectionStart).length) {
      schedulePrompt(40);
    }
  } catch (err) {
    if (err.name !== "AbortError") console.error(err);
  }
}

function scheduleGrammarCheck(delayMs = 360) {
  clearTimeout(grammarTimer);
  grammarTimer = setTimeout(fetchGrammarCheck, delayMs);
}

function renderTokensChips(syn, matches) {
  syntaxLatencyPill.textContent = `Syntax (${syn.engine}): ${syn.latency_ms} ms`;
  const tokens = syn.tokens || [];
  annotatedTokens.innerHTML = tokens
    .map((t) => {
      const hasErr = matches.some((m) => t.start < m.end && t.end > m.offset);
      const caseShort = t.gram_case ? t.gram_case.toUpperCase() : "";
      const posShort = (t.pos || "").slice(0, 4).toUpperCase();
      const subTag = [posShort, caseShort].filter(Boolean).join(" · ");
      const cls = `c-${t.constituent || "other"}`;
      return `
        <span
          class="tok-chip ${cls} ${hasErr ? "has-lt-error" : ""}"
          title="${escapeHtml(t.explanation)}"
          data-word="${escapeHtml(t.lemma || t.text)}"
        >
          <span class="tok-word">${escapeHtml(t.text)}</span>
          <span class="tok-sub">${escapeHtml(subTag || "—")}</span>
        </span>
      `;
    })
    .join("");
}

function renderLtIssues(matches) {
  ltCountBadge.textContent = `${matches.length} ${matches.length === 1 ? "issue" : "issues"}`;
  if (!matches.length) {
    ltIssuesList.innerHTML = `<div class="muted">No grammar or spelling issues detected by LanguageTool.</div>`;
  } else {
    ltIssuesList.innerHTML = matches
      .map(
        (m, mIdx) => `
        <div class="lt-issue">
          <div><strong>${escapeHtml(m.error_text || "Span")}</strong> — ${escapeHtml(m.message)} <span class="muted">[${escapeHtml(m.rule_id)}]</span></div>
          <div class="lt-fixes">
            ${(m.replacements || [])
              .map(
                (rep) =>
                  `<button class="fix-btn" data-offset="${m.offset}" data-length="${m.length}" data-rep="${escapeHtml(rep)}" data-idx="${mIdx}">→ ${escapeHtml(rep)}</button>`
              )
              .join("")}
          </div>
        </div>
      `
      )
      .join("");
  }
}

async function inspectWord(word) {
  paradigmInput.value = word;
  const resp = await fetch(`/api/paradigm?word=${encodeURIComponent(word)}`);
  if (!resp.ok) return;
  const data = await resp.json();
  renderParadigm(data);
}

function renderMatrixTable(headers, rows) {
  return `
    <table class="gram-table">
      <thead><tr>${headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}</tr></thead>
      <tbody>
        ${rows
          .map((r) => `<tr>${r.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
          .join("")}
      </tbody>
    </table>
  `;
}

function renderParadigm(data) {
  if (data.type === "article_table" || (!data.found && data.reference_tables)) {
    const arts = data.articles || data.reference_tables.articles;
    let html = `<h3>German Artikel &amp; Determiner Deklination</h3>`;
    for (const [name, cMap] of Object.entries(arts)) {
      const rows = ["Nom", "Acc", "Dat", "Gen"].map((c) => [
        c,
        cMap[c].Masc,
        cMap[c].Fem,
        cMap[c].Neut,
        cMap[c].Plur,
      ]);
      html += `<h4>${escapeHtml(name)}</h4>` + renderMatrixTable(["Kasus", "Maskulin", "Feminin", "Neutrum", "Plural"], rows);
    }
    paradigmContent.innerHTML = html;
    return;
  }

  if (data.type === "preposition") {
    paradigmContent.innerHTML = `
      <h3>Präposition: <code>${escapeHtml(data.preposition)}</code></h3>
      <p><strong>Governed Case:</strong> ${escapeHtml(data.governed_cases)} — ${escapeHtml(data.usage_note_en)}</p>
      ${renderMatrixTable(
        ["Preposition", "Case", "Usage"],
        (data.all_prepositions || []).slice(0, 24).map((p) => [p.preposition, p.cases, p.note])
      )}
    `;
    return;
  }

  if (!data.found) {
    paradigmContent.innerHTML = `<p class="muted">No dictionary entry found for "${escapeHtml(data.query)}".</p>`;
    return;
  }

  const lex = data.lexeme;
  const titleBadge = [lex.article, lex.lemma].filter(Boolean).join(" ");
  const sensesHtml = (data.senses || [])
    .map((s) => `<li>${escapeHtml(s.gloss_en)} ${s.grammar_note ? `<span class="muted">(${escapeHtml(s.grammar_note)})</span>` : ""}</li>`)
    .join("");

  let bodyHtml = `
    <h3>${escapeHtml(titleBadge)} <span class="sug-badge">${escapeHtml(lex.pos)}</span> ${lex.valency ? `<span class="sug-badge">Valenz: ${escapeHtml(lex.valency)}</span>` : ""}</h3>
    <ol class="sense-list">${sensesHtml}</ol>
  `;

  if (data.noun_with_definite_article) {
    const sg = data.noun_with_definite_article.singular;
    const pl = data.noun_with_definite_article.plural;
    const np = data.noun_paradigm;
    bodyHtml += `<h4>Nomen Deklination (${escapeHtml(np.gender)} · ${escapeHtml(np.declension_class)}${np.diminutive ? ` · Dim: ${escapeHtml(np.diminutive)}` : ""})</h4>`;
    bodyHtml += renderMatrixTable(
      ["Kasus", "Singular", "Plural"],
      [
        ["Nominativ", sg.Nom, pl.Nom],
        ["Akkusativ", sg.Acc, pl.Acc],
        ["Dativ", sg.Dat, pl.Dat],
        ["Genitiv", sg.Gen, pl.Gen],
      ]
    );
  }

  if (data.verb_paradigm) {
    const vp = data.verb_paradigm;
    const an = data.analytic_tenses || {};
    bodyHtml += `<h4>Verb Konjugation (Aux: <code>${escapeHtml(vp.auxiliary)}</code> · Partizip II: <code>${escapeHtml(vp.partizip_ii)}</code>)</h4>`;
    bodyHtml += renderMatrixTable(
      ["Person", "Präsens", "Präteritum", "Perfekt", "Futur I"],
      [
        ["ich (1.Sg)", vp.pres_1sg, vp.past_1sg, an.perfekt?.["1sg"] || "", an.futur_i?.["1sg"] || ""],
        ["du (2.Sg)", vp.pres_2sg, vp.past_2sg, an.perfekt?.["2sg"] || "", an.futur_i?.["2sg"] || ""],
        ["er/sie/es (3.Sg)", vp.pres_3sg, vp.past_3sg, an.perfekt?.["3sg"] || "", an.futur_i?.["3sg"] || ""],
        ["wir (1.Pl)", vp.pres_1pl, vp.past_1pl, an.perfekt?.["1pl"] || "", an.futur_i?.["1pl"] || ""],
        ["ihr (2.Pl)", vp.pres_2pl, vp.past_2pl, an.perfekt?.["2pl"] || "", an.futur_i?.["2pl"] || ""],
        ["sie/Sie (3.Pl)", vp.pres_3pl, vp.past_3pl, an.perfekt?.["3pl"] || "", an.futur_i?.["3pl"] || ""],
      ]
    );
    bodyHtml += `<p class="muted">Konjunktiv I (3.Sg): <strong>${escapeHtml(vp.konj1_3sg)}</strong> · Konjunktiv II (3.Sg): <strong>${escapeHtml(vp.konj2_3sg)}</strong> · Imperativ: <strong>${escapeHtml(vp.imp_2sg)} / ${escapeHtml(vp.imp_2pl)}</strong></p>`;
  }

  if (data.adjective_declensions) {
    const ap = data.adjective_paradigm || {};
    bodyHtml += `<p>Komparativ: <strong>${escapeHtml(ap.comparative)}</strong> · Superlativ: <strong>${escapeHtml(ap.superlative)}</strong></p>`;
    for (const [label, cMap] of [
      ["Weak Declension (after der/die/das)", data.adjective_declensions.weak_after_der],
      ["Mixed Declension (after ein/kein/mein)", data.adjective_declensions.mixed_after_ein],
      ["Strong Declension (no article)", data.adjective_declensions.strong_no_article],
    ]) {
      const rows = ["Nom", "Acc", "Dat", "Gen"].map((c) => [c, cMap[c].Masc, cMap[c].Fem, cMap[c].Neut, cMap[c].Plur]);
      bodyHtml += `<h4>${label}</h4>` + renderMatrixTable(["Kasus", "Mask", "Fem", "Neut", "Plur"], rows);
    }
  }

  paradigmContent.innerHTML = bodyHtml;
}

async function runComparison() {
  comparePanel.classList.remove("hidden");
  compareContent.innerHTML = `<p class="muted">Running spaCy vs Stanza and Qwen2.5-0.5B vs German BERT on GPU/CPU…</p>`;
  const cursorPos = englishMode ? savedCursorPos : editor.selectionStart;
  const enQ = englishMode ? enQueryInput.value.trim() : null;

  const resp = await fetch("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text: editor.value,
      cursor_pos: cursorPos,
      english_query: enQ || null,
      limit: 6,
    }),
  });
  if (!resp.ok) return;
  const data = await resp.json();
  const sSum = data.syntax_comparison.summary;
  const pCmp = data.prompt_comparison;
  const pSum = pCmp.comparison_summary;

  const qList = (pCmp.qwen2_5_0_5b.suggestions || [])
    .map((s) => `<li><strong>${escapeHtml(s.display_word)}</strong> <span class="muted">(${s.score})</span> — ${escapeHtml(s.grammar_badge)}</li>`)
    .join("");
  const bList = (pCmp.german_bert.suggestions || [])
    .map((s) => `<li><strong>${escapeHtml(s.display_word)}</strong> <span class="muted">(${s.score})</span> — ${escapeHtml(s.grammar_badge)}</li>`)
    .join("");

  const diffs = (data.syntax_comparison.aligned_tokens || []).filter(
    (t) => !t.case_match || !t.constituent_match || t.stanza.expanded
  );

  compareContent.innerHTML = `
    <h4>1. Syntax &amp; Case Parser Comparison</h4>
    <div class="compare-grid">
      <div class="cmp-box">
        <strong>spaCy + Valency</strong><br/>
        Latency: <strong>${sSum.spacy_latency_ms} ms</strong><br/>
        Speedup: <strong>${sSum.speedup_factor_spacy_vs_stanza}× faster</strong>
      </div>
      <div class="cmp-box">
        <strong>Stanza Neural UD + MWT</strong><br/>
        Latency: <strong>${sSum.stanza_latency_ms} ms</strong><br/>
        Case Agreement: <strong>${(sSum.case_agreement_rate * 100).toFixed(1)}%</strong> · Role Agreement: <strong>${(sSum.constituent_agreement_rate * 100).toFixed(1)}%</strong>
      </div>
    </div>
    ${
      diffs.length
        ? renderMatrixTable(
            ["Token", "spaCy (Role / Case)", "Stanza (Role / Case / MWT)"],
            diffs.map((d) => [
              d.text,
              `${d.spacy.constituent} / ${d.spacy.case || "—"}`,
              `${d.stanza.constituent} / ${d.stanza.case || "—"}${d.stanza.expanded ? ` [${d.stanza.expanded.join("+")}]` : ""}`,
            ])
          )
        : `<p class="muted" style="margin-top:6px;">100% agreement between spaCy and Stanza on every token!</p>`
    }

    <h4 style="margin-top:12px;">2. Neuro-Symbolic Prompting LM Comparison</h4>
    <p class="muted" style="margin:4px 0;">Slot: ${escapeHtml(pCmp.slot?.reason || "")}</p>
    <div class="compare-grid">
      <div class="cmp-box">
        <strong>Qwen2.5-0.5B (${pSum.qwen_latency_ms} ms)</strong>
        <ol class="sense-list">${qList}</ol>
      </div>
      <div class="cmp-box">
        <strong>German BERT (${pSum.bert_latency_ms} ms)</strong>
        <ol class="sense-list">${bList}</ol>
      </div>
    </div>
  `;
}

// ============================================================================
// Alt+K / Alt+C Syntactic Constituent & Whole-Sentence Case Switcher
// ============================================================================
function setCaseScopeUI(scope) {
  caseMenuScope = scope;
  scopeConstituentBtn.classList.toggle("active", scope === "constituent");
  scopeSentenceBtn.classList.toggle("active", scope === "sentence");
  if (caseState) renderCasePopup(caseState);
}

function closeCaseMenu() {
  if (caseAbort) caseAbort.abort();
  caseMenuOpen = false;
  caseState = null;
  casePopup.classList.add("hidden");
  renderEditorBackdrop();
}

async function openCaseMenu(constituentIndex = null) {
  if (rewriteOpen) closeRewriteMenu();
  clearTimeout(promptTimer);
  if (promptAbort) promptAbort.abort();
  closePopup();
  caseMenuOpen = true;
  if (caseAbort) caseAbort.abort();
  caseAbort = new AbortController();

  const cursorPos = editor.selectionStart;
  positionPopup(casePopup, cursorPos);
  casePopup.classList.remove("hidden");
  caseBaseInfo.textContent = "Analyzing constituent cases…";
  caseOptionsList.innerHTML = "";

  try {
    // Step 1: Instant (<25 ms) constituent 4-case declensions + LM fit probabilities
    const fastResp = await fetch("/api/transform_case", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: caseAbort.signal,
      body: JSON.stringify({
        text: editor.value,
        cursor_pos: cursorPos,
        constituent_index: constituentIndex,
        include_sentence_rewrites: false,
        model: promptModelSelect.value,
        syntax_engine: syntaxEngineSelect.value,
      }),
    });
    if (!fastResp.ok) {
      caseBaseInfo.textContent = `Kasus-Analyse fehlgeschlagen (HTTP ${fastResp.status}).`;
      return;
    }
    const fastData = await fastResp.json();
    if (!fastData.found) {
      caseBaseInfo.textContent = fastData.message || "No nominal/pronominal constituent found.";
      caseConstituentTabs.innerHTML = "";
      caseOptionsList.innerHTML = `<li class="case-opt-item muted">Place the cursor in a German sentence with a noun phrase or pronoun.</li>`;
      return;
    }

    caseState = fastData;
    const optIdx = fastData.cases.findIndex((c) => c.case === fastData.active_constituent.current_case);
    selectedCaseIndex = optIdx >= 0 ? optIdx : 0;
    positionPopup(casePopup, fastData.active_constituent.span[0]);
    renderCasePopup(fastData);
    renderEditorBackdrop();

    // Step 2: Hydrate local-LLM whole-sentence case adaptations asynchronously!
    const activeIdx = fastData.active_constituent_index;
    const fullResp = await fetch("/api/transform_case", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: caseAbort.signal,
      body: JSON.stringify({
        text: editor.value,
        cursor_pos: cursorPos,
        constituent_index: activeIdx,
        include_sentence_rewrites: true,
        model: promptModelSelect.value,
        syntax_engine: syntaxEngineSelect.value,
      }),
    });
    if (!caseMenuOpen) return;
    if (!fullResp.ok) {
      markSentenceAdaptationUnavailable(`⚠ Satzumformung fehlgeschlagen (HTTP ${fullResp.status})`);
      return;
    }
    const fullData = await fullResp.json();
    if (fullData.found && caseState?.active_constituent_index === activeIdx) {
      caseState = fullData;
      // Patch sentence previews in-place so existing DOM buttons/items are never destroyed mid-click
      const sentNodes = caseOptionsList.querySelectorAll(".case-opt-sent");
      const prefixLbl =
        caseMenuScope === "sentence" ? "Apply Full Sentence:" : "Shift+Enter Full Sentence:";
      (fullData.cases || []).forEach((opt, idx) => {
        if (sentNodes[idx] && opt.adapted_sentence) {
          sentNodes[idx].classList.remove("muted");
          sentNodes[idx].innerHTML = sentencePreviewInner(opt, prefixLbl);
        } else if (sentNodes[idx] && opt.adapted_status === "unavailable") {
          sentNodes[idx].innerHTML = `↳ <span class="rewrite-warn">⚠ Kein stimmiger Satz gefunden – Enter ersetzt nur den Ausdruck</span>`;
        }
      });
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      console.error(err);
      markSentenceAdaptationUnavailable("⚠ Satzumformung nicht erreichbar");
    }
  }
}

function markSentenceAdaptationUnavailable(msg) {
  caseOptionsList.querySelectorAll(".case-opt-sent.muted").forEach((n) => {
    n.innerHTML = `↳ <span class="rewrite-warn">${msg} – Enter ersetzt nur den Ausdruck</span>`;
  });
}

function sentencePreviewInner(opt, prefixLbl) {
  let tag = "";
  if (opt.adapted_status === "adapted") tag = ` <span class="rewrite-ok">✓ umformuliert &amp; geprüft</span>`;
  else if (opt.adapted_status === "substituted") tag = ` <span class="rewrite-warn">⚠ nur Ausdruck ersetzt – Verb/Präposition ggf. anpassen</span>`;
  return `↳ <strong>${prefixLbl}</strong> ${escapeHtml(opt.adapted_sentence)}${tag}`;
}

function renderCasePopup(data) {
  const ac = data.active_constituent;
  caseBaseInfo.textContent = `${ac.base_form} · ${ac.role_label} (${data.latency_ms} ms)`;

  caseConstituentTabs.innerHTML = (data.constituent_summary || [])
    .map((c) => {
      const isAct = c.index === data.active_constituent_index ? "active" : "";
      return `<button type="button" class="const-tab ${isAct}" data-cidx="${c.index}">${escapeHtml(c.text)} <span class="muted">(${escapeHtml(c.current_case)})</span></button>`;
    })
    .join("");

  caseOptionsList.innerHTML = (data.cases || [])
    .map((opt, idx) => {
      const activeCls = idx === selectedCaseIndex ? "active" : "";
      const fitPct = Math.round((opt.fit_probability || 0) * 100);
      const fitBadge = opt.is_optimal_for_sentence
        ? `<span class="base-gender-pill">★ Best Fit (${fitPct}%)</span>`
        : `<span class="sug-badge">${fitPct}% sentence fit</span>`;
      const curTag = opt.is_current_surface ? `<span class="sug-badge">current</span>` : "";

      let sentPreview = "";
      if (opt.adapted_sentence) {
        const prefixLbl =
          caseMenuScope === "sentence" ? "Apply Full Sentence:" : "Shift+Enter Full Sentence:";
        sentPreview = `<div class="case-opt-sent">${sentencePreviewInner(opt, prefixLbl)}</div>`;
      } else {
        sentPreview = `<div class="case-opt-sent muted">↳ Generating verified sentence adaptation…</div>`;
      }

      return `
        <li class="case-opt-item ${activeCls}" data-case-idx="${idx}">
          <div class="case-opt-main">
            <div>
              <span class="sug-badge">${idx + 1}. ${escapeHtml(opt.case_label)}</span>
              <span class="case-opt-phrase">${escapeHtml(opt.constituent_form)}</span>
            </div>
            <div class="sug-meta">
              ${curTag}
              ${fitBadge}
            </div>
          </div>
          ${sentPreview}
        </li>
      `;
    })
    .join("");
}

function updateActiveCaseHighlight() {
  const items = caseOptionsList.querySelectorAll(".case-opt-item");
  items.forEach((el, idx) => el.classList.toggle("active", idx === selectedCaseIndex));
}

function applyCaseOption(index, forceWholeSentence = false) {
  if (!caseState || !caseState.cases?.[index]) return;
  const opt = caseState.cases[index];
  const useSentence = forceWholeSentence || caseMenuScope === "sentence";

  const text = editor.value;
  let start;
  let end;
  let replacement;

  if (useSentence && opt.adapted_sentence) {
    [start, end] = opt.sentence_replace_range;
    replacement = opt.adapted_sentence;
  } else {
    [start, end] = opt.constituent_replace_range;
    replacement = opt.constituent_form;
  }

  editor.value = text.slice(0, start) + replacement + text.slice(end);
  const newCursor = start + replacement.length;
  closeCaseMenu();
  editor.focus();
  editor.setSelectionRange(newCursor, newCursor);

  scheduleFastSyntax(20);
  scheduleGrammarCheck(180);
}

// ============================================================================
// Alt+R Grammarly / DeepL-Write-style rewrite options for the current sentence
// ============================================================================
function closeRewriteMenu() {
  if (rewriteAbort) rewriteAbort.abort();
  rewriteOpen = false;
  rewriteState = null;
  rewritePopup.classList.add("hidden");
}

function renderDiff(ops) {
  return ops
    .map((op) => `${op.sp ? " " : ""}${op.op === "equal" ? escapeHtml(op.text) : `<span class="df-${op.op}">${escapeHtml(op.text)}</span>`}`)
    .join("");
}

function renderRewritePopup() {
  const st = rewriteState;
  if (!st) return;
  const issueNote = st.original_issues ? ` · ${st.original_issues} Problem(e) gefunden` : " · keine Fehler gefunden";
  rewriteHeader.textContent = `„${st.sentence}“${issueNote}`;
  const llm = st.llm || {};
  rewriteModelInfo.textContent = llm.model
    ? `${llm.model.split("/").pop()} · ${llm.quantization}${llm.vram_gb ? ` · ${llm.vram_gb} GB` : ""} · ${st.latency_ms} ms`
    : "";

  if (!st.options.length) {
    rewriteList.innerHTML = `<li class="rewrite-empty">Keine überprüften Alternativen gefunden – der Satz ist so in Ordnung.</li>`;
    return;
  }
  rewriteList.innerHTML = st.options
    .map((opt, idx) => {
      const health = opt.issues
        ? `<span class="rewrite-warn">⚠ ${opt.issues} Hinweis(e)</span>`
        : `<span class="rewrite-ok">✓ LanguageTool: ok</span>`;
      const note = opt.note ? `<span class="rewrite-note">${escapeHtml(opt.note)}</span>` : "";
      return `
        <li class="rewrite-item ${idx === rewriteIndex ? "active" : ""}" data-index="${idx}" title="${escapeHtml(opt.text)}">
          <div class="rewrite-item-head">
            <span class="rewrite-label ${opt.kind === "rules" ? "rules" : ""}">${idx + 1} · ${escapeHtml(opt.label)}</span>
            ${health}
            <span class="rewrite-sim">≈ ${Math.round(opt.similarity * 100)} % Inhalt</span>
            ${note}
          </div>
          <div class="rewrite-text">${renderDiff(opt.diff)}</div>
        </li>`;
    })
    .join("");
}

function updateActiveRewriteHighlight() {
  rewriteList.querySelectorAll(".rewrite-item").forEach((el, idx) => {
    el.classList.toggle("active", idx === rewriteIndex);
    if (idx === rewriteIndex) el.scrollIntoView({ block: "nearest" });
  });
}

async function openRewriteMenu() {
  if (caseMenuOpen) closeCaseMenu();
  clearTimeout(promptTimer);
  if (promptAbort) promptAbort.abort();
  closePopup();
  if (!editor.value.trim()) return;
  if (rewriteAbort) rewriteAbort.abort();
  rewriteAbort = new AbortController();
  rewriteOpen = true;
  rewriteState = null;
  rewriteIndex = 0;
  rewriteHeader.textContent = "Umformulierungen werden erzeugt und geprüft …";
  rewriteModelInfo.textContent = "";
  rewriteList.innerHTML = "";
  rewritePopup.classList.remove("hidden");

  const reqText = editor.value;
  try {
    const resp = await fetch("/api/rewrite", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: rewriteAbort.signal,
      body: JSON.stringify({ text: reqText, cursor_pos: editor.selectionStart }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    if (!rewriteOpen || editor.value !== reqText) return;
    rewriteState = data;
    renderRewritePopup();
  } catch (err) {
    if (err.name === "AbortError") return;
    rewriteHeader.textContent = `Fehler: ${err.message}`;
  }
}

function applyRewriteOption(index) {
  const opt = rewriteState?.options?.[index];
  if (!opt) return;
  const [start, end] = rewriteState.sentence_span;
  const text = editor.value;
  editor.value = text.slice(0, start) + opt.text + text.slice(end);
  const newPos = start + opt.text.length;
  closeRewriteMenu();
  clearTimeout(promptTimer);
  if (promptAbort) promptAbort.abort();
  closePopup();
  ltMatchesCache = [];
  sentenceDetChecks = [];
  updateDetCheckBanner(null);
  editor.focus();
  editor.setSelectionRange(newPos, newPos);
  scheduleFastSyntax(25);
  scheduleGrammarCheck(220);
}

function isRewriteHotkey(e) {
  return e.altKey && !e.ctrlKey && !e.metaKey && e.code === "KeyR";
}

function isCaseHotkey(e) {
  return e.altKey && !e.ctrlKey && !e.metaKey && (e.code === "KeyK" || e.code === "KeyC");
}

function isEnglishToggleHotkey(e) {
  return (e.ctrlKey || e.altKey) && !e.metaKey && !e.shiftKey && e.code === "KeyE";
}

// Global hotkeys so Ctrl+E / Alt+E (English lookup) and Alt+K / Alt+C (Kasus menu) work everywhere
window.addEventListener("keydown", (e) => {
  if (isEnglishToggleHotkey(e)) {
    e.preventDefault();
    if (englishMode) {
      closePopup();
    } else {
      setModeUI(true);
    }
    return;
  }
  if (isRewriteHotkey(e)) {
    e.preventDefault();
    if (rewriteOpen) {
      closeRewriteMenu();
      editor.focus();
    } else {
      openRewriteMenu();
    }
    return;
  }
  if (isCaseHotkey(e)) {
    e.preventDefault();
    if (caseMenuOpen) {
      closeCaseMenu();
      editor.focus();
    } else {
      openCaseMenu();
    }
  }
});

// Event Listeners
editor.addEventListener("keydown", (e) => {
  if (isCaseHotkey(e) || isEnglishToggleHotkey(e) || isRewriteHotkey(e)) {
    return; // handled by global listener
  }

  if (rewriteOpen) {
    const n = rewriteState?.options?.length || 0;
    if (e.key === "Escape") {
      e.preventDefault();
      closeRewriteMenu();
    } else if (n && e.key === "ArrowDown") {
      e.preventDefault();
      rewriteIndex = (rewriteIndex + 1) % n;
      updateActiveRewriteHighlight();
    } else if (n && e.key === "ArrowUp") {
      e.preventDefault();
      rewriteIndex = (rewriteIndex - 1 + n) % n;
      updateActiveRewriteHighlight();
    } else if (n && (e.key === "Enter" || e.key === "Tab")) {
      e.preventDefault();
      applyRewriteOption(rewriteIndex);
    } else if (n && /^[1-9]$/.test(e.key) && Number(e.key) <= n && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      applyRewriteOption(Number(e.key) - 1);
    } else if (e.key.length === 1 || e.key === "Backspace" || e.key === "Delete") {
      closeRewriteMenu();
    }
    return;
  }

  if (caseMenuOpen && caseState?.cases?.length) {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      selectedCaseIndex = (selectedCaseIndex + 1) % caseState.cases.length;
      updateActiveCaseHighlight();
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      selectedCaseIndex = (selectedCaseIndex - 1 + caseState.cases.length) % caseState.cases.length;
      updateActiveCaseHighlight();
      return;
    }
    if (e.key === "ArrowRight" && caseState.constituent_summary?.length > 1) {
      e.preventDefault();
      const nextC = (caseState.active_constituent_index + 1) % caseState.constituent_summary.length;
      openCaseMenu(nextC);
      return;
    }
    if (e.key === "ArrowLeft" && caseState.constituent_summary?.length > 1) {
      e.preventDefault();
      const totalC = caseState.constituent_summary.length;
      const prevC = (caseState.active_constituent_index - 1 + totalC) % totalC;
      openCaseMenu(prevC);
      return;
    }
    if (e.key === "Tab") {
      e.preventDefault();
      setCaseScopeUI(caseMenuScope === "constituent" ? "sentence" : "constituent");
      return;
    }
    if (["1", "2", "3", "4"].includes(e.key) && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      applyCaseOption(Number(e.key) - 1, e.shiftKey);
      return;
    }
    if (e.key === "Enter") {
      e.preventDefault();
      applyCaseOption(selectedCaseIndex, e.shiftKey);
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      closeCaseMenu();
      return;
    }
  }

  const popupVisible = !suggestPopup.classList.contains("hidden") && currentSuggestions.length > 0;
  if (e.key === "Tab") {
    e.preventDefault();
    if (popupVisible) {
      // Tab applies the #1 (or currently highlighted) word suggestion!
      acceptSuggestion(selectedIndex);
    } else {
      fetchPrompt();
    }
    return;
  }

  if (popupVisible) {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      selectedIndex = (selectedIndex + 1) % currentSuggestions.length;
      userNavigatedSuggestions = true;
      updateActiveSuggestionHighlight();
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      selectedIndex = (selectedIndex - 1 + currentSuggestions.length) % currentSuggestions.length;
      userNavigatedSuggestions = true;
      updateActiveSuggestionHighlight();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey && userNavigatedSuggestions) {
      e.preventDefault();
      acceptSuggestion(selectedIndex);
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      closePopup();
      return;
    }
  }
});

editor.addEventListener("input", () => {
  if (caseMenuOpen) closeCaseMenu();
  if (rewriteOpen) closeRewriteMenu();
  sentenceDetChecks = [];
  ltMatchesCache = [];
  ltFocusPending = false;
  livePromptDetCheck = null;
  detCheckBadge.classList.add("hidden");
  renderEditorBackdrop();
  scheduleFastSyntax(55);
  schedulePrompt(85);
  scheduleGrammarCheck(360);
});

editor.addEventListener("scroll", syncBackdropGeometry);

editor.addEventListener("click", () => {
  if (englishMode || caseMenuOpen) return;
  ltFocusPending = collectIssuesAtCaret(editor.selectionStart).length > 0;
  schedulePrompt(110);
});

editor.addEventListener("keyup", (e) => {
  if (englishMode || caseMenuOpen || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
  if (collectIssuesAtCaret(editor.selectionStart).length) {
    ltFocusPending = true;
    schedulePrompt(60);
  }
});

enQueryInput.addEventListener("keydown", (e) => {
  if (isEnglishToggleHotkey(e) || e.key === "Escape") {
    e.preventDefault();
    closePopup();
    return;
  }
  if (e.key === "ArrowDown" && currentSuggestions.length) {
    e.preventDefault();
    selectedIndex = (selectedIndex + 1) % currentSuggestions.length;
    userNavigatedSuggestions = true;
    updateActiveSuggestionHighlight();
    return;
  }
  if (e.key === "ArrowUp" && currentSuggestions.length) {
    e.preventDefault();
    selectedIndex = (selectedIndex - 1 + currentSuggestions.length) % currentSuggestions.length;
    userNavigatedSuggestions = true;
    updateActiveSuggestionHighlight();
    return;
  }
  if (e.key === "Tab" || e.key === "Enter") {
    e.preventDefault();
    if (currentSuggestions.length) {
      acceptSuggestion(selectedIndex);
    }
  }
});

enQueryInput.addEventListener("input", () => {
  schedulePrompt(75);
});

suggestList.addEventListener("mousedown", (e) => {
  const li = e.target.closest(".suggest-item");
  if (!li) return;
  e.preventDefault();
  acceptSuggestion(Number(li.dataset.index));
});

rewriteList.addEventListener("mousedown", (e) => {
  const li = e.target.closest(".rewrite-item");
  if (!li) return;
  e.preventDefault();
  applyRewriteOption(Number(li.dataset.index));
});

rewriteBtn.addEventListener("click", () => {
  editor.focus();
  if (rewriteOpen) closeRewriteMenu();
  else openRewriteMenu();
});

caseConstituentTabs.addEventListener("mousedown", (e) => {
  const btn = e.target.closest(".const-tab");
  if (!btn) return;
  e.preventDefault();
  editor.focus();
  openCaseMenu(Number(btn.dataset.cidx));
});

caseOptionsList.addEventListener("mousedown", (e) => {
  const li = e.target.closest(".case-opt-item");
  if (!li) return;
  e.preventDefault();
  applyCaseOption(Number(li.dataset.caseIdx), e.shiftKey);
});

scopeConstituentBtn.addEventListener("mousedown", (e) => {
  e.preventDefault();
  setCaseScopeUI("constituent");
  editor.focus();
});

scopeSentenceBtn.addEventListener("mousedown", (e) => {
  e.preventDefault();
  setCaseScopeUI("sentence");
  editor.focus();
});

enModeBtn.addEventListener("click", () => {
  if (englishMode) closePopup();
  else setModeUI(true);
});

caseMenuBtn.addEventListener("click", () => {
  editor.focus();
  if (caseMenuOpen) closeCaseMenu();
  else openCaseMenu();
});

annotatedTokens.addEventListener("click", (e) => {
  const chip = e.target.closest(".tok-chip");
  if (!chip) return;
  inspectWord(chip.dataset.word);
});

ltIssuesList.addEventListener("click", (e) => {
  const btn = e.target.closest(".fix-btn");
  if (!btn) return;
  const offset = Number(btn.dataset.offset);
  const length = Number(btn.dataset.length);
  const rep = btn.dataset.rep;
  editor.value = editor.value.slice(0, offset) + rep + editor.value.slice(offset + length);
  renderEditorBackdrop();
  scheduleFastSyntax(25);
  scheduleGrammarCheck(140);
});

lexiconSearchForm.addEventListener("submit", (e) => {
  e.preventDefault();
  if (paradigmInput.value.trim()) inspectWord(paradigmInput.value.trim());
});

syntaxEngineSelect.addEventListener("change", () => {
  fetchFastSyntax();
  scheduleGrammarCheck(150);
});
promptModelSelect.addEventListener("change", () => fetchPrompt());
enRankerSelect.addEventListener("change", () => fetchPrompt());
compareBtn.addEventListener("click", runComparison);
closeCompareBtn.addEventListener("click", () => comparePanel.classList.add("hidden"));
articlesRefBtn.addEventListener("click", () => inspectWord("der"));

// Initial hydration
renderEditorBackdrop();
fetchFastSyntax();
fetchGrammarCheck();
inspectWord("geben");

// Practice texts side panel
const practiceDrawer = document.getElementById("practiceDrawer");
const practiceToggle = document.getElementById("practiceToggle");
const practiceSelect = document.getElementById("practiceSelect");
const practiceText = document.getElementById("practiceText");
const practiceHints = document.getElementById("practiceHints");
const practiceHintsBtn = document.getElementById("practiceHintsBtn");

function setPracticeOpen(open) {
  practiceDrawer.classList.toggle("open", open);
  document.body.classList.toggle("practice-open", open);
  practiceToggle.setAttribute("aria-expanded", String(open));
  practiceToggle.textContent = open ? "Übungstexte ◂" : "Übungstexte ▸";
  localStorage.setItem("dehilfe.practiceOpen", open ? "1" : "0");
}

function showPracticeText(index) {
  const item = PRACTICE_TEXTS[index];
  practiceSelect.value = String(index);
  practiceText.textContent = item.text;
  practiceHints.innerHTML = item.hints.map((h) => `<li>${escapeHtml(h)}</li>`).join("");
  practiceHints.classList.add("hidden");
  practiceHintsBtn.textContent = "Show case hints";
  localStorage.setItem("dehilfe.practiceIndex", String(index));
}

practiceSelect.innerHTML = PRACTICE_TEXTS.map(
  (t, i) => `<option value="${i}">${escapeHtml(t.title)}</option>`,
).join("");
practiceSelect.addEventListener("change", () => showPracticeText(Number(practiceSelect.value)));
practiceToggle.addEventListener("click", () => setPracticeOpen(!practiceDrawer.classList.contains("open")));
document.getElementById("practicePrevBtn").addEventListener("click", () =>
  showPracticeText((Number(practiceSelect.value) + PRACTICE_TEXTS.length - 1) % PRACTICE_TEXTS.length),
);
document.getElementById("practiceNextBtn").addEventListener("click", () =>
  showPracticeText((Number(practiceSelect.value) + 1) % PRACTICE_TEXTS.length),
);
practiceHintsBtn.addEventListener("click", () => {
  const hidden = practiceHints.classList.toggle("hidden");
  practiceHintsBtn.textContent = hidden ? "Show case hints" : "Hide case hints";
});

const savedPracticeIndex = Number(localStorage.getItem("dehilfe.practiceIndex"));
showPracticeText(savedPracticeIndex >= 0 && savedPracticeIndex < PRACTICE_TEXTS.length ? savedPracticeIndex : 0);
setPracticeOpen(localStorage.getItem("dehilfe.practiceOpen") === "1");
