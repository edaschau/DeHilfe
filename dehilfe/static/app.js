// DeHilfe Zero-Build Vanilla ES Module Client
const editor = document.getElementById("editor");
const caretMirror = document.getElementById("caretMirror");
const editorWrapper = document.getElementById("editorWrapper");
const suggestPopup = document.getElementById("suggestPopup");
const enInputRow = document.getElementById("enInputRow");
const enQueryInput = document.getElementById("enQueryInput");
const suggestHeader = document.getElementById("suggestHeader");
const suggestList = document.getElementById("suggestList");

const syntaxEngineSelect = document.getElementById("syntaxEngineSelect");
const promptModelSelect = document.getElementById("promptModelSelect");
const compareBtn = document.getElementById("compareBtn");
const articlesRefBtn = document.getElementById("articlesRefBtn");
const closeCompareBtn = document.getElementById("closeCompareBtn");

const modeIndicator = document.getElementById("modeIndicator");
const modeLabel = document.getElementById("modeLabel");
const slotReasonText = document.getElementById("slotReasonText");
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
let replaceRange = [0, 0];
let savedCursorPos = 0;

let promptTimer = null;
let analyzeTimer = null;
let promptAbort = null;
let analyzeAbort = null;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function computeCaretCoordinates(textarea, pos) {
  const before = textarea.value.slice(0, pos);
  caretMirror.innerHTML = escapeHtml(before).replace(/\n/g, "<br/>") + '<span id="caretPin">|</span>';
  const pin = document.getElementById("caretPin");
  const top = (pin ? pin.offsetTop : 24) - textarea.scrollTop + 28;
  const left = Math.min(
    Math.max(12, pin ? pin.offsetLeft : 16),
    Math.max(12, editorWrapper.clientWidth - 570)
  );
  return { top: Math.min(top, textarea.clientHeight + 6), left };
}

function setModeUI(isEnglish) {
  englishMode = isEnglish;
  const dot = modeIndicator.querySelector(".dot");
  if (isEnglish) {
    dot.className = "dot dot-en";
    modeLabel.textContent = "EN → DE Lookup Mode (Tab)";
    enInputRow.classList.remove("hidden");
    savedCursorPos = editor.selectionStart;
    positionPopup(savedCursorPos);
    suggestPopup.classList.remove("hidden");
    enQueryInput.value = "";
    enQueryInput.focus();
    suggestHeader.textContent = "Type an English word/phrase — ranked by sentence context & inflected for German grammar";
    suggestList.innerHTML = "";
    currentSuggestions = [];
  } else {
    dot.className = "dot dot-de";
    modeLabel.textContent = "DE Live Mode";
    enInputRow.classList.add("hidden");
    editor.focus();
  }
}

function positionPopup(pos) {
  const coords = computeCaretCoordinates(editor, pos);
  suggestPopup.style.top = `${coords.top}px`;
  suggestPopup.style.left = `${coords.left}px`;
}

function closePopup() {
  suggestPopup.classList.add("hidden");
  currentSuggestions = [];
  if (englishMode) {
    setModeUI(false);
  }
}

function renderSuggestions(payload) {
  currentSuggestions = payload.suggestions || [];
  replaceRange = payload.replace_range || [editor.selectionStart, editor.selectionStart];
  selectedIndex = 0;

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
        : "Type an English meaning above (e.g. help, student, give, read, dog)…";
      suggestList.innerHTML = "";
      suggestPopup.classList.remove("hidden");
    } else {
      suggestPopup.classList.add("hidden");
    }
    return;
  }

  positionPopup(englishMode ? savedCursorPos : editor.selectionStart);
  suggestHeader.textContent = payload.slot?.reason || "Context & grammar-ranked suggestions";

  suggestList.innerHTML = currentSuggestions
    .map((item, idx) => {
      const activeCls = idx === selectedIndex ? "active" : "";
      return `
        <li class="suggest-item ${activeCls}" data-index="${idx}">
          <span class="sug-word">${escapeHtml(item.display_word)}</span>
          <span class="sug-gloss" title="${escapeHtml(item.gloss_en)}">${escapeHtml(item.gloss_en)}</span>
          <span class="sug-meta">
            <span class="sug-badge">${escapeHtml(item.grammar_badge || item.pos)}</span>
            <span class="sug-score">${item.score}</span>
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
  const [start, end] = englishMode ? [savedCursorPos, savedCursorPos] : replaceRange;
  const before = text.slice(0, start);
  const after = text.slice(end);

  const needsLeadSpace =
    englishMode && before.length > 0 && !/\s$/.test(before) && !/[([{„"']$/.test(before);
  const needsTrailSpace = after.length === 0 || (!/^\s/.test(after) && !/^[.,!?;:)\]}]/.test(after));

  const inserted = `${needsLeadSpace ? " " : ""}${item.insert_text}${needsTrailSpace ? " " : ""}`;
  editor.value = before + inserted + after;
  const newPos = before.length + inserted.length;

  if (englishMode) {
    setModeUI(false);
  }
  suggestPopup.classList.add("hidden");
  currentSuggestions = [];
  editor.focus();
  editor.setSelectionRange(newPos, newPos);

  inspectWord(item.lemma || item.insert_text);
  scheduleAnalyze(80);
  schedulePrompt(110);
}

async function fetchPrompt() {
  if (promptAbort) promptAbort.abort();
  promptAbort = new AbortController();

  const isEn = englishMode;
  const enQ = enQueryInput.value.trim();
  if (isEn && !enQ) {
    renderSuggestions({ suggestions: [], replace_range: [savedCursorPos, savedCursorPos] });
    return;
  }

  const cursorPos = isEn ? savedCursorPos : editor.selectionStart;
  try {
    const resp = await fetch("/api/prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: promptAbort.signal,
      body: JSON.stringify({
        text: editor.value,
        cursor_pos: cursorPos,
        mode: isEn ? "english" : "german",
        english_query: enQ,
        model: promptModelSelect.value,
        limit: 8,
      }),
    });
    if (!resp.ok) return;
    const data = await resp.json();
    renderSuggestions(data);
  } catch (err) {
    if (err.name !== "AbortError") console.error(err);
  }
}

function schedulePrompt(delayMs = 95) {
  clearTimeout(promptTimer);
  promptTimer = setTimeout(fetchPrompt, delayMs);
}

async function fetchAnalyze() {
  if (analyzeAbort) analyzeAbort.abort();
  analyzeAbort = new AbortController();

  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: analyzeAbort.signal,
      body: JSON.stringify({
        text: editor.value,
        syntax_engine: syntaxEngineSelect.value,
        check_grammar: true,
      }),
    });
    if (!resp.ok) return;
    const data = await resp.json();
    renderSyntaxAndGrammar(data);
  } catch (err) {
    if (err.name !== "AbortError") console.error(err);
  }
}

function scheduleAnalyze(delayMs = 260) {
  clearTimeout(analyzeTimer);
  analyzeTimer = setTimeout(fetchAnalyze, delayMs);
}

function renderSyntaxAndGrammar(data) {
  const syn = data.syntax || { tokens: [], latency_ms: 0 };
  const gram = data.grammar || { matches: [], latency_ms: 0 };

  syntaxLatencyPill.textContent = `Syntax (${syn.engine}): ${syn.latency_ms} ms`;
  ltLatencyPill.textContent = `LT: ${gram.latency_ms} ms`;

  const matches = gram.matches || [];
  ltCountBadge.textContent = `${matches.length} ${matches.length === 1 ? "issue" : "issues"}`;

  // Render interactive Constituent + Case chips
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

  // Render LanguageTool matches & quick-fix buttons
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

// Event Listeners
editor.addEventListener("keydown", (e) => {
  if (e.key === "Tab") {
    e.preventDefault();
    setModeUI(true);
    return;
  }

  const popupVisible = !suggestPopup.classList.contains("hidden") && currentSuggestions.length > 0;
  if (popupVisible) {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      selectedIndex = (selectedIndex + 1) % currentSuggestions.length;
      updateActiveSuggestionHighlight();
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      selectedIndex = (selectedIndex - 1 + currentSuggestions.length) % currentSuggestions.length;
      updateActiveSuggestionHighlight();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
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
  schedulePrompt(95);
  scheduleAnalyze(280);
});

editor.addEventListener("click", () => {
  if (!englishMode) schedulePrompt(120);
});

enQueryInput.addEventListener("keydown", (e) => {
  if (e.key === "Tab" || e.key === "Escape") {
    e.preventDefault();
    closePopup();
    return;
  }
  if (e.key === "ArrowDown" && currentSuggestions.length) {
    e.preventDefault();
    selectedIndex = (selectedIndex + 1) % currentSuggestions.length;
    updateActiveSuggestionHighlight();
    return;
  }
  if (e.key === "ArrowUp" && currentSuggestions.length) {
    e.preventDefault();
    selectedIndex = (selectedIndex - 1 + currentSuggestions.length) % currentSuggestions.length;
    updateActiveSuggestionHighlight();
    return;
  }
  if (e.key === "Enter") {
    e.preventDefault();
    if (currentSuggestions.length) {
      acceptSuggestion(selectedIndex);
    }
  }
});

enQueryInput.addEventListener("input", () => {
  schedulePrompt(80);
});

suggestList.addEventListener("mousedown", (e) => {
  const li = e.target.closest(".suggest-item");
  if (!li) return;
  e.preventDefault();
  acceptSuggestion(Number(li.dataset.index));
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
  scheduleAnalyze(60);
});

lexiconSearchForm.addEventListener("submit", (e) => {
  e.preventDefault();
  if (paradigmInput.value.trim()) inspectWord(paradigmInput.value.trim());
});

syntaxEngineSelect.addEventListener("change", () => fetchAnalyze());
promptModelSelect.addEventListener("change", () => fetchPrompt());
compareBtn.addEventListener("click", runComparison);
closeCompareBtn.addEventListener("click", () => comparePanel.classList.add("hidden"));
articlesRefBtn.addEventListener("click", () => inspectWord("der"));

// Initial hydration
fetchAnalyze();
inspectWord("geben");
