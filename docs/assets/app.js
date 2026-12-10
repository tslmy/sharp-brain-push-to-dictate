(() => {
'use strict';
const $ = (h) => { const t = document.createElement('template'); t.innerHTML = h.trim(); return t.content.firstElementChild; };
const mount = (name, fn) => document.querySelectorAll('[data-w="' + name + '"]').forEach(fn);
const hex = (n, w) => n.toString(16).toUpperCase().padStart(w, '0');
// ── shared made-up numbers for the 2×2 block and the equations ──
const NW = [[-17, 42, 5, -90], [23, -8, 61, 14]];   // weights: row r, position k
const NX = [[3, -2, 4, 1], [-5, 7, 2, -6]];         // activations: frame f, position k
const SUB = (a, b) => `<sub>${a},${b}</sub>`;
const sgn = v => v < 0 ? '−' + (-v) : '' + v;
const par = v => v < 0 ? `(${sgn(v)})` : `${v}`;


// ── 1. pipeline ──
const STAGES = [
 {n:'Microphone', s:'44.1 kHz stereo', t:'Hold HOME and <code>arecord</code> captures <code>hw:0,1</code> as 16-bit stereo at 44.1 kHz. The codec puts the mono mic in one slot, so <code>moonstt</code> picks the louder channel and resamples to 16 kHz. Mic gain (<code>-g</code>, 0–7) defaults to the maximum.'},
 {n:'Trim &amp; squeeze', s:'silence handling', t:'Leading and trailing silence is cut. Inside the clip, quiet runs longer than 0.5 s are shortened to 0.24 s. Less audio means less work, and it is why a spoken full stop can come out as a comma. Taps under 0.4 s are dropped; recordings stop at 25 s.'},
 {n:'Conv front end', s:'3 convolutions', t:'Moonshine skips the spectrogram: three convolutions turn raw samples into frames of width 288. The first one has a 127-sample kernel. Its tanh is a table lookup and its group norm a per-channel integer multiply-add; the third convolution runs twice, on a coarse and a fine copy of its spiky input (section 8). Counters: <code>conv1 matmul</code>, <code>conv1 tanh</code>, <code>groupnorm</code>, <code>conv2</code>, <code>conv3</code>.'},
 {n:'Encoder', s:'6 layers', t:'Six Transformer layers: self-attention (8 heads of 36), then an MLP of width 1152. Attention scores and <code>P×V</code> are integer; GELU and exp are table lookups, and layer norm writes its quantized output directly. The matrix multiplies use the hand-scheduled kernel from section 6. Counters: <code>enc linear</code>, <code>enc attention</code>, <code>enc elementwise</code>. Runs once per clip.'},
 {n:'Decoder', s:'6 layers, KV cache', t:'Six layers generating one token at a time (up to 194). Each layer attends over its own past (cached keys and values) and over the encoder output, whose cross-attention K/V are computed once (<code>cross K/V</code>) and reused for every token. Counters: <code>dec linear</code>, <code>dec attention</code>, <code>dec elementwise</code>.'},
 {n:'ASCII vocab', s:'LM head', t:'The model knows 32,000 tokens. The engine only scores tokens that are pure ASCII, plus end-of-sentence. That shrinks the final matrix multiply (<code>head</code>), and it is also why the output is English text only.'},
 {n:'Typed text', s:'uinput or TIOCSTI', t:'The daemon reads the transcript, adds a trailing space, and injects it as key presses. If nothing was recognised, the HUD says “Nothing heard” for about a second.'}
];
mount('pipe', f => {
  const C = 140, ICON = [
    // 0 microphone
    `<g class="pp-arcs" fill="none" stroke="var(--muted)" stroke-width="2"><path d="M40 42 a24 24 0 0 0 0 36"/><path d="M30 34 a36 36 0 0 0 0 52"/><path d="M100 42 a24 24 0 0 1 0 36"/><path d="M110 34 a36 36 0 0 1 0 52"/></g>
     <rect x="58" y="28" width="24" height="48" rx="12" fill="var(--accent)"/><path d="M48 62 a22 22 0 0 0 44 0" fill="none" stroke="var(--text)" stroke-width="2.5"/><path d="M70 84 v16 M56 102 h28" stroke="var(--text)" stroke-width="2.5"/>`,
    // 1 trim and squeeze
    (() => { let p = '', x = 12; const amp = i => (i > 20 && i < 46) || (i > 70 && i < 100) ? 6 + 18 * Math.abs(Math.sin(i * 1.7)) * Math.abs(Math.sin(i * .31)) : 1.2;
      for (let i = 0; i <= 116; i++) p += (i ? 'L' : 'M') + (x + i) + ' ' + (64 + (i % 2 ? -1 : 1) * amp(i)).toFixed(1);
      return `<rect x="12" y="34" width="20" height="60" fill="var(--muted)" opacity=".18"/><rect x="59" y="34" width="22" height="60" fill="var(--muted)" opacity=".18"/><rect x="113" y="34" width="16" height="60" fill="var(--muted)" opacity=".18"/>
       <path d="${p}" fill="none" stroke="var(--pos)" stroke-width="1.4"/><text x="22" y="108" text-anchor="middle" class="pp-s">cut</text><text x="70" y="108" text-anchor="middle" class="pp-s">squeeze</text><text x="121" y="108" text-anchor="middle" class="pp-s">cut</text>`; })(),
    // 2 conv front end
    (() => { let p = ''; for (let i = 0; i <= 116; i++) p += (i ? 'L' : 'M') + (12 + i) + ' ' + (98 + 9 * Math.sin(i * .9) * Math.sin(i * .13)).toFixed(1);
      let g = ''; for (let c = 0; c < 7; c++) for (let r = 0; r < 4; r++) g += `<rect x="${26 + c * 13}" y="${18 + r * 9}" width="11" height="7" rx="1.5" fill="var(--pos)" opacity="${.35 + .5 * Math.abs(Math.sin(c * 2.1 + r))}"/>`;
      return `<path d="${p}" fill="none" stroke="var(--pos)" stroke-width="1.4"/>${g}<g class="pp-win"><rect x="12" y="84" width="22" height="28" fill="none" stroke="var(--accent)" stroke-width="2" rx="2"/><path d="M23 82 V60" stroke="var(--accent)" stroke-width="1.6" marker-end="url(#pp-ah)"/></g><text x="70" y="64" text-anchor="middle" class="pp-s">frames × 288</text>`; })(),
    // 3 encoder
    [...Array(6)].map((_, k) => `<rect x="${26 + k * 3}" y="${76 - k * 10}" width="82" height="16" rx="4" fill="color-mix(in srgb,var(--pos) ${30 + k * 10}%,var(--bg))" stroke="var(--text)" stroke-width="1"/>`).join('') + `<text x="70" y="114" text-anchor="middle" class="pp-s">attention + MLP, ×6</text>`,
    // 4 decoder
    [...Array(6)].map((_, k) => `<rect x="${14 + k * 2}" y="${86 - k * 10}" width="60" height="14" rx="4" fill="color-mix(in srgb,var(--hl) ${30 + k * 10}%,var(--bg))" stroke="var(--text)" stroke-width="1"/>`).join('') +
      ['Turn', 'left', 'at', '…'].map((t, k) => `<g class="pp-tok" style="animation-delay:${k * .5}s"><rect x="88" y="${22 + k * 21}" width="40" height="17" rx="8" fill="var(--bg)" stroke="var(--accent)"/><text x="108" y="${34 + k * 21}" text-anchor="middle" class="pp-t">${t}</text></g>`).join(''),
    // 5 ascii vocabulary
    `<path d="M18 46 H122 L90 82 V102 H50 V82 Z" fill="color-mix(in srgb,var(--muted) 18%,var(--bg))" stroke="var(--text)" stroke-width="1.5"/>
     <text x="70" y="62" text-anchor="middle" class="pp-t">32,000</text><text x="70" y="97" text-anchor="middle" class="pp-t">ASCII</text><text x="70" y="114" text-anchor="middle" class="pp-s">only these are scored</text>
     <text x="30" y="40" class="pp-s">日本</text><text x="96" y="40" class="pp-s">é ü</text>`,
    // 6 keyboard
    (() => { let k = ''; for (let r = 0; r < 3; r++) for (let c = 0; c < 9; c++) k += `<rect x="${18 + c * 11.6 + r * 3}" y="${66 + r * 11}" width="9" height="8" rx="1.5" fill="var(--muted)" opacity=".45"/>`;
      return `<rect x="12" y="24" width="116" height="26" rx="4" fill="var(--bg)" stroke="var(--text)"/><text x="18" y="41" class="pp-t">Turn left at </text><rect class="pp-caret" x="106" y="30" width="2" height="14" fill="var(--text)"/>
       <rect x="12" y="60" width="116" height="42" rx="5" fill="none" stroke="var(--text)"/>${k}<rect x="44" y="99" width="50" height="0" />`; })()
  ];
  const wrap = $(`<div class="pp-wrap"><svg class="pp" viewBox="0 0 ${C * 7} 196" role="group" aria-label="Pipeline stages, click one">
    <defs><marker id="pp-ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="var(--accent)"/></marker>
    <marker id="pp-ah2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="var(--muted)"/></marker></defs>
    ${STAGES.map((s, i) => `<g class="pp-st" data-i="${i}" tabindex="0" role="button" aria-label="${i + 1}. ${s.n.replace('&amp;', 'and')}" transform="translate(${i * C} 0)">
      <rect class="pp-bg" x="4" y="4" width="${C - 8}" height="188" rx="10"/>
      <text x="14" y="22" class="pp-n">${i + 1}</text>${ICON[i]}
      <text x="${C / 2}" y="152" text-anchor="middle" class="pp-name">${s.n}</text><text x="${C / 2}" y="170" text-anchor="middle" class="pp-s">${s.s}</text></g>` +
      (i < 6 ? `<path d="M${i * C + C - 6} 70 h10" stroke="var(--muted)" stroke-width="2" marker-end="url(#pp-ah2)"/>` : '')).join('')}
  </svg></div>`);
  const det = $('<div class="detail" aria-live="polite"></div>');
  const gs = [...wrap.querySelectorAll('.pp-st')];
  const sel = i => { gs.forEach((g, j) => { g.classList.toggle('on', j === i); g.setAttribute('aria-pressed', j === i); }); det.innerHTML = '<h4>' + (i + 1) + '. ' + STAGES[i].n + '</h4><p>' + STAGES[i].t + '</p>'; };
  gs.forEach((g, i) => { g.onclick = () => sel(i); g.onmouseenter = () => sel(i); g.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); sel(i); } }; });
  f.append(wrap, det); sel(0);
});

// ── 2. quantisation ──
mount('quant', f => {
  const W = [0.12, -0.31, 0.05, 0.44, -0.09, 0.27, -0.18, 0.36];
  f.append($(`<div>
   <div class="row"><span class="lab">Outlier (weight 4)</span><input type="range" id="q-o" min="0.44" max="4" step="0.01" value="0.44" aria-label="Outlier size"><output id="q-ov"></output></div>
   <div class="row"><span class="lab">Bits (what-if)</span><input type="range" id="q-b" min="3" max="8" step="1" value="8" aria-label="Bits"><output id="q-bv"></output></div>
   <div id="q-cells"></div><p class="out" id="q-out"></p></div>`));
  const g = id => f.querySelector('#' + id);
  const run = () => {
    const o = +g('q-o').value, bits = +g('q-b').value, L = Math.pow(2, bits - 1) - 1;
    const w = W.slice(); w[3] = o;
    const am = Math.max(...w.map(Math.abs)), s = am / L;
    const q = w.map(x => Math.round(x / s)), back = q.map(x => x * s);
    const err = w.map((x, i) => Math.abs(x - back[i]));
    const rel = err.reduce((a, b) => a + b, 0) / w.length / (w.reduce((a, b) => a + Math.abs(b), 0) / w.length);
    g('q-ov').textContent = o.toFixed(2); g('q-bv').textContent = bits + ' bit' + (bits > 7 ? ' (real)' : '');
    g('q-cells').innerHTML = '<div class="cells">' + w.map((x, i) => `<div class="cell ${i === 3 ? 'big' : ''}">w${i}<br>${x.toFixed(2)}<small>→ ${q[i]}</small><small>err ${(err[i] / s * 100).toFixed(0)}% of a step</small></div>`).join('') + '</div>';
    g('q-out').innerHTML = `scale s = max|w| / ${L} = ${s.toFixed(5)}<br>mean quantization error vs. mean |weight|: <span class="${rel > .1 ? 'bad' : 'ok'}">${(rel * 100).toFixed(1)}%</span>` + (bits === 8 ? '' : '<br><span class="note">(not what ships: the real format uses all 8 bits)</span>');
  };
  f.querySelectorAll('input').forEach(i => i.addEventListener('input', run)); run();
});

// ── 3. RTF ──
// Measured on a PW-SA3 at 454 MHz, Dec 2026: median of 3 runs, wall time / trimmed audio length.
const PTS = [[1.82, 5.34], [3.02, 5.14], [4.96, 5.33], [7.74, 5.62], [8.78, 5.39]]; // original engine
const EST = [[1.82, 3.90], [3.02, 3.94], [4.96, 4.05], [7.74, 4.23], [8.78, 3.92]]; // current engine
const interp = (P, s) => { if (s <= P[0][0]) return P[0][1]; for (let i = 1; i < P.length; i++) if (s <= P[i][0]) { const [a, b] = P[i - 1], [c, d] = P[i]; return b + (d - b) * (s - a) / (c - a); } return P[P.length - 1][1]; };
mount('rtf', f => {
  f.append($(`<div>
   <div class="row"><span class="lab">You speak for</span><input type="range" id="r-l" min="0.5" max="25" step="0.5" value="5" aria-label="Utterance length in seconds"><output id="r-lv"></output></div>
   <p class="out" id="r-out"></p>
   <div class="row"><span class="lab">Original engine</span><div class="meter"><div id="r-m0"></div><span id="r-t0"></span></div></div>
   <div class="row"><span class="lab">Current engine</span><div class="meter"><div id="r-m1" style="background:var(--neg)"></div><span id="r-t1"></span></div></div>
   <svg class="chart" viewBox="0 0 400 140" role="img" aria-label="Wait time against utterance length, original and current engine"><g id="r-svg"></g></svg>
   <p class="note" id="r-note"></p></div>`));
  const g = id => f.querySelector('#' + id);
  const draw = () => {
    const L = +g('r-l').value, r0 = interp(PTS, L), r1 = interp(EST, L), w0 = L * r0, w1 = L * r1;
    g('r-lv').textContent = L.toFixed(1) + ' s';
    g('r-out').innerHTML = `current engine: RTF ≈ <b>${r1.toFixed(1)}</b> → you wait about <b>${w1.toFixed(0)} s</b> after you let go (was ${w0.toFixed(0)} s)` + (L > 8.8 ? ' <span class="note">(beyond 8.8 s both lines are extrapolated)</span>' : '');
    g('r-m0').style.width = Math.min(100, w0 / 140 * 100) + '%'; g('r-t0').textContent = w0.toFixed(0) + ' s, measured';
    g('r-m1').style.width = Math.min(100, w1 / 140 * 100) + '%'; g('r-t1').textContent = w1.toFixed(0) + ' s, measured';
    const X = x => 30 + x / 25 * 360, Y = y => 125 - y / 140 * 110;
    const path = P => { let p = ''; for (let s = 0.5; s <= 25; s += 0.5) p += (p ? 'L' : 'M') + X(s).toFixed(1) + ' ' + Y(s * interp(P, s)).toFixed(1); return p; };
    g('r-svg').innerHTML = `<line x1="30" y1="125" x2="390" y2="125" stroke="var(--rule)"/><line x1="30" y1="15" x2="30" y2="125" stroke="var(--rule)"/>` +
      [0, 5, 10, 15, 20, 25].map(s => `<text x="${X(s)}" y="138" text-anchor="middle">${s}s</text>`).join('') + [0, 70, 140].map(y => `<text x="26" y="${Y(y) + 4}" text-anchor="end">${y}</text>`).join('') +
      `<path d="${path(PTS)}" fill="none" stroke="var(--pos)" stroke-width="1.5" stroke-dasharray="4 3"/><path d="${path(EST)}" fill="none" stroke="var(--neg)" stroke-width="2"/>` +
      `<line x1="${X(L)}" y1="${Y(w0)}" x2="${X(L)}" y2="${Y(w1)}" stroke="var(--hl)" stroke-width="2"/><circle cx="${X(L)}" cy="${Y(w1)}" r="5" fill="var(--hl)" stroke="var(--text)"/>` +
      PTS.map(([a, b]) => `<circle cx="${X(a)}" cy="${Y(a * b)}" r="3" fill="var(--pos)"/>`).join('') + EST.map(([a, b]) => `<circle cx="${X(a)}" cy="${Y(a * b)}" r="3" fill="var(--neg)"/>`).join('') +
      `<text x="44" y="22" style="fill:var(--pos);font-size:8.5px">● original engine</text><text x="44" y="33" style="fill:var(--neg);font-size:8.5px">● current engine (both measured on a PW-SA3, 454 MHz)</text>`;
    g('r-note').textContent = 'Each line interpolates between its own dots. Recordings stop at 25 s, and squeezed pauses make the effective clip shorter than the time you held the key.';
  };
  g('r-l').addEventListener('input', draw); draw();
});

// ── 4. HUD ──
mount('hud', f => {
  f.append($(`<div>
   <div class="screen" id="h-s"><div class="app" id="h-a"></div><div class="hud s0" id="h-h" hidden></div></div>
   <div class="row" style="margin-top:.7rem"><button type="button" id="h-k">Hold HOME</button><button type="button" id="h-tap">Quick tap</button><button type="button" id="h-sil">Hold in silence</button></div>
   <div class="row"><span class="lab">Backend</span><select id="h-b" aria-label="Typing backend"><option value="uinput">uinput (virtual keyboard)</option><option value="tty">tty (TIOCSTI)</option></select>
   <span class="lab" style="min-width:0">Cursor in</span><select id="h-w" aria-label="Where the cursor is"><option value="con">a console shell</option><option value="gui">a GUI app (X)</option></select>
   <label><input type="checkbox" id="h-f" checked> fast-forward ×5</label></div>
   <p class="out" id="h-log"></p></div>`));
  const g = id => f.querySelector('#' + id);
  const hud = g('h-h'), app = g('h-a'), log = g('h-log');
  const TEXT = 'Turn left at the next intersection.';
  let typed = '', state = 'idle', timer = 0, t0 = 0;
  const render = () => { app.innerHTML = (g('h-w').value === 'con' ? '<div>brain:~# <b>' : '<div>Notes — new memo<br><b>') .replace('<b>', '') + typed.replace(/ $/, ' ') + '<span class="caret"></span></div>'; };
  const show = (s, label) => { hud.hidden = false; hud.className = 'hud s' + s; hud.innerHTML = (s === 0 ? '<i></i>' : '') + label; };
  const setLog = t => log.textContent = t;
  const stop = () => { clearInterval(timer); timer = 0; };
  const finish = (ok) => {
    stop();
    if (!ok) { show(2, 'Nothing heard'); state = 'idle'; setLog('transcript empty → HUD shows “Nothing heard” for ~1.2 s.'); setTimeout(() => { if (state === 'idle') hud.hidden = true; }, 1200); return; }
    hud.hidden = true; state = 'idle';
    const be = g('h-b').value, w = g('h-w').value;
    if (be === 'tty' && w === 'gui') { setLog('TIOCSTI only injects into the console input queue: the GUI app never sees it. Switch to uinput.'); return; }
    typed += TEXT + ' '; render(); setLog('typed with ' + (be === 'uinput' ? 'a virtual keyboard (/dev/uinput)' : 'TIOCSTI on the active VT') + ', trailing space included.');
  };
  const press = () => { if (state !== 'idle') return; state = 'rec'; t0 = performance.now(); setLog('holding… (taps under 0.4 s are ignored)'); timer = setInterval(() => { const h = (performance.now() - t0) / 1000; show(0, 'Listening… ' + h.toFixed(1) + 's'); if (h > 25) release(); }, 100); show(0, 'Listening… 0.0s'); };
  const release = (silent) => {
    if (state !== 'rec') return; stop();
    const held = (performance.now() - t0) / 1000;
    if (held < 0.4) { hud.hidden = true; state = 'idle'; setLog('held ' + held.toFixed(2) + ' s < 0.4 s → ignored, nothing recorded.'); return; }
    if (silent === true) { state = 'xcr'; }
    state = 'xcr'; const ff = g('h-f').checked ? 5 : 1, need = Math.min(held, 25) * 4 / ff, ts = performance.now();
    setLog('RTF ≈ 4 (measured on a PW-SA3 at 454 MHz) → a ' + held.toFixed(1) + ' s clip needs ~' + (held * 4).toFixed(0) + ' s' + (ff > 1 ? ' (shown ×5 faster)' : '') + '.');
    show(1, 'Transcribing… 0s');
    timer = setInterval(() => { const e = (performance.now() - ts) / 1000; show(1, 'Transcribing… ' + Math.floor(e * ff) + 's'); if (e >= need) finish(!silentMode); }, 200);
  };
  let silentMode = false;
  const k = g('h-k');
  k.addEventListener('pointerdown', e => { silentMode = false; k.setPointerCapture(e.pointerId); press(); });
  k.addEventListener('pointerup', () => release());
  k.addEventListener('keydown', e => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { e.preventDefault(); silentMode = false; press(); } });
  k.addEventListener('keyup', e => { if (e.key === ' ' || e.key === 'Enter') release(); });
  g('h-tap').onclick = () => { if (state !== 'idle') return; silentMode = false; press(); setTimeout(release, 150); };
  g('h-sil').onclick = () => { if (state !== 'idle') return; silentMode = true; press(); setTimeout(release, 1500); };
  g('h-w').onchange = () => { typed = ''; render(); };
  render();
});
// ── 5. where the cycles go ──
const CATS = [
 {k:'Matrix multiplies', c:'var(--pos)', b:6644, n:4871, t:'Every linear layer and the convolutions: the int8 × int16 kernel. Step 1 rewrote its inner loop.'},
 {k:'Attention', c:'color-mix(in srgb,var(--pos) 55%,var(--bg))', b:780, n:420, t:'Scores (Q·K) and the weighted sum (P·V), both int16 × int16. Step 1’s 2×2 block applied here too.'},
 {k:'Soft-float', c:'var(--neg)', b:1602, n:477, t:'Library calls standing in for the missing FPU: output scaling, layer norm, tanh, group norm, WAV reading, start-up tables. Step 2.'},
 {k:'Everything else', c:'var(--muted)', b:850, n:426, t:'Quantizing activations, copying, softmax bookkeeping, the decoder loop, start-up.'},
 {k:'Memory stalls', c:'var(--hl)', b:1410, n:1461, t:'D-cache read misses × 70 cycles. Roughly unchanged: the kernel reads the same weights, just faster.'}
];
mount('cycles', f => {
  f.append($(`<div>
   <div class="row" role="group" aria-label="Engine"><button type="button" data-e="b" aria-pressed="true">Original engine</button><button type="button" data-e="n" aria-pressed="false">Current engine</button></div>
   <div class="stack" id="c-bar" role="list"></div><div class="stack ghost" id="c-ghost" aria-hidden="true"></div>
   <div class="legend" id="c-leg"></div>
   <p class="out" id="c-out"></p><div class="detail" id="c-det" aria-live="polite"></div></div>`));
  const g = id => f.querySelector('#' + id);
  const TB = CATS.reduce((a, c) => a + c.b, 0);
  let e = 'b', pick = 2;
  const draw = () => {
    const T = CATS.reduce((a, c) => a + c[e], 0);
    f.querySelectorAll('[data-e]').forEach(b => b.setAttribute('aria-pressed', b.dataset.e === e));
    g('c-bar').style.width = (T / TB * 100) + '%';
    g('c-bar').innerHTML = CATS.map((c, i) => `<button type="button" role="listitem" class="seg${i === pick ? ' on' : ''}" data-i="${i}" style="flex:${c[e]};background:${c.c}" aria-label="${c.k}: ${(c[e] / 1000).toFixed(2)} billion cycles"><span>${c[e] / T > .09 ? Math.round(c[e] / T * 100) + '%' : ''}</span></button>`).join('');
    g('c-ghost').style.display = e === 'n' ? '' : 'none';
    g('c-leg').innerHTML = CATS.map(c => `<span><i style="background:${c.c}"></i>${c.k}</span>`).join('');
    const s = T / 454 * 1000;
    g('c-out').innerHTML = `total ≈ <b>${(T / 1000).toFixed(2)}</b> billion cycles → <b>${(s / 1000).toFixed(1)} s</b> at 454 MHz for 4.8 s of speech (RTF ${(s / 1000 / 4.8).toFixed(1)})` + (e === 'n' ? ` · <span class="ok">${(TB / T).toFixed(2)}× faster</span>` : '');
    const c = CATS[pick];
    g('c-det').innerHTML = `<h4>${c.k}</h4><p>${c.t}</p><p class="mono">original ${(c.b / 1000).toFixed(2)} G → current ${(c.n / 1000).toFixed(2)} G cycles (${c.n < c.b ? '−' + Math.round((1 - c.n / c.b) * 100) + '%' : '+' + Math.round((c.n / c.b - 1) * 100) + '%'})</p>`;
    g('c-bar').querySelectorAll('.seg').forEach(b => { const h = () => { pick = +b.dataset.i; draw(); b.parentNode.children[pick].focus({preventScroll: true}); }; b.onclick = h; b.onmouseenter = () => { if (pick !== +b.dataset.i) { pick = +b.dataset.i; draw(); } }; });
  };
  f.querySelectorAll('[data-e]').forEach(b => b.onclick = () => { e = b.dataset.e; draw(); });
  draw();
});

// ── 6. inner loop, cycle by cycle ──
// The compiled loop is GCC's output for the original dot_w22 (from the shipped
// binary); the hand loop is one of the two unrolled blocks of moonstt_k22.
const LOOPS = {
 gcc: `ldr r3, [sp, #16]|add r1, r1, #1|cmp r3, r1|ldr r3, [sp, #4]|ldr r5, [sp, #8]|ldr r2, [r3, #4]!|ldr r6, [r0, #-4]|ldr r8, [r0], #8|str r3, [sp, #4]|ldr r3, [r5, #4]!|str r8, [sp, #12]|ldr r7, [ip, #-4]|and r8, r2, fp|str r5, [sp, #8]|and r2, fp, r2, lsr #8|ldr r5, [ip], #8|smlabb lr, r8, r7, lr|smlatt lr, r8, r7, lr|smlabb sl, r8, r6, sl|smlatt sl, r8, r6, sl|smlabb lr, r2, r5, lr|smlatt lr, r2, r5, lr|ldr r8, [sp, #12]|smlabb sl, r2, r8, sl|smlatt sl, r2, r8, sl|and r2, r3, fp|and r3, fp, r3, lsr #8|smlabb r4, r2, r7, r4|smlatt r4, r2, r7, r4|smlabb r9, r2, r6, r9|smlatt r9, r2, r6, r9|smlabb r4, r3, r5, r4|smlatt r4, r3, r5, r4|smlabb r9, r3, r8, r9|smlatt r9, r3, r8, r9|bgt (loop)`,
 hand: `ldr r9, [r0], #4|ldr r10, [r1], #4|ldr r11, [r2], #4|ldr r12, [r2], #4|and lr, r9, r8|smlabb r4, lr, r11, r4|smlabb r6, lr, r12, r6|smlatt r4, lr, r11, r4|smlatt r6, lr, r12, r6|and lr, r10, r8|smlabb r5, lr, r11, r5|smlabb r7, lr, r12, r7|smlatt r5, lr, r11, r5|smlatt r7, lr, r12, r7|ldr r11, [r2], #4|ldr r12, [r2], #4|and lr, r8, r9, lsr #8|smlabb r4, lr, r11, r4|smlabb r6, lr, r12, r6|smlatt r4, lr, r11, r4|smlatt r6, lr, r12, r6|and lr, r8, r10, lsr #8|smlabb r5, lr, r11, r5|smlabb r7, lr, r12, r7|smlatt r5, lr, r11, r5|smlatt r7, lr, r12, r7|cmp + bne (shared, 2 blocks)`
};
// ARM926EJ-S model: one issue per cycle; a load or SMLAxy result is ready 2 cycles
// after issue (so using it next costs 1 stall); writeback and ALU results are
// ready next cycle; a taken branch costs 2 extra cycles.
const simLoop = src => {
  const rows = src.split('|'), ready = {}, from = {}, out = [];
  let cyc = 0;
  rows.forEach((t, i) => {
    const op = t.split(' ')[0], regs = (t.match(/\b(r\d+|sp|ip|lr|sl|fp)\b/g) || []);
    let d = [], s = [], lat = 1, extra = 0;
    if (t.startsWith('cmp +')) { extra = 1; }
    else if (op === 'ldr') { d = [regs[0]]; s = [regs[1]]; lat = 2; }
    else if (op === 'str') { s = regs.slice(); }
    else if (op.startsWith('sml')) { d = [regs[0]]; s = regs.slice(1); lat = 2; }
    else if (op === 'cmp') { d = ['cpsr']; s = regs; }
    else if (op === 'bgt') { s = ['cpsr']; extra = 2; }
    else { d = [regs[0]]; s = regs.slice(1); }
    let start = cyc, why = null;
    s.forEach(r => { if (ready[r] > start) { start = ready[r]; why = r; } });
    const stall = start - cyc;
    const wb = /\]!|\], #/.test(t) ? t.match(/\[(\w+)/)[1] : null;
    out.push({t, i, start, stall, why, src: why ? from[why] : null, len: 1 + extra, d: d.concat(wb ? [wb] : []), s});
    d.forEach(r => { ready[r] = start + lat; from[r] = i; });
    if (wb) { ready[wb] = start + 1; from[wb] = i; }
    cyc = start + 1 + extra;
  });
  return {rows: out, total: cyc};
};
const RN = r => ({sl: 'r10', fp: 'r11', ip: 'r12'}[r] || r);
const explain = t => {
  const op = t.split(' ')[0], R = (t.match(/\b(r\d+|sp|ip|lr|sl|fp)\b/g) || []).map(RN);
  if (t.startsWith('cmp +')) return 'Compare with the end pointer and branch back to the top if not done.';
  if (op === 'ldr' && /\[sp/.test(t)) return `Reload a value the compiler spilled to the stack into ${R[0]}.`;
  if (op === 'ldr' && /\[r\d+, #\d+\]!/.test(t)) return `Move the pointer in ${R[1]} to the next word, and load that word into ${R[0]}.`;
  if (op === 'ldr') return `Load the word that ${R[1]} points at into ${R[0]}` + (/\], #/.test(t) ? `, and move ${R[1]} along to the next one.` : '.');
  if (op === 'str') return `Spill ${R[0]} to the stack in memory: there are not enough registers to keep it.`;
  if (op === 'and') return /lsr/.test(t) ? `Shift the weight word in ${R[R.length - 1]} one byte to the right, then mask it: the 3rd and 4th weights land in the two halves of ${R[0]}.` : `Mask the weight word: keep bytes 0 and 2, so the 1st and 2nd weights land in the two halves of ${R[0]}.`;
  if (op === 'smlabb') return `Multiply the bottom half of ${R[1]} by the bottom half of ${R[2]}, and add it to the total in ${R[0]}.`;
  if (op === 'smlatt') return `Multiply the top half of ${R[1]} by the top half of ${R[2]}, and add it to the total in ${R[0]}.`;
  if (op === 'add') return `Count one more pass in ${R[0]}.`;
  if (op === 'cmp') return 'Compare: has the loop reached the end?';
  if (op === 'bgt') return 'Branch back to the top of the loop (2 extra cycles).';
  return '';
};
mount('pipeline', f => {
  f.append($(`<div>
   <div class="row" role="group" aria-label="Loop"><button type="button" data-l="gcc" aria-pressed="true">Compiler’s loop</button><button type="button" data-l="hand" aria-pressed="false">Hand-written loop</button></div>
   <p class="out" id="p-out"></p>
   <div class="tl-wrap"><svg class="tl" id="p-svg" role="img"></svg></div>
   <div class="detail" id="p-det" aria-live="polite"></div></div>`));
  const g = id => f.querySelector('#' + id);
  let L = 'gcc', pick = -1;
  const draw = () => {
    const {rows, total} = simLoop(LOOPS[L]);
    const stalls = rows.reduce((a, r) => a + r.stall, 0), macs = 16;
    f.querySelectorAll('[data-l]').forEach(b => b.setAttribute('aria-pressed', b.dataset.l === L));
    const nl = rows.filter(r => /^(ldr|str)/.test(r.t)).length, ns = rows.filter(r => r.t.startsWith('str') || /\[sp/.test(r.t)).length;
    g('p-out').innerHTML = `${rows.length} rows · <b>${total}</b> cycles for ${macs} multiply-accumulates = <b>${(total / macs).toFixed(2)}</b> cycles each · <span class="${stalls ? 'bad' : 'ok'}">${stalls} stall cycles</span> · ${ns} stack loads/stores`;
    const LW = 210, CW = 9, RH = 13, W = LW + 50 * CW + 10, H = rows.length * RH + 22;
    const svg = g('p-svg'); svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.style.minWidth = W * .85 + 'px';
    svg.setAttribute('aria-label', `${L === 'gcc' ? 'Compiled' : 'Hand-written'} loop: ${total} cycles, ${stalls} stalls`);
    let h = '';
    for (let c = 0; c <= 50; c += 10) h += `<line x1="${LW + c * CW}" y1="14" x2="${LW + c * CW}" y2="${H}" stroke="var(--rule)"/><text x="${LW + c * CW}" y="10" text-anchor="middle">${c}</text>`;
    rows.forEach((r, j) => {
      const y = 16 + j * RH, on = j === pick, src = pick >= 0 && rows[pick].src === j;
      h += `<g class="tl-row${on ? ' on' : ''}${src ? ' src' : ''}" data-j="${j}"><rect class="hit" x="0" y="${y - 1}" width="${W}" height="${RH}"/>` +
        `<text class="ins" x="4" y="${y + 9}">${r.t.length > 32 ? r.t.slice(0, 31) + '…' : r.t}</text>`;
      for (let k = 0; k < r.stall; k++) h += `<rect x="${LW + (r.start - r.stall + k) * CW + 1}" y="${y + 1}" width="${CW - 2}" height="${RH - 3}" fill="var(--neg)" rx="1.5"/>`;
      h += `<rect x="${LW + r.start * CW + 1}" y="${y + 1}" width="${r.len * CW - 2}" height="${RH - 3}" fill="${/^sml/.test(r.t) ? 'var(--pos)' : /^(ldr|str)/.test(r.t) ? 'var(--muted)' : 'color-mix(in srgb,var(--muted) 55%,var(--bg))'}" rx="1.5"/></g>`;
    });
    svg.innerHTML = h;
    const r = rows[pick];
    g('p-det').innerHTML = !r ? '<p>Blue: multiply-accumulate. Dark grey: load or store. Light grey: other. Hover or tap a row.</p>' :
      `<h4>${r.t}</h4><p>${explain(r.t)}</p><p>` + (r.stall ? `<span class="bad">Stalls <b>${r.stall}</b> cycle${r.stall > 1 ? 's' : ''}</span> for <code>${r.why}</code>, which the instruction just before it (<code>${rows[r.src].t}</code>) is still producing: a loaded value or a multiply result is not ready for the very next instruction.` : 'No stall: everything it reads is ready.') +
      (r.t.startsWith('cmp +') ? ' The compare and taken branch cost 4 cycles per pass, and the loop is unrolled twice: 2 per block.' : '') +
      (/\[sp/.test(r.t) ? ' This stack access exists only because the compiler ran out of registers (a spill).' : '') + '</p>';
    svg.querySelectorAll('.tl-row').forEach(n => { n.onmouseenter = n.onclick = () => { if (pick !== +n.dataset.j) { pick = +n.dataset.j; draw(); } }; });
  };
  f.querySelectorAll('[data-l]').forEach(b => b.onclick = () => { L = b.dataset.l; pick = -1; draw(); });
  draw();
});

// ── 7. a spiky signal, one scale vs two passes ──
mount('spiky', f => {
  // deterministic synthetic stand-in: half-normal bulk (median ~0.09), small negatives, ~1% spikes
  let seed = 7; const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const N = 4096, base = [], spike = [];
  for (let i = 0; i < N; i++) { const v = Math.abs(gauss()) * 0.135; base.push(rnd() < .2 ? -Math.min(v, .17) : v); spike.push(i > 60 && rnd() < .01 ? .15 + .85 * rnd() : 0); }
  spike[2000] = 1; spike[30] = .35;
  f.append($(`<div>
   <div class="row"><span class="lab">Largest spike</span><input type="range" id="s-m" min="0" max="7" step="0.05" value="6.75" aria-label="Largest spike, log2"><output id="s-mv"></output></div>
   <div class="row" role="group" aria-label="Quantisation"><button type="button" data-q="1" aria-pressed="true">One global scale</button><button type="button" data-q="2" aria-pressed="false">Two passes</button></div>
   <svg class="chart" viewBox="0 0 560 140" role="img" aria-label="First 48 values and their quantized versions"><g id="s-svg"></g></svg>
   <p class="out" id="s-out"></p></div>`));
  const g = id => f.querySelector('#' + id);
  let mode = 1;
  const draw = () => {
    const M = Math.pow(2, +g('s-m').value);
    const x = base.map((v, i) => spike[i] ? spike[i] * M : v);
    const mx = Math.max(...x.map(Math.abs)), st = Math.pow(2, Math.ceil(Math.log2(mx / 2047)));
    const q1 = v => Math.max(-2047, Math.min(2047, Math.round(v / st))) * st;
    const q = x.map(v => { const h = q1(v); return mode === 1 ? h : h + Math.round((v - h) / (st / 2048)) * (st / 2048); });
    const snr = (idx) => { let a = 0, b = 0; idx.forEach(i => { a += x[i] * x[i]; b += (x[i] - q[i]) ** 2; }); return b ? 10 * Math.log10(a / b) : Infinity; };
    const all = x.map((_, i) => i), small = all.filter(i => !spike[i]);
    const coarse = small.filter(i => Math.abs(Math.round(x[i] / st)) <= 1).length / small.length;
    const fmt = v => v === Infinity || v > 99 ? '> 99' : v.toFixed(1);
    g('s-mv').textContent = mx.toFixed(mx < 10 ? 2 : 0);
    f.querySelectorAll('[data-q]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.q === mode));
    const top = .5, X = i => 34 + i * 10.8, Y = v => 72 - Math.max(-top, Math.min(top, v)) / top * 58;
    let h = `<line x1="32" y1="${Y(0)}" x2="556" y2="${Y(0)}" stroke="var(--rule)"/><text x="24" y="${Y(top) + 4}" text-anchor="end">${top}</text><text x="24" y="${Y(-top) + 4}" text-anchor="end">−${top}</text><text x="24" y="${Y(0) + 4}" text-anchor="end">0</text>`;
    if (st <= top) for (let k = st; k <= top; k += st) if (top / st <= 40) h += `<line x1="32" y1="${Y(k)}" x2="556" y2="${Y(k)}" stroke="var(--rule)" stroke-dasharray="1 3"/><line x1="32" y1="${Y(-k)}" x2="556" y2="${Y(-k)}" stroke="var(--rule)" stroke-dasharray="1 3"/>`;
    for (let i = 0; i < 48; i++) {
      const cl = Math.abs(x[i]) > top;
      h += `<rect x="${X(i)}" y="${Math.min(Y(0), Y(x[i]))}" width="4.5" height="${Math.abs(Y(x[i]) - Y(0))}" fill="var(--muted)" opacity=".55"/>` +
        `<rect x="${X(i) + 4.5}" y="${Math.min(Y(0), Y(q[i]))}" width="4.5" height="${Math.max(.8, Math.abs(Y(q[i]) - Y(0)))}" fill="var(--neg)"/>` + (cl ? `<text x="${X(i) + 4.5}" y="10" text-anchor="middle" fill="var(--neg)">↑${x[i].toFixed(0)}</text>` : '');
    }
    g('s-svg').innerHTML = h;
    g('s-out').innerHTML = `step = 2<sup>${Math.log2(st)}</sup> = ${st < .01 ? st.toExponential(1) : st.toFixed(st < .1 ? 4 : 2)}${mode === 2 ? `, residual step = 2<sup>${Math.log2(st) - 11}</sup>` : ''}<br>` +
      `SNR, all values: <b>${fmt(snr(all))} dB</b> · SNR, non-spike values: <b class="${snr(small) < 25 ? 'bad' : 'ok'}">${fmt(snr(small))} dB</b><br>` +
      `non-spike values within one coarse step of zero: <b class="${coarse > .5 && mode === 1 ? "bad" : ""}">${(coarse * 100).toFixed(0)}%</b>` + (mode === 2 ? ' <span class="note">(the residual pass recovers them)</span>' : '');
  };
  g('s-m').addEventListener('input', draw);
  f.querySelectorAll('[data-q]').forEach(b => b.onclick = () => { mode = +b.dataset.q; draw(); });
  draw();
});
// ── 8. masks, animated ──
mount('masks', f => {
  const W = [-17, 42, 5, -90], A = [3, -2, 4, 1], P = W.map(w => w + 128);
  const COL = ['var(--pos)', 'var(--neg)', 'var(--hl)', 'var(--ok)'];
  // weight k sits in memory byte MEMB[k]: bytes low→high hold weights 1, 3, 2, 4
  const MEMB = [0, 2, 1, 3];
  const BW = 78, GAP = 8, X0 = 128, ROW = {mem: 8, reg: 82, gone: 118, mask: 156}, slotX = s => X0 + s * (BW + GAP);
  // slot 0 is the most significant byte (drawn on the left, like a written number)
  const at = (row, slot, st) => ({row, slot, st: st || 'on'});
  const memPos = k => at('mem', 3 - MEMB[k]);
  const regPos = k => at('reg', 3 - MEMB[k]);
  const S = [
    {t: 'Memory holds four weights, each with 128 added, packed into one 32-bit word in the byte order 1st, 3rd, 2nd, 4th (lowest byte on the right).', pos: k => memPos(k)},
    {t: 'One load (<code>LDR</code>) copies the whole word into a register. Four weights, one memory access.', pos: k => regPos(k)},
    {t: 'AND with the mask <code>0x00ff00ff</code>: where the mask byte is <code>ff</code> the weight byte stays, where it is <code>00</code> the byte is cleared. The 3rd and 4th weights drop out.', mask: 1, pos: k => k >= 2 ? at('gone', 3 - MEMB[k], 'gone') : regPos(k)},
    {t: 'What is left reads as two 16-bit halves: the 2nd weight in the top half, the 1st in the bottom half, each padded with a zero byte. Exactly what <code>SMLAxy</code> reads.', lanes: 1, zero: [0, 2], pos: k => k >= 2 ? at('gone', 3 - MEMB[k], 'gone') : regPos(k)},
    {t: '<code>SMLABB</code>: bottom half × bottom half (1st weight × 1st activation), added to the accumulator.', lanes: 1, zero: [0, 2], act: 0, hl: [0], mac: [0], pos: k => k >= 2 ? at('gone', 3 - MEMB[k], 'gone') : regPos(k)},
    {t: '<code>SMLATT</code>: top half × top half (2nd weight × 2nd activation).', lanes: 1, zero: [0, 2], act: 0, hl: [1], mac: [0, 1], pos: k => k >= 2 ? at('gone', 3 - MEMB[k], 'gone') : regPos(k)},
    {t: 'Back to the original word, shifted right by 8 bits (<code>lsr #8</code>): every byte slides one place to the right, and the lowest one, the 1st weight, falls off the end.', mac: [0, 1], pos: k => k === 0 ? at('reg', 4, 'off') : at('reg', 3 - MEMB[k] + 1)},
    {t: 'Mask again. This time the 2nd weight is cleared, and the 4th and 3rd weights sit in the top and bottom halves.', lanes: 1, mask: 1, zero: [0, 2], mac: [0, 1], pos: k => k === 0 ? at('reg', 4, 'off') : k === 1 ? at('gone', 2, 'gone') : at('reg', 3 - MEMB[k] + 1)},
    {t: '<code>SMLABB</code> and <code>SMLATT</code> again, with the next two activations. Four weights used, one load.', lanes: 1, zero: [0, 2], act: 1, hl: [2, 3], mac: [0, 1, 2, 3], pos: k => k === 0 ? at('reg', 4, 'off') : k === 1 ? at('gone', 2, 'gone') : at('reg', 3 - MEMB[k] + 1)},
    {t: 'Last, take back the extra 128s once: subtract 128 × (sum of the activations). The accumulator now holds the true dot product.', mac: [0, 1, 2, 3], fix: 1, pos: k => k === 0 ? at('reg', 4, 'off') : k === 1 ? at('gone', 2, 'gone') : at('reg', 3 - MEMB[k] + 1, 'dim')}
  ];
  f.append($(`<div class="mk">
   <div class="row" role="group" aria-label="Animation controls"><button type="button" id="m-play">▶ Play</button><button type="button" id="m-prev" aria-label="Previous step">‹ Back</button><button type="button" id="m-next" aria-label="Next step">Next ›</button><span class="note" id="m-n"></span></div>
   <div class="mk-wrap"><div class="mk-stage" id="m-st">
     <span class="mk-lab" style="top:${ROW.mem + 12}px">Memory</span><span class="mk-lab" style="top:${ROW.reg + 12}px">Register</span><span class="mk-lab" style="top:${ROW.mask + 12}px" id="m-ml">Mask</span>
     ${[0, 1, 2, 3].map(s => `<div class="mk-slot" style="left:${slotX(s)}px;top:${ROW.mem}px"></div><div class="mk-slot" style="left:${slotX(s)}px;top:${ROW.reg}px"></div>`).join('')}
     ${[0, 1, 2, 3].map(s => `<div class="byte mk-zero" data-s="${s}" style="left:${slotX(s)}px;top:${ROW.reg}px;--c:transparent"><b>00</b><small>zero</small></div>`).join('')}
     ${['00', 'ff', '00', 'ff'].map((x, s) => `<div class="byte maskb mk-mask${x === 'ff' ? ' keep' : ''}" style="left:${slotX(s)}px;top:${ROW.mask}px"><b>${x}</b><small>${x === 'ff' ? 'keep' : 'clear'}</small></div>`).join('')}
     <div class="mk-lane" style="left:${slotX(0) - 3}px;top:${ROW.reg + 52}px;width:${2 * BW + GAP + 6}px">top half</div><div class="mk-lane" style="left:${slotX(2) - 3}px;top:${ROW.reg + 52}px;width:${2 * BW + GAP + 6}px">bottom half</div>
     ${W.map((_, k) => `<div class="byte mk-ghost" style="left:${slotX(3 - MEMB[k])}px;top:${ROW.mem}px;--c:${COL[k]}"><b>weight ${k + 1}</b><small>0x${hex(P[k], 2)} (${P[k]})</small></div>`).join('')}
     ${W.map((_, k) => `<div class="byte mk-w" data-k="${k}" style="--c:${COL[k]}"><b>weight ${k + 1}</b><small>0x${hex(P[k], 2)} (${P[k]})</small></div>`).join('')}
   </div></div>
   <div class="mk-row"><span class="lab">Activations</span><div class="bytes" id="m-act"></div></div>
   <div class="mk-row"><span class="lab">Accumulator</span><div class="mk-tot" id="m-tot"></div></div>
   <div class="detail" aria-live="polite"><p id="m-t"></p></div></div>`));
  const g = id => f.querySelector('#' + id);
  const blocks = [...f.querySelectorAll('.mk-w')], zeros = [...f.querySelectorAll('.mk-zero')], masks = [...f.querySelectorAll('.mk-mask')], lanes = [...f.querySelectorAll('.mk-lane')];
  let i = 0, timer = 0;
  const draw = () => {
    const st = S[i];
    g('m-n').textContent = `step ${i + 1} of ${S.length}`;
    blocks.forEach((b, k) => { const p = st.pos(k); b.style.transform = `translate(${slotX(p.slot)}px,${ROW[p.row]}px)`; b.className = 'byte mk-w st-' + p.st + ((st.hl || []).includes(k) ? ' hl' : ''); });
    zeros.forEach((z, s) => z.classList.toggle('show', (st.zero || []).includes(s)));
    masks.forEach(m => m.classList.toggle('show', !!st.mask)); g('m-ml').classList.toggle('show', !!st.mask);
    lanes.forEach(l => l.classList.toggle('show', !!st.lanes));
    g('m-act').innerHTML = st.act === undefined ? '<span class="note">—</span>' : (() => { const k = st.act * 2; return `<div class="lane pop"><div class="byte actb${(st.hl || []).includes(k + 1) ? ' hl' : ''}"><b>${A[k + 1]}</b><small>activation ${k + 2}</small></div><span>top half</span></div><div class="lane pop"><div class="byte actb${(st.hl || []).includes(k) ? ' hl' : ''}"><b>${A[k]}</b><small>activation ${k + 1}</small></div><span>bottom half</span></div>`; })();
    const m = st.mac || [], tot = m.reduce((a, k) => a + P[k] * A[k], 0);
    let h = m.map(k => `<span class="term" style="--c:${COL[k]}">${P[k]}×${A[k]}</span>`).join(' + ') || '0';
    h += ` = <b>${tot}</b>`;
    if (st.fix) { const sa = A.reduce((a, b) => a + b, 0), tr = W.reduce((a, w, k) => a + w * A[k], 0); h += `<br><span class="pop">${tot} − 128 × ${sa} = <b>${tot - 128 * sa}</b> · check: ${W.map((w, k) => `(${w})×${A[k]}`).join(' + ')} = <b class="ok">${tr}</b></span>`; }
    g('m-tot').innerHTML = h;
    g('m-t').innerHTML = st.t;
    g('m-prev').disabled = i === 0; g('m-next').disabled = i === S.length - 1;
  };
  const stop = () => { clearInterval(timer); timer = 0; g('m-play').textContent = '▶ Play'; };
  g('m-play').onclick = () => { if (timer) return stop(); if (i === S.length - 1) i = 0; draw(); g('m-play').textContent = '❚❚ Pause'; timer = setInterval(() => { if (i < S.length - 1) { i++; draw(); } else stop(); }, 2600); };
  g('m-prev').onclick = () => { stop(); if (i) { i--; draw(); } };
  g('m-next').onclick = () => { stop(); if (i < S.length - 1) { i++; draw(); } };
  draw();
});

// ── 9. registers and accumulators, animated ──
const REGS = ['r0', 'r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7', 'r8', 'r9', 'r10', 'r11', 'r12', 'sp', 'lr', 'pc'];
const ROLES = {
  hand: {r0: ['ptr', 'weights, row 1'], r1: ['ptr', 'weights, row 2'], r2: ['ptr', 'activations'], r3: ['ptr', 'end marker'], r4: ['acc', 'total: row 1 × frame 1'], r5: ['acc', 'total: row 2 × frame 1'], r6: ['acc', 'total: row 1 × frame 2'], r7: ['acc', 'total: row 2 × frame 2'], r8: ['mask', 'the mask'], r9: ['data', 'weight word, row 1'], r10: ['data', 'weight word, row 2'], r11: ['data', 'activations, frame 1'], r12: ['data', 'activations, frame 2'], sp: ['sys', 'stack pointer'], lr: ['data', 'unpacked weights'], pc: ['sys', 'program counter']},
  gcc: {r0: ['ptr', 'activations, frame 1'], r1: ['ptr', 'pass counter'], r2: ['data', 'weights (scratch)'], r3: ['data', 'weights (scratch)'], r4: ['acc', 'total: row 2 × frame 2'], r5: ['data', 'scratch'], r6: ['data', 'activations, frame 1'], r7: ['data', 'activations, frame 2'], r8: ['data', 'scratch'], r9: ['acc', 'total: row 2 × frame 1'], r10: ['acc', 'total: row 1 × frame 1'], r11: ['mask', 'the mask'], r12: ['ptr', 'activations, frame 2'], sp: ['sys', 'stack pointer'], lr: ['acc', 'total: row 1 × frame 2'], pc: ['sys', 'program counter']}
};
const LOADS = {gcc: {5: {w: 0}, 9: {w: 1}, 6: {f: 0, k: 0}, 7: {f: 0, k: 2}, 11: {f: 1, k: 0}, 15: {f: 1, k: 2}, 22: {f: 0, k: 2}},
  hand: {0: {w: 0}, 1: {w: 1}, 2: {f: 0, k: 0}, 3: {f: 1, k: 0}, 14: {f: 0, k: 2}, 15: {f: 1, k: 2}}};
const MASKREG = {gcc: 'fp', hand: 'r8'};
// What each instruction does to the maths: which symbols it loads or unpacks, which term it adds.
const annotate = (L, rows) => {
  const cont = {};
  return rows.map(r => {
    const regs = r.t.match(/\b(r\d+|sp|ip|lr|sl|fp)\b/g) || [], op = r.t.split(' ')[0];
    if (LOADS[L][r.i]) { cont[regs[0]] = LOADS[L][r.i]; return {ld: LOADS[L][r.i]}; }
    if (op === 'and') { const src = regs.slice(1).find(x => x !== MASKREG[L]), w = cont[src]; const u = {row: w.w, k: /lsr/.test(r.t) ? 2 : 0}; cont[regs[0]] = u; return {unp: u}; }
    if (op.startsWith('sml')) { const w = cont[regs[1]], x = cont[regs[2]], hi = op === 'smlatt' ? 1 : 0; return {mac: {row: w.row, f: x.f, k: w.k + hi}}; }
    return {};
  });
};
const STACK = {gcc: [['sp, #4', 'pointer: weights, row 1'], ['sp, #8', 'pointer: weights, row 2'], ['sp, #12', 'a spare activation word'], ['sp, #16', 'loop end']], hand: []};
mount('regs', f => {
  f.append($(`<div>
   <div class="row" role="group" aria-label="Loop"><button type="button" data-l="gcc" aria-pressed="true">Compiler’s loop</button><button type="button" data-l="hand" aria-pressed="false">Hand-written loop</button></div>
   <div class="row" role="group" aria-label="Animation controls"><button type="button" id="g-play">▶ Play</button><button type="button" id="g-step">Next cycle ›</button><button type="button" id="g-reset">Restart</button><label class="note">speed <input type="range" id="g-sp" min="1" max="5" step="1" value="2" aria-label="Speed"></label></div>
   <div class="rg-now" id="g-now" aria-live="polite"></div>
   <div class="eqs" id="g-eq" aria-label="The four sums the loop computes, with made-up numbers"></div>
   <div class="rg-file" id="g-file"></div>
   <div class="rg-low"><div><div class="lab">Accumulators (MACs received, of 4 each)</div><div class="rg-acc" id="g-acc"></div></div><div><div class="lab">Stack (in memory)</div><div class="rg-stack" id="g-stack"></div></div></div>
   <div class="legend"><span><i class="k-acc"></i>accumulator</span><span><i class="k-ptr"></i>pointer</span><span><i class="k-data"></i>operands and scratch</span><span><i class="k-mask"></i>mask</span><span><i class="k-sys"></i>reserved</span></div>
   <p class="out" id="g-out"></p></div>`));
  const g = id => f.querySelector('#' + id);
  let L = 'gcc', T = [], k = 0, timer = 0, sim, ann;
  const accOf = (r, fr) => Object.keys(ROLES[L]).find(n => ROLES[L][n][1] === `total: row ${r + 1} × frame ${fr + 1}`);
  const eqs = (done, ev) => {
    const a = ev ? ann[ev.j] : {}, cur = a.mac, act = ev && !ev.stall;
    const symW = (r, q) => `<span class="sym${act && ((a.ld && a.ld.w === r) ) ? ' ld' : ''}${act && a.unp && a.unp.row === r && (q === a.unp.k || q === a.unp.k + 1) ? ' unp' : ''}"><var>w</var>${SUB(r + 1, q + 1)}</span>`;
    const symX = (q, fr) => `<span class="sym${act && a.ld && a.ld.f === fr && (q === a.ld.k || q === a.ld.k + 1) ? ' ld' : ''}"><var>x</var>${SUB(q + 1, fr + 1)}</span>`;
    let h = '';
    [[0, 0], [0, 1], [1, 0], [1, 1]].forEach(([r, fr]) => {
      let tot = 0, n = 0;
      const terms = [0, 1, 2, 3].map(q => {
        const isDone = done.has(`${r}${fr}${q}`), isNow = cur && cur.row === r && cur.f === fr && cur.k === q;
        if (isDone) { tot += NW[r][q] * NX[fr][q]; n++; }
        return `<span class="t${isDone ? ' done' : ''}${isNow && act ? ' now' : ''}${isNow && !act ? ' wait' : ''}"><span>${symW(r, q)}·${symX(q, fr)}</span><small>${par(NW[r][q])}×${par(NX[fr][q])}</small></span>`;
      }).join('<span class="op">+</span>');
      h += `<div class="eq"><span class="reg">${accOf(r, fr)}</span><span class="lhs"><var>y</var>${SUB(r + 1, fr + 1)} =</span>${terms}<span class="res">= ${n ? sgn(tot) : '0'}${n === 4 ? ' ✓' : ` <span class="note">(${n} of 4)</span>`}</span></div>`;
    });
    g('g-eq').innerHTML = h + '<p class="note" style="margin:.3rem 0 0">Made-up numbers. <var>w</var>: weights, <var>x</var>: activations, <var>y</var>: the output each accumulator builds. Grey underline: just loaded. Green: just unpacked by the mask. Yellow: the multiply-accumulate running now. Dashed red: waiting on a stall.</p>';
  };
  const build = () => {
    sim = simLoop(LOOPS[L]); ann = annotate(L, sim.rows); T = [];
    sim.rows.forEach((r, j) => { for (let q = 0; q < r.stall; q++) T.push({j, stall: true}); for (let q = 0; q < r.len; q++) T.push({j, stall: false, first: q === 0}); });
    k = 0;
  };
  const draw = () => {
    const rows = sim.rows, ev = T[Math.min(k, T.length) - 1], done = k >= T.length;
    const macs = {}, waits = T.slice(0, k).filter(e => e.stall).length;
    const fin = new Set();
    T.slice(0, k).forEach(e => { if (e.first && /^sml/.test(rows[e.j].t)) { const d = RN(rows[e.j].d[0]); macs[d] = (macs[d] || 0) + 1; const m = ann[e.j].mac; fin.add(`${m.row}${m.f}${m.k}`); } });
    const r = ev ? rows[ev.j] : null, reads = r ? r.s.map(RN) : [], writes = r && !ev.stall ? r.d.map(RN) : [], wait = ev && ev.stall ? RN(r.why) : null;
    g('g-now').innerHTML = !ev ? '<p class="note">Press play, or step one cycle at a time.</p>' :
      `<p class="mono"><b>cycle ${k}</b> · <code>${r.t}</code></p><p>${ev.stall ? `<span class="bad">Stall.</span> It needs <b>${wait}</b>, which the previous instruction has not finished producing.` : explain(r.t)}</p>`;
    eqs(fin, ev);
    const role = ROLES[L];
    g('g-file').innerHTML = REGS.map(n => `<div class="rg k-${role[n][0]}${reads.includes(n) ? ' rd' : ''}${writes.includes(n) ? ' wr' : ''}${wait === n ? ' wt' : ''}"><b>${n}</b><small>${role[n][1]}</small></div>`).join('');
    const accs = REGS.filter(n => role[n][0] === 'acc').sort((a, b) => role[a][1] < role[b][1] ? -1 : 1);
    g('g-acc').innerHTML = accs.map(n => `<div class="rg-a${writes.includes(n) ? ' wr' : ''}${wait === n ? ' wt' : ''}"><span>${role[n][1].replace('total: ', '')} <code>${n}</code></span><div class="meter"><div style="width:${(macs[n] || 0) * 25}%"></div><span>${macs[n] || 0} of 4</span></div></div>`).join('');
    const st = STACK[L];
    g('g-stack').innerHTML = st.length ? st.map(([a, d]) => `<div class="rg-s${r && r.t.includes('[' + a + ']') ? ' on' : ''}"><code>[${a}]</code> ${d}</div>`).join('') : '<p class="note">Empty: every value fits in a register.</p>';
    const tm = done ? sim.total : k, nm = Object.values(macs).reduce((a, b) => a + b, 0);
    g('g-out').innerHTML = `${tm} cycles so far · ${nm} of 16 multiply-accumulates · <span class="${waits ? 'bad' : 'ok'}">${waits} stall cycle${waits === 1 ? "" : "s"}</span>` + (done ? ` · <b>${(sim.total / 16).toFixed(2)} cycles per MAC</b>` : '');
    f.querySelectorAll('[data-l]').forEach(b => b.setAttribute('aria-pressed', b.dataset.l === L));
    g('g-step').disabled = done;
  };
  const stop = () => { clearInterval(timer); timer = 0; g('g-play').textContent = '▶ Play'; };
  const tick = () => { if (k < T.length) { k++; draw(); } if (k >= T.length) stop(); };
  const start = () => { stop(); if (k >= T.length) { k = 0; } g('g-play').textContent = '❚❚ Pause'; timer = setInterval(tick, [0, 900, 550, 330, 180, 90][+g('g-sp').value]); };
  g('g-play').onclick = () => timer ? stop() : start();
  g('g-step').onclick = () => { stop(); tick(); };
  g('g-reset').onclick = () => { stop(); k = 0; draw(); };
  g('g-sp').oninput = () => { if (timer) start(); };
  f.querySelectorAll('[data-l]').forEach(b => b.onclick = () => { stop(); L = b.dataset.l; build(); draw(); });
  build(); draw();
});
// ── 10. three ways to do 8 multiply-accumulates ──
mount('tracks', f => {
  const neon = [['ld', 'VLD1.8 d0 ← weights 1–8 (8 bytes)'], ['ld', 'VLD1.16 {d2,d3} ← activations 1–8'], ['un', 'VMOVL.S8 q0 ← widen the 8 weights to 16 bits'], ['m4', 'VMLAL.S16 acc += weights 1–4 × activations 1–4', 4], ['m4', 'VMLAL.S16 acc += weights 5–8 × activations 5–8', 4]];
  const fb = [];
  // byte-by-byte, scheduled so no load result is used by the next instruction
  fb.push(['ld', 'LDRSB r1 ← weight 1'], ['ld', 'LDRSH r2 ← activation 1']);
  for (let k = 1; k <= 8; k++) {
    if (k < 8) fb.push(['ld', `LDRSB r${k % 2 ? 3 : 1} ← weight ${k + 1}`]);
    fb.push(['m', `MLA acc += weight ${k} × activation ${k}`, 1], ['m2', '… MLA takes a 2nd cycle']);
    if (k < 8) fb.push(['ld', `LDRSH r${k % 2 ? 4 : 2} ← activation ${k + 1}`]);
  }
  const sm = [];
  for (const h of [0, 4]) {
    sm.push(['ld', `LDR r9 ← weights ${h + 1}–${h + 4} (one word)`], ['ld', `LDR r11 ← activations ${h + 1}–${h + 2}`], ['ld', `LDR r12 ← activations ${h + 3}–${h + 4}`],
      ['un', `AND lr ← r9 & mask → weights ${h + 1}, ${h + 2}`], ['m', `SMLABB accA += weight ${h + 1} × activation ${h + 1}`, 1], ['m', `SMLATT accB += weight ${h + 2} × activation ${h + 2}`, 1],
      ['un', `AND lr ← (r9 >> 8) & mask → weights ${h + 3}, ${h + 4}`], ['m', `SMLABB accA += weight ${h + 3} × activation ${h + 3}`, 1], ['m', `SMLATT accB += weight ${h + 4} × activation ${h + 4}`, 1]);
  }
  sm.push(['un', 'ADD acc ← accA + accB']);
  const T = [
    {h: 'NEON', s: 'a phone-class core; the Brain has no NEON', L: neon},
    {h: 'Byte by byte', s: 'the straightforward fallback on the ARM926', L: fb},
    {h: 'Packed + SMLAxy', s: 'what this engine does on the ARM926', L: sm}
  ];
  f.append($(`<div>
   <div class="row" role="group" aria-label="Animation controls"><button type="button" id="t-play">▶ Race</button><button type="button" id="t-step">Next cycle ›</button><button type="button" id="t-reset">Restart</button><span class="note" id="t-c"></span></div>
   <div class="tk">${T.map((t, j) => `<div class="tk-col"><h4>${t.h}</h4><p class="note">${t.s}</p><p class="tk-st" id="t-s${j}"></p><ol>${t.L.map(([k, x]) => `<li class="k-${k}">${x}</li>`).join('')}</ol></div>`).join('')}</div>
   <div class="legend"><span><i style="background:var(--muted)"></i>load</span><span><i style="background:var(--ok)"></i>unpack or combine</span><span><i style="background:var(--pos)"></i>multiply-accumulate</span><span><i style="background:color-mix(in srgb,var(--pos) 45%,var(--bg))"></i>2nd cycle of a multiply</span></div>
   <p class="note">Each numbered line is one clock cycle. The NEON column is idealised: on a real core some of these instructions take more than one cycle. The ARM926 columns use the timings from section 5; <code>MLA</code> (a 32-bit multiply-accumulate) takes 2 cycles there, <code>SMLAxy</code> one.</p></div>`));
  const g = id => f.querySelector('#' + id), cols = [...f.querySelectorAll('.tk-col ol')];
  let c = 0, timer = 0; const max = Math.max(...T.map(t => t.L.length));
  const draw = () => {
    g('t-c').textContent = `cycle ${c} of ${max}`;
    T.forEach((t, j) => {
      [...cols[j].children].forEach((li, n) => { li.classList.toggle('now', n === c - 1); li.classList.toggle('past', n < c - 1); });
      const macs = t.L.slice(0, c).reduce((a, x) => a + (x[2] || 0), 0), done = c >= t.L.length;
      g('t-s' + j).innerHTML = done ? `<b class="ok">done: ${t.L.length} cycles</b> · ${(t.L.length / 8).toFixed(2)} per MAC` : `${macs} of 8 MACs`;
    });
    g('t-step').disabled = c >= max;
    const now = f.querySelector('.tk li.now'); if (now && timer) now.scrollIntoView({block: 'nearest', inline: 'nearest'});
  };
  const stop = () => { clearInterval(timer); timer = 0; g('t-play').textContent = '▶ Race'; };
  g('t-play').onclick = () => { if (timer) return stop(); if (c >= max) c = 0; g('t-play').textContent = '❚❚ Pause'; timer = setInterval(() => { c++; draw(); if (c >= max) stop(); }, 380); };
  g('t-step').onclick = () => { stop(); if (c < max) { c++; draw(); } };
  g('t-reset').onclick = () => { stop(); c = 0; draw(); };
  draw();
});


// ── 11. the 2×2 block, values travelling to the outputs that use them ──
mount('block22', f => {
  const CW = 48, CH = 28, WX = k => 74 + k * 54, OX = c => 304 + c * 52, OY = r => 196 + r * 38, XY = k => 24 + k * 34;
  f.append($(`<div>
   <div class="row" role="group" aria-label="Order"><button type="button" data-m="2" aria-pressed="true">2×2 block</button><button type="button" data-m="1" aria-pressed="false">One output at a time</button></div>
   <div class="row" role="group" aria-label="Animation controls"><button type="button" id="b-play">▶ Play</button><button type="button" id="b-step">Next step ›</button><button type="button" id="b-reset">Restart</button></div>
   <svg class="b22" viewBox="0 0 520 300" role="img" aria-label="Weight rows and activation frames crossing in a 2 by 2 tile of outputs"><g id="b-g"></g><g id="b-dots"></g></svg>
   <div class="b22-count" id="b-c" aria-live="polite"></div>
   <p class="note" id="b-n"></p></div>`));
  const g = id => f.querySelector('#' + id);
  let mode = 2, i = 0, timer = 0, steps = [];
  const build = () => {
    steps = [];
    if (mode === 2) for (let k = 0; k < 4; k++) steps.push({loads: [['w', 0, k], ['w', 1, k], ['x', k, 0], ['x', k, 1]], macs: [[0, 0, k], [0, 1, k], [1, 0, k], [1, 1, k]]});
    else for (let r = 0; r < 2; r++) for (let c = 0; c < 2; c++) for (let k = 0; k < 4; k++) steps.push({loads: [['w', r, k], ['x', k, c]], macs: [[r, c, k]]});
  };
  const ctr = (t, a, b) => t === 'w' ? [WX(b) + CW / 2, OY(a) + CH / 2 + 2] : [OX(b) + CW / 2, XY(a) + CH / 2];
  const draw = (n, cur) => {
    const sum = [[0, 0], [0, 0]], cnt = [[0, 0], [0, 0]];
    let loads = 0, macs = 0;
    steps.slice(0, n).forEach(st => { loads += st.loads.length; st.macs.forEach(([r, c, k]) => { sum[r][c] += NW[r][k] * NX[c][k]; cnt[r][c]++; macs++; }); });
    const on = (t, a, b) => cur && cur.loads.some(l => l[0] === t && l[1] === a && l[2] === b);
    const hit = (r, c) => cur && cur.macs.some(m => m[0] === r && m[1] === c);
    let h = '';
    [0, 1].forEach(r => h += `<rect class="strip" x="${WX(0) - 5}" y="${OY(r) - 3}" width="${OX(1) + CW + 5 - WX(0) + 5}" height="${CH + 8}" rx="7" stroke="var(--accent)" stroke-dasharray="${mode === 1 && !hit(r, 0) && !hit(r, 1) ? '3 4' : '0'}" opacity=".8"/><text x="6" y="${OY(r) + CH / 2 + 6}" class="mt">row ${r + 1}</text>`);
    [0, 1].forEach(c => h += `<rect class="strip" x="${OX(c) - 3}" y="${XY(0) - 5}" width="${CW + 6}" height="${OY(1) + CH + 9 - XY(0) + 5}" rx="7" stroke="var(--pos)" stroke-dasharray="${mode === 1 && !hit(0, c) && !hit(1, c) ? '3 4' : '0'}" opacity=".8"/><text x="${OX(c) + CW / 2}" y="12" text-anchor="middle" class="mt">frame ${c + 1}</text>`);
    for (let k = 0; k < 4; k++) {
      h += `<text x="${OX(0) - 10}" y="${XY(k) + CH / 2 + 4}" text-anchor="end" class="mt">k=${k + 1}</text><text x="${WX(k) + CW / 2}" y="${OY(1) + CH + 26}" text-anchor="middle" class="mt">k=${k + 1}</text>`;
      [0, 1].forEach(r => h += `<rect class="cellw${on('w', r, k) ? ' on' : ''}" x="${WX(k)}" y="${OY(r) + 2}" width="${CW}" height="${CH}" rx="4"/><text class="num" x="${WX(k) + CW / 2}" y="${OY(r) + CH / 2 + 6}" text-anchor="middle">${sgn(NW[r][k])}</text>`);
      [0, 1].forEach(c => h += `<rect class="cella${on('x', k, c) ? ' on' : ''}" x="${OX(c)}" y="${XY(k)}" width="${CW}" height="${CH}" rx="4"/><text class="num" x="${OX(c) + CW / 2}" y="${XY(k) + CH / 2 + 4}" text-anchor="middle">${sgn(NX[c][k])}</text>`);
    }
    [0, 1].forEach(r => [0, 1].forEach(c => h += `<rect class="out${hit(r, c) ? ' hit' : ''}" x="${OX(c)}" y="${OY(r)}" width="${CW}" height="${CH + 4}" rx="4"/><text x="${OX(c) + CW / 2}" y="${OY(r) + 12}" text-anchor="middle" class="mt" style="font-size:9px">y${r + 1}${c + 1} · ${cnt[r][c]}/4</text><text class="num" x="${OX(c) + CW / 2}" y="${OY(r) + 27}" text-anchor="middle">${sgn(sum[r][c])}</text>`));
    h += `<text x="${OX(1) + CW + 14}" y="${OY(0) + 14}" class="mt" style="font-size:11px">outputs:</text><text x="${OX(1) + CW + 14}" y="${OY(0) + 30}" class="mt" style="font-size:11px">one per</text><text x="${OX(1) + CW + 14}" y="${OY(0) + 46}" class="mt" style="font-size:11px">accumulator</text>`;
    g('b-g').innerHTML = h;
    g('b-c').innerHTML = `<span>values loaded <b>${loads}</b></span><span>multiply-accumulates <b>${macs}</b> of 16</span><span>loads per MAC <b>${macs ? (loads / macs).toFixed(2) : '—'}</b></span>`;
    const m = cur ? steps.indexOf(cur) : -1;
    g('b-n').textContent = n >= steps.length ? (mode === 2 ? 'Done: every weight and every activation was loaded once and used twice. 16 loads for 16 multiply-accumulates.' : 'Done: the same 16 multiply-accumulates needed 32 loads, because each value was fetched again for every output that uses it.') :
      m < 0 ? 'Press play, or step through it.' : mode === 2 ? `Step ${m + 1} of 4: load position k=${m + 1} of both weight rows and both frames. Each value flies to the two outputs in its strip.` : `Step ${m + 1} of 16: output y${Math.floor(m / 8) + 1}${Math.floor(m / 4) % 2 + 1}, position k=${m % 4 + 1}. Two loads for one multiply-accumulate.`;
    g('b-step').disabled = n >= steps.length;
  };
  const fly = () => {
    if (i >= steps.length) return;
    const st = steps[i], dots = g('b-dots'); dots.innerHTML = '';
    draw(i, st);
    const mv = [];
    st.loads.forEach(([t, a, b]) => {
      const [sx, sy] = ctr(t, a, b), v = t === 'w' ? NW[a][b] : NX[b][a];
      st.macs.filter(([r, c]) => t === 'w' ? r === a : c === b).forEach(([r, c]) => {
        const d = document.createElementNS('http://www.w3.org/2000/svg', 'g');
        d.setAttribute('class', 'dot');
        d.innerHTML = `<circle cx="${sx}" cy="${sy}" r="11" fill="${t === 'w' ? 'var(--accent)' : 'var(--pos)'}" opacity=".9"/><text x="${sx}" y="${sy + 3.5}" text-anchor="middle" style="font:600 9px var(--mono);fill:#fff">${sgn(v)}</text>`;
        dots.appendChild(d);
        mv.push([d, OX(c) + CW / 2 + (t === 'w' ? -9 : 9) - sx, OY(r) + 20 - sy]);
      });
    });
    requestAnimationFrame(() => requestAnimationFrame(() => mv.forEach(([d, dx, dy]) => d.style.transform = `translate(${dx}px,${dy}px)`)));
    const me = ++i;
    setTimeout(() => { if (me !== i) return; draw(i, st); mv.forEach(([d]) => d.style.opacity = 0); }, 620);
  };
  const stop = () => { clearInterval(timer); timer = 0; g('b-play').textContent = '▶ Play'; };
  const reset = () => { stop(); i = 0; g('b-dots').innerHTML = ''; draw(0, null); };
  g('b-play').onclick = () => { if (timer) return stop(); if (i >= steps.length) reset(); g('b-play').textContent = '❚❚ Pause'; fly(); timer = setInterval(() => { if (i >= steps.length) return stop(); fly(); }, mode === 2 ? 1300 : 800); };
  g('b-step').onclick = () => { stop(); fly(); };
  g('b-reset').onclick = reset;
  f.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mode = +b.dataset.m; f.querySelectorAll('[data-m]').forEach(x => x.setAttribute('aria-pressed', x === b)); build(); reset(); });
  build(); reset();
});

// ── table columns coloured by magnitude ──
document.querySelectorAll('table.heat').forEach(t => {
  const rows = [...t.tBodies[0].rows], n = Math.max(...rows.map(r => r.cells.length));
  for (let c = 0; c < n; c++) {
    const cells = rows.map(r => r.cells[c]).filter(x => x && x.dataset.v), v = cells.map(x => Math.log(+x.dataset.v));
    if (cells.length < 2) continue;
    const lo = Math.min(...v), hi = Math.max(...v);
    cells.forEach((x, j) => x.style.setProperty('--h', hi > lo ? (.08 + .92 * (v[j] - lo) / (hi - lo)).toFixed(2) : 1));
  }
});

// ── contents that float on the left, with the current section marked ──
(() => {
  const nav = document.querySelector('nav.toc'); if (!nav) return;
  const box = document.createElement('aside');
  box.className = 'toc-float'; box.setAttribute('aria-label', 'Contents');
  box.innerHTML = '<h2>Contents</h2>' + nav.querySelector('ol').outerHTML;
  const btn = document.createElement('button');
  btn.className = 'toc-btn'; btn.type = 'button'; btn.textContent = '☰ Contents'; btn.setAttribute('aria-expanded', 'false');
  document.body.append(box, btn); document.body.classList.add('has-float');
  btn.onclick = () => { const o = box.classList.toggle('open'); btn.setAttribute('aria-expanded', o); };
  const links = [...box.querySelectorAll('a')], secs = links.map(a => document.querySelector(a.getAttribute('href')));
  links.forEach(a => a.addEventListener('click', () => { box.classList.remove('open'); btn.setAttribute('aria-expanded', 'false'); }));
  let raf = 0;
  const spy = () => { raf = 0; let cur = -1; secs.forEach((s, j) => { if (s && s.getBoundingClientRect().top < 140) cur = j; }); links.forEach((a, j) => a.classList.toggle('cur', j === cur)); };
  addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(spy); }, {passive: true});
  spy();
})();
})();
