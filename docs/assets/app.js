(() => {
'use strict';
const $ = (h) => { const t = document.createElement('template'); t.innerHTML = h.trim(); return t.content.firstElementChild; };
const mount = (name, fn) => document.querySelectorAll('[data-w="' + name + '"]').forEach(fn);
const hex = (n, w) => n.toString(16).toUpperCase().padStart(w, '0');

// ── 1. pipeline ──
const STAGES = [
 {n:'Microphone', s:'44.1 kHz stereo', t:'Hold HOME and <code>arecord</code> captures <code>hw:0,1</code> as 16-bit stereo at 44.1 kHz. The codec puts the mono mic in one slot, so <code>moonstt</code> picks the louder channel and resamples to 16 kHz. Mic gain (<code>-g</code>, 0–7) defaults to the maximum.'},
 {n:'Trim &amp; squeeze', s:'silence handling', t:'Leading and trailing silence is cut. Inside the clip, quiet runs longer than 0.5 s are shortened to 0.24 s. Less audio means less work, and it is why a spoken full stop can come out as a comma. Taps under 0.4 s are dropped; recordings stop at 25 s.'},
 {n:'Conv front end', s:'3 convolutions', t:'Moonshine skips the spectrogram: three convolutions turn raw samples into frames of width 288. The first one has a 127-sample kernel. Its tanh is a table lookup and its group norm a per-channel integer multiply-add; the third convolution runs twice, on a coarse and a fine copy of its spiky input (section 8). Counters: <code>conv1 matmul</code>, <code>conv1 tanh</code>, <code>groupnorm</code>, <code>conv2</code>, <code>conv3</code>.'},
 {n:'Encoder', s:'6 layers', t:'Six Transformer layers: self-attention (8 heads of 36), then an MLP of width 1152. Attention scores and <code>P×V</code> are integer; GELU and exp are table lookups, and layer norm writes its quantised output directly. The matrix multiplies use the hand-scheduled kernel from section 6. Counters: <code>enc linear</code>, <code>enc attention</code>, <code>enc elementwise</code>. Runs once per clip.'},
 {n:'Decoder', s:'6 layers, KV cache', t:'Six layers generating one token at a time (up to 194). Each layer attends over its own past (cached keys and values) and over the encoder output, whose cross-attention K/V are computed once (<code>cross K/V</code>) and reused for every token. Counters: <code>dec linear</code>, <code>dec attention</code>, <code>dec elementwise</code>.'},
 {n:'ASCII vocab', s:'LM head', t:'The model knows 32,000 tokens. The engine only scores tokens that are pure ASCII, plus end-of-sentence. That shrinks the final matrix multiply (<code>head</code>), and it is also why the output is English text only.'},
 {n:'Typed text', s:'uinput or TIOCSTI', t:'The daemon reads the transcript, adds a trailing space, and injects it as key presses. If nothing was recognised, the HUD says “Nothing heard” for about a second.'}
];
mount('pipe', f => {
  const row = $('<div class="pipe" role="group" aria-label="Pipeline stages"></div>');
  const det = $('<div class="detail" aria-live="polite"></div>');
  const sel = i => { [...row.children].forEach((b, j) => b.setAttribute('aria-pressed', j === i)); det.innerHTML = '<h4>' + (i + 1) + '. ' + STAGES[i].n + '</h4><p>' + STAGES[i].t + '</p>'; };
  STAGES.forEach((s, i) => { const b = $('<button type="button">' + s.n + '<small>' + s.s + '</small></button>'); b.onclick = () => sel(i); b.onmouseenter = () => sel(i); row.append(b); });
  f.append(row, det); sel(0);
});

// ── 2. quantisation ──
mount('quant', f => {
  const W = [0.12, -0.31, 0.05, 0.44, -0.09, 0.27, -0.18, 0.36];
  f.append($(`<div>
   <div class="row"><span class="lab">Outlier (weight 4)</span><input type="range" id="q-o" min="0.44" max="4" step="0.01" value="0.44" aria-label="Outlier size"><output id="q-ov"></output></div>
   <div class="row"><span class="lab">Bits (what-if)</span><input type="range" id="q-b" min="3" max="8" step="1" value="8" aria-label="Bits"><output id="q-bv"></output></div>
   <div id="q-cells"></div><p class="out" id="q-out"></p><div style="overflow-x:auto" id="q-bits"></div></div>`));
  const g = id => f.querySelector('#' + id);
  const run = () => {
    const o = +g('q-o').value, bits = +g('q-b').value, L = Math.pow(2, bits - 1) - 1;
    const w = W.slice(); w[3] = o;
    const am = Math.max(...w.map(Math.abs)), s = am / L;
    const q = w.map(x => Math.round(x / s)), back = q.map(x => x * s);
    const err = w.map((x, i) => Math.abs(x - back[i]));
    const rel = err.reduce((a, b) => a + b, 0) / w.length / (w.reduce((a, b) => a + Math.abs(b), 0) / w.length);
    g('q-ov').textContent = o.toFixed(2); g('q-bv').textContent = bits + ' bit' + (bits > 7 ? ' (real)' : '');
    g('q-cells').innerHTML = '<div class="cells">' + w.map((x, i) => `<div class="cell ${i === 3 ? 'big' : ''}">w${i}<br>${x.toFixed(2)}<small>→ ${q[i]}</small><small>err ${(err[i] / s * 100).toFixed(0)}% step</small></div>`).join('') + '</div>';
    g('q-out').innerHTML = `scale s = max|w| / ${L} = ${s.toFixed(5)}<br>mean error vs. mean |weight|: <span class="${rel > .1 ? 'bad' : 'ok'}">${(rel * 100).toFixed(1)}%</span>` + (bits === 8 ? '' : '<br><span class="note">(not what ships: the real format uses all 8 bits)</span>');
    // packing of weights 0..3 at 8 bits
    const L8 = 127, s8 = am / L8, p = w.slice(0, 4).map(x => Math.round(x / s8) + 128);
    const bytes = [p[0], p[2], p[1], p[3]];
    const word = (bytes[0] | bytes[1] << 8 | bytes[2] << 16 | bytes[3] << 24) >>> 0;
    const m = (word & 0x00ff00ff) >>> 0, m2 = ((word >>> 8) & 0x00ff00ff) >>> 0;
    const bitrow = (v, mask) => '<div class="bits">' + [...Array(32)].map((_, i) => { const b = 31 - i; return (i && i % 8 === 0 ? '<span class="sep"></span>' : '') + `<span class="${(v >>> b & 1) ? 'one' : ''} ${(mask >>> b & 1) ? 'mask' : ''}">${v >>> b & 1}</span>`; }).join('') + '</div>';
    g('q-bits').innerHTML = `<p class="out" style="margin-bottom:.2rem">Weights 0–3 at 8 bits, +128: <b>${p.join(', ')}</b> → word bytes [k, k+2, k+1, k+3] = <b>0x${hex(word, 8)}</b></p>` + bitrow(word, 0x00ff00ff) +
      `<p class="out" style="margin:.4rem 0 .2rem"><code>x &amp; 0x00ff00ff</code> = 0x${hex(m, 8)} → lanes (w0+128 = ${m & 0xffff}, w1+128 = ${m >>> 16}) for SMLABB / SMLATT</p>` +
      `<p class="out" style="margin:.2rem 0"><code>(x &gt;&gt; 8) &amp; 0x00ff00ff</code> = 0x${hex(m2, 8)} → lanes (w2+128 = ${m2 & 0xffff}, w3+128 = ${m2 >>> 16})</p>`;
  };
  f.querySelectorAll('input').forEach(i => i.addEventListener('input', run)); run();
});

// ── 3. RTF ──
const PTS = [[2, 4.8], [5, 5.15], [8, 5.5]];            // README, device, original engine
const EST = [[1.1, 3.3], [2.9, 3.6], [4.8, 3.5], [6.6, 3.8]]; // PC estimate, current engine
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
    g('r-out').innerHTML = `current engine: RTF ≈ <b>${r1.toFixed(1)}</b> → you wait about <b>${w1.toFixed(0)} s</b> after you let go (was ${w0.toFixed(0)} s)` + (L > 8 ? ' <span class="note">(beyond 8 s both lines are extrapolated)</span>' : '');
    g('r-m0').style.width = Math.min(100, w0 / 140 * 100) + '%'; g('r-t0').textContent = w0.toFixed(0) + ' s, measured';
    g('r-m1').style.width = Math.min(100, w1 / 140 * 100) + '%'; g('r-t1').textContent = w1.toFixed(0) + ' s, estimated';
    const X = x => 30 + x / 25 * 360, Y = y => 125 - y / 140 * 110;
    const path = P => { let p = ''; for (let s = 0.5; s <= 25; s += 0.5) p += (p ? 'L' : 'M') + X(s).toFixed(1) + ' ' + Y(s * interp(P, s)).toFixed(1); return p; };
    g('r-svg').innerHTML = `<line x1="30" y1="125" x2="390" y2="125" stroke="var(--rule)"/><line x1="30" y1="15" x2="30" y2="125" stroke="var(--rule)"/>` +
      [0, 5, 10, 15, 20, 25].map(s => `<text x="${X(s)}" y="138" text-anchor="middle">${s}s</text>`).join('') + [0, 70, 140].map(y => `<text x="26" y="${Y(y) + 4}" text-anchor="end">${y}</text>`).join('') +
      `<path d="${path(PTS)}" fill="none" stroke="var(--pos)" stroke-width="1.5" stroke-dasharray="4 3"/><path d="${path(EST)}" fill="none" stroke="var(--neg)" stroke-width="2"/>` +
      `<line x1="${X(L)}" y1="${Y(w0)}" x2="${X(L)}" y2="${Y(w1)}" stroke="var(--hl)" stroke-width="2"/><circle cx="${X(L)}" cy="${Y(w1)}" r="5" fill="var(--hl)" stroke="var(--text)"/>` +
      PTS.map(([a, b]) => `<circle cx="${X(a)}" cy="${Y(a * b)}" r="3" fill="var(--pos)"/>`).join('') + EST.map(([a, b]) => `<circle cx="${X(a)}" cy="${Y(a * b)}" r="3" fill="var(--neg)"/>`).join('') +
      `<text x="44" y="22" style="fill:var(--pos);font-size:8.5px">● original, measured on the device</text><text x="44" y="33" style="fill:var(--neg);font-size:8.5px">● current, estimated on a PC</text>`;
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
    state = 'xcr'; const ff = g('h-f').checked ? 5 : 1, need = Math.min(held, 25) * 3.5 / ff, ts = performance.now();
    setLog('RTF ≈ 3.5 (estimated) → a ' + held.toFixed(1) + ' s clip needs ~' + (held * 3.5).toFixed(0) + ' s' + (ff > 1 ? ' (shown ×5 faster)' : '') + '.');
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
 {k:'Software float', c:'var(--neg)', b:1602, n:477, t:'Library calls standing in for the missing FPU: output scaling, layer norm, tanh, group norm, WAV reading, start-up tables. Step 2.'},
 {k:'Everything else', c:'var(--muted)', b:850, n:426, t:'Quantising activations, copying, softmax bookkeeping, the decoder loop, start-up.'},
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
    out.push({t, i, start, stall, why, src: why ? from[why] : null, len: 1 + extra});
    d.forEach(r => { ready[r] = start + lat; from[r] = i; });
    if (/\]!|\], #/.test(t)) { const b = t.match(/\[(\w+)/)[1]; ready[b] = start + 1; from[b] = i; }
    cyc = start + 1 + extra;
  });
  return {rows: out, total: cyc};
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
      `<h4>${r.t}</h4><p>` + (r.stall ? `Waits <b>${r.stall}</b> cycle${r.stall > 1 ? 's' : ''} for <code>${r.why}</code>, produced by row ${r.src + 1} (<code>${rows[r.src].t}</code>) one instruction earlier: a load or multiply result is not ready for the very next instruction.` : 'No stall: everything it reads is ready.') +
      (r.len > 1 ? ` ${r.t.startsWith('cmp +') ? 'The compare and the taken branch back cost 4 cycles per pass of the loop, and each pass does two blocks: 2 per block.' : 'A taken branch costs 2 extra cycles.'}` : '') +
      (/\[sp/.test(r.t) ? ' This touches the stack: the compiler ran out of registers and keeps a pointer in memory.' : '') + '</p>';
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
   <svg class="chart" viewBox="0 0 560 140" role="img" aria-label="First 48 values and their quantised versions"><g id="s-svg"></g></svg>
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
      `SNR, all values: <b>${fmt(snr(all))} dB</b> · SNR, the non-spike values: <b class="${snr(small) < 25 ? 'bad' : 'ok'}">${fmt(snr(small))} dB</b><br>` +
      `non-spike values within one coarse step of zero: <b class="${coarse > .5 && mode === 1 ? "bad" : ""}">${(coarse * 100).toFixed(0)}%</b>` + (mode === 2 ? ' <span class="note">(the residual pass recovers them)</span>' : '');
  };
  g('s-m').addEventListener('input', draw);
  f.querySelectorAll('[data-q]').forEach(b => b.onclick = () => { mode = +b.dataset.q; draw(); });
  draw();
});
})();
