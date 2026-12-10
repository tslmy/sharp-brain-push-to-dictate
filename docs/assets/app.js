(() => {
'use strict';
const $ = (h) => { const t = document.createElement('template'); t.innerHTML = h.trim(); return t.content.firstElementChild; };
const mount = (name, fn) => document.querySelectorAll('[data-w="' + name + '"]').forEach(fn);
const hex = (n, w) => n.toString(16).toUpperCase().padStart(w, '0');

// ── 1. pipeline ──
const STAGES = [
 {n:'Microphone', s:'44.1 kHz stereo', t:'While you hold HOME, <code>arecord</code> records sound: 44,100 measurements a second, on two channels. The microphone only feeds one of them, so <code>moonstt</code> keeps the louder channel and slims it down to the 16,000 measurements a second the model expects. Microphone volume (<code>-g</code>, 0–7) starts at the maximum.'},
 {n:'Trim &amp; squeeze', s:'silence handling', t:'Silence at the start and end is cut off. Inside the clip, quiet gaps longer than 0.5 s are shortened to 0.24 s. Less audio means less work, and it is why a spoken full stop can come out as a comma. Taps shorter than 0.4 s are ignored, and recording stops at 25 s.'},
 {n:'First layers', s:'3 convolutions', t:'Three layers slide small patterns along the raw sound and turn it into slices (frames), each described by 288 numbers. The first pattern is 127 samples wide. Its tanh step is a lookup table, and the third layer rounds its jumpy input in two passes (section 8). Timers: <code>conv1 matmul</code>, <code>conv1 tanh</code>, <code>groupnorm</code>, <code>conv2</code>, <code>conv3</code>.'},
 {n:'Encoder', s:'6 layers, listens', t:'Six layers that listen to the whole clip at once and write a summary of it. In each, every slice looks at every other slice (attention), then each slice is reworked on its own (a block of multiplications 1,152 numbers wide). This is where most of the time goes, and where the hand-written loop from section 6 does its work. Timers: <code>enc linear</code>, <code>enc attention</code>, <code>enc elementwise</code>.'},
 {n:'Decoder', s:'6 layers, writes', t:'Six layers that write the text one word-piece at a time (up to 194). Each new piece looks back at the pieces already written, and at the encoder’s summary. Parts of that summary are prepared once (<code>cross K/V</code>) and reused for every piece. Timers: <code>dec linear</code>, <code>dec attention</code>, <code>dec elementwise</code>.'},
 {n:'Plain-text words', s:'choosing the next piece', t:'The model knows 32,000 word-pieces. The program only scores the pieces made of plain English characters, plus “end of sentence”. That makes the last step (<code>head</code>) smaller, and it is also why the output is English text only.'},
 {n:'Typed text', s:'pretend keyboard', t:'The background program takes the text, adds a space, and types it as key presses. If nothing was heard, the pill says “Nothing heard” for about a second.'}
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
    g('q-cells').innerHTML = '<div class="cells">' + w.map((x, i) => `<div class="cell ${i === 3 ? 'big' : ''}">weight ${i + 1}<br>${x.toFixed(2)}<small>→ ${q[i]}</small><small>off by ${(err[i] / s * 100).toFixed(0)}% of a mark</small></div>`).join('') + '</div>';
    g('q-out').innerHTML = `one mark on the ruler (the scale) = biggest weight / ${L} = ${s.toFixed(5)}<br>average rounding error, compared with an average weight: <span class="${rel > .1 ? 'bad' : 'ok'}">${(rel * 100).toFixed(1)}%</span>` + (bits === 8 ? '' : '<br><span class="note">(not what ships: the real format uses all 8 bits)</span>');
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
    g('r-out').innerHTML = `current version: about <b>${r1.toFixed(1)}×</b> the clip → you wait about <b>${w1.toFixed(0)} s</b> after you let go (was ${w0.toFixed(0)} s)` + (L > 8 ? ' <span class="note">(beyond 8 s both lines are extrapolated)</span>' : '');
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
    setLog('about 3.5× the clip (estimated) → a ' + held.toFixed(1) + ' s clip needs ~' + (held * 3.5).toFixed(0) + ' s' + (ff > 1 ? ' (shown ×5 faster)' : '') + '.');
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
 {k:'Multiplications', c:'var(--pos)', b:6644, n:4871, t:'Weights × activations in every layer: the busy loop. Step 1 rewrote it.'},
 {k:'Attention', c:'color-mix(in srgb,var(--pos) 55%,var(--bg))', b:780, n:420, t:'Each slice of audio scoring every other slice, then mixing them by score. Step 1’s trick helped here too.'},
 {k:'Software decimal maths', c:'var(--neg)', b:1602, n:477, t:'Small programs that stand in for the missing FPU: rescaling totals, layer norm, tanh, group norm, reading the recording, start-up tables. Step 2.'},
 {k:'Everything else', c:'var(--muted)', b:850, n:426, t:'Rounding activations, copying, bookkeeping, the decoder’s word-by-word loop, start-up.'},
 {k:'Memory stalls', c:'var(--hl)', b:1410, n:1461, t:'Trips to main memory × 70 ticks each. About the same as before: the loop reads the same weights, just faster.'}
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
    g('c-bar').innerHTML = CATS.map((c, i) => `<button type="button" role="listitem" class="seg${i === pick ? ' on' : ''}" data-i="${i}" style="flex:${c[e]};background:${c.c}" aria-label="${c.k}: ${(c[e] / 1000).toFixed(2)} billion ticks"><span>${c[e] / T > .09 ? Math.round(c[e] / T * 100) + '%' : ''}</span></button>`).join('');
    g('c-ghost').style.display = e === 'n' ? '' : 'none';
    g('c-leg').innerHTML = CATS.map(c => `<span><i style="background:${c.c}"></i>${c.k}</span>`).join('');
    const s = T / 454 * 1000;
    g('c-out').innerHTML = `total ≈ <b>${(T / 1000).toFixed(2)}</b> billion ticks → <b>${(s / 1000).toFixed(1)} s</b> at 454 MHz for 4.8 s of speech (${(s / 1000 / 4.8).toFixed(1)}× the clip)` + (e === 'n' ? ` · <span class="ok">${(TB / T).toFixed(2)}× faster</span>` : '');
    const c = CATS[pick];
    g('c-det').innerHTML = `<h4>${c.k}</h4><p>${c.t}</p><p class="mono">original ${(c.b / 1000).toFixed(2)} G → current ${(c.n / 1000).toFixed(2)} G ticks (${c.n < c.b ? '−' + Math.round((1 - c.n / c.b) * 100) + '%' : '+' + Math.round((c.n / c.b - 1) * 100) + '%'})</p>`;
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
  if (t.startsWith('cmp +')) return 'Check whether this was the last pass, and jump back to the top if not.';
  if (op === 'ldr' && /\[sp/.test(t)) return `Fetch a value the compiler parked on the stack back into ${R[0]}.`;
  if (op === 'ldr' && /\[r\d+, #\d+\]!/.test(t)) return `Move the pointer in ${R[1]} to the next word, and fetch that word into ${R[0]}.`;
  if (op === 'ldr') return `Fetch the word that ${R[1]} points at into ${R[0]}` + (/\], #/.test(t) ? `, and move ${R[1]} along to the next one.` : '.');
  if (op === 'str') return `Park ${R[0]} on the stack in memory: there are not enough registers to keep it.`;
  if (op === 'and') return /lsr/.test(t) ? `Shift the weight word in ${R[R.length - 1]} one byte to the right, then mask it: the 3rd and 4th weights land in the two halves of ${R[0]}.` : `Mask the weight word: keep bytes 0 and 2, so the 1st and 2nd weights land in the two halves of ${R[0]}.`;
  if (op === 'smlabb') return `Multiply the bottom half of ${R[1]} by the bottom half of ${R[2]}, and add it to the total in ${R[0]}.`;
  if (op === 'smlatt') return `Multiply the top half of ${R[1]} by the top half of ${R[2]}, and add it to the total in ${R[0]}.`;
  if (op === 'add') return `Count one more pass in ${R[0]}.`;
  if (op === 'cmp') return 'Compare: has the loop reached the end?';
  if (op === 'bgt') return 'Jump back to the top of the loop (2 extra ticks).';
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
    g('p-out').innerHTML = `${rows.length} rows · <b>${total}</b> ticks for ${macs} multiplications = <b>${(total / macs).toFixed(2)}</b> ticks each · <span class="${stalls ? 'bad' : 'ok'}">${stalls} ticks spent waiting</span> · ${ns} trips to the stack`;
    const LW = 210, CW = 9, RH = 13, W = LW + 50 * CW + 10, H = rows.length * RH + 22;
    const svg = g('p-svg'); svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.style.minWidth = W * .85 + 'px';
    svg.setAttribute('aria-label', `${L === 'gcc' ? 'Compiled' : 'Hand-written'} loop: ${total} ticks, ${stalls} spent waiting`);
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
    g('p-det').innerHTML = !r ? '<p>Blue: multiply-and-add. Dark grey: fetch from or park in memory. Light grey: other. Hover or tap a row.</p>' :
      `<h4>${r.t}</h4><p>${explain(r.t)}</p><p>` + (r.stall ? `<span class="bad">Waits <b>${r.stall}</b> tick${r.stall > 1 ? 's' : ''}</span> for <code>${r.why}</code>, which the instruction just before it (<code>${rows[r.src].t}</code>) is still producing: a fetched value or a multiply's answer is not ready for the very next instruction.` : 'No waiting: everything it reads is ready.') +
      (r.t.startsWith('cmp +') ? ' Checking and jumping back costs 4 ticks per pass, and each pass runs this block twice: 2 per block.' : '') +
      (/\[sp/.test(r.t) ? ' This trip to the stack exists only because the compiler ran out of registers.' : '') + '</p>';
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
    g('s-out').innerHTML = `one mark on the ruler = 2<sup>${Math.log2(st)}</sup> = ${st < .01 ? st.toExponential(1) : st.toFixed(st < .1 ? 4 : 2)}${mode === 2 ? `, second-pass mark = 2<sup>${Math.log2(st) - 11}</sup>` : ''}<br>` +
      `accuracy (SNR), all numbers: <b>${fmt(snr(all))} dB</b> · accuracy, just the small ones: <b class="${snr(small) < 25 ? 'bad' : 'ok'}">${fmt(snr(small))} dB</b><br>` +
      `small values that round to 0 or ±1 mark on the first ruler: <b class="${coarse > .5 && mode === 1 ? "bad" : ""}">${(coarse * 100).toFixed(0)}%</b>` + (mode === 2 ? ' <span class="note">(the second pass rescues them)</span>' : '');
  };
  g('s-m').addEventListener('input', draw);
  f.querySelectorAll('[data-q]').forEach(b => b.onclick = () => { mode = +b.dataset.q; draw(); });
  draw();
});
// ── 8. masks, animated ──
mount('masks', f => {
  const W = [-17, 42, 5, -90], A = [3, -2, 4, 1], P = W.map(w => w + 128);
  const COL = ['var(--pos)', 'var(--neg)', 'var(--hl)', 'var(--ok)'];
  // memory byte order, low to high: 1st, 3rd, 2nd, 4th weight
  const MEM = [0, 2, 1, 3];
  const S = [
    {t: 'Memory holds four weights, each with 128 added, packed into one 32-bit word in the order 1st, 3rd, 2nd, 4th.'},
    {t: 'One fetch (<code>LDR</code>) copies the whole word into a register. Four weights for the price of one trip to memory.', reg: 'raw'},
    {t: 'AND it with the mask <code>0x00ff00ff</code>. Where the mask has <code>ff</code> the byte stays; where it has <code>00</code> the byte is blanked. So the 3rd and 4th weights disappear, leaving gaps between the other two.', reg: 'raw', mask: 1},
    {t: 'What is left reads as two 16-bit halves: the bottom half holds the 1st weight, the top half the 2nd. Exactly what the multiplier wants.', reg: 'lo', lanes: 1},
    {t: '<code>SMLABB</code>: multiply the two bottom halves, weight × activation, and add the answer to the running total.', reg: 'lo', lanes: 1, act: 0, mac: [0]},
    {t: '<code>SMLATT</code>: the same with the two top halves.', reg: 'lo', lanes: 1, act: 0, mac: [0, 1]},
    {t: 'Now shift the original word right by one byte, and mask again. The 3rd and 4th weights drop into the two halves.', reg: 'hi', lanes: 1, mac: [0, 1], shift: 1},
    {t: '<code>SMLABB</code> and <code>SMLATT</code> again, with the next two activations. Four weights used, one fetch.', reg: 'hi', lanes: 1, act: 1, mac: [0, 1, 2, 3]},
    {t: 'Last, take back the extra 128s once: subtract 128 × (sum of the activations). The total is now the true answer.', mac: [0, 1, 2, 3], fix: 1}
  ];
  f.append($(`<div class="mk">
   <div class="row" role="group" aria-label="Animation controls"><button type="button" id="m-play">▶ Play</button><button type="button" id="m-prev" aria-label="Previous step">‹ Back</button><button type="button" id="m-next" aria-label="Next step">Next ›</button><span class="note" id="m-n"></span></div>
   <div class="mk-row"><span class="lab">Memory</span><div class="bytes" id="m-mem"></div></div>
   <div class="mk-row"><span class="lab">Mask</span><div class="bytes" id="m-mask"></div></div>
   <div class="mk-row"><span class="lab">Weight register</span><div class="bytes" id="m-reg"></div></div>
   <div class="mk-row"><span class="lab">Activations</span><div class="bytes" id="m-act"></div></div>
   <div class="mk-row"><span class="lab">Running total</span><div class="mk-tot" id="m-tot"></div></div>
   <div class="detail" aria-live="polite"><p id="m-t"></p></div></div>`));
  const g = id => f.querySelector('#' + id);
  let i = 0, timer = 0;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const byte = (w, cls, txt) => `<div class="byte ${cls || ''}" style="--c:${w === null ? 'transparent' : COL[w]}"><b>${txt !== undefined ? txt : w === null ? '00' : 'weight ' + (w + 1)}</b><small>${w === null ? 'blank' : P[w] + ' = 0x' + hex(P[w], 2)}</small></div>`;
  const draw = () => {
    const st = S[i];
    g('m-n').textContent = `step ${i + 1} of ${S.length}`;
    // displayed high byte first, like a written number
    g('m-mem').innerHTML = [3, 2, 1, 0].map(b => byte(MEM[b], st.reg ? 'dim' : 'pop')).join('');
    g('m-mask').innerHTML = st.mask || st.shift ? ['00', 'ff', '00', 'ff'].map(x => `<div class="byte maskb ${x === 'ff' ? 'keep' : ''} pop"><b>${x}</b><small>${x === 'ff' ? 'keep' : 'blank'}</small></div>`).join('') : '';
    let reg = '';
    if (st.reg === 'raw') reg = [3, 2, 1, 0].map(b => byte(MEM[b], st.mask && (b === 1 || b === 3) ? 'gone' : 'pop')).join('');
    if (st.reg === 'lo') reg = `<div class="lane pop">${byte(null)}${byte(1)}<span>top half</span></div><div class="lane pop">${byte(null)}${byte(0)}<span>bottom half</span></div>`;
    if (st.reg === 'hi') reg = `<div class="lane pop">${byte(null)}${byte(3)}<span>top half</span></div><div class="lane pop">${byte(null)}${byte(2)}<span>bottom half</span></div>`;
    g('m-reg').innerHTML = reg;
    g('m-act').innerHTML = st.act === undefined ? '' : (() => { const k = st.act * 2; return `<div class="lane pop"><div class="byte actb"><b>${A[k + 1]}</b><small>activation ${k + 2}</small></div><span>top half</span></div><div class="lane pop"><div class="byte actb"><b>${A[k]}</b><small>activation ${k + 1}</small></div><span>bottom half</span></div>`; })();
    const m = st.mac || [], tot = m.reduce((a, k) => a + P[k] * A[k], 0);
    let h = m.map((k, j) => `<span class="term ${j === m.length - 1 && !st.fix && !st.shift ? 'pop' : ''}" style="--c:${COL[k]}">${P[k]}×${A[k]}</span>`).join(' + ') || '0';
    h += ` = <b>${tot}</b>`;
    if (st.fix) { const sa = A.reduce((a, b) => a + b, 0), tr = W.reduce((a, w, k) => a + w * A[k], 0); h += `<br><span class="pop">${tot} − 128 × ${sa} = <b>${tot - 128 * sa}</b> · check: ${W.map((w, k) => `(${w})×${A[k]}`).join(' + ')} = <b class="ok">${tr}</b></span>`; }
    g('m-tot').innerHTML = h;
    g('m-t').innerHTML = st.t;
    g('m-prev').disabled = i === 0; g('m-next').disabled = i === S.length - 1;
  };
  const stop = () => { clearInterval(timer); timer = 0; g('m-play').textContent = '▶ Play'; };
  g('m-play').onclick = () => { if (timer) return stop(); if (i === S.length - 1) i = 0; draw(); g('m-play').textContent = '❚❚ Pause'; timer = setInterval(() => { if (i < S.length - 1) { i++; draw(); } else stop(); }, reduce ? 3200 : 2400); };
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
const STACK = {gcc: [['sp, #4', 'pointer: weights, row 1'], ['sp, #8', 'pointer: weights, row 2'], ['sp, #12', 'a spare activation word'], ['sp, #16', 'loop end']], hand: []};
mount('regs', f => {
  f.append($(`<div>
   <div class="row" role="group" aria-label="Loop"><button type="button" data-l="gcc" aria-pressed="true">Compiler’s loop</button><button type="button" data-l="hand" aria-pressed="false">Hand-written loop</button></div>
   <div class="row" role="group" aria-label="Animation controls"><button type="button" id="g-play">▶ Play</button><button type="button" id="g-step">Next tick ›</button><button type="button" id="g-reset">Restart</button><label class="note">speed <input type="range" id="g-sp" min="1" max="5" step="1" value="2" aria-label="Speed"></label></div>
   <div class="rg-now" id="g-now" aria-live="polite"></div>
   <div class="rg-file" id="g-file"></div>
   <div class="rg-low"><div><div class="lab">Accumulators (multiplications landed, of 4 each)</div><div class="rg-acc" id="g-acc"></div></div><div><div class="lab">Stack (in memory)</div><div class="rg-stack" id="g-stack"></div></div></div>
   <div class="legend"><span><i class="k-acc"></i>accumulator</span><span><i class="k-ptr"></i>pointer</span><span><i class="k-data"></i>numbers being worked on</span><span><i class="k-mask"></i>mask</span><span><i class="k-sys"></i>chip's own</span></div>
   <p class="out" id="g-out"></p></div>`));
  const g = id => f.querySelector('#' + id);
  let L = 'gcc', T = [], k = 0, timer = 0, sim;
  const build = () => {
    sim = simLoop(LOOPS[L]); T = [];
    sim.rows.forEach((r, j) => { for (let q = 0; q < r.stall; q++) T.push({j, stall: true}); for (let q = 0; q < r.len; q++) T.push({j, stall: false, first: q === 0}); });
    k = 0;
  };
  const draw = () => {
    const rows = sim.rows, ev = T[Math.min(k, T.length) - 1], done = k >= T.length;
    const macs = {}, waits = T.slice(0, k).filter(e => e.stall).length;
    T.slice(0, k).forEach(e => { if (e.first && /^sml/.test(rows[e.j].t)) { const d = RN(rows[e.j].d[0]); macs[d] = (macs[d] || 0) + 1; } });
    const r = ev ? rows[ev.j] : null, reads = r ? r.s.map(RN) : [], writes = r && !ev.stall ? r.d.map(RN) : [], wait = ev && ev.stall ? RN(r.why) : null;
    g('g-now').innerHTML = !ev ? '<p class="note">Press play, or step one tick at a time.</p>' :
      `<p class="mono"><b>tick ${k}</b> · <code>${r.t}</code></p><p>${ev.stall ? `<span class="bad">Waiting.</span> It needs <b>${wait}</b>, but the instruction before it has not finished making it.` : explain(r.t)}</p>`;
    const role = ROLES[L];
    g('g-file').innerHTML = REGS.map(n => `<div class="rg k-${role[n][0]}${reads.includes(n) ? ' rd' : ''}${writes.includes(n) ? ' wr' : ''}${wait === n ? ' wt' : ''}"><b>${n}</b><small>${role[n][1]}</small></div>`).join('');
    const accs = REGS.filter(n => role[n][0] === 'acc').sort((a, b) => role[a][1] < role[b][1] ? -1 : 1);
    g('g-acc').innerHTML = accs.map(n => `<div class="rg-a${writes.includes(n) ? ' wr' : ''}${wait === n ? ' wt' : ''}"><span>${role[n][1].replace('total: ', '')} <code>${n}</code></span><div class="meter"><div style="width:${(macs[n] || 0) * 25}%"></div><span>${macs[n] || 0} of 4</span></div></div>`).join('');
    const st = STACK[L];
    g('g-stack').innerHTML = st.length ? st.map(([a, d]) => `<div class="rg-s${r && r.t.includes('[' + a + ']') ? ' on' : ''}"><code>[${a}]</code> ${d}</div>`).join('') : '<p class="note">Empty: every value fits in a register.</p>';
    const tm = done ? sim.total : k, nm = Object.values(macs).reduce((a, b) => a + b, 0);
    g('g-out').innerHTML = `${tm} ticks so far · ${nm} of 16 multiplications · <span class="${waits ? 'bad' : 'ok'}">${waits} tick${waits === 1 ? "" : "s"} waiting</span>` + (done ? ` · <b>${(sim.total / 16).toFixed(2)} ticks per multiplication</b>` : '');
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
})();
