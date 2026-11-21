(() => {
'use strict';
const $ = (h) => { const t = document.createElement('template'); t.innerHTML = h.trim(); return t.content.firstElementChild; };
const mount = (name, fn) => document.querySelectorAll('[data-w="' + name + '"]').forEach(fn);
const hex = (n, w) => n.toString(16).toUpperCase().padStart(w, '0');

// ── 1. pipeline ──
const STAGES = [
 {n:'Microphone', s:'44.1 kHz stereo', t:'Hold HOME and <code>arecord</code> captures <code>hw:0,1</code> as 16-bit stereo at 44.1 kHz. The codec puts the mono mic in one slot, so <code>moonstt</code> picks the louder channel and resamples to 16 kHz. Mic gain (<code>-g</code>, 0–7) defaults to the maximum.'},
 {n:'Trim &amp; squeeze', s:'silence handling', t:'Leading and trailing silence is cut. Inside the clip, quiet runs longer than 0.5 s are shortened to 0.24 s. Less audio means less work, and it is why a spoken full stop can come out as a comma. Taps under 0.4 s are dropped; recordings stop at 25 s.'},
 {n:'Conv front end', s:'3 convolutions', t:'Moonshine skips the spectrogram: three convolutions turn raw samples into frames of width 288. The first one has a 127-sample kernel. Counters: <code>conv1 matmul</code>, <code>conv1 tanh</code>, <code>groupnorm</code>, <code>conv2</code>, <code>conv3</code>.'},
 {n:'Encoder', s:'6 layers', t:'Six Transformer layers: self-attention (8 heads of 36), then an MLP of width 1152. Attention scores and <code>P×V</code> are integer; GELU and exp are table lookups. Counters: <code>enc linear</code>, <code>enc attention</code>, <code>enc elementwise</code>. Runs once per clip.'},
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
const PTS = [[2, 4.8], [5, 5.15], [8, 5.5]];
const rtfAt = s => s <= 2 ? 4.8 : s >= 8 ? 5.5 : (() => { for (let i = 1; i < 3; i++) if (s <= PTS[i][0]) { const [a, b] = PTS[i - 1], [c, d] = PTS[i]; return b + (d - b) * (s - a) / (c - a); } })();
mount('rtf', f => {
  f.append($(`<div>
   <div class="row"><span class="lab">You speak for</span><input type="range" id="r-l" min="0.5" max="25" step="0.5" value="5" aria-label="Utterance length in seconds"><output id="r-lv"></output></div>
   <p class="out" id="r-out"></p>
   <div class="row"><span class="lab">Wait</span><div class="meter"><div id="r-m1"></div><span id="r-t1"></span></div></div>
   <div class="row"><span class="lab">Kernel, in cache</span><div class="meter"><div id="r-k1" style="width:100%;background:var(--ok)"></div><span>~230 MMAC/s</span></div></div>
   <div class="row"><span class="lab">Kernel, real data</span><div class="meter"><div id="r-k2" style="width:61%"></div><span>~140 MMAC/s</span></div></div>
   <svg class="chart" viewBox="0 0 400 140" role="img" aria-label="Wait time against utterance length"><g id="r-svg"></g></svg>
   <p class="note" id="r-note"></p></div>`));
  const g = id => f.querySelector('#' + id);
  const draw = () => {
    const L = +g('r-l').value, r = rtfAt(L), w = L * r;
    g('r-lv').textContent = L.toFixed(1) + ' s';
    g('r-out').innerHTML = `RTF ≈ <b>${r.toFixed(1)}</b> → you wait about <b class="${w > 60 ? 'bad' : ''}">${w.toFixed(0)} s</b> after you let go` + (L > 8 ? ' <span class="note">(RTF beyond 8 s is extrapolated: not measured)</span>' : '');
    g('r-m1').style.width = Math.min(100, w / 140 * 100) + '%'; g('r-t1').textContent = w.toFixed(0) + ' s of 140 s max';
    const X = x => 30 + x / 25 * 360, Y = y => 125 - y / 140 * 110;
    let p = ''; for (let s = 0.5; s <= 25; s += 0.5) p += (p ? 'L' : 'M') + X(s).toFixed(1) + ' ' + Y(s * rtfAt(s)).toFixed(1);
    g('r-svg').innerHTML = `<line class="axis" x1="30" y1="125" x2="390" y2="125" stroke="var(--rule)"/><line x1="30" y1="15" x2="30" y2="125" stroke="var(--rule)"/>` +
      [0, 5, 10, 15, 20, 25].map(s => `<text x="${X(s)}" y="138" text-anchor="middle">${s}s</text>`).join('') + [0, 70, 140].map(y => `<text x="26" y="${Y(y) + 4}" text-anchor="end">${y}</text>`).join('') +
      `<path d="${p}" fill="none" stroke="var(--accent)" stroke-width="2"/><circle cx="${X(L)}" cy="${Y(w)}" r="5" fill="var(--hl)" stroke="var(--text)"/>` +
      PTS.map(([a, b]) => `<circle cx="${X(a)}" cy="${Y(a * b)}" r="2.5" fill="var(--pos)"/>`).join('');
    g('r-note').textContent = 'Blue dots are the README measurements; the line interpolates between them. Recordings stop at 25 s, and squeezed pauses make the effective clip shorter than the time you held the key.';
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
    state = 'xcr'; const ff = g('h-f').checked ? 5 : 1, need = Math.min(held, 25) * 5.1 / ff, ts = performance.now();
    setLog('RTF ≈ 5 → a ' + held.toFixed(1) + ' s clip needs ~' + (held * 5.1).toFixed(0) + ' s' + (ff > 1 ? ' (shown ×5 faster)' : '') + '.');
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
})();
