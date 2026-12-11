// Realtime Multimodal Voice Agent: browser client.
// Streams mic (16 kHz PCM16, 20 ms packets) and camera (JPEG at a server-
// adapted fps) over one WebSocket; plays streamed TTS audio; flushes playback
// instantly on barge-in; renders live latency metrics.
'use strict';

const $ = (id) => document.getElementById(id);
const AUDIO_IN = 0x01, VIDEO_IN = 0x02, AUDIO_OUT = 0x11;

const S = {
  ws: null, sid: sessionStorage.getItem('rtma_sid'), connected: false, running: false,
  ctx: null, capture: null, player: null, micStream: null, camStream: null, silentSrc: null,
  aseq: 0, vseq: 0, fps: 6, frameTimer: null, offset: 0, rtt: null, reconnectDelay: 500,
  turns: new Map(), ttfabHistory: [], bargeIns: [], lastKf: null, currentAgentTurn: null,
  playingTurn: null, mode: 'live', sim: null, bytesIn: 0, bytesOut: 0, audioChunks: 0,
  pingTimer: null, framesSent: 0,
};
const clientNow = () => performance.now();

// ------------------------------------------------------------------ helpers
function header(kind, seq, t) {
  const b = new ArrayBuffer(16), v = new DataView(b);
  v.setUint8(0, kind); v.setUint8(1, 0); v.setUint16(2, 0, true);
  v.setUint32(4, seq >>> 0, true); v.setFloat64(8, t, true);
  return new Uint8Array(b);
}
function sendBinary(kind, seq, payload) {
  if (!S.ws || S.ws.readyState !== 1) return;
  const h = header(kind, seq, clientNow());
  const out = new Uint8Array(16 + payload.byteLength);
  out.set(h, 0); out.set(new Uint8Array(payload), 16);
  S.ws.send(out.buffer); S.bytesOut += out.byteLength;
}
function sendJson(o) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(o)); }
function toast(msg) { const t = $('toast'); t.textContent = msg; t.hidden = false; clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), 4000); }
function cls(v) { return v == null ? '' : v < 500 ? 'good' : v < 800 ? 'warn' : 'bad'; }
function fmt(v, d = 0) { return v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d); }
function kv(el, rows) { el.innerHTML = rows.map(([k, v]) => `<div class="k">${k}</div><div class="v">${v}</div>`).join(''); }
function setState(s) { const el = $('agentState'); el.textContent = s; el.className = 'pill state-' + s; }

// --------------------------------------------------------------- websocket
function connect() {
  const url = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws';
  const ws = new WebSocket(url);
  ws.binaryType = 'arraybuffer';
  S.ws = ws;
  ws.onopen = () => {
    sendJson({ type: 'hello', session_id: S.sid, client: 'browser', overrides: { warmup: $('optWarm').checked, speculative: $('optSpec').checked } });
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') { S.bytesIn += ev.data.length; onJson(JSON.parse(ev.data)); }
    else { S.bytesIn += ev.data.byteLength; onAudio(ev.data); }
  };
  ws.onclose = () => {
    S.connected = false; $('conn').textContent = 'offline'; $('conn').className = 'pill off';
    clearInterval(S.pingTimer);
    if (S.running) {   // reconnect with exponential backoff; the server resumes the session
      $('conn').textContent = 'reconnecting…';
      setTimeout(connect, S.reconnectDelay);
      S.reconnectDelay = Math.min(S.reconnectDelay * 2, 8000);
    }
  };
  ws.onerror = () => {};
}

function onJson(m) {
  switch (m.type) {
    case 'ready':
      S.connected = true; S.reconnectDelay = 500; S.sid = m.session_id; sessionStorage.setItem('rtma_sid', m.session_id);
      $('conn').textContent = m.resumed ? 'resumed' : 'connected'; $('conn').className = 'pill on';
      if (!m.resumed) { $('chat').innerHTML = ''; }
      S.pingTimer = setInterval(() => sendJson({ type: 'ping', t: clientNow() }), 2000);
      sendJson({ type: 'ping', t: clientNow() });
      setState('listening');
      break;
    case 'pong': {
      const now = clientNow(), rtt = now - m.t;
      if (S.rtt == null || rtt <= S.rtt * 1.5) { S.rtt = S.rtt == null ? rtt : 0.8 * S.rtt + 0.2 * rtt; S.offset = m.t + rtt / 2 - m.t_server; }
      break;
    }
    case 'level':
      $('vadFill').style.width = Math.round(m.vad * 100) + '%';
      break;
    case 'vad':
      if (m.state === 'speech') { setState('speech'); $('partial').textContent = '…'; }
      else if (!S.playingTurn) setState('thinking');
      break;
    case 'user_partial': $('partial').textContent = m.text; break;
    case 'user_final':
      $('partial').textContent = '';
      if (!m.ignored && m.text) addMsg('user', m.turn, m.text);
      if (m.ignored) setState('listening');
      break;
    case 'agent_chunk': appendAgent(m.turn, m.text); break;
    case 'interrupt': {
      const t0 = clientNow();
      S.player && S.player.port.postMessage({ type: 'flush' });
      S.lastInterrupt = { turn: m.turn, t: t0 };
      markInterrupted(m.turn);
      break;
    }
    case 'turn_metrics': onTurnMetrics(m); break;
    case 'barge_in': S.bargeIns.push(m); renderBarge(); break;
    case 'keyframe': addKeyframe(m); break;
    case 'video_config': setFps(m.fps); break;
    case 'error': toast('server: ' + m.error); break;
  }
}

function onAudio(buf) {
  const v = new DataView(buf);
  if (v.getUint8(0) !== AUDIO_OUT) return;
  const first = v.getUint8(1) & 1, turn = v.getUint16(2, true), sr = v.getUint32(8, true), n = v.getUint32(12, true);
  const pcm = buf.slice(16, 16 + n * 2);
  if (first) { const t = S.turns.get(turn) || {}; t.firstAudioClient = clientNow(); S.turns.set(turn, t); }
  S.audioChunks++;
  S.player && S.player.port.postMessage({ type: 'push', turn, sr, pcm }, [pcm]);
}

// ------------------------------------------------------------------- audio
async function startAudio() {
  S.ctx = new AudioContext({ latencyHint: 'interactive' });
  await S.ctx.audioWorklet.addModule('/static/worklets/capture.js');
  await S.ctx.audioWorklet.addModule('/static/worklets/player.js');
  S.capture = new AudioWorkletNode(S.ctx, 'capture-processor', { numberOfInputs: 1, numberOfOutputs: 0 });
  S.capture.port.onmessage = (e) => sendBinary(AUDIO_IN, S.aseq++, e.data);
  S.player = new AudioWorkletNode(S.ctx, 'player-processor', { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] });
  S.player.connect(S.ctx.destination);
  S.player.port.onmessage = (e) => onPlayer(e.data);
  // A silent source keeps the capture worklet running even with no mic (simulation).
  const silent = S.ctx.createConstantSource(); silent.offset.value = 0; silent.connect(S.capture); silent.start();
  S.silentSrc = silent;
}

function onPlayer(m) {
  if (m.type === 'playing') { S.playingTurn = m.turn; setState('speaking'); sendJson({ type: 'playback', turn: m.turn, state: 'playing', played_ms: 0 }); }
  else if (m.type === 'progress') sendJson({ type: 'playback', turn: m.turn, state: 'playing', played_ms: m.played_ms });
  else if (m.type === 'ended') { S.playingTurn = null; setState('listening'); sendJson({ type: 'playback', turn: m.turn, state: 'ended', played_ms: m.played_ms }); }
  else if (m.type === 'stopped' || m.type === 'flushed') {
    S.playingTurn = null;
    const flushMs = S.lastInterrupt ? clientNow() - S.lastInterrupt.t : null;
    sendJson({ type: 'playback', turn: m.turn, state: 'stopped', played_ms: m.played_ms, flush_ms: flushMs });
    if (S.bargeIns.length) { S.bargeIns[S.bargeIns.length - 1].client_flush_ms = flushMs; renderBarge(); }
    const t = S.turns.get(m.turn); if (t) { t.playedMs = m.played_ms; renderHeard(m.turn); }
  }
}

// ------------------------------------------------------------------- video
async function startCamera() {
  S.camStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } }, audio: false });
  $('cam').srcObject = S.camStream;
}
const grab = document.createElement('canvas');
function setFps(fps) {
  S.fps = fps; $('fpsBadge').textContent = `${fps} fps → server`;
  clearInterval(S.frameTimer);
  S.frameTimer = setInterval(sendFrame, 1000 / fps);
}
function sendFrame() {
  if (!S.connected) return;
  const src = S.mode === 'sim' ? $('simCanvas') : $('cam');
  const w0 = src.videoWidth || src.width, h0 = src.videoHeight || src.height;
  if (!w0 || !h0) return;
  const scale = Math.min(1, 640 / Math.max(w0, h0));
  grab.width = Math.round(w0 * scale); grab.height = Math.round(h0 * scale);
  grab.getContext('2d').drawImage(src, 0, 0, grab.width, grab.height);
  grab.toBlob((b) => b && b.arrayBuffer().then((ab) => { sendBinary(VIDEO_IN, S.vseq++, ab); S.framesSent++; }), 'image/jpeg', 0.75);
}

// ---------------------------------------------------------------- chat UI
function addMsg(who, turn, text) {
  const el = document.createElement('div');
  el.className = 'msg ' + who; el.dataset.turn = turn;
  el.innerHTML = `<div class="text"></div><div class="meta"></div>`;
  el.querySelector('.text').textContent = text;
  $('chat').appendChild(el); $('chat').scrollTop = $('chat').scrollHeight;
  return el;
}
function agentEl(turn) {
  let el = document.querySelector(`.msg.agent[data-turn="${turn}"]`);
  if (!el) { el = addMsg('agent', turn, ''); el.dataset.chunks = '[]'; }
  return el;
}
function appendAgent(turn, text) {
  const el = agentEl(turn);
  const chunks = JSON.parse(el.dataset.chunks); chunks.push(text); el.dataset.chunks = JSON.stringify(chunks);
  el.querySelector('.text').textContent = chunks.join(' ');
  $('chat').scrollTop = $('chat').scrollHeight;
}
function markInterrupted(turn) {
  const el = document.querySelector(`.msg.agent[data-turn="${turn}"]`);
  if (el && !el.classList.contains('interrupted')) {
    el.classList.add('interrupted');
    el.querySelector('.meta').innerHTML = '<span class="tag">interrupted</span>';
  }
  setState('speech');
}
function renderHeard(turn) {
  const el = document.querySelector(`.msg.agent[data-turn="${turn}"]`);
  const t = S.turns.get(turn);
  if (!el || !t || !el.classList.contains('interrupted') || !t.audioMs) return;
  const words = JSON.parse(el.dataset.chunks).join(' ').split(/\s+/);
  const k = Math.max(0, Math.min(words.length, Math.round(words.length * (t.playedMs || 0) / t.audioMs)));
  el.querySelector('.text').innerHTML = escapeHtml(words.slice(0, k).join(' ')) + ' <span class="unheard">' + escapeHtml(words.slice(k).join(' ')) + '</span>';
}
function escapeHtml(s) { return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

// ------------------------------------------------------------- vision UI
function addKeyframe(m) {
  const strip = $('kfStrip');
  if (strip.querySelector('.empty')) strip.innerHTML = '';
  strip.querySelectorAll('.kf.new').forEach((e) => e.classList.remove('new'));
  const el = document.createElement('div');
  el.className = 'kf new';
  el.innerHTML = `<img src="data:image/jpeg;base64,${m.jpeg_b64}"/><div>#${m.id} ${m.reason.replace('_', ' ')} · Δ${fmt(m.change, 1)}</div>`;
  strip.prepend(el);
  while (strip.children.length > 12) strip.lastChild.remove();
  const st = m.stats;
  kv($('visStats'), [
    ['frames received', st.frames_in], ['keyframes kept', `${st.keyframes} (${fmt(100 * st.keep_ratio, 1)}%)`],
    ['dropped (quality / backlog)', `${st.frames_rejected_quality} / ${st.frames_dropped_backlog}`],
    ['transients ignored', st.transients_discarded], ['images → VLM', st.images_to_vlm],
    ['vision tokens → VLM', st.vision_tokens_to_vlm], ['filter cost / frame', fmt(st.avg_process_ms, 2) + ' ms'],
  ]);
}

// ------------------------------------------------------------ metrics UI
const WF = [
  ['pause_detected', 'pause (speculate)', 'var(--c-pause)'], ['endpoint_confirmed', 'end of turn', 'var(--c-ep)'],
  ['llm_request', 'VLM request', 'var(--c-llm)'], ['llm_first_token', 'VLM 1st token', 'var(--c-llm)'],
  ['first_chunk_text', '1st clause ready', 'var(--c-chunk)'], ['tts_first_done', '1st audio synth', 'var(--c-tts)'],
  ['first_audio_sent', '1st audio sent', 'var(--c-send)'],
];
function onTurnMetrics(m) {
  const t = S.turns.get(m.turn) || {}; t.audioMs = m.audio_ms; t.metrics = m; S.turns.set(m.turn, t);
  if (m.interrupted) { renderHeard(m.turn); return; }
  // client-side: first audio arrival vs. the user's stop time (server clock -> client clock)
  const userStopClient = m.t_user_stop != null ? m.t_user_stop + S.offset : null;
  const clientTtfab = t.firstAudioClient && userStopClient != null ? t.firstAudioClient - userStopClient : null;
  $('ttfabUser').textContent = fmt(m.ttfab_user_ms) + ' ms'; $('ttfabUser').className = 'value ' + cls(m.ttfab_user_ms);
  $('ttfabEp').textContent = fmt(m.ttfab_ms) + ' ms'; $('ttfabEp').className = 'value small ' + cls(m.ttfab_ms);
  const el = document.querySelector(`.msg.agent[data-turn="${m.turn}"] .meta`);
  if (el) el.textContent = `TTFAB ${fmt(m.ttfab_user_ms)} ms · ${m.speculative ? 'speculative · ' : ''}${m.warm_used ? 'KV warm · ' : ''}${m.images} img/${m.image_tokens} tok · cached ${m.cached_tokens}/${m.prompt_tokens}`;
  const tl = m.timeline, max = Math.max(600, ...Object.values(tl).filter((x) => x != null)) * 1.05;
  $('waterfall').innerHTML = WF.filter(([k]) => tl[k] != null).map(([k, name, color]) =>
    `<div class="wf-row"><div class="name">${name}</div><div class="track"><div class="wf-target" style="left:${(500 / max) * 100}%"></div>` +
    `<div class="mark" style="left:${Math.max(0, (tl[k] / max) * 100)}%;width:3px;background:${color}"></div></div><div class="t">${fmt(tl[k])}</div></div>`).join('') +
    `<div class="wf-row"><div class="name">client recv (est.)</div><div class="track"></div><div class="t">${fmt(clientTtfab)}</div></div>`;
  S.ttfabHistory.push({ user: m.ttfab_user_ms, ep: m.ttfab_ms });
  drawSpark(); renderStats();
}
function pct(a, q) { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); const k = (s.length - 1) * q; const i = Math.floor(k); return s[i] + (s[Math.min(i + 1, s.length - 1)] - s[i]) * (k - i); }
function renderStats() {
  const u = S.ttfabHistory.map((x) => x.user).filter((x) => x != null), e = S.ttfabHistory.map((x) => x.ep).filter((x) => x != null);
  kv($('stats'), [['turns', u.length], ['TTFAB p50 / p95 (user)', `${fmt(pct(u, 0.5))} / ${fmt(pct(u, 0.95))} ms`],
    ['TTFAB p50 / p95 (endpoint)', `${fmt(pct(e, 0.5))} / ${fmt(pct(e, 0.95))} ms`], ['under 500 ms', `${u.filter((x) => x < 500).length}/${u.length}`]]);
}
function drawSpark() {
  const c = $('spark'), g = c.getContext('2d'), W = c.width = c.clientWidth * devicePixelRatio, H = c.height = 96 * devicePixelRatio;
  g.clearRect(0, 0, W, H);
  const vals = S.ttfabHistory.slice(-40).map((x) => x.user), max = Math.max(800, ...vals.filter((v) => v != null));
  const y = (v) => H - (v / max) * (H - 8) - 4;
  g.strokeStyle = '#f8514988'; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(0, y(500)); g.lineTo(W, y(500)); g.stroke(); g.setLineDash([]);
  const bw = W / Math.max(vals.length, 10);
  vals.forEach((v, i) => { if (v == null) return; g.fillStyle = v < 500 ? '#3fb950' : v < 800 ? '#d29922' : '#f85149'; g.fillRect(i * bw + 2, y(v), bw - 4, H - y(v)); });
}
function renderBarge() {
  const b = S.bargeIns[S.bargeIns.length - 1];
  if (!b) return;
  const all = S.bargeIns.map((x) => x.cancel_ms);
  kv($('bargeStats'), [['count', S.bargeIns.length], ['speech onset → detected', fmt(b.detect_latency_ms) + ' ms'],
    ['detected → interrupt sent', fmt(b.interrupt_sent_ms, 2) + ' ms'], ['detected → generation cancelled', fmt(b.cancel_ms, 1) + ' ms'],
    ['client playback flush', b.client_flush_ms == null ? '—' : fmt(b.client_flush_ms, 1) + ' ms'],
    ['onset → stopped (total)', fmt(b.detect_latency_ms + b.cancel_ms + (b.client_flush_ms || 0)) + ' ms'],
    ['cancel p95 (all)', fmt(pct(all, 0.95), 1) + ' ms'], ['heard before stop', `“${b.heard_text || ''}”`]]);
}
setInterval(() => {
  if (!S.running) return;
  kv($('linkStats'), [['session', S.sid || '—'], ['RTT (clock sync)', fmt(S.rtt, 1) + ' ms'], ['sent', (S.bytesOut / 1e6).toFixed(2) + ' MB'],
    ['received', (S.bytesIn / 1e6).toFixed(2) + ' MB'], ['video frames sent', S.framesSent], ['audio chunks received', S.audioChunks]]);
}, 1000);

// -------------------------------------------------------------- simulation
// Plays a scripted scenario (bench/synth.py) through the *same* pipeline:
// scene images are drawn to a canvas that stands in for the webcam (with
// sensor noise and hand jitter) and pre-recorded questions are fed into the
// capture worklet instead of the microphone (and played aloud for the video).
async function runSimulation() {
  const sc = await (await fetch('/api/sim/scenario.json')).json();
  const imgs = {};
  await Promise.all(sc.steps.flatMap((s) => [s.scene, s.scene_during].filter(Boolean)).map((p) => new Promise((ok) => {
    const im = new Image(); im.onload = () => { imgs[p] = im; ok(); }; im.src = '/api/sim/' + p;
  })));
  const canvas = $('simCanvas'), g = canvas.getContext('2d', { willReadFrequently: true });
  let scene = null, t = 0;
  const draw = () => {
    if (!S.running) return;
    t++;
    if (scene) {
      const jx = Math.sin(t / 7) * 3, jy = Math.cos(t / 11) * 2;
      g.drawImage(scene, jx - 4, jy - 4, canvas.width + 8, canvas.height + 8);
      const n = g.getImageData(0, 0, canvas.width, canvas.height), d = n.data;
      for (let i = 0; i < d.length; i += 16) { const r = (Math.random() - 0.5) * 18; d[i] += r; d[i + 1] += r; d[i + 2] += r; }
      g.putImageData(n, 0, 0);
    }
    requestAnimationFrame(draw);
  };
  requestAnimationFrame(draw);
  const voice = S.ctx.createGain(); voice.gain.value = 1; voice.connect(S.capture);
  const monitor = S.ctx.createGain(); monitor.gain.value = 0.8; monitor.connect(S.ctx.destination);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const play = async (path) => {
    const ab = await (await fetch('/api/sim/' + path)).arrayBuffer();
    const buf = await S.ctx.decodeAudioData(ab);
    const src = S.ctx.createBufferSource(); src.buffer = buf; src.connect(voice); src.connect(monitor);
    return new Promise((ok) => { src.onended = ok; src.start(); });
  };
  const waitIdle = async (timeout = 15000) => {
    const t0 = Date.now();
    await sleep(600);
    while (Date.now() - t0 < timeout && (S.playingTurn != null || $('agentState').textContent === 'thinking')) await sleep(100);
  };
  for (const step of sc.steps) {
    if (!S.running) break;
    if (step.scene) scene = imgs[step.scene];
    await sleep(step.lead_ms ?? 1500);
    const speaking = play(step.audio);
    if (step.scene_during) { setTimeout(() => { scene = imgs[step.scene_during]; }, step.scene_during_at_ms); }
    await speaking;
    if (step.barge_in_audio) {
      // wait until the agent is talking, then interrupt it
      const t0 = Date.now();
      while (S.playingTurn == null && Date.now() - t0 < 8000) await sleep(50);
      await sleep(step.barge_in_after_ms ?? 1200);
      await play(step.barge_in_audio);
    }
    await waitIdle();
    await sleep(step.after_ms ?? 800);
  }
}

// ------------------------------------------------------------------ start
$('startBtn').onclick = async () => {
  if (S.running) { stop(); return; }
  S.mode = $('mode').value;
  try {
    await startAudio();
    if (S.mode === 'live') {
      S.micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
      S.ctx.createMediaStreamSource(S.micStream).connect(S.capture);
      await startCamera();
      $('cam').hidden = false; $('simCanvas').hidden = true; $('simBadge').hidden = true;
    } else {
      $('cam').hidden = true; $('simCanvas').hidden = false; $('simBadge').hidden = false;
    }
  } catch (e) { toast('Could not start media: ' + e.message); return; }
  S.running = true;
  $('startBtn').textContent = 'Stop'; $('startBtn').classList.add('stop');
  connect();
  setFps(S.fps);
  if (S.mode === 'sim') {
    const waitReady = async () => { while (!S.connected) await new Promise((r) => setTimeout(r, 100)); };
    await waitReady();
    runSimulation().catch((e) => toast('simulation: ' + e.message));
  }
};
function stop() {
  S.running = false;
  clearInterval(S.frameTimer); clearInterval(S.pingTimer);
  S.ws && S.ws.close();
  S.micStream && S.micStream.getTracks().forEach((t) => t.stop());
  S.camStream && S.camStream.getTracks().forEach((t) => t.stop());
  S.ctx && S.ctx.close();
  $('startBtn').textContent = 'Start'; $('startBtn').classList.remove('stop');
  setState('idle');
}
['optWarm', 'optSpec'].forEach((id) => $(id).addEventListener('change', () => {
  if (S.ws && S.running) { toast('Reconnecting with new settings…'); S.ws.close(); }
}));
