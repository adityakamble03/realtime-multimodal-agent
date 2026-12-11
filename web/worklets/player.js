// Streaming playback with instant flush (barge-in).
// Accepts PCM16 chunks at any sample rate, resamples to the context rate and
// plays from a ring buffer. Reports progress so the server knows exactly how
// much of each reply the user actually heard.
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.cap = sampleRate * 120;          // 2 minutes of audio
    this.buf = new Float32Array(this.cap);
    this.r = 0; this.w = 0; this.size = 0;
    this.turn = -1;
    this.played = 0;                       // samples (context rate) played for this.turn
    this.playing = false;
    this.lastReport = 0;
    this.gain = 1.0;
    this.port.onmessage = (e) => this.onMsg(e.data);
  }
  onMsg(m) {
    if (m.type === 'push') {
      if (m.turn !== this.turn) { this.turn = m.turn; this.played = 0; }
      const src = new Int16Array(m.pcm);
      const ratio = m.sr / sampleRate;
      const outLen = Math.floor(src.length / ratio);
      for (let j = 0; j < outLen && this.size < this.cap; j++) {
        const p = j * ratio, i = Math.floor(p), f = p - i;
        const a = src[i] / 32768, b = (i + 1 < src.length ? src[i + 1] : src[i]) / 32768;
        this.buf[this.w] = a + (b - a) * f;
        this.w = (this.w + 1) % this.cap; this.size++;
      }
    } else if (m.type === 'flush') {
      const playedMs = this.played * 1000 / sampleRate;
      this.r = this.w = this.size = 0;
      if (this.playing) {
        this.playing = false;
        this.port.postMessage({ type: 'stopped', turn: this.turn, played_ms: playedMs, t: currentTime });
      } else {
        this.port.postMessage({ type: 'flushed', turn: this.turn, played_ms: playedMs, t: currentTime });
      }
    } else if (m.type === 'gain') {
      this.gain = m.value;
    }
  }
  process(_inputs, outputs) {
    const out = outputs[0][0];
    let k = 0;
    for (; k < out.length && this.size > 0; k++) {
      out[k] = this.buf[this.r] * this.gain;
      this.r = (this.r + 1) % this.cap; this.size--;
    }
    for (let i = k; i < out.length; i++) out[i] = 0;
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(out);
    if (k > 0) {
      if (!this.playing) { this.playing = true; this.port.postMessage({ type: 'playing', turn: this.turn, t: currentTime }); }
      this.played += k;
    }
    if (this.playing && this.size === 0) {
      this.playing = false;
      this.port.postMessage({ type: 'ended', turn: this.turn, played_ms: this.played * 1000 / sampleRate });
    }
    if (this.playing && currentTime - this.lastReport > 0.1) {
      this.lastReport = currentTime;
      this.port.postMessage({ type: 'progress', turn: this.turn, played_ms: this.played * 1000 / sampleRate });
    }
    return true;
  }
}
registerProcessor('player-processor', PlayerProcessor);
