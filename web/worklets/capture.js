// Microphone capture: context rate (44.1/48 kHz) -> 16 kHz mono PCM16, 20 ms packets.
// Runs on the audio rendering thread, so capture never stalls on the UI thread.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;           // fractional read position into the low-passed input
    this.prev = 0;          // last low-passed sample of the previous block
    this.lp = 0;            // one-pole low-pass state (anti-aliasing, ~7 kHz)
    const fc = 7000;
    this.alpha = 1 - Math.exp(-2 * Math.PI * fc / sampleRate);
    this.out = new Int16Array(320);
    this.n = 0;
    this.port.onmessage = (e) => { if (e.data === 'reset') { this.n = 0; } };
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    const len = ch ? ch.length : 128;   // no input connected -> feed silence
    const x = new Float32Array(len + 1);
    x[0] = this.prev;
    for (let i = 0; i < len; i++) {
      const v = ch ? ch[i] : 0;
      this.lp += this.alpha * (v - this.lp);
      x[i + 1] = this.lp;
    }
    this.prev = x[len];
    // x[0] is input position -1 relative to this block; interpolate.
    while (this.pos < len) {
      const p = this.pos + 1;
      const i = Math.floor(p), f = p - i;
      const v = x[i] * (1 - f) + (i + 1 <= len ? x[i + 1] : x[i]) * f;
      this.out[this.n++] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
      if (this.n === this.out.length) {
        this.port.postMessage(this.out.buffer, [this.out.buffer]);
        this.out = new Int16Array(320);
        this.n = 0;
      }
      this.pos += this.ratio;
    }
    this.pos -= len;
    return true;
  }
}
registerProcessor('capture-processor', CaptureProcessor);
