// Jitter-tolerant playout buffer. Receives Float32 at `srcRate`, linearly resamples
// to the context rate. `flush` empties the buffer within one render quantum
// (~2.7 ms @48 kHz), which is what makes barge-in stop audio instantly.
class Playback extends AudioWorkletProcessor {
  constructor(opts) {
    super();
    this.src = opts.processorOptions.srcRate || 16000;
    this.step = this.src / sampleRate;
    this.q = []; this.cur = null; this.pos = 0; this.gain = 1; this.target = 1;
    this.playing = false;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'push') this.q.push(new Float32Array(m.pcm));
      else if (m.type === 'flush') { this.q = []; this.cur = null; this.pos = 0; }
      else if (m.type === 'gain') this.target = m.value;
    };
  }
  process(_, outputs) {
    const out = outputs[0][0];
    let wrote = false;
    for (let i = 0; i < out.length; i++) {
      if (!this.cur || this.pos >= this.cur.length - 1) {
        if (this.cur) this.pos -= this.cur.length - 1;
        this.cur = this.q.shift() || null;
        if (!this.cur) { this.pos = 0; out.fill(0, i); break; }
      }
      const k = Math.floor(this.pos), f = this.pos - k;
      this.gain += (this.target - this.gain) * 0.01;
      out[i] = (this.cur[k] * (1 - f) + this.cur[k + 1] * f) * this.gain;
      this.pos += this.step; wrote = true;
    }
    if (wrote && !this.playing) { this.playing = true; this.port.postMessage({ type: 'started', t: currentTime }); }
    if (!wrote && this.playing) { this.playing = false; this.port.postMessage({ type: 'drained', t: currentTime }); }
    return true;
  }
}
registerProcessor('playback', Playback);
