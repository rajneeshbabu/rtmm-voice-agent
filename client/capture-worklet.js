// Mic capture: resamples the AudioContext rate (usually 48 kHz) to 16 kHz with a
// windowed-average low-pass, emits 20 ms Int16 chunks plus their RMS (used for
// optimistic local ducking during barge-in).
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.acc = 0; this.sum = 0; this.n = 0;
    this.buf = new Int16Array(320); this.len = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.sum += ch[i]; this.n++; this.acc += 1;
      if (this.acc >= this.ratio) {
        this.acc -= this.ratio;
        const v = Math.max(-1, Math.min(1, this.sum / this.n));
        this.sum = 0; this.n = 0;
        this.buf[this.len++] = v * 32767;
        if (this.len === 320) {
          let e = 0; for (let k = 0; k < 320; k++) e += (this.buf[k] / 32768) ** 2;
          this.port.postMessage({ pcm: this.buf.buffer, rms: Math.sqrt(e / 320) }, [this.buf.buffer]);
          this.buf = new Int16Array(320); this.len = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('capture', Capture);
