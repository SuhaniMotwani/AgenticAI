// Microphone audio for the local server: the browser's rate down to 16 kHz mono, 16-bit, in
// chunks of about 100 ms. Pure code (no DOM, no audio API): used by the AudioWorklet
// (mic-worklet.js) and by the fallback path in live.js. Audio stays in memory; nothing is stored.
//
// D5b: the low-pass is a Kaiser-windowed sinc (beta 5, 10 zero crossings of the output rate on each
// side, cutoff at 8 kHz), close to the default design of scipy.signal.resample_poly used in training
// (not bit-identical). Against it, the earlier box filter changed the predicted state on 7.3% of 41
// validation clips; this filter on 2.4% (provisional, docs/DEMO.md).

export const OUT_RATE = 16000;
export const CHUNK_SAMPLES = 1600;  // 100 ms at 16 kHz
export const SINC_ZEROS = 10;
export const KAISER_BETA = 5;

function gcd(a, b) {
  while (b) [a, b] = [b, a % b];
  return a;
}

// modified Bessel function of the first kind, order 0 (power series)
export function besselI0(x) {
  let sum = 1;
  let term = 1;
  const q = (x * x) / 4;
  for (let k = 1; k < 60; k++) {
    term *= q / (k * k);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return sum;
}

// The filter taps of each output phase (normalised to unit DC gain). Output k sits at input
// position k * inRate / outRate = n0 + f; its taps cover inputs n0 - H + 1 .. n0 + H.
export function sincTable(inRate, outRate = OUT_RATE, zeros = SINC_ZEROS, beta = KAISER_BETA) {
  const g = gcd(inRate, outRate);
  const half = Math.ceil((zeros * inRate) / outRate);
  const fc = outRate / 2 / inRate;  // cutoff, cycles per input sample
  const i0b = besselI0(beta);
  const phases = [];
  for (let ph = 0; ph < outRate / g; ph++) {
    const f = (ph * g) / outRate;
    const taps = new Float64Array(2 * half);
    let s = 0;
    for (let j = 0; j < 2 * half; j++) {
      const d = f + half - 1 - j;
      const r = d / half;
      const w = Math.abs(r) >= 1 ? 0 : besselI0(beta * Math.sqrt(1 - r * r)) / i0b;
      const v = d === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * d) / (Math.PI * d);
      taps[j] = v * w;
      s += taps[j];
    }
    for (let j = 0; j < 2 * half; j++) taps[j] /= s;
    phases.push(taps);
  }
  return { g, half, phases };
}

// Streaming low-pass + resample. inRate must be a whole number of Hz, at least outRate. Each
// output waits for `half` input samples after its position (under 1 ms at 48 kHz).
export class Downsampler {
  constructor(rate, outRate = OUT_RATE) {
    const inRate = Math.round(rate);  // audio contexts report whole Hz; guard against a fraction
    if (!(Number.isFinite(inRate) && Number.isInteger(outRate) && outRate > 0 && inRate >= outRate)) {
      throw new Error("the input sample rate is below 16 kHz");
    }
    this.inRate = inRate;
    this.outRate = outRate;
    const t = sincTable(inRate, outRate);
    this.g = t.g;
    this.half = t.half;
    this.phases = t.phases;
    this.buf = new Float64Array(this.half - 1);  // zeros before the first sample
    this.base = -(this.half - 1);                // absolute input index of buf[0]
    this.n0 = 0;                                 // integer part of the next output's position
    this.rem = 0;                                // its fractional part, times outRate
  }

  // Float32Array (or array) in -> Float32Array of output samples (may be empty)
  push(input) {
    const grown = new Float64Array(this.buf.length + input.length);
    grown.set(this.buf);
    for (let i = 0; i < input.length; i++) grown[this.buf.length + i] = input[i];
    this.buf = grown;
    const last = this.base + this.buf.length - 1;
    const H = this.half;
    const out = [];
    while (this.n0 + H <= last) {
      const taps = this.phases[this.rem / this.g];
      const start = this.n0 - H + 1 - this.base;
      let acc = 0;
      for (let j = 0; j < 2 * H; j++) acc += this.buf[start + j] * taps[j];
      out.push(acc);
      this.rem += this.inRate;
      this.n0 += Math.floor(this.rem / this.outRate);
      this.rem %= this.outRate;
    }
    const drop = this.n0 - H + 1 - this.base;  // inputs no later output needs
    if (drop > 0) {
      this.buf = this.buf.slice(drop);
      this.base += drop;
    }
    return Float32Array.from(out);
  }
}

// float samples in [-1, 1] -> little-endian 16-bit integers (clipped)
export function toInt16(samples) {
  const out = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    out[i] = Math.round(v < 0 ? v * 32768 : v * 32767);
  }
  return out;
}

// root mean square of a block (0 for an empty block)
export function rms(samples) {
  if (!samples || !samples.length) return 0;
  let s = 0;
  for (let i = 0; i < samples.length; i++) s += samples[i] * samples[i];
  return Math.sqrt(s / samples.length);
}

// RMS as a 0..1 meter position: -60 dBFS (or quieter) is 0, 0 dBFS is 1
export function levelFraction(r) {
  if (!(r > 0)) return 0;
  const db = 20 * Math.log10(r);
  return Math.max(0, Math.min(1, (db + 60) / 60));
}

// Downsample, then cut into chunks of `per` samples: onChunk(Int16Array, rmsOfChunk)
export class Chunker {
  constructor(inRate, onChunk, per = CHUNK_SAMPLES, outRate = OUT_RATE) {
    this.ds = new Downsampler(inRate, outRate);
    this.per = per;
    this.buf = new Float32Array(per);
    this.fill = 0;
    this.onChunk = onChunk;
  }

  push(input) {
    const y = this.ds.push(input);
    for (let i = 0; i < y.length; i++) {
      this.buf[this.fill++] = y[i];
      if (this.fill === this.per) {
        this.onChunk(toInt16(this.buf), rms(this.buf));
        this.fill = 0;
      }
    }
  }
}
