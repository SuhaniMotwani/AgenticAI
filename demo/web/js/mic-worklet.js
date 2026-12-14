// AudioWorklet processor: the microphone at the browser's rate -> 16 kHz mono 16-bit chunks of
// about 100 ms, posted to the page (which sends them to the local server). Nothing is stored.
// Loaded by live.js with audioWorklet.addModule; runs in the audio thread.

import { Chunker } from "./downsample.js";

class MicChunker extends AudioWorkletProcessor {
  constructor() {
    super();
    this.done = false;
    // sampleRate is the audio context's rate (a global of the worklet scope)
    this.chunker = new Chunker(sampleRate, (pcm, level) => {
      this.port.postMessage({ pcm: pcm.buffer, level }, [pcm.buffer]);
    });
    this.port.onmessage = (e) => { if (e.data === "stop") this.done = true; };
  }

  process(inputs) {
    if (this.done) return false;
    const ch = inputs[0] && inputs[0][0];
    if (ch) this.chunker.push(ch);
    return true;
  }
}

registerProcessor("vaani-mic-chunker", MicChunker);
