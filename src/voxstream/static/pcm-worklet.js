const TARGET_SAMPLE_RATE = 16000;
const CHUNK_SAMPLES = 640;

class Pcm16CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.stopped = false;
    this.reset();
    this.port.onmessage = (event) => {
      if (event.data?.type === "reset") {
        this.reset();
      } else if (event.data?.type === "stop") {
        this.stopped = true;
      }
    };
  }

  reset() {
    this.stopped = false;
    this.ratio = sampleRate / TARGET_SAMPLE_RATE;
    this.carry = new Float32Array(0);
    this.position = 0;
    this.pcmBuffer = new ArrayBuffer(CHUNK_SAMPLES * 2);
    this.pcmView = new Int16Array(this.pcmBuffer);
    this.pcmFill = 0;
  }

  emit(sample) {
    const clamped = Math.max(-1, Math.min(1, sample));
    this.pcmView[this.pcmFill] = Math.round(
      clamped < 0 ? clamped * 32768 : clamped * 32767,
    );
    this.pcmFill += 1;

    if (this.pcmFill === CHUNK_SAMPLES) {
      const completed = this.pcmBuffer;
      this.pcmBuffer = new ArrayBuffer(CHUNK_SAMPLES * 2);
      this.pcmView = new Int16Array(this.pcmBuffer);
      this.pcmFill = 0;
      this.port.postMessage(completed, [completed]);
    }
  }

  process(inputs, outputs) {
    if (this.stopped) {
      return false;
    }

    const output = outputs[0];
    if (output) {
      for (const channel of output) {
        channel.fill(0);
      }
    }

    const input = inputs[0];
    if (!input || input.length === 0 || !input[0]?.length) {
      return true;
    }

    const frameCount = input[0].length;
    const mono = new Float32Array(frameCount);
    for (let channelIndex = 0; channelIndex < input.length; channelIndex += 1) {
      const channel = input[channelIndex];
      for (let frame = 0; frame < frameCount; frame += 1) {
        mono[frame] += channel[frame];
      }
    }
    if (input.length > 1) {
      for (let frame = 0; frame < frameCount; frame += 1) {
        mono[frame] /= input.length;
      }
    }

    let combined = mono;
    if (this.carry.length) {
      combined = new Float32Array(this.carry.length + mono.length);
      combined.set(this.carry);
      combined.set(mono, this.carry.length);
    }

    while (this.position < combined.length - 1) {
      const left = Math.floor(this.position);
      const fraction = this.position - left;
      const sample =
        combined[left] + (combined[left + 1] - combined[left]) * fraction;
      this.emit(sample);
      this.position += this.ratio;
    }

    const keepFrom = Math.min(
      combined.length - 1,
      Math.max(0, Math.floor(this.position)),
    );
    this.carry = combined.slice(keepFrom);
    this.position -= keepFrom;
    return true;
  }
}

registerProcessor("pcm16-capture", Pcm16CaptureProcessor);
