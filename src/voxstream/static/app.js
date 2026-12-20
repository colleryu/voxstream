const elements = {
  composer: document.querySelector("#composer"),
  input: document.querySelector("#message-input"),
  sendButton: document.querySelector("#send-button"),
  stopButton: document.querySelector("#stop-button"),
  clearButton: document.querySelector("#clear-button"),
  messageList: document.querySelector("#message-list"),
  emptyState: document.querySelector("#empty-state"),
  playbackStrip: document.querySelector("#playback-strip"),
  playbackLabel: document.querySelector("#playback-label"),
  traceList: document.querySelector("#trace-list"),
  turnBadge: document.querySelector("#turn-badge"),
  activeModel: document.querySelector("#active-model"),
  llmStatus: document.querySelector("#llm-status"),
  llmStatusText: document.querySelector("#llm-status-text"),
  ttsStatus: document.querySelector("#tts-status"),
  ttsStatusText: document.querySelector("#tts-status-text"),
  asrStatus: document.querySelector("#asr-status"),
  asrStatusText: document.querySelector("#asr-status-text"),
  voiceButton: document.querySelector("#voice-button"),
  voiceStrip: document.querySelector("#voice-strip"),
  voiceActivity: document.querySelector("#voice-activity"),
  voiceStatus: document.querySelector("#voice-status"),
  voiceTranscript: document.querySelector("#voice-transcript"),
  metricTtfa: document.querySelector("#metric-ttfa"),
  metricDuration: document.querySelector("#metric-duration"),
  metricBytes: document.querySelector("#metric-bytes"),
  metricVoice: document.querySelector("#metric-voice"),
};

const state = {
  history: [],
  busy: false,
  streamActive: false,
  audioActive: false,
  controller: null,
  turnStartedAt: 0,
  ttfaRecorded: false,
  asrHealthy: false,
  voice: {
    socket: null,
    inputStream: null,
    inputContext: null,
    source: null,
    node: null,
    connecting: false,
    active: false,
    ready: false,
    uploading: false,
    awaitingResume: false,
    turnActive: false,
    turnDone: false,
    resumeSent: false,
    assistantMessage: null,
    assistantTextRecorded: false,
    generation: 0,
    readyResolve: null,
    readyReject: null,
    readyTimer: null,
  },
  audio: {
    context: null,
    sources: new Set(),
    nextStartTime: 0,
    sampleRate: 24000,
    leftover: null,
    bytes: 0,
    chunks: 0,
  },
};

function escapeText(value) {
  return String(value ?? "");
}

function createSvg(paths) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  for (const pathData of paths) {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", pathData);
    svg.append(path);
  }
  return svg;
}

function scrollMessages() {
  elements.messageList.scrollTop = elements.messageList.scrollHeight;
}

function showPlaybackStrip(visible) {
  elements.playbackStrip.hidden = !visible;
}

function syncControls() {
  const voice = state.voice;
  elements.sendButton.disabled = state.busy || voice.active;
  elements.stopButton.hidden = !(
    state.streamActive ||
    state.audioActive ||
    (voice.active && voice.turnActive)
  );
  elements.sendButton.hidden = state.streamActive;
  elements.voiceButton.disabled =
    !voice.active && (voice.connecting || state.busy || !state.asrHealthy);
  elements.voiceButton.classList.toggle("is-active", voice.active);
  elements.voiceButton.setAttribute("aria-pressed", String(voice.active));
  elements.voiceButton.setAttribute(
    "aria-label",
    voice.active ? "停止语音对话" : "开始语音对话",
  );
  elements.voiceButton.title = voice.active
    ? "停止语音对话"
    : "开始语音对话";
}

function updateVoiceStrip(status, transcript, mode = "idle") {
  elements.voiceStrip.hidden = false;
  elements.voiceStatus.textContent = status;
  if (transcript !== undefined) {
    elements.voiceTranscript.textContent =
      transcript || "点击右侧麦克风开始说话";
  }
  elements.voiceActivity.dataset.mode = mode;
}

function setServiceStatus(container, label, stateName) {
  container.classList.remove("is-online", "is-offline");
  if (stateName === "online") {
    container.classList.add("is-online");
  } else if (stateName === "offline") {
    container.classList.add("is-offline");
  }
  label.textContent =
    stateName === "online" ? "在线" : stateName === "offline" ? "离线" : "检测中";
}

async function refreshHealth() {
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    setServiceStatus(
      elements.llmStatus,
      elements.llmStatusText,
      data.llm?.configured ? "online" : "offline",
    );
    setServiceStatus(
      elements.ttsStatus,
      elements.ttsStatusText,
      data.tts?.ok ? "online" : "offline",
    );
    setServiceStatus(
      elements.asrStatus,
      elements.asrStatusText,
      data.asr?.ok ? "online" : "offline",
    );
    state.asrHealthy = Boolean(data.asr?.ok);
    elements.activeModel.textContent = `${data.llm?.model || "未配置模型"}  ·  ${
      data.tts?.model || "Qwen3-TTS"
    }  ·  ${data.asr?.model || "Qwen3-ASR-0.6B"}`;
  } catch (error) {
    setServiceStatus(elements.llmStatus, elements.llmStatusText, "offline");
    setServiceStatus(elements.ttsStatus, elements.ttsStatusText, "offline");
    setServiceStatus(elements.asrStatus, elements.asrStatusText, "offline");
    state.asrHealthy = false;
    elements.activeModel.textContent = "服务状态不可用";
  } finally {
    syncControls();
  }
}

function hideEmptyState() {
  if (elements.emptyState) {
    elements.emptyState.hidden = true;
  }
}

function addUserMessage(text) {
  hideEmptyState();
  const article = document.createElement("article");
  article.className = "message user";

  const meta = document.createElement("div");
  meta.className = "message-meta";
  const avatar = document.createElement("span");
  avatar.className = "message-avatar";
  avatar.textContent = "YOU";
  const name = document.createElement("span");
  name.textContent = "你";
  meta.append(avatar, name);

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  const paragraph = document.createElement("p");
  paragraph.textContent = escapeText(text);
  bubble.append(paragraph);

  article.append(meta, bubble);
  elements.messageList.append(article);
  scrollMessages();
}

function addPendingAssistantMessage() {
  hideEmptyState();
  const article = document.createElement("article");
  article.className = "message assistant";
  article.dataset.pending = "true";

  const meta = document.createElement("div");
  meta.className = "message-meta";
  const avatar = document.createElement("span");
  avatar.className = "message-avatar";
  avatar.textContent = "VX";
  const name = document.createElement("span");
  name.textContent = "VoxStream";
  const messageState = document.createElement("span");
  messageState.className = "message-state";
  messageState.textContent = "连接中";
  meta.append(avatar, name, messageState);

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  const dots = document.createElement("span");
  dots.className = "typing-dots";
  dots.innerHTML = "<i></i><i></i><i></i>";
  bubble.append(dots);

  article.append(meta, bubble);
  elements.messageList.append(article);
  scrollMessages();
  return article;
}

function fillAssistantMessage(article, text, statusText = "语音生成中") {
  const bubble = article.querySelector(".message-bubble");
  const paragraph = document.createElement("p");
  paragraph.textContent = escapeText(text);
  bubble.replaceChildren(paragraph);
  article.querySelector(".message-state").textContent = statusText;
  article.dataset.pending = "false";
  scrollMessages();
}

function setAssistantState(article, text) {
  if (!article) {
    return;
  }
  const stateNode = article.querySelector(".message-state");
  if (stateNode) {
    stateNode.textContent = text;
  }
}

function addErrorMessage(message) {
  hideEmptyState();
  const article = document.createElement("article");
  article.className = "message assistant error";

  const meta = document.createElement("div");
  meta.className = "message-meta";
  const avatar = document.createElement("span");
  avatar.className = "message-avatar";
  avatar.textContent = "!";
  const name = document.createElement("span");
  name.textContent = "请求失败";
  meta.append(avatar, name);

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  const paragraph = document.createElement("p");
  paragraph.textContent = escapeText(message);
  bubble.append(paragraph);

  article.append(meta, bubble);
  elements.messageList.append(article);
  scrollMessages();
}

function resetTrace() {
  elements.traceList.replaceChildren();
}

function addTraceItem({
  title,
  tag = "",
  copy = "",
  code = "",
  active = false,
  error = false,
  iconPaths = ["M5 12h14", "M12 5l7 7-7 7"],
}) {
  const item = document.createElement("li");
  item.className = "trace-item";
  if (active) {
    item.classList.add("is-active");
  }
  if (error) {
    item.classList.add("is-error");
  }

  const topLine = document.createElement("div");
  topLine.className = "trace-topline";
  const titleNode = document.createElement("span");
  titleNode.className = "trace-title";
  titleNode.append(createSvg(iconPaths));
  const titleText = document.createElement("span");
  titleText.textContent = title;
  titleNode.append(titleText);
  topLine.append(titleNode);

  if (tag) {
    const tagNode = document.createElement("span");
    tagNode.className = "trace-tag";
    tagNode.textContent = tag;
    topLine.append(tagNode);
  }
  item.append(topLine);

  if (copy) {
    const copyNode = document.createElement("p");
    copyNode.className = "trace-copy";
    copyNode.textContent = copy;
    item.append(copyNode);
  }
  if (code) {
    const codeNode = document.createElement("pre");
    codeNode.className = "trace-code";
    codeNode.textContent = code;
    item.append(codeNode);
  }

  elements.traceList.append(item);
  elements.traceList.scrollTop = elements.traceList.scrollHeight;
  return item;
}

function resetMetrics() {
  elements.metricTtfa.textContent = "--";
  elements.metricDuration.textContent = "--";
  elements.metricBytes.textContent = "--";
  elements.metricVoice.textContent = "--";
  state.turnStartedAt = performance.now();
  state.ttfaRecorded = false;
  state.audio.bytes = 0;
  state.audio.chunks = 0;
  state.audio.leftover = null;
}

function ensureAudioContext() {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) {
    throw new Error("当前浏览器不支持 Web Audio API");
  }
  if (!state.audio.context) {
    state.audio.context = new AudioContextClass();
  }
  return state.audio.context;
}

function base64ToBytes(value) {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

function queuePcm(encodedBytes) {
  const context = ensureAudioContext();
  let bytes = encodedBytes;

  if (state.audio.leftover) {
    const merged = new Uint8Array(state.audio.leftover.length + bytes.length);
    merged.set(state.audio.leftover);
    merged.set(bytes, state.audio.leftover.length);
    bytes = merged;
    state.audio.leftover = null;
  }

  if (bytes.length % 2 !== 0) {
    state.audio.leftover = bytes.slice(-1);
    bytes = bytes.slice(0, -1);
  }
  if (bytes.length === 0) {
    return;
  }

  const sampleCount = bytes.length / 2;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const samples = new Float32Array(sampleCount);
  for (let index = 0; index < sampleCount; index += 1) {
    samples[index] = view.getInt16(index * 2, true) / 32768;
  }

  const buffer = context.createBuffer(
    1,
    sampleCount,
    state.audio.sampleRate,
  );
  buffer.copyToChannel(samples, 0);

  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);

  const now = context.currentTime;
  if (state.audio.nextStartTime < now + 0.025) {
    state.audio.nextStartTime = now + 0.08;
  }

  source.start(state.audio.nextStartTime);
  state.audio.nextStartTime += buffer.duration;
  state.audio.sources.add(source);
  state.audioActive = true;
  showPlaybackStrip(true);
  syncControls();

  source.onended = () => {
    state.audio.sources.delete(source);
    if (state.audio.sources.size === 0) {
      state.audioActive = false;
      state.audio.nextStartTime = 0;
      showPlaybackStrip(false);
      syncControls();
      maybeResumeVoice();
    }
  };
}

function stopAudio() {
  const context = state.audio.context;
  if (context) {
    for (const source of state.audio.sources) {
      try {
        source.stop();
      } catch (error) {
        // A source can finish between the check and stop().
      }
    }
  }
  state.audio.sources.clear();
  state.audio.nextStartTime = 0;
  state.audio.leftover = null;
  state.audioActive = false;
  showPlaybackStrip(false);
}

function markPendingStopped(
  bubbleText = "已停止本次回复。",
  stateText = "已停止",
) {
  const pending = elements.messageList.querySelector('[data-pending="true"]');
  if (!pending) {
    return;
  }
  setAssistantState(pending, stateText);
  pending.dataset.pending = "false";
  const bubble = pending.querySelector(".message-bubble");
  if (bubble && bubble.querySelector(".typing-dots")) {
    const paragraph = document.createElement("p");
    paragraph.textContent = bubbleText;
    bubble.replaceChildren(paragraph);
  }
}

function clearVoiceReadyWaiter() {
  const voice = state.voice;
  if (voice.readyTimer !== null) {
    window.clearTimeout(voice.readyTimer);
    voice.readyTimer = null;
  }
  voice.readyResolve = null;
  voice.readyReject = null;
}

function settleVoiceReady(error = null) {
  const voice = state.voice;
  const resolve = voice.readyResolve;
  const reject = voice.readyReject;
  clearVoiceReadyWaiter();
  if (error) {
    reject?.(error);
  } else {
    resolve?.();
  }
}

function waitForVoiceReady() {
  clearVoiceReadyWaiter();
  return new Promise((resolve, reject) => {
    const voice = state.voice;
    voice.readyResolve = resolve;
    voice.readyReject = reject;
    voice.readyTimer = window.setTimeout(() => {
      settleVoiceReady(new Error("语音会话初始化超时"));
    }, 12000);
  });
}

function releaseVoiceInput() {
  const voice = state.voice;
  const node = voice.node;
  const source = voice.source;
  const stream = voice.inputStream;
  const context = voice.inputContext;
  voice.node = null;
  voice.source = null;
  voice.inputStream = null;
  voice.inputContext = null;

  if (node) {
    try {
      node.port.onmessage = null;
      node.port.postMessage({ type: "stop" });
      node.disconnect();
    } catch (error) {
      // The AudioWorklet may already be stopped.
    }
  }
  if (source) {
    try {
      source.disconnect();
    } catch (error) {
      // The source may already be disconnected.
    }
  }
  if (stream) {
    for (const track of stream.getTracks()) {
      track.stop();
    }
  }
  if (context && context.state !== "closed") {
    return context.close().catch(() => {});
  }
  return Promise.resolve();
}

function resetVoiceState() {
  const voice = state.voice;
  voice.socket = null;
  voice.connecting = false;
  voice.active = false;
  voice.ready = false;
  voice.uploading = false;
  voice.awaitingResume = false;
  voice.turnActive = false;
  voice.turnDone = false;
  voice.resumeSent = false;
  voice.assistantMessage = null;
  voice.assistantTextRecorded = false;
}

async function stopVoiceSession({ markStopped = false } = {}) {
  const voice = state.voice;
  voice.generation += 1;
  settleVoiceReady(new DOMException("语音会话已停止", "AbortError"));

  const socket = voice.socket;
  voice.socket = null;
  if (socket) {
    socket.onopen = null;
    socket.onmessage = null;
    socket.onclose = null;
    socket.onerror = null;
    if (socket.readyState === WebSocket.OPEN && voice.turnActive) {
      try {
        socket.send(JSON.stringify({ type: "voice.cancel" }));
      } catch (error) {
        // Closing the socket also cancels the active Agent turn.
      }
    }
    try {
      socket.close(1000, "voice session stopped");
    } catch (error) {
      // The socket may already be closed.
    }
  }

  voice.turnDone = false;
  voice.uploading = false;
  voice.awaitingResume = false;
  stopAudio();
  await releaseVoiceInput();
  resetVoiceState();
  if (markStopped) {
    markPendingStopped("语音会话已停止。");
  }
  elements.voiceStrip.hidden = true;
  state.streamActive = false;
  state.busy = false;
  state.controller = null;
  syncControls();
}

function maybeResumeVoice() {
  const voice = state.voice;
  if (
    !voice.active ||
    !voice.turnActive ||
    !voice.turnDone ||
    voice.resumeSent
  ) {
    return;
  }
  if (!voice.ready) {
    state.busy = false;
    updateVoiceStrip("ASR 连接已中断，请重新开启语音", "", "error");
    syncControls();
    return;
  }
  if (state.audio.sources.size > 0 || state.audioActive) {
    return;
  }
  if (!voice.socket || voice.socket.readyState !== WebSocket.OPEN) {
    return;
  }

  voice.resumeSent = true;
  voice.uploading = false;
  voice.awaitingResume = true;
  try {
    voice.socket.send(JSON.stringify({ type: "voice.resume" }));
  } catch (error) {
    voice.resumeSent = false;
    addErrorMessage("发送语音恢复请求失败，请重新开启麦克风。");
    void stopVoiceSession();
    return;
  }
  updateVoiceStrip("正在重置识别，准备下一轮", "", "waiting");
  syncControls();
}

function recordVoiceAssistantHistory(article, text) {
  const voice = state.voice;
  if (
    article &&
    article === voice.assistantMessage &&
    voice.turnActive &&
    !voice.assistantTextRecorded &&
    String(text || "").trim()
  ) {
    state.history.push({ role: "assistant", content: String(text).trim() });
    voice.assistantTextRecorded = true;
  }
}

async function handleVoiceSocketClosed(generation, event) {
  const voice = state.voice;
  if (generation !== voice.generation) {
    return;
  }
  const wasReady = voice.ready;
  const wasConnecting = Boolean(voice.readyReject);
  voice.socket = null;
  voice.turnDone = false;
  voice.uploading = false;
  voice.awaitingResume = false;
  if (wasConnecting) {
    settleVoiceReady(new Error("无法连接语音服务"));
  }
  stopAudio();
  await releaseVoiceInput();
  resetVoiceState();
  elements.voiceStrip.hidden = true;
  state.streamActive = false;
  state.busy = false;
  state.controller = null;
  markPendingStopped("语音连接已断开。");
  syncControls();
  if (wasReady) {
    addErrorMessage("语音连接已断开，请重新开启麦克风。");
  }
}

function handleVoiceServerEvent(event) {
  const voice = state.voice;
  switch (event.type) {
    case "voice_ready":
      updateVoiceStrip("ASR 已连接，正在初始化会话", "", "waiting");
      return;

    case "session.initialized":
      settleVoiceReady();
      return;

    case "voice_speech_started":
      if (voice.uploading) {
        voice.transcript = "";
        updateVoiceStrip("正在聆听", "", "listening");
      }
      return;

    case "voice_speech_stopped":
      updateVoiceStrip("正在识别语音", voice.transcript, "processing");
      return;

    case "voice_committed":
      updateVoiceStrip("正在生成最终识别文本", voice.transcript, "processing");
      return;

    case "asr_partial":
      voice.transcript = String(event.text || "");
      updateVoiceStrip("正在识别", voice.transcript, "processing");
      return;

    case "asr_final": {
      const text = String(event.text || "").trim();
      if (!text || voice.turnActive) {
        return;
      }
      voice.uploading = false;
      voice.awaitingResume = true;
      voice.turnActive = true;
      voice.turnDone = false;
      voice.resumeSent = false;
      voice.assistantTextRecorded = false;
      voice.transcript = text;

      addUserMessage(text);
      state.history.push({ role: "user", content: text });
      resetMetrics();
      elements.turnBadge.textContent = "连接中";
      state.streamActive = true;
      state.busy = true;
      voice.assistantMessage = addPendingAssistantMessage();
      updateVoiceStrip("已识别，正在生成回复", text, "thinking");
      syncControls();
      return;
    }

    case "voice_cleared":
      updateVoiceStrip("对话与识别缓冲已清空", "", "waiting");
      return;

    case "voice_cancelled":
      voice.turnDone = false;
      voice.uploading = false;
      voice.awaitingResume = true;
      voice.resumeSent = false;
      stopAudio();
      markPendingStopped("已停止本次语音回复。");
      updateVoiceStrip("正在中断并重置识别", "", "waiting");
      syncControls();
      return;

    case "voice_resumed":
      voice.awaitingResume = false;
      voice.uploading = true;
      voice.turnActive = false;
      voice.turnDone = false;
      voice.resumeSent = false;
      voice.assistantMessage = null;
      voice.assistantTextRecorded = false;
      voice.transcript = "";
      state.streamActive = false;
      state.busy = false;
      state.controller = null;
      updateVoiceStrip("正在聆听", "", "listening");
      syncControls();
      return;

    case "error":
      if (event.source === "asr") {
        voice.uploading = false;
        voice.ready = false;
        updateVoiceStrip(
          "ASR 发生错误，请重新开启语音",
          event.message || "",
          "error",
        );
        if (!voice.turnActive) {
          state.busy = false;
        }
      }
      handleServerEvent(event, voice.assistantMessage);
      return;

    default:
      handleServerEvent(event, voice.assistantMessage);
  }
}

async function startVoiceSession() {
  const voice = state.voice;
  if (voice.active) {
    await stopVoiceSession({ markStopped: true });
    return;
  }
  if (state.busy) {
    return;
  }
  if (!window.isSecureContext) {
    addErrorMessage(
      "浏览器只允许在 HTTPS 或 localhost/127.0.0.1 下使用麦克风。",
    );
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    addErrorMessage("当前浏览器不支持麦克风采集。");
    return;
  }

  const generation = voice.generation + 1;
  voice.generation = generation;
  voice.active = true;
  voice.connecting = true;
  voice.ready = false;
  voice.uploading = false;
  voice.awaitingResume = false;
  updateVoiceStrip("正在请求麦克风权限", "", "waiting");
  syncControls();

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    if (voice.generation !== generation) {
      for (const track of stream.getTracks()) {
        track.stop();
      }
      return;
    }
    voice.inputStream = stream;

    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) {
      throw new Error("当前浏览器不支持 Web Audio API");
    }
    const inputContext = new AudioContextClass();
    voice.inputContext = inputContext;
    if (inputContext.state === "suspended") {
      await inputContext.resume();
    }
    await inputContext.audioWorklet.addModule("/static/pcm-worklet.js");
    if (voice.generation !== generation) {
      return;
    }

    const source = inputContext.createMediaStreamSource(stream);
    voice.source = source;
    const node = new AudioWorkletNode(inputContext, "pcm16-capture", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    voice.node = node;
    node.port.onmessage = (event) => {
      if (
        voice.generation !== generation ||
        !voice.ready ||
        !voice.uploading ||
        voice.awaitingResume ||
        !(event.data instanceof ArrayBuffer) ||
        voice.socket?.readyState !== WebSocket.OPEN
      ) {
        return;
      }
      voice.socket.send(event.data);
    };
    source.connect(node);
    node.connect(inputContext.destination);

    updateVoiceStrip("正在连接 Qwen3-ASR 实时通道", "", "waiting");
    const readyPromise = waitForVoiceReady();
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(
      `${protocol}//${window.location.host}/api/voice/stream`,
    );
    socket.binaryType = "arraybuffer";
    voice.socket = socket;

    socket.onopen = () => {
      if (voice.generation !== generation) {
        return;
      }
      socket.send(
        JSON.stringify({
          type: "session.init",
          history: state.history.map((message) => ({ ...message })),
        }),
      );
    };
    socket.onmessage = (event) => {
      if (voice.generation !== generation || typeof event.data !== "string") {
        return;
      }
      try {
        handleVoiceServerEvent(JSON.parse(event.data));
      } catch (error) {
        console.error("Invalid voice server event", error);
      }
    };
    socket.onerror = () => {
      // The close event performs cleanup and reports one connection failure.
    };
    socket.onclose = (event) => {
      void handleVoiceSocketClosed(generation, event);
    };

    await readyPromise;
    if (voice.generation !== generation) {
      return;
    }
    voice.connecting = false;
    voice.ready = true;
    voice.uploading = true;
    voice.awaitingResume = false;
    updateVoiceStrip("正在聆听", "", "listening");
    syncControls();
  } catch (error) {
    if (voice.generation !== generation || error?.name === "AbortError") {
      return;
    }
    console.error(error);
    addErrorMessage(error.message || "无法启动语音会话");
    await stopVoiceSession();
  }
}

function interruptVoiceTurn() {
  const voice = state.voice;
  if (!voice.active) {
    return;
  }
  voice.turnDone = false;
  voice.turnActive = false;
  voice.uploading = false;
  voice.awaitingResume = true;
  voice.resumeSent = false;
  stopAudio();
  markPendingStopped("已中断本次语音回复。");
  state.streamActive = false;
  state.busy = true;
  updateVoiceStrip("正在中断并重置识别", "", "waiting");
  if (voice.socket?.readyState === WebSocket.OPEN) {
    try {
      voice.socket.send(JSON.stringify({ type: "voice.cancel" }));
    } catch (error) {
      addErrorMessage("中断语音回复失败，请重新开启麦克风。");
      void stopVoiceSession();
      return;
    }
  } else {
    void stopVoiceSession();
    return;
  }
  syncControls();
}

function stopCurrent(showState = true) {
  if (state.controller) {
    state.controller.abort();
    state.controller = null;
  }
  stopAudio();
  state.streamActive = false;
  state.busy = false;
  if (showState) {
    markPendingStopped();
  }
  syncControls();
}

async function resetConversation() {
  const voice = state.voice;
  let clearActiveVoice = false;
  if (voice.active && !voice.ready) {
    await stopVoiceSession();
  } else if (voice.active) {
    clearActiveVoice = true;
  }

  stopCurrent(false);
  state.history = [];
  elements.traceList.replaceChildren();
  const placeholder = document.createElement("li");
  placeholder.className = "trace-placeholder";
  placeholder.textContent = "发送消息后，这里会显示工具调用与音频流。";
  elements.traceList.append(placeholder);
  elements.turnBadge.textContent = "待命";

  elements.messageList.replaceChildren();
  const empty = document.createElement("div");
  empty.className = "empty-state";
  empty.id = "empty-state";
  empty.innerHTML = `
    <span class="empty-label">等待输入</span>
    <h2>说声你好，试试实时语音回复。</h2>
    <button class="prompt-chip" type="button" data-prompt="你好，请用一句温暖的话向我问好。">
      你好，请用一句温暖的话向我问好。
    </button>
  `;
  elements.messageList.append(empty);
  elements.emptyState = empty;
  resetMetrics();
  elements.input.focus();

  if (clearActiveVoice && voice.socket?.readyState === WebSocket.OPEN) {
    voice.awaitingResume = true;
    voice.uploading = false;
    voice.turnActive = false;
    voice.turnDone = false;
    voice.resumeSent = false;
    voice.assistantMessage = null;
    voice.assistantTextRecorded = false;
    voice.transcript = "";
    state.busy = true;
    updateVoiceStrip("正在清空对话与识别缓冲", "", "waiting");
    try {
      voice.socket.send(JSON.stringify({ type: "voice.clear" }));
    } catch (error) {
      addErrorMessage("清空语音会话失败，请重新开启麦克风。");
      await stopVoiceSession();
      return;
    }
    syncControls();
  } else {
    elements.voiceStrip.hidden = !voice.active;
  }
}

function handleServerEvent(event, assistantMessage) {
  switch (event.type) {
    case "turn_start":
      elements.turnBadge.textContent = event.turn_id || "进行中";
      resetTrace();
      addTraceItem({
        title: "OpenAI 开始响应",
        tag: "LLM",
        copy: `模型 ${event.model || "unknown"} · stream=true · tool_choice=auto`,
        active: true,
        iconPaths: [
          "M12 8V4H8",
          "M4 8h8V4",
          "M12 20v-4H8",
          "M4 16h8v4",
          "M18 12h2",
          "M6 12H4",
        ],
      });
      break;

    case "status":
      if (event.stage === "thinking") {
        setAssistantState(assistantMessage, "模型思考中");
      } else if (event.stage === "synthesizing") {
        setAssistantState(assistantMessage, "等待首包音频");
        elements.playbackLabel.textContent = "正在连接 Qwen3-TTS";
      } else if (event.stage === "playing") {
        setAssistantState(assistantMessage, "正在实时播放");
        elements.playbackLabel.textContent = "正在播放实时音频";
      }
      break;

    case "tool_call_start":
      setAssistantState(assistantMessage, "生成工具参数");
      addTraceItem({
        title: `调用 ${event.name}`,
        tag: event.fallback ? "FALLBACK" : "TOOL CALL",
        copy: event.fallback
          ? "模型返回了普通文本，服务端自动转入同一语音工具。"
          : "模型正在流式生成函数参数，命中自然停顿后即可并行启动 TTS。",
        active: true,
        iconPaths: [
          "M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z",
        ],
      });
      break;

    case "tool_call": {
      const args = event.arguments || {};
      recordVoiceAssistantHistory(assistantMessage, args.text);
      elements.metricVoice.textContent = `${args.voice || "--"} · ${
        args.language || "--"
      }`;
      fillAssistantMessage(
        assistantMessage,
        args.text || "",
        event.fallback ? "兜底工具调用" : "工具参数已校验",
      );
      addTraceItem({
        title: "speak_reply 参数已校验",
        tag: "VALID",
        copy: `voice=${args.voice || "Ryan"} · language=${
          args.language || "Chinese"
        } · chars=${String(args.text || "").length}`,
        code: JSON.stringify(
          {
            function: "speak_reply",
            arguments: args,
          },
          null,
          2,
        ),
        iconPaths: [
          "M20 6 9 17l-5-5",
        ],
      });
      break;
    }

    case "audio_start":
      state.audio.sampleRate = Number(event.sample_rate) || 24000;
      if (state.voice.turnActive) {
        updateVoiceStrip("正在播放语音回复", state.voice.transcript, "playing");
      }
      if (!state.ttfaRecorded) {
        const elapsed = (performance.now() - state.turnStartedAt) / 1000;
        elements.metricTtfa.textContent = `${elapsed.toFixed(2)} s`;
        state.ttfaRecorded = true;
      }
      addTraceItem({
        title: "Qwen3-TTS 开始返回 PCM",
        tag: "AUDIO",
        copy: `${event.sample_rate} Hz · ${event.channels} 声道 · ${
          event.bit_depth
        } bit · 共 ${event.segment_count || 1} 段 · ${
          event.streaming ? "参数流式并行合成" : "完整参数后合成"
        }`,
        active: true,
        iconPaths: [
          "M2 10v3",
          "M6 6v11",
          "M10 3v18",
          "M14 8v7",
          "M18 5v13",
          "M22 10v3",
        ],
      });
      break;

    case "audio": {
      const bytes = base64ToBytes(event.data);
      state.audio.bytes += bytes.length;
      state.audio.chunks += 1;
      queuePcm(bytes);
      break;
    }

    case "audio_end": {
      const byteCount = Number(event.bytes) || state.audio.bytes;
      const seconds = byteCount / 48000;
      elements.metricBytes.textContent = `${(byteCount / 1024).toFixed(1)} KB`;
      elements.metricDuration.textContent = `${seconds.toFixed(2)} s`;
      addTraceItem({
        title: "音频流生成完成",
        tag: "DONE",
        copy: `${(byteCount / 1024).toFixed(1)} KB · ${
          event.chunks
        } 个网络块 · 约 ${seconds.toFixed(2)} 秒音频`,
        iconPaths: [
          "M20 6 9 17l-5-5",
        ],
      });
      break;
    }

    case "error":
      addErrorMessage(event.message || "发生未知错误");
      addTraceItem({
        title: "执行失败",
        tag: event.code || "ERROR",
        copy: event.message || "发生未知错误",
        error: true,
        iconPaths: [
          "M12 9v4",
          "M12 17h.01",
          "M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z",
        ],
      });
      break;

    case "done":
      state.streamActive = false;
      state.controller = null;
      if (assistantMessage && assistantMessage.dataset.pending === "true") {
        setAssistantState(assistantMessage, "等待流结束");
      } else {
        setAssistantState(assistantMessage, "生成完成");
      }
      if (
        state.voice.turnActive &&
        assistantMessage === state.voice.assistantMessage
      ) {
        state.voice.turnDone = true;
        maybeResumeVoice();
        syncControls();
        break;
      }
      state.busy = false;
      syncControls();
      break;

    default:
      break;
  }
}

async function sendMessage(rawText) {
  const text = rawText.trim();
  if (!text || state.busy) {
    return;
  }

  if (state.voice.active) {
    await stopVoiceSession();
  }
  stopCurrent(false);
  resetMetrics();
  elements.turnBadge.textContent = "连接中";
  state.streamActive = true;
  state.busy = true;
  syncControls();

  addUserMessage(text);
  state.history.push({ role: "user", content: text });
  const requestHistory = state.history.map((message) => ({ ...message }));
  const assistantMessage = addPendingAssistantMessage();
  state.turnStartedAt = performance.now();
  state.controller = new AbortController();

  try {
    const context = ensureAudioContext();
    if (context.state === "suspended") {
      await context.resume();
    }

    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ messages: requestHistory }),
      signal: state.controller.signal,
    });

    if (!response.ok) {
      let detail = `请求失败（HTTP ${response.status}）`;
      try {
        const payload = await response.json();
        if (payload.detail) {
          detail = typeof payload.detail === "string"
            ? payload.detail
            : JSON.stringify(payload.detail);
        }
      } catch (error) {
        // Keep the HTTP status fallback.
      }
      throw new Error(detail);
    }

    if (!response.body) {
      throw new Error("浏览器未收到可读取的流式响应");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let speechText = "";
    let speechReceived = false;

    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.trim()) {
          continue;
        }
        const event = JSON.parse(line);
        if (
          event.type === "tool_call" &&
          event.arguments?.text &&
          !speechReceived
        ) {
          speechText = event.arguments.text;
          speechReceived = true;
          state.history.push({ role: "assistant", content: speechText });
        }
        handleServerEvent(event, assistantMessage);
      }

      if (done) {
        if (buffer.trim()) {
          const event = JSON.parse(buffer);
          if (
            event.type === "tool_call" &&
            event.arguments?.text &&
            !speechReceived
          ) {
            speechText = event.arguments.text;
            speechReceived = true;
            state.history.push({ role: "assistant", content: speechText });
          }
          handleServerEvent(event, assistantMessage);
        }
        break;
      }
    }

    if (!speechReceived && assistantMessage.dataset.pending === "true") {
      fillAssistantMessage(assistantMessage, "本次没有生成可播放的回复。", "未生成");
      assistantMessage.dataset.pending = "false";
    }
  } catch (error) {
    if (error.name === "AbortError") {
      setAssistantState(assistantMessage, "已停止");
      return;
    }
    console.error(error);
    addErrorMessage(error.message || "请求失败");
    const bubble = assistantMessage.querySelector(".message-bubble");
    if (bubble) {
      bubble.parentElement.remove();
    }
  } finally {
    state.busy = false;
    state.streamActive = false;
    state.controller = null;
    syncControls();
  }
}

function resizeInput() {
  elements.input.style.height = "auto";
  elements.input.style.height = `${Math.min(elements.input.scrollHeight, 148)}px`;
}

elements.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = elements.input.value;
  if (!text.trim() || state.busy) {
    return;
  }
  elements.input.value = "";
  resizeInput();
  void sendMessage(text);
});

elements.input.addEventListener("input", resizeInput);
elements.input.addEventListener("keydown", (event) => {
  if (
    event.key === "Enter" &&
    !event.shiftKey &&
    !event.isComposing
  ) {
    event.preventDefault();
    elements.composer.requestSubmit();
  }
});

elements.stopButton.addEventListener("click", () => {
  if (state.voice.active && state.voice.turnActive) {
    interruptVoiceTurn();
    return;
  }
  void stopCurrent(true);
});

elements.clearButton.addEventListener("click", resetConversation);
elements.voiceButton.addEventListener("click", () => {
  void startVoiceSession();
});

elements.messageList.addEventListener("click", (event) => {
  const promptButton = event.target.closest("[data-prompt]");
  if (!promptButton || state.busy) {
    return;
  }
  void sendMessage(promptButton.dataset.prompt || "");
});

syncControls();
refreshHealth();
window.setInterval(refreshHealth, 15000);
