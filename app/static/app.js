const chatStream = document.getElementById("chat-stream");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const newCallBtn = document.getElementById("new-call-btn");
const langSelect = document.getElementById("lang-select");
const providerPill = document.getElementById("provider-pill");
const sessionMeta = document.getElementById("session-meta");

const waWebrtcBtn = document.getElementById("wa-webrtc-btn");
const waRemoteAudio = document.getElementById("wa-remote-audio");
const voiceCallBtn = document.getElementById("voice-call-btn");
const simVoiceBtn = document.getElementById("sim-voice-btn");
const bargeInBtn = document.getElementById("barge-in-btn");
const vadBadge = document.getElementById("vad-badge");
const micMeterFill = document.getElementById("mic-meter-fill");
const telemetryStrip = document.getElementById("telemetry-strip");
const livePartial = document.getElementById("live-partial");
const browserSpeechToggle = document.getElementById("browser-speech-toggle");

const tabOrder = document.getElementById("tab-order");
const tabWhatsapp = document.getElementById("tab-whatsapp");
const tabVoice = document.getElementById("tab-voice");
const tabMenu = document.getElementById("tab-menu");
const tabKitchen = document.getElementById("tab-kitchen");

let currentSessionId = null;
let isSending = false;
let voiceConfig = null;
let whatsappConfig = null;
let latestLatencySummary = {
  turn_count: 0,
  barge_in_count: 0,
  avg_stt_ms: 0,
  avg_llm_ms: 0,
  avg_tts_ttfb_ms: 0,
  avg_response_first_audio_ms: 0,
  p50_response_first_audio_ms: 0,
  p95_response_first_audio_ms: 0,
  avg_mouth_to_ear_est_ms: 0,
  avg_barge_in_stop_ms: 0,
  turns: [],
};

// WebSocket & Web Audio state (Step 4)
let voiceWs = null;
let micActive = false;
let micStream = null;
let captureCtx = null;
let captureProcessor = null;
let playbackCtx = null;
let scheduledSources = [];
let nextPlaybackTime = 0;
let agentPlaybackActive = false;
let browserRecognition = null;

// WhatsApp WebRTC Softphone state (Steps 5-6)
let waPeerConnection = null;
let waMicStream = null;
let activeWaCallId = null;
let waPollTimer = null;
let waRenderedTranscriptLen = 0;

function isArabic(text) {
  return /[\u0600-\u06FF]/.test(text || "");
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

function setVadBadge(label, stateClass = "") {
  vadBadge.textContent = label;
  vadBadge.className = `vad-badge ${stateClass}`.trim();
}

function appendMessage(role, text, toolCalls = [], latencyText = "") {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  if (toolCalls.length > 0 || latencyText) {
    const chips = document.createElement("div");
    chips.className = "tool-chips";
    for (const tc of toolCalls) {
      const chip = document.createElement("span");
      chip.className = "tool-chip";
      chip.textContent = typeof tc === "string" ? tc : tc.name;
      chips.appendChild(chip);
    }
    if (latencyText) {
      const lchip = document.createElement("span");
      lchip.className = "tool-chip latency-chip";
      lchip.textContent = latencyText;
      chips.appendChild(lchip);
    }
    row.appendChild(chips);
  }

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.dir = isArabic(text) ? "rtl" : "ltr";
  bubble.textContent = text;
  row.appendChild(bubble);

  chatStream.appendChild(row);
  chatStream.scrollTop = chatStream.scrollHeight;
}

function appendSystemEvent(label) {
  const row = document.createElement("div");
  row.className = "msg-row system-event";
  const pill = document.createElement("span");
  pill.className = "event-pill";
  pill.textContent = label;
  row.appendChild(pill);
  chatStream.appendChild(row);
  chatStream.scrollTop = chatStream.scrollHeight;
}

// === Steps 5-6: Real Browser <-> aiortc WhatsApp WebRTC Softphone ===
function waitForIceGatheringComplete(pc, timeoutMs = 1200) {
  if (pc.iceGatheringState === "complete") {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      pc.removeEventListener("icegatheringstatechange", check);
      resolve();
    }, timeoutMs);
    function check() {
      if (pc.iceGatheringState === "complete") {
        clearTimeout(timer);
        pc.removeEventListener("icegatheringstatechange", check);
        resolve();
      }
    }
    pc.addEventListener("icegatheringstatechange", check);
  });
}

async function startWhatsAppWebRTCCall() {
  stopLiveMicrophoneCall();
  await stopWhatsAppWebRTCCall(false);
  chatStream.innerHTML = "";
  waRenderedTranscriptLen = 0;

  setVadBadge("Dialing WhatsApp WebRTC...", "agent-speaking");
  const pc = new RTCPeerConnection();
  waPeerConnection = pc;

  pc.ontrack = (event) => {
    if (event.streams && event.streams[0]) {
      waRemoteAudio.srcObject = event.streams[0];
    } else {
      const inboundStream = new MediaStream([event.track]);
      waRemoteAudio.srcObject = inboundStream;
    }
    waRemoteAudio.play().catch(() => {});
  };

  pc.onconnectionstatechange = () => {
    if (!activeWaCallId) return;
    if (pc.connectionState === "connected") {
      setVadBadge("WhatsApp WebRTC Live (Opus)", "listening");
    } else if (pc.connectionState === "failed" || pc.connectionState === "closed") {
      setVadBadge("Text Mode");
    }
  };

  // Attach microphone if available; otherwise add sendrecv audio transceiver so SDP offer is valid
  let attachedMic = false;
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    try {
      waMicStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      for (const track of waMicStream.getAudioTracks()) {
        pc.addTrack(track, waMicStream);
      }
      attachedMic = true;
    } catch (_) {
      attachedMic = false;
    }
  }
  if (!attachedMic) {
    pc.addTransceiver("audio", { direction: "sendrecv" });
  }

  try {
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    await waitForIceGatheringComplete(pc, 1200);

    const res = await fetch("/api/whatsapp/simulate/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp_offer: pc.localDescription.sdp,
        caller_phone: "201012345678",
        caller_name: "Kali Browser WhatsApp Caller",
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Connect failed" }));
      appendSystemEvent(`WhatsApp WebRTC connect error: ${err.detail || res.statusText}`);
      await stopWhatsAppWebRTCCall(false);
      return;
    }

    const data = await res.json();
    activeWaCallId = data.call_id;
    currentSessionId = data.session_id;
    sessionMeta.textContent = `WA ${data.call_id.slice(0, 14)} · ${data.order_number}`;

    await pc.setRemoteDescription({ type: "answer", sdp: data.sdp_answer });

    waWebrtcBtn.textContent = "End WhatsApp Call";
    waWebrtcBtn.classList.remove("btn-primary");
    waWebrtcBtn.classList.add("btn-live-active");
    setVadBadge("WhatsApp WebRTC Live (Opus)", "listening");

    appendSystemEvent(
      `WhatsApp Call Connected (${data.call_id}) · pre_accept + accept OK · ${attachedMic ? "Live Mic + Opus SRTP" : "Opus SRTP (No mic — use Stream Spoken Turn)"}`,
    );

    await syncActiveWhatsAppCallState();
    await loadWhatsAppTab();
    waPollTimer = setInterval(syncActiveWhatsAppCallState, 1000);
  } catch (err) {
    appendSystemEvent(`WebRTC error: ${err.message}`);
    await stopWhatsAppWebRTCCall(false);
  }
}

async function syncActiveWhatsAppCallState() {
  if (!activeWaCallId) return;
  try {
    const [callRes, sessRes] = await Promise.all([
      fetch(`/api/whatsapp/calls/${encodeURIComponent(activeWaCallId)}`),
      currentSessionId
        ? fetch(`/api/chat/sessions/${encodeURIComponent(currentSessionId)}`)
        : Promise.resolve(null),
    ]);

    if (sessRes && sessRes.ok) {
      const sessData = await sessRes.json();
      renderTranscriptDelta(sessData.transcript || []);
      renderOrder(sessData.order);
    }

    if (callRes.ok) {
      const callData = await callRes.json();
      if (callData.latency_summary && callData.latency_summary.turn_count > 0) {
        latestLatencySummary = callData.latency_summary;
        const lastTurn =
          latestLatencySummary.turns[latestLatencySummary.turns.length - 1];
        updateTelemetryBar(lastTurn, latestLatencySummary);
        renderVoiceLatencyTab();
      }
      if (!tabWhatsapp.hidden) {
        await loadWhatsAppTab();
      }
      if (callData.status === "terminated") {
        await stopWhatsAppWebRTCCall(false);
      }
    }
  } catch (_) {}
}

function renderTranscriptDelta(transcript) {
  const visible = transcript.filter(
    (m) => (m.role === "user" || m.role === "assistant") && (m.content || "").trim(),
  );
  while (waRenderedTranscriptLen < visible.length) {
    const msg = visible[waRenderedTranscriptLen];
    appendMessage(msg.role === "user" ? "user" : "assistant", msg.content);
    if (
      msg.role === "assistant" &&
      shouldUseBrowserTtsFallback()
    ) {
      speakWithBrowserSynthesis(msg.content, isArabic(msg.content) ? "ar" : "en");
    }
    waRenderedTranscriptLen++;
  }
}

async function stopWhatsAppWebRTCCall(notifyBackend = true) {
  if (waPollTimer) {
    clearInterval(waPollTimer);
    waPollTimer = null;
  }
  const callIdToClose = activeWaCallId;
  activeWaCallId = null;

  if (waPeerConnection) {
    try {
      waPeerConnection.close();
    } catch (_) {}
    waPeerConnection = null;
  }
  if (waMicStream) {
    for (const t of waMicStream.getTracks()) {
      t.stop();
    }
    waMicStream = null;
  }
  waRemoteAudio.srcObject = null;

  waWebrtcBtn.textContent = "WhatsApp WebRTC Call";
  waWebrtcBtn.classList.add("btn-primary");
  waWebrtcBtn.classList.remove("btn-live-active");
  if (!micActive && !voiceWs) {
    setVadBadge("Text Mode");
  }

  if (notifyBackend && callIdToClose) {
    await fetch("/api/whatsapp/simulate/terminate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ call_id: callIdToClose, duration_seconds: 25 }),
    }).catch(() => {});
    appendSystemEvent(`WhatsApp Call Terminated (${callIdToClose})`);
    await loadWhatsAppTab();
    await loadKitchen();
  }
}

// === Web Audio Playback & Instant Barge-In Flush (Step 4 WS) ===
function ensurePlaybackContext(sampleRate = 16000) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return null;
  if (!playbackCtx || playbackCtx.state === "closed") {
    playbackCtx = new AudioCtx({ sampleRate });
    nextPlaybackTime = 0;
  }
  if (playbackCtx.state === "suspended") {
    playbackCtx.resume().catch(() => {});
  }
  return playbackCtx;
}

function notifyPlaybackState(playing) {
  if (agentPlaybackActive === playing) return;
  agentPlaybackActive = playing;
  bargeInBtn.disabled = !playing;
  if (voiceWs && voiceWs.readyState === WebSocket.OPEN) {
    voiceWs.send(JSON.stringify({ type: "playback_state", playing }));
  }
}

function stopAllAgentAudio() {
  for (const src of scheduledSources) {
    try {
      src.onended = null;
      src.stop(0);
      src.disconnect();
    } catch (_) {}
  }
  scheduledSources = [];
  nextPlaybackTime = 0;

  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
  notifyPlaybackState(false);
}

function shouldUseBrowserTtsFallback() {
  return (
    browserSpeechToggle.checked &&
    voiceConfig &&
    voiceConfig.tts_provider === "mock" &&
    "speechSynthesis" in window
  );
}

function speakWithBrowserSynthesis(text, language) {
  if (!("speechSynthesis" in window) || !text) return;
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = language && language.startsWith("en") ? "en-US" : "ar-EG";
  utter.rate = 1.03;
  utter.onstart = () => {
    if (!activeWaCallId) setVadBadge("Agent Speaking", "agent-speaking");
    notifyPlaybackState(true);
  };
  utter.onend = () => {
    notifyPlaybackState(false);
    if (!activeWaCallId) {
      setVadBadge(micActive ? "Listening (16kHz)" : "Voice Stream Ready", "listening");
    }
  };
  utter.onerror = () => {
    notifyPlaybackState(false);
  };
  window.speechSynthesis.speak(utter);
}

function enqueuePcm16AudioChunk(arrayBuffer, sampleRate = 16000) {
  if (shouldUseBrowserTtsFallback()) {
    return;
  }
  const ctx = ensurePlaybackContext(sampleRate);
  if (!ctx) return;

  const int16 = new Int16Array(arrayBuffer);
  if (int16.length === 0) return;

  const float32 = new Float32Array(int16.length);
  for (let i = 0; i < int16.length; i++) {
    float32[i] = int16[i] / 32768.0;
  }

  const audioBuffer = ctx.createBuffer(1, float32.length, sampleRate);
  audioBuffer.getChannelData(0).set(float32);

  const src = ctx.createBufferSource();
  src.buffer = audioBuffer;
  src.connect(ctx.destination);

  const now = ctx.currentTime;
  if (nextPlaybackTime < now + 0.015) {
    nextPlaybackTime = now + 0.02;
  }
  src.start(nextPlaybackTime);
  nextPlaybackTime += audioBuffer.duration;
  scheduledSources.push(src);
  notifyPlaybackState(true);
  setVadBadge("Agent Speaking", "agent-speaking");

  src.onended = () => {
    scheduledSources = scheduledSources.filter((s) => s !== src);
    if (scheduledSources.length === 0) {
      notifyPlaybackState(false);
      setVadBadge(micActive ? "Listening (16kHz)" : "Voice Stream Ready", "listening");
    }
  };
}

function downsampleFloat32ToInt16(float32Buf, inputRate, targetRate = 16000) {
  if (inputRate === targetRate) {
    const out = new Int16Array(float32Buf.length);
    for (let i = 0; i < float32Buf.length; i++) {
      const s = Math.max(-1, Math.min(1, float32Buf[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = inputRate / targetRate;
  const newLength = Math.round(float32Buf.length / ratio);
  const result = new Int16Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < float32Buf.length; i++) {
      accum += float32Buf[i];
      count++;
    }
    const sample = count > 0 ? accum / count : 0;
    const clamped = Math.max(-1, Math.min(1, sample));
    result[offsetResult] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return result;
}

function startBrowserSpeechRecognitionIfMock() {
  stopBrowserSpeechRecognition();
  if (
    !browserSpeechToggle.checked ||
    !voiceConfig ||
    voiceConfig.stt_provider !== "mock"
  ) {
    return false;
  }
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) return false;

  const rec = new SpeechRec();
  rec.lang = langSelect.value === "en" ? "en-US" : "ar-EG";
  rec.continuous = true;
  rec.interimResults = true;

  rec.onresult = (event) => {
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const res = event.results[i];
      const transcript = res[0].transcript.trim();
      if (res.isFinal && transcript) {
        livePartial.hidden = true;
        if (voiceWs && voiceWs.readyState === WebSocket.OPEN) {
          voiceWs.send(
            JSON.stringify({
              type: "speech_transcript",
              text: transcript,
            }),
          );
        }
      } else if (transcript) {
        interim += `${transcript} `;
        if (agentPlaybackActive) {
          triggerClientBargeIn();
        }
      }
    }
    if (interim.trim()) {
      livePartial.hidden = false;
      livePartial.dir = isArabic(interim) ? "rtl" : "ltr";
      livePartial.textContent = `Listening: ${interim.trim()}...`;
    }
  };

  rec.onerror = () => {};
  rec.onend = () => {
    if (micActive && browserRecognition === rec) {
      try {
        rec.start();
      } catch (_) {}
    }
  };

  try {
    rec.start();
    browserRecognition = rec;
    return true;
  } catch (_) {
    return false;
  }
}

function stopBrowserSpeechRecognition() {
  if (browserRecognition) {
    const rec = browserRecognition;
    browserRecognition = null;
    try {
      rec.onend = null;
      rec.stop();
    } catch (_) {}
  }
}

function ensureVoiceWebSocket({ greetingTts = true } = {}) {
  if (voiceWs && voiceWs.readyState === WebSocket.OPEN) {
    return Promise.resolve(voiceWs);
  }

  return new Promise((resolve, reject) => {
    if (voiceWs) {
      try {
        voiceWs.close();
      } catch (_) {}
    }
    chatStream.innerHTML = "";
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const lang = encodeURIComponent(langSelect.value);
    const wsUrl = `${proto}//${window.location.host}/ws/voice?lang=${lang}&greeting_tts=${greetingTts}`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    voiceWs = ws;

    ws.onopen = () => {
      ensurePlaybackContext(voiceConfig?.sample_rate || 16000);
      setVadBadge(micActive ? "Listening (16kHz)" : "Voice Stream Ready", "listening");
      resolve(ws);
    };

    ws.onerror = (err) => {
      setVadBadge("WS Error", "barge-in");
      reject(err);
    };

    ws.onclose = () => {
      if (voiceWs === ws) {
        voiceWs = null;
      }
      if (!micActive && !activeWaCallId) {
        setVadBadge("Text Mode");
      }
    };

    ws.onmessage = async (evt) => {
      if (evt.data instanceof ArrayBuffer) {
        enqueuePcm16AudioChunk(evt.data, voiceConfig?.sample_rate || 16000);
        return;
      }

      let msg;
      try {
        msg = JSON.parse(evt.data);
      } catch (_) {
        return;
      }

      if (msg.type === "session_started") {
        currentSessionId = msg.session_id;
        sessionMeta.textContent = `Voice ${msg.session_id} · ${msg.order_number}`;
        appendMessage("assistant", msg.greeting);
        if (shouldUseBrowserTtsFallback() && greetingTts) {
          speakWithBrowserSynthesis(msg.greeting, msg.language);
        }
        const stateRes = await fetch(`/api/chat/sessions/${encodeURIComponent(currentSessionId)}`);
        if (stateRes.ok) {
          const stateData = await stateRes.json();
          renderOrder(stateData.order);
        }
      } else if (msg.type === "vad_state") {
        if (msg.state === "speaking") {
          setVadBadge("Customer Speaking", "speaking");
        } else if (!agentPlaybackActive) {
          setVadBadge(micActive ? "Listening (16kHz)" : "Voice Stream Ready", "listening");
        }
      } else if (msg.type === "transcript_partial") {
        livePartial.hidden = false;
        livePartial.dir = isArabic(msg.text) ? "rtl" : "ltr";
        livePartial.textContent = `Live STT: ${msg.text}...`;
      } else if (msg.type === "transcript_final") {
        livePartial.hidden = true;
        appendMessage("user", msg.text, [], `STT ${Math.round(msg.stt_ms)}ms`);
      } else if (msg.type === "agent_reply") {
        appendMessage(
          "assistant",
          msg.text,
          msg.tool_calls_executed || [],
          `LLM ${Math.round(msg.llm_ms)}ms`,
        );
        renderOrder(msg.order);
        loadKitchen();
      } else if (msg.type === "tts_start") {
        if (msg.turn_id > 0 && shouldUseBrowserTtsFallback()) {
          speakWithBrowserSynthesis(msg.text, msg.language);
        }
      } else if (msg.type === "barge_in") {
        stopAllAgentAudio();
        setVadBadge(`Barge-In (${msg.stop_latency_ms}ms)`, "barge-in");
        appendSystemEvent(
          `⚡ Interrupted agent speech (barge-in stop: ${msg.stop_latency_ms} ms)`,
        );
      } else if (msg.type === "latency") {
        latestLatencySummary = msg.summary || latestLatencySummary;
        updateTelemetryBar(msg.turn, latestLatencySummary);
        renderVoiceLatencyTab();
      } else if (msg.type === "error") {
        appendSystemEvent(`Voice error: ${msg.message}`);
      }
    };
  });
}

function triggerClientBargeIn() {
  stopAllAgentAudio();
  if (voiceWs && voiceWs.readyState === WebSocket.OPEN) {
    voiceWs.send(JSON.stringify({ type: "barge_in" }));
  }
}

async function startLiveMicrophoneCall() {
  await stopWhatsAppWebRTCCall(true);
  ensurePlaybackContext(voiceConfig?.sample_rate || 16000);
  await ensureVoiceWebSocket({ greetingTts: true });

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    appendSystemEvent(
      "Browser microphone unavailable — use 'Stream Spoken Turn' to test the 16kHz voice pipeline.",
    );
    return;
  }

  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });
  } catch (err) {
    appendSystemEvent(
      `Mic permission declined (${err.message}). Voice WebSocket is connected — use 'Stream Spoken Turn'.`,
    );
    return;
  }

  micActive = true;
  voiceCallBtn.textContent = "End WS Call";
  voiceCallBtn.classList.add("btn-live-active");
  setVadBadge("Listening (16kHz)", "listening");

  const browserSttActive = startBrowserSpeechRecognitionIfMock();

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  captureCtx = new AudioCtx();
  const source = captureCtx.createMediaStreamSource(micStream);
  const processor = captureCtx.createScriptProcessor(1024, 1, 1);
  captureProcessor = processor;

  processor.onaudioprocess = (e) => {
    if (!micActive) return;
    const input = e.inputBuffer.getChannelData(0);

    let sumSq = 0;
    for (let i = 0; i < input.length; i++) {
      sumSq += input[i] * input[i];
    }
    const rmsFloat = Math.sqrt(sumSq / input.length);
    const pct = Math.min(100, Math.round(rmsFloat * 420));
    micMeterFill.style.width = `${pct}%`;

    if (browserSttActive && agentPlaybackActive && rmsFloat > 0.045) {
      triggerClientBargeIn();
    }

    if (!browserSttActive && voiceWs && voiceWs.readyState === WebSocket.OPEN) {
      const pcm16 = downsampleFloat32ToInt16(
        input,
        captureCtx.sampleRate,
        voiceConfig?.sample_rate || 16000,
      );
      voiceWs.send(pcm16.buffer);
    }
  };

  source.connect(processor);
  processor.connect(captureCtx.destination);
}

function stopLiveMicrophoneCall() {
  micActive = false;
  stopBrowserSpeechRecognition();
  stopAllAgentAudio();

  if (captureProcessor) {
    try {
      captureProcessor.disconnect();
    } catch (_) {}
    captureProcessor = null;
  }
  if (captureCtx) {
    captureCtx.close().catch(() => {});
    captureCtx = null;
  }
  if (micStream) {
    for (const track of micStream.getTracks()) {
      track.stop();
    }
    micStream = null;
  }
  if (voiceWs) {
    try {
      voiceWs.close();
    } catch (_) {}
    voiceWs = null;
  }

  micMeterFill.style.width = "0%";
  livePartial.hidden = true;
  voiceCallBtn.textContent = "WS Mic Call";
  voiceCallBtn.classList.remove("btn-live-active");
  if (!activeWaCallId) {
    setVadBadge("Text Mode");
  }
}

async function streamSimulatedSpokenTurn(text) {
  const phrase = (
    text ||
    chatInput.value.trim() ||
    "عندكم شاورما فراخ أو ريش ضاني؟"
  ).trim();
  chatInput.value = "";

  // If a WhatsApp WebRTC call is active, inject into the active WebRTC call!
  if (activeWaCallId) {
    micMeterFill.style.width = "72%";
    setTimeout(() => {
      micMeterFill.style.width = "0%";
    }, 500);
    const res = await fetch(
      `/api/whatsapp/simulate/utterance/${encodeURIComponent(activeWaCallId)}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: phrase }),
      },
    );
    if (res.ok) {
      await syncActiveWhatsAppCallState();
      await loadKitchen();
    }
    return;
  }

  ensurePlaybackContext(voiceConfig?.sample_rate || 16000);
  const ws = await ensureVoiceWebSocket({ greetingTts: false });

  micMeterFill.style.width = "68%";
  setTimeout(() => {
    if (!micActive) micMeterFill.style.width = "0%";
  }, 550);

  ws.send(
    JSON.stringify({
      type: "simulate_utterance",
      text: phrase,
      realtime: true,
    }),
  );
}

async function runMidSpeechBargeInDemo(interruptPhrase) {
  await stopWhatsAppWebRTCCall(true);
  ensurePlaybackContext(voiceConfig?.sample_rate || 16000);
  const ws = await ensureVoiceWebSocket({ greetingTts: false });

  ws.send(
    JSON.stringify({
      type: "simulate_utterance",
      text: "عندكم ريش ضاني؟",
      realtime: false,
    }),
  );

  setTimeout(() => {
    micMeterFill.style.width = "85%";
    ws.send(
      JSON.stringify({
        type: "simulate_utterance",
        text: interruptPhrase || "ثانية واحدة! عندكم كفتة مشوية؟",
        realtime: false,
      }),
    );
    setTimeout(() => {
      if (!micActive) micMeterFill.style.width = "0%";
    }, 500);
  }, 260);
}

function updateTelemetryBar(turn, summary) {
  if (!turn) return;
  telemetryStrip.innerHTML = `
    <span>STT: <strong>${Math.round(turn.stt_ms)}ms</strong></span>
    <span>LLM: <strong>${Math.round(turn.llm_ms)}ms</strong></span>
    <span>TTS TTFB: <strong>${Math.round(turn.tts_ttfb_ms)}ms</strong></span>
    <span>E2E 1st Audio: <strong>${Math.round(turn.response_first_audio_ms)}ms</strong></span>
    <span>Barge-Ins: <strong>${summary.barge_in_count || 0}</strong></span>
  `;
}

async function loadWhatsAppTab() {
  const [cfgRes, callsRes] = await Promise.all([
    fetch("/api/whatsapp/config"),
    fetch("/api/whatsapp/calls"),
  ]);
  whatsappConfig = await cfgRes.json();
  const snap = await callsRes.json();

  const webhookUrl = `${window.location.origin}/api/whatsapp/webhook`;

  const activeHtml =
    snap.active_calls.length > 0
      ? snap.active_calls
          .map(
            (c) => `
            <div class="receipt-block">
              <div class="receipt-row">
                <strong>${escapeHtml(c.call_id)}</strong>
                <span class="badge badge-confirmed">${escapeHtml(c.webrtc.connection_state)}</span>
              </div>
              <div class="muted">Caller: ${escapeHtml(c.caller_name || "WhatsApp User")} (${escapeHtml(c.caller_id)}) · ${escapeHtml(c.order_number)}</div>
              <div class="receipt-row">
                <span class="muted">Opus RTP Frames (In / Out)</span>
                <span>${c.webrtc.inbound_frames} / ${c.webrtc.outbound_frames}</span>
              </div>
              <div class="receipt-row">
                <span class="muted">Duration</span>
                <span>${c.duration_seconds}s</span>
              </div>
              <button class="btn btn-warn wa-hangup-btn" type="button" data-call-id="${escapeHtml(c.call_id)}">
                Terminate Call
              </button>
            </div>
          `,
          )
          .join("")
      : '<p class="muted">No active WhatsApp WebRTC calls. Click "WhatsApp WebRTC Call" above to test!</p>';

  const actionsHtml =
    snap.recent_signaling_actions.length > 0
      ? snap.recent_signaling_actions
          .slice(0, 12)
          .map(
            (a) => `
            <div class="receipt-row">
              <span><strong>${escapeHtml(a.action)}</strong> · <span class="muted">${escapeHtml(a.target_id.slice(0, 22))}</span></span>
              <span class="badge ${a.ok ? "badge-confirmed" : "badge-cancelled"}">${escapeHtml(a.mode)} ${a.status_code}</span>
            </div>
          `,
          )
          .join("")
      : '<p class="muted">No Graph API signaling events yet.</p>';

  tabWhatsapp.innerHTML = `
    <div class="receipt-block">
      <div class="receipt-row">
        <span class="muted">Signaling Mode</span>
        <span class="badge ${whatsappConfig.live_configured ? "badge-confirmed" : "badge-draft"}">
          ${whatsappConfig.live_configured ? "LIVE META GRAPH API" : "DRY-RUN SIMULATOR"}
        </span>
      </div>
      <div class="receipt-row">
        <span class="muted">WebRTC Media Engine</span>
        <span>${escapeHtml(whatsappConfig.webrtc_engine)} (Opus 48kHz ↔ PCM 16kHz)</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Graph API Version</span>
        <span>${escapeHtml(whatsappConfig.graph_api_version)}</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Webhook Callback URL</span>
        <span style="font-size:0.76rem;font-family:monospace;">${escapeHtml(webhookUrl)}</span>
      </div>
    </div>

    <h3>Active WhatsApp Calls (${snap.active_count})</h3>
    ${activeHtml}

    <h3>Meta Graph API Signaling Log</h3>
    <div class="receipt-block">
      ${actionsHtml}
    </div>
  `;

  for (const btn of tabWhatsapp.querySelectorAll(".wa-hangup-btn")) {
    btn.addEventListener("click", async () => {
      const cid = btn.dataset.callId;
      if (cid === activeWaCallId) {
        await stopWhatsAppWebRTCCall(true);
      } else {
        await fetch(`/api/whatsapp/calls/${encodeURIComponent(cid)}/terminate`, {
          method: "POST",
        });
        await loadWhatsAppTab();
      }
    });
  }
}

function renderVoiceLatencyTab() {
  const s = latestLatencySummary;
  const cfg = voiceConfig || {};
  const turnsHtml =
    s.turns && s.turns.length > 0
      ? s.turns
          .slice()
          .reverse()
          .map(
            (t) => `
            <div class="receipt-block">
              <div class="receipt-row">
                <strong>Turn #${t.turn_index} (${escapeHtml(t.language.toUpperCase())})</strong>
                ${
                  t.interrupted_by_barge_in
                    ? `<span class="badge badge-cancelled">Barge-In (${t.barge_in_stop_ms ?? 0}ms)</span>`
                    : `<span class="badge badge-confirmed">${Math.round(t.response_first_audio_ms)} ms E2E</span>`
                }
              </div>
              <div class="muted" dir="${isArabic(t.transcript) ? "rtl" : "ltr"}">"${escapeHtml(t.transcript)}"</div>
              <div class="receipt-row">
                <span class="muted">VAD Speech / Endpoint</span>
                <span>${Math.round(t.vad_speech_ms)}ms / ${Math.round(t.vad_endpointing_ms)}ms</span>
              </div>
              <div class="receipt-row">
                <span class="muted">STT → LLM → TTS TTFB</span>
                <span>${Math.round(t.stt_ms)}ms → ${Math.round(t.llm_ms)}ms → ${Math.round(t.tts_ttfb_ms)}ms</span>
              </div>
              <div class="receipt-row">
                <span class="muted">Mouth-to-Ear (incl. VAD silence)</span>
                <strong>${Math.round(t.mouth_to_ear_est_ms)} ms</strong>
              </div>
            </div>
          `,
          )
          .join("")
      : '<p class="muted">No voice turns measured yet. Click "WhatsApp WebRTC Call", "WS Mic Call", or "Stream Spoken Turn".</p>';

  tabVoice.innerHTML = `
    <div class="stat-grid">
      <div class="stat-card">
        <div class="stat-label">P50 E2E First Audio</div>
        <div class="stat-value">${Math.round(s.p50_response_first_audio_ms || 0)} ms</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">P95 E2E First Audio</div>
        <div class="stat-value">${Math.round(s.p95_response_first_audio_ms || 0)} ms</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Avg STT / TTS TTFB</div>
        <div class="stat-value">${Math.round(s.avg_stt_ms || 0)} / ${Math.round(s.avg_tts_ttfb_ms || 0)} ms</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Barge-Ins (Avg Stop)</div>
        <div class="stat-value">${s.barge_in_count || 0} (${Math.round(s.avg_barge_in_stop_ms || 0)} ms)</div>
      </div>
    </div>

    <div class="receipt-block">
      <div class="receipt-row">
        <span class="muted">Audio Stream Format</span>
        <span>${cfg.sample_rate || 16000} Hz · ${escapeHtml(cfg.audio_format || "pcm_s16le")} · ${cfg.frame_ms || 20}ms frames</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Active STT / TTS</span>
        <span>${escapeHtml(cfg.stt_provider || "mock")} / ${escapeHtml(cfg.tts_provider || "mock")}</span>
      </div>
      <div class="receipt-row">
        <span class="muted">VAD Silence Hangover / Barge-In</span>
        <span>${cfg.vad?.max_silence_ms || 560}ms / ${cfg.vad?.barge_in_min_speech_ms || 120}ms</span>
      </div>
    </div>

    <h3>Voice Turn Telemetry</h3>
    ${turnsHtml}
  `;
}

function renderOrder(order) {
  if (!order) {
    tabOrder.innerHTML = '<p class="muted">No active order.</p>';
    return;
  }

  const badgeClass =
    order.status === "confirmed"
      ? "badge-confirmed"
      : order.status === "cancelled"
        ? "badge-cancelled"
        : "badge-draft";

  const itemsHtml =
    order.items && order.items.length > 0
      ? order.items
          .map(
            (it) => `
          <div class="receipt-row">
            <div>
              <strong>${it.quantity}x ${escapeHtml(it.name_en)}</strong>
              <div class="muted">${escapeHtml(it.name_ar)}${it.size_label ? ` · ${escapeHtml(it.size_label)}` : ""}</div>
              ${it.options && it.options.length ? `<div class="muted">+ ${escapeHtml(it.options.join(", "))}</div>` : ""}
            </div>
            <strong>${it.line_total} ${escapeHtml(order.currency)}</strong>
          </div>
        `,
          )
          .join("")
      : '<p class="muted">No items added yet.</p>';

  const missingHtml =
    order.missing_fields && order.missing_fields.length > 0 && order.status === "draft"
      ? `<div class="receipt-block">
           <div class="muted"><strong>Still needed before confirmation:</strong> ${escapeHtml(order.missing_fields.join(", "))}</div>
         </div>`
      : "";

  tabOrder.innerHTML = `
    <div class="receipt-block">
      <div class="receipt-row">
        <strong>${escapeHtml(order.order_number)}</strong>
        <span class="badge ${badgeClass}">${escapeHtml(order.status)}</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Type</span>
        <span>${escapeHtml(order.order_type || "unset")}</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Customer</span>
        <span>${escapeHtml(order.customer_name || "unset")} · ${escapeHtml(order.customer_phone || "unset")}</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Address / Zone</span>
        <span>${escapeHtml(order.delivery_address || "unset")}${order.delivery_zone ? ` (${escapeHtml(order.delivery_zone)})` : ""}</span>
      </div>
    </div>

    <div class="receipt-block">
      ${itemsHtml}
    </div>

    <div class="receipt-block">
      <div class="receipt-row">
        <span class="muted">Subtotal</span>
        <span>${order.subtotal} ${escapeHtml(order.currency)}</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Delivery fee</span>
        <span>${order.delivery_fee} ${escapeHtml(order.currency)}</span>
      </div>
      <div class="receipt-row receipt-total">
        <span>Total</span>
        <span>${order.total} ${escapeHtml(order.currency)}</span>
      </div>
    </div>
    ${missingHtml}
  `;
}

async function loadMenu() {
  const res = await fetch("/api/menu");
  const data = await res.json();
  const currency = data.restaurant.currency;

  tabMenu.innerHTML = data.categories
    .map(
      (cat) => `
      <div class="menu-cat">
        <h3>${escapeHtml(cat.name_en)} · ${escapeHtml(cat.name_ar)}</h3>
        ${cat.items
          .map(
            (it) => `
            <div class="menu-item-row">
              <div>
                <strong>${escapeHtml(it.name_en)}</strong>
                <div class="muted">${escapeHtml(it.name_ar)} · from ${it.base_price} ${escapeHtml(currency)}</div>
              </div>
              <button
                class="toggle-btn ${it.available ? "" : "off"}"
                type="button"
                data-sku="${escapeHtml(it.sku)}"
                data-available="${it.available}"
              >
                ${it.available ? "Available" : "Unavailable"}
              </button>
            </div>
          `,
          )
          .join("")}
      </div>
    `,
    )
    .join("");

  for (const btn of tabMenu.querySelectorAll(".toggle-btn")) {
    btn.addEventListener("click", async () => {
      const sku = btn.dataset.sku;
      const nextAvail = btn.dataset.available !== "true";
      await fetch(`/api/menu/items/${encodeURIComponent(sku)}/availability`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ available: nextAvail }),
      });
      await loadMenu();
    });
  }
}

async function loadKitchen() {
  const [ordersRes, escRes] = await Promise.all([fetch("/api/orders"), fetch("/api/escalations")]);
  const ordersData = await ordersRes.json();
  const escData = await escRes.json();

  const ordersHtml =
    ordersData.orders.length > 0
      ? ordersData.orders
          .slice(0, 10)
          .map(
            (o) => `
            <div class="receipt-block">
              <div class="receipt-row">
                <strong>${escapeHtml(o.order_number)}</strong>
                <span class="badge ${o.status === "confirmed" ? "badge-confirmed" : o.status === "cancelled" ? "badge-cancelled" : "badge-draft"}">${escapeHtml(o.status)}</span>
              </div>
              <div class="muted">${escapeHtml(o.customer_name || "Guest")} · ${escapeHtml(o.order_type || "unset")} · ${o.total} ${escapeHtml(o.currency)}</div>
            </div>
          `,
          )
          .join("")
      : '<p class="muted">No orders recorded yet.</p>';

  const escHtml =
    escData.escalations.length > 0
      ? escData.escalations
          .map(
            (e) => `
            <div class="receipt-block">
              <strong>Escalation: ${escapeHtml(e.reason)}</strong>
              <div class="muted">${escapeHtml(e.summary)}</div>
            </div>
          `,
          )
          .join("")
      : '<p class="muted">No staff callbacks logged.</p>';

  tabKitchen.innerHTML = `
    <h3>Recent Orders</h3>
    ${ordersHtml}
    <h3>Staff Callback Requests</h3>
    ${escHtml}
  `;
}

async function startNewSession() {
  stopLiveMicrophoneCall();
  await stopWhatsAppWebRTCCall(true);
  chatStream.innerHTML = "";
  latestLatencySummary = {
    turn_count: 0,
    barge_in_count: 0,
    turns: [],
  };
  renderVoiceLatencyTab();

  const lang = langSelect.value;
  const res = await fetch("/api/chat/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ language: lang, caller_phone: "+201000000000" }),
  });
  const data = await res.json();
  currentSessionId = data.session_id;
  sessionMeta.textContent = `Session ${data.session_id} · ${data.order_number}`;
  appendMessage("assistant", data.greeting);

  const stateRes = await fetch(`/api/chat/sessions/${encodeURIComponent(currentSessionId)}`);
  const stateData = await stateRes.json();
  renderOrder(stateData.order);
  await loadKitchen();
}

async function sendMessage(text) {
  if (!text.trim() || isSending) return;

  if (activeWaCallId || (voiceWs && voiceWs.readyState === WebSocket.OPEN)) {
    await streamSimulatedSpokenTurn(text);
    return;
  }

  if (!currentSessionId) return;
  isSending = true;
  sendBtn.disabled = true;
  appendMessage("user", text);

  const typing = document.createElement("div");
  typing.className = "typing-dots";
  typing.textContent = "Agent is thinking...";
  chatStream.appendChild(typing);
  chatStream.scrollTop = chatStream.scrollHeight;

  try {
    const res = await fetch(`/api/chat/sessions/${encodeURIComponent(currentSessionId)}/message`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    });
    typing.remove();
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Request failed" }));
      appendMessage("assistant", `Error: ${err.detail || res.statusText}`);
      return;
    }
    const data = await res.json();
    appendMessage("assistant", data.reply, data.tool_calls_executed || []);
    renderOrder(data.order);
    await loadKitchen();
  } catch (err) {
    typing.remove();
    appendMessage("assistant", `Network error: ${err.message}`);
  } finally {
    isSending = false;
    sendBtn.disabled = false;
    chatInput.focus();
  }
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = chatInput.value.trim();
  if (!text) return;
  chatInput.value = "";
  await sendMessage(text);
});

waWebrtcBtn.addEventListener("click", async () => {
  if (activeWaCallId) {
    await stopWhatsAppWebRTCCall(true);
  } else {
    await startWhatsAppWebRTCCall();
  }
});

voiceCallBtn.addEventListener("click", async () => {
  if (micActive || (voiceWs && voiceWs.readyState === WebSocket.OPEN)) {
    stopLiveMicrophoneCall();
  } else {
    await startLiveMicrophoneCall();
  }
});

simVoiceBtn.addEventListener("click", async () => {
  await streamSimulatedSpokenTurn(chatInput.value.trim());
});

bargeInBtn.addEventListener("click", () => {
  triggerClientBargeIn();
});

newCallBtn.addEventListener("click", startNewSession);

for (const chip of document.querySelectorAll(".chip-btn")) {
  chip.addEventListener("click", async () => {
    if (chip.dataset.barge) {
      await runMidSpeechBargeInDemo(chip.dataset.barge);
      return;
    }
    chatInput.value = chip.dataset.prompt || "";
    chatInput.focus();
  });
}

for (const tabBtn of document.querySelectorAll(".tab-btn")) {
  tabBtn.addEventListener("click", async () => {
    for (const b of document.querySelectorAll(".tab-btn")) {
      b.classList.remove("active");
    }
    tabBtn.classList.add("active");
    const target = tabBtn.dataset.tab;
    tabOrder.hidden = target !== "order";
    tabWhatsapp.hidden = target !== "whatsapp";
    tabVoice.hidden = target !== "voice";
    tabMenu.hidden = target !== "menu";
    tabKitchen.hidden = target !== "kitchen";
    if (target === "whatsapp") await loadWhatsAppTab();
    if (target === "voice") renderVoiceLatencyTab();
    if (target === "menu") await loadMenu();
    if (target === "kitchen") await loadKitchen();
  });
}

async function init() {
  const [healthRes, voiceCfgRes] = await Promise.all([
    fetch("/health"),
    fetch("/api/voice/config"),
  ]);
  const health = await healthRes.json();
  voiceConfig = await voiceCfgRes.json();
  providerPill.textContent = `LLM: ${health.llm_provider} · STT: ${voiceConfig.stt_provider} · TTS: ${voiceConfig.tts_provider} · WA: ${health.whatsapp_signaling}`;
  renderVoiceLatencyTab();
  await Promise.all([startNewSession(), loadMenu(), loadWhatsAppTab()]);
}

init();
