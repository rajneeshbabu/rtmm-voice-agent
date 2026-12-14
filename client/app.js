// Browser client: webcam + mic -> WebSocket; assistant audio <- WebSocket.
// Ingestion, rendering and playback are decoupled: worklets run on the audio
// thread, frames are captured on a timer with client-side backpressure, and the
// socket handler only routes messages.
//
// Extra: a typed-question box (same VLM/TTS pipeline, no VAD).
(() => {
  const AUDIO_IN = 1, VIDEO_IN = 2, AUDIO_OUT = 3, HDR = 13;
  const $ = (id) => document.getElementById(id);
  const nowMs = () => performance.timeOrigin + performance.now();

  let ws, ctx, stream, capNode, playNode, micSrc, videoTimer, pingTimer;
  let aSeq = 0, vSeq = 0, outRate = 16000;
  const dead = new Set();          // cancelled turn ids: their late packets are dropped
  const firstAudio = {};           // turn_id -> client ms of first packet
  const ttfabs = [];
  let agentTurn = null, duckTimer = null, loudRun = 0, speakers = false;
  const params = new URLSearchParams(location.search);

  // UI state (also read by demo/browser_check.py through window.__rtmm)
  const view = { lines: [], partial: '', last: null, p50: null, barge: null, kf: '', vlm: '',
                 seen: null, status: 'idle', textTtfab: null };

  function pack(kind, seq, payload, tsOffset = 0) {
    const b = new Uint8Array(HDR + payload.byteLength);
    const dv = new DataView(b.buffer);
    dv.setUint8(0, kind); dv.setUint32(1, seq >>> 0, true); dv.setFloat64(5, nowMs() - tsOffset, true);
    b.set(new Uint8Array(payload), HDR);
    return b.buffer;
  }

  function log(cls, who, text, extra = '') {
    const d = document.createElement('div');
    d.className = 'msg ' + cls;
    d.innerHTML = (who ? `<div class="who">${who}</div>` : '') + `<div class="t"></div>${extra}`;
    d.querySelector('.t').textContent = text;
    $('log').appendChild(d); $('log').scrollTop = 1e9;
    if (cls !== 'sys') view.lines.push({ who, text, el: d });
    if (view.lines.length > 30) view.lines.shift();
    return d;
  }

  function setTile(id, ms, good = 500, warn = 800) {
    const el = $(id);
    el.textContent = ms == null ? '–' : `${Math.round(ms)} ms`;
    el.className = 'v ' + (ms == null ? '' : ms < good ? 'good' : ms < warn ? 'warn' : 'bad');
  }

  function drawBreakdown(b) {
    const parts = [
      ['endpoint', b.endpoint_wait, '#5b9dff'],
      ['VLM 1st token', (b.llm_first_token_rel_eou ?? 0), '#b48cff'],
      ['1st clause', (b.first_chunk_ready_rel_eou ?? 0) - (b.llm_first_token_rel_eou ?? 0), '#ffb84d'],
      ['TTS', (b.first_tts_done_rel_eou ?? 0) - (b.first_chunk_ready_rel_eou ?? 0), '#3ecf8e'],
    ].filter(p => p[1] > 1);
    $('breakdown').innerHTML = parts.map(([n, v, c]) =>
      `<div style="flex:${v};background:${c}" title="${n} ${Math.round(v)} ms">${n} ${Math.round(v)}</div>`).join('');
  }

  function setStatus(s) {
    view.status = s;
    const map = { listening: ['listening', 'badge live'], speaking: ['speaking', 'badge talk'],
                  thinking: ['thinking…', 'badge think'],
                  interrupted: ['interrupted', 'badge'], idle: ['agent idle', 'badge'] };
    if (s === 'listening') { $('vadBadge').textContent = 'listening'; $('vadBadge').className = 'badge live'; }
    else if (map[s]) { $('agentBadge').textContent = map[s][0]; $('agentBadge').className = map[s][1]; }
  }

  // ------------------------------------------------------------------ server events
  let agentEl = null;
  const textSent = {};             // text queries: send time, matched to the next turn
  let pendingText = null;
  function onEvent(ev) {
    switch (ev.type) {
      case 'hello':
        outRate = ev.audio_out_rate; view.vlm = ev.llm;
        log('sys', '', `connected · session ${ev.session} · VLM: ${ev.llm}`); break;
      case 'speech_start': setStatus('listening'); break;
      case 'transcript_partial': $('partial').textContent = ev.text; view.partial = ev.text; break;
      case 'transcript_final':
        $('partial').textContent = ''; view.partial = '';
        $('vadBadge').textContent = 'mic idle'; $('vadBadge').className = 'badge';
        if (ev.text) { log('user', ev.mode === 'text' ? 'you · typed' : 'you', ev.text); setStatus('thinking'); }
        break;
      case 'turn_start':
        if (pendingText) { textSent[ev.turn_id] = pendingText; pendingText = null; }
        if (ev.images && ev.images.length) {
          $('seen').innerHTML = ev.images.map(im =>
            `<figure><img src="data:image/jpeg;base64,${im.b64}"><figcaption>${im.reason}</figcaption></figure>`).join('');
          const img = new Image(); img.src = 'data:image/jpeg;base64,' + ev.images.at(-1).b64; view.seen = img;
        }
        break;
      case 'assistant_chunk':
        if (agentTurn !== ev.turn_id) { agentTurn = ev.turn_id; agentEl = log('agent', 'agent', ''); }
        agentEl.querySelector('.t').textContent += (agentEl.querySelector('.t').textContent ? ' ' : '') + ev.text;
        view.lines.at(-1).text = agentEl.querySelector('.t').textContent;
        setStatus('speaking'); break;
      case 'interrupt':
        dead.add(ev.turn_id);
        playNode && playNode.port.postMessage({ type: 'flush' });
        playNode && playNode.port.postMessage({ type: 'gain', value: 1 });
        if (ev.onset_client_ts) {
          // onset time is on this client's clock (server maps it from our packet stamps)
          const ms = nowMs() - ev.onset_client_ts;
          setTile('mBarge', ms, 150, 300); view.barge = ms;
          send({ type: 'client_metrics', turn_id: ev.turn_id, metrics: { bargein: { client_ms: ms } } });
        }
        if (agentEl) { agentEl.insertAdjacentHTML('beforeend', '<div class="cut">× interrupted</div>');
                       if (view.lines.length) view.lines.at(-1).cut = true; }
        setStatus('interrupted'); break;
      case 'turn_cancelled': log('sys', '', 'you continued right after a pause: merged into one question'); break;
      case 'turn_metrics': {
        const fa = firstAudio[ev.turn_id];
        if (fa && ev.speech_end_client) {   // valid even if the turn was later interrupted
          const ms = fa - ev.speech_end_client;   // both on this client's clock
          if (ev.mode === 'text') {
            setTile('mTtfab', ms); view.textTtfab = ms; view.last = ms;
            $('mTtfabS').textContent = 'typed question → first audio';
          } else {
            ttfabs.push(ms);
            setTile('mTtfab', ms); view.last = ms;
            $('mTtfabS').textContent = 'speech end → first audio';
            const s = [...ttfabs].sort((a, b) => a - b);
            view.p50 = s[Math.floor(s.length / 2)];
            setTile('mP50', view.p50);
            $('mN').textContent = `${s.length} spoken turns`;
          }
          send({ type: 'client_metrics', turn_id: ev.turn_id, metrics: { ttfab_client_ms: ms } });
        }
        if (ev.breakdown_ms) drawBreakdown(ev.breakdown_ms);
        if (!ev.cancelled) setStatus('idle');
        break;
      }
      case 'barge_in': log('sys', '', `barge-in: server cancelled VLM+TTS ${ev.cancel_ms} ms after speech onset`); break;
      case 'keyframe': {
        const s = ev.stats;
        $('mKf').textContent = `${s.frames_in} → ${s.keyframes}`;
        $('mKfS').textContent = `${(100 * s.keyframe_rate).toFixed(1)}% fully processed · gate ${s.gate_ms_avg} ms`;
        view.kf = `${s.frames_in} frames → ${s.keyframes} keyframes (${(100 * s.keyframe_rate).toFixed(1)}%)`;
        const d = document.createElement('div');
        d.textContent = `${new Date(ev.client_ts).toLocaleTimeString()} ${ev.reason.padEnd(9)} Δ=${ev.score}`;
        $('kfLog').prepend(d); break;
      }
      case 'error': log('sys', '', `error in ${ev.where}: ${ev.error}`); break;
    }
  }

  function send(o) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(o)); }

  function onBinary(buf) {
    const dv = new DataView(buf);
    if (dv.getUint8(0) !== AUDIO_OUT) return;
    const turn = dv.getUint32(HDR, true);
    if (dead.has(turn)) return;
    if (!(turn in firstAudio)) firstAudio[turn] = nowMs();
    // header is 17 bytes (odd): copy the payload so the Int16 view is 2-byte aligned
    const i16 = new Int16Array(buf.slice(HDR + 4));
    const f32 = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
    playNode.port.postMessage({ type: 'push', pcm: f32.buffer }, [f32.buffer]);
  }

  // ------------------------------------------------------------------ typed questions
  function sendText(e) {
    e && e.preventDefault();
    const t = $('textIn').value.trim();
    if (!t || !ws || ws.readyState !== 1) return;
    const ts = nowMs();
    pendingText = ts;
    send({ type: 'text_query', text: t, ts });
    $('textIn').value = '';
  }

  // ------------------------------------------------------------------ speakers / echo guard
  function setSpeakers(on) {
    speakers = on;
    // on open speakers the agent's own voice reaches the mic: require stronger evidence
    // before treating mic activity as an interruption, and skip the local duck
    send({ type: 'config', echo_guard: on });
  }

  // ------------------------------------------------------------------ start / stop
  async function start() {
    $('start').disabled = true;
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      video: { width: 640, height: 480, frameRate: 30 },
    });
    $('cam').srcObject = stream;
    ctx = new AudioContext({ latencyHint: 'interactive' });
    await ctx.audioWorklet.addModule('/client/capture-worklet.js');
    await ctx.audioWorklet.addModule('/client/playback-worklet.js');

    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => { $('conn').classList.add('on'); $('stop').disabled = false;
                        $('textGo').disabled = false; if (speakers) setSpeakers(true); };
    ws.onclose = () => { $('conn').classList.remove('on'); log('sys', '', 'disconnected'); };
    ws.onmessage = (m) => typeof m.data === 'string' ? onEvent(JSON.parse(m.data)) : onBinary(m.data);
    await new Promise((r) => ws.addEventListener('open', r, { once: true }));

    playNode = new AudioWorkletNode(ctx, 'playback', { processorOptions: { srcRate: outRate } });
    playNode.connect(ctx.destination);
    micSrc = ctx.createMediaStreamSource(stream);
    capNode = new AudioWorkletNode(ctx, 'capture');
    micSrc.connect(capNode);
    capNode.port.onmessage = (e) => {
      if (ws.readyState !== 1) return;
      ws.send(pack(AUDIO_IN, aSeq++, e.data.pcm, 20));   // stamp = capture time of the chunk's first sample
      // optimistic local duck (headphones only): if the agent is talking and the mic gets
      // loud, lower playback at once; the server either confirms (interrupt) or we restore.
      const talking = view.status === 'speaking';
      loudRun = !speakers && talking && e.data.rms > 0.04 ? loudRun + 1 : 0;
      if (loudRun === 2) {
        playNode.port.postMessage({ type: 'gain', value: 0.25 });
        clearTimeout(duckTimer);
        duckTimer = setTimeout(() => playNode.port.postMessage({ type: 'gain', value: 1 }), 400);
      }
    };

    // video: timer-driven capture with client-side backpressure
    const canvas = document.createElement('canvas');
    canvas.width = 640; canvas.height = 480;
    const g = canvas.getContext('2d');
    const fps = +($('fps').value);
    let busy = false;
    videoTimer = setInterval(() => {
      if (busy || ws.readyState !== 1 || ws.bufferedAmount > 256 * 1024) return;   // drop, never queue
      busy = true;
      g.drawImage($('cam'), 0, 0, 640, 480);
      canvas.toBlob(async (b) => {
        if (b && ws.readyState === 1) ws.send(pack(VIDEO_IN, vSeq++, await b.arrayBuffer()));
        busy = false;
      }, 'image/jpeg', 0.7);
    }, 1000 / fps);
    pingTimer = setInterval(() => send({ type: 'ping', ts: nowMs() }), 5000);
  }

  function stop() {
    clearInterval(videoTimer); clearInterval(pingTimer);
    ws && ws.close(); stream && stream.getTracks().forEach(t => t.stop()); ctx && ctx.close();
    $('start').disabled = false; $('stop').disabled = true; $('textGo').disabled = true;
  }

  $('start').onclick = () => start().catch((e) => { log('sys', '', 'start failed: ' + e); $('start').disabled = false; });
  $('stop').onclick = stop;
  $('textForm').onsubmit = sendText;
  $('speakers').onchange = (e) => setSpeakers(e.target.checked);
  if (params.get('autostart')) start();
  window.__rtmm = { ttfabs, firstAudio, view, sendText: (t) => { $('textIn').value = t; sendText(); } };
})();
