import {datasetExamples} from './dataset-prompts.js';
import {consumeSSE, Reply, splitAnswer, previewDocument, withNewSeed, drawSeed} from './core.js';
import {renderMarkdown} from './markdown.js';
import {drawRateCurve} from './curve.js';
import {normalizeEndpoint, apiURL, authOptions, parseQuickSetup, messagesOptions, healthOptions, loadCredentials, saveCredentials, clearCredentials} from './endpoint.js';
import {QueueMonitor} from './queue.js';
import {checkConnection} from './connection.js';

const $ = id => document.getElementById(id);
const set = (id, text) => { $(id).textContent = text; };
const fmt = n => Number.isFinite(n) ? n.toLocaleString('en-US', {maximumFractionDigits: 0}) : '—';
const seconds = ms => Number.isFinite(ms) ? `${(ms / 1000).toFixed(2)} s` : '—';
const history = [];
const views = [];
const pendingImages = [];
const MAX_IMAGES = 8;
const MAX_IMAGE_BYTES = 12 * 1024 * 1024;
let config = null;
let ready = false;
let busy = false;
let checking = false;
let switching = false;
let runtimeLocked = false;
let controller = null;
let lastRequest = null;
let toastTimer;
let visionDemoActive = false;
let conversationId = newConversationId();
const endpointStorageKey = 'naivert-studio-endpoint';
const modelStorageKey = 'naivert-studio-model';
const localProxy = document.documentElement.dataset.localProxy || '';
let endpoint = '';
let model = 'naive-n0.5';
let auth = {};
const queueMonitor = new QueueMonitor(snapshot => {
  set('queue-count', snapshot.queued === null ? '—' : fmt(snapshot.queued));
  set('queue-detail', snapshot.detail);
});
endpoint = location.origin;
model = document.documentElement.dataset.model;
$('auth-type').value = 'none';
authFields();
$('endpoint-url').value = endpoint;
$('endpoint-url').readOnly = Boolean(localProxy);
$('endpoint-model').value = model;
$('endpoint-settings').open = !endpoint || Boolean(localProxy);
if (localProxy) {
  $('endpoint-help').textContent = `Local proxy forwards requests to ${endpoint}. Choose authentication and click Use endpoint. To change the upstream, restart the local server.`;
  $('auth-cookies').closest('label').hidden = true;
}

const examples = {
  tetris: 'Write a tetris',
  poster: 'Create a playful SVG poster for a small flower shop called Fresh Ideas. Use a warm cream background, oversized dark green lettering, orange flowers, and a charming hand-drawn feel. Make it a complete, polished composition in a single SVG code block.',
  app: 'Build a beautiful, working Pomodoro timer as one self-contained HTML file. Use a warm cream and terracotta palette, a large timer, start/pause/reset controls, and a short-break mode. Include all CSS and JavaScript inline; no external libraries or assets. Return the complete HTML in one code block.',
  explain: 'Create an interactive explanation of how a pendulum works as one self-contained HTML file. Include an animated pendulum and a length slider that changes its period, with a simple readable explanation. Use a restrained, editorial visual style. Include all CSS and JavaScript inline; no external libraries. Return the complete HTML in one code block.',
  vision: 'Inspect this benchmark snapshot image: list all four entries with their exact throughput numbers and bar colors, and verify whether the 2.05x badge matches the ratio between the top entry and Starter Baseline.',
};
const visionDemoFollowups = [
  'Compute the exact speedup and tok/s gain over Starter Baseline for every bar in a clean Markdown table.',
  'Which two entries are closest in throughput, and what is the percentage gap between them?',
  'Write a concise 2-sentence release highlight summarizing this chart.',
];
const genericImageFollowups = [
  'What smaller details or text in this image are easy to miss on first glance?',
  'Summarize the key visual elements in a structured bullet list.',
  'Describe the color palette and overall composition of the image.',
];

function buildVisionDemoImage() {
  const w = 960, h = 540;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  // Paper background
  ctx.fillStyle = '#fbfaf7';
  ctx.fillRect(0, 0, w, h);
  // Subtle frame
  ctx.strokeStyle = '#e4e0d8';
  ctx.lineWidth = 2;
  ctx.strokeRect(24, 24, w - 48, h - 48);
  // Header badge & title
  ctx.fillStyle = '#1557e6';
  ctx.font = '600 15px Inter, system-ui, sans-serif';
  ctx.fillText('ULTRAFAST-BENCH  ·  SINGLE-STREAM DECODE SNAPSHOT', 56, 76);
  ctx.fillStyle = '#111111';
  ctx.font = '600 32px Georgia, serif';
  ctx.fillText('Normalized Decode Throughput (3.5 tok/round)', 56, 118);
  // Speedup pill badge
  const bx = 708, by = 56, bw = 196, bh = 48;
  ctx.fillStyle = '#1557e6';
  ctx.beginPath();
  ctx.roundRect(bx, by, bw, bh, 24);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.font = '600 20px Inter, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('2.05x vs Starter', bx + bw / 2, by + 31);
  ctx.textAlign = 'left';
  // Divider
  ctx.strokeStyle = '#ece8e0';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(56, 146);
  ctx.lineTo(w - 56, 146);
  ctx.stroke();
  // Horizontal bars
  const rows = [
    {label: 'Gemini 4 Neon (24h)', value: 1144, color: '#1557e6', tag: 'Cobalt Blue'},
    {label: 'GPT-6.2 Sol', value: 1092, color: '#0f8a5f', tag: 'Emerald Green'},
    {label: 'Fable 5.2', value: 1018, color: '#d97706', tag: 'Amber Orange'},
    {label: 'Starter Baseline', value: 559, color: '#6b7280', tag: 'Slate Gray'},
  ];
  const maxVal = 1200;
  const startY = 184;
  const rowGap = 72;
  const barX = 290;
  const maxBarW = 470;
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const y = startY + i * rowGap;
    ctx.fillStyle = '#141414';
    ctx.font = '600 20px Inter, system-ui, sans-serif';
    ctx.fillText(r.label, 56, y + 26);
    // Track
    ctx.fillStyle = '#f0ede6';
    ctx.beginPath();
    ctx.roundRect(barX, y + 4, maxBarW, 30, 8);
    ctx.fill();
    // Bar fill
    const bwRow = Math.round((r.value / maxVal) * maxBarW);
    ctx.fillStyle = r.color;
    ctx.beginPath();
    ctx.roundRect(barX, y + 4, bwRow, 30, 8);
    ctx.fill();
    // Value
    ctx.fillStyle = '#111111';
    ctx.font = '700 20px monospace';
    ctx.fillText(`${r.value.toLocaleString('en-US')} tok/s`, barX + maxBarW + 18, y + 26);
  }
  // Footer
  ctx.fillStyle = '#6b675e';
  ctx.font = '500 14px Inter, system-ui, sans-serif';
  ctx.fillText('TP4 · Batch 1 · DeepSeek-V4.1-Flash · Follow-up turns reuse cached image KV (0 ms ViT)', 56, h - 48);
  const dataUrl = canvas.toDataURL('image/png');
  const base64 = dataUrl.slice(dataUrl.indexOf(',') + 1);
  return {
    name: 'ultrafast-bench-snapshot.png',
    mediaType: 'image/png',
    base64,
    dataUrl,
    bytes: Math.round(base64.length * 0.75),
  };
}

function buildVisionDemoImageDark() {
  const w = 960, h = 540;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  // Dark editorial background
  ctx.fillStyle = '#0f1115';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#272c36';
  ctx.lineWidth = 2;
  ctx.strokeRect(24, 24, w - 48, h - 48);
  // Header
  ctx.fillStyle = '#60a5fa';
  ctx.font = '600 15px Inter, system-ui, sans-serif';
  ctx.fillText('ULTRAFAST-BENCH STUDIO  ·  MULTIMODAL-ENABLED KV CACHE', 56, 76);
  ctx.fillStyle = '#f8fafc';
  ctx.font = '600 32px Georgia, serif';
  ctx.fillText('Dark-Mode Vision Prefix Cache Card', 56, 118);
  // Badge
  const bx = 684, by = 56, bw = 220, bh = 48;
  ctx.fillStyle = '#0f8a5f';
  ctx.beginPath();
  ctx.roundRect(bx, by, bw, bh, 24);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.font = '600 19px Inter, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('0.0 ms Cached ViT', bx + bw / 2, by + 31);
  ctx.textAlign = 'left';
  // 3 KPI boxes
  const cards = [
    {k: 'WARM PREFILL', v: '38.7 ms', sub: 'Segmented CUDA Graph', c: '#60a5fa'},
    {k: 'CACHED IMAGE KV', v: '100% Hit', sub: 'SHA-256 Span Keys', c: '#34d399'},
    {k: 'STREAMED DECODE', v: '1,394 tok/s', sub: 'TP4 · Batch 1 Greedy', c: '#fbbf24'},
  ];
  const cw = 266, ch = 220, cy = 176, gap = 25;
  for (let i = 0; i < cards.length; i++) {
    const x = 56 + i * (cw + gap);
    const card = cards[i];
    ctx.fillStyle = '#171b22';
    ctx.beginPath();
    ctx.roundRect(x, cy, cw, ch, 16);
    ctx.fill();
    ctx.strokeStyle = '#2c3340';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.fillStyle = card.c;
    ctx.font = '600 13px Inter, system-ui, sans-serif';
    ctx.fillText(card.k, x + 22, cy + 44);
    ctx.fillStyle = '#ffffff';
    ctx.font = '700 36px monospace';
    ctx.fillText(card.v, x + 22, cy + 118);
    ctx.fillStyle = '#9ca3af';
    ctx.font = '500 15px Inter, system-ui, sans-serif';
    ctx.fillText(card.sub, x + 22, cy + 174);
  }
  ctx.fillStyle = '#94a3b8';
  ctx.font = '500 14px Inter, system-ui, sans-serif';
  ctx.fillText('Image 2 (Dark Theme) · Uploaded on Turn 2 while Image 1 remains resident in GPU KV cache', 56, h - 48);
  const dataUrl = canvas.toDataURL('image/png');
  const base64 = dataUrl.slice(dataUrl.indexOf(',') + 1);
  return {
    name: 'ultrafast-dark-cache-card.png',
    mediaType: 'image/png',
    base64,
    dataUrl,
    bytes: Math.round(base64.length * 0.75),
  };
}

function countConversationImages() {
  let n = 0;
  for (const m of history) {
    if (Array.isArray(m.content)) {
      for (const b of m.content) if (b.type === 'image') n++;
    }
  }
  return n;
}

function conversationHasImage() {
  return countConversationImages() > 0;
}

function renderFollowupBar() {
  const bar = $('followup-bar');
  if (!bar) return;
  const imgCount = countConversationImages();
  if (!imgCount) {
    bar.hidden = true;
    bar.replaceChildren();
    return;
  }
  const asked = new Set(
    history
      .filter(m => m.role === 'user')
      .map(m => (typeof m.content === 'string' ? m.content : (m.content.find(b => b.type === 'text')?.text || '')).trim())
  );
  const pool = (visionDemoActive ? visionDemoFollowups : genericImageFollowups).filter(q => !asked.has(q));
  const chips = [];
  if (imgCount === 1) {
    const addSecond = node('button', 'followup-chip', '+ Upload 2nd image (Dark card) & compare ↗');
    addSecond.type = 'button';
    addSecond.disabled = busy || checking || switching || !ready;
    addSecond.addEventListener('click', () => {
      if (busy || checking || switching || !ready) return;
      pendingImages.length = 0;
      pendingImages.push(buildVisionDemoImageDark());
      renderImageTray();
      $('prompt').value = 'Now inspect this second image. Compare the visual theme (light vs dark) and main metrics of Image 1 vs Image 2 in two short bullets.';
      controls();
      void generate();
    });
    chips.push(addSecond);
  }
  for (const q of pool) {
    const btn = node('button', 'followup-chip', `${q} ↗`);
    btn.type = 'button';
    btn.disabled = busy || checking || switching || !ready;
    btn.addEventListener('click', () => {
      if (busy || checking || switching || !ready) return;
      $('prompt').value = q;
      controls();
      void generate();
    });
    chips.push(btn);
  }
  if (!chips.length) {
    bar.hidden = true;
    bar.replaceChildren();
    return;
  }
  const label = node('span', 'followup-label', imgCount >= 2
    ? `✦ ${imgCount} images in KV · Follow-up (0 ms ViT):`
    : '✦ Image cached in KV · Same-image or +2nd-image follow-up:');
  bar.replaceChildren(label, ...chips);
  bar.hidden = false;
}
for (const [label, text] of Object.entries(datasetExamples)) {
  const button = node('button', 'quiet', label); button.type = 'button';
  button.onclick = () => { if (!busy) { $('prompt').value = text; $('prompt').focus(); controls(); } };
  $('dataset-presets').append(button);
}
const system = 'You are a helpful creative assistant. When asked to make a visual, use a complete SVG in a fenced svg code block. For an interactive page or app, use one self-contained HTML document in a fenced html code block with inline CSS and JavaScript. The preview has no external network access: do not use CDNs, imports, remote images, or external fonts. Keep explanations brief unless requested. For ordinary questions, answer normally.';

function newConversationId() {
  return `studio-${globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`}`;
}

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function toast(message) {
  set('toast', message);
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $('toast').hidden = true; }, 2600);
}

function controls() {
  const locked = busy || checking || switching;
  $('send').disabled = locked || !ready;
  if ($('runtime-select')) $('runtime-select').disabled = locked || runtimeLocked;
  if ($('runtime-switch')) $('runtime-switch').disabled = locked || runtimeLocked;
  $('lucky-draw').disabled = locked || !ready || (!$('prompt').value.trim() && !lastRequest);
  $('send').hidden = busy;
  $('stop').hidden = !busy;
  $('new-chat').disabled = locked;
  $('endpoint-url').disabled = $('endpoint-model').disabled = $('endpoint-connect').disabled = locked;
  for (const id of ['auth-type', 'auth-secret', 'auth-username', 'auth-cookies', 'auth-clear', 'quick-setup', 'quick-connect']) $(id).disabled = locked;
  $('check-connection').disabled = locked || !ready;
  $('check-connection').textContent = checking ? 'Checking…'
    : $('connection-result').dataset.state === 'ready' ? 'Connected · Recheck' : 'Check connection';
  $('max-tokens').disabled = busy;
  if ($('attach-image')) $('attach-image').disabled = locked;
  if ($('image-input')) $('image-input').disabled = locked;
  for (const id of ['seed', 'thinking-budget', 'artifact-guidance']) $(id).disabled = busy;
  $('pelican-preset').disabled = locked || !ready;
  $('pelican-thinking-preset').disabled = locked || !ready;
  if ($('vision-two-image-preset')) $('vision-two-image-preset').disabled = locked || !ready;
  $('thinking').disabled = busy || !config;
  document.querySelectorAll('[data-example]').forEach(button => { button.disabled = locked; });
  document.querySelectorAll('.followup-chip').forEach(button => { button.disabled = locked || !ready; });
}

function resetConnectionCheck() {
  set('connection-result', 'Not checked');
  $('connection-result').dataset.state = 'waiting';
  $('check-connection').textContent = 'Check connection';
}

async function runConnectionCheck() {
  if (!ready || busy || checking) return;
  checking = true;
  controls();
  set('connection-result', 'Checking authentication and streaming…');
  $('connection-result').dataset.state = 'waiting';
  try {
    const result = await checkConnection({endpoint: localProxy ? location.origin : endpoint,
      model, auth, sessionId: `check-${newConversationId()}`});
    set('connection-result', result.message);
    $('connection-result').dataset.state = result.ok ? 'ready' : 'error';
    if (!result.ok) $('endpoint-settings').open = true;
    set('connection', result.ok ? 'Connected' : 'Connection check failed');
    $('connection').dataset.state = result.ok ? 'ready' : 'error';
  } finally { checking = false; controls(); }
}
$('check-connection').addEventListener('click', runConnectionCheck);

function configureEndpoint() {
  ready = Boolean(endpoint && model.trim());
  config = ready ? {model} : null;
  set('endpoint-current', endpoint || 'Not configured');
  $('endpoint-current').title = endpoint;
  set('connection', ready ? 'Endpoint configured' : 'Choose an endpoint');
  $('connection').dataset.state = ready ? 'ready' : 'waiting';
  set('model-name', ready ? model : 'Configure your API endpoint');
  set('token-limit', 'Greedy · max output ' + document.documentElement.dataset.outputLimit + ' tokens');
  controls();
  resetConnectionCheck();
  refreshQueue();
}

function refreshQueue() {
  if (ready) queueMonitor.start(apiURL(localProxy ? location.origin : endpoint, '/health'), healthOptions(auth, conversationId));
  else {
    queueMonitor.stop();
    set('queue-count', '—');
    set('queue-detail', 'Apply connection settings to see the queue');
  }
}
window.addEventListener('pagehide', () => queueMonitor.stop());
window.addEventListener('pageshow', event => { if (event.persisted) refreshQueue(); });

class Artifact {
  constructor(index) {
    this.element = node('section', 'artifact');
    const toolbar = node('div', 'artifact-toolbar');
    this.title = node('span', 'artifact-title');
    const actions = node('div', 'artifact-actions');
    const tabs = node('div', 'artifact-tabs');
    tabs.setAttribute('role', 'tablist');
    tabs.setAttribute('aria-label', `Artifact ${index + 1} view`);
    this.codeTab = this.button('Code', () => this.select('code', true));
    this.previewTab = this.button('Preview', () => this.select('preview', true));
    for (const tab of [this.codeTab, this.previewTab]) tab.setAttribute('role', 'tab');
    this.code = node('pre');
    this.codeText = node('code');
    this.code.append(this.codeText);
    this.followCode = true;
    this.code.addEventListener('scroll', () => {
      this.followCode = this.code.scrollHeight - this.code.clientHeight - this.code.scrollTop <= 32;
    });
    this.preview = node('div', 'preview');
    const uid = `artifact-${views.length}-${index}`;
    for (const [tab, panel, name] of [[this.codeTab, this.code, 'code'], [this.previewTab, this.preview, 'preview']]) {
      tab.id = `${uid}-${name}-tab`;
      panel.id = `${uid}-${name}`;
      panel.setAttribute('role', 'tabpanel');
      panel.setAttribute('aria-labelledby', tab.id);
      tab.setAttribute('aria-controls', panel.id);
    }
    tabs.append(this.codeTab, this.previewTab);
    tabs.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const target = event.key === 'Home' ? this.codeTab : event.key === 'End' ? this.previewTab
        : document.activeElement === this.codeTab ? this.previewTab : this.codeTab;
      if (!target.disabled && !target.hidden) { target.click(); target.focus(); }
    });
    const copy = this.button('Copy', async () => {
      try { await navigator.clipboard.writeText(this.part.code); toast('Code copied'); }
      catch { toast('Clipboard unavailable. Select and copy from the Code tab.'); }
    });
    const download = this.button('↓', () => {
      const url = URL.createObjectURL(new Blob([this.part.code], {type: this.part.kind === 'svg' ? 'image/svg+xml' : this.part.kind === 'html' ? 'text/html' : 'text/plain'}));
      const link = node('a');
      link.href = url;
      link.download = `naivert-${index + 1}.${this.part.kind || 'txt'}`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, 'Download code');
    const fullscreen = this.button('Full', async () => {
      try {
        if (document.fullscreenElement === this.element) await document.exitFullscreen();
        else await this.element.requestFullscreen();
      } catch { toast('Fullscreen is unavailable in this browser.'); }
    }, 'Toggle fullscreen');
    this.interact = this.button('Play / interact', () => this.focusPreview());
    this.interact.hidden = true;
    this.restart = this.button('Restart', () => {
      if (!this.frame) return;
      this.previewError = null;
      this.fix.hidden = true;
      this.note.dataset.error = 'false';
      this.note.textContent = 'Restarting preview…';
      this.frame.srcdoc = previewDocument(this.part.code);
      this.focusPreview();
    });
    this.restart.hidden = true;
    this.fix = this.button('Ask to fix', () => {
      $('prompt').value = `Fix this generated HTML. Its preview fails with: ${this.previewError}. Return the complete corrected self-contained HTML.\n\n\`\`\`html\n${this.part.code}\n\`\`\``;
      $('prompt').focus();
      controls();
    });
    this.fix.hidden = true;
    this.onPreviewMessage = event => {
      if (!this.frame || event.source !== this.frame.contentWindow || event.data?.type !== 'naivert-preview-error' || typeof event.data.message !== 'string') return;
      this.previewError = event.data.message.slice(0, 1000);
      this.showPreviewError();
    };
    window.addEventListener('message', this.onPreviewMessage);
    actions.append(tabs, this.interact, this.restart, this.fix, copy, download, fullscreen);
    toolbar.append(this.title, actions);
    this.note = node('p', 'artifact-note');
    this.element.append(toolbar, this.code, this.preview, this.note);
    this.select('code');
  }

  button(text, action, label = text) {
    const button = node('button', '', text);
    button.type = 'button';
    button.setAttribute('aria-label', label);
    button.title = label;
    button.addEventListener('click', action);
    return button;
  }

  select(view, manual = false) {
    if (manual) this.manual = true;
    this.code.hidden = view !== 'code';
    this.preview.hidden = view !== 'preview';
    for (const [tab, name] of [[this.codeTab, 'code'], [this.previewTab, 'preview']]) {
      tab.setAttribute('aria-selected', String(view === name));
      tab.tabIndex = view === name ? 0 : -1;
    }
    if (view === 'preview' && manual) this.focusPreview();
    if (view === 'code' && this.followCode) this.code.scrollTop = this.code.scrollHeight;
  }

  showPreviewError() {
    this.note.textContent = `Generated app error: ${this.previewError}`;
    this.note.dataset.error = 'true';
    this.fix.hidden = false;
  }

  focusPreview() {
    if (!this.frame) return;
    this.focusRequested = true;
    this.select('preview');
    this.frame.focus({preventScroll: true});
    this.frame.contentWindow?.focus();
  }

  update(part, finished) {
    this.part = part;
    this.title.textContent = part.language || part.kind || 'code';
    this.code.classList.toggle('streaming-code', !finished && !part.complete);
    if (this.codeText.textContent !== part.code) {
      const previous = this.codeText.textContent;
      if (part.code.startsWith(previous) && this.codeText.firstChild) {
        this.codeText.firstChild.appendData(part.code.slice(previous.length));
      } else this.codeText.textContent = part.code;
      if (this.followCode && !this.code.hidden) this.code.scrollTop = this.code.scrollHeight;
    }
    this.previewTab.hidden = !part.kind;
    this.previewTab.disabled = !part.complete;
    this.note.textContent = !part.complete ? (finished ? 'Incomplete code block. Preview is unavailable; ask the model to finish it.' : 'Writing code… preview opens when the code block is complete.')
      : part.kind === 'html' ? 'Click the preview or Play / interact to use the keyboard. Tab moves focus out of the preview.'
      : part.kind === 'svg' ? 'SVG preview · download the source to keep or edit it.' : 'Code view';
    // Never reload an already-rendered artifact while subsequent text is streaming.
    if (part.complete && part.kind && !this.rendered) {
      this.rendered = true;
      if (part.kind === 'svg') {
        this.url = URL.createObjectURL(new Blob([part.code], {type: 'image/svg+xml'}));
        const img = node('img');
        img.alt = 'Generated SVG';
        img.src = this.url;
        img.addEventListener('error', () => {
          this.note.textContent = 'The SVG could not be rendered. Open Code to inspect it or ask for a correction.';
          this.select('code');
        });
        this.preview.append(img);
      } else {
        const frame = node('iframe');
        this.frame = frame;
        this.interact.hidden = this.restart.hidden = false;
        frame.title = 'Generated HTML preview';
        frame.tabIndex = 0;
        frame.setAttribute('sandbox', 'allow-scripts');
        frame.setAttribute('referrerpolicy', 'no-referrer');
        frame.addEventListener('load', () => {
          if (!this.previewError) this.note.textContent = 'Click the preview or Play / interact to use the keyboard. Tab moves focus out of the preview.';
          if (this.focusRequested && !this.preview.hidden
            && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) this.focusPreview();
        });
        frame.srcdoc = previewDocument(part.code);
        this.preview.append(frame);
      }
      if (!this.manual) this.select('preview');
    }
    if (this.previewError) this.showPreviewError();
  }

  dispose() { window.removeEventListener('message', this.onPreviewMessage); if (this.url) URL.revokeObjectURL(this.url); }
}

function renderImageTray() {
  const tray = $('image-tray');
  if (!tray) return;
  tray.replaceChildren();
  tray.hidden = pendingImages.length === 0;
  pendingImages.forEach((img, index) => {
    const chip = node('div', 'image-chip');
    const thumb = document.createElement('img');
    thumb.src = img.dataUrl;
    thumb.alt = img.name;
    const meta = node('div', 'image-chip-meta');
    meta.append(
      node('span', 'image-chip-name', img.name),
      node('span', 'image-chip-size', `${Math.max(1, Math.round(img.bytes / 1024))} KB`),
    );
    const rm = node('button', 'image-chip-remove', '×');
    rm.type = 'button';
    rm.title = `Remove ${img.name}`;
    rm.setAttribute('aria-label', `Remove ${img.name}`);
    rm.onclick = () => {
      pendingImages.splice(index, 1);
      renderImageTray();
      controls();
    };
    chip.append(thumb, meta, rm);
    tray.append(chip);
  });
}

async function addImageFiles(fileList) {
  const files = Array.from(fileList || []).filter(f => f && f.type && f.type.startsWith('image/'));
  if (!files.length) return;
  for (const file of files) {
    if (pendingImages.length >= MAX_IMAGES) {
      toast(`Up to ${MAX_IMAGES} images per message`);
      break;
    }
    if (file.size > MAX_IMAGE_BYTES) {
      toast(`${file.name || 'Image'} exceeds the 12 MB limit`);
      continue;
    }
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ''));
      reader.onerror = () => reject(new Error('Failed to read image'));
      reader.readAsDataURL(file);
    });
    const comma = dataUrl.indexOf(',');
    if (comma < 0) continue;
    const base64 = dataUrl.slice(comma + 1);
    pendingImages.push({
      name: file.name || `image-${pendingImages.length + 1}.png`,
      mediaType: file.type || 'image/png',
      base64,
      dataUrl,
      bytes: file.size,
    });
  }
  renderImageTray();
  controls();
}

if ($('attach-image') && $('image-input')) {
  $('attach-image').addEventListener('click', () => {
    if (!busy && !checking && !switching) $('image-input').click();
  });
  $('image-input').addEventListener('change', async event => {
    await addImageFiles(event.target.files);
    event.target.value = '';
  });
}
if ($('prompt')) {
  $('prompt').addEventListener('paste', event => {
    const items = Array.from(event.clipboardData?.items || []);
    const imgFiles = items.filter(it => it.type.startsWith('image/')).map(it => it.getAsFile()).filter(Boolean);
    if (imgFiles.length) {
      event.preventDefault();
      void addImageFiles(imgFiles);
    }
  });
}
if ($('composer')) {
  const comp = $('composer');
  comp.addEventListener('dragover', event => {
    if (Array.from(event.dataTransfer?.types || []).includes('Files')) {
      event.preventDefault();
      comp.classList.add('drag-over');
    }
  });
  comp.addEventListener('dragleave', event => {
    if (!comp.contains(event.relatedTarget)) comp.classList.remove('drag-over');
  });
  comp.addEventListener('drop', event => {
    comp.classList.remove('drag-over');
    if (event.dataTransfer?.files?.length) {
      event.preventDefault();
      void addImageFiles(event.dataTransfer.files);
    }
  });
}

function createTurn(prompt, seed, images = []) {
  $('welcome').hidden = true;
  const element = node('article', 'turn');
  element.dataset.status = 'working';
  const question = node('div', 'user-message');
  if (images.length) {
    const gallery = node('div', 'user-images');
    for (const img of images) {
      const el = document.createElement('img');
      el.src = img.dataUrl;
      el.alt = img.name || 'Attached image';
      gallery.append(el);
    }
    question.append(gallery);
  }
  question.append(node('div', '', prompt));
  const label = node('div', 'assistant-label', `${config.model} · Greedy`);
  const thoughts = node('details', 'thoughts');
  thoughts.hidden = true;
  thoughts.open = true;
  const thoughtSummary = node('summary', '', 'Thinking…');
  const thoughtText = node('div', 'thinking-text');
  thoughts.append(thoughtSummary, thoughtText);
  const answer = node('div', 'answer');
  const status = node('div', 'turn-status', 'Waiting for the first response…');
  status.setAttribute('role', 'status');
  element.append(question, label, thoughts, answer, status);
  $('conversation').append(element);
  const view = {element, thoughts, thoughtSummary, thoughtText, answer, status, parts: [], sawAnswer: false};
  views.push(view);
  return view;
}

function render(view, reply, finished) {
  const follow = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 180;
  const thought = reply.thinking;
  view.thoughts.hidden = !thought;
  if (view.thoughtText.textContent !== thought) {
    const text = view.thoughtText;
    const followThought = text.scrollHeight - text.clientHeight - text.scrollTop <= 32;
    text.textContent = thought;
    if (followThought && view.thoughts.open) text.scrollTop = text.scrollHeight;
  }
  view.thoughtSummary.textContent = reply.firstAnswer !== null || finished ? 'Thought process' : 'Thinking…';
  if (reply.firstAnswer !== null && !view.sawAnswer) {
    view.thoughts.open = false;
    view.sawAnswer = true;
  }
  const parts = splitAnswer(reply.text, finished);
  parts.forEach((part, index) => {
    let current = view.parts[index];
    if (!current || current.type !== part.type) {
      current?.artifact?.dispose();
      const artifact = part.type === 'code' ? new Artifact(view.parts.slice(0, index).filter(p => p.artifact).length) : null;
      const element = artifact ? artifact.element : node('div', 'answer-text');
      if (current) current.element.replaceWith(element);
      else view.answer.append(element);
      current = {type: part.type, element, artifact};
      view.parts[index] = current;
    }
    if (current.artifact) current.artifact.update(part, finished);
    else if (current.text !== part.text) {
      current.element.innerHTML = renderMarkdown(part.text);
      current.text = part.text;
    }
  });
  while (view.parts.length > parts.length) {
    const removed = view.parts.pop();
    removed.artifact?.dispose();
    removed.element.remove();
  }
  if (!finished) view.status.textContent = reply.firstAnswer !== null ? 'Writing…' : reply.ttft !== null ? 'Thinking…' : 'Waiting for the first response…';
  if (follow) window.scrollTo({top: document.documentElement.scrollHeight, behavior: 'instant'});
}

function metrics(reply, elapsed, phase, thinkingEnabled) {
  const sample = reply.timings || reply.live;
  set('thinking-tps', fmt(sample?.reasoning_tokens));
  set('answer-tps', fmt(sample?.decode_tps));
  set('thinking-detail', thinkingEnabled ? fmt(sample?.reasoning_tokens) + ' thinking tokens' : 'Thinking disabled');
  set('answer-detail', sample ? seconds(sample.decode_seconds * 1000) + ' decode wall time' : 'Waiting for decode');
  const streamDetail = rate => Number.isFinite(rate.tok_s) ? `Streamed ${fmt(rate.tok_s)} tok/s`
    : rate.missing_token_progress ? 'Streamed TPS unavailable on this server' : 'Streamed TPS awaits two receive batches';
  set('thinking-stream', thinkingEnabled ? streamDetail(reply.streamRates.thinking.snapshot()) : '');
  set('answer-stream', streamDetail(reply.streamRates.text.snapshot()));
  set('token-count', fmt(reply.valid ? reply.usage.output_tokens : sample?.tokens));
  set('elapsed', `Elapsed ${(elapsed / 1000).toFixed(1)} s`);
  set('queue-wait', seconds(reply.queueWaitMs));
  set('ttft-label', reply.ttftAfterQueue !== null ? 'TTFT after queue' : 'TTFT incl. queue');
  set('ttft', seconds(reply.ttftAfterQueue ?? reply.ttft));
  set('phase', phase);
  const spec = sample?.speculation;
  const eqPanel = $('bench-eq-panel');
  if (eqPanel) {
    if (spec && spec.rounds) {
      const refLen = spec.reference_accept_length ?? 3.5;
      const wallScaled = sample?.decode_tps && spec.accept_length
        ? sample.decode_tps * refLen / spec.accept_length
        : null;
      const graphEq = Number.isFinite(spec.reference_graph_tps) ? spec.reference_graph_tps : wallScaled;
      set('bench-eq-tps', fmt(graphEq));
      const parts = [];
      if (Number.isFinite(wallScaled)) parts.push(`Wall-scaled ${fmt(wallScaled)} tok/s`);
      if (Number.isFinite(spec.accept_length)) {
        const pctStr = Number.isFinite(spec.draft_acceptance_rate) ? ` · ${(100 * spec.draft_acceptance_rate).toFixed(1)}%` : '';
        parts.push(`Actual ${spec.accept_length.toFixed(2)} tok/rd${pctStr}`);
      }
      set('bench-eq-sub', parts.join(' · ') || `Normalized to ${refLen} tok/round`);
    } else {
      set('bench-eq-tps', '—');
      set('bench-eq-sub', 'Waiting for verified decode rounds…');
    }
  }
  drawRateCurve(reply);
}

function measurementDetails(reply, browserMetrics = null, request = null) {
  const pc = reply.timings?.prefix_cache;
  const cachedIn = reply.usage.cache_read_input_tokens ?? pc?.cached_prompt_tokens ?? pc?.cached_tokens;
  const cacheCreate = reply.usage.cache_creation_input_tokens ?? pc?.prefilled_prompt_tokens ?? pc?.uncached_tokens;
  const values = [
    ['Prompt tokens (total)', fmt(reply.inputTokens)],
    ['Cached input', fmt(cachedIn)],
    ['Cache creation', fmt(cacheCreate)],
    ['Prefill', seconds(reply.timings?.prompt_ms)],
    ...(pc?.vision_images
      ? [['Vision encode', `${pc.vision_encode_ms.toFixed(1)} ms (${pc.vision_encoded_images}/${pc.vision_images} img)`]]
      : []),
    ['Queue wait (runtime)', seconds(reply.queueWaitMs)],
    ['Total time to first token', seconds(reply.ttft)],
    ['TTFT after queue', seconds(reply.ttftAfterQueue)],
    ['First answer', seconds(reply.firstAnswer)],
    ['Stop reason', reply.stopReason || '—'],
    ['Decode graph time', seconds(1000 * reply.timings?.graph_seconds)],
    ['Thinking tokens', fmt(reply.timings?.reasoning_tokens)],
    ['Backend decode wall TPS', fmt(reply.timings?.predicted_per_second)],
    ['Ultrafast-Bench equiv. @ 3.5 tok/rd (graph)', fmt(reply.timings?.speculation?.reference_graph_tps)],
    ['Ultrafast-Bench equiv. @ 3.5 tok/rd (wall-scaled)', fmt(
      reply.timings?.speculation?.rounds && reply.timings?.speculation?.accept_length
        ? reply.timings.decode_tps * reply.timings.speculation.reference_accept_length / reply.timings.speculation.accept_length
        : null
    )],
    ['Streamed generation TPS', fmt(reply.streamRates.total.snapshot().tok_s)],
    ['Streamed generation interval', seconds(reply.streamRates.total.snapshot().available ? reply.streamRates.total.snapshot().interval_ms : null)],
    ['Max pending DOM update', seconds(browserMetrics?.max_render_delay_ms)],
    ['Total DOM update work', seconds(browserMetrics?.render_ms)],
  ];
  $('detail-values').replaceChildren(...values.map(([label, value]) => {
    const row = node('div');
    row.append(node('dt', '', label), node('dd', '', value));
    return row;
  }));
  set('details-summary', reply.valid ? 'Final server counts' : 'Request incomplete');
  if (browserMetrics) set('measurement-json', JSON.stringify({
    request: {model: request.model, max_tokens: request.max_tokens, seed: request.seed ?? null,
      thinking: request.thinking, added_system: Boolean(request.system), message_count: request.messages.length},
    usage: reply.usage, timings: reply.timings, browser: browserMetrics,
    streamed: Object.fromEntries(Object.entries(reply.streamRates).map(([key, rate]) => [key, rate.snapshot()])),
    curve: {window_ms: 1000, bucket_ms: 200, thinking: reply.streamRates.thinking.curve(), output: reply.streamRates.text.curve()},
    displayed: {peak_streamed_tps: $('peak-tps').textContent, thinking_tps: $('thinking-tps').textContent, output_tps: $('answer-tps').textContent},
  }, null, 2));
}

async function generate(retry = null, fresh = false) {
  const attachedImages = retry ? [] : pendingImages.slice();
  const rawPrompt = retry
    ? (typeof retry.messages.at(-1).content === 'string'
      ? retry.messages.at(-1).content
      : (retry.messages.at(-1).content.find(b => b.type === 'text')?.text || ''))
    : $('prompt').value.trim();
  const prompt = rawPrompt || (attachedImages.length ? 'Describe this image.' : '');
  const maxTokens = retry?.max_tokens ?? Number($('max-tokens').value);
  const thinkingEnabled = retry ? retry.thinking.type === 'enabled' : $('thinking').checked;
  const thinkingBudget = retry?.thinking.budget_tokens ?? Number($('thinking-budget').value);
  const seed = !fresh && retry ? retry.seed : ($('seed').value === '' ? NaN : Number($('seed').value));
  if (busy || checking || !ready || (!prompt && !attachedImages.length)) return;
  $('notice').hidden = true;
  if (!Number.isSafeInteger(maxTokens) || maxTokens < 1 || maxTokens > Number(document.documentElement.dataset.outputLimit)) {
    set('notice', 'Choose an output limit between 1 and ' + document.documentElement.dataset.outputLimit);
    $('notice').hidden = false;
    return;
  }
  if (!Number.isSafeInteger(seed) || seed < 0) {
    set('notice', 'Use a non-negative integer seed up to 9,007,199,254,740,991.');
    $('notice').hidden = false;
    return;
  }
  const userContent = attachedImages.length
    ? [
        ...attachedImages.map(img => ({type: 'image', source: {type: 'base64', media_type: img.mediaType, data: img.base64}})),
        {type: 'text', text: prompt},
      ]
    : prompt;
  let request = retry || {model: config.model, max_tokens: maxTokens, stream: true,
    thinking: {type: thinkingEnabled ? 'enabled' : 'disabled', budget_tokens: thinkingBudget},
    seed, ...($('artifact-guidance').checked ? {system} : {}),
    metadata: {user_id: conversationId}, messages: [...history, {role: 'user', content: userContent}]};
  if (fresh) {
    newChat();
    request = withNewSeed(request, seed, conversationId);
    refreshQueue();
  }
  document.getElementById('retry-with-limit')?.remove();
  lastRequest = structuredClone(request);
  busy = true;
  controller = new AbortController();
  controls();
  if (!retry) {
    $('prompt').value = '';
    pendingImages.length = 0;
    renderImageTray();
  }
  const view = createTurn(prompt, request.seed, attachedImages);
  const reply = new Reply();
  const start = performance.now();
  let elapsed = 0;
  let phase = 'Waiting for first response';
  let dirty = true;
  let pendingSince = null;
  const browserMetrics = {render_count: 0, render_ms: 0, max_render_ms: 0, max_render_delay_ms: 0, first_content_ms: null, last_content_ms: null, final_event_ms: null};
  const paint = finished => {
    const before = performance.now();
    if (pendingSince !== null) browserMetrics.max_render_delay_ms = Math.max(browserMetrics.max_render_delay_ms, before - pendingSince);
    render(view, reply, finished);
    const duration = performance.now() - before;
    browserMetrics.render_count++;
    browserMetrics.render_ms += duration;
    browserMetrics.max_render_ms = Math.max(browserMetrics.max_render_ms, duration);
    pendingSince = null;
  };
  $('performance-panel').hidden = $('metrics').hidden = $('request-details').hidden = $('rate-panel').hidden = false;
  if ($('bench-eq-panel')) $('bench-eq-panel').hidden = false;
  $('detail-values').replaceChildren();
  set('measurement-json', 'Waiting for completion…');
  set('details-summary', 'Waiting for final counts');
  metrics(reply, 0, phase, thinkingEnabled);
  view.element.scrollIntoView({block: 'start', behavior: 'smooth'});
  const timer = setInterval(() => {
    elapsed = performance.now() - start;
    if (dirty) { paint(false); dirty = false; }
    phase = reply.firstAnswer !== null ? 'Writing' : reply.ttft !== null ? 'Thinking' : 'Waiting for first response';
    metrics(reply, elapsed, phase, thinkingEnabled);
  }, 100);
  try {
    const response = await fetch(apiURL(localProxy ? location.origin : endpoint, '/v1/messages'), {
      ...messagesOptions(auth, conversationId), signal: controller.signal,
      body: JSON.stringify(request),
    });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new Error(body?.error?.message || `The server returned HTTP ${response.status}.`);
    }
    await consumeSSE(response, (event, {receivedAt: now}) => {
      reply.accept(event, now - start);
      if (event.naivert?.metrics) {
        reply.live = event.naivert.metrics;
        reply.ttft ??= now - start;
        if (event.type === 'ping' && event.naivert.thinking) {
          reply.streamRates.thinking.observe(reply.live.tokens, now - start);
          reply.streamRates.total.observe(reply.live.tokens, now - start);
        }
      }
      if (event.type === 'content_block_delta' && (event.delta.text || event.delta.thinking)) {
        browserMetrics.first_content_ms ??= now - start;
        browserMetrics.last_content_ms = now - start;
        pendingSince ??= now;
      }
      if (event.type === 'message_stop') browserMetrics.final_event_ms = now - start;
      dirty = true;
    });
    if (!reply.valid) throw new Error('The stream ended before its final result arrived. This turn was not added to conversation history.');
    history.splice(0, history.length, ...structuredClone(request.messages), {role: 'assistant', content: reply.blocks.map(block => ({...block}))});
    phase = reply.stopReason === 'max_tokens' ? 'Output limit reached' : 'Completed';
    const truncated = reply.stopReason === 'max_tokens';
    const limit = Number($('max-tokens').max);
    view.status.textContent = truncated
      ? `Output reached the ${fmt(reply.usage.output_tokens)} / ${fmt(request.max_tokens)} token limit` +
        (thinkingEnabled ? ` (including ${fmt(reply.timings?.reasoning_tokens)} thinking tokens)` : '') +
        (request.max_tokens >= limit ? '. Reached per-turn maximum; send "continue" to generate more.' : '. Response truncated.')
      : 'Completed';
    const t = reply.timings, s = t?.speculation;
    if (s) {
      const pct = v => (100 * v).toFixed(1) + '%';
      const projected = s.rounds ? t.decode_tps * s.reference_accept_length / s.accept_length : null;
      const stats = s.rounds
        ? ` (${s.accept_length.toFixed(2)} tok/round, ${pct(s.draft_acceptance_rate)} draft accept: ${s.accepted_drafts}/${s.proposed_drafts})`
        : ' (no verified draft rounds)';
      const benchPart = projected === null
        ? ''
        : ` · Equivalent @ ${s.reference_accept_length} tok/round (${pct(s.reference_draft_acceptance_rate)} accept, Ultrafast-Bench metric): ${fmt(s.reference_graph_tps)} tok/s graph (${fmt(projected)} tok/s wall-scaled)`;
      const pc = t?.prefix_cache;
      const visionPart = pc?.vision_images
        ? ` · Vision ${pc.vision_encode_ms.toFixed(1)} ms (${pc.vision_encoded_images}/${pc.vision_images} img · KV cached ${fmt(pc.cached_prompt_tokens ?? pc.cached_tokens)}/${fmt(pc.total_prompt_tokens ?? pc.total_tokens)} tok)`
        : '';
      view.status.textContent += ` · Actual decode ${fmt(t.decode_tps)} tok/s${stats} · E2E ${fmt(t.tokens * 1000 / (performance.now() - start))} tok/s${benchPart}${visionPart}`;
    }
    if (truncated && request.max_tokens < limit) {
      const retryButton = node('button', 'quiet', `Retry with ${fmt(limit)} tokens`);
      retryButton.type = 'button';
      retryButton.id = 'retry-with-limit';
      retryButton.onclick = () => {
        if (busy || checking) return;
        $('max-tokens').value = limit;
        generate({...request, max_tokens: limit});
      };
      view.status.append(' ', retryButton);
    }
    view.element.dataset.status = 'complete';
  } catch (error) {
    const cancelled = controller.signal.aborted;
    phase = cancelled ? 'Stopped' : 'Request failed';
    view.status.textContent = `${phase}. This turn is not included in follow-up context.`;
    view.element.dataset.status = 'incomplete';
    if (!cancelled) {
      set('notice', error instanceof TypeError ? 'Cannot reach the API. Check the endpoint URL, HTTPS, and CORS settings; a localhost tunnel may require local-network permission.' : error.message);
      $('notice').hidden = false;
    }
    if (!$('prompt').value) $('prompt').value = prompt;
  } finally {
    clearInterval(timer);
    elapsed = performance.now() - start;
    paint(true);
    browserMetrics.elapsed_ms = elapsed;
    browserMetrics.final_dom_ms = performance.now() - start;
    browserMetrics.response_chars = reply.text.length;
    metrics(reply, elapsed, phase, thinkingEnabled);
    measurementDetails(reply, browserMetrics, request);
    if (reply.valid && globalThis.crypto?.subtle) {
      const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(reply.text)).catch(() => null);
      if (digest) {
        browserMetrics.response_sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
        measurementDetails(reply, browserMetrics, request);
      }
    }
    controller = null;
    busy = false;
    renderFollowupBar();
    controls();
    const interactive = view.parts.map(part => part.artifact).find(artifact => artifact?.frame && !artifact.preview.hidden);
    if (interactive && !$('prompt').value.trim()) interactive.focusPreview();
    else if (!interactive) $('prompt').focus({preventScroll: true});
  }
}

$('composer').addEventListener('submit', event => { event.preventDefault(); generate(); });
$('lucky-draw').addEventListener('click', () => {
  if (busy || checking || !ready) return;
  const retry = !$('prompt').value.trim() && lastRequest;
  const seed = drawSeed(retry ? lastRequest.seed : Number($('seed').value));
  $('seed').value = seed;
  generate(retry ? lastRequest : null, true);
});
$('prompt').addEventListener('input', controls);

$('prompt').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('composer').requestSubmit();
  }
});
$('stop').addEventListener('click', () => controller?.abort());
document.querySelectorAll('[data-example]').forEach(button => button.addEventListener('click', () => {
  const key = button.dataset.example;
  $('prompt').value = examples[key];
  if (key === 'vision') {
    visionDemoActive = true;
    pendingImages.length = 0;
    pendingImages.push(buildVisionDemoImage());
    renderImageTray();
    $('artifact-guidance').checked = false;
    $('thinking').checked = false;
    toast('Sample chart attached — send Turn 1, then click a follow-up for 0 ms cached ViT.');
  } else {
    if (visionDemoActive) {
      const idx = pendingImages.findIndex(img => img.name === 'ultrafast-bench-snapshot.png');
      if (idx >= 0) {
        pendingImages.splice(idx, 1);
        renderImageTray();
      }
    }
    visionDemoActive = false;
    if (key === 'tetris') {
      $('seed').value = 4;
      $('artifact-guidance').checked = true;
    }
  }
  $('prompt').focus();
  controls();
}));
function pelicanPreset(thinking) {
  $('prompt').value = 'Generate an SVG of a pelican riding a bicycle. Reply with only the complete SVG markup, no explanation.';
  $('thinking').checked = thinking;
  $('thinking-budget').value = 16384;
  $('artifact-guidance').checked = false;
  $('seed').value = 42;
  $('prompt').focus();
  controls();
}
$('pelican-preset').addEventListener('click', () => pelicanPreset(false));
$('pelican-thinking-preset').addEventListener('click', () => pelicanPreset(true));
if ($('vision-two-image-preset')) {
  $('vision-two-image-preset').addEventListener('click', async () => {
    if (busy || checking || switching || !ready) return;
    const t0 = performance.now();
    newChat();
    visionDemoActive = true;
    $('artifact-guidance').checked = false;
    $('thinking').checked = false;
    $('max-tokens').value = Math.min(256, Number($('max-tokens').max) || 256);
    pendingImages.length = 0;
    pendingImages.push(buildVisionDemoImage());
    renderImageTray();
    $('prompt').value = 'In one short sentence, state the visual theme (light vs dark) and the top throughput entry shown in this first benchmark image.';
    controls();
    await generate();
    if (history.length < 2) return;
    pendingImages.length = 0;
    pendingImages.push(buildVisionDemoImageDark());
    renderImageTray();
    $('prompt').value = 'Now inspect this second image. Compare the visual theme (light vs dark) and key metrics of Image 1 vs Image 2 in two short bullets.';
    controls();
    await generate();
    if (history.length >= 4) {
      const sec = ((performance.now() - t0) / 1000).toFixed(2);
      toast(`2-turn 2-image demo finished in ${sec} s (Image 1 KV-cached · only Image 2 ran ViT)`);
    }
  });
}
function newChat() {
  if (busy) return;
  for (const view of views) for (const part of view.parts) part.artifact?.dispose();
  views.length = history.length = 0;
  pendingImages.length = 0;
  visionDemoActive = false;
  renderImageTray();
  renderFollowupBar();
  lastRequest = null;
  conversationId = newConversationId();
  $('conversation').replaceChildren();
  $('welcome').hidden = false;
  $('notice').hidden = $('performance-panel').hidden = $('metrics').hidden = $('request-details').hidden = $('rate-panel').hidden = true;
  if ($('bench-eq-panel')) $('bench-eq-panel').hidden = true;
  $('request-details').open = false;
  $('prompt').value = '';
  $('prompt').focus();
  controls();
  window.scrollTo({top: 0, behavior: 'smooth'});
}
$('new-chat').addEventListener('click', () => { newChat(); refreshQueue(); });
function authFields() {
  const type = $('auth-type').value;
  $('auth-user-field').hidden = type !== 'basic';
  $('auth-secret-field').hidden = type === 'none';
  set('auth-secret-label', type === 'basic' ? 'Password' : type === 'api-key' ? 'API key' : 'Token');
}
function clearAuth() {
  if (!clearCredentials()) toast('Browser storage unavailable; saved credentials could not be removed.');
  auth = {};
  $('auth-type').value = 'none';
  $('auth-secret').value = $('auth-username').value = '';
  $('auth-cookies').checked = false;
  $('quick-setup').value = '';
  resetConnectionCheck();
  authFields();
}
$('auth-type').addEventListener('change', () => {
  $('auth-secret').value = $('auth-username').value = '';
  authFields();
});
$('auth-clear').addEventListener('click', () => { clearAuth(); configureEndpoint(); });
$('endpoint-url').addEventListener('input', () => {
  clearAuth();
  ready = false;
  refreshQueue();
  set('connection', 'Apply endpoint settings');
  $('connection').dataset.state = 'waiting';
  controls();
});
function applyEndpoint() {
  if (busy || checking) return false;
  let next;
  const nextAuth = {type: $('auth-type').value, secret: $('auth-secret').value,
    username: $('auth-username').value, cookies: $('auth-cookies').checked};
  try {
    next = normalizeEndpoint($('endpoint-url').value);
    if (!next) throw new Error('Enter the URL of your API server.');
    if (localProxy && next !== localProxy) throw new Error('Restart the local server to change its upstream.');
    if (!$('endpoint-model').value.trim()) throw new Error('Enter a model name.');
    authOptions(nextAuth);
  } catch (error) {
    set('endpoint-error', error.message);
    $('endpoint-error').hidden = false;
    return false;
  }
  const nextModel = $('endpoint-model').value.trim();
  if (next !== endpoint || nextModel !== model || JSON.stringify(nextAuth) !== JSON.stringify(auth)) newChat();
  endpoint = next;
  model = nextModel;
  auth = nextAuth;
  $('endpoint-url').value = endpoint;
  try {
    localStorage.setItem(endpointStorageKey, endpoint);
    localStorage.setItem(modelStorageKey, model);
  } catch { /* Storage may be disabled. */ }
  if (!saveCredentials(endpoint, auth)) toast('Browser storage unavailable; credentials will last only until reload.');
  $('endpoint-error').hidden = true;
  $('endpoint-settings').open = false;
  configureEndpoint();
  return true;
}
$('endpoint-form').addEventListener('submit', event => {
  event.preventDefault();
  applyEndpoint();
});
$('quick-setup-form').addEventListener('submit', event => {
  event.preventDefault();
  if (busy || checking) return;
  const line = $('quick-setup').value;
  $('quick-setup').value = '';
  try {
    const next = parseQuickSetup(line);
    if (localProxy && next.endpoint !== localProxy) throw new Error('Restart the local server to change its upstream.');
    $('endpoint-url').value = next.endpoint;
    $('auth-type').value = next.auth.type;
    $('auth-secret').value = next.auth.secret || '';
    $('auth-username').value = '';
    $('auth-cookies').checked = false;
    if (next.model) $('endpoint-model').value = next.model;
    authFields();
    if (applyEndpoint()) void runConnectionCheck();
  } catch (error) {
    set('endpoint-error', error.message);
    $('endpoint-error').hidden = false;
  }
});
configureEndpoint();

async function initHotSwapSwitcher() {
  const box = $('runtime-switcher');
  const sel = $('runtime-select');
  const btn = $('runtime-switch');
  const status = $('runtime-switch-status');
  if (!box || !sel || !btn || !status) return;
  try {
    const resp = await fetch(apiURL(localProxy ? location.origin : endpoint, '/v1/runtimes'), {cache: 'no-store'});
    if (!resp.ok) return;
    const info = await resp.json();
    if (!info.hotswap_enabled || !Array.isArray(info.available_artifacts) || !info.available_artifacts.length) return;
    sel.textContent = '';
    for (const a of info.available_artifacts) {
      const opt = document.createElement('option');
      opt.value = a.slug;
      const eff = a.effort ? ` ${a.effort}` : '';
      opt.textContent = `${a.name}${eff} (${a.short_commit})`;
      if (info.active && a.slug === info.active.slug) opt.selected = true;
      sel.append(opt);
    }
    if (info.active && info.active.model_id) {
      model = info.active.model_id;
      $('endpoint-model').value = model;
      document.documentElement.dataset.model = model;
      configureEndpoint();
    }
    runtimeLocked = Boolean(info.runtime_locked);
    if (runtimeLocked) {
      sel.disabled = true;
      btn.hidden = true;
      status.textContent = info.active ? `Locked · ${info.active.slug}` : 'Locked';
    } else {
      btn.hidden = false;
      status.textContent = info.active ? `Active: ${info.active.slug}` : '';
    }
    status.dataset.state = 'ready';
    box.hidden = false;
    controls();

    let hideProgressTimer = null;
    const progBox = $('switch-progress');
    const progTitle = $('switch-progress-title');
    const progStage = $('switch-progress-stage');
    const progPct = $('switch-progress-pct');
    const progElapsed = $('switch-progress-elapsed');
    const progFill = $('switch-progress-fill');
    const progWrap = $('switch-progress-bar-wrap');

    const renderSwitchProgress = (pct, stageText, elapsedSec, state = 'working') => {
      if (!progBox) return;
      const clamped = Math.max(0, Math.min(100, Math.round(pct)));
      progBox.hidden = false;
      progBox.dataset.state = state;
      if (stageText !== null && progStage) progStage.textContent = stageText;
      if (progPct) progPct.textContent = `${clamped}%`;
      if (progElapsed) progElapsed.textContent = `${elapsedSec.toFixed(1)} s`;
      if (progFill) progFill.style.width = `${clamped}%`;
      if (progWrap) progWrap.setAttribute('aria-valuenow', String(clamped));
    };

    const fallbackSwitchEstimate = elapsedSec => {
      if (elapsedSec < 1.2) {
        return {pct: 8 + elapsedSec * 12, text: 'Checking out bundle & releasing previous CUDA graph…'};
      }
      if (elapsedSec < 6.0) {
        return {pct: 22 + ((elapsedSec - 1.2) / 4.8) * 26, text: 'Loading block modules & preparing weights (GPU weights stay resident)…'};
      }
      if (elapsedSec < 22.0) {
        return {pct: 48 + ((elapsedSec - 6.0) / 16.0) * 30, text: 'Compiling CUDA extensions & capturing decode graph (first switch ~30–60s; cached ~3s)…'};
      }
      const tail = 78 + 16 * (1 - Math.exp(-(elapsedSec - 22.0) / 30.0));
      return {pct: Math.min(94, tail), text: 'Still compiling kernels / capturing CUDA graph — worker is active, GPU weights stay loaded…'};
    };

    btn.addEventListener('click', async () => {
      if (busy || checking || switching || runtimeLocked) return;
      const target = sel.value;
      if (!target) return;
      const targetLabel = sel.options[sel.selectedIndex]?.textContent || target;
      clearTimeout(hideProgressTimer);
      switching = true;
      controls();
      btn.textContent = 'Switching…';
      status.textContent = `Switching to ${target}…`;
      status.dataset.state = 'waiting';
      set('connection', `Switching to ${target}…`);
      $('connection').dataset.state = 'waiting';
      if (progTitle) progTitle.textContent = `Switching to ${targetLabel}`;

      const switchStart = performance.now();
      let serverProgress = null;
      let serverProgressSeenAt = switchStart;
      let progressEndpointAvailable = true;
      renderSwitchProgress(6, 'Starting hot-swap (keeping GPU weights loaded)…', 0, 'working');

      const tickTimer = setInterval(() => {
        const elapsedSec = (performance.now() - switchStart) / 1000;
        if (serverProgress && serverProgress.active) {
          const base = Number(serverProgress.percent) || 10;
          const cap = base < 25 ? 24 : base < 45 ? 44 : base < 78 ? 76 : 94;
          const stageAge = (performance.now() - serverProgressSeenAt) / 1000;
          const smooth = base + (cap - base) * (1 - Math.exp(-stageAge / 14));
          renderSwitchProgress(smooth, serverProgress.detail || 'Switching runtime…', elapsedSec, 'working');
        } else {
          const est = fallbackSwitchEstimate(elapsedSec);
          renderSwitchProgress(est.pct, est.text, elapsedSec, 'working');
        }
      }, 120);

      const pollProgress = async () => {
        if (!switching || !progressEndpointAvailable) return;
        try {
          const r = await fetch(apiURL(localProxy ? location.origin : endpoint, '/v1/runtime/switch/progress'), {cache: 'no-store'});
          if (r.status === 404) { progressEndpointAvailable = false; return; }
          if (!r.ok) return;
          const p = await r.json();
          if (p && p.active) {
            if (!serverProgress || serverProgress.stage !== p.stage || serverProgress.percent !== p.percent) {
              serverProgressSeenAt = performance.now();
            }
            serverProgress = p;
          }
        } catch { /* ignore transient poll errors */ }
      };
      const pollTimer = setInterval(() => { void pollProgress(); }, 400);
      void pollProgress();

      try {
        const sw = await fetch(apiURL(localProxy ? location.origin : endpoint, '/v1/runtime/switch'), {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({artifact: target}),
        });
        const data = await sw.json().catch(() => ({}));
        if (!sw.ok) throw new Error(data?.error?.message || `HTTP ${sw.status}`);
        const act = data.active;
        const elapsedSec = (performance.now() - switchStart) / 1000;
        model = act.model_id;
        $('endpoint-model').value = model;
        document.documentElement.dataset.model = model;
        newChat();
        configureEndpoint();
        const tm = act.timings || {};
        const t = tm.total_s ?? Number(elapsedSec.toFixed(2));
        const breakdown = tm.prepare_s !== undefined && tm.capture_s !== undefined
          ? ` (prepare ${tm.prepare_s}s · graph ${tm.capture_s}s)`
          : '';
        status.textContent = `Active: ${act.slug} (${t}s)`;
        status.dataset.state = 'ready';
        if (progTitle) progTitle.textContent = `Switched to ${targetLabel}`;
        renderSwitchProgress(100, `Ready${breakdown} — GPU weights stayed resident.`, elapsedSec, 'done');
        toast(`Switched backend to ${act.slug} (${t}s)`);
        hideProgressTimer = setTimeout(() => { if (progBox && !switching) progBox.hidden = true; }, 4200);
      } catch (err) {
        const elapsedSec = (performance.now() - switchStart) / 1000;
        status.textContent = `Switch failed: ${err.message}`;
        status.dataset.state = 'error';
        set('connection', 'Switch failed');
        $('connection').dataset.state = 'error';
        if (progTitle) progTitle.textContent = `Switch to ${targetLabel} failed`;
        renderSwitchProgress(100, err.message, elapsedSec, 'error');
      } finally {
        clearInterval(tickTimer);
        clearInterval(pollTimer);
        switching = false;
        btn.textContent = 'Switch';
        controls();
      }
    });
  } catch { /* Single-artifact server without /v1/runtimes; keep switcher hidden. */ }
}
void initHotSwapSwitcher();
