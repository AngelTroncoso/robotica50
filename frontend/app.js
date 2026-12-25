// =====================================================
// ROBOTICA — NEURAL PENDULUM CONTROL SYSTEM
// app.js — vanilla JS, no frameworks
// =====================================================

const API_BASE = '';

// --- STATE ---
let animationTimer = null;
let currentStep = 0;
let trajectory = [];
let chart = null;
let chartLabels = [];
let chartTheta = [];
let chartOmega = [];
let chartReward = [];
let lastResponse = null;

// --- DOM REFS ---
let launchBtn, resetBtn, stepsSlider, stepsValue, seedInput;
let statusMsg, pendulumCanvas, pendulumCtx;
let telemetryLog;
let valTheta, valOmega, valTorque, valViability, valReward;
let barTheta, barOmega, barTorque, barViability, barReward;
let metricViability;
let summaryCards;
let subtitleEl;
let geminiModelRow, geminiModelSelect;
let nvidiaModelRow, nvidiaModelSelect;
let openrouterModelRow, openrouterModelSelect;
let liveInsightEl, learningDiagnosisEl;
let cycleNodes;

// =====================================================
// TYPEWRITER EFFECT
// =====================================================

const TYPEWRITER_MESSAGES = [
  'INITIALIZING NEURAL INTERFACE...',
  'SYSTEM READY.',
  'SELECT BRAIN AND LAUNCH EPISODE.'
];

let twMsgIndex = 0;
let twCharIndex = 0;
let twDeleting = false;
let twTimer = null;

function runTypewriter() {
  const msg = TYPEWRITER_MESSAGES[twMsgIndex];

  if (!twDeleting) {
    subtitleEl.textContent = msg.slice(0, twCharIndex + 1);
    twCharIndex++;
    if (twCharIndex >= msg.length) {
      twDeleting = false;
      twTimer = setTimeout(() => {
        twDeleting = true;
        twTimer = setTimeout(runTypewriter, 80);
      }, 2000);
      return;
    }
  } else {
    subtitleEl.textContent = msg.slice(0, twCharIndex - 1);
    twCharIndex--;
    if (twCharIndex <= 0) {
      twDeleting = false;
      twMsgIndex = (twMsgIndex + 1) % TYPEWRITER_MESSAGES.length;
      twCharIndex = 0;
      twTimer = setTimeout(runTypewriter, 300);
      return;
    }
  }

  twTimer = setTimeout(runTypewriter, twDeleting ? 40 : 80);
}

// =====================================================
// PENDULUM CANVAS
// =====================================================

const TRAIL_LENGTH = 10;
const pendulumTrail = [];

function drawPendulum(theta, trailPoints) {
  const W = pendulumCanvas.width;
  const H = pendulumCanvas.height;
  const ctx = pendulumCtx;

  // Clear
  ctx.fillStyle = '#050510';
  ctx.fillRect(0, 0, W, H);

  // Subtle grid
  ctx.strokeStyle = 'rgba(0, 245, 255, 0.05)';
  ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 40) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
  }
  for (let y = 0; y < H; y += 40) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  const pivotX = W / 2;
  const pivotY = H * 0.25;
  const rodLen = H * 0.38;

  // Safe-zone arc: ±15° (green)
  ctx.beginPath();
  ctx.moveTo(pivotX, pivotY);
  const safeAngle = 15 * Math.PI / 180;
  ctx.arc(pivotX, pivotY, rodLen, -Math.PI / 2 - safeAngle, -Math.PI / 2 + safeAngle);
  ctx.closePath();
  ctx.fillStyle = 'rgba(0, 255, 136, 0.15)';
  ctx.fill();

  // Danger-zone arcs: >±60° (red)
  const dangerAngle = 60 * Math.PI / 180;
  // Left danger
  ctx.beginPath();
  ctx.moveTo(pivotX, pivotY);
  ctx.arc(pivotX, pivotY, rodLen, -Math.PI / 2 + dangerAngle, Math.PI / 2);
  ctx.closePath();
  ctx.fillStyle = 'rgba(255, 0, 110, 0.08)';
  ctx.fill();
  // Right danger
  ctx.beginPath();
  ctx.moveTo(pivotX, pivotY);
  ctx.arc(pivotX, pivotY, rodLen, -Math.PI / 2, -Math.PI / 2 - dangerAngle);
  ctx.closePath();
  ctx.fillStyle = 'rgba(255, 0, 110, 0.08)';
  ctx.fill();

  // Draw trail (last positions)
  if (trailPoints && trailPoints.length > 1) {
    for (let i = 0; i < trailPoints.length; i++) {
      const t = trailPoints[i];
      const mx = pivotX + rodLen * Math.sin(t);
      const my = pivotY + rodLen * Math.cos(t);
      const alpha = (i / trailPoints.length) * 0.5;
      ctx.beginPath();
      ctx.arc(mx, my, 4, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(191, 0, 255, ${alpha})`;
      ctx.fill();
    }
  }

  // Current mass position
  const massX = pivotX + rodLen * Math.sin(theta);
  const massY = pivotY + rodLen * Math.cos(theta);

  // Rod (gradient + glow)
  const grad = ctx.createLinearGradient(pivotX, pivotY, massX, massY);
  grad.addColorStop(0, 'rgba(0, 245, 255, 0.4)');
  grad.addColorStop(1, '#00f5ff');

  ctx.save();
  ctx.shadowBlur = 15;
  ctx.shadowColor = '#00f5ff';
  ctx.beginPath();
  ctx.moveTo(pivotX, pivotY);
  ctx.lineTo(massX, massY);
  ctx.strokeStyle = grad;
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.restore();

  // Mass ball
  ctx.save();
  ctx.shadowBlur = 20;
  ctx.shadowColor = '#bf00ff';
  ctx.beginPath();
  ctx.arc(massX, massY, 10, 0, Math.PI * 2);
  ctx.fillStyle = '#bf00ff';
  ctx.fill();
  ctx.restore();

  // Pivot dot
  ctx.save();
  ctx.shadowBlur = 10;
  ctx.shadowColor = '#00f5ff';
  ctx.beginPath();
  ctx.arc(pivotX, pivotY, 6, 0, Math.PI * 2);
  ctx.fillStyle = '#00f5ff';
  ctx.fill();
  ctx.restore();

  // Pivot base rail
  ctx.strokeStyle = 'rgba(0, 245, 255, 0.4)';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(pivotX - 30, pivotY);
  ctx.lineTo(pivotX + 30, pivotY);
  ctx.stroke();
}

// =====================================================
// CHART SETUP
// =====================================================

function initChart() {
  if (chart) {
    chart.destroy();
    chart = null;
  }

  chartLabels = [];
  chartTheta = [];
  chartOmega = [];
  chartReward = [];

  const ctx2 = document.getElementById('trajectory-chart').getContext('2d');

  chart = new Chart(ctx2, {
    type: 'line',
    data: {
      labels: chartLabels,
      datasets: [
        {
          label: 'θ Angle (rad)',
          data: chartTheta,
          borderColor: '#00f5ff',
          backgroundColor: 'rgba(0, 245, 255, 0.05)',
          borderWidth: 1.5,
          pointRadius: 0,
          tension: 0.3,
          yAxisID: 'yLeft',
        },
        {
          label: 'ω Velocity (rad/s)',
          data: chartOmega,
          borderColor: '#bf00ff',
          backgroundColor: 'rgba(191, 0, 255, 0.05)',
          borderWidth: 1.5,
          pointRadius: 0,
          tension: 0.3,
          yAxisID: 'yRight',
        },
        {
          label: 'Reward',
          data: chartReward,
          borderColor: '#00ff88',
          backgroundColor: 'rgba(0, 255, 136, 0.05)',
          borderWidth: 1.5,
          pointRadius: 0,
          tension: 0.3,
          yAxisID: 'yRight',
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: {
        legend: {
          labels: {
            color: '#6060a0',
            font: { family: 'Share Tech Mono', size: 10 },
            boxWidth: 12,
          },
        },
        tooltip: {
          enabled: true,
          backgroundColor: 'rgba(0, 10, 30, 0.95)',
          titleColor: '#00f5ff',
          bodyColor: '#e0e0ff',
          borderColor: 'rgba(0, 245, 255, 0.3)',
          borderWidth: 1,
        },
      },
      scales: {
        x: {
          ticks: { color: '#6060a0', font: { size: 9 }, maxTicksLimit: 10 },
          grid: { color: 'rgba(0, 245, 255, 0.07)' },
        },
        yLeft: {
          type: 'linear',
          position: 'left',
          ticks: { color: '#00f5ff', font: { size: 9 } },
          grid: { color: 'rgba(0, 245, 255, 0.07)' },
          title: { display: true, text: 'θ (rad)', color: '#00f5ff', font: { size: 9 } },
        },
        yRight: {
          type: 'linear',
          position: 'right',
          ticks: { color: '#bf00ff', font: { size: 9 } },
          grid: { drawOnChartArea: false },
          title: { display: true, text: 'ω / reward', color: '#bf00ff', font: { size: 9 } },
        },
      },
    },
  });
}

// =====================================================
// TELEMETRY UPDATE
// =====================================================

function updateTelemetry(step) {
  const theta = step.theta;
  const omega = step.omega;
  const torque = step.torque;
  const viability = step.viability;
  const reward = step.reward;

  // Values
  valTheta.textContent = theta.toFixed(4) + ' rad';
  valOmega.textContent = omega.toFixed(4) + ' rad/s';
  valTorque.textContent = torque.toFixed(4) + ' N·m';
  valViability.textContent = (viability * 100).toFixed(1) + '%';
  valReward.textContent = reward.toFixed(4);

  // Bar widths
  const thetaPct = Math.min(100, (Math.abs(theta) / Math.PI) * 100);
  const omegaPct = Math.min(100, (Math.abs(omega) / 10) * 100);
  const torquePct = Math.min(100, (Math.abs(torque) / 5) * 100);
  const viabilityPct = Math.min(100, viability * 100);
  const rewardPct = Math.min(100, Math.max(0, (reward + 2) / 4 * 100));

  barTheta.style.width = thetaPct + '%';
  barOmega.style.width = omegaPct + '%';
  barTorque.style.width = torquePct + '%';
  barViability.style.width = viabilityPct + '%';
  barReward.style.width = rewardPct + '%';

  // Bar colors: theta/torque turn pink when high
  barTheta.style.background = thetaPct > 70 ? 'var(--pink)' : 'var(--cyan)';
  barOmega.style.background = omegaPct > 70 ? 'var(--violet)' : 'var(--cyan)';

  // Danger indicator on viability
  if (viability < 0.5) {
    metricViability.classList.add('danger');
  } else {
    metricViability.classList.remove('danger');
  }

  // Log line
  const line = document.createElement('div');
  line.textContent = `[${String(step.t).padStart(3, '0')}] θ=${theta.toFixed(3)} ω=${omega.toFixed(3)} τ=${torque.toFixed(2)} v=${viability.toFixed(2)} r=${reward.toFixed(3)}`;
  telemetryLog.appendChild(line);
  telemetryLog.scrollTop = telemetryLog.scrollHeight;
}

// =====================================================
// CHART UPDATE
// =====================================================

function updateChart(step) {
  chartLabels.push(step.t);
  chartTheta.push(step.theta);
  chartOmega.push(step.omega);
  chartReward.push(step.reward);
  chart.update('none');
}

// =====================================================
// ANIMATION LOOP
// =====================================================

function startAnimation(trajectoryData) {
  currentStep = 0;
  trajectory = trajectoryData;
  pendulumTrail.length = 0;

  initChart();
  setStatus('ANIMATING — STEP 0 / ' + trajectory.length, 'loading');

  animationTimer = setInterval(() => {
    if (currentStep >= trajectory.length) {
      clearInterval(animationTimer);
      animationTimer = null;
      setStatus('EPISODE COMPLETE ✓', 'done');
      showSummary(lastResponse);
      return;
    }

    const step = trajectory[currentStep];

    // Update trail
    pendulumTrail.push(step.theta);
    if (pendulumTrail.length > TRAIL_LENGTH) {
      pendulumTrail.shift();
    }

    drawPendulum(step.theta, pendulumTrail.slice(0, -1));
    updateTelemetry(step);
    updateChart(step);
    updateEmbodiedInsight(step);

    setStatus('ANIMATING — STEP ' + (currentStep + 1) + ' / ' + trajectory.length, 'loading');
    currentStep++;
  }, 50);
}

// =====================================================
// EMBODIED INSIGHT & LEARNING DIAGNOSIS
// =====================================================

function setCycleActive(index) {
  if (!cycleNodes) return;
  cycleNodes.forEach((node, i) => {
    node.classList.toggle('active', i === index);
  });
}

function updateEmbodiedInsight(step) {
  if (!liveInsightEl) return;

  const deg = (step.theta * 180) / Math.PI;
  const absDeg = Math.abs(deg);
  const side = Math.abs(deg) < 0.5 ? 'en equilibrio vertical' : deg > 0 ? 'inclinado a la derecha' : 'inclinado a la izquierda';
  const zone = absDeg <= 15 ? 'ZONA SEGURA (±15°)' : absDeg >= 60 ? 'ZONA CRÍTICA (>±60°)' : 'ZONA DE CORRECCIÓN';

  const torqueDir =
    Math.abs(step.torque) < 0.05
      ? 'sin empuje neto'
      : step.torque > 0
        ? 'empuja hacia la derecha'
        : 'empuja hacia la izquierda';

  const clampNote = step.clamped ? ' [TORQUE LIMITADO A ±5 N·m]' : '';
  const energyText = typeof step.energy === 'number' ? ` · Energía ${(step.energy * 100).toFixed(1)}%` : '';
  const tempText = typeof step.temperature === 'number' ? ` · Temp ${(step.temperature * 100).toFixed(1)}%` : '';

  setCycleActive(step.t % 4);

  liveInsightEl.textContent =
    `Paso ${step.t}: péndulo ${side} (${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°, ${zone}) a ω=${step.omega.toFixed(2)} rad/s. ` +
    `El cerebro aplicó τ=${step.torque.toFixed(2)} N·m (${torqueDir})${clampNote}. ` +
    `Viabilidad ${(step.viability * 100).toFixed(1)}%${energyText}${tempText}. ` +
    `Recompensa r=${step.reward.toFixed(3)} enviada a learn_step() como retroalimentación.`;
}

function updateLearningDiagnosis(response) {
  if (!learningDiagnosisEl || !response || !response.trajectory || response.trajectory.length === 0) return;

  setCycleActive(-1);
  const traj = response.trajectory;
  const n = traj.length;
  const last = traj[n - 1];
  const fell = Math.abs(last.theta) > Math.PI / 2;

  const avgAbsDeg = traj.reduce((acc, s) => acc + Math.abs((s.theta * 180) / Math.PI), 0) / n;

  if (n < 4) {
    learningDiagnosisEl.textContent =
      `Episodio corto (${n} pasos). Desviación media |θ|=${avgAbsDeg.toFixed(1)}°. Aumenta MAX STEPS para observar la adaptación paso a paso.`;
    return;
  }

  const mid = Math.floor(n / 2);
  const firstHalf = traj.slice(0, mid);
  const secondHalf = traj.slice(mid);
  const meanR1 = firstHalf.reduce((a, s) => a + s.reward, 0) / firstHalf.length;
  const meanR2 = secondHalf.reduce((a, s) => a + s.reward, 0) / secondHalf.length;
  const delta = meanR2 - meanR1;

  const brainName = response.brain_used.toUpperCase();
  const outcome = response.safe_stop_triggered
    ? 'Detenido por homeostasis (viabilidad < 20%).'
    : fell
      ? `El péndulo cayó en el paso ${n} (>±90°).`
      : `Sobrevivió los ${n} pasos sin caer.`;

  const trend =
    brainName === 'DUMMY'
      ? `Modo DUMMY (política aleatoria): no aprende del historial; diferencia 2.ª vs 1.ª mitad = ${delta >= 0 ? '+' : ''}${delta.toFixed(3)}.`
      : delta > 0.02
        ? `Aprendizaje en contexto positivo: la recompensa media mejoró de ${meanR1.toFixed(3)} a ${meanR2.toFixed(3)} (+${delta.toFixed(3)}) en la segunda mitad.`
        : delta < -0.02
          ? `Deriva detectada: la recompensa media bajó de ${meanR1.toFixed(3)} a ${meanR2.toFixed(3)} (${delta.toFixed(3)}) al acumular inclinación.`
          : `Comportamiento estable: recompensa media de ${meanR1.toFixed(3)} a ${meanR2.toFixed(3)}.`;

  learningDiagnosisEl.textContent =
    `${outcome} Desviación angular media: ${avgAbsDeg.toFixed(1)}°. ${trend}`;
}

// =====================================================
// STATUS HELPER
// =====================================================

function setStatus(msg, type) {
  statusMsg.className = '';
  statusMsg.textContent = '';

  if (type === 'loading') {
    const spinner = document.createElement('span');
    spinner.className = 'spinner';
    statusMsg.appendChild(spinner);
    statusMsg.appendChild(document.createTextNode(msg));
    statusMsg.classList.add('status-loading');
  } else if (type === 'error') {
    statusMsg.textContent = '✖ ' + msg;
    statusMsg.classList.add('status-error');
  } else if (type === 'done') {
    statusMsg.textContent = '✔ ' + msg;
    statusMsg.classList.add('status-done');
  } else {
    statusMsg.textContent = msg;
  }
}

// =====================================================
// API CALL
// =====================================================

async function launchEpisode() {
  const brainRadio = document.querySelector('input[name="brain"]:checked');
  const brain = brainRadio ? brainRadio.value : 'dummy';
  const steps = parseInt(stepsSlider.value, 10);
  const seed = parseInt(seedInput.value, 10) || 42;
  const geminiModel = geminiModelSelect.value;
  const nvidiaModel = nvidiaModelSelect.value;
  const openrouterModel = openrouterModelSelect.value;

  launchBtn.disabled = true;
  setStatus('CONNECTING TO API...', 'loading');
  telemetryLog.innerHTML = '';

  // Hide summary cards
  document.querySelectorAll('.summary-card').forEach(c => c.classList.remove('visible'));

  const body = {
    brain,
    max_steps: steps,
    seed,
    brain_timeout_ms: brain === 'dummy' ? 50 : 15000,
  };

  if (brain === 'gemini') {
    body.gemini_model = geminiModel;
  } else if (brain === 'nvidia') {
    body.nvidia_model = nvidiaModel;
  } else if (brain === 'openrouter') {
    body.openrouter_model = openrouterModel;
  }

  try {
    setStatus('RUNNING EPISODE — PLEASE WAIT...', 'loading');

    const res = await fetch(API_BASE + '/episode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(errData.detail || 'HTTP ' + res.status);
    }

    const data = await res.json();
    lastResponse = data;

    setStatus('DATA RECEIVED — STARTING ANIMATION', 'loading');
    startAnimation(data.trajectory);

  } catch (err) {
    setStatus(err.message || 'Network error', 'error');
    launchBtn.disabled = false;
  }
}

// =====================================================
// SUMMARY
// =====================================================

function easeOutQuad(t) {
  return t * (2 - t);
}

function animateCount(el, targetValue, suffix, duration) {
  const isFloat = typeof targetValue === 'number' && !Number.isInteger(targetValue);
  const start = performance.now();
  const startVal = 0;

  function tick(now) {
    const elapsed = now - start;
    const progress = Math.min(elapsed / duration, 1);
    const eased = easeOutQuad(progress);
    const current = startVal + (targetValue - startVal) * eased;

    if (isFloat) {
      el.textContent = current.toFixed(2) + (suffix || '');
    } else {
      el.textContent = Math.round(current) + (suffix || '');
    }

    if (progress < 1) {
      requestAnimationFrame(tick);
    } else {
      if (isFloat) {
        el.textContent = targetValue.toFixed(2) + (suffix || '');
      } else {
        el.textContent = Math.round(targetValue) + (suffix || '');
      }
    }
  }

  requestAnimationFrame(tick);
}

function showSummary(response) {
  if (!response) return;

  launchBtn.disabled = false;

  // Card configs
  const cards = [
    {
      id: 'cv-steps',
      value: response.total_steps,
      suffix: '',
      color: response.total_steps > 50 ? 'var(--green)' : 'var(--violet)',
      numeric: true,
    },
    {
      id: 'cv-reward',
      value: response.total_reward,
      suffix: '',
      color: response.total_reward > -5 ? 'var(--green)' : 'var(--pink)',
      numeric: true,
      float: true,
    },
    {
      id: 'cv-clamps',
      value: response.clamp_count,
      suffix: '',
      color: response.clamp_count === 0 ? 'var(--green)' : 'var(--pink)',
      numeric: true,
    },
    {
      id: 'cv-watchdog',
      value: response.watchdog_count,
      suffix: '',
      color: response.watchdog_count === 0 ? 'var(--green)' : 'var(--pink)',
      numeric: true,
    },
    {
      id: 'cv-latency',
      value: response.mean_latency_ms,
      suffix: 'ms',
      color: response.mean_latency_ms < 100 ? 'var(--green)' : response.mean_latency_ms < 1000 ? 'var(--violet)' : 'var(--pink)',
      numeric: true,
      float: true,
    },
    {
      id: 'cv-brain',
      value: null,
      text: response.brain_used.toUpperCase(),
      color: 'var(--cyan)',
      numeric: false,
    },
  ];

  const cardEls = document.querySelectorAll('.summary-card');

  cards.forEach((cfg, idx) => {
    const valEl = document.getElementById(cfg.id);
    if (!valEl) return;

    valEl.style.color = cfg.color;
    valEl.style.textShadow = '';

    if (cfg.numeric) {
      animateCount(valEl, cfg.value, cfg.suffix, 800);
    } else {
      valEl.textContent = cfg.text;
    }

    // Stagger visibility
    setTimeout(() => {
      if (cardEls[idx]) {
        cardEls[idx].classList.add('visible');
      }
    }, idx * 100);
  });

  updateLearningDiagnosis(response);
}

// =====================================================
// RESET
// =====================================================

function resetAll() {
  // Stop animation
  if (animationTimer) {
    clearInterval(animationTimer);
    animationTimer = null;
  }

  // Reset state
  currentStep = 0;
  trajectory = [];
  pendulumTrail.length = 0;
  lastResponse = null;

  // Clear canvas
  if (pendulumCtx) {
    pendulumCtx.fillStyle = '#050510';
    pendulumCtx.fillRect(0, 0, pendulumCanvas.width, pendulumCanvas.height);
    // Draw idle pendulum upright
    drawPendulum(0, []);
  }

  // Destroy chart
  if (chart) {
    chart.destroy();
    chart = null;
  }

  // Clear telemetry
  telemetryLog.innerHTML = '';
  valTheta.textContent = '—';
  valOmega.textContent = '—';
  valTorque.textContent = '—';
  valViability.textContent = '—';
  valReward.textContent = '—';
  barTheta.style.width = '0%';
  barOmega.style.width = '0%';
  barTorque.style.width = '0%';
  barViability.style.width = '0%';
  barReward.style.width = '0%';
  metricViability.classList.remove('danger');

  // Hide summary cards
  document.querySelectorAll('.summary-card').forEach(c => c.classList.remove('visible'));

  // Reset embodied insights
  setCycleActive(-1);
  if (liveInsightEl) {
    liveInsightEl.textContent =
      'Lanza un episodio para ver paso a paso qué percibe el agente, qué torque aplica y cómo reacciona su cuerpo.';
  }
  if (learningDiagnosisEl) {
    learningDiagnosisEl.textContent =
      'Al finalizar el episodio se compara la 1.ª mitad vs 2.ª mitad para evaluar si el modelo logró estabilizar el péndulo (θ → 0).';
  }

  // Reset status
  setStatus('SYSTEM IDLE — SELECT BRAIN AND LAUNCH', '');
  launchBtn.disabled = false;
}

// =====================================================
// BRAIN SELECTION HANDLER
// =====================================================

let nvidiaModelsLoaded = false;

async function loadNvidiaModels() {
  if (nvidiaModelsLoaded || !nvidiaModelSelect) return;
  try {
    const res = await fetch(API_BASE + '/nvidia/models');
    if (!res.ok) return;
    const data = await res.json();
    if (!Array.isArray(data.models) || data.models.length === 0) return;

    nvidiaModelSelect.innerHTML = '';
    data.models.forEach((modelId, idx) => {
      const opt = document.createElement('option');
      opt.value = modelId;
      opt.textContent = modelId;
      if (idx === 0) opt.selected = true;
      nvidiaModelSelect.appendChild(opt);
    });
    nvidiaModelsLoaded = true;
  } catch {
    // Keep fallback options if live fetch fails
  }
}

function onBrainChange() {
  const brainRadio = document.querySelector('input[name="brain"]:checked');
  const brain = brainRadio ? brainRadio.value : 'dummy';

  if (brain === 'dummy') {
    stepsSlider.value = 200;
    stepsValue.textContent = '200';
  } else {
    stepsSlider.value = 30;
    stepsValue.textContent = '30';
  }

  geminiModelRow.style.display = brain === 'gemini' ? 'block' : 'none';
  nvidiaModelRow.style.display = brain === 'nvidia' ? 'block' : 'none';
  openrouterModelRow.style.display = brain === 'openrouter' ? 'block' : 'none';

  if (brain === 'nvidia') {
    loadNvidiaModels();
  }
}

// =====================================================
// INIT
// =====================================================

document.addEventListener('DOMContentLoaded', () => {
  // Grab DOM refs
  launchBtn = document.getElementById('launch-btn');
  resetBtn = document.getElementById('reset-btn');
  stepsSlider = document.getElementById('steps-slider');
  stepsValue = document.getElementById('steps-value');
  seedInput = document.getElementById('seed-input');
  statusMsg = document.getElementById('status-msg');
  pendulumCanvas = document.getElementById('pendulum-canvas');
  pendulumCtx = pendulumCanvas.getContext('2d');
  telemetryLog = document.getElementById('telemetry-log');
  subtitleEl = document.getElementById('subtitle');
  geminiModelRow = document.getElementById('gemini-model-row');
  geminiModelSelect = document.getElementById('gemini-model');
  nvidiaModelRow = document.getElementById('nvidia-model-row');
  nvidiaModelSelect = document.getElementById('nvidia-model');
  openrouterModelRow = document.getElementById('openrouter-model-row');
  openrouterModelSelect = document.getElementById('openrouter-model');
  liveInsightEl = document.getElementById('live-insight-text');
  learningDiagnosisEl = document.getElementById('learning-diagnosis-text');
  cycleNodes = [
    document.getElementById('cycle-perceive'),
    document.getElementById('cycle-decide'),
    document.getElementById('cycle-step'),
    document.getElementById('cycle-learn'),
  ].filter(Boolean);

  valTheta = document.getElementById('val-theta');
  valOmega = document.getElementById('val-omega');
  valTorque = document.getElementById('val-torque');
  valViability = document.getElementById('val-viability');
  valReward = document.getElementById('val-reward');

  barTheta = document.getElementById('bar-theta');
  barOmega = document.getElementById('bar-omega');
  barTorque = document.getElementById('bar-torque');
  barViability = document.getElementById('bar-viability');
  barReward = document.getElementById('bar-reward');

  metricViability = document.getElementById('metric-viability');

  // Initial pendulum draw
  drawPendulum(0, []);

  // Event listeners
  launchBtn.addEventListener('click', launchEpisode);
  resetBtn.addEventListener('click', resetAll);

  stepsSlider.addEventListener('input', () => {
    stepsValue.textContent = stepsSlider.value;
  });

  document.querySelectorAll('input[name="brain"]').forEach(radio => {
    radio.addEventListener('change', onBrainChange);
  });

  // Start typewriter
  runTypewriter();
});
