<script setup lang="ts">
import { ref, computed, watch, onMounted, onBeforeUnmount } from 'vue'

const q = ref(0.8)
const r = ref(8)
const seed = ref(42)
const progress = ref(0)
const playing = ref(true)

const N = 260
const canvasRef = ref<HTMLCanvasElement | null>(null)
let raf = 0
let last = 0
const W = 720
const H = 360

function mulberry32(a: number) {
  return function () {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function gaussian(rand: () => number) {
  let u = 0
  let v = 0
  while (u === 0) u = rand()
  while (v === 0) v = rand()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

const sim = computed(() => {
  const rand = mulberry32(seed.value)
  const qq = q.value
  const rr = r.value

  const truth: number[] = []
  const meas: number[] = []
  const est: number[] = []
  const sigma: number[] = []

  // 真实轨迹：平滑变化的位置
  for (let i = 0; i < N; i++) {
    truth.push(50 + 24 * Math.sin(i * 0.045) + 8 * Math.sin(i * 0.13 + 1))
    meas.push(truth[i] + gaussian(rand) * Math.sqrt(rr))
  }

  // 一维常速度卡尔曼滤波：状态 [位置, 速度]
  let px = meas[0]
  let pv = 0
  let p00 = rr
  let p01 = 0
  let p11 = 10
  let rmseMeas = 0
  let rmseEst = 0

  for (let i = 0; i < N; i++) {
    // 预测
    px = px + pv
    const n00 = p00 + 2 * p01 + p11 + qq * 0.25
    const n01 = p01 + p11 + qq * 0.5
    const n11 = p11 + qq
    p00 = n00
    p01 = n01
    p11 = n11

    // 更新
    const s = p00 + rr
    const k0 = p00 / s
    const k1 = p01 / s
    const y = meas[i] - px
    px = px + k0 * y
    pv = pv + k1 * y
    const np00 = (1 - k0) * p00
    const np01 = (1 - k0) * p01
    const np11 = p11 - k1 * p01
    p00 = np00
    p01 = np01
    p11 = np11

    est.push(px)
    sigma.push(Math.sqrt(Math.max(p00, 0)))
    rmseMeas += (meas[i] - truth[i]) ** 2
    rmseEst += (px - truth[i]) ** 2
  }

  return {
    truth,
    meas,
    est,
    sigma,
    rmseMeas: Math.sqrt(rmseMeas / N),
    rmseEst: Math.sqrt(rmseEst / N)
  }
})

const live = computed(() => {
  const i = Math.min(progress.value, N - 1)
  const d = sim.value
  return {
    truth: d.truth[i],
    meas: d.meas[i],
    est: d.est[i],
    sigma: d.sigma[i],
    errMeas: Math.abs(d.meas[i] - d.truth[i]),
    errEst: Math.abs(d.est[i] - d.truth[i])
  }
})

function draw() {
  const canvas = canvasRef.value
  if (!canvas) return
  const dpr = window.devicePixelRatio || 1
  const cssW = canvas.clientWidth || W
  const cssH = cssW * (H / W)
  canvas.width = Math.round(cssW * dpr)
  canvas.height = Math.round(cssH * dpr)
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.setTransform(dpr * (cssW / W), 0, 0, dpr * (cssH / H), 0, 0)

  ctx.fillStyle = '#0b1220'
  ctx.fillRect(0, 0, W, H)

  const padL = 44
  const padR = 16
  const padT = 22
  const padB = 30
  const plotW = W - padL - padR
  const plotH = H - padT - padB
  const yMin = 0
  const yMax = 100
  const xOf = (i: number) => padL + (i / (N - 1)) * plotW
  const yOf = (v: number) => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH

  // 网格
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)'
  ctx.fillStyle = 'rgba(148, 163, 184, 0.85)'
  ctx.font = '11px ui-monospace, Menlo, monospace'
  ctx.lineWidth = 1
  for (let v = 0; v <= 100; v += 20) {
    const y = yOf(v)
    ctx.beginPath()
    ctx.moveTo(padL, y)
    ctx.lineTo(W - padR, y)
    ctx.stroke()
    ctx.fillText(String(v), 10, y + 4)
  }
  for (let i = 0; i <= N; i += 50) {
    const x = xOf(Math.min(i, N - 1))
    ctx.beginPath()
    ctx.moveTo(x, padT)
    ctx.lineTo(x, H - padB)
    ctx.stroke()
    ctx.fillText(`t=${i}`, x - 12, H - 10)
  }

  const d = sim.value
  const p = Math.min(progress.value, N - 1)

  // ±2σ 置信区间
  ctx.beginPath()
  for (let i = 0; i <= p; i++) {
    const y = yOf(d.est[i] + 2 * d.sigma[i])
    if (i === 0) ctx.moveTo(xOf(i), y)
    else ctx.lineTo(xOf(i), y)
  }
  for (let i = p; i >= 0; i--) {
    ctx.lineTo(xOf(i), yOf(d.est[i] - 2 * d.sigma[i]))
  }
  ctx.closePath()
  ctx.fillStyle = 'rgba(34, 211, 238, 0.14)'
  ctx.fill()

  // 真实轨迹
  ctx.strokeStyle = '#4ade80'
  ctx.lineWidth = 2
  ctx.beginPath()
  for (let i = 0; i <= p; i++) {
    const x = xOf(i)
    const y = yOf(d.truth[i])
    if (i === 0) ctx.moveTo(x, y)
    else ctx.lineTo(x, y)
  }
  ctx.stroke()

  // 观测值散点
  ctx.fillStyle = 'rgba(248, 113, 113, 0.75)'
  for (let i = 0; i <= p; i++) {
    ctx.beginPath()
    ctx.arc(xOf(i), yOf(d.meas[i]), 2, 0, Math.PI * 2)
    ctx.fill()
  }

  // 滤波估计
  ctx.strokeStyle = '#38bdf8'
  ctx.lineWidth = 2.5
  ctx.beginPath()
  for (let i = 0; i <= p; i++) {
    const x = xOf(i)
    const y = yOf(d.est[i])
    if (i === 0) ctx.moveTo(x, y)
    else ctx.lineTo(x, y)
  }
  ctx.stroke()

  // 播放头
  const px = xOf(p)
  ctx.strokeStyle = 'rgba(250, 250, 252, 0.35)'
  ctx.setLineDash([4, 4])
  ctx.beginPath()
  ctx.moveTo(px, padT)
  ctx.lineTo(px, H - padB)
  ctx.stroke()
  ctx.setLineDash([])

  // 图例
  const legend = [
    ['#4ade80', '真实位置'],
    ['#f87171', '带噪观测'],
    ['#38bdf8', '卡尔曼估计 ±2σ']
  ]
  let lx = padL + 10
  legend.forEach(([color, text]) => {
    ctx.fillStyle = color as string
    ctx.beginPath()
    ctx.arc(lx, 14, 4, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillStyle = 'rgba(226, 232, 240, 0.9)'
    ctx.fillText(text, lx + 9, 18)
    lx += ctx.measureText(text as string).width + 34
  })
}

function loop(t: number) {
  if (!last) last = t
  const dt = t - last
  last = t
  if (playing.value) {
    if (dt > 30) {
      progress.value = Math.min(N - 1, progress.value + 3)
      if (progress.value >= N - 1) playing.value = false
    }
  }
  draw()
  raf = requestAnimationFrame(loop)
}

function togglePlay() {
  if (progress.value >= N - 1) progress.value = 0
  playing.value = !playing.value
}

function resample() {
  seed.value += 1
  progress.value = 0
  playing.value = true
}

function onScrub(e: Event) {
  progress.value = Number((e.target as HTMLInputElement).value)
  playing.value = false
}

onMounted(() => {
  raf = requestAnimationFrame(loop)
  if (canvasRef.value) {
    new ResizeObserver(draw).observe(canvasRef.value)
  }
})

onBeforeUnmount(() => cancelAnimationFrame(raf))

watch([q, r, seed], () => {
  draw()
})
</script>

<template>
  <div class="kf-demo">
    <div class="kf-top">
      <canvas ref="canvasRef" aria-label="卡尔曼滤波实时曲线"></canvas>
    </div>
    <div class="kf-readout">
      <div><span>真实</span><b>{{ live.truth.toFixed(2) }}</b></div>
      <div><span>观测</span><b class="red">{{ live.meas.toFixed(2) }}</b></div>
      <div><span>估计</span><b class="cyan">{{ live.est.toFixed(2) }} ± {{ (2 * live.sigma).toFixed(2) }}</b></div>
      <div><span>观测 RMSE</span><b class="red">{{ sim.rmseMeas.toFixed(2) }}</b></div>
      <div><span>滤波 RMSE</span><b class="green">{{ sim.rmseEst.toFixed(2) }}</b></div>
    </div>
    <div class="kf-controls">
      <label><span>过程噪声 Q</span><input v-model.number="q" type="range" min="0.01" max="8" step="0.01" /><b>{{ q.toFixed(2) }}</b></label>
      <label><span>观测噪声 R</span><input v-model.number="r" type="range" min="0.5" max="40" step="0.5" /><b>{{ r.toFixed(1) }}</b></label>
    </div>
    <div class="kf-actions">
      <button type="button" @click="togglePlay">{{ playing ? '⏸ 暂停' : '▶ 播放' }}</button>
      <button type="button" @click="resample">🎲 重新采样</button>
      <input
        class="kf-scrub"
        type="range"
        min="0"
        :max="N - 1"
        :value="progress"
        aria-label="时间进度"
        @input="onScrub"
      />
    </div>
  </div>
</template>

<style scoped>
.kf-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}

.kf-top canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}

.kf-readout {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 18px;
  margin-top: 12px;
  font-size: 13px;
}

.kf-readout div {
  display: flex;
  gap: 6px;
}

.kf-readout span {
  color: var(--vp-c-text-2);
}

.kf-readout b {
  font-variant-numeric: tabular-nums;
}

.kf-readout .red { color: #f87171; }
.kf-readout .cyan { color: #38bdf8; }
.kf-readout .green { color: #4ade80; }

.kf-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 10px 24px;
  margin-top: 12px;
}

.kf-controls label {
  display: grid;
  grid-template-columns: 110px 1fr 52px;
  align-items: center;
  gap: 8px;
  font-size: 13px;
}

.kf-controls input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}

.kf-controls b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.kf-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 12px;
}

.kf-actions button {
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  padding: 6px 12px;
  font-size: 13px;
  background: var(--vp-c-bg);
  cursor: pointer;
}

.kf-actions button:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}

.kf-scrub {
  flex: 1;
  min-width: 140px;
  accent-color: var(--vp-c-brand-1);
}

@media (max-width: 640px) {
  .kf-demo { padding: 10px; }
  .kf-controls label { grid-template-columns: 90px 1fr 46px; font-size: 12px; }
}
</style>
