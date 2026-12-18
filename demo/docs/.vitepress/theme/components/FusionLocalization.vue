<script setup lang="ts">
import { ref, computed, watch, onMounted, onBeforeUnmount } from 'vue'

const gnssNoise = ref(3)
const imuDrift = ref(1.2)
const gain = ref(0.12)
const playing = ref(true)
const progress = ref(0)

const N = 260
const W = 720
const H = 440
const canvasRef = ref<HTMLCanvasElement | null>(null)
let raf = 0
let last = 0
let ro: ResizeObserver | null = null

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

// 定义视野范围
const xMin = -85
const xMax = 85
const yMin = -62
const yMax = 62

const inTunnel = (x: number, y: number) => y > 30 && Math.abs(x) < 35

const sim = computed(() => {
  const rand = mulberry32(7)
  const truth: [number, number][] = []
  const gnss: ([number, number] | null)[] = []
  const dead: [number, number][] = []
  const fused: [number, number][] = []

  let dx = 0
  let dy = 0
  let fx = 0
  let fy = 0
  let bias = 0
  let errDead = 0
  let errFused = 0
  let errGnss = 0
  let gnssCount = 0

  for (let i = 0; i < N; i++) {
    const a = i * 0.024
    const x = 65 * Math.cos(a)
    const y = 45 * Math.sin(a)
    const vx = -65 * Math.sin(a) * 0.024
    const vy = 45 * Math.cos(a) * 0.024
    const v = Math.hypot(vx, vy)
    const heading = Math.atan2(vy, vx)
    truth.push([x, y])

    if (i === 0) {
      dx = x
      dy = y
      fx = x
      fy = y
      dead.push([dx, dy])
      fused.push([fx, fy])
      gnss.push(inTunnel(x, y) ? null : [x, y])
      continue
    }

    // IMU / 里程计推算（带缓慢航向漂移）
    bias += gaussian(rand) * 0.0012 * imuDrift.value
    const measuredHeading = heading + bias
    dx += v * Math.cos(measuredHeading)
    dy += v * Math.sin(measuredHeading)
    dead.push([dx, dy])

    // 融合：IMU 推算 + GNSS 观测修正
    fx += v * Math.cos(measuredHeading)
    fy += v * Math.sin(measuredHeading)

    let g: [number, number] | null = null
    if (!inTunnel(x, y)) {
      g = [
        x + gaussian(rand) * gnssNoise.value,
        y + gaussian(rand) * gnssNoise.value
      ]
      const k = gain.value
      fx += (g[0] - fx) * k
      fy += (g[1] - fy) * k
      errGnss += (g[0] - x) ** 2 + (g[1] - y) ** 2
      gnssCount++
    }
    gnss.push(g)
    fused.push([fx, fy])

    errDead += (dx - x) ** 2 + (dy - y) ** 2
    errFused += (fx - x) ** 2 + (fy - y) ** 2
  }

  return {
    truth,
    gnss,
    dead,
    fused,
    rmseGnss: gnssCount ? Math.sqrt(errGnss / gnssCount) : 0,
    rmseDead: Math.sqrt(errDead / (N - 1)),
    rmseFused: Math.sqrt(errFused / (N - 1))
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

  const pad = 24
  const scale = Math.min((W - pad * 2) / (xMax - xMin), (H - pad * 2) / (yMax - yMin))
  const ox = W / 2
  const oy = H / 2
  const toPx = (x: number, y: number): [number, number] => [
    ox + (x - (xMin + xMax) / 2) * scale,
    oy - (y - (yMin + yMax) / 2) * scale
  ]

  // 网格
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.13)'
  ctx.lineWidth = 1
  for (let x = -80; x <= 80; x += 20) {
    const [px] = toPx(x, 0)
    ctx.beginPath()
    ctx.moveTo(px, 0)
    ctx.lineTo(px, H)
    ctx.stroke()
  }
  for (let y = -60; y <= 60; y += 20) {
    const [, py] = toPx(0, y)
    ctx.beginPath()
    ctx.moveTo(0, py)
    ctx.lineTo(W, py)
    ctx.stroke()
  }

  // GNSS 遮挡区
  const [tx1, ty1] = toPx(-35, 52)
  const [tx2, ty2] = toPx(35, 30)
  ctx.fillStyle = 'rgba(248, 113, 113, 0.08)'
  ctx.strokeStyle = 'rgba(248, 113, 113, 0.45)'
  ctx.setLineDash([6, 5])
  ctx.fillRect(tx1, ty1, tx2 - tx1, ty2 - ty1)
  ctx.strokeRect(tx1, ty1, tx2 - tx1, ty2 - ty1)
  ctx.setLineDash([])
  ctx.fillStyle = 'rgba(248, 113, 113, 0.85)'
  ctx.font = '12px system-ui, sans-serif'
  ctx.fillText('GNSS 遮挡区（隧道 / 城市峡谷）', tx1 + 8, ty1 + 18)

  const d = sim.value
  const p = Math.min(progress.value, N - 1)

  const drawPath = (
    pts: ([number, number] | null)[],
    color: string,
    width: number,
    dash: number[] = [],
    dots = false
  ) => {
    ctx.strokeStyle = color
    ctx.fillStyle = color
    ctx.lineWidth = width
    ctx.setLineDash(dash)
    ctx.beginPath()
    let started = false
    for (let i = 0; i <= p; i++) {
      const pt = pts[i]
      if (!pt) {
        started = false
        continue
      }
      const [x, y] = toPx(pt[0], pt[1])
      if (!started) {
        ctx.moveTo(x, y)
        started = true
      } else {
        ctx.lineTo(x, y)
      }
    }
    ctx.stroke()
    ctx.setLineDash([])
    if (dots) {
      for (let i = 0; i <= p; i++) {
        const pt = pts[i]
        if (!pt) continue
        const [x, y] = toPx(pt[0], pt[1])
        ctx.beginPath()
        ctx.arc(x, y, 2, 0, Math.PI * 2)
        ctx.fill()
      }
    }
  }

  // 完整轨迹参考
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)'
  ctx.lineWidth = 1
  ctx.beginPath()
  d.truth.forEach(([x, y], i) => {
    const [px, py] = toPx(x, y)
    if (i === 0) ctx.moveTo(px, py)
    else ctx.lineTo(px, py)
  })
  ctx.stroke()

  drawPath(d.dead, '#fb923c', 2, [5, 5])
  drawPath(d.gnss, '#60a5fa', 1.5, [], true)
  drawPath(d.fused, '#22d3ee', 3)
  drawPath(d.truth, '#4ade80', 2)

  // 当前真实位置
  const [cx, cy] = toPx(d.truth[p][0], d.truth[p][1])
  ctx.fillStyle = '#4ade80'
  ctx.beginPath()
  ctx.arc(cx, cy, 5, 0, Math.PI * 2)
  ctx.fill()

  // 图例
  const legend: [string, string][] = [
    ['#4ade80', '真实轨迹'],
    ['#fb923c', 'IMU 推算'],
    ['#60a5fa', 'GNSS 观测'],
    ['#22d3ee', '融合估计']
  ]
  let lx = 20
  ctx.font = '12px ui-monospace, Menlo, monospace'
  legend.forEach(([color, text]) => {
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.arc(lx + 4, 20, 4, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillStyle = 'rgba(226, 232, 240, 0.85)'
    ctx.fillText(text, lx + 12, 24)
    lx += ctx.measureText(text).width + 34
  })
}

function loop(t: number) {
  if (!last) last = t
  const dt = t - last
  last = t
  if (playing.value && dt > 30) {
    progress.value = Math.min(N - 1, progress.value + 2)
    if (progress.value >= N - 1) playing.value = false
  }
  draw()
  raf = requestAnimationFrame(loop)
}

function togglePlay() {
  if (progress.value >= N - 1) progress.value = 0
  playing.value = !playing.value
}

function reset() {
  progress.value = 0
  playing.value = true
}

function onScrub(e: Event) {
  progress.value = Number((e.target as HTMLInputElement).value)
  playing.value = false
}

function resize() {
  draw()
}

onMounted(() => {
  raf = requestAnimationFrame(loop)
  if (canvasRef.value) {
    ro = new ResizeObserver(resize)
    ro.observe(canvasRef.value)
  }
})

onBeforeUnmount(() => {
  cancelAnimationFrame(raf)
  ro?.disconnect()
})

watch([gnssNoise, imuDrift, gain], () => {
  progress.value = 0
  playing.value = true
  draw()
})
</script>

<template>
  <div class="fl-demo">
    <canvas ref="canvasRef" aria-label="多传感器融合定位仿真"></canvas>

    <div class="fl-readout">
      <div><span>GNSS RMSE</span><b class="blue">{{ sim.rmseGnss.toFixed(2) }} m</b></div>
      <div><span>IMU 推算 RMSE</span><b class="orange">{{ sim.rmseDead.toFixed(2) }} m</b></div>
      <div><span>融合 RMSE</span><b class="cyan">{{ sim.rmseFused.toFixed(2) }} m</b></div>
    </div>

    <div class="fl-controls">
      <label><span>GNSS 噪声</span><input v-model.number="gnssNoise" type="range" min="0.5" max="8" step="0.5" /><b>{{ gnssNoise.toFixed(1) }} m</b></label>
      <label><span>IMU 漂移</span><input v-model.number="imuDrift" type="range" min="0" max="3" step="0.1" /><b>{{ imuDrift.toFixed(1) }}</b></label>
      <label><span>融合增益 K</span><input v-model.number="gain" type="range" min="0.02" max="0.4" step="0.01" /><b>{{ gain.toFixed(2) }}</b></label>
    </div>

    <div class="fl-actions">
      <button type="button" @click="togglePlay">{{ playing ? '⏸ 暂停' : '▶ 播放' }}</button>
      <button type="button" @click="reset">↺ 重播</button>
      <input
        class="fl-scrub"
        type="range"
        min="0"
        :max="N - 1"
        :value="progress"
        aria-label="仿真进度"
        @input="onScrub"
      />
    </div>
  </div>
</template>

<style scoped>
.fl-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}

.fl-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}

.fl-readout {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 20px;
  margin-top: 12px;
  font-size: 13px;
}

.fl-readout div {
  display: flex;
  gap: 6px;
}

.fl-readout span {
  color: var(--vp-c-text-2);
}

.fl-readout b {
  font-variant-numeric: tabular-nums;
}

.fl-readout .blue { color: #60a5fa; }
.fl-readout .orange { color: #fb923c; }
.fl-readout .cyan { color: #22d3ee; }

.fl-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 10px 24px;
  margin-top: 12px;
}

.fl-controls label {
  display: grid;
  grid-template-columns: 96px 1fr 56px;
  align-items: center;
  gap: 8px;
  font-size: 13px;
}

.fl-controls input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}

.fl-controls b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.fl-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 12px;
}

.fl-actions button {
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  padding: 6px 12px;
  font-size: 13px;
  background: var(--vp-c-bg);
  cursor: pointer;
}

.fl-actions button:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}

.fl-scrub {
  flex: 1;
  min-width: 140px;
  accent-color: var(--vp-c-brand-1);
}

@media (max-width: 640px) {
  .fl-demo { padding: 10px; }
  .fl-controls label { grid-template-columns: 82px 1fr 48px; font-size: 12px; }
}
</style>
