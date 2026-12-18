<script setup lang="ts">
import { ref, computed, watch, onMounted, onBeforeUnmount } from 'vue'

const noise = ref(1)
const closure = ref(0)
const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null
const W = 640
const H = 400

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
  const rand = mulberry32(123)
  const N = 140
  const R = 26
  const truth: [number, number][] = []
  const odom: [number, number][] = []
  const corrected: [number, number][] = []

  const stepLen = (2 * Math.PI * R) / N
  let x = R
  let y = 0
  let bias = 0
  odom.push([x, y])
  truth.push([x, y])
  corrected.push([x, y])

  for (let i = 1; i <= N; i++) {
    const a = (i / N) * 2 * Math.PI
    truth.push([R * Math.cos(a), R * Math.sin(a)])
    bias += gaussian(rand) * 0.0022 * noise.value
    const trueHeading = a + Math.PI / 2
    const h = trueHeading + bias
    x += stepLen * Math.cos(h)
    y += stepLen * Math.sin(h)
    odom.push([x, y])
  }

  const start: [number, number] = [R, 0]
  const ex = odom[N][0] - start[0]
  const ey = odom[N][1] - start[1]
  const beforeErr = Math.hypot(ex, ey)

  for (let i = 0; i <= N; i++) {
    const w = closure.value * (i / N)
    corrected.push([odom[i][0] - w * ex, odom[i][1] - w * ey])
  }
  const afterErr = Math.hypot(
    corrected[N][0] - start[0],
    corrected[N][1] - start[1]
  )

  return { truth, odom, corrected, beforeErr, afterErr }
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

  const scale = 4.4
  const cx = W / 2
  const cy = H / 2
  const toPx = (x: number, y: number): [number, number] => [
    cx + x * scale,
    cy - y * scale
  ]

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)'
  for (let g = -60; g <= 60; g += 10) {
    const [px] = toPx(g, 0)
    ctx.beginPath()
    ctx.moveTo(px, 0)
    ctx.lineTo(px, H)
    ctx.stroke()
    const [, py] = toPx(0, g)
    ctx.beginPath()
    ctx.moveTo(0, py)
    ctx.lineTo(W, py)
    ctx.stroke()
  }

  const d = sim.value
  const drawPath = (pts: [number, number][], color: string, width: number, dash: number[] = []) => {
    ctx.strokeStyle = color
    ctx.lineWidth = width
    ctx.setLineDash(dash)
    ctx.beginPath()
    pts.forEach(([x, y], i) => {
      const [px, py] = toPx(x, y)
      if (i === 0) ctx.moveTo(px, py)
      else ctx.lineTo(px, py)
    })
    ctx.stroke()
    ctx.setLineDash([])
  }

  drawPath(d.truth, 'rgba(74, 222, 128, 0.5)', 2)
  drawPath(d.odom, '#fb923c', 2, [5, 5])
  drawPath(d.corrected, '#22d3ee', 3)

  // 起点/终点标记
  const [sx, sy] = toPx(d.truth[0][0], d.truth[0][1])
  ctx.fillStyle = '#4ade80'
  ctx.beginPath()
  ctx.arc(sx, sy, 6, 0, Math.PI * 2)
  ctx.fill()

  const [ex, ey] = toPx(d.odom[d.odom.length - 1][0], d.odom[d.odom.length - 1][1])
  ctx.strokeStyle = '#fb923c'
  ctx.beginPath()
  ctx.arc(ex, ey, 5, 0, Math.PI * 2)
  ctx.stroke()

  const legend: [string, string][] = [
    ['#4ade80', '真实轨迹'],
    ['#fb923c', '里程计推算'],
    ['#22d3ee', '回环校正后']
  ]
  let lx = 18
  ctx.font = '12px ui-monospace, Menlo, monospace'
  legend.forEach(([color, text]) => {
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.arc(lx + 4, 20, 4, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillStyle = 'rgba(226, 232, 240, 0.85)'
    ctx.fillText(text, lx + 12, 24)
    lx += ctx.measureText(text).width + 32
  })
}

onMounted(() => {
  draw()
  if (canvasRef.value) {
    ro = new ResizeObserver(draw)
    ro.observe(canvasRef.value)
  }
})
onBeforeUnmount(() => ro?.disconnect())
watch([noise, closure], draw)
</script>

<template>
  <div class="slam-demo">
    <canvas ref="canvasRef" aria-label="SLAM 累积误差与回环校正交互演示"></canvas>
    <div class="slam-readout">
      <div><span>回环前终点误差</span><b class="orange">{{ sim.beforeErr.toFixed(1) }} m</b></div>
      <div><span>回环后终点误差</span><b class="cyan">{{ sim.afterErr.toFixed(1) }} m</b></div>
    </div>
    <div class="slam-controls">
      <label><span>里程计噪声</span><input v-model.number="noise" type="range" min="0" max="3" step="0.1" /><b>{{ noise.toFixed(1) }}</b></label>
      <label><span>回环校正强度</span><input v-model.number="closure" type="range" min="0" max="1" step="0.05" /><b>{{ closure.toFixed(2) }}</b></label>
    </div>
    <p class="slam-note">机器人沿圆形轨迹绕一圈回到起点：只靠里程计会因航向误差逐渐偏离；检测到回环后把误差沿轨迹分摊，轨迹就能闭合。</p>
  </div>
</template>

<style scoped>
.slam-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}
.slam-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}
.slam-readout {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 20px;
  margin-top: 12px;
  font-size: 13px;
}
.slam-readout div {
  display: flex;
  gap: 6px;
}
.slam-readout span {
  color: var(--vp-c-text-2);
}
.slam-readout b {
  font-variant-numeric: tabular-nums;
}
.slam-readout .orange { color: #fb923c; }
.slam-readout .cyan { color: #22d3ee; }
.slam-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 10px 22px;
  margin-top: 12px;
}
.slam-controls label {
  display: grid;
  grid-template-columns: 100px 1fr 46px;
  gap: 8px;
  align-items: center;
  font-size: 13px;
}
.slam-controls input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}
.slam-controls b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.slam-note {
  margin: 10px 0 0;
  font-size: 13px;
  color: var(--vp-c-text-2);
}
@media (max-width: 640px) {
  .slam-demo { padding: 10px; }
  .slam-controls label { grid-template-columns: 86px 1fr 42px; font-size: 12px; }
}
</style>
