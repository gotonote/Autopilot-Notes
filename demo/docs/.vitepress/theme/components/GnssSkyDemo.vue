<script setup lang="ts">
import { ref, computed, watch, onMounted, onBeforeUnmount } from 'vue'

const maskDeg = ref(15)
const noise = ref(2)
const canyon = ref(false)
const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null
const W = 640
const H = 380

const sats = [
  { az: 20, el: 65 },
  { az: 75, el: 42 },
  { az: 120, el: 28 },
  { az: 155, el: 72 },
  { az: 200, el: 35 },
  { az: 235, el: 20 },
  { az: 265, el: 55 },
  { az: 300, el: 78 },
  { az: 335, el: 30 },
  { az: 45, el: 18 },
  { az: 180, el: 12 },
  { az: 285, el: 22 }
]

const blockedByCanyon = (az: number, el: number) => {
  if (!canyon.value) return false
  // 城市峡谷：街道两侧高楼遮挡低仰角与特定方位入射信号
  return el < 45 && az > 95 && az < 265
}

const state = computed(() => {
  const visible = sats.map((s) => ({
    ...s,
    visible: s.el >= maskDeg.value && !blockedByCanyon(s.az, s.el)
  }))
  const vis = visible.filter((s) => s.visible)

  let hdop = NaN
  if (vis.length >= 4) {
    // G^T G 的 4x4 矩阵
    const M = Array.from({ length: 4 }, () => Array(4).fill(0))
    for (const s of vis) {
      const az = (s.az * Math.PI) / 180
      const el = (s.el * Math.PI) / 180
      const row = [-Math.cos(el) * Math.sin(az), -Math.cos(el) * Math.cos(az), -Math.sin(el), 1]
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) M[i][j] += row[i] * row[j]
    }
    const inv = invert4(M)
    if (inv) {
      const v = inv[0][0] + inv[1][1]
      if (v > 0) hdop = Math.sqrt(v)
    }
  }
  return {
    visible,
    count: vis.length,
    hdop,
    error: Number.isFinite(hdop) ? hdop * noise.value : NaN
  }
})

function invert4(m: number[][]): number[][] | null {
  const a = m.map((row, i) => [...row, ...[0, 1, 2, 3].map((j) => (i === j ? 1 : 0))])
  for (let col = 0; col < 4; col++) {
    let pivot = col
    for (let r = col + 1; r < 4; r++) {
      if (Math.abs(a[r][col]) > Math.abs(a[pivot][col])) pivot = r
    }
    if (Math.abs(a[pivot][col]) < 1e-9) return null
    ;[a[col], a[pivot]] = [a[pivot], a[col]]
    const div = a[col][col]
    for (let c = 0; c < 8; c++) a[col][c] /= div
    for (let r = 0; r < 4; r++) {
      if (r === col) continue
      const f = a[r][col]
      if (f === 0) continue
      for (let c = 0; c < 8; c++) a[r][c] -= f * a[col][c]
    }
  }
  return a.map((row) => row.slice(4))
}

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

  const cx = W / 2
  const cy = H / 2 + 8
  const R = 158

  // 同心圆（仰角 0°/30°/60°）与方位线
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)'
  ctx.lineWidth = 1
  for (const el of [0, 30, 60]) {
    ctx.beginPath()
    ctx.arc(cx, cy, R * (1 - el / 90), 0, Math.PI * 2)
    ctx.stroke()
  }
  for (let az = 0; az < 360; az += 45) {
    const a = (az * Math.PI) / 180
    ctx.beginPath()
    ctx.moveTo(cx, cy)
    ctx.lineTo(cx + R * Math.sin(a), cy - R * Math.cos(a))
    ctx.stroke()
  }
  ctx.fillStyle = 'rgba(148, 163, 184, 0.85)'
  ctx.font = '11px ui-monospace, Menlo, monospace'
  ctx.fillText('N', cx - 4, cy - R - 8)
  ctx.fillText('E', cx + R + 6, cy + 4)
  ctx.fillText('S', cx - 4, cy + R + 16)
  ctx.fillText('W', cx - R - 16, cy + 4)

  // 仰角截止圆
  const maskR = R * (1 - maskDeg.value / 90)
  ctx.strokeStyle = 'rgba(248, 113, 113, 0.7)'
  ctx.setLineDash([6, 5])
  ctx.beginPath()
  ctx.arc(cx, cy, maskR, 0, Math.PI * 2)
  ctx.stroke()
  ctx.setLineDash([])

  // 卫星
  for (const s of state.value.visible) {
    const a = (s.az * Math.PI) / 180
    const r = R * (1 - s.el / 90)
    const px = cx + r * Math.sin(a)
    const py = cy - r * Math.cos(a)
    ctx.fillStyle = s.visible ? '#4ade80' : '#f87171'
    ctx.beginPath()
    ctx.arc(px, py, 6, 0, Math.PI * 2)
    ctx.fill()
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.8)'
    ctx.lineWidth = 2
    ctx.stroke()
    if (!s.visible) {
      ctx.strokeStyle = '#f87171'
      ctx.lineWidth = 1.5
      ctx.beginPath()
      ctx.moveTo(px - 4, py - 4)
      ctx.lineTo(px + 4, py + 4)
      ctx.moveTo(px + 4, py - 4)
      ctx.lineTo(px - 4, py + 4)
      ctx.stroke()
    }
  }

  // 图例
  ctx.fillStyle = '#4ade80'
  ctx.beginPath()
  ctx.arc(26, 24, 5, 0, Math.PI * 2)
  ctx.fill()
  ctx.fillStyle = 'rgba(226, 232, 240, 0.85)'
  ctx.font = '12px system-ui, sans-serif'
  ctx.fillText('可见卫星', 38, 28)
  ctx.fillStyle = '#f87171'
  ctx.beginPath()
  ctx.arc(112, 24, 5, 0, Math.PI * 2)
  ctx.fill()
  ctx.fillStyle = 'rgba(226, 232, 240, 0.85)'
  ctx.fillText('被遮挡/低于截止角', 124, 28)

  ctx.fillStyle = 'rgba(148, 163, 184, 0.85)'
  ctx.fillText(`仰角截止 ${maskDeg.value}°`, 16, H - 16)
}

onMounted(() => {
  draw()
  if (canvasRef.value) {
    ro = new ResizeObserver(draw)
    ro.observe(canvasRef.value)
  }
})
onBeforeUnmount(() => ro?.disconnect())
watch([maskDeg, noise, canyon], draw)
</script>

<template>
  <div class="gs-demo">
    <canvas ref="canvasRef" aria-label="GNSS 卫星可见性与定位精度交互演示"></canvas>
    <div class="gs-readout">
      <div><span>可见卫星</span><b>{{ state.count }} / 12</b></div>
      <div><span>HDOP</span><b class="cyan">{{ Number.isFinite(state.hdop) ? state.hdop.toFixed(2) : '—' }}</b></div>
      <div><span>估计水平误差</span><b :class="Number.isFinite(state.error) ? 'green' : 'red'">{{ Number.isFinite(state.error) ? state.error.toFixed(2) + ' m' : '无法定位' }}</b></div>
    </div>
    <div class="gs-controls">
      <label><span>仰角截止角</span><input v-model.number="maskDeg" type="range" min="5" max="35" step="1" /><b>{{ maskDeg }}°</b></label>
      <label><span>测距噪声</span><input v-model.number="noise" type="range" min="0.5" max="6" step="0.5" /><b>{{ noise.toFixed(1) }} m</b></label>
      <label class="gs-check">
        <input v-model="canyon" type="checkbox" />
        <span>城市峡谷遮挡</span>
      </label>
    </div>
    <p class="gs-note">卫星数量越少、分布越集中，几何精度因子（HDOP）越大，定位误差被放大；少于 4 颗卫星时无法解算位置。</p>
  </div>
</template>

<style scoped>
.gs-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}
.gs-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}
.gs-readout {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 20px;
  margin-top: 12px;
  font-size: 13px;
}
.gs-readout div {
  display: flex;
  gap: 6px;
}
.gs-readout span {
  color: var(--vp-c-text-2);
}
.gs-readout b {
  font-variant-numeric: tabular-nums;
}
.gs-readout .cyan { color: #38bdf8; }
.gs-readout .green { color: #4ade80; }
.gs-readout .red { color: #f87171; }
.gs-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px 22px;
  margin-top: 12px;
}
.gs-controls label {
  display: grid;
  grid-template-columns: 90px 1fr 46px;
  gap: 8px;
  align-items: center;
  font-size: 13px;
}
.gs-controls input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}
.gs-controls b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.gs-controls .gs-check {
  display: flex;
  align-items: center;
  gap: 8px;
  grid-template-columns: none;
}
.gs-controls .gs-check input {
  accent-color: var(--vp-c-brand-1);
}
.gs-note {
  margin: 10px 0 0;
  font-size: 13px;
  color: var(--vp-c-text-2);
}
@media (max-width: 640px) {
  .gs-demo { padding: 10px; }
  .gs-controls label { grid-template-columns: 80px 1fr 42px; font-size: 12px; }
}
</style>
