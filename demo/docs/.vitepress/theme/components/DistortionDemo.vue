<script setup lang="ts">
import { ref, watch, onMounted, onBeforeUnmount } from 'vue'

const k1 = ref(-0.25)
const k2 = ref(0.05)
const focal = ref(420)

const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null
const W = 640
const H = 360

function distort(u: number, v: number): [number, number] {
  const cx = W / 2
  const cy = H / 2
  const f = focal.value
  const x = (u - cx) / f
  const y = (v - cy) / f
  const r2 = x * x + y * y
  const factor = 1 + k1.value * r2 + k2.value * r2 * r2
  return [cx + f * x * factor, cy + f * y * factor]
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

  // 棋盘格
  const cell = 40
  for (let gy = -10; gy < 20; gy++) {
    for (let gx = -10; gx < 30; gx++) {
      if ((gx + gy) % 2 !== 0) continue
      const u0 = gx * cell
      const v0 = gy * cell
      const pts: [number, number][] = []
      const steps = 4
      for (let i = 0; i <= steps; i++) {
        const t = i / steps
        pts.push(distort(u0 + cell * t, v0))
      }
      for (let i = 1; i <= steps; i++) {
        const t = i / steps
        pts.push(distort(u0 + cell, v0 + cell * t))
      }
      for (let i = 1; i <= steps; i++) {
        const t = i / steps
        pts.push(distort(u0 + cell * (1 - t), v0 + cell))
      }
      for (let i = 1; i <= steps; i++) {
        const t = i / steps
        pts.push(distort(u0, v0 + cell * (1 - t)))
      }
      ctx.beginPath()
      pts.forEach((p, idx) => {
        if (idx === 0) ctx.moveTo(p[0], p[1])
        else ctx.lineTo(p[0], p[1])
      })
      ctx.closePath()
      ctx.fillStyle = 'rgba(148, 163, 184, 0.22)'
      ctx.fill()
    }
  }

  // 中心十字
  ctx.strokeStyle = '#38bdf8'
  ctx.lineWidth = 1.5
  ctx.beginPath()
  ctx.moveTo(W / 2, 0)
  ctx.lineTo(W / 2, H)
  ctx.moveTo(0, H / 2)
  ctx.lineTo(W, H / 2)
  ctx.stroke()

  ctx.fillStyle = 'rgba(226, 232, 240, 0.85)'
  ctx.font = '13px system-ui, sans-serif'
  const type = k1.value < -0.02 ? '桶形畸变（边缘向内压缩）' : k1.value > 0.02 ? '枕形畸变（边缘向外拉伸）' : '无明显畸变'
  ctx.fillText(type, 14, 24)
  ctx.fillStyle = 'rgba(148, 163, 184, 0.85)'
  ctx.font = '11px ui-monospace, Menlo, monospace'
  ctx.fillText(`k1=${k1.value.toFixed(2)}  k2=${k2.value.toFixed(2)}  f=${focal.value}`, 14, 44)
}

onMounted(() => {
  draw()
  if (canvasRef.value) {
    ro = new ResizeObserver(draw)
    ro.observe(canvasRef.value)
  }
})
onBeforeUnmount(() => ro?.disconnect())
watch([k1, k2, focal], draw)
</script>

<template>
  <div class="dist-demo">
    <canvas ref="canvasRef" aria-label="相机畸变交互演示"></canvas>
    <div class="dist-controls">
      <label><span>径向畸变 k1</span><input v-model.number="k1" type="range" min="-0.5" max="0.5" step="0.01" /><b>{{ k1.toFixed(2) }}</b></label>
      <label><span>径向畸变 k2</span><input v-model.number="k2" type="range" min="-0.2" max="0.2" step="0.01" /><b>{{ k2.toFixed(2) }}</b></label>
      <label><span>焦距 f</span><input v-model.number="focal" type="range" min="300" max="700" step="10" /><b>{{ focal }}</b></label>
    </div>
    <div class="dist-actions">
      <button type="button" @click="k1 = -0.25; k2 = 0.05">桶形</button>
      <button type="button" @click="k1 = 0.25; k2 = 0.05">枕形</button>
      <button type="button" @click="k1 = 0; k2 = 0">无畸变</button>
    </div>
  </div>
</template>

<style scoped>
.dist-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}
.dist-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}
.dist-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px 22px;
  margin-top: 14px;
}
.dist-controls label {
  display: grid;
  grid-template-columns: 100px 1fr 46px;
  gap: 8px;
  align-items: center;
  font-size: 13px;
}
.dist-controls input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}
.dist-controls b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.dist-actions {
  display: flex;
  gap: 8px;
  margin-top: 12px;
  flex-wrap: wrap;
}
.dist-actions button {
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  padding: 5px 12px;
  font-size: 12px;
  background: var(--vp-c-bg);
  cursor: pointer;
}
.dist-actions button:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}
@media (max-width: 640px) {
  .dist-demo { padding: 10px; }
  .dist-controls label { grid-template-columns: 88px 1fr 42px; font-size: 12px; }
}
</style>
