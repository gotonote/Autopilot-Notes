<script setup lang="ts">
import { ref, watch, onMounted, onBeforeUnmount } from 'vue'

const camHeight = ref(1.6)
const pitchDeg = ref(14)
const focal = ref(620)

const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null
const W = 760
const H = 360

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

  const half = W / 2
  const f = focal.value
  const h = camHeight.value
  const theta = (pitchDeg.value * Math.PI) / 180
  const cx = half / 2
  const cy = H / 2

  const project = (X: number, Z: number): [number, number] | null => {
    const yc = h * Math.cos(theta) - Z * Math.sin(theta)
    const zc = h * Math.sin(theta) + Z * Math.cos(theta)
    if (zc < 0.5) return null
    return [cx + (f * X) / zc, cy + (f * yc) / zc]
  }

  // 左侧：相机透视视图
  ctx.save()
  ctx.beginPath()
  ctx.rect(0, 0, half, H)
  ctx.clip()

  ctx.fillStyle = 'rgba(56, 189, 248, 0.06)'
  ctx.fillRect(0, 0, half, H)

  const drawGroundLine = (
    ptFn: (t: number) => [number, number],
    color: string,
    width: number,
    samples = 40,
    dash: number[] = []
  ) => {
    ctx.strokeStyle = color
    ctx.lineWidth = width
    ctx.setLineDash(dash)
    ctx.beginPath()
    let started = false
    for (let i = 0; i <= samples; i++) {
      const [X, Z] = ptFn(i / samples)
      const p = project(X, Z)
      if (!p) {
        started = false
        continue
      }
      if (!started) {
        ctx.moveTo(p[0], p[1])
        started = true
      } else ctx.lineTo(p[0], p[1])
    }
    ctx.stroke()
    ctx.setLineDash([])
  }

  // 地面网格
  for (let X = -10; X <= 10; X += 2) {
    drawGroundLine((t) => [X, 3 + t * 57], 'rgba(148, 163, 184, 0.22)', 1)
  }
  for (let Z = 4; Z <= 60; Z += 4) {
    drawGroundLine((t) => [-10 + t * 20, Z], 'rgba(148, 163, 184, 0.16)', 1, 1)
  }

  // 车道线
  for (const X of [-3.5, -1.75, 1.75, 3.5]) {
    drawGroundLine(
      (t) => [X, 3 + t * 57],
      Math.abs(X) === 1.75 ? '#facc15' : '#e2e8f0',
      2,
      30,
      Math.abs(X) === 1.75 ? [8, 8] : []
    )
  }

  ctx.fillStyle = 'rgba(226, 232, 240, 0.85)'
  ctx.font = '13px system-ui, sans-serif'
  ctx.fillText('相机透视视图', 14, 24)
  ctx.fillStyle = 'rgba(148, 163, 184, 0.8)'
  ctx.font = '11px ui-monospace, Menlo, monospace'
  ctx.fillText(`H=${h.toFixed(2)}m  pitch=${pitchDeg.value}°  f=${f}px`, 14, 44)
  ctx.restore()

  // 右侧：BEV 俯视图
  ctx.save()
  ctx.beginPath()
  ctx.rect(half, 0, half, H)
  ctx.clip()
  ctx.translate(half, 0)

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)'
  ctx.lineWidth = 1
  ctx.beginPath()
  ctx.moveTo(0, 0)
  ctx.lineTo(0, H)
  ctx.stroke()

  const sx = 9
  const sy = 5
  const bevX = (X: number) => 190 + X * sx
  const bevY = (Z: number) => H - 16 - Z * sy

  // 网格
  for (let X = -10; X <= 10; X += 2) {
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)'
    ctx.beginPath()
    ctx.moveTo(bevX(X), bevY(3))
    ctx.lineTo(bevX(X), bevY(60))
    ctx.stroke()
  }
  for (let Z = 4; Z <= 60; Z += 4) {
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)'
    ctx.beginPath()
    ctx.moveTo(bevX(-10), bevY(Z))
    ctx.lineTo(bevX(10), bevY(Z))
    ctx.stroke()
  }

  // 相机视野覆盖区域
  ctx.beginPath()
  let first = true
  for (let Z = 2; Z <= 60; Z += 2) {
    for (const u of [0, half]) {
      const yc = h * Math.cos(theta) - Z * Math.sin(theta)
      const zc = h * Math.sin(theta) + Z * Math.cos(theta)
      const X = ((u - cx) * zc) / f
      const px = bevX(X)
      const py = bevY(Z)
      if (first) {
        ctx.moveTo(px, py)
        first = false
      } else ctx.lineTo(px, py)
    }
  }
  ctx.closePath()
  ctx.fillStyle = 'rgba(56, 189, 248, 0.12)'
  ctx.fill()
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.6)'
  ctx.setLineDash([5, 5])
  ctx.stroke()
  ctx.setLineDash([])

  // 车道线
  for (const X of [-3.5, -1.75, 1.75, 3.5]) {
    ctx.strokeStyle = Math.abs(X) === 1.75 ? '#facc15' : '#e2e8f0'
    ctx.lineWidth = 2
    ctx.setLineDash(Math.abs(X) === 1.75 ? [8, 8] : [])
    ctx.beginPath()
    ctx.moveTo(bevX(X), bevY(3))
    ctx.lineTo(bevX(X), bevY(60))
    ctx.stroke()
  }
  ctx.setLineDash([])

  // 自车
  ctx.fillStyle = '#38bdf8'
  ctx.beginPath()
  ctx.roundRect(bevX(0) - 12, bevY(0) - 10, 24, 20, 4)
  ctx.fill()

  ctx.fillStyle = 'rgba(226, 232, 240, 0.85)'
  ctx.font = '13px system-ui, sans-serif'
  ctx.fillText('BEV 俯视图（IPM 目标）', 14, 24)
  ctx.restore()
}

onMounted(() => {
  draw()
  if (canvasRef.value) {
    ro = new ResizeObserver(draw)
    ro.observe(canvasRef.value)
  }
})
onBeforeUnmount(() => ro?.disconnect())
watch([camHeight, pitchDeg, focal], draw)
</script>

<template>
  <div class="ipm-demo">
    <canvas ref="canvasRef" aria-label="逆透视变换交互演示"></canvas>
    <div class="ipm-controls">
      <label><span>相机高度 H</span><input v-model.number="camHeight" type="range" min="0.8" max="2.6" step="0.05" /><b>{{ camHeight.toFixed(2) }} m</b></label>
      <label><span>俯仰角</span><input v-model.number="pitchDeg" type="range" min="5" max="28" step="1" /><b>{{ pitchDeg }}°</b></label>
      <label><span>焦距 f</span><input v-model.number="focal" type="range" min="350" max="950" step="10" /><b>{{ focal }} px</b></label>
    </div>
    <p class="ipm-note">蓝色虚线是相机在地面上的可见范围。IPM 就是把左边这种“近大远小”的透视画面拉正成右边的俯视图。</p>
  </div>
</template>

<style scoped>
.ipm-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}
.ipm-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}
.ipm-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px 22px;
  margin-top: 14px;
}
.ipm-controls label {
  display: grid;
  grid-template-columns: 90px 1fr 62px;
  gap: 8px;
  align-items: center;
  font-size: 13px;
}
.ipm-controls input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}
.ipm-controls b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.ipm-note {
  margin: 10px 0 0;
  font-size: 13px;
  color: var(--vp-c-text-2);
}
@media (max-width: 640px) {
  .ipm-demo { padding: 10px; }
  .ipm-controls label { grid-template-columns: 78px 1fr 54px; font-size: 12px; }
}
</style>
