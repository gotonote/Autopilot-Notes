<script setup lang="ts">
import { ref, watch, onMounted, onBeforeUnmount, computed } from 'vue'

const fx = ref(700)
const camHeight = ref(1.5)
const objX = ref(1.2)
const objZ = ref(15)
const objH = ref(1.7)

const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null

const W = 640
const H = 360
const cx = W / 2
const cy = H / 2
const objW = 1.8

const metrics = computed(() => {
  const z = objZ.value
  const left = cx + fx.value * ((objX.value - objW / 2) / z)
  const right = cx + fx.value * ((objX.value + objW / 2) / z)
  const top = cy - fx.value * ((objH.value - camHeight.value) / z)
  const bottom = cy + fx.value * (camHeight.value / z)
  return {
    u: cx + fx.value * (objX.value / z),
    v: cy + fx.value * (camHeight.value / z),
    pixelH: bottom - top,
    pixelW: right - left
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

  // 背景
  const sky = ctx.createLinearGradient(0, 0, 0, cy)
  sky.addColorStop(0, '#0b1220')
  sky.addColorStop(1, '#1e293b')
  ctx.fillStyle = sky
  ctx.fillRect(0, 0, W, cy)

  const ground = ctx.createLinearGradient(0, cy, 0, H)
  ground.addColorStop(0, '#111827')
  ground.addColorStop(1, '#020617')
  ctx.fillStyle = ground
  ctx.fillRect(0, cy, W, H - cy)

  // 地平线
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)'
  ctx.lineWidth = 1.5
  ctx.setLineDash([6, 6])
  ctx.beginPath()
  ctx.moveTo(0, cy)
  ctx.lineTo(W, cy)
  ctx.stroke()
  ctx.setLineDash([])

  const project = (X: number, Y: number, Z: number) => [
    cx + fx.value * (X / Z),
    cy - fx.value * (Y / Z)
  ]

  // 地面网格：沿 Z 方向的纵向线
  ctx.lineWidth = 1
  for (let X = -12; X <= 12; X += 2) {
    ctx.strokeStyle = X === 0 ? 'rgba(56, 189, 248, 0.45)' : 'rgba(148, 163, 184, 0.2)'
    ctx.beginPath()
    let started = false
    for (let Z = 2; Z <= 80; Z += 2) {
      const [x, y] = project(X, -camHeight.value, Z)
      if (!started) {
        ctx.moveTo(x, y)
        started = true
      } else {
        ctx.lineTo(x, y)
      }
    }
    ctx.stroke()
  }

  // 地面网格：横向线
  for (let Z = 4; Z <= 80; Z += 4) {
    if (Z <= 0) continue
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)'
    ctx.beginPath()
    const [x1, y1] = project(-12, -camHeight.value, Z)
    const [x2, y2] = project(12, -camHeight.value, Z)
    ctx.moveTo(x1, y1)
    ctx.lineTo(x2, y2)
    ctx.stroke()
  }

  // 目标物体包围盒
  const z = objZ.value
  const half = objW / 2
  const corners = [
    project(objX.value - half, -camHeight.value, z),
    project(objX.value + half, -camHeight.value, z),
    project(objX.value + half, objH.value - camHeight.value, z),
    project(objX.value - half, objH.value - camHeight.value, z)
  ]

  const [bl, br, tr, tl] = corners
  const grad = ctx.createLinearGradient(0, tr[1], 0, bl[1])
  grad.addColorStop(0, 'rgba(56, 189, 248, 0.85)')
  grad.addColorStop(1, 'rgba(14, 165, 233, 0.35)')
  ctx.fillStyle = grad
  ctx.strokeStyle = '#38bdf8'
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.moveTo(tl[0], tl[1])
  ctx.lineTo(tr[0], tr[1])
  ctx.lineTo(br[0], br[1])
  ctx.lineTo(bl[0], bl[1])
  ctx.closePath()
  ctx.fill()
  ctx.stroke()

  // 中心线
  ctx.strokeStyle = 'rgba(248, 250, 252, 0.7)'
  ctx.lineWidth = 1
  ctx.setLineDash([4, 4])
  ctx.beginPath()
  ctx.moveTo(cx, cy - 120)
  ctx.lineTo(cx, H)
  ctx.stroke()
  ctx.setLineDash([])

  // 光轴 / 灭点标记
  ctx.fillStyle = '#f472b6'
  ctx.beginPath()
  ctx.arc(cx, cy, 4, 0, Math.PI * 2)
  ctx.fill()
  ctx.fillStyle = 'rgba(248, 250, 252, 0.85)'
  ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace'
  ctx.fillText('主点 / 灭点 (cx, cy)', cx + 10, cy - 10)
  ctx.fillText('地平线', 12, cy - 8)

  // 目标中心点
  ctx.strokeStyle = '#facc15'
  ctx.beginPath()
  ctx.moveTo(metrics.value.u - 8, metrics.value.v)
  ctx.lineTo(metrics.value.u + 8, metrics.value.v)
  ctx.moveTo(metrics.value.u, metrics.value.v - 8)
  ctx.lineTo(metrics.value.u, metrics.value.v + 8)
  ctx.stroke()
}

function resize() {
  draw()
}

onMounted(() => {
  draw()
  if (canvasRef.value) {
    ro = new ResizeObserver(resize)
    ro.observe(canvasRef.value)
  }
})

onBeforeUnmount(() => {
  ro?.disconnect()
})

watch([fx, camHeight, objX, objZ, objH], draw)
</script>

<template>
  <div class="cp-demo">
    <div class="cp-stage">
      <canvas ref="canvasRef" aria-label="相机投影实时预览"></canvas>
    </div>

    <div class="cp-controls">
      <label class="cp-row">
        <span>焦距 <code>f</code></span>
        <input v-model.number="fx" type="range" min="300" max="1200" step="10" />
        <b>{{ fx }}</b>
      </label>
      <label class="cp-row">
        <span>相机高度 <code>H</code></span>
        <input v-model.number="camHeight" type="range" min="0.8" max="2.5" step="0.05" />
        <b>{{ camHeight.toFixed(2) }} m</b>
      </label>
      <label class="cp-row">
        <span>目标横向 <code>X</code></span>
        <input v-model.number="objX" type="range" min="-6" max="6" step="0.1" />
        <b>{{ objX.toFixed(1) }} m</b>
      </label>
      <label class="cp-row">
        <span>目标距离 <code>Z</code></span>
        <input v-model.number="objZ" type="range" min="3" max="40" step="0.5" />
        <b>{{ objZ.toFixed(1) }} m</b>
      </label>
      <label class="cp-row">
        <span>目标高度 <code>h</code></span>
        <input v-model.number="objH" type="range" min="0.5" max="3" step="0.05" />
        <b>{{ objH.toFixed(2) }} m</b>
      </label>
    </div>

    <div class="cp-readout">
      <div><span>像素中心</span><b>({{ metrics.u.toFixed(0) }}, {{ metrics.v.toFixed(0) }})</b></div>
      <div><span>像素宽度</span><b>{{ metrics.pixelW.toFixed(1) }} px</b></div>
      <div><span>像素高度</span><b>{{ metrics.pixelH.toFixed(1) }} px</b></div>
    </div>
  </div>
</template>

<style scoped>
.cp-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}

.cp-stage {
  border-radius: 12px;
  overflow: hidden;
  background: #020617;
}

.cp-stage canvas {
  display: block;
  width: 100%;
  height: auto;
}

.cp-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 10px 24px;
  margin-top: 16px;
}

.cp-row {
  display: grid;
  grid-template-columns: 120px 1fr 72px;
  align-items: center;
  gap: 10px;
  font-size: 14px;
}

.cp-row code {
  font-size: 12px;
  color: var(--vp-c-brand-1);
}

.cp-row input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}

.cp-row b {
  font-weight: 600;
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.cp-readout {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 20px;
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px dashed var(--vp-c-divider);
  font-size: 13px;
}

.cp-readout div {
  display: flex;
  gap: 8px;
}

.cp-readout span {
  color: var(--vp-c-text-2);
}

.cp-readout b {
  color: var(--vp-c-brand-1);
  font-variant-numeric: tabular-nums;
}

@media (max-width: 640px) {
  .cp-demo {
    padding: 10px;
    border-radius: 12px;
  }

  .cp-row {
    grid-template-columns: 96px 1fr 64px;
    font-size: 13px;
  }
}
</style>
