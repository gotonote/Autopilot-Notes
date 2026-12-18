<script setup lang="ts">
import { ref, computed, watch, onMounted, onBeforeUnmount } from 'vue'

const carX = ref(-4)
const carY = ref(-1)
const yawDeg = ref(30)
const localX = ref(2)
const localY = ref(1)

const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null

const W = 640
const H = 360

const worldPoint = computed(() => {
  const rad = (yawDeg.value * Math.PI) / 180
  const c = Math.cos(rad)
  const s = Math.sin(rad)
  return {
    x: carX.value + c * localX.value - s * localY.value,
    y: carY.value + s * localX.value + c * localY.value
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

  const scale = 32
  const ox = W / 2
  const oy = H / 2
  const toPx = (x: number, y: number) => [ox + x * scale, oy - y * scale]

  ctx.fillStyle = '#0b1220'
  ctx.fillRect(0, 0, W, H)

  // 网格
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.15)'
  ctx.lineWidth = 1
  for (let x = -12; x <= 12; x++) {
    const [px] = toPx(x, 0)
    ctx.beginPath()
    ctx.moveTo(px, 0)
    ctx.lineTo(px, H)
    ctx.stroke()
  }
  for (let y = -8; y <= 8; y++) {
    const [, py] = toPx(0, y)
    ctx.beginPath()
    ctx.moveTo(0, py)
    ctx.lineTo(W, py)
    ctx.stroke()
  }

  const [zx, zy] = toPx(0, 0)
  // 世界坐标轴
  ctx.lineWidth = 2
  ctx.strokeStyle = '#f87171'
  ctx.beginPath()
  ctx.moveTo(zx, zy)
  ctx.lineTo(zx + 60, zy)
  ctx.stroke()
  ctx.strokeStyle = '#4ade80'
  ctx.beginPath()
  ctx.moveTo(zx, zy)
  ctx.lineTo(zx, zy - 60)
  ctx.stroke()
  ctx.fillStyle = 'rgba(248, 250, 252, 0.75)'
  ctx.font = '12px ui-monospace, Menlo, monospace'
  ctx.fillText('E', zx + 66, zy + 4)
  ctx.fillText('N', zx - 4, zy - 68)
  ctx.fillText('世界坐标系 (ENU)', 12, 20)

  const [cx, cy] = toPx(carX.value, carY.value)
  const rad = (yawDeg.value * Math.PI) / 180

  // 车辆
  ctx.save()
  ctx.translate(cx, cy)
  ctx.rotate(-rad)
  ctx.fillStyle = 'rgba(56, 189, 248, 0.25)'
  ctx.strokeStyle = '#38bdf8'
  ctx.lineWidth = 2
  ctx.beginPath()
  ctx.roundRect(-14, -9, 28, 18, 4)
  ctx.fill()
  ctx.stroke()
  ctx.restore()

  // 载体坐标轴
  const axLen = 46
  const bx = cx + Math.cos(rad) * axLen
  const by = cy - Math.sin(rad) * axLen
  const lx = cx - Math.sin(rad) * 28
  const ly = cy - Math.cos(rad) * 28

  ctx.strokeStyle = '#f472b6'
  ctx.lineWidth = 2.5
  ctx.beginPath()
  ctx.moveTo(cx, cy)
  ctx.lineTo(bx, by)
  ctx.stroke()
  ctx.strokeStyle = '#fbbf24'
  ctx.beginPath()
  ctx.moveTo(cx, cy)
  ctx.lineTo(lx, ly)
  ctx.stroke()
  ctx.fillStyle = 'rgba(248, 250, 252, 0.85)'
  ctx.fillText('x_b 前向', bx + 6, by)
  ctx.fillText('y_b 左向', lx - 52, ly - 6)

  // 本地坐标点 → 世界坐标
  const [px, py] = toPx(worldPoint.value.x, worldPoint.value.y)
  ctx.strokeStyle = 'rgba(250, 204, 21, 0.7)'
  ctx.setLineDash([4, 4])
  ctx.beginPath()
  ctx.moveTo(cx, cy)
  ctx.lineTo(px, py)
  ctx.stroke()
  ctx.setLineDash([])

  ctx.fillStyle = '#facc15'
  ctx.beginPath()
  ctx.arc(px, py, 5, 0, Math.PI * 2)
  ctx.fill()
  const localRad = Math.atan2(localY.value, localX.value)
  const localC = cx + Math.cos(rad + localRad) * Math.hypot(localX.value, localY.value) * scale
  const localCy = cy - Math.sin(rad + localRad) * Math.hypot(localX.value, localY.value) * scale
  ctx.strokeStyle = '#facc15'
  ctx.lineWidth = 1.5
  ctx.beginPath()
  ctx.moveTo(cx, cy)
  ctx.lineTo(localC, localCy)
  ctx.stroke()

  // 标注
  ctx.fillStyle = 'rgba(248, 250, 252, 0.9)'
  ctx.font = '13px ui-monospace, Menlo, monospace'
  ctx.fillText(`P_world = (${worldPoint.value.x.toFixed(2)}, ${worldPoint.value.y.toFixed(2)})`, 12, H - 16)
}

onMounted(() => {
  draw()
  if (canvasRef.value) {
    ro = new ResizeObserver(draw)
    ro.observe(canvasRef.value)
  }
})

onBeforeUnmount(() => ro?.disconnect())
watch([carX, carY, yawDeg, localX, localY], draw)
</script>

<template>
  <div class="cf-demo">
    <canvas ref="canvasRef" aria-label="坐标系变换交互演示"></canvas>
    <div class="cf-controls">
      <label><span>车辆 East</span><input v-model.number="carX" type="range" min="-10" max="10" step="0.1" /><b>{{ carX.toFixed(1) }}</b></label>
      <label><span>车辆 North</span><input v-model.number="carY" type="range" min="-8" max="8" step="0.1" /><b>{{ carY.toFixed(1) }}</b></label>
      <label><span>航向角 yaw</span><input v-model.number="yawDeg" type="range" min="0" max="360" step="1" /><b>{{ yawDeg }}°</b></label>
      <label><span>点偏移 x_b</span><input v-model.number="localX" type="range" min="-6" max="6" step="0.1" /><b>{{ localX.toFixed(1) }}</b></label>
      <label><span>点偏移 y_b</span><input v-model.number="localY" type="range" min="-6" max="6" step="0.1" /><b>{{ localY.toFixed(1) }}</b></label>
    </div>
  </div>
</template>

<style scoped>
.cf-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}

.cf-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}

.cf-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px 20px;
  margin-top: 14px;
}

.cf-controls label {
  display: grid;
  grid-template-columns: 100px 1fr 52px;
  gap: 8px;
  align-items: center;
  font-size: 13px;
}

.cf-controls input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}

.cf-controls b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

@media (max-width: 640px) {
  .cf-demo {
    padding: 10px;
  }
  .cf-controls label {
    grid-template-columns: 84px 1fr 48px;
    font-size: 12px;
  }
}
</style>
