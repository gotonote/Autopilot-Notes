<script setup lang="ts">
import { ref, computed, watch, onMounted, onBeforeUnmount } from 'vue'

const T = 1000
const t = ref(0)
const direction = ref<1 | -1 | 0>(0)
const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null
let raf = 0
let last = 0

const W = 680
const H = 360

function mulberry32(a: number) {
  return function () {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let x = Math.imul(a ^ (a >>> 15), 1 | a)
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296
  }
}

function gaussian(rand: () => number) {
  let u = 0
  let v = 0
  while (u === 0) u = rand()
  while (v === 0) v = rand()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

const N = 160
const rand = mulberry32(42)
const points = Array.from({ length: N }, (_, i) => {
  const a = (i / N) * Math.PI * 2
  const r = 1.15 + 0.15 * Math.sin(a * 3)
  return {
    x0: r * Math.cos(a),
    y0: r * Math.sin(a),
    nx: gaussian(rand),
    ny: gaussian(rand),
    hue: Math.round(190 + (i / N) * 120)
  }
})

const alphaBar = computed(() => {
  const c = Math.cos((t.value / T) * (Math.PI / 2))
  return c * c
})
const noiseWeight = computed(() => Math.sqrt(Math.max(0, 1 - alphaBar.value)))
const signalWeight = computed(() => Math.sqrt(Math.max(0, alphaBar.value)))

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
  const cy = H / 2
  const scale = 47
  const toPx = (x: number, y: number): [number, number] => [cx + x * scale, cy - y * scale]

  // 网格
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)'
  ctx.lineWidth = 1
  for (let g = -6; g <= 6; g += 1) {
    const [px] = toPx(g / 2, 0)
    ctx.beginPath()
    ctx.moveTo(px, 0)
    ctx.lineTo(px, H)
    ctx.stroke()
    const [, py] = toPx(0, g / 2)
    ctx.beginPath()
    ctx.moveTo(0, py)
    ctx.lineTo(W, py)
    ctx.stroke()
  }
  // 坐标轴
  ctx.strokeStyle = 'rgba(100, 116, 139, 0.7)'
  ctx.lineWidth = 1.5
  ctx.beginPath()
  ctx.moveTo(0, cy)
  ctx.lineTo(W, cy)
  ctx.moveTo(cx, 0)
  ctx.lineTo(cx, H)
  ctx.stroke()

  const a = alphaBar.value
  const s = Math.sqrt(a)
  const nw = Math.sqrt(Math.max(0, 1 - a))

  // 理论参考圆（噪声接近高斯时的尺度）
  if (nw > 0.15) {
    ctx.strokeStyle = 'rgba(192, 132, 252, 0.25)'
    ctx.setLineDash([5, 5])
    ctx.beginPath()
    ctx.arc(cx, cy, nw * scale, 0, Math.PI * 2)
    ctx.stroke()
    ctx.setLineDash([])
  }

  for (const p of points) {
    const x = s * p.x0 + nw * p.nx
    const y = s * p.y0 + nw * p.ny
    const [px, py] = toPx(x, y)
    ctx.fillStyle = `hsla(${p.hue}, 85%, 65%, 0.78)`
    ctx.beginPath()
    ctx.arc(px, py, 3, 0, Math.PI * 2)
    ctx.fill()
  }

  // 公式与读数
  ctx.fillStyle = 'rgba(226, 232, 240, 0.9)'
  ctx.font = '13px ui-monospace, Menlo, monospace'
  ctx.fillText('x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε', 16, 24)
  ctx.fillStyle = 'rgba(148, 163, 184, 0.9)'
  ctx.font = '12px system-ui, sans-serif'
  ctx.fillText(
    `t = ${t.value} / ${T}   ᾱ_t = ${a.toFixed(3)}   数据权重 = ${s.toFixed(3)}   噪声权重 = ${nw.toFixed(3)}`,
    16,
    H - 14
  )
}

function loop(ts: number) {
  if (!last) last = ts
  const dt = ts - last
  last = ts
  if (direction.value !== 0 && dt > 16) {
    const step = direction.value * 6
    t.value = Math.max(0, Math.min(T, t.value + step))
    if (t.value === 0 || t.value === T) direction.value = 0
  }
  draw()
  raf = requestAnimationFrame(loop)
}

function play(dir: 1 | -1) {
  if (dir === 1 && t.value >= T) t.value = 0
  if (dir === -1 && t.value <= 0) t.value = T
  direction.value = dir
}

function reset() {
  direction.value = 0
  t.value = 0
}

function onScrub(e: Event) {
  direction.value = 0
  t.value = Number((e.target as HTMLInputElement).value)
}

onMounted(() => {
  draw()
  if (canvasRef.value) {
    ro = new ResizeObserver(draw)
    ro.observe(canvasRef.value)
  }
  raf = requestAnimationFrame(loop)
})

onBeforeUnmount(() => {
  cancelAnimationFrame(raf)
  ro?.disconnect()
})

watch([t, direction], draw)
</script>

<template>
  <div class="df-demo">
    <canvas ref="canvasRef" aria-label="扩散模型加噪与去噪过程演示"></canvas>
    <div class="df-controls">
      <div class="df-buttons">
        <button type="button" @click="play(1)">▶ 加噪动画</button>
        <button type="button" @click="play(-1)">◀ 去噪动画</button>
        <button type="button" @click="reset">↺ 重置</button>
        <span class="df-tip">x₀ 来自环形分布，加噪后逐渐接近标准高斯噪声</span>
      </div>
      <label class="df-slider">
        <span>扩散时间步 t</span>
        <input type="range" min="0" :max="T" step="1" :value="t" aria-label="扩散时间步" @input="onScrub" />
        <b>{{ t }}</b>
      </label>
    </div>
    <p class="df-note">
      示意：按前向扩散闭式解 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$ 绘制点云演化；反向动画展示从噪声逐步还原数据的路径。
    </p>
  </div>
</template>

<style scoped>
.df-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}
.df-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}
.df-controls {
  margin-top: 12px;
  display: grid;
  gap: 10px;
}
.df-buttons {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.df-buttons button {
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  border-radius: 8px;
  padding: 6px 12px;
  font-size: 13px;
  cursor: pointer;
}
.df-buttons button:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}
.df-tip {
  font-size: 12px;
  color: var(--vp-c-text-2);
}
.df-slider {
  display: grid;
  grid-template-columns: 90px 1fr 48px;
  gap: 8px;
  align-items: center;
  font-size: 13px;
}
.df-slider input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}
.df-slider b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.df-note {
  margin: 10px 0 0;
  font-size: 12px;
  color: var(--vp-c-text-2);
  line-height: 1.6;
}
@media (max-width: 640px) {
  .df-demo { padding: 10px; }
  .df-slider { grid-template-columns: 76px 1fr 44px; font-size: 12px; }
}
</style>
