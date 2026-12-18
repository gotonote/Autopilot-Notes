<script setup lang="ts">
import { reactive, watch, onMounted, onBeforeUnmount, ref } from 'vue'

const layers = reactive({
  road: true,
  lane: true,
  sign: true,
  obstacle: true,
  feature: true
})

const layerDefs = [
  { key: 'road', name: '道路层', color: '#64748b' },
  { key: 'lane', name: '车道层', color: '#facc15' },
  { key: 'sign', name: '交通标志层', color: '#f87171' },
  { key: 'obstacle', name: '障碍物层', color: '#fb923c' },
  { key: 'feature', name: '定位特征层', color: '#38bdf8' }
] as const

const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null
const W = 640
const H = 380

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

  // 道路层：十字路口
  if (layers.road) {
    ctx.strokeStyle = '#334155'
    ctx.lineWidth = 96
    ctx.lineCap = 'butt'
    ctx.beginPath()
    ctx.moveTo(0, 190)
    ctx.lineTo(W, 190)
    ctx.moveTo(320, 0)
    ctx.lineTo(320, H)
    ctx.stroke()

    ctx.strokeStyle = '#475569'
    ctx.lineWidth = 2
    // 道路边界
    for (const d of [-48, 48]) {
      ctx.beginPath()
      ctx.moveTo(0, 190 + d)
      ctx.lineTo(272, 190 + d)
      ctx.moveTo(368, 190 + d)
      ctx.lineTo(W, 190 + d)
      ctx.moveTo(320 + d, 0)
      ctx.lineTo(320 + d, 142)
      ctx.moveTo(320 + d, 238)
      ctx.lineTo(320 + d, H)
      ctx.stroke()
    }
  }

  // 车道层：车道线 + 停止线 + 转向箭头
  if (layers.lane) {
    ctx.strokeStyle = 'rgba(250, 204, 21, 0.85)'
    ctx.lineWidth = 2
    ctx.setLineDash([10, 8])
    for (const d of [-16, 16]) {
      ctx.beginPath()
      ctx.moveTo(0, 190 + d)
      ctx.lineTo(256, 190 + d)
      ctx.moveTo(384, 190 + d)
      ctx.lineTo(W, 190 + d)
      ctx.moveTo(320 + d, 0)
      ctx.lineTo(320 + d, 126)
      ctx.moveTo(320 + d, 254)
      ctx.lineTo(320 + d, H)
      ctx.stroke()
    }
    ctx.setLineDash([])
    // 中心双黄线
    ctx.strokeStyle = '#f59e0b'
    ctx.lineWidth = 2
    for (const d of [-2, 2]) {
      ctx.beginPath()
      ctx.moveTo(0, 190 + d)
      ctx.lineTo(250, 190 + d)
      ctx.moveTo(390, 190 + d)
      ctx.lineTo(W, 190 + d)
      ctx.moveTo(320 + d, 0)
      ctx.lineTo(320 + d, 120)
      ctx.moveTo(320 + d, 260)
      ctx.lineTo(320 + d, H)
      ctx.stroke()
    }
    // 停止线
    ctx.strokeStyle = '#e2e8f0'
    ctx.lineWidth = 3
    ctx.beginPath()
    ctx.moveTo(240, 160)
    ctx.lineTo(240, 188)
    ctx.moveTo(400, 192)
    ctx.lineTo(400, 220)
    ctx.stroke()
    // 车道箭头
    ctx.fillStyle = '#e2e8f0'
    const arrow = (x: number, y: number, dir: string) => {
      ctx.save()
      ctx.translate(x, y)
      ctx.rotate(dir === 'right' ? -Math.PI / 2 : dir === 'left' ? Math.PI / 2 : 0)
      ctx.beginPath()
      ctx.moveTo(0, -12)
      ctx.lineTo(6, -2)
      ctx.lineTo(2, -2)
      ctx.lineTo(2, 12)
      ctx.lineTo(-2, 12)
      ctx.lineTo(-2, -2)
      ctx.lineTo(-6, -2)
      ctx.closePath()
      ctx.fill()
      ctx.restore()
    }
    arrow(120, 174, 'right')
    arrow(120, 206, 'left')
    arrow(304, 80, 'down')
    arrow(336, 310, 'up')
  }

  // 交通标志层：红绿灯 + 限速牌
  if (layers.sign) {
    const light = (x: number, y: number) => {
      ctx.fillStyle = '#0f172a'
      ctx.strokeStyle = '#f87171'
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.roundRect(x - 9, y - 18, 18, 36, 4)
      ctx.fill()
      ctx.stroke()
      ctx.fillStyle = '#ef4444'
      ctx.beginPath()
      ctx.arc(x, y - 9, 4, 0, Math.PI * 2)
      ctx.fill()
      ctx.fillStyle = '#facc15'
      ctx.beginPath()
      ctx.arc(x, y, 4, 0, Math.PI * 2)
      ctx.fill()
      ctx.fillStyle = '#4ade80'
      ctx.beginPath()
      ctx.arc(x, y + 9, 4, 0, Math.PI * 2)
      ctx.fill()
    }
    light(256, 130)
    light(384, 254)
    light(268, 250)

    const speedSign = (x: number, y: number, text: string) => {
      ctx.fillStyle = '#f8fafc'
      ctx.strokeStyle = '#ef4444'
      ctx.lineWidth = 3
      ctx.beginPath()
      ctx.arc(x, y, 12, 0, Math.PI * 2)
      ctx.fill()
      ctx.stroke()
      ctx.fillStyle = '#0f172a'
      ctx.font = 'bold 11px system-ui, sans-serif'
      ctx.textAlign = 'center'
      ctx.fillText(text, x, y + 4)
      ctx.textAlign = 'left'
    }
    speedSign(170, 150, '60')
    speedSign(470, 230, '40')
  }

  // 障碍物层：路沿、护栏、减速带
  if (layers.obstacle) {
    ctx.fillStyle = 'rgba(251, 146, 60, 0.8)'
    // 护栏
    ctx.fillRect(30, 145, 90, 6)
    ctx.fillRect(430, 234, 100, 6)
    // 路沿块
    ctx.fillRect(278, 60, 12, 40)
    ctx.fillRect(362, 270, 12, 46)
    // 减速带
    ctx.fillStyle = 'rgba(251, 146, 60, 0.55)'
    for (let i = 0; i < 5; i++) {
      ctx.beginPath()
      ctx.arc(540 + i * 14, 190, 5, 0, Math.PI * 2)
      ctx.fill()
    }
    // 静态障碍
    ctx.fillStyle = '#fb923c'
    ctx.beginPath()
    ctx.roundRect(100, 225, 20, 14, 3)
    ctx.fill()
  }

  // 定位特征层：杆状物、地面标识
  if (layers.feature) {
    const pole = (x: number, y: number) => {
      ctx.strokeStyle = '#38bdf8'
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.arc(x, y, 6, 0, Math.PI * 2)
      ctx.stroke()
      ctx.beginPath()
      ctx.moveTo(x - 10, y)
      ctx.lineTo(x + 10, y)
      ctx.moveTo(x, y - 10)
      ctx.lineTo(x, y + 10)
      ctx.stroke()
    }
    pole(330, 48)
    pole(290, 150)
    pole(365, 255)
    pole(560, 160)
    pole(60, 230)

    // 地面标识（菱形）
    const diamond = (x: number, y: number) => {
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.7)'
      ctx.setLineDash([4, 3])
      ctx.beginPath()
      ctx.moveTo(x, y - 8)
      ctx.lineTo(x + 12, y)
      ctx.lineTo(x, y + 8)
      ctx.lineTo(x - 12, y)
      ctx.closePath()
      ctx.stroke()
      ctx.setLineDash([])
    }
    diamond(150, 190)
    diamond(470, 190)
  }

  // 自车
  ctx.fillStyle = '#22d3ee'
  ctx.beginPath()
  ctx.roundRect(306, 210, 28, 16, 4)
  ctx.fill()
  ctx.fillStyle = '#0b1220'
  ctx.font = 'bold 9px system-ui, sans-serif'
  ctx.fillText('EGO', 310, 222)

  ctx.fillStyle = 'rgba(226, 232, 240, 0.75)'
  ctx.font = '12px system-ui, sans-serif'
  ctx.fillText('高精地图图层叠加示意', 14, 22)
}

onMounted(() => {
  draw()
  if (canvasRef.value) {
    ro = new ResizeObserver(draw)
    ro.observe(canvasRef.value)
  }
})
onBeforeUnmount(() => ro?.disconnect())
watch(layers, draw)
</script>

<template>
  <div class="hm-demo">
    <canvas ref="canvasRef" aria-label="高精地图图层交互演示"></canvas>
    <div class="hm-toggles">
      <label
        v-for="l in layerDefs"
        :key="l.key"
        class="hm-chip"
        :class="{ off: !layers[l.key] }"
        :style="{ '--c': l.color }"
      >
        <input v-model="layers[l.key]" type="checkbox" />
        <span class="dot"></span>{{ l.name }}
      </label>
    </div>
    <p class="hm-note">逐个关闭/开启图层，观察高精地图如何由道路、车道、交通标志、障碍物和定位特征共同组成。</p>
  </div>
</template>

<style scoped>
.hm-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}
.hm-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}
.hm-toggles {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 12px;
}
.hm-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid var(--c);
  color: var(--c);
  border-radius: 999px;
  padding: 4px 10px;
  font-size: 13px;
  cursor: pointer;
  transition: opacity 0.15s ease;
}
.hm-chip.off {
  opacity: 0.45;
}
.hm-chip input {
  accent-color: var(--c);
}
.hm-chip .dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--c);
}
.hm-note {
  margin: 10px 0 0;
  font-size: 13px;
  color: var(--vp-c-text-2);
}
@media (max-width: 640px) {
  .hm-demo { padding: 10px; }
}
</style>
