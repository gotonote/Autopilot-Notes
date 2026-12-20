<script setup lang="ts">
import { ref, computed, watch, onMounted, onBeforeUnmount } from 'vue'

type Scene = 'straight' | 'right' | 'park' | 'avoid'

const scene = ref<Scene>('straight')
const horizon = ref(8)
const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null

const W = 720
const H = 400

const scenes: { id: Scene; label: string; reasoning: string }[] = [
  { id: 'straight', label: '直行', reasoning: '车道线清晰、前方无遮挡 → 保持当前车道直行' },
  { id: 'right', label: '路口右转', reasoning: '前方到达路口，识别信号与右侧空位 → 减速右转' },
  { id: 'park', label: '靠边停车', reasoning: '识别右侧路缘与停车空位 → 减速向右并入路侧停车' },
  { id: 'avoid', label: '避让行人', reasoning: '右前方检测到行人 → 向左轻微避让并减速，保持安全距离' }
]

const current = computed(() => scenes.find((s) => s.id === scene.value)!)
const actionSummary = computed(() => {
  const n = horizon.value
  switch (scene.value) {
    case 'straight':
      return `${n} 个轨迹点，沿当前车道保持直行`
    case 'right':
      return `${n} 个轨迹点，先减速后右转轨迹`
    case 'park':
      return `${n} 个轨迹点，向右靠边后减速至停车`
    case 'avoid':
      return `${n} 个轨迹点，先向左偏移再回正`
  }
})

function trajectory(sceneId: Scene, i: number) {
  const t = i / 8
  // 车起点 (360, 340)
  const x0 = 360
  const y0 = 340
  switch (sceneId) {
    case 'straight':
      return [x0, y0 - t * 250]
    case 'right':
      return [x0 + (t < 0.35 ? 0 : Math.pow((t - 0.35) / 0.65, 1.6) * 190), y0 - t * 230]
    case 'park':
      return [x0 + Math.pow(t, 1.3) * 105, y0 - t * 150]
    case 'avoid':
      return [x0 - Math.sin(t * Math.PI) * 58, y0 - t * 230]
  }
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

  // 地面
  ctx.fillStyle = '#111c33'
  ctx.fillRect(0, 0, W, H)

  // 横向道路（路口）
  ctx.fillStyle = '#1e293b'
  ctx.fillRect(0, 80, W, 110)
  // 纵向道路
  ctx.fillRect(250, 0, 220, H)

  // 路缘
  ctx.strokeStyle = '#64748b'
  ctx.lineWidth = 3
  ctx.beginPath()
  ctx.moveTo(250, 0)
  ctx.lineTo(250, 80)
  ctx.moveTo(250, 190)
  ctx.lineTo(250, H)
  ctx.moveTo(470, 0)
  ctx.lineTo(470, 80)
  ctx.moveTo(470, 190)
  ctx.lineTo(470, H)
  ctx.stroke()

  // 道路标线
  ctx.strokeStyle = 'rgba(250, 204, 21, 0.75)'
  ctx.lineWidth = 2
  ctx.setLineDash([10, 10])
  ctx.beginPath()
  ctx.moveTo(360, 196)
  ctx.lineTo(360, H)
  ctx.moveTo(360, 0)
  ctx.lineTo(360, 78)
  ctx.moveTo(0, 135)
  ctx.lineTo(246, 135)
  ctx.moveTo(474, 135)
  ctx.lineTo(W, 135)
  ctx.stroke()
  ctx.setLineDash([])

  // 路侧停车区域
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)'
  ctx.strokeRect(480, 235, 110, 80)
  ctx.fillStyle = 'rgba(148, 163, 184, 0.7)'
  ctx.font = '12px system-ui, sans-serif'
  ctx.fillText('路侧停车区', 488, 228)

  // 行人
  if (scene.value === 'avoid') {
    ctx.fillStyle = '#f87171'
    ctx.beginPath()
    ctx.arc(388, 210, 8, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillStyle = '#fca5a5'
    ctx.fillText('行人', 396, 202)
    ctx.strokeStyle = 'rgba(248, 113, 113, 0.4)'
    ctx.setLineDash([4, 4])
    ctx.beginPath()
    ctx.arc(388, 210, 28, 0, Math.PI * 2)
    ctx.stroke()
    ctx.setLineDash([])
  }

  // 自车
  ctx.fillStyle = '#e2e8f0'
  ctx.beginPath()
  ctx.roundRect(336, 320, 48, 58, 10)
  ctx.fill()
  ctx.fillStyle = '#0b1220'
  ctx.font = 'bold 11px system-ui, sans-serif'
  ctx.fillText('EGO', 347, 355)

  // 预测轨迹
  const pts: [number, number][] = []
  for (let i = 1; i <= horizon.value; i++) {
    pts.push(trajectory(scene.value, i) as [number, number])
  }
  ctx.strokeStyle = '#38bdf8'
  ctx.lineWidth = 3
  ctx.beginPath()
  ctx.moveTo(360, 320)
  pts.forEach(([x, y]) => ctx.lineTo(x, y))
  ctx.stroke()

  pts.forEach(([x, y], idx) => {
    ctx.fillStyle = idx === pts.length - 1 ? '#facc15' : '#38bdf8'
    ctx.beginPath()
    ctx.arc(x, y, idx === pts.length - 1 ? 6 : 4, 0, Math.PI * 2)
    ctx.fill()
  })

  // 顶部 token / 输出信息
  const chips = [
    ['视觉 token', '多路相机 + BEV', '#38bdf8'],
    ['语言 token', current.value.label, '#f472b6'],
    ['动作输出', `a_{t:t+${horizon.value}}`, '#34d399']
  ]
  let cx = 18
  for (const [k, v, color] of chips) {
    ctx.fillStyle = color + '22'
    ctx.strokeStyle = color
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.roundRect(cx, 16, 178, 40, 10)
    ctx.fill()
    ctx.stroke()
    ctx.fillStyle = color
    ctx.font = 'bold 11px system-ui, sans-serif'
    ctx.fillText(k, cx + 12, 33)
    ctx.fillStyle = '#cbd5e1'
    ctx.font = '11px ui-monospace, Menlo, monospace'
    ctx.fillText(v, cx + 12, 48)
    cx += 190
  }

  // 底部推理文字
  ctx.fillStyle = 'rgba(226, 232, 240, 0.88)'
  ctx.font = '13px system-ui, sans-serif'
  ctx.fillText('推理：' + current.value.reasoning, 18, H - 16)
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

onBeforeUnmount(() => ro?.disconnect())
watch([scene, horizon], draw)
</script>

<template>
  <div class="vla-demo">
    <canvas ref="canvasRef" aria-label="VLA 视觉语言动作流程交互演示"></canvas>

    <div class="vla-scenes">
      <button
        v-for="s in scenes"
        :key="s.id"
        type="button"
        :class="{ active: scene === s.id }"
        @click="scene = s.id"
      >
        {{ s.label }}
      </button>
    </div>

    <label class="vla-slider">
      <span>动作块长度 H</span>
      <input v-model.number="horizon" type="range" min="4" max="14" step="1" aria-label="动作块长度" />
      <b>{{ horizon }} 步</b>
    </label>

    <div class="vla-readout">
      <div><span>语言指令</span><b>{{ current.label }}</b></div>
      <div><span>动作块长度 H</span><b>{{ horizon }}</b></div>
      <div><span>动作输出</span><b>{{ actionSummary }}</b></div>
    </div>

    <p class="vla-note">
      示意：这是一个概念级交互演示，展示「视觉 token + 语言指令 → 多模态模型 → 动作块（未来轨迹点）」的过程，轨迹为规则示意而非真实模型推理输出。
    </p>
  </div>
</template>

<style scoped>
.vla-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}
.vla-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}
.vla-scenes {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 12px;
}
.vla-scenes button {
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  border-radius: 999px;
  padding: 6px 14px;
  font-size: 13px;
  cursor: pointer;
}
.vla-scenes button.active {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
}
.vla-slider {
  margin-top: 10px;
  display: grid;
  grid-template-columns: 96px 1fr 54px;
  gap: 8px;
  align-items: center;
  font-size: 13px;
}
.vla-slider input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}
.vla-slider b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.vla-readout {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 20px;
  margin-top: 10px;
  font-size: 13px;
}
.vla-readout div {
  display: flex;
  gap: 6px;
}
.vla-readout span {
  color: var(--vp-c-text-2);
}
.vla-readout b {
  font-weight: 600;
}
.vla-note {
  margin: 10px 0 0;
  font-size: 12px;
  color: var(--vp-c-text-2);
  line-height: 1.6;
}
@media (max-width: 640px) {
  .vla-demo { padding: 10px; }
  .vla-slider { grid-template-columns: 82px 1fr 48px; font-size: 12px; }
}
</style>
