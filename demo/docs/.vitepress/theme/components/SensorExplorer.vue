<script setup lang="ts">
import { ref, reactive, computed, watch, onMounted, onBeforeUnmount } from 'vue'

type SensorId = 'camera' | 'lidar' | 'radar' | 'ultrasonic'

const sensors: {
  id: SensorId
  name: string
  color: string
  maxRange: number
  fov: number
  desc: string
  factors: Record<string, number>
}[] = [
  {
    id: 'camera',
    name: '摄像头',
    color: '#60a5fa',
    maxRange: 150,
    fov: 70,
    desc: '高分辨率纹理与语义信息，受光照和天气影响明显',
    factors: { clear: 1, rain: 0.55, night: 0.4, tunnel: 0.7 }
  },
  {
    id: 'lidar',
    name: '激光雷达',
    color: '#34d399',
    maxRange: 200,
    fov: 360,
    desc: '高精度三维点云，雨雪雾会导致点云衰减',
    factors: { clear: 1, rain: 0.6, night: 1, tunnel: 1 }
  },
  {
    id: 'radar',
    name: '毫米波雷达',
    color: '#f59e0b',
    maxRange: 220,
    fov: 40,
    desc: '直接测量距离和速度，穿透雾、烟、灰尘能力强',
    factors: { clear: 1, rain: 0.85, night: 1, tunnel: 1 }
  },
  {
    id: 'ultrasonic',
    name: '超声波雷达',
    color: '#a78bfa',
    maxRange: 5,
    fov: 120,
    desc: '近距离泊车测距，精度高但范围仅 0.1~3 m',
    factors: { clear: 1, rain: 0.8, night: 1, tunnel: 1 }
  }
]

const envs = [
  { id: 'clear', name: '☀️ 晴天' },
  { id: 'rain', name: '🌧️ 雨雾' },
  { id: 'night', name: '🌙 夜间' },
  { id: 'tunnel', name: '🚇 隧道' }
]

const perf: Record<string, Record<string, number>> = {
  clear: { camera: 92, lidar: 95, radar: 90, ultrasonic: 82, gnss: 90, imu: 80 },
  rain: { camera: 48, lidar: 58, radar: 82, ultrasonic: 72, gnss: 65, imu: 80 },
  night: { camera: 38, lidar: 95, radar: 90, ultrasonic: 82, gnss: 90, imu: 80 },
  tunnel: { camera: 68, lidar: 95, radar: 90, ultrasonic: 82, gnss: 5, imu: 80 }
}

const env = ref('clear')
const enabled = reactive<Record<SensorId, boolean>>({
  camera: true,
  lidar: true,
  radar: true,
  ultrasonic: true
})

const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null

const W = 640
const H = 420

const effective = computed(() =>
  sensors.map((s) => ({
    ...s,
    range: s.maxRange * s.factors[env.value]
  }))
)

function resetAll() {
  Object.keys(enabled).forEach((k) => (enabled[k as SensorId] = true))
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

  // 背景网格
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)'
  ctx.lineWidth = 1
  for (let x = 0; x <= W; x += 40) {
    ctx.beginPath()
    ctx.moveTo(x, 0)
    ctx.lineTo(x, H)
    ctx.stroke()
  }
  for (let y = 0; y <= H; y += 40) {
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(W, y)
    ctx.stroke()
  }

  const cx = W / 2
  const cy = H - 96
  const radiusOf = (range: number) => 20 + 190 * Math.pow(Math.min(range, 220) / 220, 0.45)

  for (const s of effective.value) {
    if (!enabled[s.id]) continue
    const radius = radiusOf(s.range)
    const half = (s.fov * Math.PI) / 360
    const start = -Math.PI / 2 - half
    const end = -Math.PI / 2 + half

    ctx.beginPath()
    if (s.fov >= 360) {
      ctx.arc(cx, cy, radius, 0, Math.PI * 2)
    } else {
      ctx.moveTo(cx, cy)
      ctx.arc(cx, cy, radius, start, end)
      ctx.closePath()
    }
    ctx.fillStyle = s.color + '22'
    ctx.fill()
    ctx.strokeStyle = s.color
    ctx.lineWidth = 2
    ctx.stroke()

    // 标签
    const angle = s.fov >= 360 ? -Math.PI / 2 : -Math.PI / 2
    const lx = cx + Math.cos(angle) * (radius + 16)
    const ly = cy + Math.sin(angle) * (radius + 16)
    ctx.fillStyle = s.color
    ctx.font = '12px ui-monospace, Menlo, monospace'
    ctx.textAlign = 'center'
    ctx.fillText(`${s.name} ${Math.round(s.range)}m`, lx, s.fov >= 360 ? ly - 4 : ly)
    ctx.textAlign = 'left'
  }

  // 车辆
  ctx.fillStyle = '#e2e8f0'
  ctx.beginPath()
  ctx.roundRect(cx - 22, cy - 16, 44, 36, 8)
  ctx.fill()
  ctx.fillStyle = '#0b1220'
  ctx.font = '12px ui-monospace, Menlo, monospace'
  ctx.textAlign = 'center'
  ctx.fillText('自车', cx, cy + 5)
  ctx.textAlign = 'left'

  // 说明
  ctx.fillStyle = 'rgba(226, 232, 240, 0.75)'
  ctx.font = '13px system-ui, sans-serif'
  ctx.fillText('俯视示意图 · 覆盖范围经过缩放以便观察，非等比', 16, 24)
  ctx.fillStyle = 'rgba(148, 163, 184, 0.9)'
  ctx.font = '12px ui-monospace, Menlo, monospace'
  ctx.fillText(`当前环境：${envs.find((e) => e.id === env.value)?.name}`, 16, 46)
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
watch([env, enabled], draw, { deep: true })
</script>

<template>
  <div class="se-demo">
    <div class="se-env">
      <button
        v-for="e in envs"
        :key="e.id"
        type="button"
        :class="{ active: env === e.id }"
        @click="env = e.id"
      >
        {{ e.name }}
      </button>
    </div>

    <canvas ref="canvasRef" aria-label="传感器覆盖范围交互演示"></canvas>

    <div class="se-toggles">
      <label v-for="s in sensors" :key="s.id" class="se-chip" :style="{ '--c': s.color }">
        <input v-model="enabled[s.id]" type="checkbox" />
        <span class="dot"></span>{{ s.name }}
      </label>
      <button type="button" class="se-reset" @click="resetAll">全部显示</button>
    </div>

    <div class="se-cards">
      <div v-for="s in effective" :key="s.id" class="se-card" :style="{ '--c': s.color }">
        <div class="se-head">
          <strong>{{ s.name }}</strong>
          <span>{{ s.maxRange }} m · FOV {{ s.fov }}°</span>
        </div>
        <p>{{ s.desc }}</p>
        <div class="se-range">
          当前有效范围：<b>{{ s.range.toFixed(s.range < 10 ? 1 : 0) }} m</b>
        </div>
      </div>
    </div>

    <div class="se-perf">
      <div class="se-perf-title">各传感器在当前环境下的表现</div>
      <div v-for="row in [
        ['camera', '摄像头', '#60a5fa'],
        ['lidar', '激光雷达', '#34d399'],
        ['radar', '毫米波雷达', '#f59e0b'],
        ['ultrasonic', '超声波雷达', '#a78bfa'],
        ['gnss', 'GNSS', '#38bdf8'],
        ['imu', 'IMU', '#f472b6']
      ]" :key="row[0]" class="se-perf-row">
        <span>{{ row[1] }}</span>
        <div class="se-bar"><i :style="{ width: perf[env][row[0]] + '%', background: row[2] }"></i></div>
        <b>{{ perf[env][row[0]] }}</b>
      </div>
    </div>
  </div>
</template>

<style scoped>
.se-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}

.se-env {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 12px;
}

.se-env button,
.se-reset {
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  border-radius: 999px;
  padding: 6px 12px;
  font-size: 13px;
  cursor: pointer;
}

.se-env button.active {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
}

.se-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}

.se-toggles {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 12px;
}

.se-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 999px;
  padding: 4px 10px;
  font-size: 13px;
  cursor: pointer;
}

.se-chip input {
  accent-color: var(--c);
}

.se-chip .dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--c);
}

.se-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
  gap: 10px;
  margin-top: 14px;
}

.se-card {
  border: 1px solid var(--vp-c-divider);
  border-left: 3px solid var(--c);
  border-radius: 10px;
  padding: 10px 12px;
  background: var(--vp-c-bg);
  font-size: 13px;
}

.se-head {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  align-items: baseline;
}

.se-head strong {
  color: var(--c);
}

.se-head span {
  font-size: 11px;
  color: var(--vp-c-text-2);
  font-variant-numeric: tabular-nums;
}

.se-card p {
  margin: 6px 0;
  color: var(--vp-c-text-2);
  line-height: 1.5;
}

.se-range b {
  color: var(--c);
  font-variant-numeric: tabular-nums;
}

.se-perf {
  margin-top: 16px;
  padding-top: 12px;
  border-top: 1px dashed var(--vp-c-divider);
}

.se-perf-title {
  font-size: 13px;
  color: var(--vp-c-text-2);
  margin-bottom: 8px;
}

.se-perf-row {
  display: grid;
  grid-template-columns: 84px 1fr 32px;
  gap: 8px;
  align-items: center;
  font-size: 12px;
  margin-bottom: 6px;
}

.se-bar {
  height: 8px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.18);
  overflow: hidden;
}

.se-bar i {
  display: block;
  height: 100%;
  border-radius: inherit;
  transition: width 0.35s ease;
}

.se-perf-row b {
  text-align: right;
  font-variant-numeric: tabular-nums;
  font-weight: 600;
}

@media (max-width: 640px) {
  .se-demo { padding: 10px; }
}
</style>
