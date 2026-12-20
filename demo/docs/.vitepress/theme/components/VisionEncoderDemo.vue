<script setup lang="ts">
import { ref, computed, watch, onMounted, onBeforeUnmount } from 'vue'

type ModelId = 'vit' | 'clip' | 'siglip' | 'dinov2'

const resolution = ref(224)
const patchSize = ref(16)
const model = ref<ModelId>('vit')
const canvasRef = ref<HTMLCanvasElement | null>(null)
let ro: ResizeObserver | null = null

const W = 680
const H = 340

const models: Record<ModelId, { name: string; signal: string; output: string; pros: string; cons: string; use: string; color: string }> = {
  vit: {
    name: 'ViT',
    signal: '监督学习 / 自监督学习',
    output: 'Patch tokens + [CLS] 全局特征',
    pros: '全局注意力，扩展性强，适合做大模型视觉骨干',
    cons: '需要较多数据；分辨率高时 token 数与注意力开销大',
    use: 'BEV / 占用栅格 / 多任务感知骨干',
    color: '#38bdf8'
  },
  clip: {
    name: 'CLIP',
    signal: '图文对比学习（批内 softmax）',
    output: '图文对齐的全局 embedding',
    pros: '开放词汇语义、零样本分类与文本检索能力强',
    cons: '偏图像级全局对齐，细粒度定位与密集预测弱；依赖 batch 负样本',
    use: 'VLM / VLA 的语言对齐视觉编码器',
    color: '#a78bfa'
  },
  siglip: {
    name: 'SigLIP',
    signal: '图文成对 Sigmoid 损失',
    output: '图文对齐的全局与密集特征',
    pros: '无需整批 softmax，小/中 batch 更高效，扩展性好',
    cons: '仍需大规模图文对；细粒度定位需要额外训练或融合',
    use: '现代 VLM / VLA 视觉编码器',
    color: '#34d399'
  },
  dinov2: {
    name: 'DINOv2',
    signal: '纯视觉自监督（DINO 自蒸馏 + iBOT）',
    output: '通用视觉特征与密集 patch 特征',
    pros: '空间结构/几何理解强，冻结特征质量高，不依赖语言标签',
    cons: '没有语言对齐能力，不能直接做文本-图像匹配',
    use: '场景结构、深度/几何、密集特征与视觉骨干',
    color: '#f59e0b'
  }
}

const grid = computed(() => Math.floor(resolution.value / patchSize.value))
const tokens = computed(() => grid.value * grid.value + 1)
const attnEntries = computed(() => tokens.value * tokens.value)
const info = computed(() => models[model.value])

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

  // 合成“图像”
  const ix = 32
  const iy = 74
  const size = 228
  const g = ctx.createLinearGradient(ix, iy, ix + size, iy + size)
  g.addColorStop(0, '#0f3b5c')
  g.addColorStop(0.55, '#1d4d4a')
  g.addColorStop(1, '#3b2d5c')
  ctx.fillStyle = g
  ctx.fillRect(ix, iy, size, size)
  // 道路与物体示意
  ctx.fillStyle = 'rgba(226,232,240,0.12)'
  ctx.fillRect(ix + size * 0.42, iy, size * 0.16, size)
  ctx.strokeStyle = 'rgba(250,204,21,0.7)'
  ctx.lineWidth = 2
  ctx.setLineDash([8, 8])
  ctx.beginPath()
  ctx.moveTo(ix + size * 0.5, iy)
  ctx.lineTo(ix + size * 0.5, iy + size)
  ctx.stroke()
  ctx.setLineDash([])
  ctx.fillStyle = 'rgba(248,113,113,0.8)'
  ctx.beginPath()
  ctx.roundRect(ix + size * 0.62, iy + size * 0.46, 24, 38, 5)
  ctx.fill()
  ctx.fillStyle = 'rgba(56,189,248,0.8)'
  ctx.beginPath()
  ctx.roundRect(ix + size * 0.43, iy + size * 0.72, 26, 40, 5)
  ctx.fill()

  // patch 网格
  const n = grid.value
  ctx.strokeStyle = 'rgba(248,250,252,0.45)'
  ctx.lineWidth = 1
  for (let i = 0; i <= n; i++) {
    const p = (i / n) * size
    ctx.beginPath()
    ctx.moveTo(ix + p, iy)
    ctx.lineTo(ix + p, iy + size)
    ctx.moveTo(ix, iy + p)
    ctx.lineTo(ix + size, iy + p)
    ctx.stroke()
  }
  // 高亮一个 patch（表示一个 token）
  ctx.fillStyle = 'rgba(56,189,248,0.35)'
  ctx.strokeStyle = '#38bdf8'
  ctx.lineWidth = 2
  const cw = size / n
  ctx.fillRect(ix + cw * Math.floor(n * 0.3), iy + cw * Math.floor(n * 0.55), cw, cw)
  ctx.strokeRect(ix + cw * Math.floor(n * 0.3), iy + cw * Math.floor(n * 0.55), cw, cw)

  // 右侧 token 示意
  ctx.fillStyle = 'rgba(226,232,240,0.85)'
  ctx.font = '13px ui-monospace, Menlo, monospace'
  ctx.fillText(`分辨率 ${resolution.value}×${resolution.value}`, 310, 104)
  ctx.fillText(`patch ${patchSize.value}×${patchSize.value}`, 310, 132)
  ctx.fillText(`网格 ${n}×${n} = ${n * n} patches`, 310, 160)
  ctx.fillText(`输入序列长度 N = ${tokens.value}（含 [CLS]）`, 310, 188)
  ctx.fillStyle = '#facc15'
  ctx.fillText(`注意力矩阵规模 ≈ ${(attnEntries.value / 1000).toFixed(1)}k`, 310, 216)

  // 右侧 token 条形示意
  ctx.fillStyle = '#38bdf8'
  ctx.font = '12px system-ui, sans-serif'
  ctx.fillText('[CLS]', 310, 256)
  ctx.fillStyle = 'rgba(56,189,248,0.65)'
  const shown = Math.min(n * n, 24)
  for (let i = 0; i < shown; i++) {
    const x = 310 + (i % 12) * 28
    const y = 268 + Math.floor(i / 12) * 26
    ctx.fillRect(x, y, 22, 16)
  }
  if (n * n > shown) {
    ctx.fillStyle = 'rgba(148,163,184,0.85)'
    ctx.fillText(`... 共 ${n * n} 个 patch token`, 310, 332)
  }

  // 顶部模型标签
  ctx.fillStyle = info.value.color + '22'
  ctx.strokeStyle = info.value.color
  ctx.lineWidth = 1
  ctx.beginPath()
  ctx.roundRect(32, 20, 170, 36, 10)
  ctx.fill()
  ctx.stroke()
  ctx.fillStyle = info.value.color
  ctx.font = 'bold 13px system-ui, sans-serif'
  ctx.fillText(info.value.name + ' 视觉编码器', 46, 43)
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
watch([resolution, patchSize, model], draw)
</script>

<template>
  <div class="ve-demo">
    <canvas ref="canvasRef" aria-label="视觉编码器 patch 化与模型对比演示"></canvas>

    <div class="ve-tabs">
      <button
        v-for="(m, id) in models"
        :key="id"
        type="button"
        :class="{ active: model === id }"
        :style="{ '--c': m.color }"
        @click="model = id as ModelId"
      >
        {{ m.name }}
      </button>
    </div>

    <div class="ve-controls">
      <div class="ve-row">
        <span>图像分辨率</span>
        <div class="ve-chips">
          <button v-for="r in [224, 384, 518]" :key="r" type="button" :class="{ active: resolution === r }" @click="resolution = r">{{ r }}</button>
        </div>
      </div>
      <div class="ve-row">
        <span>Patch 大小</span>
        <div class="ve-chips">
          <button v-for="p in [8, 14, 16, 32]" :key="p" type="button" :class="{ active: patchSize === p }" @click="patchSize = p">{{ p }}×{{ p }}</button>
        </div>
      </div>
    </div>

    <div class="ve-readout">
      <div><span>Token 数</span><b>{{ tokens }}</b></div>
      <div><span>注意力矩阵</span><b>{{ (attnEntries / 1000).toFixed(1) }}k</b></div>
      <div><span>输入</span><b>{{ resolution }}×{{ resolution }} / {{ patchSize }}²</b></div>
    </div>

    <div class="ve-info" :style="{ '--c': info.color }">
      <div class="ve-info-head"><b>{{ info.name }}</b><span>{{ info.signal }}</span></div>
      <p><strong>输出：</strong>{{ info.output }}</p>
      <p><strong>优势：</strong>{{ info.pros }}</p>
      <p><strong>局限：</strong>{{ info.cons }}</p>
      <p><strong>典型用途：</strong>{{ info.use }}</p>
    </div>

    <p class="ve-note">
      提示：把分辨率从 224 调到 518、patch 从 16 调到 8，观察 token 数与注意力矩阵规模的平方级增长——这正是高分辨率视觉编码器计算成本高的原因。
    </p>
  </div>
</template>

<style scoped>
.ve-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}
.ve-demo canvas {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 12px;
}
.ve-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 12px;
}
.ve-tabs button {
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  border-radius: 999px;
  padding: 6px 14px;
  font-size: 13px;
  cursor: pointer;
}
.ve-tabs button.active {
  border-color: var(--c);
  color: var(--c);
  background: var(--vp-c-bg-soft);
}
.ve-controls {
  display: grid;
  gap: 8px;
  margin-top: 10px;
}
.ve-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  font-size: 13px;
}
.ve-row > span {
  color: var(--vp-c-text-2);
  min-width: 76px;
}
.ve-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.ve-chips button {
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  border-radius: 8px;
  padding: 4px 10px;
  font-size: 12px;
  cursor: pointer;
}
.ve-chips button.active {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
}
.ve-readout {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 20px;
  margin-top: 10px;
  font-size: 13px;
}
.ve-readout div {
  display: flex;
  gap: 6px;
}
.ve-readout span {
  color: var(--vp-c-text-2);
}
.ve-readout b {
  font-variant-numeric: tabular-nums;
  color: var(--vp-c-brand-1);
}
.ve-info {
  margin-top: 12px;
  border: 1px solid var(--vp-c-divider);
  border-left: 3px solid var(--c);
  border-radius: 10px;
  padding: 10px 12px;
  background: var(--vp-c-bg);
  font-size: 13px;
}
.ve-info-head {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: baseline;
  margin-bottom: 4px;
}
.ve-info-head b {
  color: var(--c);
  font-size: 14px;
}
.ve-info-head span {
  font-size: 12px;
  color: var(--vp-c-text-2);
}
.ve-info p {
  margin: 4px 0;
  color: var(--vp-c-text-2);
  line-height: 1.55;
}
.ve-note {
  margin: 10px 0 0;
  font-size: 12px;
  color: var(--vp-c-text-2);
  line-height: 1.6;
}
@media (max-width: 640px) {
  .ve-demo { padding: 10px; }
}
</style>
