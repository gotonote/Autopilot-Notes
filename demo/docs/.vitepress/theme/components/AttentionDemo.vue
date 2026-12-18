<script setup lang="ts">
import { ref, computed } from 'vue'

const tokens = [
  { w: '自动驾驶', v: [1.0, 0.35] },
  { w: '车辆', v: [0.95, 0.3] },
  { w: '在', v: [0.1, 0.9] },
  { w: '雨天', v: [-0.45, 0.85] },
  { w: '需要', v: [0.15, 1.0] },
  { w: '可靠', v: [0.75, -0.15] },
  { w: '的', v: [0.1, 0.95] },
  { w: '传感器', v: [0.9, 0.25] }
]

const queryIdx = ref(0)
const temperature = ref(0.7)

const weights = computed(() => {
  const q = tokens[queryIdx.value].v
  const scores = tokens.map((t, j) => {
    const dot = q[0] * t.v[0] + q[1] * t.v[1]
    return dot / temperature.value - 0.06 * Math.abs(queryIdx.value - j)
  })
  const max = Math.max(...scores)
  const exps = scores.map((s) => Math.exp(s - max))
  const sum = exps.reduce((a, b) => a + b, 0)
  return exps.map((e) => e / sum)
})

const maxWeight = computed(() => Math.max(...weights.value))
</script>

<template>
  <div class="at-demo">
    <div class="at-controls">
      <label>
        <span>Softmax 温度</span>
        <input v-model.number="temperature" type="range" min="0.2" max="2" step="0.05" />
        <b>{{ temperature.toFixed(2) }}</b>
      </label>
      <span class="at-hint">点击任意词作为 Query，观察它对其他词的注意力权重</span>
    </div>

    <div class="at-tokens">
      <button
        v-for="(t, i) in tokens"
        :key="i"
        type="button"
        class="at-token"
        :class="{ active: i === queryIdx }"
        :style="{ '--alpha': 0.1 + 0.9 * (weights[i] / maxWeight) }"
        @click="queryIdx = i"
      >
        <span>{{ t.w }}</span>
        <em>{{ (weights[i] * 100).toFixed(0) }}%</em>
      </button>
    </div>

    <div class="at-bars">
      <div v-for="(t, i) in tokens" :key="i" class="at-bar-row" :class="{ active: i === queryIdx }">
        <span class="at-word">{{ t.w }}</span>
        <div class="at-bar">
          <i :style="{ width: weights[i] * 100 + '%' }"></i>
        </div>
        <b>{{ weights[i].toFixed(3) }}</b>
      </div>
    </div>
  </div>
</template>

<style scoped>
.at-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}
.at-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 20px;
  font-size: 13px;
}
.at-controls label {
  display: flex;
  align-items: center;
  gap: 8px;
}
.at-controls input[type='range'] {
  width: 140px;
  accent-color: var(--vp-c-brand-1);
}
.at-controls b {
  font-variant-numeric: tabular-nums;
  width: 34px;
}
.at-hint {
  color: var(--vp-c-text-2);
}
.at-tokens {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 16px 0;
}
.at-token {
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  padding: 7px 12px;
  cursor: pointer;
  background: rgba(56, 189, 248, var(--alpha));
  color: var(--vp-c-text-1);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  transition: transform 0.15s ease, border-color 0.15s ease;
}
.at-token:hover {
  transform: translateY(-2px);
}
.at-token.active {
  border-color: #facc15;
  box-shadow: 0 0 0 2px rgba(250, 204, 21, 0.35);
}
.at-token em {
  font-style: normal;
  font-size: 11px;
  opacity: 0.8;
  font-variant-numeric: tabular-nums;
}
.at-bars {
  display: grid;
  gap: 5px;
}
.at-bar-row {
  display: grid;
  grid-template-columns: 76px 1fr 46px;
  gap: 8px;
  align-items: center;
  font-size: 12px;
  opacity: 0.85;
}
.at-bar-row.active {
  opacity: 1;
  font-weight: 600;
}
.at-word {
  color: var(--vp-c-text-2);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.at-bar {
  height: 8px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.18);
  overflow: hidden;
}
.at-bar i {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: linear-gradient(90deg, #38bdf8, #a78bfa);
  transition: width 0.2s ease;
}
.at-bar-row b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
@media (max-width: 640px) {
  .at-demo { padding: 10px; }
  .at-bar-row { grid-template-columns: 64px 1fr 40px; }
}
</style>
