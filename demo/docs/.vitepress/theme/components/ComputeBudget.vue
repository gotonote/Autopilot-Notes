<script setup lang="ts">
import { ref, computed } from 'vue'

const hz = ref(30)
const perception = ref(18)
const planning = ref(8)
const control = ref(2)

const budget = computed(() => 1000 / hz.value)
const total = computed(() => perception.value + planning.value + control.value)
const over = computed(() => total.value > budget.value)
const barMax = computed(() => Math.max(budget.value, total.value) * 1.12)
const pct = (v: number) => (v / barMax.value) * 100
</script>

<template>
  <div class="cb-demo">
    <div class="cb-controls">
      <label><span>目标帧率</span><input v-model.number="hz" type="range" min="10" max="60" step="5" /><b>{{ hz }} Hz</b></label>
      <label><span>感知耗时</span><input v-model.number="perception" type="range" min="2" max="60" step="1" /><b>{{ perception }} ms</b></label>
      <label><span>规划耗时</span><input v-model.number="planning" type="range" min="1" max="40" step="1" /><b>{{ planning }} ms</b></label>
      <label><span>控制耗时</span><input v-model.number="control" type="range" min="1" max="20" step="1" /><b>{{ control }} ms</b></label>
    </div>

    <div class="cb-chart">
      <div class="cb-row">
        <span>总预算</span>
        <div class="cb-track">
          <i class="budget" :style="{ width: pct(budget) + '%' }"></i>
        </div>
        <b>{{ budget.toFixed(0) }} ms</b>
      </div>
      <div class="cb-row">
        <span>任务耗时</span>
        <div class="cb-track">
          <i class="seg perception" :style="{ width: pct(perception) + '%' }"></i>
          <i class="seg planning" :style="{ width: pct(planning) + '%', left: pct(perception) + '%' }"></i>
          <i class="seg control" :style="{ width: pct(control) + '%', left: pct(perception + planning) + '%' }"></i>
        </div>
        <b :class="{ over }">{{ total }} ms</b>
      </div>
      <div class="cb-legend">
        <span><i class="perception"></i>感知 {{ perception }}ms</span>
        <span><i class="planning"></i>规划 {{ planning }}ms</span>
        <span><i class="control"></i>控制 {{ control }}ms</span>
        <span><i class="budget"></i>帧周期 {{ budget.toFixed(0) }}ms</span>
      </div>
    </div>

    <div class="cb-status" :class="{ over }">
      {{ over
        ? `⚠️ 超出预算 ${(total - budget).toFixed(1)} ms：要么降帧率、要么换更强算力 / 优化模型`
        : `✅ 剩余余量 ${(budget - total).toFixed(1)} ms` }}
    </div>
  </div>
</template>

<style scoped>
.cb-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}
.cb-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px 22px;
}
.cb-controls label {
  display: grid;
  grid-template-columns: 76px 1fr 52px;
  gap: 8px;
  align-items: center;
  font-size: 13px;
}
.cb-controls input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}
.cb-controls b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.cb-chart {
  margin-top: 16px;
  display: grid;
  gap: 10px;
}
.cb-row {
  display: grid;
  grid-template-columns: 64px 1fr 62px;
  gap: 10px;
  align-items: center;
  font-size: 13px;
}
.cb-row b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.cb-row b.over {
  color: #f87171;
}
.cb-track {
  position: relative;
  height: 16px;
  border-radius: 8px;
  background: rgba(148, 163, 184, 0.16);
  overflow: hidden;
}
.cb-track i {
  position: absolute;
  top: 0;
  height: 100%;
  transition: width 0.2s ease, left 0.2s ease;
}
.budget {
  background: repeating-linear-gradient(
    45deg,
    rgba(56, 189, 248, 0.55),
    rgba(56, 189, 248, 0.55) 6px,
    rgba(56, 189, 248, 0.3) 6px,
    rgba(56, 189, 248, 0.3) 12px
  );
}
.seg.perception { background: #38bdf8; }
.seg.planning { background: #a78bfa; }
.seg.control { background: #34d399; }
.cb-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  font-size: 12px;
  color: var(--vp-c-text-2);
}
.cb-legend span {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.cb-legend i {
  position: static;
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 2px;
}
.cb-legend i.perception { background: #38bdf8; }
.cb-legend i.planning { background: #a78bfa; }
.cb-legend i.control { background: #34d399; }
.cb-legend i.budget { background: rgba(56, 189, 248, 0.45); }
.cb-status {
  margin-top: 12px;
  padding: 8px 12px;
  border-radius: 8px;
  font-size: 13px;
  background: rgba(74, 222, 128, 0.12);
  color: #4ade80;
}
.cb-status.over {
  background: rgba(248, 113, 113, 0.12);
  color: #f87171;
}
@media (max-width: 640px) {
  .cb-demo { padding: 10px; }
  .cb-controls label { grid-template-columns: 68px 1fr 46px; font-size: 12px; }
}
</style>
