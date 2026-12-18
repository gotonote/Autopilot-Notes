<script setup lang="ts">
import { ref, reactive, computed } from 'vue'

const SIZE = 7
const START: [number, number] = [0, 0]
const GOAL: [number, number] = [6, 6]
const obstacles = new Set(['1,3', '2,3', '3,3', '4,3', '5,1', '3,5', '4,5'])
const arrows = ['→', '↓', '←', '↑']
const actions = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1]
]

const alpha = ref(0.5)
const epsilon = ref(0.2)
const episodes = ref(0)
const avgSteps = ref(0)
const successRate = ref(0)
const playing = ref(false)
const agent = reactive({ x: START[0], y: START[1], steps: 0, reached: false })
const policy = reactive<string[]>(Array(SIZE * SIZE).fill(''))
const cells = computed(() => {
  const out: { x: number; y: number; type: string; arrow: string }[] = []
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const key = `${x},${y}`
      let type = 'empty'
      if (x === GOAL[0] && y === GOAL[1]) type = 'goal'
      else if (obstacles.has(key)) type = 'obstacle'
      else if (x === START[0] && y === START[1]) type = 'start'
      out.push({ x, y, type, arrow: policy[y * SIZE + x] })
    }
  }
  return out
})

let Q = makeQ()

function makeQ() {
  return Array.from({ length: SIZE * SIZE }, () => [0, 0, 0, 0])
}

function resetTraining() {
  Q = makeQ()
  episodes.value = 0
  avgSteps.value = 0
  successRate.value = 0
  policy.fill('')
  resetAgent()
}

function resetAgent() {
  agent.x = START[0]
  agent.y = START[1]
  agent.steps = 0
  agent.reached = false
  playing.value = false
}

function train(rounds = 600) {
  let success = 0
  let totalSteps = 0
  for (let e = 0; e < rounds; e++) {
    let x = START[0]
    let y = START[1]
    let steps = 0
    for (let t = 0; t < 80; t++) {
      const key = y * SIZE + x
      let a: number
      if (Math.random() < epsilon.value) a = Math.floor(Math.random() * 4)
      else a = argmax(Q[key])
      const [dx, dy] = actions[a]
      let nx = x + dx
      let ny = y + dy
      if (nx < 0 || nx >= SIZE || ny < 0 || ny >= SIZE) {
        nx = x
        ny = y
      }
      let reward = -0.04
      if (obstacles.has(`${nx},${ny}`)) {
        reward = -1
      } else if (nx === GOAL[0] && ny === GOAL[1]) {
        reward = 10
      }
      const nkey = ny * SIZE + nx
      const maxNext = Math.max(...Q[nkey])
      Q[key][a] += alpha.value * (reward + 0.95 * maxNext - Q[key][a])
      x = nx
      y = ny
      steps++
      if (reward === 10) break
    }
    if (x === GOAL[0] && y === GOAL[1]) {
      success++
      totalSteps += steps
    }
  }
  episodes.value += rounds
  successRate.value = Math.round((success / rounds) * 100)
  avgSteps.value = success ? Math.round(totalSteps / success) : 0
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (x === GOAL[0] && y === GOAL[1]) continue
      const key = y * SIZE + x
      policy[key] = arrows[argmax(Q[key])]
    }
  }
}

function argmax(arr: number[]) {
  let best = 0
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i
  return best
}

function demoStep() {
  if (agent.reached) return
  const key = agent.y * SIZE + agent.x
  const a = argmax(Q[key])
  const [dx, dy] = actions[a]
  const nx = agent.x + dx
  const ny = agent.y + dy
  if (nx < 0 || nx >= SIZE || ny < 0 || ny >= SIZE || obstacles.has(`${nx},${ny}`)) {
    agent.steps = 999
    return
  }
  agent.x = nx
  agent.y = ny
  agent.steps++
  if (nx === GOAL[0] && ny === GOAL[1]) {
    agent.reached = true
    playing.value = false
  }
}

function play() {
  resetAgent()
  if (!policy.some(Boolean)) train(600)
  playing.value = true
  const timer = setInterval(() => {
    if (!playing.value) {
      clearInterval(timer)
      return
    }
    demoStep()
    if (agent.reached || agent.steps >= 60) {
      playing.value = false
      clearInterval(timer)
    }
  }, 130)
}
</script>

<template>
  <div class="rl-demo">
    <div class="rl-grid-wrap">
      <div class="rl-grid" :style="{ gridTemplateColumns: `repeat(${SIZE}, 1fr)` }">
        <div
          v-for="c in cells"
          :key="`${c.x},${c.y}`"
          class="rl-cell"
          :class="[c.type, { agent: agent.x === c.x && agent.y === c.y }]"
        >
          <span v-if="agent.x === c.x && agent.y === c.y">🤖</span>
          <span v-else-if="c.type === 'goal'">🏁</span>
          <span v-else-if="c.arrow">{{ c.arrow }}</span>
        </div>
      </div>
    </div>

    <div class="rl-panel">
      <div class="rl-stats">
        <div><span>训练轮数</span><b>{{ episodes }}</b></div>
        <div><span>成功率</span><b>{{ successRate }}%</b></div>
        <div><span>平均步数</span><b>{{ avgSteps }}</b></div>
        <div><span>当前步数</span><b>{{ agent.steps >= 999 ? '撞墙' : agent.steps }}</b></div>
      </div>

      <div class="rl-controls">
        <label><span>学习率 α</span><input v-model.number="alpha" type="range" min="0.05" max="0.9" step="0.05" /><b>{{ alpha.toFixed(2) }}</b></label>
        <label><span>探索率 ε</span><input v-model.number="epsilon" type="range" min="0" max="0.6" step="0.02" /><b>{{ epsilon.toFixed(2) }}</b></label>
      </div>

      <div class="rl-actions">
        <button type="button" class="primary" @click="train(800)">▶ 训练 800 轮</button>
        <button type="button" @click="play">🤖 按策略演示</button>
        <button type="button" @click="resetAgent">↺ 重置位置</button>
        <button type="button" @click="resetTraining">清空 Q 表</button>
      </div>
      <p class="rl-note">格子里的小箭头是学到的贪心策略；训练后点击“按策略演示”，看机器人按 Q 表走到终点。</p>
    </div>
  </div>
</template>

<style scoped>
.rl-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
  display: grid;
  grid-template-columns: minmax(220px, 320px) 1fr;
  gap: 18px;
  align-items: start;
}
.rl-grid-wrap {
  background: #0b1220;
  border-radius: 12px;
  padding: 10px;
}
.rl-grid {
  display: grid;
  gap: 4px;
}
.rl-cell {
  aspect-ratio: 1;
  border-radius: 6px;
  background: rgba(148, 163, 184, 0.12);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 14px;
  color: rgba(226, 232, 240, 0.75);
  user-select: none;
}
.rl-cell.obstacle {
  background: rgba(248, 113, 113, 0.28);
}
.rl-cell.goal {
  background: rgba(74, 222, 128, 0.25);
}
.rl-cell.start {
  box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.5);
}
.rl-cell.agent {
  background: rgba(56, 189, 248, 0.45);
  box-shadow: 0 0 0 2px #38bdf8;
}
.rl-stats {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 18px;
  font-size: 13px;
}
.rl-stats div {
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.rl-stats span {
  color: var(--vp-c-text-2);
  font-size: 11px;
}
.rl-stats b {
  font-variant-numeric: tabular-nums;
  color: var(--vp-c-brand-1);
}
.rl-controls {
  margin-top: 12px;
  display: grid;
  gap: 8px;
}
.rl-controls label {
  display: grid;
  grid-template-columns: 76px 1fr 44px;
  gap: 8px;
  align-items: center;
  font-size: 13px;
}
.rl-controls input {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  height: 24px;
}
.rl-controls b {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.rl-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 12px;
}
.rl-actions button {
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  padding: 6px 12px;
  font-size: 13px;
  background: var(--vp-c-bg);
  cursor: pointer;
}
.rl-actions button.primary {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}
.rl-actions button:hover {
  border-color: var(--vp-c-brand-1);
}
.rl-note {
  margin: 10px 0 0;
  font-size: 12px;
  color: var(--vp-c-text-2);
  line-height: 1.6;
}
@media (max-width: 700px) {
  .rl-demo {
    grid-template-columns: 1fr;
    padding: 10px;
  }
  .rl-grid-wrap {
    max-width: 320px;
    margin: 0 auto;
    width: 100%;
  }
}
</style>
