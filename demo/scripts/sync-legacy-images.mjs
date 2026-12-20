import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(__dirname, '../..')
const destRoot = path.join(repoRoot, 'demo/docs/public/legacy')

const sources = ['imgs', '基础/imgs', 'AI与视觉基础/imgs', '硬件/imgs', '定位/imgs', '世界模型/imgs']

fs.rmSync(destRoot, { recursive: true, force: true })
let count = 0
for (const rel of sources) {
  const src = path.join(repoRoot, rel)
  if (!fs.existsSync(src)) continue
  const dest = path.join(destRoot, rel)
  fs.mkdirSync(path.dirname(dest), { recursive: true })
  fs.cpSync(src, dest, { recursive: true })
  count++
}
console.log(`synced ${count} image directories -> ${path.relative(repoRoot, destRoot)}`)
