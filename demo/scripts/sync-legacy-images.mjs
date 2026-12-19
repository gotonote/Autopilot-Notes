import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(__dirname, '../..')
const destRoot = path.join(repoRoot, 'demo/docs/public/legacy')

function findImgsDirs(root) {
  const dirs = []
  if (!fs.existsSync(root)) return dirs
  for (const ent of fs.readdirSync(root, { withFileTypes: true })) {
    if (!ent.isDirectory()) continue
    const full = path.join(root, ent.name)
    if (ent.name === 'imgs') dirs.push(full)
    else if (!ent.name.startsWith('.')) dirs.push(...findImgsDirs(full))
  }
  return dirs
}

const imgsDirs = []
for (const top of ['ch01_基础', 'ch02_硬件', 'ch03_定位']) {
  imgsDirs.push(...findImgsDirs(path.join(repoRoot, top)))
}
if (fs.existsSync(path.join(repoRoot, 'imgs'))) {
  imgsDirs.push(path.join(repoRoot, 'imgs'))
}

fs.rmSync(destRoot, { recursive: true, force: true })
for (const src of imgsDirs) {
  const rel = path.relative(repoRoot, src)
  const dest = path.join(destRoot, rel)
  fs.mkdirSync(path.dirname(dest), { recursive: true })
  fs.cpSync(src, dest, { recursive: true })
}
console.log(`synced ${imgsDirs.length} image directories -> ${path.relative(repoRoot, destRoot)}`)
