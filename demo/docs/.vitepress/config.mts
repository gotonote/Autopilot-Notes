import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'Autopilot Notes',
  description: '自动驾驶笔记 · 交互式 Demo',
  base: '/Autopilot-Notes/',
  cleanUrls: true,
  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      { text: '相机模型', link: '/ch01/camera' }
    ],
    sidebar: [
      {
        text: 'ch01 基础',
        items: [{ text: '1.2 相机模型与投影', link: '/ch01/camera' }]
      }
    ],
    socialLinks: [
      { icon: 'github', link: 'https://github.com/gotonote/Autopilot-Notes' }
    ],
    footer: {
      message: '交互式内容 Demo',
      copyright: 'MIT License'
    }
  }
})
