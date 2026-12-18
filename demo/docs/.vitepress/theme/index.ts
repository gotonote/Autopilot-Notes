import DefaultTheme from 'vitepress/theme'
import CameraProjection from './components/CameraProjection.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('CameraProjection', CameraProjection)
  }
}
