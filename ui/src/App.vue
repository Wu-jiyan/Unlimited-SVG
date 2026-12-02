<template>
  <n-config-provider :theme="darkTheme" locale="zh-CN" date-locale="zh-CN">
    <n-message-provider>
      <n-layout style="height: 100vh">
        <n-layout-header bordered style="padding: 14px 24px; display: flex; align-items: center; gap: 12px;">
          <span style="font-size: 20px; font-weight: 800; letter-spacing: 1px;">Unlimited SVG 转绘工作台</span>
          <n-tag type="info" size="small">baidu/Unlimited-SVG</n-tag>
          <n-tag size="small" :bordered="false">bf16 · 2048² · 1024 视觉token · 贪婪解码</n-tag>
          <n-tag size="small" :type="modelLoaded ? 'success' : 'warning'" :bordered="false">
            {{ modelLoaded ? '模型已就绪' : '模型加载中' }}
          </n-tag>
          <div style="flex: 1"></div>
          <n-tag size="small" :type="gpu.type" :bordered="false">
            GPU {{ gpu.util }}% · 显存 {{ gpu.memUsed }} / {{ gpu.memTotal }} MB
          </n-tag>
        </n-layout-header>

        <n-layout-content content-style="padding: 18px 24px; height: calc(100vh - 61px); overflow: auto;">
          <n-grid :cols="2" :x-gap="16">
            <!-- 左列 -->
            <n-gi>
              <n-card title="① 上传图片" size="small">
                <template #header-extra>
                  <n-text depth="3">png / jpg / webp,长边自动 pad 到 2048²</n-text>
                </template>
                <n-upload
                  :custom-request="customUpload"
                  accept="image/*"
                  :show-file-list="false"
                  :disabled="job.status === 'running'"
                  :max="1"
                >
                  <n-upload-dragger :disabled="job.status === 'running'">
                    <div style="padding: 20px 0;">
                      <div style="font-size: 15px;">拖拽图片到这里,或点击选择</div>
                      <n-text depth="3" style="font-size: 12px;">{{ job.status === 'running' ? '转换进行中,请先取消或等待完成' : '支持任意尺寸,自动居中到灰底 2048² 画布' }}</n-text>
                    </div>
                  </n-upload-dragger>
                </n-upload>
                <div v-if="inputUrl" style="margin-top: 12px; text-align: center;">
                  <img :src="inputUrl + '?t=' + inputStamp" style="max-width: 100%; max-height: 300px; border-radius: 8px; border: 1px solid #333;" />
                  <div><n-text depth="3" style="font-size: 12px;">输入预览(已 pad 到 2048²)</n-text></div>
                </div>
              </n-card>

              <n-card title="③ 结果预览" size="small" style="margin-top: 16px;">
                <template #header-extra>
                  <n-space v-if="job.status === 'done'" size="small">
                    <n-button size="tiny" type="primary" tag="a" :href="'/api/result'" target="_blank" download>下载 SVG</n-button>
                    <n-button size="tiny" tag="a" href="/api/result-text" target="_blank">看源码</n-button>
                  </n-space>
                </template>
                <n-empty v-if="!svgPreview" description="转绘完成后在这里预览" style="padding: 40px 0;" />
                <div v-else class="svg-preview" v-html="svgPreview"></div>
                <div v-if="svgMeta" style="margin-top: 10px;">
                  <n-descriptions :columns="4" size="small" label-placement="left" bordered>
                    <n-descriptions-item label="文件">{{ svgMeta.kb }} KB</n-descriptions-item>
                    <n-descriptions-item label="path">{{ svgMeta.path }}</n-descriptions-item>
                    <n-descriptions-item label="g 组">{{ svgMeta.g }}</n-descriptions-item>
                    <n-descriptions-item label="text">{{ svgMeta.text }}</n-descriptions-item>
                  </n-descriptions>
                </div>
                <n-collapse style="margin-top: 10px;">
                  <n-collapse-item title="SVG 源码" name="src">
                    <pre class="src-pre">{{ svgSource }}</pre>
                  </n-collapse-item>
                </n-collapse>
              </n-card>
            </n-gi>

            <!-- 右列 -->
            <n-gi>
              <n-card title="② 转绘全程" size="small">
                <n-steps :current="stepCurrent" :status="stepStatus" size="small">
                  <n-step title="上传" :description="stageDesc.upload" />
                  <n-step title="预处理" :description="stageDesc.preprocess" />
                  <n-step title="视觉编码" :description="stageDesc.encode" />
                  <n-step title="SVG 解码" :description="stageDesc.decode" />
                  <n-step title="后处理" :description="stageDesc.post" />
                  <n-step title="完成" />
                </n-steps>

                <n-alert v-if="job.error" type="error" style="margin-top: 14px;" :title="'出错了'">
                  {{ job.error }}
                </n-alert>
                <n-alert v-if="job.cancelled" type="warning" style="margin-top: 14px;">任务已被手动取消</n-alert>

                <div style="margin-top: 16px;">
                  <n-progress
                    type="line"
                    :height="18"
                    :percentage="decodePct"
                    :status="progressStatus"
                    :show-indicator="true"
                  >
                    {{ st.tokens }} / ~30000 tokens(实际总长未知,以 EOS 为准)
                  </n-progress>
                </div>

                <n-grid :cols="4" :x-gap="8" style="margin-top: 14px;">
                  <n-gi><n-statistic label="已生成 tokens" :value="st.tokens" /></n-gi>
                  <n-gi><n-statistic label="瞬时速度" :value="st.tpsNow"><template #suffix>tok/s</template></n-statistic></n-gi>
                  <n-gi><n-statistic label="平均速度" :value="st.tpsAvg"><template #suffix>tok/s</template></n-statistic></n-gi>
                  <n-gi><n-statistic label="解码耗时" :value="fmtSec(st.decodeSec)"><template #suffix>s</template></n-statistic></n-gi>
                </n-grid>

                <n-descriptions :columns="3" size="small" label-placement="left" bordered style="margin-top: 14px;">
                  <n-descriptions-item label="视觉编码">{{ st.encodeSec }}s(1024 token)</n-descriptions-item>
                  <n-descriptions-item label="模型加载">{{ st.modelLoadSec }}s</n-descriptions-item>
                  <n-descriptions-item label="预处理">{{ st.preprocessSec }}s</n-descriptions-item>
                  <n-descriptions-item label="总耗时">{{ fmtSec(st.totalSec) }}s</n-descriptions-item>
                  <n-descriptions-item label="&lt;/svg&gt; 闭合">
                    <n-tag size="small" :type="st.svgClosed ? 'success' : 'default'" :bordered="false">
                      {{ st.svgClosed ? '已闭合 ✓' : '未闭合' }}
                    </n-tag>
                  </n-descriptions-item>
                  <n-descriptions-item label="path 元素">{{ st.pathCount }}</n-descriptions-item>
                  <n-descriptions-item label="text 元素">{{ st.textCount }}</n-descriptions-item>
                </n-descriptions>

                <n-space style="margin-top: 14px;">
                  <n-button size="small" type="error" :disabled="job.status !== 'running'" @click="cancelJob">取消当前任务</n-button>
                  <n-button size="small" :disabled="job.status === 'running'" @click="loadResult">刷新结果</n-button>
                </n-space>

                <n-divider style="margin: 14px 0 8px;" />
                <n-text depth="3" style="font-size: 12px;">实时输出流(末尾 1200 字符)</n-text>
                <pre class="stream-pre">{{ streamTail }}</pre>
              </n-card>

              <n-card title="系统状态" size="small" style="margin-top: 16px;">
                <n-descriptions :columns="2" size="small" label-placement="left" bordered>
                  <n-descriptions-item label="GPU 利用率">{{ gpu.util }}%</n-descriptions-item>
                  <n-descriptions-item label="显存占用">{{ gpu.memUsed }} / {{ gpu.memTotal }} MB</n-descriptions-item>
                  <n-descriptions-item label="后端">Python stdlib HTTP + SSE(端口 8765)</n-descriptions-item>
                  <n-descriptions-item label="推理线程">{{ job.status }}</n-descriptions-item>
                </n-descriptions>
              </n-card>
            </n-gi>
          </n-grid>
        </n-layout-content>
      </n-layout>
    </n-message-provider>
  </n-config-provider>
</template>

<script setup>
import { ref, reactive, computed, onMounted, onUnmounted } from 'vue'
import { darkTheme } from 'naive-ui'

const job = reactive({ status: 'idle', error: '', cancelled: false, running: false })
const st = reactive({
  tokens: 0, tpsNow: 0, tpsAvg: 0, decodeSec: 0, encodeSec: 0, preprocessSec: 0,
  modelLoadSec: 0, totalSec: 0, svgClosed: false, pathCount: 0, textCount: 0, stage: ''
})
const gpu = reactive({ util: 0, memUsed: 0, memTotal: 24564, type: 'default' })
const stageDesc = computed(() => ({
  upload: '',
  preprocess: st.preprocessSec ? st.preprocessSec + 's' : '',
  encode: st.encodeSec ? st.encodeSec + 's' : '',
  decode: st.tokens ? st.tokens + ' tok · ' + st.tpsAvg + ' tok/s' : '',
  post: st.svgClosed ? 'SVG 已闭合' : ''
}))
const inputUrl = ref('')
const inputStamp = ref(Date.now())
const svgPreview = ref('')
const svgSource = ref('')
const svgMeta = ref(null)
const streamTail = ref('')
const modelLoaded = ref(false)
let es = null

const stepCurrent = computed(() => {
  switch (job.status) {
    case 'idle': return 1
    case 'running': return st.stage === 'decode' ? 4 : st.stage === 'encode' ? 3 : st.stage === 'preprocess' ? 2 : st.stage === 'model' ? 2 : 2
    case 'post': return 5
    case 'done': return 6
    default: return 1
  }
})
const stepStatus = computed(() => job.status === 'error' ? 'error' : job.status === 'done' ? 'finish' : 'process')
const decodePct = computed(() => Math.min(99.5, Math.round(st.tokens / 30000 * 1000) / 10))
const progressStatus = computed(() => job.status === 'done' ? 'success' : job.error ? 'error' : 'default')

function fmtSec(s) { return Math.round((s || 0) * 10) / 10 }

function applySnapshot(d) {
  Object.assign(job, { status: d.status, error: d.error || '', cancelled: !!d.cancelled, running: d.status === 'running' || d.status === 'post' })
  Object.assign(st, {
    tokens: d.tokens, tpsNow: d.tps_now, tpsAvg: d.tps_avg, decodeSec: d.decode_sec,
    encodeSec: d.encode_sec, preprocessSec: d.preprocess_sec, modelLoadSec: d.model_load_sec,
    totalSec: d.total_sec, svgClosed: d.svg_closed, pathCount: d.path_count,
    textCount: d.text_count, stage: d.stage
  })
  modelLoaded.value = !!d.model_loaded
  gpu.util = d.gpu_util; gpu.memUsed = d.vram_used; gpu.memTotal = d.vram_total
  gpu.type = d.gpu_util > 85 ? 'success' : d.gpu_util > 5 ? 'info' : 'default'
  if (d.input_ready) { inputUrl.value = '/api/input'; inputStamp.value = d.input_stamp }
  streamTail.value = d.tail || ''
  if (d.svg_closed && !svgPreview.value) loadResult()
  if (d.status === 'done') loadResult()
}

function loadResult() {
  fetch('/api/result-meta').then(r => r.json()).then(m => {
    if (!m.ready) return
    svgMeta.value = { kb: m.kb, path: m.path_count, g: m.g_count, text: m.text_count }
    svgSource.value = m.svg
    const img = m.svg.replace('<svg', '<svg style="max-width:100%;max-height:340px;display:block;margin:0 auto;background:#fff;border-radius:8px;border:1px solid #333;"')
    svgPreview.value = img
  }).catch(() => {})
}

function cancelJob() {
  fetch('/api/cancel', { method: 'POST' })
}

function customUpload({ file }) {
  const fd = new FormData()
  fd.append('file', file.file, file.name)
  svgPreview.value = ''; svgSource.value = ''; svgMeta.value = null
  fetch('/api/upload', { method: 'POST', body: fd })
    .then(r => r.json()).then(d => { if (!d.ok) console.error(d.error) })
    .catch(e => console.error(e))
}

onMounted(() => {
  es = new EventSource('/api/events')
  es.onmessage = e => { try { applySnapshot(JSON.parse(e.data)) } catch {} }
  loadResult()
})
onUnmounted(() => { if (es) es.close() })
</script>

<style>
body { margin: 0; background: #101014; }
.svg-preview { text-align: center; }
.stream-pre {
  background: #18181c; border: 1px solid #333; border-radius: 6px;
  padding: 10px; font-size: 11px; line-height: 1.5; max-height: 180px;
  overflow: auto; white-space: pre-wrap; word-break: break-all; color: #9ca3af;
}
.src-pre {
  background: #18181c; border-radius: 6px; padding: 10px;
  font-size: 11px; max-height: 300px; overflow: auto;
  white-space: pre-wrap; word-break: break-all; color: #9ca3af;
}
</style>
