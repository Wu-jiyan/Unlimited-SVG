<template>
  <n-config-provider :theme="darkTheme" locale="zh-CN" date-locale="zh-CN">
    <n-message-provider>
      <n-layout style="height: 100vh">
        <n-layout-header bordered style="padding: 14px 24px; display: flex; align-items: center; gap: 12px;">
          <span style="font-size: 20px; font-weight: 800; letter-spacing: 1px;">Unlimited SVG 转绘工作台</span>
          <n-tag type="info" size="small">baidu/Unlimited-SVG</n-tag>
          <n-tag size="small" :bordered="false">bf16 · 2048² · 1024 视觉token · 贪婪解码</n-tag>
          <n-tag size="small" :type="modelLoaded ? 'success' : 'warning'" :bordered="false">
            <n-spin v-if="!modelLoaded && job.running" :size="12" style="vertical-align: middle; margin-right: 4px;" />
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
                <!-- 未上传:拖拽框 -->
                <n-upload
                  v-if="!inputShown"
                  :custom-request="customUpload"
                  accept="image/*"
                  :show-file-list="false"
                  :disabled="job.status === 'running'"
                >
                  <n-upload-dragger :disabled="job.status === 'running'">
                    <div style="padding: 20px 0;">
                      <div style="font-size: 15px;">拖拽图片到这里,或点击选择</div>
                      <n-text depth="3" style="font-size: 12px;">
                        {{ job.status === 'running' ? '转换进行中,请先取消或等待完成' : '支持任意尺寸,自动居中到灰底 2048² 画布' }}
                      </n-text>
                    </div>
                  </n-upload-dragger>
                </n-upload>
                <div style="margin-top: 8px; display: flex; align-items: center; gap: 8px;">
                  <n-text depth="3" style="font-size: 12px; flex-shrink: 0;">模式</n-text>
                  <n-radio-group v-model:value="tileMode" size="small">
                    <n-radio-button value="whole">整图(引擎)</n-radio-button>
                    <n-radio-button value="tiles">分片(2×2)</n-radio-button>
                    <n-radio-button value="official">质量优先(官方路径)</n-radio-button>
                  </n-radio-group>
                </div>
                <div style="margin-top: 8px; display: flex; align-items: center; gap: 8px;">
                  <n-text depth="3" style="font-size: 12px; flex-shrink: 0;">采样温度</n-text>
                  <n-select v-model:value="tempSel" size="tiny" :options="tempOpts" style="width: 200px;" />
                </div>
                <n-text depth="3" style="font-size: 11px; display: block; margin-top: 4px;">
                  出现乱线/重复笔触时,换 0.6 或 0.8 再试(官方建议照片类用温度)
                </n-text>
                <!-- 已上传:图片取代上传框 -->
                <div v-else class="input-box">
                  <img :src="paddedUrl || inputOriginal" class="input-img" />
                  <div class="input-meta">
                    <n-tag size="tiny" :type="paddedUrl ? 'success' : 'default'" :bordered="false">
                      {{ paddedUrl ? '已 pad 到 2048²' : '原图 · 预处理中…' }}
                    </n-tag>
                    <n-button size="tiny" tertiary :disabled="job.status === 'running'" @click="clearInput">
                      ✕ 重新上传
                    </n-button>
                  </div>
                </div>
              </n-card>

              <n-card title="③ 结果预览" size="small" style="margin-top: 16px;">
                <template #header-extra>
                  <n-space v-if="job.status === 'done'" size="small">
                    <n-button size="tiny" type="primary" tag="a" :href="'/api/result'" target="_blank" download>下载 SVG</n-button>
                    <n-button size="tiny" tag="a" href="/api/result-text" target="_blank">看源码</n-button>
                  </n-space>
                  <n-tag v-else-if="job.running" size="tiny" type="info" :bordered="false">
                    {{ st.svgClosed ? '已闭合' : '作画中 · ' + st.tokens + ' tok' }}
                  </n-tag>
                </template>
                <div v-if="svgPreview" class="svg-preview" v-html="svgPreview"></div>
                <div v-else-if="job.running" style="text-align: center; padding: 56px 0;">
                  <n-spin size="large" />
                  <div style="margin-top: 12px;">{{ loadPhaseText }}</div>
                </div>
                <n-empty v-else description="转绘完成后在这里预览" style="padding: 40px 0;" />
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

                <n-alert v-if="job.error" type="error" style="margin-top: 14px;" title="出错了">{{ job.error }}</n-alert>
                <n-alert v-else-if="job.note" type="info" style="margin-top: 14px;">{{ job.note }}</n-alert>
                <n-alert v-else-if="st.parseWarning" type="warning" style="margin-top: 14px;">
                  模型输出轻微不合法({{ st.parseWarning }}),浏览器仍可正常渲染
                </n-alert>
                <n-alert v-else-if="job.cancelled" type="warning" style="margin-top: 14px;">任务已被手动取消</n-alert>
                <n-alert v-else-if="st.truncated" type="warning" style="margin-top: 14px;">
                  图片细节过多,SVG 达到 token 上限已自动截断闭合(结果可能缺尾部元素)
                </n-alert>

                <div style="margin-top: 16px;">
                  <n-progress type="line" :height="18" :percentage="decodePct" :status="progressStatus" :show-indicator="true">
                    {{ st.tokens }} tok(以 EOS 为准)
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

const job = reactive({ status: 'idle', error: '', cancelled: false, running: false, note: '' })
const st = reactive({
  tokens: 0, tpsNow: 0, tpsAvg: 0, decodeSec: 0, encodeSec: 0, preprocessSec: 0,
  modelLoadSec: 0, totalSec: 0, svgClosed: false, pathCount: 0, textCount: 0, stage: '',
  parseWarning: '', truncated: false
})
const gpu = reactive({ util: 0, memUsed: 0, memTotal: 24564, type: 'default' })
const inputOriginal = ref('')
const paddedUrl = ref('')
const svgPreview = ref('')
const svgSource = ref('')
const svgMeta = ref(null)
const streamTail = ref('')
const modelLoaded = ref(false)
const clearedByUser = ref(false)   // 用户点了"重新上传"后, 抑制 SSE 快照把旧图回填
const tempSel = ref(0)
const tileMode = ref('whole')
const tempOpts = [
  { label: '贪婪(精确,默认)', value: 0 },
  { label: '0.6(照片推荐)', value: 0.6 },
  { label: '0.8(照片,更自由)', value: 0.8 }
]
let es = null
let partialTimer = null

const inputShown = computed(() => !!(inputOriginal.value || paddedUrl.value))
const decodePct = computed(() => Math.min(99.5, Math.round(st.tokens / 16384 * 1000) / 10))
const progressStatus = computed(() => job.status === 'done' ? 'success' : job.error ? 'error' : 'default')
const loadPhaseText = computed(() => {
  if (!modelLoaded.value) return '模型加载中(首次约 15 秒)…'
  if (st.stage === 'preprocess') return '预处理图片…'
  if (st.stage === 'encode') return '视觉编码中…'
  if (st.stage === 'decode') return 'SVG 解码中…'
  return '准备中…'
})
const stageDesc = computed(() => ({
  upload: '',
  preprocess: st.preprocessSec ? st.preprocessSec + 's' : '',
  encode: st.encodeSec ? st.encodeSec + 's' : '',
  decode: st.tokens ? st.tokens + ' tok · ' + st.tpsAvg + ' tok/s' : '',
  post: st.svgClosed ? 'SVG 已闭合' : ''
}))
const stepCurrent = computed(() => {
  switch (job.status) {
    case 'idle': return 1
    case 'running': return st.stage === 'decode' ? 4 : st.stage === 'encode' ? 3 : 2
    case 'post': return 5
    case 'done': return 6
    default: return 1
  }
})
const stepStatus = computed(() => job.status === 'error' ? 'error' : job.status === 'done' ? 'finish' : 'process')

function fmtSec(s) { return Math.round((s || 0) * 10) / 10 }

// 客户端补全未闭合 SVG, 便于实时渲染
function closedSvg(raw) {
  if (!raw) return ''
  const s = raw.indexOf('<svg')
  if (s < 0) return ''
  let t = raw.slice(s)
  const e = t.indexOf('</svg>')
  if (e >= 0) return t.slice(0, e + 6)
  const cut = t.lastIndexOf('>')
  if (cut < 0) return ''
  return t.slice(0, cut + 1) + '</svg>'
}

function renderPreview(raw) {
  const svg = closedSvg(raw)
  if (!svg) return
  svgPreview.value = svg.replace(
    '<svg',
    '<svg style="max-width:100%;max-height:340px;display:block;margin:0 auto;background:#fff;border-radius:8px;border:1px solid #333;"'
  )
}

function applySnapshot(d) {
  Object.assign(job, { status: d.status, error: d.error || '', cancelled: !!d.cancelled, note: d.note || '',
    running: d.status === 'running' || d.status === 'post' })
  Object.assign(st, {
    tokens: d.tokens, tpsNow: d.tps_now, tpsAvg: d.tps_avg, decodeSec: d.decode_sec,
    encodeSec: d.encode_sec, preprocessSec: d.preprocess_sec, modelLoadSec: d.model_load_sec,
    totalSec: d.total_sec, svgClosed: d.svg_closed, pathCount: d.path_count,
    textCount: d.text_count, stage: d.stage, parseWarning: d.parse_warning || '',
    truncated: !!d.truncated
  })
  modelLoaded.value = !!d.model_loaded
  gpu.util = d.gpu_util; gpu.memUsed = d.vram_used; gpu.memTotal = d.vram_total
  gpu.type = d.gpu_util > 85 ? 'success' : d.gpu_util > 5 ? 'info' : 'default'
  if (d.input_ready && !clearedByUser.value) paddedUrl.value = '/api/input?t=' + d.input_stamp
  streamTail.value = d.tail || ''
  if (d.status === 'done' && !clearedByUser.value) { stopPartial(); loadResult() }
  if (d.status === 'running' && !partialTimer && !clearedByUser.value) startPartial()
  if (d.status !== 'running' && d.status !== 'post') stopPartial()
}

function startPartial() {
  if (partialTimer) return
  partialTimer = setInterval(() => {
    fetch('/api/partial').then(r => r.json()).then(p => {
      if (p && p.text) renderPreview(p.text)
    }).catch(() => {})
  }, 500)
}
function stopPartial() { if (partialTimer) { clearInterval(partialTimer); partialTimer = null } }

function loadResult() {
  fetch('/api/result-meta').then(r => r.json()).then(m => {
    if (!m.ready) return
    svgMeta.value = { kb: m.kb, path: m.path, g: m.g, text: m.text }
    svgSource.value = m.svg
    renderPreview(m.svg)
  }).catch(() => {})
}

function cancelJob() { fetch('/api/cancel', { method: 'POST' }) }

function customUpload({ file }) {
  const fd = new FormData()
  fd.append('file', file.file, file.name)
  fd.append('temp', String(tempSel.value))
  fd.append('mode', tileMode.value)
  if (inputOriginal.value) URL.revokeObjectURL(inputOriginal.value)
  clearedByUser.value = false
  inputOriginal.value = URL.createObjectURL(file.file)   // 上传即显原图
  paddedUrl.value = ''
  svgPreview.value = ''; svgSource.value = ''; svgMeta.value = null
  fetch('/api/upload', { method: 'POST', body: fd })
    .then(r => r.json()).then(d => { if (!d.ok) console.error(d.error) })
    .catch(e => console.error(e))
}

function clearInput() {
  clearedByUser.value = true
  if (inputOriginal.value) URL.revokeObjectURL(inputOriginal.value)
  inputOriginal.value = ''; paddedUrl.value = ''
  svgPreview.value = ''; svgSource.value = ''; svgMeta.value = null
}

onMounted(() => {
  es = new EventSource('/api/events')
  es.onmessage = e => { try { applySnapshot(JSON.parse(e.data)) } catch {} }
  loadResult()
})
onUnmounted(() => {
  if (es) es.close()
  stopPartial()
  if (inputOriginal.value) URL.revokeObjectURL(inputOriginal.value)
})
</script>

<style>
body { margin: 0; background: #101014; }
.svg-preview { text-align: center; }
.input-box { position: relative; }
.input-img { width: 100%; max-height: 300px; object-fit: contain; border-radius: 8px; border: 1px solid #333; background: #0b0b0e; }
.input-meta { display: flex; align-items: center; justify-content: space-between; margin-top: 8px; }
.stream-pre {
  background: #18181c; border: 1px solid #333; border-radius: 6px;
  padding: 10px; font-size: 11px; line-height: 1.5; max-height: 180px;
  overflow: auto; white-space: pre-wrap; word-break: break-all; color: #9ca3af; margin: 0;
}
.src-pre {
  background: #18181c; border-radius: 6px; padding: 10px;
  font-size: 11px; max-height: 300px; overflow: auto;
  white-space: pre-wrap; word-break: break-all; color: #9ca3af; margin: 0;
}
</style>