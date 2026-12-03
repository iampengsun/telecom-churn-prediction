const $ = id => document.getElementById(id);
const navLinks = [...document.querySelectorAll('nav a')];
const pagePaths = navLinks.map(link => link.pathname);

function renderPage() {
  const path = location.pathname;
  for (const panel of document.querySelectorAll('[data-page]')) {
    panel.hidden = !panel.dataset.page.split(' ').includes(path);
  }
  for (const link of navLinks) {
    if (link.pathname === path) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  window.scrollTo(0, 0);
}

const legacyPath = '/' + location.hash.slice(1);
if (location.pathname === '/' && pagePaths.includes(legacyPath) && location.hash) {
  history.replaceState(null, '', legacyPath);
}
document.addEventListener('click', event => {
  const link = event.target.closest('a');
  if (!link || link.origin !== location.origin || !pagePaths.includes(link.pathname) || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  if (location.pathname !== link.pathname) history.pushState(null, '', link.pathname);
  renderPage();
});
window.addEventListener('popstate', renderPage);
renderPage();

const labels = {
  usage_trend: '流量变化趋势', complaints_30d: '近 30 天投诉次数',
  active_days_30d: '近 30 天活跃天数', usage_mb_30d: '近 30 天流量',
  usage_mb_90d: '近 90 天流量', tenure_days: '在网时长', monthly_fee: '套餐月费',
  contract_days_remaining: '合约剩余天数', call_minutes_30d: '近 30 天通话时长',
  complaints_90d: '近 90 天投诉次数', overdue_invoices: '逾期账单数',
  bill_amount_90d: '近 90 天账单金额', plan_type: '套餐类型', region: '区域'
};
const riskLabels = {high: '高风险', medium: '中风险', low: '低风险'};
let rows = [];
let drift = null;
let workflowTimer;
let observedJob;
let connectionAttempt = 0;

async function api(path, body) {
  const headers = new Headers();
  const key = $('api-key').value;
  if (key) headers.set('X-API-Key', key);
  const options = {headers};
  if (body !== undefined) {
    headers.set('Content-Type', 'application/json');
    options.method = 'POST';
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  if (response.ok && response.headers.get('Content-Type')?.includes('application/zip')) return response.blob();
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    if (response.status === 401) throw new Error(key ? '密钥无效' : '未连接');
    if (response.status === 503 && detail === 'Model unavailable') throw new Error('暂无可用模型。可在本地构建特征并训练模型。');
    throw new Error(Array.isArray(detail)
      ? detail.map(item => `${item.loc.join(' › ')}：${item.msg}`).join('；')
      : detail ?? `请求失败（${response.status}）`);
  }
  return data;
}

function element(tag, text, className = '') {
  const item = document.createElement(tag);
  item.textContent = text;
  item.className = className;
  return item;
}

function renderModel(meta) {
  const m = meta.test_metrics;
  $('version').textContent = meta.model_version;
  const names = {xgboost: 'XGBoost', catboost: 'CatBoost', logistic: '逻辑回归', lightgbm: 'LightGBM', random_forest: '随机森林', hist_gradient_boosting: '直方图梯度提升'};
  $('algorithm').textContent = names[meta.selected_algorithm] ?? meta.selected_algorithm;
  const comparisons = Object.entries(meta.validation_comparison ?? {})
    .sort((a, b) => b[1].average_precision - a[1].average_precision);
  $('comparison-rows').replaceChildren(...comparisons.map(([name, metrics]) => {
    const row = document.createElement('tr');
    for (const value of [names[name] ?? name, metrics.average_precision, metrics.roc_auc, metrics.lift_at_k,
      name === meta.selected_algorithm ? '已启用' : '—']) {
      row.append(element('td', typeof value === 'number' ? value.toFixed(4) : value ?? '—'));
    }
    return row;
  }));
  $('comparison-version').textContent = meta.model_version;
  $('comparison').hidden = comparisons.length === 0;
  $('auc').textContent = m.roc_auc?.toFixed(3) ?? '—';
  $('ap').textContent = m.average_precision?.toFixed(3) ?? '—';
  $('lift').textContent = m.lift_at_k == null ? '—' : `${m.lift_at_k.toFixed(2)}×`;
  $('capacity').textContent = `风险排名前 ${(m.top_fraction * 100).toFixed(0)}%`;
  const top = meta.permutation_importance.slice(0, 7);
  const max = Math.max(...top.map(item => item.mean), 0.00001);
  $('importance').replaceChildren(...top.map(item => {
    const row = element('div', '', 'bar-row');
    const label = element('div', '', 'bar-label');
    label.append(element('span', labels[item.feature] ?? item.feature), element('span', item.mean.toFixed(4)));
    const track = element('div', '', 'bar-track');
    const fill = element('div', '', 'bar-fill');
    fill.style.width = `${Math.max(0, item.mean) / max * 100}%`;
    track.append(fill);
    row.append(label, track);
    return row;
  }));
}

async function connectModel() {
  const attempt = ++connectionAttempt;
  try {
    const meta = await api('/api/v1/model');
    if (attempt !== connectionAttempt) return;
    renderModel(meta);
    $('status').textContent = '模型已就绪';
    $('status').dataset.state = 'succeeded';
  } catch (error) {
    if (attempt !== connectionAttempt) return;
    $('status').textContent = error.message;
    $('status').dataset.state = 'failed';
    for (const id of ['version', 'algorithm', 'auc', 'ap', 'lift', 'capacity']) $(id).textContent = '—';
    $('comparison').hidden = true;
    $('importance').replaceChildren(element('p', error.message, 'empty'));
  }
}

function renderWorkflow(state) {
  const {job, can_build, can_train, feature_source} = state;
  const running = job?.status === 'running';
  $('features-form').querySelector('button[type=submit]').disabled = !can_build || running;
  $('train-form').querySelector('button[type=submit]').disabled = !can_train || !feature_source || running;
  $('workflow-hint').textContent = [
      can_build ? '按月初生成客户快照和 30 天流失标签。' : '原始数据目录不可用。',
      !can_train ? '当前模型路径指向固定版本。'
        : {web: '训练将使用网页生成的特征。', cli: '训练将使用已有的 features.csv。'}[feature_source]
          ?? '训练前请先构建特征。'
    ].join(' ');
  const badge = $('job-badge');
  badge.textContent = {running: '运行中', succeeded: '已完成', failed: '失败'}[job?.status] ?? '空闲';
  badge.dataset.state = job?.status ?? '';
  const action = job?.action === 'train' ? '模型训练' : '特征构建';
  let message = '';
  if (running) message = `${action}正在后台运行，刷新页面后可继续查看进度。`;
  if (job?.status === 'failed') message = `${action}失败。 ${job.error}`;
  if (job?.status === 'succeeded') {
    message = job.action === 'train'
      ? `模型 ${job.result.model_version} 已启用。`
      : `已生成 ${job.result.rows.toLocaleString('zh-CN')} 条训练快照。`;
    if (job.action === 'train' && observedJob !== job.id) void connectModel();
    observedJob = job.id;
  }
  $('job-message').textContent = message;
  $('job-message').dataset.state = job?.status ?? '';
}

async function refreshWorkflow() {
  clearTimeout(workflowTimer);
  try {
    const state = await api('/api/v1/workflow');
    renderWorkflow(state);
    if (state.job?.status === 'running') workflowTimer = setTimeout(refreshWorkflow, 2000);
  } catch (error) {
    for (const form of ['features-form', 'train-form']) $(form).querySelector('button[type=submit]').disabled = true;
    $('workflow-hint').textContent = '连接服务后可构建特征和开始训练。';
    $('job-message').textContent = error.message;
    $('job-message').dataset.state = 'failed';
  }
}

for (const [formId, action] of [['features-form', 'features'], ['train-form', 'train']]) {
  $(formId).addEventListener('submit', async event => {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    const body = Object.fromEntries(fields);
    if (action === 'train') {
      body.algorithm = fields.getAll('algorithm');
      if (!body.algorithm.length) {
        $('job-message').textContent = '请至少勾选一个模型。';
        return;
      }
    }
    for (const id of ['features-form', 'train-form']) $(id).querySelector('button[type=submit]').disabled = true;
    try {
      await api(`/api/v1/workflow/${action}`, body);
      await refreshWorkflow();
    } catch (error) {
      await refreshWorkflow();
      $('job-message').textContent = error.message;
      $('job-message').dataset.state = 'failed';
    }
  });
}

async function connect() {
  $('connect').disabled = true;
  try {
    await Promise.all([connectModel(), refreshWorkflow()]);
  } finally {
    $('connect').disabled = false;
  }
}

$('connect').addEventListener('click', connect);
$('api-key').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !$('connect').disabled) void connect();
});

function showMessage(message, state = '') {
  $('message').textContent = message;
  $('message').dataset.state = state;
}

$('file').addEventListener('change', async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    if (file.size > 2_000_000) throw new Error('文件大小不能超过 2 MB。');
    $('payload').value = await file.text();
    showMessage(`已载入 ${file.name}`);
  } catch (error) {
    showMessage(error.message, 'failed');
  } finally {
    event.target.value = '';
  }
});

$('sample').addEventListener('click', () => {
  const customers = [0, 1, 2].map(i => ({
    customer_id: `DEMO_${i + 1}`, snapshot_date: '2026-01-01',
    tenure_days: 250 + i * 200, monthly_fee: 45 + i * 30,
    contract_days_remaining: 10 + i * 100, usage_mb_30d: 300 + i * 1200,
    usage_mb_90d: 6000, usage_trend: (300 + i * 1200) / 2000,
    call_minutes_30d: 40 + i * 60, active_days_30d: 8 + i * 10,
    complaints_30d: 2 - i, complaints_90d: 3 - i, overdue_invoices: 2 - i,
    bill_amount_90d: 135 + i * 90, plan_type: ['basic', 'standard', 'premium'][i],
    region: ['north', 'east', 'south'][i]
  }));
  $('payload').value = JSON.stringify({customers}, null, 2);
  showMessage('已载入 3 条虚构客户快照，可立即评分。');
});

function renderScores(result) {
  rows = result.sort((a, b) => b.risk_score - a.risk_score);
  const totals = {high: 0, medium: 0, low: 0};
  $('results').replaceChildren(...rows.map(item => {
    totals[item.risk_level]++;
    const row = document.createElement('tr');
    for (const value of [item.customer_id, item.snapshot_date, `${(item.risk_score * 100).toFixed(1)}%`]) {
      row.append(element('td', value));
    }
    const risk = document.createElement('td');
    risk.append(element('span', riskLabels[item.risk_level], `risk ${item.risk_level}`));
    row.append(risk, element('td', item.risk_signals.join(' · ') || '—'), element('td', item.suggested_action));
    return row;
  }));
  $('count').textContent = `${rows.length} 条`;
  $('risk-summary').textContent = Object.entries(totals).map(([risk, count]) => `${riskLabels[risk]} ${count} 条`).join(' · ');
  $('download').disabled = false;
  showMessage(`评分完成，共 ${rows.length} 条。请打开左侧「风险名单」查看。`, 'succeeded');
}

function renderDrift(report) {
  drift = report;
  const status = {alert: ['告警', 'high'], watch: ['关注', 'medium'], stable: ['稳定', 'low']};
  const features = [...report.features].sort((a, b) => {
    const severity = {alert: 0, watch: 1, stable: 2};
    return severity[a.status] - severity[b.status];
  });
  $('drift-results').replaceChildren(...features.map(item => {
    const row = document.createElement('tr');
    const state = document.createElement('td');
    const [caption, tone] = status[item.status];
    state.append(element('span', caption, `risk ${tone}`));
    row.append(
      element('td', labels[item.feature] ?? item.feature),
      element('td', item.metric === 'psi' ? 'PSI' : '总变差距离'),
      element('td', item.value.toFixed(4)),
      state
    );
    return row;
  }));
  $('drift-summary').textContent = [
    `${report.rows} 条快照`, `${report.alert_count} 项告警`, report.model_version,
    ...(report.small_sample ? ['少于 200 条，分布指标可能波动'] : [])
  ].join(' · ');
  $('drift-panel').hidden = false;
  showMessage('漂移检查完成。见下方报告。', 'succeeded');
}

for (const [button, path, render, progress] of [
  ['predict', 'predict', renderScores, '正在评分…'],
  ['monitor', 'monitor', renderDrift, '正在检查漂移…']
]) {
  $(button).addEventListener('click', async () => {
    $('predict').disabled = $('monitor').disabled = true;
    showMessage(progress);
    try {
      const body = JSON.parse($('payload').value);
      render(await api(`/api/v1/${path}`, body));
    } catch (error) {
      const detail = error instanceof SyntaxError ? '请输入有效的客户特征 JSON。' : error.message;
      showMessage(detail + (button === 'predict' && rows.length ? ' 「风险名单」中保留了上一次成功的评分结果。'
        : button === 'monitor' && drift ? ' 下方保留上一次成功的漂移报告。' : ''), 'failed');
    } finally {
      $('predict').disabled = $('monitor').disabled = false;
    }
  });
}

function download(content, filename, type) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('download').addEventListener('click', () => {
  const fields = ['customer_id', 'snapshot_date', 'risk_score', 'risk_level', 'risk_signals', 'suggested_action', 'model_version'];
  const quote = value => {
    let text = Array.isArray(value) ? JSON.stringify(value) : String(value);
    if (/^[=+@\-\t\r]/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"', '""') + '"';
  };
  const csv = '\uFEFF' + [fields.join(','), ...rows.map(row => fields.map(key => quote(row[key])).join(','))].join('\r\n');
  download(csv, 'customer-risk-scores.csv', 'text/csv;charset=utf-8');
});
$('drift-download').addEventListener('click', () => {
  if (drift) download(JSON.stringify(drift, null, 2), 'feature-drift.json', 'application/json');
});

void connect();

$('demo').addEventListener('click', async () => {
  $('demo').disabled = true;
  $('demo-status').textContent = '正在使用 160 名样本客户构建特征、训练、评分并生成报告…';
  try {
    const archive = await api('/api/v1/demo', {});
    download(archive, 'churn-demo.zip', 'application/zip');
    $('demo-status').textContent = '演示完成。压缩包内含特征、评分、漂移报告及回访名单。';
  } catch (error) {
    $('demo-status').textContent = error.message;
  } finally {
    $('demo').disabled = false;
  }
});

for (const [id, route] of [['evaluate-form', 'evaluate'], ['outcomes-form', 'evaluate-outcomes'], ['retention-form', 'retention-list']]) {
  $(id).addEventListener('submit', async event => {
    event.preventDefault();
    const form = event.currentTarget;
    const button = form.querySelector('button');
    const output = form.querySelector('output');
    const fields = Object.fromEntries(new FormData(form));
    button.disabled = true;
    output.textContent = '正在处理…';
    try {
      if (route === 'retention-list') {
        if (!rows.length) throw new Error('请先在评分与漂移中计算客户风险。');
        fields.scores = rows;
      }
      for (const [key, value] of Object.entries(fields)) {
        if (value instanceof File) fields[key] = await value.text();
      }
      const result = await api('/api/v1/' + route, fields);
      if (route === 'retention-list') {
        download('\uFEFF' + result.csv, 'retention.csv', 'text/csv;charset=utf-8');
        output.textContent = `符合回访条件的客户共 ${result.rows} 名，已导出名单。`;
      } else {
        download(JSON.stringify(result, null, 2), route + '.json', 'application/json');
        output.textContent = route === 'evaluate-outcomes'
          ? `已核对 ${result.predictions} 条评分，其中 ${result.mature} 条已到观察期。`
          : `评估完成，ROC-AUC 为 ${result.metrics.roc_auc?.toFixed(3) ?? '不可计算'}。`;
      }
    } catch (error) {
      output.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  });
}
