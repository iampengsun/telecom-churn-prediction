const $ = id => document.getElementById(id);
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
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    if (response.status === 401) throw new Error('请输入有效的 API 密钥。');
    if (response.status === 503) throw new Error('暂无可用模型。可在本地构建特征并训练模型。');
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
  $('algorithm').textContent = {
    logistic: '逻辑回归', lightgbm: 'LightGBM', hist_gradient_boosting: '直方图梯度提升'
  }[meta.selected_algorithm] ?? meta.selected_algorithm;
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
    $('status').textContent = '模型未就绪';
    $('status').dataset.state = 'failed';
    for (const id of ['version', 'algorithm', 'auc', 'ap', 'lift', 'capacity']) $(id).textContent = '—';
    $('importance').replaceChildren(element('p', error.message, 'empty'));
  }
}

function renderWorkflow(state) {
  const {job, can_build, can_train, enabled, feature_source} = state;
  const running = job?.status === 'running';
  $('features-form').querySelector('fieldset').disabled = !can_build || running;
  $('train-form').querySelector('fieldset').disabled = !can_train || !feature_source || running;
  $('workflow-hint').textContent = !enabled ? '特征构建和训练仅在本地开发模式可用。'
    : [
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
    for (const form of ['features-form', 'train-form']) $(form).querySelector('fieldset').disabled = true;
    $('job-message').textContent = error.message;
    $('job-message').dataset.state = 'failed';
  }
}

for (const [formId, action] of [['features-form', 'features'], ['train-form', 'train']]) {
  $(formId).addEventListener('submit', async event => {
    event.preventDefault();
    const body = Object.fromEntries(new FormData(event.currentTarget));
    for (const id of ['features-form', 'train-form']) $(id).querySelector('fieldset').disabled = true;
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
  showMessage(`评分完成，共 ${rows.length} 条。见下方风险名单。`, 'succeeded');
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
      showMessage(detail + (button === 'predict' && rows.length ? ' 下方保留上一次成功的评分结果。'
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
