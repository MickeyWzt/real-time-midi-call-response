(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const put = (id, value) => { $(id).textContent = value; };
  const fmt = new Intl.NumberFormat('zh-CN');
  const number = value => value == null ? '—' : fmt.format(value);
  const pct = (n, total) => total ? +(n / total * 100).toFixed(1) + '%' : '—';
  const dayLabel = date => date.slice(5).replace('-', '/');
  const captions = {
    views:'浏览量', signups:'新增注册', visit:'访客', studio:'进入工作室', play:'实际弹奏',
    download:'开始或续传', complete:'下载完成', ready:'模型就绪', attempt:'触发回应',
    reply:'收到回应', error:'遇到错误'
  };
  const chartKeys = {
    reach:['views','signups'], activity:['visit','play'],
    model:['download','complete'], reply:['attempt','reply']
  };
  const errors = {
    expired:'登录已过期，请重新登录。', denied:'此账号没有后台访问权限，请使用已获批准的 Google 账号。',
    cancelled:'已取消登录。', failed:'未能验证 Google 账号，请重新登录。'
  };
  const params = new URLSearchParams(location.search);
  const errorKey = params.get('error');
  let joining = params.get('join') === '1';
  let openManage = !joining && params.get('manage') === '1';
  let message = Object.hasOwn(errors, errorKey) ? errors[errorKey] : '';
  if (errorKey) history.replaceState(null, '', joining ? '/admin?join=1' : '/admin');
  try {
    const age = Date.now() - Number(sessionStorage.getItem('md-manage'));
    if (!joining && age >= 0 && age < 600000) openManage = true;
    sessionStorage.removeItem('md-manage');
  } catch {}
  let days = 7, metric = 'reach', serial = 0, lastLoaded = 0, observer;
  const main = $('main'), logout = $('logout');
  const manage = $('manage'), dialog = $('access');
  let pending = false, memberSerial = 0;
  const channel = typeof BroadcastChannel !== 'undefined' ? new BroadcastChannel('md-admin') : null;
  const fetchApi = (action, post) => fetch('/api/admin/' + action, {
    method:post ? 'POST' : 'GET', credentials:'same-origin', cache:'no-store', redirect:'error',
    ...(post ? {headers:{'Content-Type':'application/json'}, body:JSON.stringify(post)} : {}),
    signal:AbortSignal.timeout(15000)
  });

  function view(name) {
    clear();
    main.replaceChildren($(name+'-view').content.cloneNode(true));
    main.setAttribute('aria-busy', 'false');
    pending = name === 'pending';
    logout.hidden = name !== 'report' && !pending;
    logout.disabled = false;
  }
  function clear() {
    observer?.disconnect();
    pending = false;
    lastLoaded = 0;
    if (dialog.open) dialog.close();
    resetMembers();
    manage.hidden = $('read-only').hidden = true;
    main.replaceChildren();
    put('notice', '');
    logout.hidden = true;
  }
  function loading(text) {
    clear();
    main.setAttribute('aria-busy', 'true');
    const line = document.createElement('section');
    line.className = 'center loading';
    line.setAttribute('role','status');
    line.textContent = text;
    main.append(line);
  }
  function showLogin(error = '') {
    ++serial;
    view('login');
    put('notice', '');
    const box = $('error'), button = $('login');
    if (joining) {
      put('login-title', '申请查看运营数据');
      put('login-info', '用自己的 Google 账号申请。登录后请把申请编号私发给站主。申请有效期为 24 小时，获批后才能查看汇总统计。');
      put('login-label', 'Google 登录并申请查看');
    }
    if (error) { box.textContent = error; box.hidden = false; }
    button.onclick = async () => {
      button.disabled = true;
      box.hidden = true;
      try {
        const res = await fetchApi('login', joining ? {join:true} : {});
        if (res.status === 429) throw new RangeError();
        if (!res.ok) throw Error();
        const dest = new URL((await res.json()).url);
        if (dest.origin !== 'https://accounts.google.com' || dest.username || dest.password) throw Error();
        if (openManage) try { sessionStorage.setItem('md-manage',String(Date.now())); } catch {}
        location.assign(dest.href);
      } catch (err) {
        box.textContent = err instanceof RangeError ? '登录过于频繁，请稍后再试。' : '暂时无法连接 Google 登录，请稍后再试。';
        box.hidden = false;
        button.disabled = false;
      }
    };
  }
  function failed(exiting = false) {
    view('fail');
    put('notice', '');
    put('problem', exiting ? '未能确认退出。已隐藏后台数据，请重试退出。' : '请检查网络连接并重试。');
    const retry = $('retry');
    if (exiting) retry.textContent = '重试退出';
    else logout.hidden = false;
    retry.onclick = () => exiting ? signOut() : checkAccess();
  }
  async function signOut() {
    const current = ++serial;
    loading('正在退出后台…');
    try {
      const res = await fetchApi('logout', {});
      if (current !== serial) return;
      if (!res.ok && res.status !== 401) throw Error();
      channel?.postMessage('signed-out');
      showLogin();
    } catch {
      if (current === serial) failed(true);
    }
  }
  logout.onclick = signOut;
  if (channel) channel.onmessage = e => { if (e.data === 'signed-out') showLogin(); };

  const localTime = t => new Date(t).toLocaleString('zh-CN',{dateStyle:'short',timeStyle:'short'});
  const codeValid = code => typeof code === 'string' && /^[A-Z0-9-]{6,40}$/.test(code);
  async function copy(input, note, success) {
    try {
      await navigator.clipboard.writeText(input.value);
      note.textContent = success;
    } catch {
      input.focus();
      input.select();
      note.textContent = '已选中内容，请手动复制。';
    }
  }
  function waitForApproval(data) {
    if (!codeValid(data.code) || !count(data.expires)) throw Error();
    joining = true;
    if (pending && $('code').value === data.code) {
      $('check').disabled = false;
      put('pending-note', '仍在等待批准，页面会自动检查。');
      return;
    }
    view('pending');
    const input = $('code');
    input.value = data.code;
    put('expires','申请将在本地时间 ' + localTime(data.expires) + ' 到期。');
    put('pending-note','批准后，本页会自动显示统计。');
    $('copy-code').onclick = () => copy(input,$('pending-note'),'已复制申请编号，请私发给站主。');
    $('check').onclick = () => checkAccess();
  }
  async function checkAccess() {
    const current = ++serial;
    if (pending) $('check').disabled = true;
    else loading('正在验证访问权限…');
    try {
      const res = await fetchApi('access');
      if (current !== serial) return;
      if (res.status === 401 || res.status === 403) {
        showLogin(pending ? '申请或登录已失效。请重新登录查看。' : message);
        message = '';
        return;
      }
      if (!res.ok) throw Error();
      const data = await res.json();
      if (current !== serial) return;
      if (data.role === 'pending') return waitForApproval(data);
      if (data.role !== 'viewer' && data.role !== 'owner') throw Error();
      refresh();
    } catch {
      if (current !== serial) return;
      if (!pending) return failed();
      $('check').disabled = false;
      put('pending-note','未能获取最新状态，请检查网络并重试。');
    }
  }

  // Member names are local operator labels, never proof of identity.
  function resetMembers() {
    ++memberSerial;
    $('requests').replaceChildren();
    $('approved').replaceChildren();
    put('access-note','');
    $('reload-access').disabled = false;
  }
  function memberRow(member) {
    const {code, approved, label, expires} = member;
    const granted = approved != null;
    if (!codeValid(code) || !(granted ? count(approved) && typeof label === 'string' : count(expires))) throw Error();
    const row = document.createElement('div');
    row.className = 'member';
    const details = document.createElement('div');
    const name = document.createElement('strong');
    name.textContent = granted ? label : code;
    const info = document.createElement('p');
    info.className = 'muted';
    info.textContent = granted ? code + ' · ' + localTime(approved) + ' 获批' : localTime(expires) + ' 到期';
    details.append(name,info);
    row.append(details);
    const options = document.createElement('div');
    options.className = 'member-actions';
    // Keep the number in view while confirming. This also works in browsers
    // that suppress native confirmation popups.
    function confirmChange(question, change, trigger) {
      put('access-note','');
      const panel = document.createElement('div');
      panel.className = 'member-confirm';
      const prompt = document.createElement('p');
      prompt.textContent = question;
      prompt.setAttribute('role','alert');
      const cancel = document.createElement('button');
      cancel.textContent = '取消';
      cancel.className = 'outline';
      cancel.onclick = () => { panel.remove(); options.hidden=false; trigger.focus(); };
      const send = document.createElement('button');
      send.textContent = '确认' + trigger.textContent;
      send.className = change.action === 'approve' ? 'outline grant' : 'outline danger';
      send.onclick = () => updateMembers(change);
      panel.append(prompt,cancel,send);
      options.hidden=true;
      row.append(panel);
      cancel.focus();
    }
    if (!granted) {
      const input = document.createElement('input');
      input.placeholder = '备注名，如 Mickey';
      input.maxLength = 32;
      input.setAttribute('aria-label',code + ' 的备注名');
      input.autocomplete = 'off';
      const approve = document.createElement('button');
      approve.className = 'outline grant';
      approve.textContent = '批准';
      approve.onclick = () => {
        const label = input.value.trim();
        if (!label) {
          put('access-note','请先填写备注名，方便之后管理。');
          input.focus();
          return;
        }
        confirmChange('请确认已与「' + label + '」私下核对申请编号 ' + code +
          '。批准后，该 Google 账号可查看运营统计。',{action:'approve',code,label},approve);
      };
      options.append(input,approve);
    }
    const remove = document.createElement('button');
    remove.className = 'danger';
    remove.textContent = granted ? '撤销' : '拒绝';
    remove.onclick = () => {
      confirmChange(granted ? '撤销「' + label + '」的查看权限并使其所有后台登录失效？' :
        '拒绝编号 ' + code + ' 的申请？',{action:granted?'revoke':'deny',code},remove);
    };
    options.append(remove);
    row.append(options);
    return row;
  }
  async function updateMembers(change) {
    const request = ++memberSerial;
    const active = () => request === memberSerial && dialog.open;
    const unavailable = res => res.status === 401 || res.status === 403;
    $('reload-access').disabled = true;
    for (const el of dialog.querySelectorAll('.member button,.member input')) el.disabled = true;
    put('access-note', change ? '正在提交…' : '正在刷新…');
    try {
      let notice = '';
      if (change) {
        const res = await fetchApi('access',change);
        if (!active()) return;
        if (unavailable(res)) return showLogin(errors.expired);
        notice = res.ok ? {approve:'已批准只读访问。',revoke:'已撤销查看权限。',deny:'已拒绝申请。'}[change.action]
          : '未能更新，请核对备注名和最新状态后重试。';
      }
      const res = await fetchApi('access');
      if (!active()) return;
      if (unavailable(res)) return showLogin(errors.expired);
      if (!res.ok) throw Error();
      const data = await res.json();
      if (!active()) return;
      if (data.role !== 'owner') return checkAccess();
      for (const id of ['requests','approved']) {
        const rows = data.members.filter(item => (item.approved != null) === (id === 'approved')).map(memberRow);
        $(id).replaceChildren(...rows);
        if (!rows.length) put(id,id === 'requests' ? '暂无待批准的申请' : '暂无已授权的协作者');
      }
      put('access-note',notice);
    } catch {
      if (!active()) return;
      resetMembers();
      put('access-note','无法确认最新状态，请刷新列表。');
    } finally {
      if (active()) $('reload-access').disabled = false;
    }
  }
  $('invite').value = location.origin + '/admin?join=1';
  $('copy-link').onclick = () => copy($('invite'),$('access-note'),'已复制申请链接。');
  $('close-access').onclick = () => dialog.close();
  $('reload-access').onclick = () => updateMembers();
  dialog.onclose = () => { if (!dialog.open) resetMembers(); };
  manage.onclick = () => {
    resetMembers();
    dialog.showModal();
    updateMembers();
  };

  // Never put arbitrary server strings into HTML or into spreadsheet cells.
  const isDate = v => typeof v === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(v);
  const count = v => Number.isSafeInteger(v) && v >= 0;
  const validRow = row => Object.keys(captions).every(key => count(row[key]));
  function valid(data) {
    return ['owner','viewer'].includes(data.role) && data.days === days && count(data.asOf) && (!data.since || isDate(data.since)) &&
      [data.accounts, data.works, data.totals.finished, data.totals.answered,
        data.retention.eligible, data.retention.returned].every(count) && validRow(data.totals) &&
      data.retention.eligible >= data.retention.returned && data.totals.finished <= data.totals.download &&
      data.totals.answered <= data.totals.attempt &&
      Array.isArray(data.series) && data.series.length === days && data.series.every(d => isDate(d.date) && validRow(d)) &&
      Array.isArray(data.countries) && data.countries.every(row => /^[A-Z]{2}$/.test(row.country) && count(row.views));
  }
  // Registration history can predate anonymous page and browser metrics.
  function measured(row, key, since) {
    return key === 'signups' || (since && row.date >= since) ? row[key] : null;
  }
  function exportCsv({series, since}) {
    const keys = Object.keys(captions);
    const rows = [
      ['日期 (UTC)', ...Object.values(captions)],
      ...series.map(row => [row.date, ...keys.map(k => measured(row,k,since))])
    ];
    const blob = new Blob(['\uFEFF', rows.map(row => row.join(',')).join('\r\n')], {type:'text/csv;charset=utf-8'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'Music-Dialogue-' + series[0].date + '-' + series.at(-1).date + '.csv';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }

  function renderCountries({countries, totals}) {
    const ranking = $('ranking');
    if (!countries.length || !totals.views) {
      const empty = document.createElement('p');
      empty.className = 'empty';
      empty.textContent = '所选时段还没有地区访问记录。';
      ranking.append(empty);
      return;
    }
    const names = typeof Intl.DisplayNames === 'function' && new Intl.DisplayNames(['zh-CN'], {type:'region'});
    const list = document.createElement('ol');
    for (const [i, row] of countries.entries()) {
      const li = document.createElement('li');
      const name = row.country === 'XX' ? '未知地区' : names ? names.of(row.country) : row.country;
      for (const [kind, text] of [['small', i+1], ['span', name], ['b', number(row.views)], ['em', pct(row.views, totals.views)]]) {
        const cell = document.createElement(kind);
        cell.textContent = text;
        if (kind === 'span') { cell.className = 'place'; cell.title = name; }
        li.append(cell);
      }
      const bar = document.createElement('progress');
      bar.max = totals.views;
      bar.value = row.views;
      bar.setAttribute('aria-hidden','true');
      li.append(bar);
      list.append(li);
    }
    ranking.append(list);
  }

  function renderChart({series, since}) {
    const chart = $('chart'), cursor = $('cursor'), picker = $('metric');
    const last = series.length - 1;
    let selected = last;
    picker.value = metric;
    cursor.max = last;
    cursor.value = selected;
    cursor.hidden = !last;
    const point = (name, attrs, text) => {
      const node = document.createElementNS('http://www.w3.org/2000/svg', name);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text != null) node.textContent = text;
      chart.append(node);
    };
    function draw() {
      const keys = chartKeys[metric], today = series[selected], label = dayLabel(today.date);
      const lines = keys.map(key => series.map(d => measured(d, key, since)));
      put('day', label);
      const spoken = [today.date];
      for (const [i, id] of ['a','b'].entries()) {
        const name = captions[keys[i]], val = number(lines[i][selected]);
        put(id+'-name', name);
        put(id+'-count', val);
        spoken.push(name + (val === '—' ? '未采集' : val));
      }
      cursor.setAttribute('aria-valuetext', spoken.join('，'));
      chart.replaceChildren();
      const values = lines.flat().filter(v => v !== null);
      $('no-data').hidden = values.length > 0;
      if (!values.length) return;
      const left = 46, right = chart.clientWidth - 15, bottom = chart.clientHeight - 30;
      if (right <= left || bottom < 50) return;
      const peak = Math.max(...values, 4), magnitude = 10 ** Math.floor(Math.log10(peak / 4));
      const step = Math.ceil(peak / 4 / magnitude) * magnitude;
      const x = i => left + (right-left) * (last ? i / last : 0.5);
      const y = val => bottom - (bottom - 14) * val / (4 * step);
      const labelCount = new Intl.NumberFormat('en-US', {notation:'compact',maximumFractionDigits:1});
      for (let i = 0; i <= 4; i++) {
        const py = y(i*step);
        point('line', {x1:left,x2:right,y1:py,y2:py,stroke:'#e4e6ed','stroke-dasharray':i ? '3 4':'none'});
        point('text',{x:left-9,y:py+4,'text-anchor':'end'},labelCount.format(i*step));
      }
      const labels = Math.min(last, Math.max(1,Math.floor((right-left) / 62)));
      for (let i = 0; i <= labels; i++) {
        const index = labels ? Math.round(i*last/labels) : 0;
        point('text', {x:x(index),y:bottom+23,'text-anchor':'middle'}, dayLabel(series[index].date));
      }
      point('line', {x1:x(selected),x2:x(selected),y1:10,y2:bottom,stroke:'#9da3b2','stroke-dasharray':'4 4'});
      for (const [i, line] of lines.entries()) {
        const color = i ? '#ed6753' : '#365ce9';
        const valid = line.flatMap((v, j) => v === null ? [] : [j]);
        if (!valid.length) continue;
        const path = valid.map(j => x(j)+','+y(line[j])).join(' ');
        if (!i && valid.length > 1) {
          point('polygon', {points:x(valid[0])+','+bottom+' '+path+' '+x(valid.at(-1))+','+bottom,fill:color,opacity:.06});
        }
        point('polyline', {points:path,fill:'none',stroke:color,'stroke-linejoin':'round','stroke-width':2.6,'stroke-dasharray':i ? '5 3':'none'});
        for (const j of valid) {
          if (last > 9 && valid.length > 1 && j !== selected) continue;
          const radius = (j === selected ? 5 : 3) + (i ? -1 : 1);
          point('circle',{cx:x(j),cy:y(line[j]),r:radius,fill:color,stroke:'white','stroke-width':1.5});
        }
      }
    }
    cursor.oninput = () => {
      selected = Number(cursor.value);
      draw();
    };
    cursor.onpointermove = e => {
      if (e.pointerType !== 'mouse') return;
      const rect = cursor.getBoundingClientRect();
      const index = Math.round((e.clientX - rect.left) / rect.width * last);
      if (index !== selected && index >= 0 && index <= last) {
        selected = index;
        cursor.value = index;
        draw();
      }
    };
    picker.onchange = () => { metric = picker.value; draw(); };
    observer = new ResizeObserver(draw);
    observer.observe(chart);
    draw();
  }

  function renderRatio(name, n, denominator, note, empty) {
    put(name, pct(n,denominator));
    const bar = $(name+'-bar');
    bar.max = denominator || 1;
    bar.value = n;
    bar.hidden = !denominator;
    put(name+'-note', denominator ? note : empty);
  }
  function render(data) {
    const {asOf, series, totals, since, retention} = data;
    view('report');
    lastLoaded = Date.now();
    const updated = new Date(asOf).toISOString().slice(0,16).replace('T',' ');
    put('updated', '更新于 ' + updated + ' UTC');
    put('notice', '已更新' + days + '天的运营数据。');
    for (const button of main.querySelectorAll('[data-range]')) {
      const range = Number(button.dataset.range);
      button.setAttribute('aria-pressed', String(range === days));
      button.onclick = () => {
        if (range === days) return;
        days = range;
        refresh('[data-range="'+days+'"]');
      };
    }
    $('refresh').onclick = () => refresh('#refresh');
    const owner = data.role === 'owner';
    manage.hidden = !owner;
    $('read-only').hidden = owner;
    if (owner) {
      $('csv').hidden = false;
      $('csv').onclick = () => exportCsv(data);
    } else $('csv').remove();
    put('accounts', number(data.accounts));
    put('works', number(data.works));
    put('signups', number(totals.signups));
    for (const key of ['views','visit','studio','play','ready','error']) {
      put(key === 'error' ? 'errors' : key, number(since ? totals[key] : null));
    }
    put('retention', pct(retention.returned, retention.eligible));
    put('return-note', retention.eligible
      ? number(retention.eligible) + ' 位新访客中 ' + number(retention.returned) + ' 位次日返回'
      : days === 1 ? '请选更长时段查看次日留存' : '暂无可计算留存的新访客');
    put('coverage', !since ? '尚无访问记录。注册数据来自现有账号。'
      : since >= series[0].date ? '访问与使用统计始于 ' + since + '，此前仅有注册数据。'
      : series[0].date + ' 至 ' + series.at(-1).date + ' · UTC 自然日');
    renderCountries(data);
    renderChart(data);
    renderRatio('completion', totals.finished, totals.download,
      number(totals.download)+' 个浏览器开始或继续下载，其中 '+number(totals.finished)+' 个完成。',
      '暂无参与统计的下载请求。');
    renderRatio('response', totals.answered, totals.attempt,
      number(totals.attempt)+' 个浏览器触发回应，其中 '+number(totals.answered)+' 个收到回应。',
      '暂无参与统计的 AI 回应请求。');
    if (openManage && owner) manage.click();
    openManage = false;
  }

  async function refresh(focus) {
    const current = ++serial;
    const previous = !!lastLoaded;
    if (previous) {
      main.setAttribute('aria-busy','true');
      put('notice', '正在更新数据…');
      for (const item of main.querySelectorAll('button,select,input')) item.disabled = true;
    } else loading('正在验证访问权限…');
    try {
      const res = await fetchApi('overview?days='+days);
      if (current !== serial) return;
      if (res.status === 401 || res.status === 403) {
        showLogin(previous ? errors.expired : message);
        message = '';
        return;
      }
      if (!res.ok) throw Error();
      const data = await res.json();
      if (current !== serial) return;
      if (!valid(data)) throw Error();
      render(data);
      if (focus && !dialog.open) main.querySelector(focus)?.focus({preventScroll:true});
    } catch {
      if (current === serial) failed();
    }
  }
  // A restored back/forward-cache entry must authenticate again before display.
  window.addEventListener('pagehide', () => { ++serial; clear(); });
  window.addEventListener('pageshow', e => { if (e.persisted) checkAccess(); });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) return;
    if (pending && !$('check').disabled) checkAccess();
    else if (!dialog.open && lastLoaded && Date.now()-lastLoaded > 60000) refresh();
  });
  setInterval(async () => {
    if (document.hidden) return;
    if (pending && !$('check').disabled) return checkAccess();
    if ($('read-only').hidden || !lastLoaded) return;
    const current = serial;
    try {
      const res = await fetchApi('access');
      if (current === serial && (res.status === 401 || res.status === 403)) showLogin(errors.expired);
    } catch { /* A manual refresh will retry after a network failure. */ }
  },20000);
  checkAccess();
})();
