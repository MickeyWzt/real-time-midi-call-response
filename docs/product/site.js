;(()=>{const viewer = document.querySelector('.photo-view')
const fullImage = viewer.querySelector('img')
const description = viewer.querySelector('p')
let pointerOpener = null

for (const photo of document.querySelectorAll('a.print')) {
  photo.addEventListener('click', event => {
    if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return
    event.preventDefault()
    pointerOpener = event.detail > 0 ? photo : null
    fullImage.src = photo.querySelector('img').src
    description.textContent = photo.querySelector('img').alt
    viewer.showModal()
    
  })
}
viewer.addEventListener('click', event => {
  if (event.target === viewer || event.target.closest('button')) viewer.close()
})
viewer.addEventListener('close', () => {
  // Escape can return visible keyboard focus to a photo opened with the mouse.
  // Keep focus parked only for visitors navigating the photos by keyboard.
  if (pointerOpener && document.activeElement === pointerOpener) pointerOpener.blur()
  pointerOpener = null
})


document.querySelectorAll('a.bigImage').forEach(a=>a.addEventListener('click',e=>{
 e.preventDefault(); a.closest('figure').querySelector('a.print').click()
}))
})();
;(()=>{const q=id=>document.getElementById(id);
function clock(t){return Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0')}
function waveform(id,label){
 const a=q(id),bar=q('bar-'+id),b=q('btn-'+id),range=q('range-'+id),mark=q('done-'+id),timer=q('pos-'+id);
 const length=Number(range.max);
 let raf=0;
 function update(){
  cancelAnimationFrame(raf);
  const t=a.ended?length:Math.min(length,a.currentTime||0);
  range.value=t;mark.setAttribute('width',String(432*t/length));timer.textContent=clock(t);
  range.setAttribute('aria-valuetext',t.toFixed(1)+' seconds');
  b.classList.toggle('active',!a.paused&&!a.ended);
  b.setAttribute('aria-label',(a.ended?'Replay ':a.paused?'Play ':'Pause ')+label);
  if(!a.paused&&!a.ended)raf=requestAnimationFrame(update);
 }
 function fallback(){bar.hidden=true;a.controls=true}
 b.addEventListener('click',()=>{
  if(!a.paused){a.pause();return}
  if(a.ended||a.currentTime>=length-.01)a.currentTime=0;
  a.play().catch(e=>{if(e.name!=='AbortError')fallback()});
 });
 range.addEventListener('input',()=>{a.currentTime=Number(range.value);update()});
 for(const event of ['pause','play','ended','loadedmetadata','seeked'])a.addEventListener(event,update);
 a.addEventListener('error',fallback);
 if(!a.error){update();bar.hidden=false;a.controls=false}
}
waveform('duet','Playing together');waveform('solo','AI takes the lead');waveform('rejoin','The player returns');
const compare=q('compare'),chapterButtons=Array.from(document.querySelectorAll('[data-at]'));
function paintChapter(){
 const t=compare.currentTime;
 chapterButtons.forEach((b,i)=>{
  const next=chapterButtons[i+1];
  const here=t>=Number(b.dataset.at)&&(!next||t<Number(next.dataset.at));
  b.setAttribute('aria-current',String(here&&!compare.ended&&(!compare.paused||t>0)));
 });
}
for(const b of chapterButtons)b.addEventListener('click',()=>{
 const t=Number(b.dataset.at);
 compare.currentTime=t;paintChapter();
 compare.play().catch(e=>{if(e.name!=='AbortError')q('compareHelp').textContent='Use the player above to start at '+t+' seconds.'});
});
for(const name of ['play','timeupdate','seeked','ended'])compare.addEventListener(name,paintChapter);
q('jumps').hidden=false;
q('compareHelp').textContent='Select a take to start there. Compare the accents and note endings in 06 and 07.';
})();
/*
MIT License

Copyright (c) 2026 Wang Zitong and Hu Sitong

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


*/
;(()=>{
"use strict";
// Times in seconds. Note positions were transcribed from the demo recording.
const phrases = [{"id":1,"gap":0.33,"sourceStart":0,"callDuration":3.75,"call":[[0,72,0.4],[0.405,70,0.165],[0.595,67,0.405],[0.99,66,0.7],[1.73,67,0.31],[2.055,70,0.355],[2.44,72,1.015]],"replyDuration":3.825,"reply":[[0.02,70,0.37],[0.505,72,0.215],[0.707,75,0.183],[1.035,77,0.655],[1.69,70,0.285],[2.005,70,0.3],[2.35,72,0.735]]},{"id":2,"gap":0.45,"sourceStart":7.91,"callDuration":2.61,"call":[[0.033,63,0.192],[0.04,66,0.805],[0.841,72,0.249],[1.07,70,0.33],[1.904,67,0.249]],"replyDuration":2.89,"reply":[[0.03,77,0.785],[0.078,70,0.257],[0.841,70,0.244],[1.083,67,0.834],[1.946,60,0.329]]},{"id":3,"gap":0.37,"sourceStart":23.01,"callDuration":4.23,"call":[[0.016,67,0.224],[0.37,70,0.255],[0.67,67,0.33],[1.092,70,0.349],[1.563,67,0.457],[2.1,70,0.485],[2.614,72,1.276]],"replyDuration":3.285,"reply":[[0.03,81,0.512],[0.165,74,0.133],[0.365,69,0.201],[0.563,65,0.224],[0.8,62,0.225],[1.025,69,0.295],[1.296,67,0.282],[1.599,65,0.342],[1.948,69,0.326],[2.284,67,0.761]]}]

// Call100 first-commit replay, 2 s deadline, in milliseconds relative to final note-off.
const outcomes = {"A01":{"adaptive_full":["success",670],"fixed_800ms":["success",510]},"A02":{"adaptive_full":["success",693],"fixed_800ms":["success",308]},"A03":{"adaptive_full":["success",554],"fixed_800ms":["success",404]},"A04":{"adaptive_full":["success",775],"fixed_800ms":["success",360]},"A05":{"adaptive_full":["success",538],"fixed_800ms":["success",383]},"A06":{"adaptive_full":["success",932],"fixed_800ms":["success",677]},"A07":{"adaptive_full":["late",2333],"fixed_800ms":["premature",-4505]},"A08":{"adaptive_full":["success",692],"fixed_800ms":["success",692]},"A09":{"adaptive_full":["success",805],"fixed_800ms":["success",335]},"A10":{"adaptive_full":["success",735],"fixed_800ms":["success",510]},"R01":{"adaptive_full":["premature",-1955],"fixed_800ms":["premature",-1900]},"R02":{"adaptive_full":["success",377],"fixed_800ms":["success",112]},"R03":{"adaptive_full":["premature",-1997],"fixed_800ms":["premature",-1692]},"R04":{"adaptive_full":["success",805],"fixed_800ms":["success",750]},"R05":{"adaptive_full":["success",777],"fixed_800ms":["success",832]},"R06":{"adaptive_full":["success",745],"fixed_800ms":["success",905]},"R07":{"adaptive_full":["premature",-1079],"fixed_800ms":["premature",-1149]},"R08":{"adaptive_full":["success",440],"fixed_800ms":["success",-40]},"R09":{"adaptive_full":["success",608],"fixed_800ms":["success",928]},"R10":{"adaptive_full":["premature",-419],"fixed_800ms":["premature",-394]},"R11":{"adaptive_full":["success",409],"fixed_800ms":["success",784]},"R12":{"adaptive_full":["premature",-1674],"fixed_800ms":["premature",-209]},"R13":{"adaptive_full":["premature",-2141],"fixed_800ms":["premature",-2086]},"R14":{"adaptive_full":["success",893],"fixed_800ms":["success",838]},"R15":{"adaptive_full":["premature",-103],"fixed_800ms":["premature",-368]},"R16":{"adaptive_full":["success",1296],"fixed_800ms":["premature",-2904]},"R17":{"adaptive_full":["success",570],"fixed_800ms":["premature",-2990]},"R18":{"adaptive_full":["success",366],"fixed_800ms":["success",101]},"R19":{"adaptive_full":["premature",-2255],"fixed_800ms":["premature",-2200]},"R20":{"adaptive_full":["success",1464],"fixed_800ms":["premature",-2731]},"R21":{"adaptive_full":["success",1601],"fixed_800ms":["premature",-1949]},"R22":{"adaptive_full":["premature",-208],"fixed_800ms":["premature",-368]},"R23":{"adaptive_full":["premature",-636],"fixed_800ms":["premature",-691]},"R24":{"adaptive_full":["premature",-659],"fixed_800ms":["premature",-604]},"R25":{"adaptive_full":["premature",-814],"fixed_800ms":["premature",-609]},"R26":{"adaptive_full":["success",672],"fixed_800ms":["success",832]},"R27":{"adaptive_full":["success",796],"fixed_800ms":["success",901]},"R28":{"adaptive_full":["premature",-1194],"fixed_800ms":["premature",-1139]},"R29":{"adaptive_full":["success",813],"fixed_800ms":["success",708]},"R30":{"adaptive_full":["success",748],"fixed_800ms":["success",908]},"R31":{"adaptive_full":["success",615],"fixed_800ms":["success",350]},"R32":{"adaptive_full":["premature",-3133],"fixed_800ms":["premature",-2698]},"R33":{"adaptive_full":["success",574],"fixed_800ms":["success",949]},"R34":{"adaptive_full":["success",774],"fixed_800ms":["success",829]},"R35":{"adaptive_full":["premature",-1950],"fixed_800ms":["premature",-1895]},"R36":{"adaptive_full":["premature",-1772],"fixed_800ms":["premature",-1717]},"R37":{"adaptive_full":["success",1932],"fixed_800ms":["premature",-2893]},"R38":{"adaptive_full":["success",936],"fixed_800ms":["success",881]},"R39":{"adaptive_full":["success",744],"fixed_800ms":["success",959]},"R40":{"adaptive_full":["success",1036],"fixed_800ms":["success",876]},"P001":{"adaptive_full":["success",1330],"fixed_800ms":["premature",-871]},"P002":{"adaptive_full":["success",552],"fixed_800ms":["success",517]},"P003":{"adaptive_full":["premature",-1602],"fixed_800ms":["premature",-2257]},"P004":{"adaptive_full":["success",348],"fixed_800ms":["premature",-6702]},"P005":{"adaptive_full":["success",1042],"fixed_800ms":["premature",-2288]},"P006":{"adaptive_full":["success",1185],"fixed_800ms":["success",795]},"P007":{"adaptive_full":["premature",-1229],"fixed_800ms":["premature",-1729]},"P008":{"adaptive_full":["premature",-1984],"fixed_800ms":["premature",-2544]},"P009":{"adaptive_full":["premature",-3103],"fixed_800ms":["premature",-3298]},"P010":{"adaptive_full":["premature",-630],"fixed_800ms":["premature",-4373]},"P011":{"adaptive_full":["premature",-4890],"fixed_800ms":["premature",-4995]},"P012":{"adaptive_full":["premature",-2828],"fixed_800ms":["premature",-2843]},"P013":{"adaptive_full":["premature",-1521],"fixed_800ms":["premature",-1466]},"P014":{"adaptive_full":["late",2229],"fixed_800ms":["premature",-1466]},"P015":{"adaptive_full":["late",2117],"fixed_800ms":["premature",-4223]},"P016":{"adaptive_full":["success",1894],"fixed_800ms":["premature",-224]},"P017":{"adaptive_full":["late",2095],"fixed_800ms":["premature",-4336]},"P018":{"adaptive_full":["premature",-4094],"fixed_800ms":["premature",-4379]},"P019":{"adaptive_full":["premature",-5351],"fixed_800ms":["premature",-4336]},"P020":{"adaptive_full":["premature",-1534],"fixed_800ms":["premature",-4789]},"P021":{"adaptive_full":["success",1312],"fixed_800ms":["success",777]},"P022":{"adaptive_full":["success",780],"fixed_800ms":["success",800]},"P023":{"adaptive_full":["success",1142],"fixed_800ms":["premature",-4566]},"P024":{"adaptive_full":["late",2083],"fixed_800ms":["success",288]},"P025":{"adaptive_full":["success",1059],"fixed_800ms":["success",779]},"P026":{"adaptive_full":["success",1374],"fixed_800ms":["success",839]},"P027":{"adaptive_full":["success",898],"fixed_800ms":["success",853]},"P028":{"adaptive_full":["success",1152],"fixed_800ms":["success",792]},"P029":{"adaptive_full":["success",1257],"fixed_800ms":["success",237]},"P030":{"adaptive_full":["premature",-870],"fixed_800ms":["premature",-675]},"P031":{"adaptive_full":["success",1257],"fixed_800ms":["success",237]},"P032":{"adaptive_full":["success",1257],"fixed_800ms":["success",237]},"P033":{"adaptive_full":["success",1257],"fixed_800ms":["success",237]},"P034":{"adaptive_full":["success",405],"fixed_800ms":["success",940]},"P035":{"adaptive_full":["success",368],"fixed_800ms":["success",888]},"P036":{"adaptive_full":["success",412],"fixed_800ms":["success",932]},"P037":{"adaptive_full":["success",402],"fixed_800ms":["success",932]},"P038":{"adaptive_full":["success",403],"fixed_800ms":["success",918]},"P039":{"adaptive_full":["late",2025],"fixed_800ms":["premature",-5385]},"P040":{"adaptive_full":["success",126],"fixed_800ms":["success",181]},"P041":{"adaptive_full":["success",1250],"fixed_800ms":["success",840]},"P042":{"adaptive_full":["success",819],"fixed_800ms":["success",679]},"P043":{"adaptive_full":["premature",-5319],"fixed_800ms":["premature",-5454]},"P044":{"adaptive_full":["success",109],"fixed_800ms":["premature",-586]},"P045":{"adaptive_full":["premature",-2672],"fixed_800ms":["premature",-2732]},"P046":{"adaptive_full":["premature",-3564],"fixed_800ms":["premature",-3699]},"P047":{"adaptive_full":["premature",-325],"fixed_800ms":["premature",-525]},"P048":{"adaptive_full":["premature",-989],"fixed_800ms":["premature",-934]},"P049":{"adaptive_full":["success",1404],"fixed_800ms":["success",624]},"P050":{"adaptive_full":["premature",-1419],"fixed_800ms":["premature",-1599]}}

const $ = selector => document.querySelector(selector)
const deck = $('.deck')
const listen = $('#listen')
const repeat = $('#loop')
const seek = $('#seek')
const timing = $('#timing')
const phraseButtons = [...document.querySelectorAll('.take-pick button')]
const cache = new Map()
let context
let phrase = phrases[0]
let position = 0
let replyStart, duration, bars, clockStart, animation, revision = 0
let playing = false
let sources = []
let replyBuffer, replySource

// Web Audio uses the same clock for the two recorded parts and the playhead.
function unlock() {
  context ??= new (window.AudioContext || window.webkitAudioContext)()
  return context.resume()
}

function audio(file) {
  if (!cache.has(file)) {
    const task = fetch(file).then(response => {
      if (!response.ok) throw Error('Recording unavailable')
      return response.arrayBuffer()
    }).then(bytes => context.decodeAudioData(bytes))
    cache.set(file, task)
    task.catch(() => cache.delete(file))
  }
  return cache.get(file)
}
function showError() {
  $('#error').textContent = 'Audio could not load. Check your connection and try again, or play the keyboard recording above.'
  $('#error').hidden = false
}
function updateButton() {
  listen.classList.toggle('playing', playing)
  listen.querySelector('b').textContent = playing ? 'Pause' : 'Play'
}
function drawPosition() {
  seek.value = position
  $('.cursor').style.left = 100 * (position / duration) + '%'
  for (const n of bars) {
    const active = playing && position >= n.time && position < n.end
    if (active !== n.active) {
      n.active = active
      n.element.classList.toggle('active', active)
    }
  }
}
function stopSources() {
  revision++
  cancelAnimationFrame(animation)
  for (const source of sources) { try {source.stop(); source.disconnect()} catch {} }
  sources = []
  replyBuffer = replySource = null
}
function schedule(clip, startTime) {
  if (position >= startTime + clip.duration) return
  const source = context.createBufferSource()
  source.buffer = clip
  source.connect(context.destination)
  const now = context.currentTime
  const target = clockStart + startTime
  source.start(Math.max(now, target), Math.max(0, now-target))
  sources.push(source)
  return source
}
function pause() {
  stopSources()
  playing = false
  updateButton()
  drawPosition()
}
function tick() {
  position = Math.min(duration, Math.max(0, context.currentTime - clockStart))
  if (position >= duration) {
    position = 0
    if (repeat.getAttribute('aria-pressed') === 'true') start()
    else pause()
    return
  }
  drawPosition()
  animation = requestAnimationFrame(tick)
}
async function start() {
  stopSources()
  const ticket = revision
  if (position >= duration - 0.005) position = 0
  playing = true
  updateButton()
  $('#error').hidden = true
  document.dispatchEvent(new CustomEvent('md:media', {detail: deck}))
  try {
    const [_, call, reply] = await Promise.all([
      unlock(), audio(`product/call${phrase.id}.mp3`), audio(`product/reply${phrase.id}.mp3`)
    ])
    if (ticket !== revision) return
    const now = context.currentTime + .018
    clockStart = now - position
    schedule(call, 0)
    replyBuffer = reply
    replySource = schedule(reply, replyStart)
    animation = requestAnimationFrame(tick)
  } catch {
    if (ticket !== revision) return
    pause()
    showError()
  }
}
function renderPhrase() {
  const offset = Number(timing.value)
  replyStart = phrase.callDuration + phrase.gap + offset / 1000
  duration = replyStart + phrase.replyDuration
  position = Math.min(position, duration)
  seek.max = duration
  $('#difference').value = offset ? `${offset > 0 ? '+' : '−'}${Math.abs(offset)} ms` : 'Original'
  timing.setAttribute('aria-valuetext', offset ? `${Math.abs(offset)} milliseconds ${offset < 0 ? 'earlier' : 'later'}` : 'Original timing')
  const lastNote = Math.max(...phrase.call.map(([t, pitch, span]) => t + span))
  const delta = replyStart + phrase.reply[0][0] - lastNote
  $('#spacing').textContent = `≈ ${Math.abs(delta).toFixed(2)} s ${delta < 0 ? 'overlap' : 'gap'}`
  $('.roll').style.setProperty('--second', 100 / duration + '%')
  const ruler = $('#ruler')
  ruler.replaceChildren()
  for (let t = 0; t < duration - .4; t++) {
    const mark = document.createElement('span')
    mark.style.left = 100 * t / duration + '%'
    mark.textContent = t + 's'
    ruler.append(mark)
  }
  const roll = $('#roll-notes')
  roll.replaceChildren()
  bars = ['call','reply'].flatMap(part => phrase[part].map(([onset,pitch,span]) => {
    const time = onset + (part === 'reply' ? replyStart : 0)
    const element = document.createElement('i')
    element.className = part
    element.style.left = time * 100 / duration + '%'
    element.style.width = span * 100 / duration + '%'
    element.style.top = (83 - pitch) * 100 / 26 + '%'
    roll.append(element)
    return { part, pitch, time, end: time+span, element, active:false }
  }))
  drawPosition()
}
// Moving the reply must not interrupt the player's recording or reset its clock.
function reschedule() {
  renderPhrase()
  if (!playing || !replyBuffer) return
  if (replySource) {
    replySource.stop()
    sources = sources.filter(s => s !== replySource)
  }
  replySource = schedule(replyBuffer, replyStart)
}
listen.addEventListener('click', () => playing ? pause() : start())
repeat.addEventListener('click', () => repeat.setAttribute('aria-pressed', String(repeat.getAttribute('aria-pressed') !== 'true')))
phraseButtons.forEach((button,i) => button.addEventListener('click', () => {
  phraseButtons.forEach(b => b.setAttribute('aria-pressed', String(b === button)))
  phrase = phrases[i]
  position = 0
  renderPhrase()
  start()
}))
seek.addEventListener('input', () => {
  position = Number(seek.value)
  drawPosition()
  if (playing) start()
})
timing.addEventListener('input', reschedule)
$('#reset').addEventListener('click', () => {
  timing.value = 0
  reschedule()
})
document.addEventListener('md:media', e => { if (e.detail !== deck) pause() })
window.addEventListener('pagehide', pause)

const experiment = $('.timing-study')
// Let both in-page links and shared URLs open the timing controls without starting audio.
function showExperiment() {
  experiment.open = true
}
for (const shortcut of document.querySelectorAll('a[href="#try-timing"]')) {
  shortcut.addEventListener('click', e => {
    if (!(e.metaKey || e.ctrlKey || e.altKey || e.shiftKey)) showExperiment()
  })
}
function followHash() {
  if (location.hash === '#try-timing') showExperiment()
}
followHash()
window.addEventListener('hashchange', followHash)
experiment.addEventListener('toggle', () => { if (!experiment.open) pause() })
// The animation is a recorded performance. A silent preview must never
// interrupt a demo playing above it or the timing experiment below it.
if ($("#exchange") && $(".exchange-controls")) {
const exchange = $('#exchange')
const motion = $('#motion')
const sound = $('#sound')
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
let userPaused = reduced.matches
let inView = !('IntersectionObserver' in window)
exchange.autoplay = false
exchange.controls = false
$('.exchange-controls').hidden = false

function showTransport() {
  motion.classList.toggle('playing', !exchange.paused)
  sound.classList.toggle('unmuted', !exchange.muted)
  motion.querySelector('span').textContent = exchange.paused ? 'Play' : 'Pause'
  sound.querySelector('span').textContent = exchange.muted ? 'Unmute' : 'Mute'
}
function playExchange() {
  if (!exchange.muted) document.dispatchEvent(new CustomEvent('md:media', { detail: exchange }))
  exchange.play().catch(showTransport)
}
function watchVisibility() {
  if (!inView || document.hidden) {
    exchange.pause()
    exchange.muted = true
  } else if (!userPaused) playExchange()
}
if ('IntersectionObserver' in window) {
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting
    watchVisibility()
  }).observe(exchange)
}
reduced.addEventListener?.('change', () => {
  userPaused = reduced.matches
  if (userPaused) exchange.pause()
  else watchVisibility()
})
motion.addEventListener('click', () => {
  userPaused = !exchange.paused
  if (userPaused) exchange.pause()
  else playExchange()
})
sound.addEventListener('click', () => {
  exchange.muted = !exchange.muted
  if (!exchange.muted) {
    userPaused = false
    playExchange()
  }
})
document.addEventListener('md:media', e => {
  if (e.detail !== exchange) { exchange.muted = true; exchange.pause() }
})
document.addEventListener('visibilitychange', watchVisibility)
for (const event of ['play', 'pause', 'volumechange']) exchange.addEventListener(event, showTransport)

exchange.addEventListener('error', () => {
  $('.exchange-controls').hidden = true
  const caption = $('#exchange-caption > span:last-child')
  if(caption) caption.textContent='This video could not load. Try the recorded piano excerpts below.'
})
watchVisibility()
showTransport()
}

renderPhrase()
deck.hidden = false

// Keep the same phrase in the same position when comparing the two detectors.
if ($(".results") && $("#points")) {
const methods = [...document.querySelectorAll('[data-method]')]
const ids = Object.keys(outcomes)
const labels = {premature:'Early', success:'In window', late:'Late'}
let method = 'adaptive_full'
let selected = ids.indexOf('A07')
const cells = ids.map((id,i) => {
  const button = document.createElement('button')
  button.type = 'button'
  button.tabIndex = -1
  button.addEventListener('pointerenter', e => { if (e.pointerType === 'mouse') inspect(i) })
  button.addEventListener('click', () => inspect(i))
  button.addEventListener('focus', () => inspect(i))
  button.addEventListener('keydown', e => {
    const columns = getComputedStyle($('#points')).gridTemplateColumns.split(' ').length
    const shift = {ArrowRight:1, ArrowLeft:-1, ArrowUp:-columns, ArrowDown:columns}[e.key]
    if (!shift) return
    e.preventDefault()
    cells[i+shift]?.focus({preventScroll:true})
  })
  $('#points').append(button)
  return button
})
function describe(id) {
  const [status, ms] = outcomes[id][method]
  const when = ms === 0 ? 'at release' : `${(Math.abs(ms)/1000).toFixed(3)} s ${ms < 0 ? 'before' : 'after'} release`
  return `${id} · ${labels[status]} · ${when}`
}
function inspect(i) {
  cells[selected].tabIndex = -1
  cells[selected].removeAttribute('aria-current')
  selected = i
  cells[i].tabIndex = 0
  cells[i].setAttribute('aria-current','true')
  $('#point-value').textContent = describe(ids[i])
}
function compare(next) {
  method = next
  methods.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.method === method)))
  const counts = {premature:0, success:0, late:0}
  cells.forEach((button,i) => {
    const status = outcomes[ids[i]][method][0]
    counts[status]++
    button.className = status
    button.setAttribute('aria-label', describe(ids[i]))
  })
  $('.counts').innerHTML = Object.entries(counts).map(([k,n]) => `<span class="${k}"><b>${n}</b>${labels[k]}</span>`).join('')
  inspect(selected)
}
methods.forEach(b => b.addEventListener('click', () => compare(b.dataset.method)))
compare(method)
$('.results').hidden = false
}

// Keep the original md:media convention, including the embedded guitar and keyboard recordings.
function stopOtherMedia(current) {
  for (const media of document.querySelectorAll('audio,video')) {
    if (media !== current && !media.paused) media.pause()
  }
}
document.addEventListener('md:media', e => stopOtherMedia(e.detail))
document.addEventListener('play', e => {
  const el = e.target
  if (!el || !el.matches?.('audio,video') || el.paused) return
  if (el.id==='exchange' && el.muted) {
    if (playing || [...document.querySelectorAll('audio,video')].some(other => other !== el && !other.paused)) el.pause()
    return
  }
  document.dispatchEvent(new CustomEvent('md:media', {detail:el}))
}, true)
window.addEventListener('pagehide', () => stopOtherMedia(null))
document.querySelectorAll('a[target="_blank"]').forEach(anchor => {
  anchor.addEventListener('click', () => document.dispatchEvent(new CustomEvent('md:media', {detail:anchor})))
})
const localVideo = $('#local-demo'), localLink = $('#show-recording')
if(localVideo && localLink) {
  const label=localLink.textContent
  localLink.addEventListener('click',e=>{
    if(e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return
    e.preventDefault()
    localVideo.hidden=!localVideo.hidden
    localLink.setAttribute('aria-expanded', String(!localVideo.hidden))
    localLink.textContent=localVideo.hidden?label:'Hide video'
    if(localVideo.hidden)localVideo.pause()
    else {localVideo.play().catch(()=>{});localVideo.scrollIntoView({block:'nearest'})}
  })
}

})();