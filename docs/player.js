const $ = id => document.getElementById(id);
const video = $('clip'), range = $('seek'), style = $('style'), play = $('play');
const scenes = [...$('scenes').querySelectorAll('button')];
let scene = scenes[0].dataset.id;
let auto = !matchMedia('(prefers-reduced-motion: reduce)').matches;
let target = null;
const compact = matchMedia('(max-width:650px)');
const stack = document.createElement('canvas');
stack.width = 960;
stack.height = 1620;
stack.setAttribute('aria-hidden','true');
$('film').append(stack);
const ctx = stack.getContext('2d');
function drawStack() {
  if (!compact.matches || document.fullscreenElement || video.readyState < 2) return;
  for (let i=0; i<3; i++) ctx.drawImage(video, i*960,0,960,540,0,i*540,960,540);
}
compact.addEventListener('change',drawStack);
document.addEventListener('fullscreenchange',drawStack);
video.addEventListener('loadeddata',drawStack);
video.addEventListener('loadstart',()=>ctx.clearRect(0,0,960,1620));
stack.onclick = toggle;
const num = n => String(n).padStart(2, '0');
function showFrame() {
  drawStack();
  const n = Math.min(40, Math.floor(video.currentTime * 16 + 0.0001));
  range.value = n;
  range.style.setProperty('--at', n * 2.5 + '%');
  $('time').value = 'F' + num(n) + ' / 40';
}
function seek(n) {
  video.pause();
  auto = false;
  target = n;
  if (video.readyState >= 1) {
    video.currentTime = (n + 0.05) / 16;
    target = null;
    showFrame();
  }
}
function start() {
  video.play().catch(() => { if (video.paused) reflect(); });
}
function reflect() {
  const label = video.paused ? 'Play' : 'Pause';
  play.title = label;
  play.setAttribute('aria-label', label);
  play.querySelector('path').setAttribute('d',video.paused ? 'M6 3v18l15-9z' : 'M5 3h5v18H5zM14 3h5v18h-5z');
}
function toggle() {
  auto = video.paused;
  if (auto) start(); else video.pause();
}
function select(id, frame = null) {
  scene = id;
  target = frame;
  if (frame !== null) auto = false;
  const name = 'media/' + scene + '-' + style.value;
  scenes.forEach(b => b.setAttribute('aria-pressed', b.dataset.id === scene));
  $('info').textContent = 'ReCo-Bench · ' + scene + ' · 41 frames · 16 fps';
  $('error').hidden = true;
  $('save').href = name + '.mp4';
  video.poster = name + '.jpg';
  video.src = name + '.mp4';
  video.load();
  if (auto) start();
}
video.controls = false;
$('controls').hidden = false;
video.addEventListener('loadedmetadata', () => {
  if (target !== null) seek(target);
});
video.addEventListener('error', () => { $('error').hidden = false; });
video.addEventListener('play', reflect);
video.addEventListener('pause', reflect);
video.addEventListener('timeupdate', showFrame);
video.addEventListener('seeked', showFrame);
video.addEventListener('playing', () => {
  const tick = () => {
    showFrame();
    if (!video.paused) requestAnimationFrame(tick);
  };
  tick();
});
range.oninput = () => seek(range.valueAsNumber);
play.onclick = video.onclick = toggle;
style.onchange = () => select(scene);
scenes.forEach(b => b.onclick = () => select(b.dataset.id));
$('strip').querySelectorAll('button').forEach(b => b.onclick = () => {
  style.value = 'Ghibli';
  select('3873059', Number(b.dataset.frame));
  $('demo').scrollIntoView({block:'center'});
});
const panel = $('screen');
if (!panel.requestFullscreen && !video.webkitEnterFullscreen) $('expand').hidden = true;
$('expand').onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else if (panel.requestFullscreen) panel.requestFullscreen();
  else video.webkitEnterFullscreen();
};
if (auto) start();

