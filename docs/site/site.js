{
const $ = id => document.getElementById(id);
const C = 5;
const draw = (svg, f) => new ResizeObserver(() => f(svg.clientWidth)).observe(svg);

// Comparison slider
const split = $('split');
const setSplit = () => $('compare').style.setProperty('--x', split.value + '%');
split.addEventListener('input', setSplit);
setSplit();

// Map. Kind, x and y at t = 0 in metres, heading in degrees, speed in m/s: copied from scene_main.txt.
// x runs along the street, y across it (negative is to the camera's right).
const EYE = [0, 0.1, 1.6];
const M = [
  ...[-2, 5.5, 14, 20.8, 32, 39, 47, 54, 70, 80].map(x => ['car', x, -6.5, 180, 4.5]),
  ...[58, 27, -7, -40].map(x => ['car', x, -4, 0, 4.5]),
  ...[9, -14, -38].map(x => ['cyc', x, -2.2, 0, 3.5]),
  ...[10, 37, 55].map(x => ['cyc', x, -8.25, 180, 3.5]),
  ['ped', 5.2, 0.82, 0, 1.4], ['ped', -6, 0.82, 0, 1.5], ['ped', -15, 0.82, 0, 1.4], ['ped', 6.6, -0.95, 182.5, 1.3],
  ['ped', 13.7, -0.285, 184.65, 1.4], ['ped', 17, -0.016, 184.65, 1.25], ['ped', 27, -0.3, 180, 1.4], ['ped', 36, -0.4, 180, 1.45],
  ['ped', 46, -0.5, 180, 1.4], ['ped', 10.5, -11.7, 180, 1.4], ['ped', 22, -11.75, 180, 1.45], ['ped', 34, -11.7, 180, 1.4],
  ['ped', 46, -11.7, 180, 1.4], ['ped', 58, -11.6, 180, 1.3], ['ped', 3, -12.65, 0, 1.35], ['ped', 9, -12.75, 0, 1.25],
  ['ped', -8, -12.6, 0, 1.4],
].map(([k, x, y, a, v]) => ({ k, x, y, u: v * Math.cos(a * Math.PI / 180), w: v * Math.sin(a * Math.PI / 180), v }));
const SIZE = { car: [4.2, 1.8], cyc: [1.7, 0.7], ped: [0.75, 0.75] };

// Where the body was when the light now reaching the eye left it, and its Doppler factor
const seen = (m, t) => {
  const r = [m.x + m.u * t - EYE[0], m.y + m.w * t - EYE[1], 0.9 - EYE[2]];
  const rv = r[0] * m.u + r[1] * m.w, q = C * C - m.v * m.v;
  const T = (-rv + Math.sqrt(rv * rv + q * (r[0] ** 2 + r[1] ** 2 + r[2] ** 2))) / q;
  const x = r[0] - m.u * T, y = r[1] - m.w * T;
  const D = Math.sqrt(1 - (m.v / C) ** 2) / (1 + (x * m.u + y * m.w) / (C * C * T));
  return { x: x + EYE[0], y: y + EYE[1], T, D };
};

const map = $('map'), clip = $('clip');
let place = () => {};
const time = () => (clip.currentTime || started) ? clip.currentTime : 7.5; // the poster is the frame at 7.5 s
let started = false;
draw(map, W => {
  const x0 = W < 600 ? -9 : -16, x1 = W < 600 ? 33 : 72, s = W / (x1 - x0), top = 3.2, bot = -14.4, H = (top - bot) * s;
  const X = x => (x - x0) * s, Y = y => (top - y) * s;
  const rect = (y1, y2, f) => `<rect x="0" y="${Y(y1)}" width="${W}" height="${(y1 - y2) * s}" fill="${f}"/>`;
  const wedge = [-24 + 37.5, -24 - 37.5].map(a => [X(200 * Math.cos(a * Math.PI / 180)), Y(0.1 + 200 * Math.sin(a * Math.PI / 180))]);
  map.setAttribute('viewBox', `0 0 ${W} ${H}`);
  map.style.height = H + 'px';
  map.innerHTML = rect(top, 2.1, '#761f34') + rect(2.1, -1.8, '#a9a6a0') + rect(-1.8, -10.9, '#55565b') + rect(-10.9, -14.2, '#a9a6a0') + rect(-14.2, bot, '#761f34')
    + `<line x1="0" x2="${W}" y1="${Y(-5.3)}" y2="${Y(-5.3)}" stroke="#fff" stroke-width="1.5" stroke-dasharray="${3 * s} ${3 * s}" opacity=".7"/>`
    + `<polygon points="${X(0)},${Y(0.1)} ${wedge.join(' ')}" fill="#fff" opacity=".16"/>`
    + M.map(m => {
      const [l, w] = SIZE[m.k], box = `x="${-l * s / 2}" y="${-w * s / 2}" width="${l * s}" height="${w * s}" rx="${Math.min(w * s / 2, m.k === 'car' ? 4 : 9)}"`;
      return `<g><line stroke="#fff" stroke-width="1" opacity=".45"/><rect ${box} fill="none" stroke="#f5c518" stroke-width="1.5" stroke-dasharray="4 2.5"/><rect ${box}/></g>`;
    }).join('')
    + `<circle cx="${X(0)}" cy="${Y(0.1)}" r="6" fill="#fff" stroke="#761f34" stroke-width="3"/><text x="${X(0) - 11}" y="${Y(0.1) + 5}" text-anchor="end" font-size="15" font-weight="700" fill="#1d1a1b">Viewer</text>`
    + `<path d="M${W - 14 - 10 * s} ${Y(-13)}v5h${10 * s}v-5" fill="none" stroke="#1d1a1b" stroke-width="2"/><text x="${W - 14 - 5 * s}" y="${Y(-13) - 1}" text-anchor="middle" font-size="14" font-weight="700" fill="#1d1a1b">10 m</text>`;
  const g = [...map.querySelectorAll('g')];
  place = () => {
    const t = time();
    $('clock').textContent = t.toFixed(1) + ' s';
    M.forEach((m, i) => {
      const [ln, real, ghost] = g[i].children, p = seen(m, t), a = [X(m.x + m.u * t), Y(m.y + m.w * t)], b = [X(p.x), Y(p.y)];
      real.setAttribute('transform', `translate(${a})`);
      ghost.setAttribute('transform', `translate(${b})`);
      ghost.setAttribute('fill', p.D > 1 ? '#a78bfa' : '#000');
      ['x1', 'y1', 'x2', 'y2'].forEach((k, j) => ln.setAttribute(k, [...a, ...b][j]));
    });
  };
  place();
});
const tick = () => { place(); if (!clip.paused) requestAnimationFrame(tick); };
clip.addEventListener('play', () => { started = true; tick(); });
clip.addEventListener('seeked', () => { started = true; place(); });

// Colour shift
const speed = $('speed'), shift = $('shift');
const PRE = [['Car approaching', 4.5], ['Cyclist approaching', 3.5], ['Walker approaching', 1.4], ['At rest', 0], ['Walker receding', -1.4], ['Cyclist receding', -3.5], ['Car receding', -4.5]];
$('presets').innerHTML = PRE.map(([n, v]) => `<button type="button" data-v="${v}">${n}</button>`).join('');
const num = x => x >= 1 ? x.toFixed(1) : x.toFixed(2);
const drawShift = () => {
  const W = shift.clientWidth, v = +speed.value, b = v / C, D = Math.sqrt((1 + b) / (1 - b));
  if (!W) return;
  const L0 = Math.log(0.06), L1 = Math.log(5), X = l => 8 + (Math.log(l) - L0) / (L1 - L0) * (W - 16), a = 0.4, z = 0.7;
  const H = 208, y1 = 34, y2 = 122, h = 30;
  shift.setAttribute('viewBox', `0 0 ${W} ${H}`);
  shift.style.height = H + 'px';
  const zone = (p, q, f, n) => `<rect x="${X(p)}" y="${y2}" width="${X(q) - X(p)}" height="${h}" fill="${f}"/><text x="${(X(p) + X(q)) / 2}" y="${y2 + h + 44}" text-anchor="middle" font-size="14" font-weight="600" fill="#4b535b">${n}</text>`;
  const ticks = [0.1, 0.2, 0.4, 0.7, 1, 2, 4].filter(l => W > 420 || (l !== 1 && l !== 0.2)).map(l => `<path d="M${X(l)} ${y2 + h}v7" stroke="#1b1f24"/><text x="${X(l)}" y="${y2 + h + 22}" text-anchor="middle" font-size="14" fill="#1b1f24">${l}</text>`).join('');
  shift.innerHTML = `<defs><linearGradient id="rb"><stop offset="0" stop-color="#5b21d6"/><stop offset=".25" stop-color="#1f6fff"/><stop offset=".45" stop-color="#12b76a"/><stop offset=".65" stop-color="#ffd21f"/><stop offset=".8" stop-color="#ff7a1a"/><stop offset="1" stop-color="#d3122a"/></linearGradient></defs>`
    + zone(0.06, a, '#cbbfe6', 'Ultraviolet') + zone(a, z, 'url(#rb)', '') + zone(z, 5, '#e6c3bf', 'Infrared')
    + `<polygon points="${X(a)},${y1 + h} ${X(z)},${y1 + h} ${X(z * D)},${y2} ${X(a * D)},${y2}" fill="#761f34" opacity=".18"/>`
    + ticks
    + `<rect x="${X(a)}" y="${y1}" width="${X(z) - X(a)}" height="${h}" fill="url(#rb)"/>`
    + `<text x="${X(a)}" y="22" font-size="15" font-weight="700" fill="#1d1a1b" text-anchor="middle">Visible light at the eye</text>`
    + `<rect x="${X(a * D)}" y="${y2 - 3}" width="${X(z * D) - X(a * D)}" height="${h + 6}" fill="none" stroke="#761f34" stroke-width="4"/>`
    + `<text x="8" y="${y2 - 10}" font-size="15" font-weight="700" fill="#1d1a1b"${X(a * D) < 130 ? ' display="none"' : ''}>Emitted by the object</text>`;
  $('speedtext').textContent = v === 0 ? '0 m/s' : `${Math.abs(v).toFixed(1)} m/s ${v > 0 ? 'towards the viewer' : 'away'} (${Math.round(Math.abs(b) * 100)}% of c)`;
  const f = D ** 4, br = f >= 1.05 ? `${f >= 10 ? Math.round(f) : f.toFixed(1)} times brighter` : `${1 / f >= 10 ? Math.round(1 / f) : (1 / f).toFixed(1)} times dimmer`;
  $('shifttext').textContent = v === 0 ? 'Nothing shifts. Light arrives exactly as it left the object.'
    : `Visible light left it at ${num(a * D)} to ${num(z * D)} µm. Counting all wavelengths together, it looks ${br} than it does to someone riding along.`;
  for (const p of $('presets').children) p.setAttribute('aria-pressed', +p.dataset.v === v);
};
speed.addEventListener('input', drawShift);
$('presets').addEventListener('click', e => { if (e.target.dataset.v) { speed.value = e.target.dataset.v; drawShift(); } });
draw(shift, drawShift);

// Apparent speeds, for something moving straight towards or away from the eye
$('bars').innerHTML = [['Car', 4.5], ['Cyclist', 3.5], ['Walker', 1.4]].map(([n, v]) => {
  const row = (k, x, c) => `<div class="row ${c}"><span>${k}</span><div><i style="width:calc((100% - 5em)*${x / 45})"></i>${x.toFixed(1)} m/s</div></div>`;
  return `<div><h3>${n}</h3>${row('Actual', v, '')}${row('Approaching', v / (1 - v / C), 'near')}${row('Receding', v / (1 + v / C), '')}</div>`;
}).join('');

// Lines of sight in uniform gravity: arcs of circles centred on the horizon, c²/g below the eye
const bend = $('bend');
draw(bend, W => {
  const E = C * C / 9.81, G = E - 1.6, s = W / 15.2, X = x => (x + 1.7) * s, top = 8.2, Y = z => (top - z) * s, H = (top + 0.9) * s;
  const fs = 14, tx = (x, z, t, a = 'start', f = '#1d1a1b', w = 400) => `<text x="${X(x)}" y="${Y(z)}" text-anchor="${a}" font-size="${fs}" font-weight="${w}" fill="${f}">${t}</text>`;
  const zs = G + 4, xs = 12, xc = (xs * xs + zs * zs - E * E) / (2 * xs), R = Math.hypot(xc, E), xg = Math.sqrt(E * E - G * G);
  bend.setAttribute('viewBox', `0 0 ${W} ${H}`);
  bend.style.height = H + 'px';
  bend.innerHTML = `<rect width="${W}" height="${Y(G)}" fill="#cfe3ee"/><rect y="${Y(G)}" width="${W}" height="${Y(0) - Y(G)}" fill="#a9a6a0"/><rect y="${Y(0)}" width="${W}" height="${H - Y(0)}" fill="#1d1a1b"/>`
    + `<rect x="${X(12)}" y="${Y(G + 6.6)}" width="${W - X(12)}" height="${6.6 * s}" fill="#8f3b2c"/><rect x="${X(12)}" y="${Y(G + 3)}" width="${W - X(12)}" height="${3 * s}" fill="#761f34"/><rect x="${X(12.4)}" y="${Y(G + 5)}" width="${0.9 * s}" height="${1.4 * s}" fill="#fff"/>`
    + `<path d="M${X(0)} ${Y(E)}A${E * s} ${E * s} 0 0 1 ${X(xg)} ${Y(G)}" fill="none" stroke="#761f34" stroke-width="4"/>`
    + `<path d="M${X(0)} ${Y(E)}A${R * s} ${R * s} 0 0 1 ${X(xs)} ${Y(zs)}" fill="none" stroke="#1f5f7a" stroke-width="4"/>`
    + `<circle cx="${X(-.25)}" cy="${Y(E)}" r="${.24 * s}" fill="#1d1a1b"/><path d="M${X(-.25)} ${Y(E - .3)}V${Y(G + .75)}M${X(-.25)} ${Y(G + .8)}L${X(-.5)} ${Y(G)}M${X(-.25)} ${Y(G + .8)}L${X(0)} ${Y(G)}" stroke="#1d1a1b" stroke-width="${.2 * s}" stroke-linecap="round"/>`
    + tx(2.75, G + .35, 'Looking level', 'start', '#761f34', 700) + tx(xc, R - 1.5, 'Looking 69° up', 'middle', '#1f5f7a', 700)
    + tx(5.5, -.6, 'Horizon: no light from below', 'middle', '#fff');
});
}
