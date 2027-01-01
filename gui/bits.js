// The bonsai drawn in ones and zeros: the landing page's tree, cell for cell, so the
// app and the site show the same one. When the tree changes there, copy WOOD, PADS and plan() here.
// It is a function in the app, which draws the tree in more than one place (an empty conversation,
// the first start, the model loading) and has to stop it again.
//
//   const tree = Bits.draw(host, { still: false, busy: false });   tree.stop();
//   Bits.icon()         the app's icon, made from the same tree
//
// `busy` makes the leaves flip faster, for the time the model is being loaded.

window.Bits = (() => {
  'use strict';
  const COLS = 44;        // characters across
  const ROWS = 23;        // lines
  const CELL_W = 0.6;     // a monospace character is about 0.6 of its height wide
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');

  // A small seeded random source, so the tree is the same every time.
  function seeded(seed) {
    return () => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Everything below is in "em": x runs 0 to COLS * CELL_W (26.4), y runs 0 to ROWS (23), top to bottom.
  // There is no pot: the trunk ends in a wide foot and roots.
  const MID = (COLS * CELL_W) / 2;

  // The trunk and branches: lines of points, each with the width of the wood at that point.
  const WOOD = [
    // trunk, from the ground up: a wide foot, a lean to the left, then back to the right
    [[MID, 23.2, 4.4], [MID, 21.8, 3.5], [MID - 0.8, 19.6, 3.0], [MID - 1.6, 17.4, 2.6], [MID - 1.8, 15.6, 2.4], [MID + 0.2, 13.2, 2.1], [MID + 1.4, 10.8, 1.8], [MID + 0.6, 8.2, 1.4], [MID + 0.2, 6.0, 1.1]],
    // roots spreading over the ground on both sides
    [[MID - 0.8, 21.6, 1.6], [MID - 2.6, 22.4, 1.3], [MID - 4.2, 22.9, 1.0]],
    [[MID + 0.8, 21.6, 1.6], [MID + 2.6, 22.4, 1.3], [MID + 4.2, 22.9, 1.0]],
    // low branch to the left
    [[MID - 1.6, 15.8, 1.4], [MID - 4.6, 14.5, 1.1], [MID - 7.6, 13.9, 0.9]],
    // branch to the right
    [[MID + 1.0, 12.0, 1.3], [MID + 4.4, 10.8, 1.0], [MID + 7.4, 10.3, 0.8]],
    // short branch up into the left of the crown
    [[MID + 1.0, 9.6, 1.0], [MID - 2.6, 8.1, 0.9], [MID - 5.0, 7.5, 0.7]],
    // a twig low on the right
    [[MID - 0.4, 14.6, 1.0], [MID + 3.2, 15.3, 0.8], [MID + 5.4, 15.5, 0.6]],
  ];

  // Foliage pads: ovals with a flattened underside, drawn back to front.
  const PADS = [
    { cx: MID + 6.0, cy: 14.6, rx: 3.3, ry: 1.7 },   // low right, small
    { cx: MID - 7.6, cy: 12.5, rx: 5.0, ry: 2.7 },   // low left
    { cx: MID + 7.2, cy: 9.0, rx: 5.1, ry: 2.8 },    // right
    { cx: MID - 5.2, cy: 6.4, rx: 4.7, ry: 2.6 },    // upper left
    { cx: MID + 0.8, cy: 4.4, rx: 7.0, ry: 3.8 },    // crown
  ];

  function distanceToWood(x, y, line) {
    let best = Infinity, width = 0, side = 0;
    for (let i = 0; i < line.length - 1; i++) {
      const [ax, ay, aw] = line[i];
      const [bx, by, bw] = line[i + 1];
      const dx = bx - ax, dy = by - ay;
      const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)));
      const d = Math.hypot(x - (ax + t * dx), y - (ay + t * dy));
      if (d < best) { best = d; width = aw + t * (bw - aw); side = x - (ax + t * dx); }   // left of the line's middle is negative
    }
    return [best, width, side];
  }

  // Decide what each cell is: rows of { kind, at, bit } or null, where `at` is when the cell appears (ms).
  function plan() {
    const random = seeded(11);
    const grid = [];
    const base = [MID, ROWS];
    for (let r = 0; r < ROWS; r++) {
      const row = [];
      const y = r + 0.5;
      for (let c = 0; c < COLS; c++) {
        const x = (c + 0.5) * CELL_W;
        let cell = null;
        // wood
        for (const line of WOOD) {
          const [d, width, side] = distanceToWood(x, y, line);
          if (d < width / 2) {
            const shaded = side > width * 0.1 && random() < 0.85;      // the right of each limb is in shadow
            cell = { kind: shaded ? 'w2' : 'w1', at: 200 + (ROWS - y) * 56 };
          }
        }
        // leaves over the wood
        for (const pad of PADS) {
          const nx = (x - pad.cx) / pad.rx, ny = (y - pad.cy) / pad.ry;
          const angle = Math.atan2(ny, nx);
          const edge = 1 + 0.1 * Math.sin(3 * angle + pad.cx) + 0.07 * Math.sin(7 * angle + pad.cy * 2);
          const d = Math.hypot(nx, ny) / edge;
          if (d >= 1 || ny > 0.6) continue;                       // outside, or below the flat underside
          if (d > 0.9 && random() < 0.15) continue;               // a slightly ragged rim
          const light = ny + nx * 0.25 + (random() - 0.5) * 0.5;  // lit from the upper left
          const kind = light < -0.42 ? 'l1' : light < 0.12 ? 'l2' : 'l3';
          cell = { kind, at: 900 + Math.hypot(x - base[0], y - base[1]) * 44 + random() * 260, leaf: true };
        }
        row.push(cell);
      }
      grid.push(row);
    }
    // Tidy the rows so none reads as a glitch: close one-character holes between leaves, drop a leaf
    // that stands alone, then give every cell its bit.
    for (const row of grid) {
      for (let c = 1; c < COLS - 1; c++) {
        if (!row[c] && row[c - 1] && row[c - 1].leaf && row[c + 1] && row[c + 1].leaf) row[c] = { ...row[c - 1] };
      }
      for (let c = 0; c < COLS; c++) {
        if (row[c] && row[c].leaf && !row[c - 1] && !row[c + 1]) row[c] = null;
      }
      for (const cell of row) if (cell) cell.bit = random() < 0.5 ? '0' : '1';
    }
    return grid;
  }

  function draw(host, options = {}) {
    const grid = plan();
    const leaves = [];
    const still = options.still || reduced.matches;
    host.textContent = '';
    host.style.setProperty('--cols', COLS);
    host.style.setProperty('--rows', ROWS);
    host.setAttribute('role', 'img');
    host.setAttribute('aria-label', 'A bonsai tree drawn in ones and zeros');

    for (const row of grid) {
      let gap = '';
      for (const cell of row) {
        if (!cell) { gap += ' '; continue; }
        if (gap) host.append(gap);
        gap = '';
        const s = document.createElement('span');
        s.className = cell.kind;
        s.textContent = cell.bit;
        if (still) s.style.animation = 'none';
        else s.style.animationDelay = `${Math.round(cell.at)}ms`;
        if (cell.leaf) leaves.push(s);
        host.append(s);
      }
      host.append('\n');
    }
    if (still) return { stop() {} };

    // Once grown, the leaves keep changing: a few bits flip at a time and glow as they do.
    const flip = (s) => {
      const bright = getComputedStyle(host).getPropertyValue('--bit-glow').trim() || 'currentColor';
      s.textContent = s.textContent === '0' ? '1' : '0';
      s.animate([{ color: bright, textShadow: `0 0 6px ${bright}` }, {}], { duration: 900, easing: 'ease-out' });
    };
    const timer = setInterval(() => {
      if (document.hidden || !host.isConnected) return;
      for (let i = 0; i < (options.busy ? 7 : 3); i++) flip(leaves[Math.floor(Math.random() * leaves.length)]);
    }, options.busy ? 110 : 160);
    // The pointer rustles the leaves it passes over.
    const rustle = (e) => {
      const s = e.target;
      if (!(s instanceof HTMLElement) || !leaves.includes(s) || s.dataset.busy) return;
      s.dataset.busy = '1';
      setTimeout(() => delete s.dataset.busy, 500);
      flip(s);
    };
    host.addEventListener('pointermove', rustle);
    return { stop() { clearInterval(timer); host.removeEventListener('pointermove', rustle); } };
  }

  // The small strip of bits that flips while the model works: bonsai's spinner.
  function ticker(host, width = 5) {
    const bits = Array.from({ length: width }, () => (Math.random() < 0.5 ? '0' : '1'));
    host.textContent = bits.join('');
    host.setAttribute('aria-hidden', 'true');
    if (reduced.matches) return { stop() {} };
    const timer = setInterval(() => {
      if (!host.isConnected) { clearInterval(timer); return; }
      const i = Math.floor(Math.random() * width);
      bits[i] = bits[i] === '0' ? '1' : '0';
      host.textContent = bits.join('');
    }, 120);
    return { stop() { clearInterval(timer); } };
  }

  // The app's icon: the same tree, one square for each em of it, on a dark tile. A character cell is
  // 0.6 em wide, so a square takes the cell under its middle. `tile: false` leaves the tile out.
  const ICON = {
    dark: { tile: ['#191919', '#0a0a0a'], l1: '#a3e07c', l2: '#8fce6a', l3: '#4f9e52', w1: '#d19a66', w2: '#9c6b3f' },
    light: { tile: ['#ffffff', '#ececea'], l1: '#63b84f', l2: '#3f9a45', l3: '#2b7a3d', w1: '#a06a1c', w2: '#7b4f12' },
  };
  function icon(options = {}) {
    const NS = 'http://www.w3.org/2000/svg';
    const make = (tag, attrs) => { const n = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); return n; };
    const colors = ICON[options.light ? 'light' : 'dark'];
    const grid = plan();
    const across = Math.round(COLS * CELL_W);          // 26 squares
    const cell = 26;
    const x0 = Math.round((1024 - across * cell) / 2) + 6, y0 = Math.round((1024 - ROWS * cell) / 2) + 4;
    const svg = make('svg', { xmlns: NS, viewBox: '0 0 1024 1024', role: 'img', 'aria-label': 'bonsai', 'shape-rendering': 'crispEdges' });
    if (options.tile !== false) {
      const id = `tile-${options.light ? 'l' : 'd'}`;
      const grad = make('linearGradient', { id, x1: '0', y1: '0', x2: '0', y2: '1' });
      grad.append(make('stop', { offset: '0', 'stop-color': colors.tile[0] }), make('stop', { offset: '1', 'stop-color': colors.tile[1] }));
      const defs = make('defs', {});
      defs.append(grad);
      // the shape and the margins of a Mac app's icon: an 824 square in a 1024 one
      svg.append(defs, make('rect', { x: '100', y: '100', width: '824', height: '824', rx: '185', fill: `url(#${id})`, 'shape-rendering': 'geometricPrecision' }));
    }
    for (let r = 0; r < ROWS; r++) {
      let start = 0, kind = null;
      for (let i = 0; i <= across; i++) {
        const c = i < across ? grid[r][Math.min(COLS - 1, Math.floor((i + 0.5) / CELL_W))] : null;
        const k = c ? c.kind : null;
        if (k !== kind) {
          if (kind) svg.append(make('rect', { x: String(x0 + start * cell), y: String(y0 + r * cell), width: String((i - start) * cell), height: String(cell), fill: colors[kind] }));
          start = i;
          kind = k;
        }
      }
    }
    return svg;
  }

  return { draw, ticker, icon, COLS, ROWS };
})();
