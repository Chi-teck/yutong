// The bar with the buttons at the bottom: views of the bus, slow rotation, full screen, specification.
import { Box3, Cylindrical, MathUtils, Spherical, Vector3 } from 'three';
import { HALF_LENGTH, HALF_WIDTH } from './hangar.js';
import { addInfo } from './info.js';

export const middle = new Vector3(0.23, 1.7, 0);      // of the bus with its mirrors, which stand out at the front
export const box = new Box3(new Vector3(-6.15, 0, -1.27), new Vector3(6.15, 3.84, 1.27));      // the bus without the mirrors
// One box for each mirror. Their arms reach back along the body and stand out from it by less than 20 cm, so they need none
export const mirrors = [[1.22, 1.49], [-1.52, -1.23]].map(([from, to]) => new Box3(new Vector3(6.09, 2.02, from), new Vector3(6.61, 2.79, to)));
export const AROUND = 17.5;       // metres from the middle that are free in every direction; the side walls are the nearest
export const LOWEST = Math.PI / 2 - 0.02;      // where the camera stops above the floor: its angle around the bus, 0 is straight above
const room = { x: HALF_LENGTH - 1.5, z: HALF_WIDTH - 1.5 };      // free of the things at the walls
// How far the camera can go from a point in a direction before it comes too near to a wall
export const toWall = (from, back) => Math.min(...['x', 'z'].map((a) => (room[a] - from[a] * Math.sign(back[a])) / Math.abs(back[a])));
const corners = [box, ...mirrors].flatMap(({ min, max }) => [min.x, max.x].flatMap((x) => [min.y, max.y].flatMap((y) => [min.z, max.z].map((z) => new Vector3(x, y, z)))));

// Where the camera stands, seen from the middle of the bus. turn: 0 is in front of it, 90 on its right side, where the doors are; rise: how far
// above the middle; both in degrees. distance: in metres, more if the bus would not fit into the window
const VIEWS = {
  first: { turn: 30, rise: 1.2, distance: 15.5 },
  firstNarrow: { turn: 23.5, rise: 2.1, distance: 16.6 },      // more from the front, for windows that are higher than wide
  front: { turn: 0, rise: 1.2, distance: 11.5 },
  side: { turn: 90, rise: 1.2, distance: 12 },
  rear: { turn: 180, rise: 1.2, distance: 11.5 },
};
const TURNS_A_MINUTE = 1;
const HIDE_AFTER = 4000;           // ms without use

const nearest = (angle) => MathUtils.euclideanModulo(angle + Math.PI, 2 * Math.PI) - Math.PI;      // the same angle between -180 and 180 degrees

export function addBar(camera, controls, canvas) {
  const bar = document.getElementById('bar');
  const bottom = document.getElementById('bottom');
  const rotate = document.getElementById('rotate');
  const full = document.getElementById('full');
  const facts = document.getElementById('facts');
  const hint = document.getElementById('hint');
  const views = [...bar.querySelectorAll('[data-view]')];
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
  let chosen;                      // a name from VIEWS, 'rotation', or nothing after the visitor moved the bus
  let flight;                      // the way of the camera to the chosen view
  let seen;                        // the camera with the last size of the window

  const stand = (phi, theta, distance) => new Vector3().setFromSphericalCoords(distance, phi, theta).add(middle);
  function put(position, target) {
    camera.position.copy(position);
    controls.target.copy(target);
    camera.lookAt(target);
  }

  function holdsBus(probe, edge, lowest) {
    probe.updateMatrixWorld();
    return corners.every((c) => { const { x, y } = c.clone().project(probe); return Math.abs(x) < edge && y < edge && y > lowest; });
  }

  // The nearest distance from which the whole bus is in the window, above the bar and the hint
  function fit(phi, theta) {
    const lowest = 1 - (2 * (bottom.getBoundingClientRect().top - 8)) / window.innerHeight;
    const probe = camera.clone();
    for (let distance = 8; distance < AROUND; distance += 0.1) {
      probe.position.copy(stand(phi, theta, distance));
      probe.lookAt(middle);
      if (holdsBus(probe, 0.96, lowest)) return distance;
    }
    return AROUND;
  }

  // After the visitor turned the bus by hand: if all of it was in the window, the camera moves back until it is again
  function stepBack() {
    seen.position.copy(camera.position);
    seen.quaternion.copy(camera.quaternion);
    if (!holdsBus(seen, 1.02, -1.02)) return;      // a little more, as the bus may still turn from the last push
    const probe = camera.clone();
    const back = camera.position.clone().sub(controls.target);
    if (!holdsBus(probe, 1, -1)) probe.lookAt(controls.target);      // looking up to the roof it might not fit from any distance
    for (let distance = back.length(); distance < AROUND; distance += 0.02) {
      probe.position.copy(controls.target).add(back.setLength(distance));
      if (holdsBus(probe, 1, -1)) break;
    }
    camera.position.copy(probe.position);
    camera.quaternion.copy(probe.quaternion);
  }

  // Where the camera has to stand; it looks at the middle of the bus from there
  function goal(name) {
    if (name === 'rotation') {
      const { phi, theta } = new Spherical().setFromVector3(camera.position.clone().sub(middle));
      const height = MathUtils.clamp(phi, 1.25, LOWEST);
      const turns = Array.from({ length: 12 }, (_, i) => fit(height, (i * Math.PI) / 6));
      return stand(height, theta, Math.max(...turns));
    }
    const { turn, rise, distance } = VIEWS[name];
    const [phi, theta] = [90 - rise, 90 - turn].map(MathUtils.degToRad);
    return stand(phi, theta, Math.max(distance, fit(phi, theta)));
  }

  function flyTo(end) {
    const [from, to] = [camera.position, end].map((p) => new Cylindrical().setFromVector3(p.clone().sub(middle)));
    const look = new Spherical().setFromVector3(camera.getWorldDirection(new Vector3()).negate());      // it may look up to the roof
    const endLook = new Spherical().setFromVector3(end.clone().sub(middle));
    const aside = nearest(look.theta - from.theta);              // how far the camera looks past the middle of the bus
    from.theta = to.theta + nearest(from.theta - to.theta);      // the shorter way round

    // The camera moves away from the bus first and goes around it later, or it would cut a corner of the bus. lead: how much earlier, as a part
    // of the way; at a half it goes around only after it has moved away, which is always free
    const at = (lead, k) => {
      const [away, around] = [k, k - lead].map((part) => MathUtils.smootherstep(part / (1 - lead), 0, 1));
      const theta = MathUtils.lerp(from.theta, to.theta, around);
      const free = toWall(middle, new Vector3().setFromCylindricalCoords(1, theta, 0));
      return new Cylindrical(Math.min(free, MathUtils.lerp(from.radius, to.radius, away)), theta, MathUtils.lerp(from.y, to.y, around));
    };
    const space = 0.95 * Math.min(1, box.distanceToPoint(camera.position));
    const point = (place) => new Vector3().setFromCylindrical(place).add(middle);
    const blocked = (lead) => Array.from({ length: 60 }, (_, i) => point(at(lead, i / 60))).some((p) => box.distanceToPoint(p) < space);
    let lead = 0.1;
    while (lead < 0.5 && blocked(lead)) lead = Math.min(0.5, lead + 0.05);

    const go = (k) => {
      if (k === 1) { put(end, middle); return; }
      const place = at(lead, k);
      const position = point(place);
      const turned = MathUtils.smootherstep(k, 0, 1);
      const phi = MathUtils.lerp(look.phi, endLook.phi, turned);
      const back = new Vector3().setFromSphericalCoords(1, Math.min(phi, LOWEST), place.theta + aside * (1 - turned));
      // It looks at the point of its line of sight that is closest to the middle
      const distance = Math.max(0.6, position.clone().sub(middle).dot(back));
      put(position, position.clone().addScaledVector(back, -distance));
      camera.rotateX(Math.max(0, phi - LOWEST));
    };
    const still = calm.matches || (camera.position.distanceTo(end) < 0.01 && Math.abs(look.phi - endLook.phi) < 0.01);
    flight = { go, started: performance.now(), time: still ? 0 : (1400 + (1500 * Math.abs(from.theta - to.theta)) / Math.PI) * (0.9 + lead) };
  }

  function choose(name) {
    chosen = name;
    hint.hidden = true;            // it would lie on the bus or its shadow in some views
    controls.autoRotate = false;
    flight = undefined;
    if (name) flyTo(goal(name));
    for (const view of views) view.setAttribute('aria-pressed', view.dataset.view === chosen);
    rotate.setAttribute('aria-pressed', chosen === 'rotation');
  }
  const onRotate = () => choose(chosen === 'rotation' ? undefined : 'rotation');
  const showInfo = addInfo();
  const onFacts = () => {
    hint.hidden = true;
    showInfo();
  };
  const onFull = () => {
    if (!document.fullscreenEnabled) return;
    (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(console.warn);
  };

  for (const view of views) view.addEventListener('click', () => choose(view.dataset.view));
  rotate.addEventListener('click', onRotate);
  full.addEventListener('click', onFull);
  facts.addEventListener('click', (e) => { if (e.detail < 2) onFacts(); });      // a double click would open and close it
  full.hidden = !document.fullscreenEnabled;
  document.addEventListener('fullscreenchange', () => {      // the styles change the icon
    const name = document.fullscreenElement ? 'Exit full screen' : 'Full screen';
    full.querySelector('b').textContent = name;
    full.setAttribute('aria-label', name);
    full.title = `${name} (F)`;
  });
  // A tap where the hidden bar is only brings it back
  let onBar = false;
  window.addEventListener('pointerdown', (e) => { onBar = bar.contains(e.target); }, { capture: true });
  bar.addEventListener('click', (e) => { if (e.detail && !onBar) e.stopPropagation(); }, { capture: true });      // detail is 0 for the keyboard
  // The mouse must not leave the focus on a button, or the bar would stay after the next key
  bar.addEventListener('mousedown', (e) => e.preventDefault());
  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.altKey || e.metaKey || e.repeat) return;
    const digit = /^(?:Digit|Numpad)([123])$/.exec(e.code);
    if (digit) choose(views[digit[1] - 1].dataset.view);
    if (e.code === 'KeyR') onRotate();
    if (e.code === 'KeyF') onFull();
    if (e.code === 'KeyI') onFacts();
    if (e.code === 'Escape') showInfo(false);
  });

  // Turning or zooming the bus by hand ends the view and the rotation; only touching it does not
  const pressed = new Map();
  const letGo = () => { if (chosen) choose(undefined); };
  canvas.addEventListener('pointerdown', (e) => { if (e.button !== 2) pressed.set(e.pointerId, [e.clientX, e.clientY]); });      // the right button does nothing
  canvas.addEventListener('pointermove', (e) => {
    const from = pressed.get(e.pointerId);
    if (from && Math.hypot(e.clientX - from[0], e.clientY - from[1]) > 4) letGo();
  });
  for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, (e) => pressed.delete(e.pointerId));
  canvas.addEventListener('wheel', letGo, { passive: true });

  let usedAt = performance.now();
  let mouse = true;                // after a tap a button counts as hovered until the next one
  for (const type of ['pointermove', 'pointerdown', 'keydown', 'wheel']) {
    window.addEventListener(type, (e) => {
      usedAt = performance.now();
      if (e.pointerType) mouse = e.pointerType === 'mouse';
      bar.classList.remove('idle');
    }, { passive: true });
  }
  setInterval(() => bar.classList.toggle('idle', performance.now() - usedAt > HIDE_AFTER && !(mouse && bar.matches(':hover'))), 500);

  controls.autoRotateSpeed = TURNS_A_MINUTE;
  bar.hidden = false;
  hint.hidden = false;
  setTimeout(() => hint.classList.add('off'), 9000);
  const first = () => (window.innerWidth < window.innerHeight ? 'firstNarrow' : 'first');
  return {
    // Moves the camera on its way; false when it is not on one
    move() {
      if (!flight) return false;
      const { go, started, time } = flight;
      const k = time ? Math.min(1, (performance.now() - started) / time) : 1;
      // Without this the controls would finish the last push by hand after the way
      controls.enableDamping = false;
      controls.update();
      controls.enableDamping = true;
      go(k);
      if (k === 1) {
        flight = undefined;
        controls.autoRotate = chosen === 'rotation';
      }
      return true;
    },
    begin() { chosen = first(); put(goal(chosen), middle); seen = camera.clone(); },
    // The window has a new size: the chosen view must fit into it too
    resized() {
      if (!chosen) {
        stepBack();
        seen = camera.clone();
        return;
      }
      seen = camera.clone();
      if (chosen.startsWith('first')) chosen = first();
      if (flight) flyTo(goal(chosen));
      else {
        const end = goal(chosen);
        flight = { go: () => put(end, middle), started: 0, time: 0 };
      }
    },
  };
}
