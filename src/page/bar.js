/*
 * The bar with the buttons at the bottom: views of the bus, slow rotation, full screen, specification.
 *
 * It also holds the sizes of the bus and the free space around it, for everything that moves the camera. Lengths are in
 * metres and angles in radians, unless a name says otherwise.
 */
import { Box3, Cylindrical, MathUtils, Spherical, Vector3 } from 'three';
import { HALF_LENGTH, HALF_WIDTH } from './hangar.js';
import { addInfo } from './info.js';

/**
 * The middle of the bus with its mirrors, which stand out at the front.
 */
export const MIDDLE = new Vector3(0.23, 1.7, 0);

/**
 * The bus without the mirrors.
 */
export const BODY = new Box3(new Vector3(-6.15, 0, -1.27), new Vector3(6.15, 3.84, 1.27));

/**
 * One box for each mirror. Their arms reach back along the body and stand out from it by less than 20 cm, so they need
 * none.
 */
export const MIRRORS = [[1.22, 1.49], [-1.52, -1.23]].map(([from, to]) => (
  new Box3(new Vector3(6.09, 2.02, from), new Vector3(6.61, 2.79, to))
));

/**
 * The distance from the middle that is free in every direction; the side walls are the nearest.
 */
export const AROUND = 17.5;

/**
 * Where the camera stops above the floor: its angle around the bus, 0 is straight above.
 */
export const LOWEST = Math.PI / 2 - 0.02;

/**
 * Half the size of the hangar that is free of the things at the walls.
 */
const ROOM = { x: HALF_LENGTH - 1.5, z: HALF_WIDTH - 1.5 };

const CORNERS = [BODY, ...MIRRORS].flatMap(({ min, max }) => (
  [min.x, max.x].flatMap((x) => (
    [min.y, max.y].flatMap((y) => [min.z, max.z].map((z) => new Vector3(x, y, z)))
  ))
));

/**
 * Where the camera stands, seen from the middle of the bus. `turnDeg`: 0 is in front of it, 90 on its right side, where
 * the doors are; `riseDeg`: how far above the middle; `distance`: more if the bus would not fit into the window.
 */
const VIEWS = {
  first: { turnDeg: 30, riseDeg: 1.2, distance: 15.5 },
  // More from the front, for windows that are higher than wide
  firstNarrow: { turnDeg: 23.5, riseDeg: 2.1, distance: 16.6 },
  front: { turnDeg: 0, riseDeg: 1.2, distance: 11.5 },
  side: { turnDeg: 90, riseDeg: 1.2, distance: 12 },
  rear: { turnDeg: 180, riseDeg: 1.2, distance: 11.5 },
};
const TURNS_A_MINUTE = 1;

const HIDE_BAR_MS = 4_000;           // without use
const HIDE_HINT_MS = 9_000;          // after the page has opened

/**
 * How far the camera can go from the point `from` in the direction `back` before it comes too near to a wall.
 */
export function getDistanceToWall(from, back) {
  return Math.min(...['x', 'z'].map((axis) => (
    (ROOM[axis] - from[axis] * Math.sign(back[axis])) / Math.abs(back[axis])
  )));
}

/**
 * The same angle between -180 and 180 degrees, in radians.
 */
function toNearestAngle(angle) {
  return MathUtils.euclideanModulo(angle + Math.PI, 2 * Math.PI) - Math.PI;
}

/**
 * The point at the angles `phi` and `theta` around the middle of the bus.
 */
function toPointAround(phi, theta, distance) {
  return new Vector3().setFromSphericalCoords(distance, phi, theta).add(MIDDLE);
}

/**
 * Whether all of the bus is in the picture of the camera `probe`. The edges are given as parts of half the picture: 1
 * is its border, `lowest` is -1 at the lower one.
 */
function holdsBus(probe, edge, lowest) {
  probe.updateMatrixWorld();
  return CORNERS.every((corner) => {
    const { x, y } = corner.clone().project(probe);
    return Math.abs(x) < edge && y < edge && y > lowest;
  });
}

/**
 * The name of the view that the page starts with, for the present shape of the window.
 */
function getFirstView() {
  return window.innerWidth < window.innerHeight ? 'firstNarrow' : 'first';
}

/**
 * Shows the bar and makes its buttons and keys work. The page has to call the functions it returns: `begin` once,
 * `move` before every picture and `onResize` after the window has changed. The bar stays as long as the page, so its
 * listeners and timers are never removed.
 */
export function addBar(camera, controls, canvas) {
  const bar = document.getElementById('bar');
  const bottom = document.getElementById('bottom');
  const rotateButton = document.getElementById('rotate');
  const fullButton = document.getElementById('full');
  const factsButton = document.getElementById('facts');
  const hint = document.getElementById('hint');
  const viewButtons = [...bar.querySelectorAll('[data-view]')];
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  // A name from VIEWS, 'rotation', or nothing after the visitor moved the bus
  let chosenView;
  let flight;                      // the way of the camera to the chosen view
  let cameraBefore;                // the camera with the last size of the window

  /**
   * Puts the camera at a place and lets it look at the target.
   */
  function placeCamera(position, target) {
    camera.position.copy(position);
    controls.target.copy(target);
    camera.lookAt(target);
  }

  /**
   * The nearest distance from which the whole bus is in the window, above the bar and the hint.
   */
  function findDistance(phi, theta) {
    const bottomTop = bottom.getBoundingClientRect().top - 8;
    const lowest = 1 - (2 * bottomTop) / window.innerHeight;
    const probe = camera.clone();
    for (let distance = 8; distance < AROUND; distance += 0.1) {
      probe.position.copy(toPointAround(phi, theta, distance));
      probe.lookAt(MIDDLE);
      if (holdsBus(probe, 0.96, lowest)) {
        return distance;
      }
    }
    return AROUND;
  }

  /**
   * For a new size of the window after the visitor turned the bus by hand: if all of it was in the window, the camera
   * moves back until it is again.
   */
  function stepBack() {
    cameraBefore.position.copy(camera.position);
    cameraBefore.quaternion.copy(camera.quaternion);
    // A little more than the window, as the bus may still turn from the last push
    if (!holdsBus(cameraBefore, 1.02, -1.02)) {
      return;
    }
    const probe = camera.clone();
    const back = camera.position.clone().sub(controls.target);
    if (!holdsBus(probe, 1, -1)) {
      // Looking up to the roof it might not fit from any distance
      probe.lookAt(controls.target);
    }
    for (let distance = back.length(); distance < AROUND; distance += 0.02) {
      probe.position.copy(controls.target).add(back.setLength(distance));
      if (holdsBus(probe, 1, -1)) {
        break;
      }
    }
    camera.position.copy(probe.position);
    camera.quaternion.copy(probe.quaternion);
  }

  /**
   * Where the camera has to stand for a view; it looks at the middle of the bus from there.
   */
  function findStand(name) {
    if (name === 'rotation') {
      const away = camera.position.clone().sub(MIDDLE);
      const { phi, theta } = new Spherical().setFromVector3(away);
      const height = MathUtils.clamp(phi, 1.25, LOWEST);
      const turns = Array.from({ length: 12 }, (_, i) => (i * Math.PI) / 6);
      const distances = turns.map((turn) => findDistance(height, turn));
      return toPointAround(height, theta, Math.max(...distances));
    }
    const { turnDeg, riseDeg, distance } = VIEWS[name];
    const [phi, theta] = [90 - riseDeg, 90 - turnDeg].map(MathUtils.degToRad);
    return toPointAround(phi, theta, Math.max(distance, findDistance(phi, theta)));
  }

  /**
   * Starts the flight of the camera to the point `end`, from where it looks at the middle of the bus.
   */
  function flyTo(end) {
    const [from, to] = [camera.position, end]
      .map((point) => new Cylindrical().setFromVector3(point.clone().sub(MIDDLE)));
    // The camera may look up to the roof
    const look = new Spherical().setFromVector3(camera.getWorldDirection(new Vector3()).negate());
    const endLook = new Spherical().setFromVector3(end.clone().sub(MIDDLE));
    // How far the camera looks past the middle of the bus
    const aside = toNearestAngle(look.theta - from.theta);
    from.theta = to.theta + toNearestAngle(from.theta - to.theta);      // the shorter way round

    /**
     * The place after the part `done` of the way. The camera moves away from the bus first and goes around it later, or
     * it would cut a corner of the bus. `lead` is how much earlier, as a part of the way; at a half it goes around only
     * after it has moved away, which is always free.
     */
    function getPlace(lead, done) {
      const [away, around] = [done, done - lead]
        .map((part) => MathUtils.smootherstep(part / (1 - lead), 0, 1));
      const theta = MathUtils.lerp(from.theta, to.theta, around);
      const direction = new Vector3().setFromCylindricalCoords(1, theta, 0);
      const radius = MathUtils.lerp(from.radius, to.radius, away);
      const y = MathUtils.lerp(from.y, to.y, around);
      return new Cylindrical(Math.min(getDistanceToWall(MIDDLE, direction), radius), theta, y);
    }

    const toPoint = (place) => new Vector3().setFromCylindrical(place).add(MIDDLE);
    const space = 0.95 * Math.min(1, BODY.distanceToPoint(camera.position));
    const steps = Array.from({ length: 60 }, (_, i) => i / 60);
    const isBlocked = (lead) => steps
      .some((done) => BODY.distanceToPoint(toPoint(getPlace(lead, done))) < space);
    let lead = 0.1;
    while (lead < 0.5 && isBlocked(lead)) {
      lead = Math.min(0.5, lead + 0.05);
    }

    /**
     * Moves the camera to where it is after the part `done` of the way.
     */
    function goTo(done) {
      if (done === 1) {
        placeCamera(end, MIDDLE);
        return;
      }
      const place = getPlace(lead, done);
      const position = toPoint(place);
      const turned = MathUtils.smootherstep(done, 0, 1);
      const phi = MathUtils.lerp(look.phi, endLook.phi, turned);
      const theta = place.theta + aside * (1 - turned);
      const back = new Vector3().setFromSphericalCoords(1, Math.min(phi, LOWEST), theta);
      // It looks at the point of its line of sight that is closest to the middle
      const distance = Math.max(0.6, position.clone().sub(MIDDLE).dot(back));
      placeCamera(position, position.clone().addScaledVector(back, -distance));
      camera.rotateX(Math.max(0, phi - LOWEST));
    }

    const isThere = camera.position.distanceTo(end) < 0.01
      && Math.abs(look.phi - endLook.phi) < 0.01;
    const turnMs = (1_500 * Math.abs(from.theta - to.theta)) / Math.PI;
    const durationMs = reducedMotion.matches || isThere ? 0 : (1_400 + turnMs) * (0.9 + lead);
    flight = { goTo, startedMs: performance.now(), durationMs };
  }

  /**
   * Flies to a view or starts the rotation. Without a name it ends both, and the bus stays as it is.
   */
  function chooseView(name) {
    chosenView = name;
    hint.hidden = true;            // it would lie on the bus or its shadow in some views
    controls.autoRotate = false;
    flight = undefined;
    if (name) {
      flyTo(findStand(name));
    }
    for (const button of viewButtons) {
      button.setAttribute('aria-pressed', button.dataset.view === chosenView);
    }
    rotateButton.setAttribute('aria-pressed', chosenView === 'rotation');
  }

  const toggleInfo = addInfo();
  const onRotate = () => { chooseView(chosenView === 'rotation' ? undefined : 'rotation'); };
  const onFacts = () => {
    hint.hidden = true;
    toggleInfo();
  };
  const onFull = () => {
    if (!document.fullscreenEnabled) {
      return;
    }
    const change = document.fullscreenElement
      ? document.exitFullscreen()
      : document.documentElement.requestFullscreen();
    void change.catch(console.warn);
  };

  for (const button of viewButtons) {
    button.addEventListener('click', () => { chooseView(button.dataset.view); });
  }
  rotateButton.addEventListener('click', onRotate);
  fullButton.addEventListener('click', onFull);
  factsButton.addEventListener('click', (e) => {
    if (e.detail < 2) {            // a double click would open and close it
      onFacts();
    }
  });
  fullButton.hidden = !document.fullscreenEnabled;
  document.addEventListener('fullscreenchange', () => {      // the styles change the icon
    const name = document.fullscreenElement ? 'Exit full screen' : 'Full screen';
    fullButton.querySelector('b').textContent = name;
    fullButton.setAttribute('aria-label', name);
    fullButton.title = `${name} (F)`;
  });

  // A tap where the hidden bar is only brings it back
  let isPressOnBar = false;
  window.addEventListener('pointerdown', (e) => {
    isPressOnBar = bar.contains(e.target);
  }, { capture: true });
  bar.addEventListener('click', (e) => {
    if (e.detail && !isPressOnBar) {      // detail is 0 for the keyboard
      e.stopPropagation();
    }
  }, { capture: true });
  // The mouse must not leave the focus on a button, or the bar would stay after the next key
  bar.addEventListener('mousedown', (e) => { e.preventDefault(); });

  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.altKey || e.metaKey || e.repeat) {
      return;
    }
    const digitMatch = /^(?:Digit|Numpad)([123])$/u.exec(e.code);
    if (digitMatch) {
      chooseView(viewButtons[digitMatch[1] - 1].dataset.view);
    } else if (e.code === 'KeyR') {
      onRotate();
    } else if (e.code === 'KeyF') {
      onFull();
    } else if (e.code === 'KeyI') {
      onFacts();
    } else if (e.code === 'Escape') {
      toggleInfo(false);
    }
  });

  // Turning or zooming the bus by hand ends the view and the rotation; only touching it does not
  const presses = new Map();       // where each finger or the mouse went down
  const leaveView = () => {
    if (chosenView) {
      chooseView(undefined);
    }
  };
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 2) {          // the right button does nothing
      presses.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }
  });
  canvas.addEventListener('pointermove', (e) => {
    const press = presses.get(e.pointerId);
    if (press && Math.hypot(e.clientX - press.x, e.clientY - press.y) > 4) {
      leaveView();
    }
  });
  for (const type of ['pointerup', 'pointercancel']) {
    canvas.addEventListener(type, (e) => { presses.delete(e.pointerId); });
  }
  canvas.addEventListener('wheel', leaveView, { passive: true });

  let usedAtMs = performance.now();
  let isMouse = true;              // after a tap a button counts as hovered until the next one
  for (const type of ['pointermove', 'pointerdown', 'keydown', 'wheel']) {
    window.addEventListener(type, (e) => {
      usedAtMs = performance.now();
      if (e.pointerType) {
        isMouse = e.pointerType === 'mouse';
      }
      bar.classList.remove('idle');
    }, { passive: true });
  }
  setInterval(() => {
    const isHovered = isMouse && bar.matches(':hover');
    bar.classList.toggle('idle', performance.now() - usedAtMs > HIDE_BAR_MS && !isHovered);
  }, 500);

  controls.autoRotateSpeed = TURNS_A_MINUTE;
  bar.hidden = false;
  hint.hidden = false;
  setTimeout(() => { hint.classList.add('off'); }, HIDE_HINT_MS);

  return {
    /**
     * Moves the camera on its way to the chosen view. Whether it was on one.
     */
    move() {
      if (!flight) {
        return false;
      }
      const { goTo, startedMs, durationMs } = flight;
      const done = durationMs ? Math.min(1, (performance.now() - startedMs) / durationMs) : 1;
      // Without this the controls would finish the last push by hand after the way
      controls.enableDamping = false;
      controls.update();
      controls.enableDamping = true;
      goTo(done);
      if (done === 1) {
        flight = undefined;
        controls.autoRotate = chosenView === 'rotation';
      }
      return true;
    },

    /**
     * Puts the camera at the first view.
     */
    begin() {
      chosenView = getFirstView();
      placeCamera(findStand(chosenView), MIDDLE);
      cameraBefore = camera.clone();
    },

    /**
     * Makes the chosen view fit into the new size of the window too.
     */
    onResize() {
      if (!chosenView) {
        stepBack();
        cameraBefore = camera.clone();
        return;
      }
      cameraBefore = camera.clone();
      if (chosenView.startsWith('first')) {
        chosenView = getFirstView();
      }
      const end = findStand(chosenView);
      if (flight) {
        flyTo(end);
      } else {
        flight = { goTo: () => { placeCamera(end, MIDDLE); }, startedMs: 0, durationMs: 0 };
      }
    },
  };
}
