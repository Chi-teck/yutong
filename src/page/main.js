import {
  AddEquation, Box3, CustomBlending, FramebufferTexture, HalfFloatType, NeutralToneMapping, OneFactor, PerspectiveCamera, Ray, Scene, ShaderMaterial, Spherical, Vector2, Vector3,
  WebGLRenderer, WebGLRenderTarget,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { addBar, AROUND, box, LOWEST, middle, mirrors, toWall } from './bar.js';
import { addHangar, innerSide, prepareBus } from './hangar.js';

const canvas = document.getElementById('view');
const message = document.getElementById('message');

function fail(text, error) {
  message.textContent = text;
  message.setAttribute('role', 'alert');
  message.hidden = false;
  console.error(error);
}

// The bus and the hangar are gzipped files written as base64 text, because a page opened from the disk may not read other files.
async function unpack(name) {
  const holder = document.getElementById(name);
  const packed = Uint8Array.from(atob(holder.textContent), (c) => c.charCodeAt(0));
  holder.remove();
  return new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

async function loadBus() {
  const gltf = await new GLTFLoader().parseAsync(await unpack('bus'), '');
  const panes = [];
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    prepareBus(o.material);
    if (o.material.name.startsWith('glass')) panes.push(o);
    if (o.material.name === 'clear_brake') o.renderOrder = -.5;      // it lies behind the rear window, so it comes before it
  });
  panes.forEach((o) => o.add(innerSide(o)));
  return gltf.scene;
}

// Zooming in goes to the point of the bus under the pointer, so that any detail can be seen up close; zooming out brings
// the bus back to the middle. Everything is worked out on plain boxes around the body and each mirror.
const NEAREST = 0.6;
const solids = [box, ...mirrors];
const whole = solids.reduce((a, b) => a.clone().union(b));
const closed = [box.clone().expandByScalar(NEAREST * 0.9), ...mirrors.map((m) => m.clone().expandByScalar(0.25))];      // no place for the camera
// The camera stays below the lamps and the roof trusses, and farther away also below the air ducts along the walls
const highest = (distance) => Math.min(9, 8.2 + Math.max(0, AROUND - distance));
// How far the view may leave the middle of the bus: 1 up close, 0 from a distance
const freedom = (distance) => Math.min(1, 1.5 * Math.max(0, 1 - distance / AROUND));

// Dragging on when the camera is at its lowest place turns it up to the roof. For the controls it then goes on around the bus, below the floor;
// for everything else it stays where it is and only looks up. Zooming out levels it again, by a fifth at a time at most, or the picture would jump
const HIGHEST_LOOK = Math.PI / 6;

function lookUp(camera, controls) {
  const { position } = camera;
  const { target } = controls;
  const update = controls.update.bind(controls);
  controls.maxPolarAngle = LOWEST + HIGHEST_LOOK;
  controls.update = (...time) => {      // the controls call it too
    const back = camera.getWorldDirection(new Vector3()).negate();
    const distance = position.distanceTo(target);
    if (Math.acos(back.y) > LOWEST + 1e-6) position.copy(target).addScaledVector(back, distance);
    const changed = update(...time);
    const place = new Spherical().setFromVector3(position.clone().sub(target));
    if (place.phi > LOWEST) {
      if (place.radius > distance + 1e-6) {
        const kept = Math.max(0.8, freedom(place.radius) / freedom(distance) || 0);
        camera.rotateX((place.phi - LOWEST) * (kept - 1));
      }
      place.phi = LOWEST;
      position.setFromSpherical(place).add(target);
      camera.updateMatrixWorld();
    }
    return changed;
  };
}

function followPointer(camera, controls, canvas) {
  const pointer = new Vector2();
  const last = { position: camera.position.clone(), target: controls.target.clone() };
  let wanted = last.position.distanceTo(last.target);      // the distance the visitor zoomed to
  let astray = 0;                  // how far a flight that was stopped on its way left the target from where it may be
  const aim = (points) => {
    const x = points.reduce((sum, p) => sum + p.clientX, 0) / points.length;
    const y = points.reduce((sum, p) => sum + p.clientY, 0) / points.length;
    pointer.set((x / canvas.clientWidth) * 2 - 1, 1 - (y / canvas.clientHeight) * 2);
  };
  canvas.addEventListener('wheel', (e) => aim([e]), { passive: true });
  canvas.addEventListener('pointerdown', (e) => aim([e]));      // the middle button zooms too
  canvas.addEventListener('touchmove', (e) => aim([...e.touches]), { passive: true });

  // From the target to the nearest place where it may be: up close anywhere on the bus, from a distance only near its middle
  function toAllowed({ position, target }) {
    const part = freedom(position.distanceTo(target));
    const allowed = new Box3(middle.clone().lerp(whole.min, part), middle.clone().lerp(whole.max, part));
    return allowed.clampPoint(target, new Vector3()).sub(target);
  }

  return (flying) => {
    const { position } = camera;
    const { target } = controls;
    if (flying) {
      wanted = position.distanceTo(target);
      astray = toAllowed({ position, target }).length();
      last.position.copy(position);
      last.target.copy(target);
      return;
    }
    const before = last.position.distanceTo(last.target);
    let scale = position.distanceTo(target) / before;
    const zoomed = Math.abs(scale - 1) > 1e-6;
    if (zoomed && scale < 1) {
      const direction = new Vector3(pointer.x, pointer.y, 0.5).unproject(camera).sub(position).normalize();
      const ray = new Ray(last.position, direction);
      const [point] = solids.map((solid) => ray.intersectBox(solid, new Vector3())).filter(Boolean)
        .sort((a, b) => a.distanceTo(last.position) - b.distanceTo(last.position));
      if (point) {
        // Shrink the whole view around the point: it stays where it is on the screen
        scale = Math.min(1, Math.max(scale, NEAREST / last.position.distanceTo(point)));
        const away = position.clone().sub(target).setLength(before * scale);
        target.lerpVectors(point, last.target, scale);
        position.copy(target).add(away);
      }
    }
    if (zoomed) wanted = position.distanceTo(target);
    const back = position.clone().sub(target).normalize();
    position.copy(target).addScaledVector(back, wanted);
    const shift = toAllowed({ position, target });
    shift.setLength(Math.max(0, shift.length() - astray));      // after a stopped flight little by little, or the picture would jump
    astray *= 0.9;
    target.add(shift);
    position.add(shift);
    // Turning around a point near the surface could take the camera into the bus: move it back until it is outside. It comes closer again as soon
    // as there is room
    for (let around; (around = closed.find((c) => c.containsPoint(position)));) {
      const exits = ['x', 'y', 'z'].filter((a) => Math.abs(back[a]) > 1e-6)
        .map((a) => ((back[a] > 0 ? around.max : around.min)[a] - position[a]) / back[a]);
      position.addScaledVector(back, Math.min(...exits) + 1e-4);
    }
    // The camera slides along the walls and under the ducts
    const free = toWall(target, back);
    if (position.distanceTo(target) > free) position.copy(target).addScaledVector(back, free);
    const top = highest(position.distanceTo(target));
    if (position.y > top) {
      position.y = top;
      camera.lookAt(target);
    }
    last.position.copy(position);
    last.target.copy(target);
  };
}

// Gaps between panels are thinner than a pixel from a distance and break into dashes. As soon as the bus stands still, the page draws it again
// and again, each time moved by a part of a pixel, and shows the average of all these pictures.
const PICTURES = 24;

function averaging(renderer, camera, draw) {
  const quad = (fragmentShader, options) => new FullScreenQuad(new ShaderMaterial({
    uniforms: { picture: { value: null }, share: { value: 1 } }, depthTest: false, depthWrite: false, ...options, fragmentShader,
    vertexShader: 'varying vec2 at; void main() { at = uv; gl_Position = vec4(position.xy, 0., 1.); }',
  }));
  const add = quad('uniform sampler2D picture; varying vec2 at; void main() { gl_FragColor = vec4(texture2D(picture, at).rgb, 1.); }',
    { blending: CustomBlending, blendEquation: AddEquation, blendSrc: OneFactor, blendDst: OneFactor });
  const show = quad('uniform sampler2D picture; uniform float share; varying vec2 at; void main() { gl_FragColor = vec4(texture2D(picture, at).rgb * share, 1.); }');
  const sum = new WebGLRenderTarget(4, 4, { type: HalfFloatType, depthBuffer: false });
  let last = new FramebufferTexture(4, 4);
  const part = (i, base) => { let value = 0; for (let f = 1 / base; i > 0; i = Math.floor(i / base), f /= base) value += f * (i % base); return value; };      // evenly spread between 0 and 1
  let count = 0;
  return {
    restart() { count = 0; },
    // Adds one more picture; false when there are enough
    next() {
      if (count >= PICTURES) return false;
      const { width, height } = renderer.domElement;
      if (sum.width !== width || sum.height !== height) {
        sum.setSize(width, height);
        last.dispose();
        last = new FramebufferTexture(width, height);
      }
      count += 1;
      camera.setViewOffset(width, height, part(count, 2) - 0.5, part(count, 3) - 0.5, width, height);
      draw();
      camera.clearViewOffset();
      renderer.copyFramebufferToTexture(last);
      add.material.uniforms.picture.value = last;
      show.material.uniforms.picture.value = sum.texture;
      show.material.uniforms.share.value = 1 / count;
      renderer.autoClear = count === 1;
      renderer.setRenderTarget(sum);
      add.render(renderer);
      renderer.setRenderTarget(null);
      renderer.autoClear = true;
      show.render(renderer);
      return true;
    },
  };
}

async function start() {
  let renderer;
  try {
    renderer = new WebGLRenderer({ canvas, antialias: true });
  } catch (error) {
    fail('This browser cannot show the 3D model. Try another browser or turn on hardware acceleration.', error);
    return;
  }
  // The graphics card was reset, for example after sleep. Not everything can be drawn again, so the page starts anew when the card is back
  canvas.addEventListener('webglcontextlost', (e) => fail('The graphics card is restarting. If the bus does not appear, reload the page.', e));
  canvas.addEventListener('webglcontextrestored', () => window.location.reload());
  renderer.toneMapping = NeutralToneMapping;      // keeps the blue of the bus as it is
  renderer.toneMappingExposure = 0.95;

  // glTF axes: X to the front of the bus, Y up, Z to the right side of the bus (Blender's Y with the sign changed).
  const scene = new Scene();
  const camera = new PerspectiveCamera(35, 1, 0.1, 200);
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.enableDamping = true;
  controls.minDistance = 0.1;
  controls.maxDistance = 25;         // the walls end the way earlier in most directions
  controls.target.copy(middle);
  lookUp(camera, controls);

  let hangar;
  const draw = () => {
    hangar.beforeDraw(camera);
    renderer.render(scene, camera);
  };
  let moved = true;
  let drawnPart = 1;
  let ratio;                         // of the pixels of the screen to those of the page
  let sharpness = 1;                 // slow graphics cards draw fewer pixels while the bus moves
  function resize(part = 1) {
    const width = window.innerWidth;
    const height = window.innerHeight;
    ratio = window.devicePixelRatio;
    renderer.setPixelRatio(Math.min(ratio, 2) * part);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    // A narrow window gets a wider view, or the bus would not fit between the walls
    camera.fov = Math.max(35, 2 * Math.atan(0.42 / camera.aspect) * (180 / Math.PI));
    camera.updateProjectionMatrix();
    const pixels = renderer.getDrawingBufferSize(new Vector2());
    hangar.resize(pixels.x, pixels.y);
    moved = true;
  }

  try {
    const [bus, walls] = await Promise.all([loadBus(), unpack('hangar')]);
    hangar = await addHangar(renderer, scene, walls);
    scene.add(bus);
  } catch (error) {
    fail(window.DecompressionStream ? 'The bus could not be loaded. Reload the page.' : 'This browser is too old to show the bus. Update it or try another one.', error);
    return;
  }
  resize();
  const bar = addBar(camera, controls, canvas);
  bar.begin();
  draw();
  window.addEventListener('resize', () => { resize(drawnPart); bar.resized(); });
  // The controls also update themselves inside mouse and wheel events, so the result of update() is not enough here.
  const follow = followPointer(camera, controls, canvas);
  // Some graphics drivers spoil the first pictures after loading (blocks in wrong colours), so the first second is drawn again and again
  const started = performance.now();
  const average = averaging(renderer, camera, draw);
  let before = 0;                    // time of the last picture, if the bus was moving
  let slow = 0;
  let pace = 0;                      // average time from picture to picture, in ms
  let fullPace = 0;                  // the same with all pixels
  let limited = false;               // fewer pixels do not help, for example when the browser saves the battery
  let turnedAt = started;
  controls.addEventListener('change', () => { moved = true; });
  renderer.setAnimationLoop(() => {
    const now = performance.now();
    if (window.devicePixelRatio !== ratio) resize(drawnPart);      // the window went to another screen
    const flying = bar.move();
    if (flying) moved = true;
    else {
      const away = camera.position.distanceTo(controls.target);
      controls.minPolarAngle = Math.acos(Math.min(1, (highest(away) - controls.target.y) / away));
      controls.update(Math.min(0.1, (now - turnedAt) / 1000));      // the page draws nothing while it is in the background
    }
    turnedAt = now;
    if (!moved && now - started > 1000) {
      before = 0;
      if (drawnPart !== 1) { drawnPart = 1; resize(); moved = false; average.restart(); }
      average.next();
      return;
    }
    if (before && now - started > 2000) {
      pace += (now - before - pace) * 0.2;
      slow = now - before > 25 ? slow + 1 : Math.max(0, slow - 1);      // fewer than 40 pictures a second
    }
    if (slow > 8 && !limited) {
      if (sharpness === 1) fullPace = pace;
      if (sharpness > 0.5) sharpness *= 0.8;
      else if (pace > 0.8 * fullPace) {
        sharpness = 1;
        limited = true;
      }
      slow = 0;
    }
    before = now;
    if (drawnPart !== sharpness) { drawnPart = sharpness; resize(sharpness); }
    moved = false;
    follow(flying);
    draw();
    average.restart();
  });
  message.hidden = true;

  // Used by shoot.py to take pictures from the cameras of the photos and to time the drawing.
  const still = () => { average.restart(); while (average.next()); };
  window.view = { renderer, scene, camera, controls, draw, still, bar };
}

start();
