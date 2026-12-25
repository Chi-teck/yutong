/*
 * The page: loads the bus and the hangar, draws them, and keeps the camera where it may be.
 *
 * The axes are those of glTF: X to the front of the bus, Y up, Z to its right side (Blender's Y with the sign changed).
 * Lengths are in metres and angles in radians.
 */
import {
  AddEquation, Box3, CustomBlending, FramebufferTexture, HalfFloatType, NeutralToneMapping,
  OneFactor, PerspectiveCamera, Ray, Scene, ShaderMaterial, Spherical, Vector2, Vector3,
  WebGLRenderer, WebGLRenderTarget,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { addBar, AROUND, BODY, getDistanceToWall, LOWEST, MIDDLE, MIRRORS } from './bar.js';
import { addHangar, createInnerSide, prepareBus } from './hangar.js';

/**
 * How near the camera comes to the point it zooms to.
 */
const NEAREST = 0.6;

/**
 * How far the camera can look up from its lowest place.
 */
const HIGHEST_LOOK = Math.PI / 6;

/**
 * The bus as plain boxes around the body and each mirror, and one box around all of it.
 */
const SOLIDS = [BODY, ...MIRRORS];
const WHOLE = SOLIDS.reduce((a, b) => a.clone().union(b));

/**
 * No place for the camera: the same boxes with some space around them.
 */
const CLOSED = [
  BODY.clone().expandByScalar(NEAREST * 0.9),
  ...MIRRORS.map((mirror) => mirror.clone().expandByScalar(0.25)),
];

/**
 * How many pictures of the standing bus are averaged, see `createAveraging`.
 */
const PICTURES = 24;

/**
 * Shows an error to the visitor in place of the loading message, and its cause in the console.
 */
function showFailure(text, cause) {
  const message = document.getElementById('message');
  message.textContent = text;
  message.setAttribute('role', 'alert');
  message.hidden = false;
  console.error(cause);
}

/**
 * The content of a file inside the page. The bus and the hangar are gzipped files written as base64 text, because a
 * page opened from the disk may not read other files. The text is removed to free its memory, so this works only once.
 */
async function unpack(name) {
  const holder = document.getElementById(name);
  const packedBytes = Uint8Array.from(atob(holder.textContent), (c) => c.charCodeAt(0));
  holder.remove();
  const stream = new Blob([packedBytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return await new Response(stream).arrayBuffer();
}

/**
 * The bus, ready for the scene.
 */
async function loadBus() {
  const gltf = await new GLTFLoader().parseAsync(await unpack('bus'), '');
  const panes = [];
  gltf.scene.traverse((part) => {
    if (!part.isMesh) {
      return;
    }
    prepareBus(part.material);
    if (part.material.name.startsWith('glass')) {
      panes.push(part);
    }
    if (part.material.name === 'clear_brake') {
      part.renderOrder = -0.5;     // it lies behind the rear window, so it comes before it
    }
  });
  for (const pane of panes) {
    pane.add(createInnerSide(pane));
  }
  return gltf.scene;
}

/**
 * How high the camera may be at a distance from the point it looks at. It stays below the lamps and the roof trusses,
 * and farther away also below the air ducts along the walls.
 */
function getHighestPlace(distance) {
  return Math.min(9, 8.2 + Math.max(0, AROUND - distance));
}

/**
 * How far the view may leave the middle of the bus: 1 up close, 0 from a distance.
 */
function getFreedom(distance) {
  return Math.min(1, 1.5 * Math.max(0, 1 - distance / AROUND));
}

/**
 * Lets the visitor look up to the roof by dragging on when the camera is at its lowest place. For the controls it then
 * goes on around the bus, below the floor; for everything else it stays where it is and only looks up. Zooming out
 * levels it again, by a fifth at a time at most, or the picture would jump.
 */
function allowLookingUp(camera, controls) {
  const { position } = camera;
  const { target } = controls;
  const updateControls = controls.update.bind(controls);
  controls.maxPolarAngle = LOWEST + HIGHEST_LOOK;
  controls.update = (...time) => {      // the controls call it too
    const back = camera.getWorldDirection(new Vector3()).negate();
    const distance = position.distanceTo(target);
    if (Math.acos(back.y) > LOWEST + 1e-6) {
      position.copy(target).addScaledVector(back, distance);
    }
    const hasChanged = updateControls(...time);
    const place = new Spherical().setFromVector3(position.clone().sub(target));
    if (place.phi > LOWEST) {
      if (place.radius > distance + 1e-6) {
        const kept = Math.max(0.8, getFreedom(place.radius) / getFreedom(distance) || 0);
        camera.rotateX((place.phi - LOWEST) * (kept - 1));
      }
      place.phi = LOWEST;
      position.setFromSpherical(place).add(target);
      camera.updateMatrixWorld();
    }
    return hasChanged;
  };
}

/**
 * Makes zooming in go to the point of the bus under the pointer, so that any detail can be seen up close; zooming out
 * brings the bus back to the middle. Returns the function to call before every picture. It also keeps the camera out of
 * the bus, the walls and the roof, but changes nothing while the camera is on its way to a view (`isFlying`).
 */
function followPointer(camera, controls, canvas) {
  const pointer = new Vector2();
  const last = { position: camera.position.clone(), target: controls.target.clone() };
  let wantedDistance = last.position.distanceTo(last.target);      // the one the visitor zoomed to
  let astray = 0;                  // how far a stopped flight left the target from where it may be

  /**
   * Puts the pointer into the middle of the events or touches.
   */
  function aimAt(points) {
    const x = points.reduce((sum, point) => sum + point.clientX, 0) / points.length;
    const y = points.reduce((sum, point) => sum + point.clientY, 0) / points.length;
    pointer.set((x / canvas.clientWidth) * 2 - 1, 1 - (y / canvas.clientHeight) * 2);
  }
  canvas.addEventListener('wheel', (e) => { aimAt([e]); }, { passive: true });
  // The middle button zooms too
  canvas.addEventListener('pointerdown', (e) => { aimAt([e]); });
  canvas.addEventListener('touchmove', (e) => { aimAt([...e.touches]); }, { passive: true });

  /**
   * The way from the target to the nearest place where it may be: up close anywhere on the bus, from a distance only
   * near its middle.
   */
  function getShiftToAllowed({ position, target }) {
    const freedom = getFreedom(position.distanceTo(target));
    const min = MIDDLE.clone().lerp(WHOLE.min, freedom);
    const max = MIDDLE.clone().lerp(WHOLE.max, freedom);
    return new Box3(min, max).clampPoint(target, new Vector3()).sub(target);
  }

  /**
   * The point of the bus under the pointer, seen from the last place of the camera, or nothing.
   */
  function findPointedPoint() {
    const direction = new Vector3(pointer.x, pointer.y, 0.5).unproject(camera)
      .sub(camera.position).normalize();
    const ray = new Ray(last.position, direction);
    const [nearestPoint] = SOLIDS.map((solid) => ray.intersectBox(solid, new Vector3()))
      .filter(Boolean)
      .sort((a, b) => a.distanceTo(last.position) - b.distanceTo(last.position));
    return nearestPoint;
  }

  return (isFlying) => {
    const { position } = camera;
    const { target } = controls;
    if (isFlying) {
      wantedDistance = position.distanceTo(target);
      astray = getShiftToAllowed({ position, target }).length();
      last.position.copy(position);
      last.target.copy(target);
      return;
    }

    const distanceBefore = last.position.distanceTo(last.target);
    let scale = position.distanceTo(target) / distanceBefore;
    const hasZoomed = Math.abs(scale - 1) > 1e-6;
    if (hasZoomed && scale < 1) {
      const point = findPointedPoint();
      if (point) {
        // Shrink the whole view around the point: it stays where it is on the screen
        scale = Math.min(1, Math.max(scale, NEAREST / last.position.distanceTo(point)));
        const away = position.clone().sub(target).setLength(distanceBefore * scale);
        target.lerpVectors(point, last.target, scale);
        position.copy(target).add(away);
      }
    }
    if (hasZoomed) {
      wantedDistance = position.distanceTo(target);
    }
    const back = position.clone().sub(target).normalize();
    position.copy(target).addScaledVector(back, wantedDistance);

    // After a stopped flight little by little, or the picture would jump
    const shift = getShiftToAllowed({ position, target });
    shift.setLength(Math.max(0, shift.length() - astray));
    astray *= 0.9;
    target.add(shift);
    position.add(shift);

    /*
     * Turning around a point near the surface could take the camera into the bus: move it back until it is outside. It
     * comes closer again as soon as there is room.
     */
    const findSolidAround = () => CLOSED.find((solid) => solid.containsPoint(position));
    for (let solid = findSolidAround(); solid; solid = findSolidAround()) {
      const { min, max } = solid;
      const exits = ['x', 'y', 'z'].filter((axis) => Math.abs(back[axis]) > 1e-6)
        .map((axis) => ((back[axis] > 0 ? max : min)[axis] - position[axis]) / back[axis]);
      position.addScaledVector(back, Math.min(...exits) + 1e-4);
    }

    // The camera slides along the walls and under the ducts
    const freeDistance = getDistanceToWall(target, back);
    if (position.distanceTo(target) > freeDistance) {
      position.copy(target).addScaledVector(back, freeDistance);
    }
    const top = getHighestPlace(position.distanceTo(target));
    if (position.y > top) {
      position.y = top;
      camera.lookAt(target);
    }
    last.position.copy(position);
    last.target.copy(target);
  };
}

/**
 * Number `i` of a row of numbers that are spread evenly between 0 and 1, however many of them are used (a van der
 * Corput sequence).
 */
function toSpreadNumber(i, base) {
  let value = 0;
  let share = 1 / base;
  for (let rest = i; rest > 0; rest = Math.floor(rest / base)) {
    value += share * (rest % base);
    share /= base;
  }
  return value;
}

/**
 * Makes the picture of the standing bus smooth. Gaps between panels are thinner than a pixel from a distance and break
 * into dashes. So the page draws the bus again and again, each time moved by a part of a pixel, and shows the average
 * of all these pictures.
 */
function createAveraging(renderer, camera, draw) {
  const createQuad = (fragmentShader, options) => new FullScreenQuad(new ShaderMaterial({
    uniforms: { picture: { value: null }, share: { value: 1 } },
    depthTest: false,
    depthWrite: false,
    ...options,
    fragmentShader,
    vertexShader: /* glsl */`
      varying vec2 at;
      void main() { at = uv; gl_Position = vec4(position.xy, 0., 1.); }`,
  }));
  const addingQuad = createQuad(/* glsl */`
    uniform sampler2D picture; varying vec2 at;
    void main() { gl_FragColor = vec4(texture2D(picture, at).rgb, 1.); }`, {
    blending: CustomBlending, blendEquation: AddEquation, blendSrc: OneFactor, blendDst: OneFactor,
  });
  const showingQuad = createQuad(/* glsl */`
    uniform sampler2D picture; uniform float share; varying vec2 at;
    void main() { gl_FragColor = vec4(texture2D(picture, at).rgb * share, 1.); }`);
  const sum = new WebGLRenderTarget(4, 4, { type: HalfFloatType, depthBuffer: false });
  let lastPicture = new FramebufferTexture(4, 4);
  let count = 0;
  return {
    /**
     * Forgets all pictures, for example because the bus has moved.
     */
    restart() {
      count = 0;
    },

    /**
     * Adds one more picture and shows the average. Whether there was one to add: false when there are enough.
     */
    addPicture() {
      if (count >= PICTURES) {
        return false;
      }
      const { width, height } = renderer.domElement;
      if (sum.width !== width || sum.height !== height) {
        sum.setSize(width, height);
        lastPicture.dispose();
        lastPicture = new FramebufferTexture(width, height);
      }
      count += 1;
      const x = toSpreadNumber(count, 2) - 0.5;
      const y = toSpreadNumber(count, 3) - 0.5;
      camera.setViewOffset(width, height, x, y, width, height);
      draw();
      camera.clearViewOffset();
      renderer.copyFramebufferToTexture(lastPicture);
      addingQuad.material.uniforms.picture.value = lastPicture;
      showingQuad.material.uniforms.picture.value = sum.texture;
      showingQuad.material.uniforms.share.value = 1 / count;
      renderer.autoClear = count === 1;
      renderer.setRenderTarget(sum);
      addingQuad.render(renderer);
      renderer.setRenderTarget(null);
      renderer.autoClear = true;
      showingQuad.render(renderer);
      return true;
    },
  };
}

/**
 * Loads everything and starts drawing. Errors that the visitor can do something about are shown here; it rejects on all
 * others.
 */
async function start() {
  const canvas = document.getElementById('view');
  let renderer;
  try {
    renderer = new WebGLRenderer({ canvas, antialias: true });
  } catch (error) {
    showFailure(
      'This browser cannot show the 3D model. '
        + 'Try another browser or turn on hardware acceleration.',
      error,
    );
    return;
  }
  /*
   * The graphics card was reset, for example after sleep. Not everything can be drawn again, so the page starts anew
   * when the card is back.
   */
  canvas.addEventListener('webglcontextlost', (e) => {
    showFailure('The graphics card is restarting. If the bus does not appear, reload the page.', e);
  });
  canvas.addEventListener('webglcontextrestored', () => { window.location.reload(); });
  renderer.toneMapping = NeutralToneMapping;      // keeps the blue of the bus as it is
  renderer.toneMappingExposure = 0.95;

  const scene = new Scene();
  const camera = new PerspectiveCamera(35, 1, 0.1, 200);
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.enableDamping = true;
  controls.minDistance = 0.1;
  controls.maxDistance = 25;       // the walls end the way earlier in most directions
  controls.target.copy(MIDDLE);
  allowLookingUp(camera, controls);

  let hangar;
  const draw = () => {
    hangar.beforeDraw(camera);
    renderer.render(scene, camera);
  };
  let hasMoved = true;
  let drawnPart = 1;               // the part of the pixels in a row that is drawn now
  let sharpness = 1;               // the same while the bus moves: less on slow graphics cards
  let pixelRatio;                  // of the pixels of the screen to those of the page

  /**
   * Fits the picture to the window, with only a part of the pixels in each row and column.
   */
  function resize(part = 1) {
    const width = window.innerWidth;
    const height = window.innerHeight;
    pixelRatio = window.devicePixelRatio;
    renderer.setPixelRatio(Math.min(pixelRatio, 2) * part);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    // A narrow window gets a wider view, or the bus would not fit between the walls
    camera.fov = Math.max(35, 2 * Math.atan(0.42 / camera.aspect) * (180 / Math.PI));
    camera.updateProjectionMatrix();
    const pixels = renderer.getDrawingBufferSize(new Vector2());
    hangar.resize(pixels.x, pixels.y);
    hasMoved = true;
  }

  try {
    const [bus, hangarBuffer] = await Promise.all([loadBus(), unpack('hangar')]);
    hangar = await addHangar(renderer, scene, hangarBuffer);
    scene.add(bus);
  } catch (error) {
    showFailure(
      window.DecompressionStream
        ? 'The bus could not be loaded. Reload the page.'
        : 'This browser is too old to show the bus. Update it or try another one.',
      error,
    );
    return;
  }
  resize();
  const bar = addBar(camera, controls, canvas);
  bar.begin();
  draw();
  window.addEventListener('resize', () => {
    resize(drawnPart);
    bar.onResize();
  });

  const updateCamera = followPointer(camera, controls, canvas);
  const averaging = createAveraging(renderer, camera, draw);
  const startedMs = performance.now();
  let updatedAtMs = startedMs;     // when the controls were updated last
  let drawnAtMs = 0;               // when the last picture was drawn, 0 if the bus did not move
  let slowPictures = 0;
  let paceMs = 0;                  // average time from picture to picture
  let fullPaceMs = 0;              // the same with all pixels
  // Fewer pixels do not help, for example when the browser saves the battery
  let isLimited = false;

  /**
   * Draws fewer pixels while the bus moves if the graphics card is too slow for all of them.
   */
  function adjustSharpness(pictureMs) {
    paceMs += (pictureMs - paceMs) * 0.2;
    // Fewer than 40 pictures a second
    slowPictures = pictureMs > 25 ? slowPictures + 1 : Math.max(0, slowPictures - 1);
    if (slowPictures <= 8 || isLimited) {
      return;
    }
    if (sharpness === 1) {
      fullPaceMs = paceMs;
    }
    if (sharpness > 0.5) {
      sharpness *= 0.8;
    } else if (paceMs > 0.8 * fullPaceMs) {
      sharpness = 1;
      isLimited = true;
    }
    slowPictures = 0;
  }

  // The controls also update themselves inside mouse and wheel events, so the result of update() is not enough here
  controls.addEventListener('change', () => { hasMoved = true; });
  // The page draws nothing in the background: that time says nothing about the graphics card
  document.addEventListener('visibilitychange', () => { drawnAtMs = 0; });
  renderer.setAnimationLoop(() => {
    const nowMs = performance.now();
    if (window.devicePixelRatio !== pixelRatio) {      // the window went to another screen
      resize(drawnPart);
    }
    const isFlying = bar.move();
    if (isFlying) {
      hasMoved = true;
    } else {
      const distance = camera.position.distanceTo(controls.target);
      const rise = getHighestPlace(distance) - controls.target.y;
      controls.minPolarAngle = Math.acos(Math.min(1, rise / distance));
      // At most a tenth of a second, as the page draws nothing while it is in the background
      controls.update(Math.min(0.1, (nowMs - updatedAtMs) / 1_000));
    }
    updatedAtMs = nowMs;

    /*
     * Some graphics drivers spoil the first pictures after loading (blocks in wrong colours), so the first second is
     * drawn again and again.
     */
    if (!hasMoved && nowMs - startedMs > 1_000) {
      drawnAtMs = 0;
      if (drawnPart !== 1) {
        drawnPart = 1;
        resize();
        hasMoved = false;
        averaging.restart();
      }
      averaging.addPicture();
      return;
    }
    if (drawnAtMs && nowMs - startedMs > 2_000) {
      adjustSharpness(nowMs - drawnAtMs);
    }
    drawnAtMs = nowMs;
    if (drawnPart !== sharpness) {
      drawnPart = sharpness;
      resize(sharpness);
    }
    hasMoved = false;
    updateCamera(isFlying);
    draw();
    averaging.restart();
  });
  document.getElementById('message').hidden = true;

  /**
   * Draws the finished average of the bus at once.
   */
  function drawStill() {
    averaging.restart();
    while (averaging.addPicture()) {
      // Every call adds one picture
    }
  }
  // Used by shoot.py to take pictures from the cameras of the photos and to time the drawing
  window.view = { renderer, scene, camera, controls, draw, drawStill, bar };
}

void start().catch((error) => {
  showFailure('The bus could not be shown. Reload the page.', error);
});
