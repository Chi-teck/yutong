/*
 * The hangar: its light was worked out in advance (hangar.py), so walls, lamps and floor only show stored brightness.
 * The page adds what depends on the viewer: reflections of the hangar on the bus, a little shine on the walls and a
 * soft mirror image in the floor.
 *
 * The first part changes the shaders of three.js for the materials of the bus. This happens once, when the file is
 * loaded, and works for all materials that three.js makes later. The second part has the shaders of the hangar itself.
 */
import {
  BackSide, Box3, BufferAttribute, BufferGeometry, CubeCamera, CustomBlending, DataUtils,
  DepthTexture, FrontSide, Group, HalfFloatType, LinearFilter, LinearMipmapLinearFilter, Matrix4,
  Mesh, MeshBasicMaterial, OneFactor, OneMinusSrcColorFactor, PerspectiveCamera, PlaneGeometry,
  PMREMGenerator, RepeatWrapping, Scene, ShaderChunk, ShaderMaterial, Sphere, SrcAlphaFactor,
  SRGBColorSpace, TextureLoader, UnsignedIntType, Vector2, Vector3, Vector4, WebGLCubeRenderTarget,
  WebGLRenderTarget, ZeroFactor,
} from 'three';

/**
 * Half the size of the hangar in metres, the same numbers as in hangar.py.
 */
export const HALF_LENGTH = 24;
export const HALF_WIDTH = 19;

const CEILING = 10.2;              // where reflections of the roof seem to be
const PROBE_HEIGHT = 1.9;          // the reflections are taken from here, in the middle
const FLOOR_ALBEDO = 0.34;
const CUBE_PIXELS = 1024;          // size of the picture that everything reflects

/**
 * Light that is white in the pictures of floor and walls, the same number as in build.py.
 */
const BRIGHTEST = 1.8;

/**
 * Changes a part of the shaders of three.js. Throws if the text to replace is not there, as after an update of
 * three.js. An empty `from` puts the new text at the beginning.
 */
function patchChunk(chunk, from, to) {
  if (!ShaderChunk[chunk].includes(from)) {
    throw new Error(`three.js has changed: ${chunk}`);
  }
  ShaderChunk[chunk] = ShaderChunk[chunk].replace(from, to);
}

/*
 * The tone curve of three.js that keeps colours takes 4% of white away from every colour, just as much as paint and
 * glass reflect: the hangar would hardly show in them.
 */
patchChunk('tonemapping_pars_fragment', 'color -= offset;', 'color -= offset * .75;');

/**
 * Shader function: where a ray meets the hangar, seen from the place where the reflections were taken.
 */
const TO_HANGAR = /* glsl */`
  vec3 toHangar(vec3 from, vec3 ray) {
    vec3 far = max(
      (vec3(${HALF_LENGTH}., ${CEILING}, ${HALF_WIDTH}.) - from) / ray,
      (vec3(-${HALF_LENGTH}., 0., -${HALF_WIDTH}.) - from) / ray);
    return from + ray * max(min(min(far.x, far.y), far.z), 0.) - vec3(0., ${PROBE_HEIGHT}, 0.);
  }`;

/*
 * Reflections normally come from infinitely far away, and a flat side would show one single spot of the hangar. Here
 * the ray is followed to the walls, the floor and the ceiling first.
 */
patchChunk('envmap_physical_pars_fragment', '#ifdef USE_ENVMAP', `#ifdef USE_ENVMAP\n${TO_HANGAR}`);
patchChunk(
  'envmap_physical_pars_fragment',
  'vec4 envMapColor = textureLod( envMap, envMapRotation * reflectVec, '
    + 'roughnessToMip( roughness ) );',
  /* glsl */`
  vec3 at = cameraPosition
    - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition);
  vec3 spot = toHangar(at, reflectVec);
  float mip = roughnessToMip(roughness);
  vec4 envMapColor = textureLod(envMap, envMapRotation * spot, mip);
  // The upper rear corners bend so much that the skylights shrink to a web of small white lines: only the lamps stay as
  // they are, the rest is darker and mostly blurred
  #ifdef SHADES
    float corner = smoothstep(5., 5.6, -at.x) * smoothstep(2.9, 3.25, at.y)
      * smoothstep(.70, 1., abs(at.z));
    // Skylights are about 4, lamps more than 7
    vec3 calm = .45 * textureLod(envMap, envMapRotation * spot, mip + 4.).rgb
      + max(textureLod(envMap, envMapRotation * spot, mip + 1.2).rgb - 4.5, 0.);
    envMapColor.rgb = mix(envMapColor.rgb, calm,
      .9 * corner * (1. - smoothstep(5., 7., envMapColor.g)));
  #endif
  // The floor is polished and passes on some light of the walls and windows
  if (spot.y < -${PROBE_HEIGHT} + .01) {
    vec3 up = reflectVec * vec3(1., -1., 1.);
    float shine = .04 + .96 * pow(1. - up.y, 5.);
    envMapColor.rgb = mix(envMapColor.rgb,
      textureLod(envMap, envMapRotation * toHangar(spot + vec3(0., ${PROBE_HEIGHT}, 0.), up),
        max(mip, 1.6)).rgb,
      shine * .8);
  }
  // Paint and glass: the white walls laid a pale film over everything, so they reflect less than in reality, and
  // windows and lamps stand out
  #ifdef WAVES
    float light = max(envMapColor.g, 1e-4);
    envMapColor.rgb *= mix(.60, 1.5, smoothstep(.6, 2., light));
  #endif`,
);

// How open every point of the bus is to its surroundings, worked out in Blender (bus.py) and stored with the points
patchChunk('color_pars_vertex', '', /* glsl */`#ifdef USE_OPENNESS
  attribute float _open; varying float vOpen;
#endif
`);
patchChunk('color_vertex', '', /* glsl */`#ifdef USE_OPENNESS
  vOpen = _open;
#endif
`);
patchChunk('color_pars_fragment', '', /* glsl */`#ifdef USE_OPENNESS
  varying float vOpen;
#endif
`);
patchChunk(
  'aomap_fragment',
  '#ifdef USE_AOMAP',
  '#if defined(USE_AOMAP) || defined(USE_OPENNESS)',
);
patchChunk(
  'aomap_fragment',
  'float ambientOcclusion = ( texture2D( aoMap, vAoMapUv ).r - 1.0 ) * aoMapIntensity + 1.0;',
  /* glsl */`
  #ifdef USE_OPENNESS
    // It may leave this range at the edges of thin triangles
    float ambientOcclusion = clamp(vOpen * BRIGHTER, 0., 1.);
  #else
    float ambientOcclusion = ( texture2D( aoMap, vAoMapUv ).r - 1.0 ) * aoMapIntensity + 1.0;
  #endif`,
);

/*
 * Real clear coat in a light hangar would turn the blue milky at shallow angles and look flat from the side. A little
 * more reflection straight on and less at the edges looks closer to the photos.
 */
patchChunk(
  'lights_physical_fragment',
  'material.clearcoatF0 = vec3( 0.04 );',
  'material.clearcoatF0 = vec3(.075);',
);
patchChunk(
  'lights_physical_fragment',
  'material.clearcoatF90 = 1.0;',
  'material.clearcoatF90 = .62;',
);

/*
 * Metallic paint is brighter where it faces the viewer and deeper at an angle, and the lower panels get less light than
 * the upper ones. Without this the sides are one flat blue.
 */
patchChunk('lights_physical_fragment', 'material.diffuseColor = diffuseColor.rgb;', /* glsl */`
#ifdef SHADES
  {
    float high = (cameraPosition
      - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition)).y;
    diffuseColor.rgb *= mix(.88, 1.22, smoothstep(.2, 2.3, high))
      * mix(1. - SHADES, 1. + .3 * SHADES, saturate(dot(normal, normalize(vViewPosition))));
  }
#endif
// Silver paint: its flakes throw the light of the lamps back in a wide, soft glow that moves with the viewer, and
// glitter a little up close
#ifdef FLAKES
  {
    vec3 at = cameraPosition
      - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition);
    vec3 lamps = normalize((viewMatrix * vec4(vec3(11., 8., 0.) - at, 0.)).xyz);
    float glow = pow(saturate(dot(normal, normalize(lamps + normalize(vViewPosition)))), 8.);
    vec2 q = at.zy / .0007;
    float pixel = max(length(dFdx(q)), length(dFdy(q)));
    float glitter = fract(sin(dot(floor(q), vec2(12.9898, 78.233))) * 43758.5453) - .5;
    diffuseColor.rgb *= (.92 + FLAKES * glow) * mix(.80, 1.16, smoothstep(.70, 1.04, at.y))
      * (1. + .22 * glitter * (1. - smoothstep(.5, 1.6, pixel)));
  }
#endif
material.diffuseColor = diffuseColor.rgb;`);

// Large painted sheets and panes are never quite flat: their reflections bend a little. WAVES is the slope
patchChunk('clearcoat_normal_fragment_begin', '', /* glsl */`#ifdef WAVES
  {
    vec3 at = cameraPosition
      - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition);
    vec3 a = at * vec3(3.1, 4.3, 3.7),
      b = at.yzx * vec3(7.9, 6.1, 9.3) + sin(at.zxy * 2.3) * 1.7;
    vec3 bend = sin(a + 1.6 * sin(a.zxy * .63 + 1.3)) + .5 * sin(b + 2.1);
    // The round front stays smooth
    float sideways = smoothstep(.75, .97,
      abs(transformDirectionByInverseViewMatrix(normal, viewMatrix).z));
    vec3 turn = (viewMatrix * vec4(bend * WAVES * sideways, 0.)).xyz;
    nonPerturbedNormal = normalize(nonPerturbedNormal + turn);
    normal = normalize(normal + turn);
  }
#endif
`);

/*
 * A sheet full of small round holes, 5.4 mm apart, like the left grille at the rear. They are worked out for every
 * pixel: real holes would need millions of triangles and flicker from a distance, where these turn into an even tone.
 */
patchChunk('color_fragment', '#if defined( USE_COLOR', /* glsl */`
  float hole = 0.;
#ifdef HOLES
  {
    vec3 at = cameraPosition
      - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition);
    vec3 facing = abs(transformDirectionByInverseViewMatrix(normalize(vNormal), viewMatrix));
    vec2 q = (facing.x > facing.z ? at.zy : at.xy) / .0054, tile = vec2(1., 1.7320508);
    vec2 a = mod(q, tile) - tile * .5, b = mod(q + tile * .5, tile) - tile * .5;
    float middle = sqrt(min(dot(a, a), dot(b, b))),
      pixel = max(length(dFdx(q)), length(dFdy(q)));
    hole = mix(clamp((.36 - middle) / pixel + .5, 0., 1.), .47, smoothstep(.35, .9, pixel));
    diffuseColor.rgb *= 1. - .97 * hole;
  }
#endif
// Orange reflectors: small pyramids, each side in its own tone
#ifdef PRISMS
  {
    vec3 at = cameraPosition
      - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition);
    vec3 facing = abs(transformDirectionByInverseViewMatrix(normalize(vNormal), viewMatrix));
    vec2 on = facing.x > facing.z ? at.zy : at.xy,
      q = vec2(on.x + on.y, on.x - on.y) / .0052,
      c = fract(q) - .5;
    float pixel = max(length(dFdx(q)), length(dFdy(q)));
    float side = abs(c.x) > abs(c.y) ? (c.x > 0. ? 1.45 : .62) : (c.y > 0. ? 1.12 : .80);
    diffuseColor.rgb *= mix(side, 1., smoothstep(.15, .6, pixel));
  }
#endif
#if defined( USE_COLOR`);
patchChunk(
  'lights_physical_fragment',
  'material.clearcoat = clearcoat;',
  'material.clearcoat = clearcoat * (1. - hole);',
);

/*
 * See-through glass: what it reflects is added, and what is behind it gets darker by the tint and by the reflection.
 * The windscreen has a blue-green band at the top.
 */
patchChunk('dithering_fragment', '', /* glsl */`#if defined(GLASS) || defined(BORDER)
  // Lamps in clear glass: thin lines that do not hide the cab. The black border of a pane must mirror them the same way
  float bright = max(max(gl_FragColor.r, gl_FragColor.g), gl_FragColor.b);
  if (bright > .2) gl_FragColor.rgb *= (.2 + .32 * pow((bright - .2) / .8, 2.2)) / bright;
#endif
#ifdef GLASS
  gl_FragColor.a = GLASS
    * (1. - clamp(max(max(gl_FragColor.r, gl_FragColor.g), gl_FragColor.b), 0., 1.));
  #ifdef BAND
  {
    float high = (cameraPosition
      - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition)).y;
    float band = smoothstep(2.90, 3.12, high);
    gl_FragColor.rgb += vec3(.012, .085, .095) * band;
    gl_FragColor.a *= 1. - .45 * band;
  }
  #endif
#endif
`);

/**
 * How much of what is behind a pane shows through it, for every material of glass.
 */
const GLASS = { glass_clear: 0.76, glass_screen: 0.76, glass_dark: 0.60, glass_rear: 0.62 };

/**
 * How see-through materials are mixed with the picture behind them: always drawn after it, and only from their front.
 */
const SEE_THROUGH = {
  transparent: true,
  depthWrite: false,
  side: FrontSide,
  blending: CustomBlending,
  blendSrc: OneFactor,
};

/**
 * The inner side of a pane, which only darkens: the far side of the bus is seen through two panes. It is drawn before
 * all outer sides.
 */
export function createInnerSide(pane) {
  const { name } = pane.material;
  const tint = new Mesh(pane.geometry, new MeshBasicMaterial({
    color: 0,
    // The dark panes darken more than in reality, or the bright hangar behind the bus would outshine the seats
    opacity: name === 'glass_dark' ? 0.24 : GLASS[name],
    transparent: true,
    depthWrite: false,
    side: BackSide,
    blending: CustomBlending,
    blendSrc: ZeroFactor,
    blendDst: SrcAlphaFactor,
    blendSrcAlpha: ZeroFactor,
    blendDstAlpha: OneFactor,
  }));
  tint.renderOrder = -1;
  return tint;
}

/**
 * Turns on the changed shaders for a material of the bus. Its name decides what it gets.
 */
export function prepareBus(material) {
  const { name } = material;
  const defines = {
    ...material.defines,
    USE_OPENNESS: '',
    // The inside is lit more than in reality, so that it shows behind the glass
    BRIGHTER: name.startsWith('in_') ? '2.6' : '1.',
  };
  material.defines = defines;
  if (name.startsWith('paint')) {
    defines.WAVES = '.008';
    defines.SHADES = name.includes('blue') || name.includes('matt') ? '.36' : '.10';
  }
  if (name === 'paint_silver') {
    defines.FLAKES = '1.6';
  }
  if (name.endsWith('mesh')) {
    defines.HOLES = '';
  }
  if (name.endsWith('prism')) {
    defines.PRISMS = '';
  }
  if (name.startsWith('glass') || name === 'panel_black') {
    defines.WAVES = '.0016';
  }
  if (name === 'panel_black') {
    defines.BORDER = '';
  }
  if (name in GLASS) {
    defines.GLASS = GLASS[name].toFixed(2);
    if (name === 'glass_screen') {
      defines.BAND = '';
    }
    Object.assign(material, SEE_THROUGH, {
      blendDst: SrcAlphaFactor, blendSrcAlpha: ZeroFactor, blendDstAlpha: OneFactor,
    });
  }
  if (name.startsWith('clear')) {
    /*
     * Black and clear: what it reflects is laid over what is behind it. Mixed like a screen, because the picture
     * already holds screen values.
     */
    Object.assign(material, SEE_THROUGH, { blendDst: OneMinusSrcColorFactor });
  }
}

/**
 * Kinds of surfaces, in the order of KINDS in shapes.py: how much tone, dirt and shine they have, and how blurred the
 * shine is (0 is a mirror, 1 fully blurred).
 */
const KINDS = {
  plain: [0.08, 0.2, 0.025, 0.55],
  sheet: [0.05, 0.45, 0.05, 0.62],
  plinth: [0.13, 0.8, 0.045, 0.5],
  gate: [0.06, 0.6, 0.06, 0.4],
  steel: [0.07, 0.2, 0.05, 0.58],
  metal: [0.22, 0.4, 0.45, 0.45],
  rubber: [0.10, 0.5, 0.03, 0.6],
  hazard: [0.14, 0.9, 0.06, 0.4],
  pane: [0, 0, 0, 0],
  glow: [0, 0, 0, 0],
  spring: [0.1, 0.3, 0.25, 0.5],
  paint: [0.03, 0.15, 0.055, 0.56],
  chrome: [0.10, 0.1, 0.6, 0.22],
  plastic: [0.04, 0.1, 0.04, 0.4],
  wood: [0.05, 0.25, 0.035, 0.45],
  board: [0.03, 0.1, 0.05, 0.4],
  card: [0.07, 0.15, 0.01, 0.8],
  tread: [0.06, 0.25, 0.03, 0.6],
  worn: [0.07, 0.6, 0.055, 0.3],
};

/**
 * The number of each kind, as it is written in a shader.
 */
const KIND = Object.fromEntries(Object.keys(KINDS).map((name, i) => [name, `${i}.`]));

// Of the walls in their picture, as in hangar.py
const WALL_HEIGHTS = [11.25, 11.25, 12.75, 12.75];
const YARD = { LOW: -20, HIGH: 50, BRIGHTEST: 4 };      // the same numbers as in wallart.py
const PIECES = 20;                 // of the hangar, see piece() in hangar.py

/**
 * Unpacks the file of the hangar: the geometry of its pieces, and how much of the light of each wall comes from which
 * side.
 */
function readHangar(buffer) {
  // `counts`: the numbers of points and triangles of each piece
  const [points, triangles, ...counts] = new Uint32Array(buffer, 0, 2 + 2 * PIECES);
  const bytes = new Uint8Array(buffer);
  const directionsStart = 8 + 8 * PIECES;
  let offset = directionsStart + 48;

  /**
   * Puts together what columns() in hangar.py took apart: each column holds the differences from row to row, low bytes
   * first. A row of the result has `width` places, and those after the last column stay 0.
   */
  function takeColumns(Type, count, columns, width = 4) {
    const values = new Type(count * width);
    const size = Type.BYTES_PER_ELEMENT;
    for (let column = 0; column < columns; column += 1) {
      let value = 0;
      for (let i = 0; i < count; i += 1) {
        for (let k = 0; k < size; k += 1) {
          value += bytes[offset + k * count + i] << (8 * k);
        }
        value |= 0;
        values[i * width + column] = value;
      }
      offset += size * count;
    }
    return values;
  }

  // The order of these calls is the order in the file
  const position = new Float32Array(takeColumns(Int16Array, points, 3)).map((mm) => mm / 1_000);
  const normal = takeColumns(Int8Array, points, 3);
  const what = takeColumns(Uint8Array, points, 4);
  const colour = takeColumns(Uint8Array, points, 3);
  const stored = Float32Array.from(takeColumns(Uint16Array, points, 3), DataUtils.fromHalfFloat);
  const corners = takeColumns(Uint32Array, triangles * 3, 1, 1);
  const attributes = {
    position: new BufferAttribute(position, 4),
    normal: new BufferAttribute(normal, 4, true),
    what: new BufferAttribute(what, 4),
    colour: new BufferAttribute(colour, 4, true),
    stored: new BufferAttribute(stored, 4),
  };

  /*
   * The hall and the walls with their things are cut into pieces, so that those behind the camera are not drawn; all
   * share the same points.
   */
  let firstPoint = 0;
  let firstTriangle = 0;
  const pieces = Array.from({ length: PIECES }, (_, i) => {
    const endPoint = firstPoint + counts[2 * i];
    const endTriangle = firstTriangle + counts[2 * i + 1];
    const geometry = new BufferGeometry();
    for (const [name, attribute] of Object.entries(attributes)) {
      geometry.setAttribute(name, attribute);
    }
    geometry.setIndex(new BufferAttribute(corners.slice(firstTriangle * 3, endTriangle * 3), 1));
    const coordinates = position.subarray(firstPoint * 4, endPoint * 4).filter((_, k) => k % 4 < 3);
    const box = new Box3().setFromArray(coordinates);
    geometry.boundingSphere = box.getBoundingSphere(new Sphere());
    firstPoint = endPoint;
    firstTriangle = endTriangle;
    return geometry;
  });
  const byDirection = Array.from({ length: 4 }, (_, i) => (
    new Vector3(...new Float32Array(buffer, directionsStart + 12 * i, 3))
  ));
  return { pieces, byDirection };
}

const HANGAR_VERTEX = /* glsl */`
  attribute vec4 what, colour, stored;
  varying vec3 at, face, albedo, own; varying vec2 pattern; flat varying float kind, wall;
  void main() {
    at = position; pattern = what.zw / 255.; face = normal; albedo = colour.rgb * colour.rgb;
    own = stored.rgb; kind = what.x; wall = what.y;
    gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.);
  }`;

const HANGAR_FRAGMENT = /* glsl */`
  uniform sampler2D walls, surface, yard; uniform samplerCube around;
  uniform vec3 byDirection[4]; uniform vec4 kinds[${Object.keys(KINDS).length}];
  uniform float shine, blurred; uniform bool quick;
  varying vec3 at, face, albedo, own; varying vec2 pattern; flat varying float kind, wall;

  ${TO_HANGAR}
  bool is(float k) { return abs(kind - k) < .5; }
  // A groove, 0 outside and 1 in its middle, that turns into an even tone when it gets thinner than a pixel
  float groove(float x, float every, float wide, float pixel) {
    float d = abs(fract(x / every) - .5) * every, h = wide * .5;
    return clamp((h - abs(every * .5 - d)) / max(pixel, wide * .3) + .5, 0., 1.)
      * min(1., wide / pixel) * (1. - smoothstep(.12, .32, pixel / every));
  }

  void main() {
    vec3 n = normalize(face), look = at - cameraPosition;
    float far = length(look);
    look /= far;
    if (is(${KIND.glow})) gl_FragColor = vec4(own * albedo, 1.);
    else if (is(${KIND.pane})) {
      // The yard is so far away that only the direction counts; from far to the side the glass shows more of the hangar
      // (everything there is drawn at a third of its size, or a tree would fill the gate, so it is repeated three times
      // around; high up it is stretched, so that every window shows clouds)
      float high = degrees(asin(look.y)) * 3., turn = atan(look.z, look.x) / 2.0943951 + .575;
      if (high > 0.) high = 48. * (1. - exp(-high / 48.));
      vec2 uv = vec2(turn, (${YARD.HIGH}. - high) / ${YARD.HIGH - YARD.LOW}.);
      // No line where the picture meets itself
      vec2 dx = dFdx(uv), dy = dFdy(uv);
      dx.x -= round(dx.x); dy.x -= round(dy.x);
      vec3 out_ = pow(textureGrad(yard, uv, dx, dy).rgb, vec3(2.2)) * ${YARD.BRIGHTEST}.;
      vec2 q = abs(n.x) > .5 ? at.zy : at.xy;
      float dust = texture2D(surface, q / vec2(1.9, 2.6)).b - .5;
      // Dusty glass is a little milky
      out_ = mix(out_ * albedo, vec3(1.55, 1.6, 1.62), clamp(.06 + .10 * dust, 0., .2));
      vec3 up = reflect(look, n);
      float edge = .06 + .94 * pow(clamp(1. - abs(dot(look, n)), 0., 1.), 5.);
      gl_FragColor = vec4(
        mix(out_, textureLod(around, toHangar(at, up), 1.5).rgb, edge * shine), 1.);
      // For the picture that the bus reflects, the panes are brighter and plainer: with trees in them, the sides of the
      // bus looked dull
      if (shine < .5) gl_FragColor.rgb = mix(out_,
        own * (own.g > 3. ? 1. : mix(.45, 1.15, smoothstep(1.7, 3., at.y))), .75);
    } else {
      vec3 light = own;
      int w = int(wall + .5) - 1;
      if (w >= 0) {
        float high = w < 2 ? ${WALL_HEIGHTS[0]} : ${WALL_HEIGHTS[2]},
          below = w < 2 ? float(w) * ${WALL_HEIGHTS[0]}
            : ${2 * WALL_HEIGHTS[0]} + float(w - 2) * ${WALL_HEIGHTS[2]};
        vec2 uv = vec2((w < 2 ? at.x : -at.z) / ${2 * HALF_LENGTH}. + .5,
          (below + clamp(at.y, .015, high - .015)) / ${WALL_HEIGHTS.reduce((a, b) => a + b)}.);
        light = texture2D(walls, uv).rgb * ${BRIGHTEST};
      }
      // The blurred mirror image in the floor needs no details
      if (quick) { gl_FragColor = vec4(albedo * light, 1.); return; }
      vec4 k = kinds[int(kind + .5)];
      vec3 side = abs(n);
      // Place on the surface, metres
      vec2 q = side.y > .7 ? at.xz : side.x > side.z ? at.zy : at.xy;
      float pixel = max(length(fwidth(q)) * .7, 1e-4);
      vec3 fine = texture2D(surface, q / 2.7).rgb - .5,
        wide = texture2D(surface, q.yx / 7.9 + .31).rgb - .5;
      // Drawn out from top to bottom, like dirt that ran down
      float run = texture2D(surface, vec2(q.x / 1.7, q.y / 23.)).b
        + texture2D(surface, vec2(q.x / 4.3 + .4, q.y / 31.)).r - 1.;
      vec3 colour = albedo;
      float dark = 1.;
      vec3 bend = n;

      if (is(${KIND.hazard})) {
        float s = (at.y + (side.x > side.z ? at.z : at.x) * (side.x > side.z ? 1. : -1.)) / .20;
        float black = clamp((abs(fract(s) - .5) - .25) / max(fwidth(s), 1e-4) + .5, 0., 1.);
        colour = mix(colour, vec3(.012), black);
        // Paint knocked off
        colour = mix(colour, vec3(.20, .21, .22), smoothstep(.20, .32, fine.b + .5 * wide.g) * .8);
      } else if (is(${KIND.sheet})) {
        float line = groove(at.y, .1, .012, pixel);      // shallow lines rolled into the sheet
        bend = normalize(bend + vec3(0.,
          (groove(at.y - .004, .1, .010, pixel) - groove(at.y + .004, .1, .010, pixel))
            * .45 * step(side.y, .3),
          0.));
        dark -= .05 * line;
        run *= smoothstep(-.9, .4, fract(at.y * .999) - .5);
      } else if (is(${KIND.plinth})) {
        // Relief of the painted concrete, from the height in the green channel
        float e = max(pixel, .004) / 2.7;
        vec2 slope = vec2(
          texture2D(surface, q / 2.7 + vec2(e, 0.)).g,
          texture2D(surface, q / 2.7 + vec2(0., e)).g) - fine.g - .5;
        vec3 along = side.x > side.z ? vec3(0., 0., 1.) : vec3(1., 0., 0.);
        bend = normalize(bend - (along * slope.x + vec3(0., 1., 0.) * slope.y) * .3);
        float low = 1. - smoothstep(.1, .8, at.y + .5 * wide.b);
        // Scuffs, down to the concrete
        colour = mix(colour, vec3(.33, .34, .34),
          smoothstep(.22, .40, fine.b + .35 * wide.r + .12 * low) * .24 * low);
      } else if (is(${KIND.board})) {
        // Square holes, 38 mm apart
        vec2 c = abs(fract(q / .038) - .5) * .038;
        colour *= 1. - .85 * mix(clamp((.0055 - max(c.x, c.y)) / pixel + .5, 0., 1.), .084,
          smoothstep(.009, .022, pixel)) * step(side.y, .5);
      } else if (is(${KIND.wood})) {
        // Staves and grain along the wall that is next to it
        vec2 s = abs(at.z) > ${HALF_WIDTH - 1.2}
          ? vec2(at.x, side.y > .7 ? at.z : at.y)
          : vec2(at.z, side.y > .7 ? at.x : at.y);
        float stave = floor(s.y / .047),
          other = fract(sin(stave * 12.9898 + floor(s.x / .62 + fract(stave * .37)) * 78.233)
            * 43758.5453);
        float grain = texture2D(surface, vec2(s.x / 1.9 + stave * .31, s.y / .16)).r
          + texture2D(surface, vec2(s.x / .7, s.y / .05 + other)).b - 1.;
        colour *= 1. + .20 * (other - .5) * (1. - smoothstep(.02, .06, pixel)) + .34 * grain;
        // Stains of oil
        colour = mix(colour, colour * vec3(.50, .47, .45),
          smoothstep(.10, .34, wide.b + .4 * fine.g) * .55 * step(.7, side.y));
      } else if (is(${KIND.card})) {
        colour *= 1. - .05 * groove(q.x, .008, .003, pixel);
      } else if (is(${KIND.tread})) {
        // Four grooves around the tyre and cuts across it
        float across = pattern.x, turn = pattern.y * 52., thin = max(fwidth(across), 1e-4),
          thin2 = max(fwidth(turn), 1e-4), lines = 0.;
        for (int i = 0; i < 4; i++) lines = max(lines,
          clamp((.020 - abs(across - .20 - .20 * float(i))) / thin + .5, 0., 1.)
            * min(1., .04 / thin));
        float out_ = abs(across - .5), skew = out_ > .30 ? 0. : (across - .5) * 3.2;
        float cut = clamp(((out_ > .30 ? .17 : .07) - abs(fract(turn + skew) - .5)) / thin2 + .5,
          0., 1.) * (1. - smoothstep(.3, .9, thin2));
        colour *= 1. - .80 * max(lines, cut * step(.01, out_));
        colour *= 1.25;
      } else if (is(${KIND.worn})) {
        // Paint knocked off here and there, more of it near the floor
        colour = mix(colour, vec3(.16, .165, .17),
          smoothstep(.30, .40, fine.b + .45 * wide.g + .10 * (1. - smoothstep(.1, .7, at.y)))
            * .75);
      } else if (is(${KIND.spring})) {
        colour *= mix(1.,
          .25 + 1.5 * abs(fract((side.x > side.z ? at.z : at.x) / .012 + .5 * side.y) - .5),
          1. - smoothstep(.4, 1.2, pixel / .012));
      }

      float tone = 1. + k.x * (1.2 * fine.r + 1.4 * wide.r + .5 * fine.b);
      float dirt = k.y * ((1. - smoothstep(0., .55, at.y + .35 * wide.b)) * .42
        + clamp(run, 0., 1.) * .30 + clamp(wide.b, 0., 1.) * .10);
      colour = mix(colour * tone, vec3(.17, .165, .155), clamp(dirt, 0., .75) * step(at.y, 9.));

      if (w >= 0) {
        // Light from the front, from above or below, from the sides
        vec3 out2 = bend * bend, part = byDirection[w];
        light *= (w < 2 ? out2.z : out2.x) + out2.y * (bend.y > 0. ? part.x : part.y)
          + (w < 2 ? out2.x : out2.z) * part.z;
      }
      vec3 result = colour * light * dark;

      // Painted sheets shine a little, and they are never quite flat
      vec3 wave = sin(at.zxy * vec3(1.9, 2.3, 1.7) + 1.4 * sin(at.yzx * vec3(1.1, .9, 1.3) + 1.))
        * .005 + vec3(fine.g, fine.r, wide.g) * .02;
      vec3 turned = normalize(bend + wave * (1. - side));
      float edge = pow(1. - clamp(-dot(look, turned), 0., 1.), 5.);
      float power = k.z + (min(k.z * 4., .8) - k.z) * edge;
      vec3 ray = reflect(look, turned);
      // Round things mirror the whole hangar on a few pixels
      float shrunk = log2(max(length(fwidth(ray)) * 700., 1.));
      vec3 mirrored = textureLod(around, toHangar(at, ray),
        max(blurred * clamp(k.w + .5 * fine.b + .3 * dirt, .12, 1.),
          min(shrunk, blurred) * shine)).rgb;
      if (is(${KIND.metal}) || is(${KIND.chrome})) {
        result *= 1. - .6 * shine; mirrored *= colour * 1.6; power = k.z + .1;
      }
      result += mirrored * power * shine * (1. - .7 * clamp(dirt * 2., 0., 1.))
        * smoothstep(.0, .55, light.g);
      gl_FragColor = vec4(result, 1.);
    }
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

const FLOOR_VERTEX = /* glsl */`
  varying vec3 at; varying vec4 clip;
  void main() {
    at = (modelMatrix * vec4(position, 1.)).xyz;
    clip = projectionMatrix * viewMatrix * vec4(at, 1.);
    gl_Position = clip;
  }`;

const FLOOR_FRAGMENT = /* glsl */`
  uniform sampler2D light, detail, image, imageDepth;
  uniform vec2 imageSize; uniform vec2 nearFar; uniform float mirror, brightness, focal;
  varying vec3 at; varying vec4 clip;

  // 1 inside a painted line, with a soft border of one pixel
  float line(float distance, float halfWidth, float pixel) {
    return clamp((halfWidth - abs(distance)) / pixel + .5, 0., 1.)
      * min(1., 2. * halfWidth / pixel);
  }
  float frame(vec2 p, vec2 size, float halfWidth, float pixel) {
    vec2 d = abs(p) - size;
    return line(max(d.x, d.y), halfWidth, pixel);
  }
  float distanceTo(float depth) {
    return nearFar.x * nearFar.y / (nearFar.y - depth * (nearFar.y - nearFar.x));
  }

  void main() {
    vec2 p = at.xz;
    vec3 look = cameraPosition - at;
    float far = length(look);
    look /= far;
    vec2 pixels = fwidth(p);
    float pixel = max(max(pixels.x, pixels.y), 1e-4);
    vec3 fine = texture2D(detail, p / 4.).rgb, wide = texture2D(detail, p.yx / 17.3 + .37).rgb;
    float tone = 1. + (fine.r - .5) * .30 + (wide.r - .5) * .30;
    vec3 colour = vec3(.985, 1., 1.01) * ${FLOOR_ALBEDO} * tone;
    // Joints of the concrete slabs, and the lines around the parking place
    vec2 slab = abs(mod(p, 6.) - 3.);
    float joint = max(line(slab.x, .004, pixels.x), line(slab.y, .004, pixels.y));
    colour *= 1. - .55 * joint;
    float worn = smoothstep(.16, .42, fine.g + .35 * (wide.g - .5));
    float yellow = frame(p, vec2(7.6, 2.55), .06, pixel);
    float white = max(line(p.y - 9.3, .05, pixel), line(p.y + 9.3, .05, pixel))
      * step(abs(p.x), 21.);
    colour = mix(colour, vec3(.78, .47, .035), yellow * mix(.72, 1., worn));
    colour = mix(colour, vec3(.74), white * mix(.6, .95, worn));
    vec3 fallen = texture2D(light,
      vec2(p.x / ${2 * HALF_LENGTH}. + .5, .5 - p.y / ${2 * HALF_WIDTH}.)).rgb * ${BRIGHTEST};
    float open = clamp(fallen.g / 1.1, 0., 1.);
    // A darker border of the shadow, or the bus seems to float
    fallen *= mix(.45, 1., smoothstep(.55, 1., open));
    vec3 result = colour * fallen;

    if (mirror > 0.) {
      // The mirror image gets softer with the distance between the floor and the thing it shows
      vec2 uv = clip.xy / clip.w * vec2(.5, -.5) + .5;
      vec2 square = vec2(imageSize.y / imageSize.x, 1.);
      float here = distanceTo(gl_FragCoord.z), near = 0.;
      for (int i = 0; i < 16; i++) {
        float r = sqrt((float(i) + .5) / 16.), a = float(i) * 2.39996;
        near += 1. / 16. / distanceTo(
          texture2D(imageDepth, uv + vec2(cos(a), sin(a)) * square * r * .016).r);
      }
      // Sharp where the thing itself touches the floor, such as a tyre, whatever is next to it
      float own = 0.;
      for (int i = 0; i < 4; i++) own += .25 / distanceTo(
        texture2D(imageDepth, uv + (vec2(i & 1, i >> 1) - .5) * 1.5 / imageSize).r);
      float path = clamp(1. - here * max(near, own), 0., 1.);
      float rough = .0075 + .006 * (wide.b - .5) + .004 * (fine.b - .5);
      vec2 spread = vec2(1., clamp(.55 / max(look.y, .05), 1., 3.)) * rough * path * focal
        + .6 / imageSize.y;
      float lod = max(log2(spread.x * imageSize.y * .75), 0.);
      vec3 sum = vec3(0.);
      float total = 0.;
      for (int i = 0; i < 32; i++) {
        float r = sqrt((float(i) + .5) / 32.), a = float(i) * 2.39996;
        float w = exp(-2. * r * r);
        sum += w * min(textureLod(image,
          uv + vec2(cos(a), sin(a)) * square * r * spread * 1.6, lod).rgb, vec3(8.));
        total += w;
      }
      float shine = .04 + .96 * pow(1. - clamp(look.y, 0., 1.), 5.);
      shine *= .80 + .35 * (wide.b - .5) - .35 * joint;
      // The shadow under the bus also takes the shine away
      shine *= mix(.12, 1., smoothstep(.05, .95, fallen.g));
      result = mix(result, sum / total, clamp(shine * mirror, 0., 1.));
    }
    gl_FragColor = vec4(result * brightness, 1.);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

/**
 * A picture inside the page, as a texture.
 */
async function loadPicture(name) {
  return await new TextureLoader().loadAsync(document.getElementById(name).textContent);
}

/**
 * Puts the hangar into the scene and lets the bus reflect it. The page has to call the functions it returns: `resize`
 * after the size of the picture has changed and `beforeDraw` before every drawing.
 */
export async function addHangar(renderer, scene, buffer) {
  const [light, detail, walls, surface, yard] = await Promise.all(
    ['floor', 'detail', 'walls', 'surface', 'yard'].map((name) => loadPicture(name)),
  );
  light.colorSpace = SRGBColorSpace;
  walls.colorSpace = SRGBColorSpace;
  for (const texture of [light, walls, yard]) {
    texture.flipY = false;
  }
  for (const texture of [detail, surface, yard]) {
    texture.wrapS = RepeatWrapping;
  }
  for (const texture of [detail, surface]) {
    texture.wrapT = RepeatWrapping;
  }
  // Without smaller copies, in which the four walls would run into each other
  walls.minFilter = LinearFilter;
  walls.generateMipmaps = false;
  for (const texture of [light, detail, surface]) {
    texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  }

  const { pieces, byDirection } = readHangar(buffer);
  const hangarUniforms = {
    walls: { value: walls },
    surface: { value: surface },
    yard: { value: yard },
    around: { value: null },
    byDirection: { value: byDirection },
    kinds: { value: Object.values(KINDS).map((numbers) => new Vector4(...numbers)) },
    shine: { value: 0 },
    blurred: { value: 0 },
    quick: { value: false },
  };
  const hangarMaterial = new ShaderMaterial({
    uniforms: hangarUniforms, vertexShader: HANGAR_VERTEX, fragmentShader: HANGAR_FRAGMENT,
  });
  const hangar = new Group().add(...pieces.map((piece) => new Mesh(piece, hangarMaterial)));
  const floorUniforms = {
    light: { value: light },
    detail: { value: detail },
    image: { value: null },
    imageDepth: { value: null },
    imageSize: { value: new Vector2() },
    nearFar: { value: new Vector2() },
    mirror: { value: 0 },
    brightness: { value: 1 },
    focal: { value: 1 },
  };
  const floorMaterial = new ShaderMaterial({
    uniforms: floorUniforms, vertexShader: FLOOR_VERTEX, fragmentShader: FLOOR_FRAGMENT,
  });
  const floor = new Mesh(new PlaneGeometry(2 * HALF_LENGTH, 2 * HALF_WIDTH), floorMaterial);
  floor.rotation.x = -Math.PI / 2;

  // What the bus reflects: the hangar seen from its middle, without the bus but with its shadow on the floor
  const emptyHangar = new Scene();
  emptyHangar.add(hangar, floor);
  const cube = new WebGLCubeRenderTarget(CUBE_PIXELS, {
    type: HalfFloatType, generateMipmaps: true, minFilter: LinearMipmapLinearFilter,
  });
  const probe = new CubeCamera(0.1, 100, cube);
  probe.position.y = PROBE_HEIGHT;
  probe.update(renderer, emptyHangar);
  const generator = new PMREMGenerator(renderer);
  scene.environment = generator.fromCubemap(cube.texture).texture;
  generator.dispose();
  cube.dispose();
  // Now the walls can shine too: they mirror the same picture of the hangar
  hangarUniforms.around.value = scene.environment;
  hangarUniforms.shine.value = 1;
  // three.js blurs its pictures up to this mip level
  hangarUniforms.blurred.value = Math.log2(CUBE_PIXELS) - 3;
  scene.add(hangar, floor);

  // The mirror image: the scene drawn from below the floor, half as large as the page
  const mirrorCamera = new PerspectiveCamera();
  mirrorCamera.matrixAutoUpdate = false;
  const mirrorImage = new WebGLRenderTarget(4, 4, {
    type: HalfFloatType,
    samples: 4,
    generateMipmaps: true,
    minFilter: LinearMipmapLinearFilter,
    magFilter: LinearFilter,
  });
  mirrorImage.depthTexture = new DepthTexture(4, 4, UnsignedIntType);
  floorUniforms.image.value = mirrorImage.texture;
  floorUniforms.imageDepth.value = mirrorImage.depthTexture;
  floorUniforms.mirror.value = 1;
  const upsideDown = new Matrix4().makeScale(1, -1, 1);

  return {
    /**
     * Fits the mirror image to the size of the picture, in pixels.
     */
    resize(width, height) {
      mirrorImage.setSize(Math.ceil(width / 2), Math.ceil(height / 2));
      floorUniforms.imageSize.value.set(mirrorImage.width, mirrorImage.height);
    },

    /**
     * Draws the mirror image in the floor for the present place of the camera.
     */
    beforeDraw(camera) {
      camera.updateMatrixWorld();
      // Mirrored twice, by the floor and up and down in the picture, so that triangles keep their front side
      mirrorCamera.matrix.copy(upsideDown).multiply(camera.matrixWorld).multiply(upsideDown);
      mirrorCamera.matrix.decompose(
        mirrorCamera.position,
        mirrorCamera.quaternion,
        mirrorCamera.scale,
      );
      mirrorCamera.updateMatrixWorld(true);
      mirrorCamera.projectionMatrix.copy(camera.projectionMatrix);
      mirrorCamera.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
      mirrorCamera.far = camera.far;
      floorUniforms.nearFar.value.set(camera.near, camera.far);
      floorUniforms.focal.value = camera.projectionMatrix.elements[5];
      floor.visible = false;
      renderer.setRenderTarget(mirrorImage);
      hangarUniforms.quick.value = true;
      renderer.render(scene, mirrorCamera);
      hangarUniforms.quick.value = false;
      renderer.setRenderTarget(null);
      floor.visible = true;
    },
  };
}
