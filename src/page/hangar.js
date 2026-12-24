// The hangar: its light was worked out in advance (hangar.py), so walls, lamps and floor only show stored brightness. The
// page adds what depends on the viewer: reflections of the hangar on the bus, a little shine on the walls and a soft mirror image in the floor.
import {
  BackSide, Box3, BufferAttribute, BufferGeometry, CubeCamera, CustomBlending, DataUtils, DepthTexture, FrontSide, HalfFloatType, LinearFilter,
  Group, LinearMipmapLinearFilter, Matrix4, Mesh, MeshBasicMaterial, OneFactor, OneMinusSrcColorFactor, PerspectiveCamera, PlaneGeometry, PMREMGenerator,
  RepeatWrapping, Scene, ShaderChunk, Sphere, ShaderMaterial, SrcAlphaFactor, SRGBColorSpace, TextureLoader, UnsignedIntType, Vector2, Vector3, Vector4,
  WebGLCubeRenderTarget, WebGLRenderTarget, ZeroFactor,
} from 'three';

export const HALF_LENGTH = 24;                    // the same numbers as in hangar.py
export const HALF_WIDTH = 19;
const CEILING = 10.2;                             // where reflections of the roof seem to be
const PROBE_HEIGHT = 1.9;                         // the reflections are taken from here, in the middle of the hangar
const FLOOR_ALBEDO = 0.34;
const CUBE = 1024;                                // size of the picture that everything reflects
const BRIGHTEST = 1.8;                            // light that is white in the pictures of floor and walls, the same number as in build.py

const replace = (chunk, from, to) => {
  if (!ShaderChunk[chunk].includes(from)) throw new Error(`three.js has changed: ${chunk}`);
  ShaderChunk[chunk] = ShaderChunk[chunk].replace(from, to);
};

// The tone curve of three.js that keeps colours takes 4% of white away from every colour, just as much as paint and glass reflect: the hangar would hardly show in them
replace('tonemapping_pars_fragment', 'color -= offset;', 'color -= offset * .75;');

// Reflections normally come from infinitely far away, and a flat side would show one single spot of the hangar. Here the
// ray is followed to the walls, the floor and the ceiling first. This changes all materials that three.js makes later.
// Where a ray meets the hangar, seen from the place where the reflections were taken
const toHangar = /* glsl */`
  vec3 toHangar(vec3 from, vec3 ray) {
    vec3 far = max((vec3(${HALF_LENGTH}., ${CEILING}, ${HALF_WIDTH}.) - from) / ray, (vec3(-${HALF_LENGTH}., 0., -${HALF_WIDTH}.) - from) / ray);
    return from + ray * max(min(min(far.x, far.y), far.z), 0.) - vec3(0., ${PROBE_HEIGHT}, 0.);
  }`;
replace('envmap_physical_pars_fragment', '#ifdef USE_ENVMAP', `#ifdef USE_ENVMAP\n${toHangar}`);
replace('envmap_physical_pars_fragment', 'vec4 envMapColor = textureLod( envMap, envMapRotation * reflectVec, roughnessToMip( roughness ) );', /* glsl */`
  vec3 at = cameraPosition - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition);
  vec3 spot = toHangar(at, reflectVec);
  float mip = roughnessToMip(roughness);
  vec4 envMapColor = textureLod(envMap, envMapRotation * spot, mip);
  #ifdef SHADES     // the upper rear corners bend so much that the skylights shrink to a web of small white lines: only the lamps stay as they are, the rest is darker and mostly blurred
    float corner = smoothstep(5., 5.6, -at.x) * smoothstep(2.9, 3.25, at.y) * smoothstep(.70, 1., abs(at.z));
    vec3 calm = .45 * textureLod(envMap, envMapRotation * spot, mip + 4.).rgb + max(textureLod(envMap, envMapRotation * spot, mip + 1.2).rgb - 4.5, 0.);      // skylights are about 4, lamps more than 7
    envMapColor.rgb = mix(envMapColor.rgb, calm, .9 * corner * (1. - smoothstep(5., 7., envMapColor.g)));
  #endif
  if (spot.y < -${PROBE_HEIGHT} + .01) {      // the floor is polished and passes on some light of the walls and windows
    vec3 up = reflectVec * vec3(1., -1., 1.);
    float shine = .04 + .96 * pow(1. - up.y, 5.);
    envMapColor.rgb = mix(envMapColor.rgb, textureLod(envMap, envMapRotation * toHangar(spot + vec3(0., ${PROBE_HEIGHT}, 0.), up), max(mip, 1.6)).rgb, shine * .8);
  }
  #ifdef WAVES      // paint and glass: the white walls laid a pale film over everything, so they reflect less than in reality, and windows and lamps stand out
    float light = max(envMapColor.g, 1e-4);
    envMapColor.rgb *= mix(.60, 1.5, smoothstep(.6, 2., light));
  #endif`);

// How open every point of the bus is to its surroundings, worked out in Blender (bus.py) and stored with the points.
replace('color_pars_vertex', '', '#ifdef USE_OPENNESS\n attribute float _open; varying float vOpen;\n#endif\n');
replace('color_vertex', '', '#ifdef USE_OPENNESS\n vOpen = _open;\n#endif\n');
replace('color_pars_fragment', '', '#ifdef USE_OPENNESS\n varying float vOpen;\n#endif\n');
replace('aomap_fragment', '#ifdef USE_AOMAP', '#if defined(USE_AOMAP) || defined(USE_OPENNESS)');
replace('aomap_fragment', 'float ambientOcclusion = ( texture2D( aoMap, vAoMapUv ).r - 1.0 ) * aoMapIntensity + 1.0;', /* glsl */`
  #ifdef USE_OPENNESS
    float ambientOcclusion = clamp(vOpen * BRIGHTER, 0., 1.);      // it may leave this range at the edges of thin triangles
  #else
    float ambientOcclusion = ( texture2D( aoMap, vAoMapUv ).r - 1.0 ) * aoMapIntensity + 1.0;
  #endif`);

// Real clear coat in a light hangar would turn the blue milky at shallow angles and look flat from the side. A little more
// reflection straight on and less at the edges looks closer to the photos.
replace('lights_physical_fragment', 'material.clearcoatF0 = vec3( 0.04 );', 'material.clearcoatF0 = vec3(.075);');
replace('lights_physical_fragment', 'material.clearcoatF90 = 1.0;', 'material.clearcoatF90 = .62;');

// Metallic paint is brighter where it faces the viewer and deeper at an angle, and the lower panels get less light than the upper ones. Without this the sides are one flat blue.
replace('lights_physical_fragment', 'material.diffuseColor = diffuseColor.rgb;', /* glsl */`
#ifdef SHADES
  {
    float high = (cameraPosition - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition)).y;
    diffuseColor.rgb *= mix(.88, 1.22, smoothstep(.2, 2.3, high)) * mix(1. - SHADES, 1. + .3 * SHADES, saturate(dot(normal, normalize(vViewPosition))));
  }
#endif
#ifdef FLAKES      // silver paint: its flakes throw the light of the lamps back in a wide, soft glow that moves with the viewer, and glitter a little up close
  {
    vec3 at = cameraPosition - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition);
    vec3 lamps = normalize((viewMatrix * vec4(vec3(11., 8., 0.) - at, 0.)).xyz);
    float glow = pow(saturate(dot(normal, normalize(lamps + normalize(vViewPosition)))), 8.);
    vec2 q = at.zy / .0007; float pixel = max(length(dFdx(q)), length(dFdy(q)));
    float glitter = fract(sin(dot(floor(q), vec2(12.9898, 78.233))) * 43758.5453) - .5;
    diffuseColor.rgb *= (.92 + FLAKES * glow) * mix(.80, 1.16, smoothstep(.70, 1.04, at.y)) * (1. + .22 * glitter * (1. - smoothstep(.5, 1.6, pixel)));
  }
#endif
material.diffuseColor = diffuseColor.rgb;`);

// Large painted sheets and panes are never quite flat: their reflections bend a little. WAVES is the slope.
replace('clearcoat_normal_fragment_begin', '', /* glsl */`#ifdef WAVES
  {
    vec3 at = cameraPosition - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition);
    vec3 a = at * vec3(3.1, 4.3, 3.7), b = at.yzx * vec3(7.9, 6.1, 9.3) + sin(at.zxy * 2.3) * 1.7;
    vec3 bend = sin(a + 1.6 * sin(a.zxy * .63 + 1.3)) + .5 * sin(b + 2.1);
    float sideways = smoothstep(.75, .97, abs(transformDirectionByInverseViewMatrix(normal, viewMatrix).z));      // the round front stays smooth
    vec3 turn = (viewMatrix * vec4(bend * WAVES * sideways, 0.)).xyz;
    nonPerturbedNormal = normalize(nonPerturbedNormal + turn);
    normal = normalize(normal + turn);
  }
#endif
`);

// A sheet full of small round holes, 5.4 mm apart, like the left grille at the rear. They are worked out for every pixel: real holes would need millions of triangles
// and flicker from a distance, where these turn into an even tone.
replace('color_fragment', '#if defined( USE_COLOR', /* glsl */`
  float hole = 0.;
#ifdef HOLES
  {
    vec3 at = cameraPosition - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition);
    vec3 facing = abs(transformDirectionByInverseViewMatrix(normalize(vNormal), viewMatrix));
    vec2 q = (facing.x > facing.z ? at.zy : at.xy) / .0054, tile = vec2(1., 1.7320508);
    vec2 a = mod(q, tile) - tile * .5, b = mod(q + tile * .5, tile) - tile * .5;
    float middle = sqrt(min(dot(a, a), dot(b, b))), pixel = max(length(dFdx(q)), length(dFdy(q)));
    hole = mix(clamp((.36 - middle) / pixel + .5, 0., 1.), .47, smoothstep(.35, .9, pixel));
    diffuseColor.rgb *= 1. - .97 * hole;
  }
#endif
#ifdef PRISMS      // orange reflectors: small pyramids, each side in its own tone
  {
    vec3 at = cameraPosition - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition);
    vec3 facing = abs(transformDirectionByInverseViewMatrix(normalize(vNormal), viewMatrix));
    vec2 on = facing.x > facing.z ? at.zy : at.xy, q = vec2(on.x + on.y, on.x - on.y) / .0052, c = fract(q) - .5; float pixel = max(length(dFdx(q)), length(dFdy(q)));
    float side = abs(c.x) > abs(c.y) ? (c.x > 0. ? 1.45 : .62) : (c.y > 0. ? 1.12 : .80);
    diffuseColor.rgb *= mix(side, 1., smoothstep(.15, .6, pixel));
  }
#endif
#if defined( USE_COLOR`);
replace('lights_physical_fragment', 'material.clearcoat = clearcoat;', 'material.clearcoat = clearcoat * (1. - hole);');

// See-through glass: what it reflects is added, and what is behind it gets darker by the tint and by the reflection. The windscreen has a blue-green band at the top.
replace('dithering_fragment', '', /* glsl */`#if defined(GLASS) || defined(BORDER)
  float bright = max(max(gl_FragColor.r, gl_FragColor.g), gl_FragColor.b);
  if (bright > .2) gl_FragColor.rgb *= (.2 + .32 * pow((bright - .2) / .8, 2.2)) / bright;   // lamps in clear glass: thin lines that do not hide the cab. The black border of a pane must mirror them the same way
#endif
#ifdef GLASS
  gl_FragColor.a = GLASS * (1. - clamp(max(max(gl_FragColor.r, gl_FragColor.g), gl_FragColor.b), 0., 1.));
  #ifdef BAND
  {
    float high = (cameraPosition - transformDirectionByInverseViewMatrix(vViewPosition, viewMatrix) * length(vViewPosition)).y;
    float band = smoothstep(2.90, 3.12, high);
    gl_FragColor.rgb += vec3(.012, .085, .095) * band; gl_FragColor.a *= 1. - .45 * band;
  }
  #endif
#endif
`);

// How much of what is behind a pane shows through it
const GLASS = { glass_clear: 0.76, glass_screen: 0.76, glass_dark: 0.60, glass_rear: 0.62 };

// The far side of the bus is seen through two panes: this is the inner side of the panes, which only darkens. It is drawn before all outer sides.
// The dark panes darken more from there than in reality, or the bright hangar behind the bus would outshine the seats.
export function innerSide(pane) {
  const tint = new Mesh(pane.geometry, new MeshBasicMaterial({ color: 0, opacity: pane.material.name === 'glass_dark' ? 0.24 : GLASS[pane.material.name], transparent: true, depthWrite: false, side: BackSide,
    blending: CustomBlending, blendSrc: ZeroFactor, blendDst: SrcAlphaFactor, blendSrcAlpha: ZeroFactor, blendDstAlpha: OneFactor }));
  tint.renderOrder = -1;
  return tint;
}

export function prepareBus(material) {
  material.defines = { ...material.defines, USE_OPENNESS: '', BRIGHTER: material.name.startsWith('in_') ? '2.6' : '1.' };      // the inside is lit more than in reality, so that it shows behind the glass
  if (material.name.startsWith('paint')) material.defines.WAVES = '.008';
  if (material.name.startsWith('paint')) material.defines.SHADES = material.name.includes('blue') || material.name.includes('matt') ? '.36' : '.10';
  if (material.name === 'paint_silver') material.defines.FLAKES = '1.6';
  if (material.name.endsWith('mesh')) material.defines.HOLES = '';
  if (material.name.endsWith('prism')) material.defines.PRISMS = '';
  if (material.name.startsWith('glass') || material.name === 'panel_black') material.defines.WAVES = '.0016';
  if (material.name === 'panel_black') material.defines.BORDER = '';
  if (material.name in GLASS) {
    material.defines.GLASS = GLASS[material.name].toFixed(2);
    if (material.name === 'glass_screen') material.defines.BAND = '';
    Object.assign(material, { transparent: true, depthWrite: false, side: FrontSide, blending: CustomBlending, blendSrc: OneFactor, blendDst: SrcAlphaFactor, blendSrcAlpha: ZeroFactor, blendDstAlpha: OneFactor });
  }
  if (material.name.startsWith('clear')) {
    // Black and clear: what it reflects is laid over what is behind it. Mixed like a screen, because the picture already holds screen values.
    Object.assign(material, { transparent: true, depthWrite: false, side: FrontSide, blending: CustomBlending, blendSrc: OneFactor, blendDst: OneMinusSrcColorFactor });
  }
}

// Kinds of surfaces, in the order of KINDS in shapes.py: how much tone, dirt and shine they have, and how blurred the shine is (0 is a mirror, 1 fully blurred)
const KINDS = {
  plain: [0.08, 0.2, 0.025, 0.55], sheet: [0.05, 0.45, 0.05, 0.62], plinth: [0.13, 0.8, 0.045, 0.5], gate: [0.06, 0.6, 0.06, 0.4], steel: [0.07, 0.2, 0.05, 0.58], metal: [0.22, 0.4, 0.45, 0.45],
  rubber: [0.10, 0.5, 0.03, 0.6], hazard: [0.14, 0.9, 0.06, 0.4], pane: [0, 0, 0, 0], glow: [0, 0, 0, 0], spring: [0.1, 0.3, 0.25, 0.5],
  paint: [0.03, 0.15, 0.055, 0.56], chrome: [0.10, 0.1, 0.6, 0.22], plastic: [0.04, 0.1, 0.04, 0.4], wood: [0.05, 0.25, 0.035, 0.45], board: [0.03, 0.1, 0.05, 0.4], card: [0.07, 0.15, 0.01, 0.8],
  tread: [0.06, 0.25, 0.03, 0.6], worn: [0.07, 0.6, 0.055, 0.3],
};
const KIND = Object.fromEntries(Object.keys(KINDS).map((name, i) => [name, `${i}.`]));
const WALL_HEIGHTS = [11.25, 11.25, 12.75, 12.75];      // of the walls in their picture, as in hangar.py
const YARD = { LOW: -20, HIGH: 50, BRIGHTEST: 4 };      // the same numbers as in wallart.py

const PIECES = 20;                                       // of the hangar, see piece() in hangar.py

function readHangar(buffer) {
  const [points, triangles, ...parts] = new Uint32Array(buffer, 0, 2 + 2 * PIECES);      // parts: points and triangles of each piece
  const bytes = new Uint8Array(buffer);
  const directions = 8 + 8 * PIECES;
  let from = directions + 48;
  // Puts together what columns() in hangar.py took apart: each column holds the differences from row to row, low bytes first
  const take = (Type, count, columns, width = 4) => {
    const all = new Type(count * width);
    const size = Type.BYTES_PER_ELEMENT;
    for (let c = 0; c < columns; c += 1) {
      let value = 0;
      for (let i = 0; i < count; i += 1) {
        for (let k = 0; k < size; k += 1) value += bytes[from + k * count + i] << (8 * k);
        value |= 0;
        all[i * width + c] = value;
      }
      from += size * count;
    }
    return all;
  };
  const position = new Float32Array(take(Int16Array, points, 3)).map((v) => v / 1000);
  const attributes = {
    position: new BufferAttribute(position, 4),
    normal: new BufferAttribute(take(Int8Array, points, 3), 4, true),
    what: new BufferAttribute(take(Uint8Array, points, 4), 4),
    colour: new BufferAttribute(take(Uint8Array, points, 3), 4, true),
    stored: new BufferAttribute(Float32Array.from(take(Uint16Array, points, 3), DataUtils.fromHalfFloat), 4),
  };
  const all = take(Uint32Array, triangles * 3, 1, 1);
  // The hall and the walls with their things are cut into pieces, so that those behind the camera are not drawn; all share the same points
  let point = 0;
  let triangle = 0;
  const pieces = Array.from({ length: PIECES }, (_, i) => {
    const geometry = new BufferGeometry();
    Object.entries(attributes).forEach(([name, values]) => geometry.setAttribute(name, values));
    geometry.setIndex(new BufferAttribute(all.slice(triangle * 3, (triangle + parts[2 * i + 1]) * 3), 1));
    const box = new Box3().setFromArray(position.subarray(point * 4, (point + parts[2 * i]) * 4).filter((_, k) => k % 4 < 3));
    geometry.boundingSphere = box.getBoundingSphere(new Sphere());
    point += parts[2 * i];
    triangle += parts[2 * i + 1];
    return geometry;
  });
  return { pieces, byDirection: Array.from({ length: 4 }, (_, i) => new Vector3(...new Float32Array(buffer, directions + 12 * i, 3))) };
}

const hangarVertex = /* glsl */`
  attribute vec4 what, colour, stored;
  varying vec3 at, face, albedo, own; varying vec2 pattern; flat varying float kind, wall;
  void main() {
    at = position; pattern = what.zw / 255.; face = normal; albedo = colour.rgb * colour.rgb; own = stored.rgb; kind = what.x; wall = what.y;
    gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.);
  }`;

const hangarFragment = /* glsl */`
  uniform sampler2D walls, surface, yard; uniform samplerCube around;
  uniform vec3 byDirection[4]; uniform vec4 kinds[${Object.keys(KINDS).length}]; uniform float shine, blurred; uniform bool quick;
  varying vec3 at, face, albedo, own; varying vec2 pattern; flat varying float kind, wall;

  ${toHangar}
  bool is(float k) { return abs(kind - k) < .5; }
  // A groove, 0 outside and 1 in its middle, that turns into an even tone when it gets thinner than a pixel
  float groove(float x, float every, float wide, float pixel) {
    float d = abs(fract(x / every) - .5) * every, h = wide * .5;
    return clamp((h - abs(every * .5 - d)) / max(pixel, wide * .3) + .5, 0., 1.) * min(1., wide / pixel) * (1. - smoothstep(.12, .32, pixel / every));
  }

  void main() {
    vec3 n = normalize(face), look = at - cameraPosition; float far = length(look); look /= far;
    if (is(${KIND.glow})) gl_FragColor = vec4(own * albedo, 1.);
    else if (is(${KIND.pane})) {
      // the yard is so far away that only the direction counts; from far to the side the glass shows more of the hangar
      // (everything there is drawn at a third of its size, or a tree would fill the gate, so it is repeated three times around; high up it is stretched, so that every window shows clouds)
      float high = degrees(asin(look.y)) * 3., turn = atan(look.z, look.x) / 2.0943951 + .575;
      if (high > 0.) high = 48. * (1. - exp(-high / 48.));
      vec2 uv = vec2(turn, (${YARD.HIGH}. - high) / ${YARD.HIGH - YARD.LOW}.);
      vec2 dx = dFdx(uv), dy = dFdy(uv); dx.x -= round(dx.x); dy.x -= round(dy.x);      // no line where the picture meets itself
      vec3 out_ = pow(textureGrad(yard, uv, dx, dy).rgb, vec3(2.2)) * ${YARD.BRIGHTEST}.;
      vec2 q = abs(n.x) > .5 ? at.zy : at.xy;
      float dust = texture2D(surface, q / vec2(1.9, 2.6)).b - .5;
      out_ = mix(out_ * albedo, vec3(1.55, 1.6, 1.62), clamp(.06 + .10 * dust, 0., .2));     // dusty glass is a little milky
      vec3 up = reflect(look, n); float edge = .06 + .94 * pow(clamp(1. - abs(dot(look, n)), 0., 1.), 5.);
      gl_FragColor = vec4(mix(out_, textureLod(around, toHangar(at, up), 1.5).rgb, edge * shine), 1.);
      // For the picture that the bus reflects, the panes are brighter and plainer: with trees in them, the sides of the bus looked dull
      if (shine < .5) gl_FragColor.rgb = mix(out_, own * (own.g > 3. ? 1. : mix(.45, 1.15, smoothstep(1.7, 3., at.y))), .75);
    } else {
      vec3 light = own;
      int w = int(wall + .5) - 1;
      if (w >= 0) {
        float high = w < 2 ? ${WALL_HEIGHTS[0]} : ${WALL_HEIGHTS[2]}, below = w < 2 ? float(w) * ${WALL_HEIGHTS[0]} : ${2 * WALL_HEIGHTS[0]} + float(w - 2) * ${WALL_HEIGHTS[2]};
        vec2 uv = vec2((w < 2 ? at.x : -at.z) / ${2 * HALF_LENGTH}. + .5, (below + clamp(at.y, .015, high - .015)) / ${WALL_HEIGHTS.reduce((a, b) => a + b)}.);
        light = texture2D(walls, uv).rgb * ${BRIGHTEST};
      }
      if (quick) { gl_FragColor = vec4(albedo * light, 1.); return; }                       // the blurred mirror image in the floor needs no details
      vec4 k = kinds[int(kind + .5)]; vec3 side = abs(n);
      vec2 q = side.y > .7 ? at.xz : side.x > side.z ? at.zy : at.xy;                     // place on the surface, metres
      float pixel = max(length(fwidth(q)) * .7, 1e-4);
      vec3 fine = texture2D(surface, q / 2.7).rgb - .5, wide = texture2D(surface, q.yx / 7.9 + .31).rgb - .5;
      float run = texture2D(surface, vec2(q.x / 1.7, q.y / 23.)).b + texture2D(surface, vec2(q.x / 4.3 + .4, q.y / 31.)).r - 1.;      // drawn out from top to bottom, like dirt that ran down
      vec3 colour = albedo; float dark = 1.; vec3 bend = n;

      if (is(${KIND.hazard})) {
        float s = (at.y + (side.x > side.z ? at.z : at.x) * (side.x > side.z ? 1. : -1.)) / .20;
        float black = clamp((abs(fract(s) - .5) - .25) / max(fwidth(s), 1e-4) + .5, 0., 1.);
        colour = mix(colour, vec3(.012), black);
        colour = mix(colour, vec3(.20, .21, .22), smoothstep(.20, .32, fine.b + .5 * wide.g) * .8);      // paint knocked off
      } else if (is(${KIND.sheet})) {
        float line = groove(at.y, .1, .012, pixel);                                       // shallow lines rolled into the sheet
        bend = normalize(bend + vec3(0., (groove(at.y - .004, .1, .010, pixel) - groove(at.y + .004, .1, .010, pixel)) * .45 * step(side.y, .3), 0.));
        dark -= .05 * line;
        run *= smoothstep(-.9, .4, fract(at.y * .999) - .5);
      } else if (is(${KIND.plinth})) {
        // relief of the painted concrete, from the height in the green channel
        float e = max(pixel, .004) / 2.7; vec2 slope = vec2(texture2D(surface, q / 2.7 + vec2(e, 0.)).g, texture2D(surface, q / 2.7 + vec2(0., e)).g) - fine.g - .5;
        vec3 along = side.x > side.z ? vec3(0., 0., 1.) : vec3(1., 0., 0.);
        bend = normalize(bend - (along * slope.x + vec3(0., 1., 0.) * slope.y) * .3);
        float low = 1. - smoothstep(.1, .8, at.y + .5 * wide.b);
        colour = mix(colour, vec3(.33, .34, .34), smoothstep(.22, .40, fine.b + .35 * wide.r + .12 * low) * .24 * low);      // scuffs, down to the concrete
      } else if (is(${KIND.board})) {                                                      // square holes, 38 mm apart
        vec2 c = abs(fract(q / .038) - .5) * .038;
        colour *= 1. - .85 * mix(clamp((.0055 - max(c.x, c.y)) / pixel + .5, 0., 1.), .084, smoothstep(.009, .022, pixel)) * step(side.y, .5);
      } else if (is(${KIND.wood})) {                                                       // staves and grain along the wall that is next to it
        vec2 s = abs(at.z) > ${HALF_WIDTH - 1.2} ? vec2(at.x, side.y > .7 ? at.z : at.y) : vec2(at.z, side.y > .7 ? at.x : at.y);
        float stave = floor(s.y / .047), other = fract(sin(stave * 12.9898 + floor(s.x / .62 + fract(stave * .37)) * 78.233) * 43758.5453);
        float grain = texture2D(surface, vec2(s.x / 1.9 + stave * .31, s.y / .16)).r + texture2D(surface, vec2(s.x / .7, s.y / .05 + other)).b - 1.;
        colour *= 1. + .20 * (other - .5) * (1. - smoothstep(.02, .06, pixel)) + .34 * grain;
        colour = mix(colour, colour * vec3(.50, .47, .45), smoothstep(.10, .34, wide.b + .4 * fine.g) * .55 * step(.7, side.y));      // stains of oil
      } else if (is(${KIND.card})) {
        colour *= 1. - .05 * groove(q.x, .008, .003, pixel);
      } else if (is(${KIND.tread})) {                                                      // four grooves around the tyre and cuts across it
        float across = pattern.x, turn = pattern.y * 52., thin = max(fwidth(across), 1e-4), thin2 = max(fwidth(turn), 1e-4), lines = 0.;
        for (int i = 0; i < 4; i++) lines = max(lines, clamp((.020 - abs(across - .20 - .20 * float(i))) / thin + .5, 0., 1.) * min(1., .04 / thin));
        float out_ = abs(across - .5), skew = out_ > .30 ? 0. : (across - .5) * 3.2;
        float cut = clamp(((out_ > .30 ? .17 : .07) - abs(fract(turn + skew) - .5)) / thin2 + .5, 0., 1.) * (1. - smoothstep(.3, .9, thin2));
        colour *= 1. - .80 * max(lines, cut * step(.01, out_));
        colour *= 1.25;
      } else if (is(${KIND.worn})) {                                                       // paint knocked off here and there, more of it near the floor
        colour = mix(colour, vec3(.16, .165, .17), smoothstep(.30, .40, fine.b + .45 * wide.g + .10 * (1. - smoothstep(.1, .7, at.y))) * .75);
      } else if (is(${KIND.spring})) {
        colour *= mix(1., .25 + 1.5 * abs(fract((side.x > side.z ? at.z : at.x) / .012 + .5 * side.y) - .5), 1. - smoothstep(.4, 1.2, pixel / .012));
      }

      float tone = 1. + k.x * (1.2 * fine.r + 1.4 * wide.r + .5 * fine.b);
      float dirt = k.y * ((1. - smoothstep(0., .55, at.y + .35 * wide.b)) * .42 + clamp(run, 0., 1.) * .30 + clamp(wide.b, 0., 1.) * .10);
      colour = mix(colour * tone, vec3(.17, .165, .155), clamp(dirt, 0., .75) * step(at.y, 9.));

      if (w >= 0) {
        vec3 out2 = bend * bend, part = byDirection[w];                                    // light from the front, from above or below, from the sides
        light *= (w < 2 ? out2.z : out2.x) + out2.y * (bend.y > 0. ? part.x : part.y) + (w < 2 ? out2.x : out2.z) * part.z;
      }
      vec3 result = colour * light * dark;

      // painted sheets shine a little, and they are never quite flat
      vec3 wave = sin(at.zxy * vec3(1.9, 2.3, 1.7) + 1.4 * sin(at.yzx * vec3(1.1, .9, 1.3) + 1.)) * .005 + vec3(fine.g, fine.r, wide.g) * .02;
      vec3 turned = normalize(bend + wave * (1. - side)); float edge = pow(1. - clamp(-dot(look, turned), 0., 1.), 5.);
      float power = k.z + (min(k.z * 4., .8) - k.z) * edge;
      vec3 ray = reflect(look, turned); float shrunk = log2(max(length(fwidth(ray)) * 700., 1.));      // round things mirror the whole hangar on a few pixels
      vec3 mirrored = textureLod(around, toHangar(at, ray), max(blurred * clamp(k.w + .5 * fine.b + .3 * dirt, .12, 1.), min(shrunk, blurred) * shine)).rgb;
      if (is(${KIND.metal}) || is(${KIND.chrome})) { result *= 1. - .6 * shine; mirrored *= colour * 1.6; power = k.z + .1; }
      result += mirrored * power * shine * (1. - .7 * clamp(dirt * 2., 0., 1.)) * smoothstep(.0, .55, light.g);
      gl_FragColor = vec4(result, 1.);
    }
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

const floorVertex = /* glsl */`
  varying vec3 at; varying vec4 clip;
  void main() { at = (modelMatrix * vec4(position, 1.)).xyz; clip = projectionMatrix * viewMatrix * vec4(at, 1.); gl_Position = clip; }`;

const floorFragment = /* glsl */`
  uniform sampler2D light, detail, image, imageDepth;
  uniform vec2 imageSize; uniform vec2 nearFar; uniform float mirror, brightness, focal;
  varying vec3 at; varying vec4 clip;

  // 1 inside a painted line, with a soft border of one pixel
  float line(float distance, float halfWidth, float pixel) { return clamp((halfWidth - abs(distance)) / pixel + .5, 0., 1.) * min(1., 2. * halfWidth / pixel); }
  float frame(vec2 p, vec2 size, float halfWidth, float pixel) { vec2 d = abs(p) - size; return line(max(d.x, d.y), halfWidth, pixel); }
  float distanceTo(float depth) { return nearFar.x * nearFar.y / (nearFar.y - depth * (nearFar.y - nearFar.x)); }

  void main() {
    vec2 p = at.xz; vec3 look = cameraPosition - at; float far = length(look); look /= far;
    vec2 pixels = fwidth(p); float pixel = max(max(pixels.x, pixels.y), 1e-4);
    vec3 fine = texture2D(detail, p / 4.).rgb, wide = texture2D(detail, p.yx / 17.3 + .37).rgb;
    float tone = 1. + (fine.r - .5) * .30 + (wide.r - .5) * .30;
    vec3 colour = vec3(.985, 1., 1.01) * ${FLOOR_ALBEDO} * tone;
    // joints of the concrete slabs, and the lines around the parking place
    vec2 slab = abs(mod(p, 6.) - 3.);
    float joint = max(line(slab.x, .004, pixels.x), line(slab.y, .004, pixels.y));
    colour *= 1. - .55 * joint;
    float worn = smoothstep(.16, .42, fine.g + .35 * (wide.g - .5));
    float yellow = frame(p, vec2(7.6, 2.55), .06, pixel);
    float white = max(line(p.y - 9.3, .05, pixel), line(p.y + 9.3, .05, pixel)) * step(abs(p.x), 21.);
    colour = mix(colour, vec3(.78, .47, .035), yellow * mix(.72, 1., worn));
    colour = mix(colour, vec3(.74), white * mix(.6, .95, worn));
    vec3 fallen = texture2D(light, vec2(p.x / ${2 * HALF_LENGTH}. + .5, .5 - p.y / ${2 * HALF_WIDTH}.)).rgb * ${BRIGHTEST};
    float open = clamp(fallen.g / 1.1, 0., 1.);
    fallen *= mix(.45, 1., smoothstep(.55, 1., open));      // a darker border of the shadow, or the bus seems to float
    vec3 result = colour * fallen;

    if (mirror > 0.) {
      // The mirror image gets softer with the distance between the floor and the thing it shows
      vec2 uv = clip.xy / clip.w * vec2(.5, -.5) + .5;
      vec2 square = vec2(imageSize.y / imageSize.x, 1.);
      float here = distanceTo(gl_FragCoord.z), near = 0.;
      for (int i = 0; i < 16; i++) {
        float r = sqrt((float(i) + .5) / 16.), a = float(i) * 2.39996;
        near += 1. / 16. / distanceTo(texture2D(imageDepth, uv + vec2(cos(a), sin(a)) * square * r * .016).r);
      }
      // sharp where the thing itself touches the floor, such as a tyre, whatever is next to it
      float own = 0.;
      for (int i = 0; i < 4; i++) own += .25 / distanceTo(texture2D(imageDepth, uv + (vec2(i & 1, i >> 1) - .5) * 1.5 / imageSize).r);
      float path = clamp(1. - here * max(near, own), 0., 1.);
      float rough = .0075 + .006 * (wide.b - .5) + .004 * (fine.b - .5);
      vec2 spread = vec2(1., clamp(.55 / max(look.y, .05), 1., 3.)) * rough * path * focal + .6 / imageSize.y;
      float lod = max(log2(spread.x * imageSize.y * .75), 0.);
      vec3 sum = vec3(0.); float total = 0.;
      for (int i = 0; i < 32; i++) {
        float r = sqrt((float(i) + .5) / 32.), a = float(i) * 2.39996;
        float w = exp(-2. * r * r);
        sum += w * min(textureLod(image, uv + vec2(cos(a), sin(a)) * square * r * spread * 1.6, lod).rgb, vec3(8.)); total += w;
      }
      float shine = .04 + .96 * pow(1. - clamp(look.y, 0., 1.), 5.);
      shine *= .80 + .35 * (wide.b - .5) - .35 * joint;
      shine *= mix(.12, 1., smoothstep(.05, .95, fallen.g));      // the shadow under the bus also takes the shine away
      result = mix(result, sum / total, clamp(shine * mirror, 0., 1.));
    }
    gl_FragColor = vec4(result * brightness, 1.);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

const picture = (name) => new TextureLoader().loadAsync(document.getElementById(name).textContent);

// Puts the hangar into the scene. Returns two functions: one to call before every drawing, one after the window changes.
export async function addHangar(renderer, scene, buffer) {
  const [light, detail, walls, surface, yard] = await Promise.all(['floor', 'detail', 'walls', 'surface', 'yard'].map(picture));
  light.colorSpace = walls.colorSpace = SRGBColorSpace;
  for (const p of [light, walls, yard]) p.flipY = false;
  for (const p of [detail, surface, yard]) p.wrapS = RepeatWrapping;
  detail.wrapT = surface.wrapT = RepeatWrapping;
  walls.minFilter = LinearFilter;                   // without smaller copies, in which the four walls would run into each other
  walls.generateMipmaps = false;
  light.anisotropy = detail.anisotropy = surface.anisotropy = renderer.capabilities.getMaxAnisotropy();

  const { pieces, byDirection } = readHangar(buffer);
  const seen = {
    walls: { value: walls }, surface: { value: surface }, yard: { value: yard }, around: { value: null }, byDirection: { value: byDirection },
    kinds: { value: Object.values(KINDS).map((k) => new Vector4(...k)) }, shine: { value: 0 }, blurred: { value: 0 }, quick: { value: false },
  };
  const surfaces = new ShaderMaterial({ uniforms: seen, vertexShader: hangarVertex, fragmentShader: hangarFragment });
  const hangar = new Group().add(...pieces.map((piece) => new Mesh(piece, surfaces)));
  const uniforms = {
    light: { value: light }, detail: { value: detail }, image: { value: null }, imageDepth: { value: null }, imageSize: { value: new Vector2() },
    nearFar: { value: new Vector2() }, mirror: { value: 0 }, brightness: { value: 1 }, focal: { value: 1 },
  };
  const floor = new Mesh(new PlaneGeometry(2 * HALF_LENGTH, 2 * HALF_WIDTH), new ShaderMaterial({ uniforms, vertexShader: floorVertex, fragmentShader: floorFragment }));
  floor.rotation.x = -Math.PI / 2;

  // What the bus reflects: the hangar seen from its middle, without the bus but with its shadow on the floor
  const room = new Scene();
  room.add(hangar, floor);
  const cube = new WebGLCubeRenderTarget(CUBE, { type: HalfFloatType, generateMipmaps: true, minFilter: LinearMipmapLinearFilter });
  const eye = new CubeCamera(0.1, 100, cube);
  eye.position.y = PROBE_HEIGHT;
  eye.update(renderer, room);
  const generator = new PMREMGenerator(renderer);
  scene.environment = generator.fromCubemap(cube.texture).texture;
  generator.dispose();
  cube.dispose();
  // Now the walls can shine too: they mirror the same picture of the hangar
  seen.around.value = scene.environment;
  seen.shine.value = 1;
  seen.blurred.value = Math.log2(CUBE) - 3;         // three.js blurs its pictures up to this mip level
  scene.add(hangar, floor);

  // The mirror image: the scene drawn from below the floor, half as large as the page
  const below = new PerspectiveCamera();
  const target = new WebGLRenderTarget(4, 4, { type: HalfFloatType, samples: 4, generateMipmaps: true, minFilter: LinearMipmapLinearFilter, magFilter: LinearFilter });
  target.depthTexture = new DepthTexture(4, 4, UnsignedIntType);
  uniforms.image.value = target.texture;
  uniforms.imageDepth.value = target.depthTexture;
  uniforms.mirror.value = 1;

  const flip = new Matrix4().makeScale(1, -1, 1);
  const turned = new Matrix4().makeScale(1, -1, 1);
  return {
    resize(width, height) {
      target.setSize(Math.ceil(width / 2), Math.ceil(height / 2));
      uniforms.imageSize.value.set(target.width, target.height);
    },
    beforeDraw(camera) {
      // Mirrored twice, by the floor and up and down in the picture, so that triangles keep their front side
      camera.updateMatrixWorld();
      below.matrixAutoUpdate = false;
      below.matrix.copy(flip).multiply(camera.matrixWorld).multiply(turned);
      below.matrix.decompose(below.position, below.quaternion, below.scale);
      below.updateMatrixWorld(true);
      below.projectionMatrix.copy(camera.projectionMatrix);
      below.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
      below.far = camera.far;
      uniforms.nearFar.value.set(camera.near, camera.far);
      uniforms.focal.value = camera.projectionMatrix.elements[5];
      floor.visible = false;
      renderer.setRenderTarget(target);
      seen.quick.value = true;
      renderer.render(scene, below);
      seen.quick.value = false;
      renderer.setRenderTarget(null);
      floor.visible = true;
    },
  };
}
