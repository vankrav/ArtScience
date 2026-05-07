const GRID_SIZE = 300;
const WORLD_CELLS = GRID_SIZE * GRID_SIZE;
const MAX_RADIUS = 24;

const canvas = document.querySelector("#world");
const gl = canvas.getContext("webgl2", {
  alpha: false,
  antialias: false,
  depth: false,
  stencil: false,
});

const controls = {
  toggle: document.querySelector("#toggle"),
  randomize: document.querySelector("#randomize"),
  clear: document.querySelector("#clear"),
  preset: document.querySelector("#preset"),
  dt: document.querySelector("#dt"),
  mu: document.querySelector("#mu"),
  sigma: document.querySelector("#sigma"),
  radius: document.querySelector("#radius"),
  brush: document.querySelector("#brush"),
  autoRegulate: document.querySelector("#autoRegulate"),
  targetMass: document.querySelector("#targetMass"),
};

const outputs = {
  fps: document.querySelector("#fps"),
  mass: document.querySelector("#mass"),
  dt: document.querySelector("#dtOut"),
  mu: document.querySelector("#muOut"),
  sigma: document.querySelector("#sigmaOut"),
  radius: document.querySelector("#radiusOut"),
  brush: document.querySelector("#brushOut"),
  targetMass: document.querySelector("#targetMassOut"),
  regulator: document.querySelector("#regulator"),
};

const presets = {
  "Saved organelles v1": {
    dt: 0.075,
    mu: 0.142,
    sigma: 0.024,
    radius: 18,
    rings: [1, 0.62, 0.22],
    ringCount: 3,
    complexity: 0.72,
    persistence: 0.92,
    excitation: 0.28,
    energy: 0.0012,
    seed: "zoo",
  },
  "Dynamic zoo": {
    dt: 0.075,
    mu: 0.142,
    sigma: 0.024,
    radius: 18,
    rings: [1, 0.62, 0.22],
    ringCount: 3,
    complexity: 0.72,
    persistence: 0.92,
    excitation: 0.28,
    energy: 0.0012,
    seed: "zoo",
  },
  "Predator worms": {
    dt: 0.085,
    mu: 0.168,
    sigma: 0.031,
    radius: 17,
    rings: [0.42, 1, 0.72],
    ringCount: 3,
    complexity: 0.86,
    persistence: 0.88,
    excitation: 0.36,
    energy: 0.0007,
    seed: "worms",
  },
  "Coral storm": {
    dt: 0.06,
    mu: 0.118,
    sigma: 0.026,
    radius: 23,
    rings: [0.95, 0.35, 1],
    ringCount: 3,
    complexity: 1.05,
    persistence: 0.95,
    excitation: 0.42,
    energy: 0.0018,
    seed: "bloom",
  },
  Orbium: {
    dt: 0.1,
    mu: 0.15,
    sigma: 0.016,
    radius: 13,
    rings: [1, 0, 0],
    ringCount: 1,
    complexity: 0.22,
    persistence: 0.82,
    excitation: 0.08,
    energy: 0,
    seed: "orbium",
  },
};

const params = {
  dt: presets["Saved organelles v1"].dt,
  mu: presets["Saved organelles v1"].mu,
  sigma: presets["Saved organelles v1"].sigma,
  radius: presets["Saved organelles v1"].radius,
  rings: presets["Saved organelles v1"].rings,
  ringCount: presets["Saved organelles v1"].ringCount,
  complexity: presets["Saved organelles v1"].complexity,
  persistence: presets["Saved organelles v1"].persistence,
  excitation: presets["Saved organelles v1"].excitation,
  energy: presets["Saved organelles v1"].energy,
  targetMass: 0.115,
  autoRegulate: true,
  brush: 9,
};

const regulator = {
  integral: 0,
  bias: 0,
  mu: params.mu,
  sigma: params.sigma,
  energy: params.energy,
};

let running = true;
let pointerDown = false;
let lastFrame = performance.now();
let frameCounter = 0;
let fpsClock = performance.now();
let kernelSum = 1;
let front = 0;

function showFatalError(message) {
  const error = document.createElement("pre");
  error.className = "fatal-error";
  error.textContent = `WebGL ошибка:\n${message}`;
  canvas.replaceWith(error);
  throw new Error(message);
}

if (!gl) {
  showFatalError("Нужен браузер с поддержкой WebGL2.");
}

const vertexShader = `#version 300 es
in vec2 aPosition;
out vec2 vUv;

void main() {
  vUv = aPosition * 0.5 + 0.5;
  gl_Position = vec4(aPosition, 0.0, 1.0);
}`;

const stepShader = `#version 300 es
precision highp float;

uniform sampler2D uState;
uniform float uDt;
uniform float uMu;
uniform float uSigma;
uniform float uKernelSum;
uniform float uTime;
uniform float uComplexity;
uniform float uPersistence;
uniform float uExcitation;
uniform float uEnergy;
uniform float uGrowthBias;
uniform int uRadius;
uniform int uRingCount;
uniform vec3 uRings;

out vec4 outColor;

float kernelCore(float r) {
  if (r <= 0.0 || r >= 1.0) {
    return 0.0;
  }

  return exp(4.0 - 1.0 / (r * (1.0 - r)));
}

float ringWeight(int index) {
  if (index == 0) {
    return uRings.x;
  }

  if (index == 1) {
    return uRings.y;
  }

  return uRings.z;
}

ivec2 wrapCell(ivec2 cell) {
  return ivec2(
    int(mod(float(cell.x + ${GRID_SIZE}), float(${GRID_SIZE}))),
    int(mod(float(cell.y + ${GRID_SIZE}), float(${GRID_SIZE})))
  );
}

float bell(float value, float center, float width) {
  return exp(-pow(value - center, 2.0) / (2.0 * width * width)) * 2.0 - 1.0;
}

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

void main() {
  ivec2 cell = ivec2(gl_FragCoord.xy);
  float potential = 0.0;
  float innerPotential = 0.0;
  float outerPotential = 0.0;
  float innerSum = 0.0;
  float outerSum = 0.0;

  for (int y = -${MAX_RADIUS}; y <= ${MAX_RADIUS}; y++) {
    for (int x = -${MAX_RADIUS}; x <= ${MAX_RADIUS}; x++) {
      if (abs(x) > uRadius || abs(y) > uRadius) {
        continue;
      }

      float distance = length(vec2(float(x), float(y))) / float(uRadius);
      if (distance > 1.0) {
        continue;
      }

      float ringPosition = distance * float(uRingCount);
      int ringIndex = min(uRingCount - 1, int(floor(ringPosition)));
      float localR = ringPosition - float(ringIndex);
      float weight = kernelCore(localR) * ringWeight(ringIndex);
      float sampleValue = texelFetch(uState, wrapCell(cell + ivec2(x, y)), 0).r;
      float innerWeight = weight * (1.0 - smoothstep(0.05, 0.62, distance));
      float outerWeight = weight * smoothstep(0.32, 1.0, distance);
      potential += sampleValue * weight;
      innerPotential += sampleValue * innerWeight;
      outerPotential += sampleValue * outerWeight;
      innerSum += innerWeight;
      outerSum += outerWeight;
    }
  }

  float center = texelFetch(uState, cell, 0).r;
  float north = texelFetch(uState, wrapCell(cell + ivec2(0, 1)), 0).r;
  float south = texelFetch(uState, wrapCell(cell + ivec2(0, -1)), 0).r;
  float east = texelFetch(uState, wrapCell(cell + ivec2(1, 0)), 0).r;
  float west = texelFetch(uState, wrapCell(cell + ivec2(-1, 0)), 0).r;

  float neighborhood = potential / uKernelSum;
  float inner = innerPotential / max(innerSum, 0.0001);
  float outer = outerPotential / max(outerSum, 0.0001);
  float mainGrowth = bell(neighborhood, uMu, uSigma);
  float innerGrowth = bell(inner, uMu * 0.72 + 0.045, uSigma * 1.85);
  float outerGrowth = bell(outer, uMu * 1.26 + 0.035, uSigma * 2.25);
  float laplacian = north + south + east + west - 4.0 * center;
  float texturePulse = sin(outer * 21.0 + inner * 11.0 + center * 5.0);
  float growth = mainGrowth + uComplexity * (0.48 * innerGrowth - 0.33 * outerGrowth) + uGrowthBias;
  float transport = uExcitation * (0.22 * laplacian + 0.035 * texturePulse * center * (1.0 - center));
  float metabolism = (1.0 - uPersistence) * center * (0.42 + outer);
  vec2 cellPos = vec2(float(cell.x), float(cell.y));
  float spore = step(0.9975, hash(floor(cellPos / 10.0) + floor(uTime * 0.42))) * uEnergy * (1.0 - center);
  float value = clamp(center + uDt * growth + transport - metabolism + spore, 0.0, 1.0);
  outColor = vec4(value, 0.0, 0.0, 1.0);
}`;

const paintShader = `#version 300 es
precision highp float;

uniform sampler2D uState;
uniform vec2 uPoint;
uniform float uRadius;
uniform float uSeed;

out vec4 outColor;

float hash(vec2 p) {
  return fract(sin(dot(p + uSeed, vec2(127.1, 311.7))) * 43758.5453123);
}

void main() {
  ivec2 cell = ivec2(gl_FragCoord.xy);
  float current = texelFetch(uState, cell, 0).r;
  float distance = length(vec2(float(cell.x), float(cell.y)) - uPoint);

  if (distance <= uRadius) {
    float falloff = cos(distance / uRadius * 3.14159265) * -0.5 + 0.5;
    float matter = falloff * (0.45 + 0.55 * hash(vec2(float(cell.x), float(cell.y))));
    current = max(current, matter);
  }

  outColor = vec4(current, 0.0, 0.0, 1.0);
}`;

const renderShader = `#version 300 es
precision highp float;

uniform sampler2D uState;
in vec2 vUv;
out vec4 outColor;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

vec3 palette(float value, float edge, float organs, float nucleus) {
  vec3 background = vec3(0.012, 0.012, 0.018);
  vec3 cytoplasm = vec3(0.24, 0.42, 0.34) * value + vec3(0.035, 0.045, 0.055);
  vec3 membrane = vec3(0.50, 0.62, 0.70);
  vec3 organelle = mix(vec3(1.0, 0.48, 0.16), vec3(0.86, 0.20, 0.58), organs);
  vec3 core = vec3(1.0, 0.78, 0.25);

  vec3 color = mix(background, cytoplasm, smoothstep(0.015, 0.45, value));
  color = mix(color, membrane, edge * 0.42);
  color = mix(color, organelle, organs * 0.82);
  color = mix(color, core, nucleus * 0.72);
  return color;
}

void main() {
  float value = texture(uState, vUv).r;
  vec2 texel = vec2(1.0 / float(${GRID_SIZE}));
  float right = texture(uState, vUv + vec2(texel.x, 0.0)).r;
  float left = texture(uState, vUv - vec2(texel.x, 0.0)).r;
  float up = texture(uState, vUv + vec2(0.0, texel.y)).r;
  float down = texture(uState, vUv - vec2(0.0, texel.y)).r;

  float edge = smoothstep(0.035, 0.24, length(vec2(right - left, up - down)));
  float interior = smoothstep(0.18, 0.78, value) * (1.0 - edge * 0.65);

  vec2 cell = vUv * float(${GRID_SIZE});
  vec2 organCell = floor(cell / 7.0);
  vec2 local = fract(cell / 7.0) - 0.5;
  float seed = hash(organCell);
  vec2 organOffset = vec2(cos(seed * 6.2831853), sin(seed * 6.2831853)) * 0.18;
  float organSpot = smoothstep(0.24, 0.04, length(local - organOffset));
  float organStripe = smoothstep(0.82, 1.0, sin(cell.x * 0.55 + cell.y * 0.28 + value * 9.0) * 0.5 + 0.5);
  float organs = interior * max(organSpot * step(0.24, seed), organStripe * 0.35);

  vec2 nucleusCell = fract(cell / 18.0) - 0.5;
  float nucleus = interior * smoothstep(0.26, 0.02, length(nucleusCell)) * smoothstep(0.42, 0.9, value);

  vec3 color = palette(value, edge, organs, nucleus);
  outColor = vec4(color, 1.0);
}`;

const quadBuffer = gl.createBuffer();
const stateTextures = [createStateTexture(), createStateTexture()];
const framebuffer = gl.createFramebuffer();
const readBuffer = new Uint8Array(WORLD_CELLS * 4);
const seedBuffer = new Uint8Array(WORLD_CELLS * 4);

const stepProgram = createProgram(vertexShader, stepShader);
const paintProgram = createProgram(vertexShader, paintShader);
const renderProgram = createProgram(vertexShader, renderShader);

gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
gl.bufferData(
  gl.ARRAY_BUFFER,
  new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
  gl.STATIC_DRAW,
);
gl.disable(gl.BLEND);
gl.disable(gl.DEPTH_TEST);

function createShader(type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);

  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const message = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    showFatalError(message || "Shader compilation failed.");
  }

  return shader;
}

function createProgram(vertexSource, fragmentSource) {
  const program = gl.createProgram();
  gl.attachShader(program, createShader(gl.VERTEX_SHADER, vertexSource));
  gl.attachShader(program, createShader(gl.FRAGMENT_SHADER, fragmentSource));
  gl.linkProgram(program);

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const message = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    showFatalError(message || "Shader link failed.");
  }

  return program;
}

function createStateTexture() {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA8,
    GRID_SIZE,
    GRID_SIZE,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    null,
  );
  return texture;
}

function bindQuad(program) {
  const positionLocation = gl.getAttribLocation(program, "aPosition");
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
  gl.enableVertexAttribArray(positionLocation);
  gl.vertexAttribPointer(positionLocation, 2, gl.FLOAT, false, 0, 0);
}

function drawToTexture(targetTexture) {
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, targetTexture, 0);
  gl.viewport(0, 0, GRID_SIZE, GRID_SIZE);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function activeTexture() {
  return stateTextures[front];
}

function inactiveTexture() {
  return stateTextures[1 - front];
}

function swapTextures() {
  front = 1 - front;
}

function kernelCore(r) {
  if (r <= 0 || r >= 1) {
    return 0;
  }

  return Math.exp(4 - 1 / (r * (1 - r)));
}

function rebuildKernelSum() {
  kernelSum = 0;

  for (let y = -params.radius; y <= params.radius; y += 1) {
    for (let x = -params.radius; x <= params.radius; x += 1) {
      const distance = Math.hypot(x, y) / params.radius;
      if (distance > 1) {
        continue;
      }

      const ringPosition = distance * params.ringCount;
      const ringIndex = Math.min(params.ringCount - 1, Math.floor(ringPosition));
      const localR = ringPosition - ringIndex;
      kernelSum += kernelCore(localR) * params.rings[ringIndex];
    }
  }
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function step() {
  const effectiveMu = params.autoRegulate ? regulator.mu : params.mu;
  const effectiveSigma = params.autoRegulate ? regulator.sigma : params.sigma;
  const effectiveEnergy = params.autoRegulate ? regulator.energy : params.energy;
  const growthBias = params.autoRegulate ? regulator.bias : 0;

  gl.useProgram(stepProgram);
  bindQuad(stepProgram);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, activeTexture());
  gl.uniform1i(gl.getUniformLocation(stepProgram, "uState"), 0);
  gl.uniform1f(gl.getUniformLocation(stepProgram, "uDt"), params.dt);
  gl.uniform1f(gl.getUniformLocation(stepProgram, "uMu"), effectiveMu);
  gl.uniform1f(gl.getUniformLocation(stepProgram, "uSigma"), effectiveSigma);
  gl.uniform1f(gl.getUniformLocation(stepProgram, "uKernelSum"), kernelSum);
  gl.uniform1f(gl.getUniformLocation(stepProgram, "uTime"), performance.now() * 0.001);
  gl.uniform1f(gl.getUniformLocation(stepProgram, "uComplexity"), params.complexity);
  gl.uniform1f(gl.getUniformLocation(stepProgram, "uPersistence"), params.persistence);
  gl.uniform1f(gl.getUniformLocation(stepProgram, "uExcitation"), params.excitation);
  gl.uniform1f(gl.getUniformLocation(stepProgram, "uEnergy"), effectiveEnergy);
  gl.uniform1f(gl.getUniformLocation(stepProgram, "uGrowthBias"), growthBias);
  gl.uniform1i(gl.getUniformLocation(stepProgram, "uRadius"), params.radius);
  gl.uniform1i(gl.getUniformLocation(stepProgram, "uRingCount"), params.ringCount);
  gl.uniform3fv(gl.getUniformLocation(stepProgram, "uRings"), params.rings);
  drawToTexture(inactiveTexture());
  swapTextures();
}

function render() {
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.useProgram(renderProgram);
  bindQuad(renderProgram);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, activeTexture());
  gl.uniform1i(gl.getUniformLocation(renderProgram, "uState"), 0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function paintAt(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const gridX = ((clientX - rect.left) / rect.width) * GRID_SIZE;
  const gridY = (1 - (clientY - rect.top) / rect.height) * GRID_SIZE;

  gl.useProgram(paintProgram);
  bindQuad(paintProgram);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, activeTexture());
  gl.uniform1i(gl.getUniformLocation(paintProgram, "uState"), 0);
  gl.uniform2f(gl.getUniformLocation(paintProgram, "uPoint"), gridX, gridY);
  gl.uniform1f(gl.getUniformLocation(paintProgram, "uRadius"), params.brush);
  gl.uniform1f(gl.getUniformLocation(paintProgram, "uSeed"), Math.random() * 1000);
  drawToTexture(inactiveTexture());
  swapTextures();
}

function wrap(value) {
  return ((Math.floor(value) % GRID_SIZE) + GRID_SIZE) % GRID_SIZE;
}

function writeCell(x, y, value) {
  const cell = (wrap(x) + wrap(y) * GRID_SIZE) * 4;
  seedBuffer[cell] = Math.max(seedBuffer[cell], Math.round(Math.max(0, Math.min(1, value)) * 255));
  seedBuffer[cell + 3] = 255;
}

function addBlob(centerX, centerY, radius, strength = 1) {
  for (let y = -radius; y <= radius; y += 1) {
    for (let x = -radius; x <= radius; x += 1) {
      const distance = Math.hypot(x, y) / radius;
      if (distance > 1) {
        continue;
      }

      const noise = 0.72 + Math.random() * 0.28;
      writeCell(centerX + x, centerY + y, (1 - distance) * strength * noise);
    }
  }
}

function addRing(centerX, centerY, radius, thickness, strength = 1) {
  const outer = radius + thickness;

  for (let y = -outer; y <= outer; y += 1) {
    for (let x = -outer; x <= outer; x += 1) {
      const distance = Math.hypot(x, y);
      const band = Math.abs(distance - radius) / thickness;
      if (band > 1) {
        continue;
      }

      const ripple = 0.75 + 0.25 * Math.sin((Math.atan2(y, x) + distance) * 5);
      writeCell(centerX + x, centerY + y, (1 - band) * strength * ripple);
    }
  }
}

function addWorm(startX, startY, length, angle, strength = 0.9) {
  let x = startX;
  let y = startY;
  let heading = angle;

  for (let i = 0; i < length; i += 1) {
    const radius = 3 + Math.sin(i * 0.37) * 1.5 + Math.random() * 2;
    addBlob(x, y, radius, strength * (0.75 + Math.random() * 0.25));
    heading += (Math.random() - 0.5) * 0.52;
    x += Math.cos(heading) * 4.2;
    y += Math.sin(heading) * 4.2;
  }
}

function addSporeField(count, minRadius, maxRadius, strength = 0.65) {
  for (let i = 0; i < count; i += 1) {
    addBlob(
      Math.random() * GRID_SIZE,
      Math.random() * GRID_SIZE,
      minRadius + Math.random() * (maxRadius - minRadius),
      strength * (0.55 + Math.random() * 0.45),
    );
  }
}

function uploadSeed() {
  for (const texture of stateTextures) {
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      GRID_SIZE,
      GRID_SIZE,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      seedBuffer,
    );
  }

  front = 0;
}

function clearWorld() {
  seedBuffer.fill(0);
  uploadSeed();
  outputs.mass.textContent = "масса 0.000";
}

function seedWorld(kind) {
  seedBuffer.fill(0);

  if (kind === "orbium") {
    addBlob(GRID_SIZE * 0.45, GRID_SIZE * 0.5, 14, 0.95);
    addBlob(GRID_SIZE * 0.53, GRID_SIZE * 0.45, 9, 0.65);
    addBlob(GRID_SIZE * 0.54, GRID_SIZE * 0.57, 7, 0.5);
  } else if (kind === "worms") {
    for (let i = 0; i < 9; i += 1) {
      addWorm(Math.random() * GRID_SIZE, Math.random() * GRID_SIZE, 8 + Math.random() * 10, Math.random() * Math.PI * 2);
    }
    addSporeField(28, 2, 6, 0.45);
  } else if (kind === "bloom") {
    for (let i = 0; i < 7; i += 1) {
      addRing(Math.random() * GRID_SIZE, Math.random() * GRID_SIZE, 8 + Math.random() * 16, 3 + Math.random() * 4, 0.78);
    }
    addSporeField(64, 2, 7, 0.62);
  } else {
    for (let i = 0; i < 6; i += 1) {
      addRing(Math.random() * GRID_SIZE, Math.random() * GRID_SIZE, 7 + Math.random() * 13, 2 + Math.random() * 4, 0.75);
      addWorm(Math.random() * GRID_SIZE, Math.random() * GRID_SIZE, 6 + Math.random() * 9, Math.random() * Math.PI * 2, 0.72);
    }
    addSporeField(90, 1.5, 6, 0.55);
  }

  uploadSeed();
}

function readMass() {
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, activeTexture(), 0);
  gl.readPixels(0, 0, GRID_SIZE, GRID_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, readBuffer);

  let mass = 0;
  for (let i = 0; i < readBuffer.length; i += 4) {
    mass += readBuffer[i] / 255;
  }

  const normalizedMass = mass / WORLD_CELLS;
  outputs.mass.textContent = `масса ${normalizedMass.toFixed(3)}`;
  updateRegulator(normalizedMass);
}

function updateRegulator(currentMass) {
  if (!params.autoRegulate) {
    regulator.integral *= 0.9;
    regulator.bias *= 0.85;
    regulator.mu += (params.mu - regulator.mu) * 0.2;
    regulator.sigma += (params.sigma - regulator.sigma) * 0.2;
    regulator.energy += (params.energy - regulator.energy) * 0.2;
    outputs.regulator.textContent = "регулятор выкл";
    return;
  }

  const error = params.targetMass - currentMass;
  regulator.integral = clamp(regulator.integral + error * 0.08, -0.12, 0.12);

  const correction = clamp(error * 1.65 + regulator.integral * 0.55, -0.22, 0.22);
  const positive = Math.max(0, correction);
  const negative = Math.max(0, -correction);

  regulator.bias = correction;
  regulator.mu = clamp(params.mu - correction * 0.085, 0.05, 0.45);
  regulator.sigma = clamp(params.sigma * (1 + positive * 5.4 - negative * 1.6), 0.005, 0.09);
  regulator.energy = clamp(params.energy + positive * 0.012 - negative * 0.004, 0, 0.018);
  outputs.regulator.textContent = `регулятор ${correction >= 0 ? "+" : ""}${correction.toFixed(3)}`;
}

function setPreset(name) {
  const preset = presets[name];
  Object.assign(params, {
    dt: preset.dt,
    mu: preset.mu,
    sigma: preset.sigma,
    radius: preset.radius,
    rings: preset.rings,
    ringCount: preset.ringCount,
    complexity: preset.complexity,
    persistence: preset.persistence,
    excitation: preset.excitation,
    energy: preset.energy,
  });

  regulator.integral = 0;
  regulator.bias = 0;
  regulator.mu = params.mu;
  regulator.sigma = params.sigma;
  regulator.energy = params.energy;
  syncControls();
  rebuildKernelSum();
  seedWorld(preset.seed);
}

function syncControls() {
  controls.dt.value = params.dt;
  controls.mu.value = params.mu;
  controls.sigma.value = params.sigma;
  controls.radius.value = params.radius;
  controls.brush.value = params.brush;
  controls.autoRegulate.checked = params.autoRegulate;
  controls.targetMass.value = params.targetMass;

  outputs.dt.textContent = params.dt.toFixed(2);
  outputs.mu.textContent = params.mu.toFixed(3);
  outputs.sigma.textContent = params.sigma.toFixed(3);
  outputs.radius.textContent = params.radius;
  outputs.brush.textContent = params.brush;
  outputs.targetMass.textContent = params.targetMass.toFixed(3);
}

function animate(now) {
  if (running) {
    const elapsed = now - lastFrame;
    const steps = Math.min(3, Math.max(1, Math.floor(elapsed / 22)));

    for (let i = 0; i < steps; i += 1) {
      step();
    }
  }

  render();
  frameCounter += 1;

  if (now - fpsClock > 500) {
    outputs.fps.textContent = `${Math.round((frameCounter * 1000) / (now - fpsClock))} fps`;
    readMass();
    frameCounter = 0;
    fpsClock = now;
  }

  lastFrame = now;
  requestAnimationFrame(animate);
}

Object.keys(presets).forEach((name) => {
  const option = document.createElement("option");
  option.value = name;
  option.textContent = name;
  controls.preset.append(option);
});

controls.toggle.addEventListener("click", () => {
  running = !running;
  controls.toggle.textContent = running ? "Пауза" : "Старт";
});

controls.randomize.addEventListener("click", () => {
  seedWorld(presets[controls.preset.value].seed);
});

controls.clear.addEventListener("click", clearWorld);

controls.preset.addEventListener("change", () => {
  setPreset(controls.preset.value);
});

for (const key of ["dt", "mu", "sigma", "brush"]) {
  controls[key].addEventListener("input", () => {
    params[key] = Number(controls[key].value);
    if (key === "mu" || key === "sigma") {
      regulator.integral = 0;
      regulator.bias = 0;
      regulator[key] = params[key];
    }
    syncControls();
  });
}

controls.radius.addEventListener("input", () => {
  params.radius = Number(controls.radius.value);
  syncControls();
  rebuildKernelSum();
});

controls.autoRegulate.addEventListener("change", () => {
  params.autoRegulate = controls.autoRegulate.checked;
  regulator.integral = 0;
  regulator.bias = 0;
  syncControls();
});

controls.targetMass.addEventListener("input", () => {
  params.targetMass = Number(controls.targetMass.value);
  regulator.integral = 0;
  syncControls();
});

canvas.addEventListener("pointerdown", (event) => {
  pointerDown = true;
  canvas.setPointerCapture(event.pointerId);
  paintAt(event.clientX, event.clientY);
});

canvas.addEventListener("pointermove", (event) => {
  if (pointerDown) {
    paintAt(event.clientX, event.clientY);
  }
});

canvas.addEventListener("pointerup", () => {
  pointerDown = false;
});

canvas.addEventListener("pointerleave", () => {
  pointerDown = false;
});

controls.preset.value = "Saved organelles v1";
params.brush = 9;
setPreset("Saved organelles v1");
requestAnimationFrame(animate);
