Below is a complete scaffold you can drop into a new /client directory. It includes:

Vite config

Svelte setup

DI container

State machine scaffold

Three.js XR bootstrap

HUD renderer scaffold

Vitest config + example tests

A minimal curved HUD placeholder

Project structure
```Code
client/
  package.json
  vite.config.js
  vitest.config.js

  index.html

  src/
    main.js

    di/
      container.js

    state/
      hudStore.js
      controllerSM.js

    xr/
      xrSession.js
      controllers.js

    hud/
      HudRoot.svelte
      hudRenderer.js

    webrtc/
      connection.js
      dataChannel.js

  test/
    setup.js
    hudStore.test.js
    controllerSM.test.js
```
This is intentionally minimal but complete.
Vite + Svelte setup
package.json
```json
{
  "name": "vr-client",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "test": "vitest",
    "test:ui": "vitest --ui"
  },
  "devDependencies": {
    "@sveltejs/vite-plugin-svelte": "^3.0.0",
    "svelte": "^4.0.0",
    "three": "^0.162.0",
    "vite": "^5.0.0",
    "vitest": "^1.2.0",
    "@vitest/ui": "^1.2.0",
    "@vitest/coverage-v8": "^1.2.0",
    "@testing-library/svelte": "^4.0.0",
    "@testing-library/dom": "^9.0.0"
  }
}
```
vite.config.js
```js
import { svelte } from '@sveltejs/vite-plugin-svelte';

export default {
  plugins: [svelte()],
  build: {
    outDir: '../static/build',
    emptyOutDir: true
  }
};
```
Vitest setup
vitest.config.js
```js
import { defineConfig } from 'vitest/config';
import { svelte } from '@sveltejs/vite-plugin-svelte';

export default defineConfig({
  plugins: [svelte()],
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: './test/setup.js'
  }
});
```
test/setup.js
```js
import '@testing-library/jest-dom';
```
Dependency Injection container
src/di/container.js
```js
export const container = new Map();

export function register(key, value) {
  container.set(key, value);
}

export function resolve(key) {
  return container.get(key);
}
```
This is intentionally simple and flexible.

State management
src/state/hudStore.js
```js
import { writable } from 'svelte/store';

export const hudState = writable({
  fanSpeed: 0,
  escPower: 0,
  mode: 'idle'
});
```
src/state/controllerSM.js
```js
export function createControllerStateMachine() {
  let state = 'idle';

  function handle(event) {
    if (state === 'idle' && event === 'joystickMove') state = 'driving';
    if (state === 'driving' && event === 'stop') state = 'idle';
  }

  return {
    get state() { return state; },
    handle
  };
}
```
XR bootstrap
src/xr/xrSession.js
```js
import * as THREE from 'three';
import { resolve } from '../di/container.js';
import { createHudRenderer } from '../hud/hudRenderer.js';

export async function startXR() {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.xr.enabled = true;

  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera();

  const hud = createHudRenderer(camera);
  scene.add(camera);

  function animate() {
    renderer.setAnimationLoop(() => {
      hud.update();
      renderer.render(scene, camera);
    });
  }

  animate();
}
```
HUD renderer scaffold
src/hud/hudRenderer.js
```js
import * as THREE from 'three';
import { hudState } from '../state/hudStore.js';

export function createHudRenderer(camera) {
  const hudGroup = new THREE.Group();
  camera.add(hudGroup);

  hudGroup.position.set(0, 0, -1.2);

  const iconGeo = new THREE.PlaneGeometry(0.1, 0.1);
  const iconMat = new THREE.MeshBasicMaterial({ color: 0xffffff });

  const icon = new THREE.Mesh(iconGeo, iconMat);
  hudGroup.add(icon);

  let currentState = {};

  hudState.subscribe(state => {
    currentState = state;
  });

  function update() {
    icon.material.color.setHex(currentState.fanSpeed > 0 ? 0x00ff00 : 0xffffff);
  }

  return { update };
}
```
Svelte HUD root component
src/hud/HudRoot.svelte
```svelte
<script>
  import { hudState } from '../state/hudStore.js';
</script>

<div class="hud">
  <p>Fan: {$hudState.fanSpeed}%</p>
  <p>ESC: {$hudState.escPower}</p>
  <p>Mode: {$hudState.mode}</p>
</div>

<style>
  .hud {
    position: absolute;
    top: 10px;
    left: 10px;
    color: white;
  }
</style>
```
This is optional—useful for debugging outside XR.

WebRTC glue
src/webrtc/dataChannel.js
```js
import { register } from '../di/container.js';

export function createDataChannel(pc) {
  const dc = pc.createDataChannel("poseData", { ordered: true, maxRetransmits: 0 });
  register('dataChannel', dc);
  return dc;
}
```
Example tests
test/hudStore.test.js
```js
import { hudState } from '../src/state/hudStore.js';

it('updates fan speed', () => {
  let value;
  const unsub = hudState.subscribe(v => value = v);

  hudState.update(s => ({ ...s, fanSpeed: 75 }));
  expect(value.fanSpeed).toBe(75);

  unsub();
});
```
test/controllerSM.test.js
```js
import { createControllerStateMachine } from '../src/state/controllerSM.js';

it('transitions idle → driving', () => {
  const sm = createControllerStateMachine();
  sm.handle('joystickMove');
  expect(sm.state).toBe('driving');
});
```
Closing thought
This scaffold gives you:

A real module system

DI for testability

Svelte for reactive HUD state

Three.js for XR rendering

Vitest for unit testing

A clean path to build the curved HUD