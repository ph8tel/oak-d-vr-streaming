before:
/static
  index.html
  index.js
  controllers.js
  logging.js
after:
/client
  /src
    main.js
    xr/
    hud/
    state/
    webrtc/
    di/
  index.html
  vite.config.js
  package.json

/static
  /build
    (compiled JS/CSS from Vite)

1. Install the toolchain
Inside /client:

```bash
npm init -y
npm install svelte three vite @sveltejs/vite-plugin-svelte
npm install -D vitest @vitest/ui @vitest/coverage-v8
npm install -D @testing-library/svelte @testing-library/dom

```
package.json:
```json{
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "test": "vitest",
    "test:ui": "vitest --ui"
  }
}
```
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
tests/setup.js
```js
import '@testing-library/jest-dom';
```
This gives you DOM matchers like toBeInTheDocument().
What you can test cleanly with Vitest
 State machine logic
Your controller state machine is pure logic → perfect for unit tests.

```js
import { describe, it, expect } from 'vitest';
import { createControllerStateMachine } from '../src/state/controllerSM.js';

describe('controller state machine', () => {
  it('transitions from idle → driving', () => {
    const sm = createControllerStateMachine();
    sm.handle('joystickMove');
    expect(sm.state).toBe('driving');
  });
});
```
DI containers are trivial to test:

js
import { register, resolve } from '../src/di/container.js';

it('registers and resolves dependencies', () => {
  register('test', 42);
  expect(resolve('test')).toBe(42);
});
 Svelte components (HUD elements)
Testing-library + Vitest makes this easy:

js
import { render } from '@testing-library/svelte';
import FanStatus from '../src/hud/FanStatus.svelte';

it('shows 75% when fanSpeed=75', () => {
  const { getByText } = render(FanStatus, { fanSpeed: 75 });
  expect(getByText('75%')).toBeInTheDocument();
});
 Three.js HUD renderer
You can test:

geometry creation

material updates

subscription to Svelte stores

Example:

js
import { hudStore } from '../src/state/hudStore.js';
import { createHudRenderer } from '../src/hud/hudRenderer.js';

it('updates icon color when fan speed changes', () => {
  const hud = createHudRenderer();
  hudStore.set({ fanSpeed: 100 });
  expect(hud.fanIcon.material.color.getHex()).toBe(0xff0000);
});
 WebRTC glue (mocked)
Because you’re using DI, you can inject a fake data channel:

js
const mockDC = { send: vi.fn() };
register('dataChannel', mockDC);

controller.sendFanSpeed(75);
expect(mockDC.send).toHaveBeenCalled();

2. Create vite.config.js
import { svelte } from '@sveltejs/vite-plugin-svelte';

export default {
  plugins: [svelte()],
  build: {
    outDir: '../static/build',
    emptyOutDir: true
  }
};

3. Create main.js
```js
import { startXR } from './xr/xrSession.js';
import { container } from './di/container.js';

startXR(container);

```
4. Run the dev server during development

```bash
npm run dev
```

5. Build for production
```bash
npm run build
```
This outputs everything into /static/build/.

Your Python server doesn’t change at all.

create a simple DI container:
```js
export const container = new Map();

export function register(key, value) {
  container.set(key, value);
}

export function resolve(key) {
  return container.get(key);
}

```
Then modules register themselves:

```js
register('hudState', createHudState());
register('webrtc', createWebRTCConnection());
register('controllerSM', createControllerStateMachine());
```
And other modules consume them:

```js
const hudState = resolve('hudState');
hudState.setFanSpeed(75);
```
How the curved HUD fits in
You’ll build:

A Svelte store for HUD state

A Three.js HUD renderer that subscribes to the store

A curved mesh attached to the XR camera

```js
camera.add(hudGroup);
hudGroup.position.set(0, 0, -1.2);

```
Use JSDoc types instead of full TypeScript.

Example:

```js
/**
 * @typedef {Object} HudState
 * @property {number} fanSpeed
 * @property {number} escPower
 */

/** @type {HudState} */
export const hudState = {
  fanSpeed: 0,
  escPower: 0
};
```
How testing + DI + Svelte + Three.js fit together
Your architecture becomes:

Svelte stores hold HUD state

Three.js HUD renderer subscribes to stores

Controller state machine emits events

WebRTC module sends commands

Vitest tests each piece in isolation

DI container wires everything together