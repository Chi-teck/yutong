# Yutong ZK6128H 3D model

A detailed 3D model of the Yutong ZK6128H coach in a hangar, shown in a single HTML page that works offline. Python
scripts model everything in Blender, and three.js draws it in the browser.

**[See the bus](https://chi-teck.github.io/yutong/)** (about 18 MB)

The bus is modelled on the real vehicle, not imagined: its shape and details were recreated from hundreds of photos
found on the internet.

## Requirements

- [Blender](https://www.blender.org/download/) 5.3, available as `blender` on the command line
- Python 3 with NumPy and Pillow
- Node.js with npm
- [Task](https://taskfile.dev/installation/)

## Build

```bash
task install   # Installs the npm packages, once after cloning
task build     # Builds the bus, the hangar and the page
```

The result is `dist/yutong.html`, a file of about 18 MB. Open it in a browser; it needs no server and no network.

- `task page` rebuilds only the page in 5 seconds, after changes in `src/page`.
- `task light` works out the light again in 3.5 minutes, after changes in the hangar or in the outline of the bus.
  If the bus changed, run `task build` first.

## Check

`task shoot` takes pictures of the finished page from eight sides and saves them in `build/pictures`. It also prints
errors, network use and the time to draw a frame. It needs Google Chrome and
[playwright-cli](https://github.com/microsoft/playwright-cli): `npm install -g @playwright/cli`.

## License

[MIT](LICENSE). It covers the code and the model, not the Yutong name and logo, which belong to their owner.
