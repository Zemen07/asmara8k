# Asmara 8K

Walkable 3D reconstruction of downtown Asmara, starting at Cinema Impero. React, TypeScript, Three.js (WebGPU with WebGL 2 fallback), MapLibre.

## Run

    npm install
    npm run dev        # development
    npm run build      # static site in dist/
    npm run preview    # serve dist/ on port 4173
    npm test           # browser tests against port 4173 (needs Playwright)

`npm test` accepts groups: `shops places walk modes map interior ui mobile memory mirror doors fountain talk fx smooth drive transit rooms tools mariam recover capture webgpu`.

## Deploy

`dist/` is a plain static site with no server code or keys. `netlify.toml` and `vercel.json` are included: import the repository, or drag `dist/` onto Netlify Drop.

`npm run build:packed` writes `dist-packed/`, which stores binaries as JSON for hosts that refuse `.bin`, `.glb` and `.ktx2`.

## Data pipeline

`scripts/` holds the numbered Python steps. The order of the last three is 05, 10, 09. Output goes to `public/world`. URL options: `?gl` forces WebGL, `?q=low|medium|high|ultra|cinematic` picks the preset.

## Accuracy

- Footprints, streets, terrain and most heights come from survey and satellite data within 2 km of the cinema.
- Cinema Impero's exterior and lobby were modelled from photographs. Its auditorium is an artistic reconstruction.
- The three blocks facing the cinema (`src/engine/opposite.ts`) follow photographs of Palazzo Amoroso, the Rosina Caffè corner and the Mata Street house.
- Harnet Avenue west and east of the cinema (`src/engine/avenue.ts`: Freedom Pharmacy corner, the long yellow block, Palazzo Falletta, Ministry of Education, Café Cathedral building, Municipality, High Court, Palazzo Mutton, Palazzo Bahobesci) follows photographs and the UNESCO nomination dossier on the sides they show.
- The Catholic Cathedral with its loggias, pavilions and climbable steps, and the Asmara Theatre with its shops and garden stairs, are in `src/engine/civic.ts`.
- `src/engine/markethall.ts`: inside Markato (the fish market building). The front wall, doorway and window band follow photographs of the outside; the rest is estimated. The fish (`FISH`) are groups named in FAO surveys of the Eritrean catch; no species list for this market was found.
- `src/engine/market.ts`: Markato (the fish market), the Mercato and the two vegetable halls, on their OpenStreetMap outlines, after Wikimedia Commons photographs. Senafe Street keeps estimated fronts: no freely usable photograph was found. Landmarks list large triangles first, so distant ones skip tiny pieces (`bySize` in `landmarks.ts`).
- The buildings beside the cinema and the Portico corner (`src/engine/harnet.ts`) follow photographs on their visible sides.
- Street life: `life.ts` (residents, café, taxi, bus, doors), `ride.ts` (driving, cycling), `transit.ts` (bus lines and signals with sources), `churches.ts` (interiors), `audit.ts` (evidence outlines, measuring, photo comparison), `evidence.ts` (vehicles).
- `public/compare/` holds four resized Wikimedia Commons photographs; authors and licences are in `audit.ts` and shown in the tool.
- Enda Mariam (`src/engine/mariam.ts`) follows photographs on its visible sides; the mosaics are simplified drawings.
- Fiat Tagliero (`src/engine/tagliero.ts`) and the Grand Mosque with its sunken square (`src/engine/grandmosque.ts`) stand on mapped outlines and follow Wikimedia Commons photographs. Heights are scaled from photographs; the unphotographed sides, and the depth of the square, are estimated.
- Bahti Meskerem (`src/engine/bahti.ts`) and Cinema Roma, Nakfa House, Meda Eritrea and City Park (`src/engine/places.ts`): mapped positions and outlines; looks follow photographs where any were found. Heights are estimated, and City Park's look is estimated throughout. Sources are at the top of each file.
- Barka, Semaetat and the Enda Mariam church school (`src/engine/schools.ts`): mapped outlines; Barka follows photographs, the other two are estimated in detail.
- `footing.ts`: distance to walls and kerbs, used for soft shade, dust and wear on the ground.
- All other facades are generated, including the remaining landmarks.
- Temesgen Pension has no verified location and is not placed.

## Licences

OpenStreetMap contributors (ODbL), Overture Maps, Google Open Buildings (CC BY 4.0), Microsoft ML Buildings (ODbL), Copernicus DEM and Sentinel-2. Keep the attributions on the map and in About.

Search also accepts coordinates and OpenStreetMap or Google Maps links (`src/engine/coords.ts`).

## Models

- People: `scripts/20`–`23` (MakeHuman base, CC0; see `public/people/LICENCES.md`), drawn by `src/engine/humans.ts`. Distant people use `public/models/people.glb`.
- Vehicles: `scripts/24_vehicles.py` and `24b_pack_vehicles.py` build bodies, glass, cabins and wheels in Blender. Palms: `scripts/25_palms.py`.
- `tests/studio/` holds two pages that show people or vehicles alone, using the site's own materials.

## Rendering

- `detail.ts`: procedurally built grass, stones, leaves, dishes, aerials and vents, drawn with instancing. `worldgen.ts` adds ridge caps, gutters, stair heads and window grilles.
- `materials.ts`: PBR layers (colour, normal, roughness, height). Height drives parallax and cavity shading; texture repeats are hidden by jumping whole tiles. Also Rayleigh and Mie aerial perspective.
- `fx.ts`: planar reflection (wet ground, cinema floor), camera motion blur, colour grading cubes.
- `clouds.ts`, `noise.ts`: ray-marched clouds, drawn into a dome map a strip at a time. `shafts.ts`: sun shafts, lamp haze, projector beam.
- Glow uses only the emissive output of each material (`glows()` in `materials.ts`).
- Every effect has a control in Settings. `Engine.govern()` checks frame times twice a second. When they are too long it lowers sharpness, then crowd and near detail, then moves to the next lighter mode and remembers it. A mode picked by hand is kept.
- Loading: all first downloads start together, with 256 px surfaces. The visit begins once the streets within 70 m are complete; sharper surfaces, the detailed people and the map follow (`Engine.finish()`). New streets reach the graphics card one piece per frame.
- Memory: `World.free()` tells the renderer when a street's meshes are gone, `Engine.release()` and `sweep()` give back the buffers of the previous picture setup. If the graphics card gives up, the page reloads itself once, in the lightest mode at the same place; if the browser closed the page, the next visit starts lighter. Phones get a small map drawn from data already loaded.
- Distant shadow cascades refresh in turn, reflections every second frame below Ultra, and window reflections run in High and above.
- `surface.ts`: procedural noise textures, soft sun shadows (blur grows with distance from the caster), and the lighting model for light through leaves and skin and the Fresnel rim.
- `fountain.ts`: Mai Jah Jah, modelled from photographs; water, falling sheets and caustics. Dry until a visitor turns it on.
- `worldgen.ts` `ornament()`: procedural facade orders for ordinary buildings.
- Fog is a weather setting: a ground layer in `fogFn`, with drifting banks marched in `shafts.ts`.
- Planar reflections: `Mirror` draws one mirrored picture per frame, for the ground or for the row of windows in view (`World.front()`), taking turns when both are needed. The visit starts just after rain so puddles show at once; Time & weather has a dry option.


## Photographed surfaces

Poly Haven, CC0: painted_plaster_wall, corrugated_iron_02, rusty_corrugated_iron, concrete_floor_worn_001, brick_wall_10, clay_roof_tiles_02, asphalt_04, brown_mud_dry, withered_grass, sparse_grass, plaster_grey_04. Generic stand-ins, not photographs of Asmara. `scripts/06_textures.py <work> <toktx> <folder of 1k scans>` packs them.
