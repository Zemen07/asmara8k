// Draco-compress GLBs: node scripts/draco.mjs outDir a.glb b.glb
import {NodeIO} from '@gltf-transform/core';import {KHRDracoMeshCompression} from '@gltf-transform/extensions';import {draco,dedup,prune} from '@gltf-transform/functions';import draco3d from 'draco3dgltf';import path from 'path';import fs from 'fs';
const io=new NodeIO().registerExtensions([KHRDracoMeshCompression]).registerDependencies({'draco3d.encoder':await draco3d.createEncoderModule(),'draco3d.decoder':await draco3d.createDecoderModule()});
const [out,...f]=process.argv.slice(2);fs.mkdirSync(out,{recursive:true});
for(const p of f){const d=await io.read(p);await d.transform(prune({keepAttributes:true}),draco({method:'edgebreaker',quantizePosition:14,quantizeNormal:10,quantizeColor:8,quantizeTexcoord:14,quantizeGeneric:10}));const o=path.join(out,path.basename(p));await io.write(o,d);console.log(o,fs.statSync(p).size>>10,'->',fs.statSync(o).size>>10,'KB');}
