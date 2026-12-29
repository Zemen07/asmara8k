// Rewrite .bin/.glb/.ktx2 files as {"base64": ...} JSON for hosts that only serve standard web file types.
import fs from 'fs';import path from 'path';
const walk=d=>fs.readdirSync(d,{withFileTypes:true}).flatMap(e=>e.isDirectory()?walk(path.join(d,e.name)):[path.join(d,e.name)]);let n=0;
for(const f of walk(process.argv[2]))if(/\.(bin|glb|ktx2)$/.test(f)){fs.writeFileSync(f+'.json',JSON.stringify({base64:fs.readFileSync(f).toString('base64')}));fs.unlinkSync(f);n++;}else if(/\.woff$/.test(f))fs.unlinkSync(f); // every target browser reads the .woff2 copy
console.log(n,'binaries packed');
