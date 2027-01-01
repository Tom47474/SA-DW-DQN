const fs=require('fs'),pw=require('playwright'),sharp=require('sharp');
fs.mkdirSync("缩略图",{recursive:true});
(async()=>{
const browser=await pw.chromium.launch({channel:'chrome',headless:true});
let p=await browser.newPage({deviceScaleFactor:3,viewport:{width:1200,height:900}});
for(const name of fs.readdirSync('SVG').filter(x=>x.endsWith('.svg')).sort()){
let src=fs.readFileSync('SVG/'+name,'utf8')
await p.setContent('<style>body{margin:0}svg{display:block}</style>'+src)
let issues=await p.evaluate(async()=>{await document.fonts.ready;let a=[...document.querySelectorAll('text')],results=[]
for(let [j,e] of a.entries()){
let r=e.getBBox(),l=+e.dataset.limit
if((l&&r.width>l)||r.x<0||r.x+r.width>1200)results.push([e.textContent,r.width,l])
for(let f of a.slice(j+1)){let z=f.getBBox();if(Math.min(z.x+z.width,r.x+r.width)-Math.max(z.x,r.x)>3&&Math.min(z.y+z.height,r.y+r.height)-Math.max(z.y,r.y)>5)results.push([e.textContent,f.textContent])}
}return results})
if(issues.length)console.log(name,issues)
const img=await p.locator('svg').screenshot({timeout:9000})
const n=name.slice(0,-4)+'.png'
await sharp(img).withMetadata({density:600}).png().toFile('PNG/'+n)
await sharp(img).resize(410,300,{fit:'contain',background:'white'}).toFile('缩略图/'+n)
}
await browser.close()
})().catch(e=>{console.log(e);process.exit(1)})
