const fs=require('fs'),pw=require('playwright');
(async()=>{const browser=await pw.chromium.launch({channel:'chrome',headless:true});let page=await browser.newPage();
let titles=fs.readFileSync('图题目录.txt','utf8').trim().split('\n');
let html='<meta charset=utf-8><style>@page{size:300mm 240mm;margin:0}body{margin:0;font-family:Arial,"Hiragino Sans GB",sans-serif;color:#183753}section{width:300mm;height:239.8mm;break-after:page;display:flex;align-items:center;justify-content:center;flex-direction:column}svg{width:272mm;height:auto}footer{font-size:21px;margin-top:6mm}</style>';
for(let title of titles){let n=title.split(' ')[0];html+='<section>'+fs.readFileSync('SVG/'+n+'.svg','utf8')+'<footer>'+title+'</footer></section>'}
await page.setContent(html);await page.pdf({path:'第一阶段插图预览.pdf',printBackground:true,preferCSSPageSize:true});await browser.close()})()
