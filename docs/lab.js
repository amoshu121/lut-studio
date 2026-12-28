const $=id=>document.getElementById(id), buttons=[...document.querySelectorAll('.grade')];
const tables={},raw=$('input'),result=$('result');
const side=table=>Math.round(Math.cbrt(table.length/3));
let selected='adaptive',imageData,graded,frame,example,version=0,network;
function grade(input, table) {
  const dst=new ImageData(input.width,input.height), x=input.data,y=dst.data;
  const n=side(table),last=n-1,dy=n*3,dz=n*dy;
  for(let p=0;p<x.length;p+=4) {
    const r=x[p]*last/255,g=x[p+1]*last/255,b=x[p+2]*last/255;
    const u=Math.min(last-1,r|0),v=Math.min(last-1,g|0),w=Math.min(last-1,b|0);
    const i=u*3+v*dy+w*dz,R=r-u,G=g-v,B=b-w;
    for(let k=0;k<3;k++){
      const a=i+k, t=table;
      const lo=((1-R)*t[a]+R*t[a+3])*(1-G)+((1-R)*t[a+dy]+R*t[a+dy+3])*G;
      const hi=((1-R)*t[a+dz]+R*t[a+dz+3])*(1-G)+((1-R)*t[a+dz+dy]+R*t[a+dz+dy+3])*G;
      y[p+k]=255*(lo*(1-B)+hi*B);
    }
    y[p+3]=x[p+3];
  }
  return dst;
}
function render() {
  if(!graded)return;
  const amount=Number($('level').value)/100;
  $('percent').textContent=Math.round(amount*100)+'%';
  const ctx=result.getContext('2d'),d=ctx.createImageData(imageData.width,imageData.height);
  for(let i=0;i<d.data.length;i++)d.data[i]=imageData.data[i]*(1-amount)+graded.data[i]*amount;
  ctx.putImageData(d,0,0);
}
function select(name){
  if(!imageData)return;
  selected=name;
  for(const btn of buttons)btn.setAttribute('aria-pressed',String(btn.dataset.name===name));
  $('active').textContent=name;
  $('grid').textContent=side(tables[name])+'³';
  graded=grade(imageData,tables[name]);
  render();
}
function show(img){
  const factor=Math.min(1,1920/Math.max(img.width,img.height));
  const w=Math.max(1,Math.round(img.width*factor)),h=Math.max(1,Math.round(img.height*factor));
  for(const c of [raw,result]){c.width=w;c.height=h}
  $('stage').style.aspectRatio=w/h>1.2?w+'/'+h:'1/1';
  const ctx=raw.getContext('2d');ctx.drawImage(img,0,0,w,h);imageData=ctx.getImageData(0,0,w,h);
  const thumb=document.createElement('canvas');thumb.width=thumb.height=48;
  const small=thumb.getContext('2d');small.imageSmoothingQuality='high';
  small.drawImage(img,0,0,48,48);
  tables.adaptive=adaptiveTable(small.getImageData(0,0,48,48).data,network);
  for(const btn of buttons){
    const c=btn.querySelector('canvas');c.width=128;c.height=78;
    const s=Math.max(128/w,78/h),q=c.getContext('2d');
    q.drawImage(raw,(128-w*s)/2,(78-h*s)/2,w*s,h*s);
    q.putImageData(grade(q.getImageData(0,0,128,78),tables[btn.dataset.name]),0,0);
  }
  $('status').textContent=w+' × '+h+'   ·   Drag to compare';
  select(selected);
}
function download(blob,name){
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),3000);
}
$('split').oninput=()=>$('stage').style.setProperty('--x',$('split').value+'%');
$('level').oninput=()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(render)};
$('save').onclick=()=>{if(graded){render();result.toBlob(blob=>download(blob,selected+'.png'))}};
$('export').onclick=()=>{
  if(!graded)return;
  const n=side(tables[selected]),a=Number($('level').value)/100,lines=['LUT_3D_SIZE '+n];
  for(let i=0;i<n**3;i++)lines.push([0,1,2].map(k=>((1-a)*(Math.floor(i/n**k)%n)/(n-1)+a*tables[selected][3*i+k]).toFixed(8)).join(' '));
  download(new Blob([lines.join('\n')+'\n'],{type:'text/plain'}),selected+'-'+$('level').value+'.cube');
};
$('file').onchange=async e=>{
  const file=e.target.files[0];if(!file||!example)return;
  const id=++version;
  try{const img=await createImageBitmap(file);if(id===version)show(img);img.close()}
  catch{$('status').textContent='Unable to load this photo.'}e.target.value='';
};
$('reset').onclick=()=>{if(!example)return;version++;$('level').value=100;$('split').value=45;$('split').oninput();selected='adaptive';show(example)};
async function init(){
  network=await (await fetch('adaptive.json')).json();
  for(const btn of buttons){
    if(btn.dataset.name==='adaptive'){btn.onclick=()=>select('adaptive');continue}
    const name=btn.dataset.name, file=await fetch(name+'.cube');
    if(!file.ok)throw Error(name);
    const values=(await file.text()).trim().split('\n').slice(1).join(' ').split(/\s+/).map(Number);
    if(values.length!==3*(name==='reflection'?33:9)**3||!values.every(Number.isFinite))throw Error('Invalid grid');
    tables[name]=values;btn.onclick=()=>select(name);
  }
  const img=new Image();img.src='reflection.jpg';await img.decode();example=img;show(img);
}
init().catch(()=>$('status').textContent='Loading failed. Refresh to retry.');
