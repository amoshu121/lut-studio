// Lightweight CPU inference matching adaptive.py. Images stay in this tab.
function adaptiveTable(rgba, weights) {
  const stats=new Float32Array(12);
  let features=new Float32Array(3*48*48);
  for(let c=0;c<3;c++){
    for(let j=0;j<2304;j++){
      const x=rgba[4*j+c]/127.5-1;
      features[2304*c+j]=x;
      stats[c]+=x/2304;stats[3+c]+=x*x/2304;
      stats[6+c]+=Math.max(0,x-.6)/2304;
      stats[9+c]+=Math.max(0,-x-.6)/2304;
    }
  }
  function conv(input,side,inC,outC,kernel,id){
    const size=side/2,pad=kernel>>1;
    const w=weights['encoder.'+id+'.weight'],b=weights['encoder.'+id+'.bias'];
    const out=new Float32Array(outC*size*size);
    for(let c=0;c<outC;c++)for(let y=0;y<size;y++)for(let x=0;x<size;x++){
      let v=b[c];
      for(let d=0;d<inC;d++)for(let i=0;i<kernel;i++){
        const row=2*y+i-pad;
        if(row<0||row>=side)continue;
        for(let j=0;j<kernel;j++){
          const col=2*x+j-pad;
          if(col>=0&&col<side)v+=input[(d*side+row)*side+col]*w[((c*inC+d)*kernel+i)*kernel+j];
        }
      }
      out[(c*size+y)*size+x]=v/(1+Math.exp(-v));
    }
    return out;
  }
  features=conv(features,48,3,12,5,0);
  features=conv(features,24,12,24,3,2);
  features=conv(features,12,24,32,3,4);
  const z=new Float32Array(44);
  for(let i=0;i<features.length;i++)z[Math.floor(i/36)]+=features[i]/36;
  z.set(stats,32);
  const weight=(id,suffix)=>weights['decoder.coefficients.'+id+'.'+suffix];
  function linear(x,id){
    const w=weight(id,'weight');
    return weight(id,'bias').map((b,j)=>x.reduce((v,a,i)=>v+a*w[j*x.length+i],b));
  }
  const h=linear(z,0),mean=h.reduce((s,v)=>s+v,0)/64;
  const sd=Math.sqrt(h.reduce((s,v)=>s+(v-mean)**2,0)/64+1e-5);
  const act=h.map((v,i)=>{
    const x=(v-mean)/sd*weight(1,'weight')[i]+weight(1,'bias')[i];
    // GELU via a polynomial approximation of erf.
    const t=Math.abs(x)/Math.SQRT2,p=1/(1+.3275911*t);
    const erf=1-(((((1.061405429*p-1.453152027)*p)+1.421413741)*p-.284496736)*p+.254829592)*p*Math.exp(-t*t);
    return .5*x*(1+Math.sign(x)*erf);
  });
  const alpha=linear(act,3).map(v=>Math.tanh(v)/8),basis=weights['decoder.bases'];
  const table=new Float32Array(2187);
  for(let i=0;i<729;i++){
    const r=i%9,g=Math.floor(i/9)%9,b=Math.floor(i/81);
    for(let c=0;c<3;c++){
      const j=3*(81*r+9*g+b)+c;
      const delta=alpha.reduce((v,a,k)=>v+a*basis[2187*k+j],0);
      table[3*i+c]=i===0?0:i===728?1:Math.min(1,Math.max(0,[r,g,b][c]/8+Math.tanh(delta)));
    }
  }
  return table;
}
