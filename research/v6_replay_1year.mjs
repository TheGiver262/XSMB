// Historical replay only. Run: node research/v6_replay_1year.mjs data/upstream/xsmb-2-digits.csv
import {readFileSync} from 'node:fs';
function replay(csv){
 const from="2025-11-29",to="2026-11-28",p0=1-.99**27,baseline=.43895690001767923;
 const rows=csv.trim().split(/\r?\n/).slice(1).map(s=>{const [date,...v]=s.split(",");if(v.some(z=>!/^\d{1,2}$/.test(z)))throw Error("bad suffix "+date);return {date,v:v.map(Number)}}).filter(x=>x.date<=to);
 if(rows.some((x,i)=>x.v.length!==27||x.v.some(n=>!Number.isInteger(n)||n<0||n>99)||(i&&rows[i-1].date>=x.date)))throw Error("invalid data");
 const start=rows.findIndex(x=>x.date>=from),selStart=start-1095;if(selStart<1825||rows.at(-1).date!==to)throw Error("incomplete interval");
 const fixed=[
 ["V5",[.045,.225,.135,.135,.36,.05,.05,0,0,0,0,0]],["long_hot",[1,0,0,0,0,0,0,0,0,0,0,0]],["short_hot",[0,.4,.3,.3,0,0,0,0,0,0,0,0]],["short_cold",[0,-.4,-.3,-.3,0,0,0,0,0,0,0,0]],["medium_hot",[0,0,0,.2,0,0,0,.5,.3,0,0,0]],["medium_cold",[0,0,0,-.2,0,0,0,-.5,-.3,0,0,0]],["long_station",[.5,0,0,0,0,.25,.25,0,0,0,0,0]],["station_only",[0,0,0,0,0,.5,.5,0,0,0,0,0]],["station_cold",[0,0,0,0,0,-.5,-.5,0,0,0,0,0]],["no_month",[.05,.25,.2,.2,0,.1,.2,0,0,0,0,0]],["reversion",[.35,-.25,-.15,0,0,.1,.05,.1,0,0,0,0]],["momentum",[0,.4,0,-.4,0,0,0,0,0,0,0,0]],["count_hot",[0,0,0,0,0,0,0,0,0,.5,.5,0]],["gap_high",[0,0,0,0,0,0,0,0,0,0,0,1]],["gap_low",[0,0,0,0,0,0,0,0,0,0,0,-1]]];
 const learned=[{name:"learned_slow",eta:.02,l2:.08,anchor:0},{name:"learned_medium",eta:.08,l2:.08,anchor:0},{name:"learned_fast",eta:.2,l2:.08,anchor:0},{name:"learned_shrunk",eta:.05,l2:.5,anchor:0},{name:"V5_residual_slow",eta:.02,l2:.15,anchor:.15},{name:"V5_residual_medium",eta:.08,l2:.15,anchor:.15}];
 const names=[...fixed.map(x=>x[0]),...learned.map(x=>x.name)],n=rows.length;
 const p=Array.from({length:n+1},()=>new Uint32Array(100)),counts=Array.from({length:n+1},()=>new Uint32Array(100));
 const stRows=Array.from({length:6},()=>[]),stHits=Array.from({length:6},()=>new Uint32Array(100)),last=new Int32Array(100).fill(-1),stMap=[5,0,1,2,0,3,4];
 const state=learned.map(()=>new Float64Array(12)),intercept=Math.log(p0/(1-p0)),daily=[],train=[],foldWins=Array.from({length:3},()=>Array(names.length).fill(0));
 const range=(a,i,w,k)=>a[i][k]-a[Math.max(0,i-w)][k];
 function z(x){let m=x.reduce((s,v)=>s+v,0)/100,sd=Math.sqrt(x.reduce((s,v)=>s+(v-m)**2,0)/100);return x.map(v=>(v-m)/(sd<1e-12?1:sd))}
 function choose(n,k){if(k<0||k>n)return 0;let v=1;for(let j=1;j<=k;j++)v*=(n-j+1)/j;return v}
 function select(indices){return indices.map(c=>{const a=foldWins.map(f=>f[c]/365),diff=foldWins.map(f=>f[c]-f[0]);return {c,name:names[c],rates:a,score:a.slice().sort((a,b)=>a-b)[1]+.5*Math.min(...a),eligible:c===0||diff.filter(x=>x>0).length>=2&&diff.reduce((s,x)=>s+x,0)>0}}).filter(x=>x.eligible).sort((a,b)=>b.score-a.score||a.c-b.c)[0]}
 let ms=0,selection=null,initialWeights=null;
 for(let i=0;i<n;i++){
  const date=rows[i].date,st=stMap[new Date(date+"T00:00:00Z").getUTCDay()],rec=stRows[st].slice(-52);
  if(i===0||date.slice(0,7)!==rows[i-1].date.slice(0,7))ms=i;
  if(i===start){selection={fixed:select(fixed.map((_,j)=>j)),learned:select([0,...learned.map((_,j)=>fixed.length+j)]),combined:select(names.map((_,j)=>j))};initialWeights=state.map(x=>Array.from(x));}
  let zs=null,scLearn=null,picks=null;
  if(i>=365){
   const fs=Array.from({length:12},()=>[]);
   for(let a=0;a<100;a++){
    const vals=[range(p,i,1825,a),range(p,i,7,a),range(p,i,14,a),range(p,i,30,a),p[i][a]-p[ms][a],stHits[st][a],rec.reduce((s,j)=>s+p[j+1][a]-p[j][a],0),range(p,i,90,a),range(p,i,365,a),range(counts,i,30,a),range(counts,i,365,a),i-last[a]];
    vals.forEach((v,j)=>fs[j].push(v));
   }
   zs=fs.map(z);const v5=Array.from({length:100},(_,a)=>fixed[0][1].reduce((s,v,j)=>s+v*zs[j][a],0));
   scLearn=learned.map((m,c)=>Array.from({length:100},(_,a)=>m.anchor*v5[a]+state[c].reduce((s,v,j)=>s+v*zs[j][a],0)));
   if(i>=selStart){const scFixed=fixed.map(([_,w])=>Array.from({length:100},(_,a)=>w.reduce((s,v,j)=>s+v*zs[j][a],0)));picks=[...scFixed,...scLearn].map(sc=>Array.from({length:100},(_,a)=>a).sort((a,b)=>sc[b]-sc[a]||a-b).slice(0,10));}
  }
  // Reveal current result only after all predictions for this date are fixed.
  const actual=rows[i].v,act=new Set(actual),freq=new Uint8Array(100);for(const a of actual)freq[a]++;
  if(picks){
   const outcomes=picks.map(top=>{const cs=top.map(a=>freq[a]),d=cs.filter(x=>x>0).length;return {d,n:cs.reduce((s,x)=>s+x,0),multi:cs.filter(x=>x>=2).length}});
   if(i<start){const f=Math.floor((i-selStart)/365);outcomes.forEach((x,c)=>foldWins[f][c]+=+(x.d>=3));}
   else{let rand=0;for(let k=3;k<=10;k++)rand+=choose(act.size,k)*choose(100-act.size,10-k)/choose(100,10);daily.push({date,cutoff:rows[i-1].date,rand,outcomes,picksV5:picks[0].map(x=>String(x).padStart(2,"0")),picksV6:picks[fixed.length].map(x=>String(x).padStart(2,"0")),picksSelected:picks[selection.combined.c].map(x=>String(x).padStart(2,"0"))});}
  }
  if(zs){for(let c=0;c<learned.length;c++){const m=learned[c],grad=new Float64Array(12);for(let a=0;a<100;a++){const pred=1/(1+Math.exp(-Math.max(-30,Math.min(30,intercept+scLearn[c][a])))),err=pred-Number(act.has(a));for(let j=0;j<12;j++)grad[j]+=err*zs[j][a]/100;}for(let j=0;j<12;j++)state[c][j]-=m.eta*(grad[j]+m.l2*state[c][j]);}}
  p[i+1].set(p[i]);counts[i+1].set(counts[i]);for(const a of act){p[i+1][a]++;stHits[st][a]++;last[a]=i}for(const a of actual)counts[i+1][a]++;stRows[st].push(i);
 }
 function stats(c,ds=daily){const hist=Array(11).fill(0);let wins=0,nhay=0,multi=0,pair=0,triple=0,better=0,worse=0,sumD=0;for(const day of ds){const x=day.outcomes[c];hist[x.d]++;wins+=+(x.d>=3);nhay+=x.n;multi+=x.multi;sumD+=x.d;pair+=x.d*(x.d-1)/2;triple+=x.d*(x.d-1)*(x.d-2)/6;better+=+(x.d>=3&&day.outcomes[0].d<3);worse+=+(x.d<3&&day.outcomes[0].d>=3)}const N=ds.length;return {n:N,wins,losses:N-wins,rate:wins/N,deltaPP:(wins/N-baseline)*100,meanDistinct:sumD/N,nhay,meanNhay:nhay/N,multi,pair,pairRate:pair/(45*N),triple,tripleRate:triple/(120*N),hist,better,worse}}
 const monthly=Array.from(new Set(daily.map(d=>d.date.slice(0,7)))).map(month=>{const ds=daily.filter(d=>d.date.startsWith(month));return {month,n:ds.length,v5:stats(0,ds).wins,v6:stats(fixed.length,ds).wins,selected:stats(selection.combined.c,ds).wins}});
 return {protocol:{from,to,iidBaseline:baseline,description:"Retrospective chronological replay; selection frozen on three preceding 365-draw folds; daily features and online update use only earlier draws; learned_slow identified from earlier screen before this replay; no live forecast or promotion.",selectionRule:"median + .5 worst; challenger >=2/3 positive versus V5 and positive total delta",warmup:"learned updates begin after 365 draws, all subsequent outcomes ingested in order",warning:"Test year already overlaps burned benchmark and prospective history; not independent or blinded."},data:{first:rows[0].date,initialDraws:start,lastTrainingDate:rows[start-1].date,selectionFirst:rows[selStart].date,selectionLast:rows[start-1].date,testDraws:daily.length,last:rows.at(-1).date},selection,pretestFoldWins:foldWins,conditionalRandom:daily.reduce((s,d)=>s+d.rand,0)/daily.length,models:names.map((name,c)=>({name,...stats(c),rolling7:stats(c,daily.slice(-7)).wins,rolling30:stats(c,daily.slice(-30)).wins})),monthly,initialWeights,finalWeights:state.map(x=>Array.from(x)),daily};
}
console.log(JSON.stringify(replay(readFileSync(process.argv[2],'utf8')),null,2));
