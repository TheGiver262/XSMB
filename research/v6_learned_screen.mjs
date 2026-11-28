// V6 online regularized logistic screening; no forecast output.
// Run: node research/v6_learned_screen.mjs data/upstream/xsmb-2-digits.csv
import { readFileSync } from 'node:fs';
function learnedScreen(csv){
 const cutoff="2025-08-11",p0=1-.99**27,base=.43895690001767923;
 const rows=csv.trim().split(/\r?\n/).slice(1).map(s=>{const [date,...v]=s.split(",");return {date,v:v.map(Number)}}).filter(x=>x.date<cutoff);
 if(rows.some((x,i)=>x.v.length!==27||x.v.some(n=>!Number.isInteger(n)||n<0||n>99)||(i&&rows[i-1].date>=x.date)))throw Error("invalid data");
 const n=rows.length,win=365,folds=6,inner=3,start=n-(folds+inner)*win;
 const models=[
 {name:"V5",eta:0,l2:0,anchor:1},
 {name:"learned_slow",eta:.02,l2:.08,anchor:0},
 {name:"learned_medium",eta:.08,l2:.08,anchor:0},
 {name:"learned_fast",eta:.2,l2:.08,anchor:0},
 {name:"learned_shrunk",eta:.05,l2:.5,anchor:0},
 {name:"V5_residual_slow",eta:.02,l2:.15,anchor:.15},
 {name:"V5_residual_medium",eta:.08,l2:.15,anchor:.15}
 ];
 const weights=[.045,.225,.135,.135,.360,.050,.050,0,0,0,0,0];
 const p=Array.from({length:n+1},()=>new Uint32Array(100)),counts=Array.from({length:n+1},()=>new Uint32Array(100));
 const stRows=Array.from({length:6},()=>[]),stHits=Array.from({length:6},()=>new Uint32Array(100)),last=new Int32Array(100).fill(-1),stMap=[5,0,1,2,0,3,4];
 const state=models.map(()=>new Float64Array(12));const intercept=Math.log(p0/(1-p0)),daily=[];
 const range=(a,i,w,k)=>a[i][k]-a[Math.max(0,i-w)][k];
 function z(x){let m=x.reduce((s,v)=>s+v,0)/100,sd=Math.sqrt(x.reduce((s,v)=>s+(v-m)**2,0)/100);return x.map(v=>(v-m)/(sd<1e-12?1:sd))}
 let ms=0;
 for(let i=0;i<n;i++){
 const d=rows[i],act=new Set(d.v),st=stMap[new Date(d.date+"T00:00:00Z").getUTCDay()],rec=stRows[st].slice(-52);
 if(i===0||d.date.slice(0,7)!==rows[i-1].date.slice(0,7))ms=i;
 if(i>=365){
 const fs=Array.from({length:12},()=>[]);
 for(let a=0;a<100;a++){
 const vals=[range(p,i,1825,a),range(p,i,7,a),range(p,i,14,a),range(p,i,30,a),p[i][a]-p[ms][a],stHits[st][a],rec.reduce((s,j)=>s+p[j+1][a]-p[j][a],0),range(p,i,90,a),range(p,i,365,a),range(counts,i,30,a),range(counts,i,365,a),i-last[a]];
 vals.forEach((v,j)=>fs[j].push(v));
 }
 const zs=fs.map(z),v5=Array.from({length:100},(_,a)=>weights.reduce((s,v,j)=>s+v*zs[j][a],0));
 // All scores and top10 sets are formed before any update from the target draw.
 const scores=models.map((m,c)=>Array.from({length:100},(_,a)=>m.anchor*v5[a]+state[c].reduce((s,v,j)=>s+v*zs[j][a],0)));
 if(i>=start){
 const hs=scores.map(sc=>Array.from({length:100},(_,a)=>a).sort((a,b)=>sc[b]-sc[a]||a-b).slice(0,10).reduce((s,a)=>s+Number(act.has(a)),0));
 daily.push({date:d.date,hits:hs});
 }
 for(let c=1;c<models.length;c++){
 const m=models[c],grad=new Float64Array(12);
 for(let a=0;a<100;a++){
 const pred=1/(1+Math.exp(-Math.max(-30,Math.min(30,intercept+scores[c][a])))),err=pred-Number(act.has(a));
 for(let j=0;j<12;j++)grad[j]+=err*zs[j][a]/100;
 }
 for(let j=0;j<12;j++)state[c][j]-=m.eta*(grad[j]+m.l2*state[c][j]);
 }
 }
 p[i+1].set(p[i]);counts[i+1].set(counts[i]);
 for(const a of act){p[i+1][a]++;stHits[st][a]++;last[a]=i}
 for(const a of d.v)counts[i+1][a]++;
 stRows[st].push(i);
 }
 const blocks=Array.from({length:folds+inner},(_,j)=>daily.slice(j*win,(j+1)*win));
 const rates=blocks.map(b=>models.map((_,c)=>b.filter(x=>x.hits[c]>=3).length/b.length)),median=a=>a.slice().sort((a,b)=>a-b)[1];
 const outer=[];
 for(let j=inner;j<inner+folds;j++){
 const tr=rates.slice(j-inner,j);
 const cand=models.map((m,c)=>{const a=tr.map(x=>x[c]),delta=tr.map(x=>x[c]-x[0]);return {c,score:median(a)+.5*Math.min(...a),eligible:c===0||delta.filter(x=>x>0).length>=2&&delta.reduce((s,x)=>s+x,0)>0}}).filter(x=>x.eligible).sort((a,b)=>b.score-a.score||a.c-b.c)[0].c;
 const b=blocks[j];
 outer.push({start:b[0].date,end:b.at(-1).date,selected:models[cand].name,wins:b.filter(x=>x.hits[cand]>=3).length,v5Wins:b.filter(x=>x.hits[0]>=3).length});
 }
 const total=outer.reduce((s,x)=>s+x.wins,0),v5=outer.reduce((s,x)=>s+x.v5Wins,0);
 return {protocol:{cutoffExclusive:cutoff,innerFolds:inner,outerFolds:folds,foldDraws:win,update:"one online ridge logistic update per draw, after scoring; target presence; no future observations",selection:"same inner gate and robust score as screen 1",warning:"Second exploratory screening on already reused historical folds. No independent confirmation and no forecast output.",iidBaseline:base},models,data:{rows:n,first:rows[0].date,last:rows.at(-1).date},outer,overall:{n:folds*win,wins:total,v5Wins:v5,strict:total/(folds*win),v5Strict:v5/(folds*win)},fixedDiagnostics:models.map((m,c)=>({name:m.name,mean:rates.slice(inner).reduce((s,a)=>s+a[c],0)/folds,positiveVsV5:rates.slice(inner).filter(x=>x[c]>x[0]).length,foldRates:rates.slice(inner).map(x=>x[c])}))};
}
console.log(JSON.stringify(learnedScreen(readFileSync(process.argv[2],'utf8')),null,2));
