// V6 exploratory historical screening; no forecast output.
// Run: node research/v6_screen.mjs data/upstream/xsmb-2-digits.csv
import { readFileSync } from 'node:fs';
function experiment(csv){
 const cutoff="2025-08-11",p0=1-Math.pow(.99,27),base=.43895690001767923;
 const rows=csv.trim().split(/\r?\n/).slice(1).map(s=>{const [date,...v]=s.split(",");return {date,v:v.map(Number)}}).filter(x=>x.date<cutoff);
 if(rows.some((x,i)=>x.v.length!==27||x.v.some(n=>!Number.isInteger(n)||n<0||n>99)||(i&&rows[i-1].date>=x.date)))throw Error("invalid data");
 const candidates=[
 ["V5",[.045,.225,.135,.135,.360,.050,.050,0,0,0,0,0]],
 ["long_hot",[1,0,0,0,0,0,0,0,0,0,0,0]],
 ["short_hot",[0,.4,.3,.3,0,0,0,0,0,0,0,0]],
 ["short_cold",[0,-.4,-.3,-.3,0,0,0,0,0,0,0,0]],
 ["medium_hot",[0,0,0,.2,0,0,0,.5,.3,0,0,0]],
 ["medium_cold",[0,0,0,-.2,0,0,0,-.5,-.3,0,0,0]],
 ["long_station",[.5,0,0,0,0,.25,.25,0,0,0,0,0]],
 ["station_only",[0,0,0,0,0,.5,.5,0,0,0,0,0]],
 ["station_cold",[0,0,0,0,0,-.5,-.5,0,0,0,0,0]],
 ["no_month",[.05,.25,.2,.2,0,.1,.2,0,0,0,0,0]],
 ["reversion",[.35,-.25,-.15,0,0,.1,.05,.1,0,0,0,0]],
 ["momentum",[0,.4,0,-.4,0,0,0,0,0,0,0,0]],
 ["count_hot",[0,0,0,0,0,0,0,0,0,.5,.5,0]],
 ["gap_high",[0,0,0,0,0,0,0,0,0,0,0,1]],
 ["gap_low",[0,0,0,0,0,0,0,0,0,0,0,-1]]
 ];
 const n=rows.length,win=365,folds=6,inner=3,start=n-(folds+inner)*win;
 if(start<1825)throw Error("not enough history");
 const hits=Array.from({length:n+1},()=>new Uint32Array(100)),counts=Array.from({length:n+1},()=>new Uint32Array(100));
 const station=[0,1,2,3,0,4,5],stRows=Array.from({length:6},()=>[]),stHits=Array.from({length:6},()=>new Uint32Array(100)),last=new Int32Array(100).fill(-1);
 // Station IDs: JS Sunday 0=Thai Binh; Mon/Thu=Ha Noi.
 const stMap=[5,0,1,2,0,3,4];
 const daily=[],range=(p,i,w,a)=>p[i][a]-p[Math.max(0,i-w)][a];
 let monthStart=0;
 function z(x){const mean=x.reduce((a,b)=>a+b,0)/100,sd=Math.sqrt(x.reduce((a,b)=>a+(b-mean)**2,0)/100);return x.map(v=>(v-mean)/(sd<1e-12?1:sd))}
 function choose(n,k){if(k<0||k>n)return 0;let v=1;for(let i=1;i<=k;i++)v*= (n-i+1)/i;return v}
 for(let i=0;i<n;i++){
 const d=rows[i],st=stMap[new Date(d.date+"T00:00:00Z").getUTCDay()],act=new Set(d.v),rec=stRows[st].slice(-52);
 if(i===0||d.date.slice(0,7)!==rows[i-1].date.slice(0,7))monthStart=i;
 if(i>=start){
 const fs=Array.from({length:12},()=>[]);
 for(let a=0;a<100;a++){
 // Per-day z-scoring removes any common affine scaling; raw counts equal smoothed rates in rank z space.
 const recent=rec.reduce((sum,j)=>sum+(hits[j+1][a]-hits[j][a]),0);
 const vals=[range(hits,i,1825,a),range(hits,i,7,a),range(hits,i,14,a),range(hits,i,30,a),hits[i][a]-hits[monthStart][a],stHits[st][a],recent,range(hits,i,90,a),range(hits,i,365,a),range(counts,i,30,a),range(counts,i,365,a),i-last[a]];
 vals.forEach((v,j)=>fs[j].push(v));
 }
 const zs=fs.map(z);
 const outcomes=candidates.map(([name,w])=>{const scores=Array.from({length:100},(_,a)=>w.reduce((s,v,j)=>s+v*zs[j][a],0));const top=Array.from({length:100},(_,a)=>a).sort((a,b)=>scores[b]-scores[a]||a-b).slice(0,10);return top.reduce((s,a)=>s+Number(act.has(a)),0)});
 let expected=0;for(let k=3;k<=10;k++)expected+=choose(act.size,k)*choose(100-act.size,10-k)/choose(100,10);
 daily.push({date:d.date,hits:outcomes,expected});
 }
 hits[i+1].set(hits[i]);counts[i+1].set(counts[i]);
 for(const a of act){hits[i+1][a]++;stHits[st][a]++;last[a]=i}
 for(const a of d.v)counts[i+1][a]++;
 stRows[st].push(i);
 }
 const block=Array.from({length:folds+inner},(_,j)=>daily.slice(j*win,(j+1)*win));
 const rate=(b,c)=>b.reduce((s,x)=>s+Number(x.hits[c]>=3),0)/b.length;
 const foldRows=block.map(b=>candidates.map((_,c)=>rate(b,c)));
 const med=a=>a.slice().sort((a,b)=>a-b)[Math.floor(a.length/2)];
 const outer=[];
 for(let j=inner;j<inner+folds;j++){
 const training=foldRows.slice(j-inner,j);
 let eligible=candidates.map(([name],c)=>{const a=training.map(x=>x[c]);const deltas=training.map(x=>x[c]-x[0]);return {c,name,score:med(a)+.5*Math.min(...a),positive:deltas.filter(v=>v>0).length,delta:deltas.reduce((a,b)=>a+b,0)}}).filter(x=>x.c===0||(x.positive>=2&&x.delta>0)).sort((a,b)=>b.score-a.score||a.c-b.c);
 const c=eligible[0].c,b=block[j];
 const winC=b.filter(x=>x.hits[c]>=3).length,winV5=b.filter(x=>x.hits[0]>=3).length;
 outer.push({start:b[0].date,end:b.at(-1).date,selected:candidates[c][0],wins:winC,v5Wins:winV5,deltaWins:winC-winV5,conditionalRandom:b.reduce((s,x)=>s+x.expected,0)/b.length,pairedBetter:b.filter(x=>x.hits[c]>=3&&x.hits[0]<3).length,pairedWorse:b.filter(x=>x.hits[c]<3&&x.hits[0]>=3).length});
 }
 const total=outer.reduce((a,b)=>({wins:a.wins+b.wins,v5Wins:a.v5Wins+b.v5Wins,pairedBetter:a.pairedBetter+b.pairedBetter,pairedWorse:a.pairedWorse+b.pairedWorse}),{wins:0,v5Wins:0,pairedBetter:0,pairedWorse:0});
 return {protocol:{cutoffExclusive:cutoff,outerFolds:folds,innerFolds:inner,foldDraws:win,selection:"inner median + .5 worst; challenger must beat V5 in >=2/3 inner folds and positive sum delta",warning:"Historical exploratory validation only; all dates pre-V5 cutoff, not fresh independent confirmation. No forecasts generated.",iidBaseline:base},data:{rows:n,first:rows[0].date,last:rows.at(-1).date},candidates:candidates.map(([name,weights])=>({name,weights})),outer,overall:{...total,n:folds*win,strict:total.wins/(folds*win),v5Strict:total.v5Wins/(folds*win),conditionalRandom:outer.reduce((s,x)=>s+x.conditionalRandom,0)/folds},fixedDiagnostics:candidates.map(([name],c)=>({name,mean:foldRows.slice(inner).reduce((s,x)=>s+x[c],0)/folds,positiveVsV5:foldRows.slice(inner).filter(x=>x[c]>x[0]).length,foldRates:foldRows.slice(inner).map(x=>x[c])}))};
}
const result=experiment(readFileSync(process.argv[2], 'utf8'));
console.log(JSON.stringify(result,null,2));
