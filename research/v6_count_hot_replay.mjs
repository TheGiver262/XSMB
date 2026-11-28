// Count Hot refinement; historical replay only.
// Run: node research/v6_count_hot_replay.mjs data/upstream/xsmb-2-digits.csv
import {readFileSync} from 'node:fs';
function countReplay(csv){
 const FROM="2025-11-29",TO="2026-11-28",BASE=.43895690001767923;
 const rows=csv.trim().split(/\r?\n/).slice(1).map(s=>{const [date,...v]=s.split(",");if(v.length!==27||v.some(x=>!/^\d{1,2}$/.test(x)))throw Error("invalid row "+date);return {date,v:v.map(Number)}}).filter(x=>x.date<=TO);
 if(rows.some((d,i)=>i&&d.date<=rows[i-1].date))throw Error("unsorted/duplicate data");
 const pre=rows.filter(x=>x.date<FROM),test=rows.filter(x=>x.date>=FROM);
 if(pre.at(-1).date!=="2025-11-28"||test[0].date!==FROM||test.at(-1).date!==TO)throw Error("incomplete boundaries");
 // Feature definitions and candidate grid fixed in source; no test-year metrics used by selection.
 const candidates=[
 ["count_hot",{c30:.5,c365:.5}],
 ["count_14_365",{c14:.5,c365:.5}],
 ["count_60_365",{c60:.5,c365:.5}],
 ["count_90_365",{c90:.5,c365:.5}],
 ["count_30_90",{c30:.5,c90:.5}],
 ["count_30_180",{c30:.5,c180:.5}],
 ["count_30_730",{c30:.5,c730:.5}],
 ["count_30_long",{c30:.5,c1825:.5}],
 ["count_30_all",{c30:.5,cAll:.5}],
 ["count_short_heavy",{c30:.75,c365:.25}],
 ["count_long_heavy",{c30:.25,c365:.75}],
 ["count_3scale",{c30:1/3,c90:1/3,c365:1/3}],
 ["count_4scale",{c14:.25,c30:.25,c90:.25,c365:.25}],
 ["count_exp",{e30:.5,e365:.5}],
 ["count_exp_mix",{c30:.25,c365:.25,e30:.25,e365:.25}],
 ["count_presence_blend",{c30:.375,c365:.375,p30:.125,p365:.125}],
 ["count_presence_equal",{c30:.25,c365:.25,p30:.25,p365:.25}],
 ["count_repeat_blend",{c30:.4,c365:.4,r30:.1,r365:.1}],
 ["count_repeat_discount",{c30:.6,c365:.6,r30:-.1,r365:-.1}],
 ["count_station_blend",{c30:.4,c365:.4,stAll:.1,st52:.1}],
 ["count_mean_revert",{c30:.25,c365:.75,c7:-.15}],
 ["count_long_minus_short",{c365:.8,c30:.35,c7:-.15}],
 ["count_30_only",{c30:1}],
 ["count_365_only",{c365:1}],
 ["count_90_only",{c90:1}],
 ["count_all_only",{cAll:1}]
 ];
 const names=candidates.map(x=>x[0]),N=candidates.length;
 const win=365,folds=6,devStart=pre.length-folds*win;
 if(devStart<1825)throw Error("not enough history");
 function newState(){return {history:[],cp:[new Uint32Array(100)],pp:[new Uint32Array(100)],sp:Array.from({length:6},()=>new Uint32Array(100)),sr:Array.from({length:6},()=>[]),e30:new Float64Array(100),e365:new Float64Array(100)}}
 const stMap=[5,0,1,2,0,3,4],station=d=>stMap[new Date(d+"T00:00:00Z").getUTCDay()];
 const decay30=Math.exp(-Math.log(2)/30),decay365=Math.exp(-Math.log(2)/365);
 function ingest(s,d){
 const cf=new Uint8Array(100);for(const a of d.v)cf[a]++;
 const cp=new Uint32Array(s.cp.at(-1)),pp=new Uint32Array(s.pp.at(-1)),st=station(d.date);
 for(let a=0;a<100;a++){cp[a]+=cf[a];pp[a]+=+(cf[a]>0);s.sp[st][a]+=cf[a];s.e30[a]=s.e30[a]*decay30+cf[a];s.e365[a]=s.e365[a]*decay365+cf[a]}
 s.cp.push(cp);s.pp.push(pp);s.sr[st].push(cf);s.history.push(d.date);
 }
 function z(v){const m=v.reduce((a,b)=>a+b,0)/100,sd=Math.sqrt(v.reduce((a,b)=>a+(b-m)**2,0)/100);return v.map(x=>(x-m)/(sd<1e-12?1:sd))}
 function predict(s,date){
 const i=s.history.length;if(i&&s.history.at(-1)>=date)throw Error("future leakage");
 const st=station(date),rec=s.sr[st].slice(-52),fs={};
 const span=(p,w)=>Array.from({length:100},(_,a)=>p[i][a]-p[Math.max(0,i-w)][a]);
 for(const w of [7,14,30,60,90,180,365,730,1825])fs["c"+w]=span(s.cp,w);
 fs.cAll=Array.from(s.cp[i]);fs.p30=span(s.pp,30);fs.p365=span(s.pp,365);fs.r30=fs.c30.map((x,a)=>x-fs.p30[a]);fs.r365=fs.c365.map((x,a)=>x-fs.p365[a]);fs.e30=Array.from(s.e30);fs.e365=Array.from(s.e365);fs.stAll=Array.from(s.sp[st]);fs.st52=Array.from({length:100},(_,a)=>rec.reduce((sum,v)=>sum+v[a],0));
 for(const k of Object.keys(fs))fs[k]=z(fs[k]);
 return candidates.map(([name,w])=>{const terms=Object.entries(w),sc=Array.from({length:100},(_,a)=>terms.reduce((v,[k,b])=>v+b*fs[k][a],0));return Array.from({length:100},(_,a)=>a).sort((a,b)=>sc[b]-sc[a]||a-b).slice(0,10)});
 }
 function score(picks,d){const cf=new Uint8Array(100);for(const a of d.v)cf[a]++;return picks.map(top=>{if(top.length!==10||new Set(top).size!==10)throw Error("bad picks");const c=top.map(a=>cf[a]);return {d:c.filter(x=>x>0).length,n:c.reduce((a,b)=>a+b,0),m:c.filter(x=>x>=2).length}})}
 // Development instance receives only pre-test draws.
 const dev=newState(),devRows=[];
 for(let i=0;i<pre.length;i++){const d=pre[i];if(i>=devStart){const picks=predict(dev,d.date);devRows.push({date:d.date,out:score(picks,d)})}ingest(dev,d)}
 const foldWins=Array.from({length:folds},(_,j)=>Array.from({length:N},(_,c)=>devRows.slice(j*win,(j+1)*win).filter(d=>d.out[c].d>=3).length));
 const median=a=>{const t=a.slice().sort((x,y)=>x-y);return (t[2]+t[3])/2};
 const rankings=names.map((name,c)=>{const rates=foldWins.map(f=>f[c]/win),delta=foldWins.map(f=>f[c]-f[0]);return {c,name,rates,mean:rates.reduce((a,b)=>a+b,0)/folds,worst:Math.min(...rates),positive:delta.filter(x=>x>0).length,robust:median(rates)+.5*Math.min(...rates),eligible:c===0||(delta.filter(x=>x>0).length>=4&&delta.reduce((a,b)=>a+b,0)>0)}}).sort((a,b)=>b.robust-a.robust||a.c-b.c);
 const selected=rankings.find(x=>x.eligible);
 // Fresh replay instance: discard development state, rebuild solely from prefix.
 const sim=newState();for(const d of pre)ingest(sim,d);
 if(sim.history.length!==pre.length||sim.history.at(-1)!=="2025-11-28")throw Error("bad reset");
 const daily=[];
 for(const d of test){const cutoff=sim.history.at(-1),historySize=sim.history.length;const picks=predict(sim,d.date);const out=score(picks,d);daily.push({date:d.date,cutoff,historySize,picksBase:picks[0].map(x=>String(x).padStart(2,"0")),picksSelected:picks[selected.c].map(x=>String(x).padStart(2,"0")),out});ingest(sim,d)}
 function stats(c,ds=daily){const hist=Array(11).fill(0);let wins=0,nhay=0,multi=0,pair=0,triple=0,better=0,worse=0,sumD=0;for(const d of ds){const x=d.out[c];hist[x.d]++;wins+=+(x.d>=3);nhay+=x.n;multi+=x.m;sumD+=x.d;pair+=x.d*(x.d-1)/2;triple+=x.d*(x.d-1)*(x.d-2)/6;better+=+(x.d>=3&&d.out[0].d<3);worse+=+(x.d<3&&d.out[0].d>=3)}const n=ds.length;return {n,wins,losses:n-wins,rate:wins/n,deltaPP:(wins/n-BASE)*100,meanDistinct:sumD/n,nhay,meanNhay:nhay/n,multi,pair,pairRate:pair/(45*n),triple,tripleRate:triple/(120*n),hist,better,worse}}
 const models=names.map((name,c)=>({name,...stats(c),rolling7:stats(c,daily.slice(-7)).wins,rolling30:stats(c,daily.slice(-30)).wins}));
 const monthly=Array.from(new Set(daily.map(d=>d.date.slice(0,7)))).map(month=>{const ds=daily.filter(d=>d.date.startsWith(month));return {month,n:ds.length,base:stats(0,ds).wins,selected:stats(selected.c,ds).wins}});
 return {protocol:{from:FROM,to:TO,baseline:BASE,folds,foldDraws:win,selection:"eligible if >=4/6 folds beat Count Hot and sum delta positive; rank by median + .5 worst; fallback original",reset:"separate fresh state; rebuilt from pre-test rows only; each target scored before ingestion",warning:"Repeated retrospective test; Count Hot family chosen after prior viewing of year. Not independent confirmation; no live forecasts."},data:{pre:pre.length,devFrom:pre[devStart].date,devTo:pre.at(-1).date,n:test.length,first:test[0].date,last:test.at(-1).date},candidates,rankings,selected,models,monthly,daily};
}
console.log(JSON.stringify(countReplay(readFileSync(process.argv[2],'utf8')),null,2));
