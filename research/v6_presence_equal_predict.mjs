// Frozen Presence Equal paper trial; scoring function only, no live write.
// Usage: node research/v6_presence_equal_predict.mjs path/to/xsmb-2-digits.csv YYYY-MM-DD
import {readFileSync} from 'node:fs';
function predict(csv,target){
 const prior=new Date(Date.parse(target+"T00:00:00Z")-86400000).toISOString().slice(0,10);
 const rows=csv.trim().split(/\r?\n/).slice(1).map(line=>{const [date,...v]=line.split(",");return {date,v}}).filter(x=>x.date<target);
 if(rows.length<365||rows.at(-1).date!==prior||rows.some((x,i)=>x.v.length!==27||x.v.some(y=>!/^\d{1,2}$/.test(y))||(i>0&&x.date<=rows[i-1].date)))throw Error("incomplete or invalid historical data; refuse forecast");
 function features(w){const counts=Array(100).fill(0),presence=Array(100).fill(0);for(const row of rows.slice(-w)){const nums=row.v.map(Number);for(const x of nums)counts[x]++;for(const x of new Set(nums))presence[x]++}return [counts,presence]}
 function z(a){const mu=a.reduce((s,x)=>s+x,0)/100,sd=Math.sqrt(a.reduce((s,x)=>s+(x-mu)**2,0)/100);return a.map(x=>(x-mu)/(sd<1e-12?1:sd))}
 const [c30,p30]=features(30).map(z),[c365,p365]=features(365).map(z);
 const scores=Array.from({length:100},(_,n)=>.25*c30[n]+.25*c365[n]+.25*p30[n]+.25*p365[n]);
 const top10=Array.from({length:100},(_,n)=>n).sort((a,b)=>scores[b]-scores[a]||a-b).slice(0,10).map(x=>String(x).padStart(2,"0"));
 return {target_date:target,data_cutoff:prior,history_draws:rows.length,history_first:rows[0].date,top10};
}
console.log(JSON.stringify(predict(readFileSync(process.argv[2],'utf8'),process.argv[3]),null,2));
