import fs from 'node:fs/promises';
import {asyncBufferFromFile,parquetReadObjects} from 'hyparquet';

import {fileURLToPath} from 'node:url';
import path from 'node:path';
const repo=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const root=path.join(repo,'data/inputs/baseline/data/optuna_selection');
const meta=await parquetReadObjects({file:await asyncBufferFromFile(root+'/metadata.parquet')});
const features=await parquetReadObjects({file:await asyncBufferFromFile(root+'/features.parquet')});
const key=v=>String(v);
const columns=Object.keys(features[0]).filter(c=>c!=='__index_level_0__');
const metaKeys=meta.map(r=>key(r.__index_level_0__));
const featKeys=features.map(r=>key(r.__index_level_0__));
const groups=meta.map(r=>key(r.group));
const splits={};
const partGroups={};
for(const r of meta){
 const name=r.split==='train'?'train '+r.part:r.split+(r.split==='validation'?(r.flagged?' flagged':' clean'):'');
 const d=splits[name]??={N:0,class0:0,class1:0,flagged:0,hard_bogus:0};
 d.N++; d['class'+Number(r.target)]++;d.flagged+=Number(r.flagged);d.hard_bogus+=Number(r.hard_bogus);
 (partGroups[name]??=new Set()).add(key(r.group));
}
const intersections=[];
for(const [i,a] of Object.keys(partGroups).entries())for(const b of Object.keys(partGroups).slice(i+1)){
 let overlap=0;for(const g of partGroups[a])overlap+=Number(partGroups[b].has(g));
 intersections.push({a,b,overlap});
}
const stats=Object.fromEntries(columns.map(c=>[c,{N:0,null:0,nan:0,infinite:0,finite:0,min:Infinity,max:-Infinity}]));
let rowsWithMissing=0,rowsWithNonfinite=0;
for(const row of features){let missing=false,nonfinite=false;
 for(const c of columns){const d=stats[c],v=row[c];d.N++;
  if(v===null||v===undefined){d.null++;missing=true;}
  else if(Number.isNaN(v)){d.nan++;missing=true;nonfinite=true;}
  else if(!Number.isFinite(Number(v))){d.infinite++;nonfinite=true;}
  else{d.finite++;d.min=Math.min(d.min,Number(v));d.max=Math.max(d.max,Number(v));}
 }
 rowsWithMissing+=Number(missing);rowsWithNonfinite+=Number(nonfinite);
}
const allMissing=[],constant=[],missingColumns=[];
for(const [c,d] of Object.entries(stats)){
 if(!d.finite){d.min=null;d.max=null;allMissing.push(c);}
 else if(d.min===d.max)constant.push({column:c,value:d.min});
 if(d.null+d.nan)missingColumns.push({column:c,missing:d.null+d.nan,fraction:(d.null+d.nan)/d.N});
}
missingColumns.sort((a,b)=>b.missing-a.missing||a.column.localeCompare(b.column));
const missingOriginal62=missingColumns.filter(r=>r.column.startsWith('original::'));
const quantile=(a,q)=>{a=a.slice().sort((x,y)=>x-y);const p=(a.length-1)*q,i=Math.floor(p);return a[i]+(a[Math.ceil(p)]-a[i])*(p-i);};
const training=meta.filter(r=>r.split==='train');
const numericChecks={};for(const col of ['n','med_err','std_err_ratio']){
 const a=training.map(r=>Number(r[col]));numericChecks[col]={N:a.length,nonfinite:a.filter(v=>!Number.isFinite(v)).length,nonpositive:a.filter(v=>v<=0).length,min:Math.min(...a),median:quantile(a,.5),p99:quantile(a,.99),max:Math.max(...a)};
}
const report={
 provenance:{kind:'new read-only descriptive checks',training_or_notebook_executed:false,reader:'hyparquet 1.26.2',source_files:['data/inputs/baseline/data/optuna_selection/metadata.parquet','data/inputs/baseline/data/optuna_selection/features.parquet'],source_scope:'Frozen 109-column matrix, not raw 32-column EDA catalog'},
 dimensions:{metadata_rows:meta.length,metadata_columns:Object.keys(meta[0]).length,feature_rows:features.length,feature_columns:columns.length},
 identity:{metadata_unique_index:new Set(metaKeys).size,features_unique_index:new Set(featKeys).size,unique_groups:new Set(groups).size,index_order_equal:metaKeys.every((v,i)=>v===featKeys[i]),groups_null:meta.filter(r=>r.group==null).length,labels:[...new Set(meta.map(r=>Number(r.target)))].sort()},
 splits,group_intersections:intersections,
 quality:{missing_columns:missingColumns.length,rows_with_missing:rowsWithMissing,rows_with_nan_or_inf:rowsWithNonfinite,total_null:Object.values(stats).reduce((a,d)=>a+d.null,0),total_nan:Object.values(stats).reduce((a,d)=>a+d.nan,0),total_inf:Object.values(stats).reduce((a,d)=>a+d.infinite,0),original62_missing_columns:missingOriginal62,all_missing_columns:allMissing,constant_columns:constant,missing_by_column:missingColumns,train_numeric_checks:numericChecks},
 columns:stats,
};
const output=path.join(repo,'results/data_quality_rerun.json');
await fs.mkdir(path.dirname(output),{recursive:true});
await fs.writeFile(output,JSON.stringify(report,null,2));
console.log(JSON.stringify({dimensions:report.dimensions,identity:report.identity,splits,group_intersections_nonzero:intersections.filter(r=>r.overlap),quality:{...report.quality,missing_by_column:missingColumns.slice(0,15)}}));
