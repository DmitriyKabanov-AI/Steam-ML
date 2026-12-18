import { useEffect, useRef, useState } from 'react';
import * as echarts from 'echarts';
import type { EChartsOption } from 'echarts';

export default function Chart({option,height=290,label,exportable=false}:{option:EChartsOption;height?:number;label:string;exportable?:boolean}){
  const node=useRef<HTMLDivElement>(null);
  const chart=useRef<echarts.EChartsType>();
  const [theme,setTheme]=useState(document.documentElement.dataset.theme||'light');
  useEffect(()=>{const observer=new MutationObserver(()=>setTheme(document.documentElement.dataset.theme||'light'));observer.observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});return()=>observer.disconnect()},[]);
  useEffect(()=>{if(!node.current)return;const instance=echarts.init(node.current,theme==='dark'?'dark':undefined,{renderer:'canvas'});chart.current=instance;const resize=new ResizeObserver(()=>instance.resize());resize.observe(node.current);return()=>{resize.disconnect();instance.dispose();chart.current=undefined}},[theme]);
  useEffect(()=>{const dark=theme==='dark';chart.current?.setOption({backgroundColor:'transparent',color:dark?['#ff7a4d','#8fa2ff','#4fd1a0','#f0b45a','#c39bff']:['#e0531f','#3550c4','#12795b','#b26f12','#7a4cc4'],textStyle:{fontFamily:'"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,Roboto,sans-serif',color:dark?'#b9bec8':'#4d5261'},animation:!matchMedia('(prefers-reduced-motion: reduce)').matches,animationDuration:650,animationEasing:'cubicOut',animationDurationUpdate:420,...option,tooltip:option.tooltip&&!Array.isArray(option.tooltip)?{backgroundColor:dark?'#1d2028':'#ffffff',borderColor:dark?'#2e333d':'#e2ded5',textStyle:{color:dark?'#eceae4':'#16181d'},extraCssText:'border-radius:10px;box-shadow:0 8px 24px rgba(0,0,0,.14)',...option.tooltip}:option.tooltip},{notMerge:true})},[option,theme]);
  function download(){const instance=chart.current;if(!instance||instance.isDisposed())return;const a=document.createElement('a');a.download=`${label.replace(/[^\p{L}\p{N}-]+/gu,'-')}.png`;a.href=instance.getDataURL({type:'png',pixelRatio:2,backgroundColor:theme==='dark'?'#171a20':'#ffffff'});a.click()}
  return <div className="chart-frame">{exportable&&<div className="chart-tools"><button type="button" className="ghost sm" title="Сохранить график в PNG" aria-label={`Сохранить PNG: ${label}`} onClick={download}><svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/></svg> PNG</button></div>}<div ref={node} className="echart" style={{height}} role="img" aria-label={label}/></div>;
}
