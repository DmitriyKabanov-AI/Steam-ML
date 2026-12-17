import { useEffect, useRef, useState } from 'react';
import * as echarts from 'echarts';
import type { EChartsOption } from 'echarts';

export default function Chart({option,height=290,label,exportable=false}:{option:EChartsOption;height?:number;label:string;exportable?:boolean}){
  const node=useRef<HTMLDivElement>(null);
  const chart=useRef<echarts.EChartsType>();
  const [theme,setTheme]=useState(document.documentElement.dataset.theme||'light');
  useEffect(()=>{const observer=new MutationObserver(()=>setTheme(document.documentElement.dataset.theme||'light'));observer.observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});return()=>observer.disconnect()},[]);
  useEffect(()=>{if(!node.current)return;const instance=echarts.init(node.current,theme==='dark'?'dark':undefined,{renderer:'canvas'});chart.current=instance;const resize=new ResizeObserver(()=>instance.resize());resize.observe(node.current);return()=>{resize.disconnect();instance.dispose();chart.current=undefined}},[theme]);
  useEffect(()=>{const dark=theme==='dark';chart.current?.setOption({backgroundColor:'transparent',color:dark?['#8fa6ff','#57d3ab','#e9b86a','#b8a2ff']:['#5361cc','#08765c','#c17a21','#8055c7'],textStyle:{fontFamily:'Inter, Segoe UI, sans-serif',color:dark?'#c9d6e8':'#44546a'},animation:!matchMedia('(prefers-reduced-motion: reduce)').matches,animationDuration:450,...option},{notMerge:true})},[option,theme]);
  function download(){const instance=chart.current;if(!instance||instance.isDisposed())return;const a=document.createElement('a');a.download=`${label.replace(/[^\p{L}\p{N}-]+/gu,'-')}.png`;a.href=instance.getDataURL({type:'png',pixelRatio:2,backgroundColor:theme==='dark'?'#171f2e':'#ffffff'});a.click()}
  return <div className="chart-frame">{exportable&&<div className="chart-tools"><button type="button" title="Сохранить график в PNG" aria-label={`Сохранить PNG: ${label}`} onClick={download}><svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/></svg> PNG</button></div>}<div ref={node} className="echart" style={{height}} role="img" aria-label={label}/></div>;
}
