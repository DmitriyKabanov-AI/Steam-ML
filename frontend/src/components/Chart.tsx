import { useEffect, useRef, useState } from 'react';
import * as echarts from 'echarts';
import type { EChartsOption } from 'echarts';

export default function Chart({option,height=290,label}:{option:EChartsOption;height?:number;label:string}){
  const node=useRef<HTMLDivElement>(null);
  const chart=useRef<echarts.EChartsType>();
  const [theme,setTheme]=useState(document.documentElement.dataset.theme||'light');
  useEffect(()=>{const observer=new MutationObserver(()=>setTheme(document.documentElement.dataset.theme||'light'));observer.observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});return()=>observer.disconnect()},[]);
  useEffect(()=>{if(!node.current)return;const instance=echarts.init(node.current,theme==='dark'?'dark':undefined,{renderer:'canvas'});chart.current=instance;const resize=new ResizeObserver(()=>instance.resize());resize.observe(node.current);return()=>{resize.disconnect();instance.dispose();chart.current=undefined}},[theme]);
  useEffect(()=>{const dark=theme==='dark';chart.current?.setOption({backgroundColor:'transparent',color:dark?['#79a5ff','#57d3ab','#e9b86a','#b8a2ff']:['#2456c4','#08765c','#c17a21','#8055c7'],textStyle:{fontFamily:'Inter, Segoe UI, sans-serif',color:dark?'#c9d6e8':'#44546a'},animationDuration:350,...option},{notMerge:true})},[option,theme]);
  return <div ref={node} className="echart" style={{height}} role="img" aria-label={label}/>;
}
