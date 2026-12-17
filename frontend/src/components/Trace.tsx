import {useEffect,useMemo,useRef} from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";

export type Point={x:number;y:number|null;split:string};
const seriesNames=["train","validation","other"] as const;
const dark={train:"#9fd4ff",validation:"#bfa5ff",other:"#63dfb2"};
const pale={train:"#145c96",validation:"#6744a3",other:"#206650"};

export default function Trace({points,unit,light}:{points:Point[];unit?:string;light:boolean}){
  const mount=useRef<HTMLDivElement>(null);
  const plot=useRef<uPlot|null>(null);
  const rows=useMemo(()=>{
    const xs=[...new Set(points.map(x=>x.x))].sort((a,b)=>a-b);
    const values=new Map(seriesNames.map(s=>[s,new Map<number,number|null>()]));
    for(const p of points){values.get((p.split==="train"||p.split==="validation")?p.split:"other")?.set(p.x,p.y)}
    const cols=seriesNames.map(k=>xs.map(x=>values.get(k)?.get(x)));
    const has=cols.some(c=>c.some(y=>typeof y==="number"&&Number.isFinite(y)));
    return {data:[xs,...cols] as uPlot.AlignedData,has,names:seriesNames.filter(k=>values.get(k)?.size)};
  },[points]);
  const data=useRef(rows.data);
  data.current=rows.data;
  const colors=light?pale:dark;
  useEffect(()=>{
    if(!mount.current||!rows.has)return;
    const target=mount.current, faint=light?"#dce4ef":"#354159", text=light?"#476075":"#a4b1c8";
    const p=new uPlot({
      width:Math.max(260,target.clientWidth),height:264,scales:{x:{time:false}},
      series:[{},...seriesNames.map(k=>({
        label:k,stroke:colors[k],width:2,spanGaps:false,points:{show:k==="validation",size:5},
      }))],
      axes:[{stroke:text,grid:{stroke:faint},values:(_u,vals)=>vals.map(n=>Number.isInteger(n)?String(n):"")},
            {stroke:text,grid:{stroke:faint},size:58,values:(_u,vals)=>vals.map(n=>n.toPrecision(3))}],
      legend:{show:false},select:{show:false,left:0,top:0,width:0,height:0},cursor:{drag:{x:false,y:false}},
    },data.current,target);
    plot.current=p;
    const resize=new ResizeObserver(()=>p.setSize({width:Math.max(260,target.clientWidth),height:264}));
    resize.observe(target);
    return()=>{resize.disconnect();p.destroy();plot.current=null};
  },[rows.has,light,colors]);
  useEffect(()=>plot.current?.setData(rows.data),[rows]);
  if(!rows.has)return <div className="empty small">No finite values for this metric yet.</div>;
  const latest=(kind:string)=>points.findLast(p=>p.split===kind&&p.y!==null)?.y;
  return <><div className="min-w-0 overflow-hidden graphScope" role="img"
    aria-label="Metric over optimizer steps" ref={mount}/><div className="legend">
    {rows.names.map(k=><span key={k}><i style={{background:colors[k]}}/>{k}
      <span className="sr-only"> last finite value {latest(k)?.toPrecision(4)??"N/A"}</span></span>)}
    <span className="axis">Optimizer step{unit?" · "+unit:""}</span></div></>;
}
