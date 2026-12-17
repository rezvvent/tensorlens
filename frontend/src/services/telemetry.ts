import {useEffect,useState} from "react";
export interface Run {id:string;project:string;name:string;status:string;last_sequence:number;started_at:string;updated_at:string;description?:string;dropped?:number}
type N=number|null;
export interface Layer {name:string;status:string;dtype:string|null;device:string|null;shape:number[];numel:number;finite:N;zeros:N;nan:N;inf:N;l1:N;l2:N;max_abs:N;mean:N;std:N;min:N;max:N;weight_l2:N;grad_weight_ratio:N;histogram?:{edges:number[];counts:number[];underflow:number;overflow:number;sampled:number}|null}
type Gpu={index:number;name?:string;utilization_percent:N;memory_used_bytes:N;memory_total_bytes:N;temperature_c:N;power_w:N;graphics_clock_mhz:N;memory_clock_mhz:N;torch_allocated_bytes:N;torch_reserved_bytes:N;torch_peak_allocated_bytes:N};
type Hardware={cpu:{host_percent:N;process_percent:N;threads:N};memory:{host_total_bytes:N;host_available_bytes:N;host_percent:N;rss_bytes:N};disk:{usage_percent:N;read_bytes:N;write_bytes:N};uptime_seconds:N;gpus:Gpu[]};
type Diagnostic={code:string;severity:string;layer?:string;observed:N;expected:string;explanation:string;confidence:number;suggested_action:string;context?:Record<string,unknown>};
type Base={event_id:string;sequence:number;timestamp:string;step:number|null;run_id:string};
export type Event=Base&(
 {type:"scalar_metric";payload:{metrics:Record<string,N>;split:string;units?:Record<string,string>;nonfinite?:string[]}} |
 {type:"gradient_stats";payload:{layers:Layer[]}} |
 {type:"hardware_stats";payload:Hardware} |
 {type:"diagnostic_event";payload:Diagnostic} |
 {type:"run_status"|"run_finished"|"heartbeat";payload:{status:string;dropped?:number}}
);
export async function get<T>(p:string,token:string,signal?:AbortSignal):Promise<T>{
 const r=await fetch("/api/v1"+p,{signal,headers:token?{Authorization:"Bearer "+token}:{}});
 if(!r.ok){const b=await r.json().catch(()=>null);throw new Error(b?.error?.message??"API error "+r.status);}
 return r.json() as Promise<T>;
}
type State={run:string;items:Event[];connection:string;error:string};
export function useTelemetry(run:string,token:string,paused:boolean):State{
 const [state,set]=useState<State>({run:"",items:[],connection:"idle",error:""});
 useEffect(()=>{set({run,items:[],connection:"connecting",error:""});},[run,token]);
 useEffect(()=>{
  if(!run||paused)return;
  let stopped=false;let sock:WebSocket|undefined;let timer=0, watchdog=0,tries=0,cursor=0;let buffer:Event[]=[];
  const path="/runs/"+encodeURIComponent(run); const abort=new AbortController();
  const status=(connection:string,error="")=>{if(!stopped)set(s=>({...s,run,connection,error}));};
  function merge(es:Event[]) {
    if(stopped||!es.length)return;
    const map=new Map(buffer.map(e=>[e.sequence,e]));
    for(const e of es) map.set(e.sequence,e);
    const sorted=[...map.values()].sort((a,b)=>a.sequence-b.sequence);
    const budgets:Record<string,number>={scalar_metric:1600,gradient_stats:24,diagnostic_event:250,hardware_stats:40};
    const kept:Event[]=[];
    for(const e of sorted.reverse()){const cap=budgets[e.type]??4;if(cap>0){kept.push(e);budgets[e.type]=cap-1;}}
    buffer=kept.reverse();
    set({run,items:buffer,connection:sock?.readyState===WebSocket.OPEN?"live":"connecting",error:""});
  }
  function connect(){
    if(stopped)return;
    const u=new URL("/api/v1/ws"+path,location.origin);u.protocol=location.protocol==="https:"?"wss:":"ws:";
    sock=new WebSocket(u);const touch=()=>{clearTimeout(watchdog);watchdog=window.setTimeout(()=>sock?.close(),35000);};
    sock.onopen=()=>{sock?.send(JSON.stringify({type:"subscribe",after_seq:cursor,...(token?{token}:{})}));touch();};
    sock.onmessage=e=>{if(stopped)return;try{const m=JSON.parse(String(e.data)) as {type:string;cursor?:number;items?:Event[]};touch();tries=0;status("live");if(m.type==="events"&&Array.isArray(m.items)){merge(m.items);cursor=Math.max(cursor,m.cursor??0,...m.items.map(x=>x.sequence));}}catch{status("reconnecting","A telemetry frame could not be decoded.");sock?.close();}};
    sock.onclose=e=>{clearTimeout(watchdog);if(stopped)return;const denied=[1008,4401,4403].includes(e.code);status(denied?"offline":"reconnecting",denied?"Connection rejected. Check your token and the allowed origin.":"Live stream disconnected. Retrying…");if(!denied)timer=window.setTimeout(connect,Math.min(15000,600*2**Math.min(tries++,6)));};
  }
  async function start(){
   try{const r=await get<Run>(path,token,abort.signal); const snapshot=r.last_sequence;
    const kinds=["metrics","layers","hardware","diagnostics"];
    const parts=await Promise.all(kinds.map(kind=>get<{items:Event[]}>(path+"/"+kind+"?after_seq="+Math.max(0,snapshot-(kind==="metrics"?1800:380))+"&limit=250",token,abort.signal)));
    cursor=Math.max(0,snapshot-(snapshot>250?380:250));
    merge(parts.flatMap(x=>x.items));connect();
   }catch(e){if(!stopped){status("offline",e instanceof Error?e.message:String(e));timer=window.setTimeout(start,5000);}}
  }
  void start();
  return()=>{stopped=true;abort.abort();clearTimeout(timer);clearTimeout(watchdog);sock?.close();};
 },[run,token,paused]);
 return state.run===run?state:{run,items:[],connection:"connecting",error:""};
}
