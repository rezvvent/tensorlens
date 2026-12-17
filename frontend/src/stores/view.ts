import {create} from "zustand";

type View = {
  light:boolean; project:string; id:string; metric:string; layer:string; tab:string;
  toggleTheme:()=>void; selectProject:(project:string)=>void; selectRun:(id:string)=>void;
  setMetric:(metric:string)=>void; setLayer:(layer:string)=>void; setTab:(tab:string)=>void;
};

// Shared view preferences only. Socket/telemetry lifecycle remains in its bounded hook.
export const useView=create<View>((set)=>({
  light:localStorage.getItem("tl-light")==="yes",project:"",id:"",metric:"loss",layer:"",tab:"overview",
  toggleTheme:()=>set(s=>{localStorage.setItem("tl-light",s.light?"no":"yes");return{light:!s.light}}),
  selectProject:project=>set({project,id:"",layer:""}),
  selectRun:id=>set({id,layer:""}),
  setMetric:metric=>set({metric}),
  setLayer:layer=>set({layer}),
  setTab:tab=>set({tab}),
}));
