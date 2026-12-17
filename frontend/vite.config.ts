import {defineConfig} from "vite";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins:[tailwindcss()],
  server:{host:"127.0.0.1",proxy:{"/api/v1":{target:"http://127.0.0.1:8765",ws:true}}},
});
