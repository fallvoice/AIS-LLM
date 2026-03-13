"""
viz/timeline.py
===============
Canvas 高性能时间轴交互地图的 HTML 生成器。

地图特性：
  - Leaflet Canvas 渲染，所有点线共享单一 <canvas>
  - 双端时间轴滑块 + 时间点密度条
  - 点间隔分辨率滑块（9 档，来自 config.RESOLUTION_LEVELS）
  - 底图图层切换面板（可拖动，来自 js_snippets）
  - n mile 比例尺（可拖动，始终显示海里单位，来自 js_snippets）
  - 船只筛选抽屉（搜索 / 全选 / 全不选 / 反选）
  - hover 高亮（mode='track' 时可选）
  - 数据点开关（mode='track' 时显示）

模式：
  mode='scatter'  散点图，无 hover，无数据点开关（大数据 Stage1 优化）
  mode='track'    折线 + hover 高亮 + 数据点开关（Stage3 最终航迹）

对外接口：
  build(df_all, out_path, title, mode='scatter', enable_hover=True)
  render(data_json, colors_json, mode, map_center, ts_min, ts_max, title, enable_hover)
"""

import json
import pandas as pd

from . import config as vc
from .palette import palette
from .data_utils import downsample
from .io_utils import save_html
from .js_snippets import (
    scale_css, tile_panel_css,
    scale_html, tile_panel_html,
    scale_js, tile_layer_js, draggable_js,
)


# ════════════════════════════════════════════════════════════
# 私有：固定 CSS（控制栏 / 筛选抽屉 / 标题 / tooltip）
# ════════════════════════════════════════════════════════════

_CSS_FIXED = (
    "*{box-sizing:border-box;margin:0;padding:0;}"
    "body{font-family:'Courier New',monospace;background:#0f172a;color:#e2e8f0;"
    "height:100vh;display:flex;flex-direction:column;overflow:hidden;}"
    "#map{flex:1;min-height:0;}"
    "#ctrl{background:rgba(15,23,42,.97);border-top:1px solid rgba(148,163,184,.12);"
    "padding:7px 16px 9px;z-index:1000;user-select:none;flex-shrink:0;}"
    "#row1{display:flex;align-items:center;gap:9px;margin-bottom:5px;flex-wrap:wrap;}"
    "#tl-disp{font-size:11px;color:#94a3b8;min-width:330px;letter-spacing:.03em;}"
    ".cg{display:flex;align-items:center;gap:5px;font-size:11px;color:#64748b;}"
    ".cs{width:72px;accent-color:#38bdf8;}"
    ".sp{flex:1;}"
    ".pb{padding:3px 11px;border-radius:20px;border:1px solid currentColor;"
    "background:transparent;font-family:inherit;font-size:11px;cursor:pointer;"
    "transition:background .15s,color .15s;white-space:nowrap;}"
    ".pb.cy{color:#38bdf8;}.pb.cy:hover{background:#38bdf8;color:#0f172a;}"
    ".pb.vi{color:#a78bfa;border-color:#a78bfa;}.pb.vi:hover{background:#a78bfa;color:#0f172a;}"
    ".pb.gr{color:#4ade80;border-color:#4ade80;}.pb.gr:hover{background:#4ade80;color:#0f172a;}"
    ".pb.dim{color:#64748b;border-color:#64748b;}"
    "#tl-wrap{position:relative;height:26px;display:flex;align-items:center;margin-top:2px;}"
    "#tl-bg{position:absolute;left:0;right:0;height:4px;"
    "background:rgba(148,163,184,.15);border-radius:2px;}"
    "#tl-fill{position:absolute;height:4px;"
    "background:linear-gradient(90deg,#38bdf8,#818cf8);border-radius:2px;pointer-events:none;}"
    "#tl-dens{position:absolute;left:0;right:0;bottom:4px;height:15px;"
    "display:flex;align-items:flex-end;pointer-events:none;}"
    ".db{flex:1;background:rgba(56,189,248,.2);border-radius:1px 1px 0 0;min-height:1px;}"
    ".rt{position:absolute;width:100%;height:26px;-webkit-appearance:none;"
    "appearance:none;background:transparent;cursor:pointer;z-index:2;pointer-events:none;}"
    ".rt::-webkit-slider-thumb{-webkit-appearance:none;pointer-events:all;"
    "width:15px;height:15px;border-radius:50%;background:#38bdf8;"
    "border:2px solid #0f172a;box-shadow:0 0 0 2px #38bdf8;cursor:grab;}"
    ".rt::-moz-range-thumb{pointer-events:all;width:15px;height:15px;"
    "border-radius:50%;background:#38bdf8;border:2px solid #0f172a;cursor:grab;}"
    "#tl-stats{position:absolute;top:5px;left:50%;transform:translateX(-50%);"
    "font-size:11px;color:#64748b;pointer-events:none;white-space:nowrap;}"
    "#fp{position:absolute;top:0;right:-270px;width:270px;height:100%;"
    "background:rgba(15,23,42,.97);border-left:1px solid rgba(148,163,184,.12);"
    "z-index:2000;transition:right .22s ease;display:flex;flex-direction:column;overflow:hidden;}"
    "#fp.open{right:0;}"
    "#fp-hd{padding:9px 13px 7px;border-bottom:1px solid rgba(148,163,184,.1);flex-shrink:0;}"
    "#fp-tr{display:flex;align-items:center;justify-content:space-between;margin-bottom:5px;}"
    "#fp-tr h3{font-size:12px;color:#e2e8f0;}"
    "#fp-close{background:none;border:none;color:#64748b;font-size:15px;"
    "cursor:pointer;padding:0 3px;line-height:1;transition:color .15s;}"
    "#fp-close:hover{color:#e2e8f0;}"
    "#fp-q{width:100%;background:rgba(30,41,59,.8);"
    "border:1px solid rgba(148,163,184,.2);border-radius:4px;"
    "color:#e2e8f0;font-family:inherit;font-size:11px;padding:4px 7px;outline:none;}"
    "#fp-q:focus{border-color:#38bdf8;}"
    "#fp-btns{display:flex;gap:5px;margin-top:5px;}"
    "#fp-list{flex:1;overflow-y:auto;padding:3px 0;}"
    ".fpr{display:flex;align-items:center;gap:7px;padding:4px 13px;"
    "cursor:pointer;transition:background .1s;font-size:11px;}"
    ".fpr:hover{background:rgba(56,189,248,.07);}"
    ".fpd{width:9px;height:9px;border-radius:50%;flex-shrink:0;}"
    ".fpl{color:#cbd5e1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;}"
    ".fpc{width:13px;height:13px;accent-color:#38bdf8;flex-shrink:0;cursor:pointer;}"
    "#fp-cnt{padding:5px 13px;font-size:10px;color:#475569;"
    "border-top:1px solid rgba(148,163,184,.08);flex-shrink:0;}"
    "#maptitle{position:absolute;top:12px;left:50%;transform:translateX(-50%);"
    "z-index:999;background:rgba(255,255,255,.93);padding:5px 17px;"
    "border-radius:4px;font-family:monospace;font-size:13px;"
    "box-shadow:0 2px 6px rgba(0,0,0,.16);pointer-events:none;color:#1e293b;}"
    "#ctip{position:fixed;z-index:3000;background:rgba(15,23,42,.95);"
    "border:1px solid rgba(56,189,248,.35);border-radius:5px;padding:5px 9px;"
    "font-size:11px;color:#e2e8f0;pointer-events:none;display:none;"
    "white-space:pre;max-width:230px;line-height:1.55;}"
)


# ════════════════════════════════════════════════════════════
# 私有：模式相关片段
# ════════════════════════════════════════════════════════════

def _hover_js(enable_hover: bool) -> str:
    if enable_hover:
        return "const OP_DIM=0.06;function op(i){return hovI<0?1:(i===hovI?1:OP_DIM);}"
    return "function op(i){return 1;}"


def _pts_btn_html(mode: str) -> str:
    return (
        "<button class='pb cy' id='pts-btn' onclick='togglePts()'>● 数据点</button>"
        if mode == "track" else ""
    )


def _pts_js(mode: str) -> str:
    if mode != "track":
        return "let showPts=false;"
    return (
        "let showPts=true;"
        "function togglePts(){"
        "showPts=!showPts;"
        "var b=document.getElementById('pts-btn');"
        "b.className=showPts?'pb cy':'pb dim';"
        "schedRender();}"
    )


def _res_js_arrays() -> str:
    """从 config.RESOLUTION_LEVELS 生成前端 JS 数组。"""
    ms_vals  = "[" + ",".join(str(ms)    for ms, _   in vc.RESOLUTION_LEVELS) + "]"
    lbl_vals = "[" + ",".join(f"'{lbl}'" for _,  lbl in vc.RESOLUTION_LEVELS) + "]"
    return f"const RES_S={ms_vals};\nconst RES_L={lbl_vals};\n"


# ════════════════════════════════════════════════════════════
# 公开：生成 HTML 字符串
# ════════════════════════════════════════════════════════════

def render(
    data_json:    str,
    colors_json:  str,
    mode:         str,
    map_center:   list,
    ts_min:       int,
    ts_max:       int,
    title:        str,
    enable_hover: bool = True,
) -> str:
    """
    生成完整时间轴交互地图 HTML（纯函数，不写文件）。

    参数
    ----
    data_json    : JSON 字符串 [{"id":…, "pts":[[lat,lon,ts_ms,spd],…]}]
    colors_json  : JSON 字符串 HEX 颜色列表
    mode         : 'scatter' | 'track'
    map_center   : [lat, lon]
    ts_min/max   : 时间戳范围（毫秒）
    title        : 页面标题
    enable_hover : False 关闭 hover（大数据优化）
    """
    lat_c, lon_c = map_center
    css = _CSS_FIXED + scale_css() + tile_panel_css()
    res_js = _res_js_arrays()

    html  = "<!DOCTYPE html>\n<html lang='zh'>\n<head>\n"
    html += "<meta charset='utf-8'/>\n"
    html += f"<title>{title}</title>\n"
    html += "<link rel='stylesheet' href='https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css'/>\n"
    html += "<script src='https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js'></script>\n"
    html += f"<style>{css}</style>\n</head>\n<body>\n"
    html += "<div id='map'></div>\n"
    html += f"<div id='maptitle'>{title}</div>\n"
    html += "<div id='ctip'></div>\n"
    html += scale_html()
    html += tile_panel_html()
    html += (
        "<div id='fp'>\n"
        "  <div id='fp-hd'>\n"
        "    <div id='fp-tr'>\n"
        "      <h3>🔍 船只筛选</h3>\n"
        "      <button id='fp-close' onclick='toggleFP()' title='关闭'>✕</button>\n"
        "    </div>\n"
        "    <input id='fp-q' type='text' placeholder='搜索 vessel ID…' oninput='fpFilter()'/>\n"
        "    <div id='fp-btns'>\n"
        "      <button class='pb gr' onclick='fpAll()'>全选</button>\n"
        "      <button class='pb cy' onclick='fpNone()'>全不选</button>\n"
        "      <button class='pb vi' onclick='fpInv()'>反选</button>\n"
        "    </div>\n"
        "  </div>\n"
        "  <div id='fp-list'></div>\n"
        "  <div id='fp-cnt'></div>\n"
        "</div>\n"
    )
    html += (
        "<div id='ctrl'>\n"
        "  <div id='row1'>\n"
        "    <div id='tl-disp'>🕐 …</div>\n"
        "    <div class='cg'>"
        "点间隔<input class='cs' id='tl-res' type='range' min='0'"
        f" max='{len(vc.RESOLUTION_LEVELS)-1}' value='0' step='1'/>"
        "<span id='res-v'>全部点</span></div>\n"
        "    <div class='sp'></div>\n"
        f"    {_pts_btn_html(mode)}\n"
        "    <button class='pb gr' onclick='toggleFP()'>☰ 筛选船只</button>\n"
        "  </div>\n"
        "  <div id='tl-wrap'>\n"
        "    <div id='tl-bg'></div><div id='tl-dens'></div><div id='tl-fill'></div>\n"
        "    <input id='tl-L' class='rt' type='range' min='0' max='1000' value='0' step='1'/>\n"
        "    <input id='tl-R' class='rt' type='range' min='0' max='1000' value='1000' step='1'/>\n"
        "    <div id='tl-stats'></div>\n"
        "  </div>\n"
        "</div>\n"
    )
    html += "<script>\n"
    html += f"const MODE='{mode}',TS_MIN={ts_min},TS_MAX={ts_max};\n"
    html += f"const ALL_DATA={data_json};\n"
    html += f"const COLORS={colors_json};\n"
    html += f"const BOUNDS=[[{vc.LAT_MIN},{vc.LON_MIN}],[{vc.LAT_MAX},{vc.LON_MAX}]];\n"
    html += f"const BOX=[{vc.BOX_LAT_MIN},{vc.BOX_LON_MIN},{vc.BOX_LAT_MAX},{vc.BOX_LON_MAX}];\n"
    html += "const cvs=L.canvas({padding:0.5,tolerance:6});\n"
    html += f"const map=L.map('map',{{renderer:cvs,preferCanvas:true,zoomControl:true}}).setView([{lat_c},{lon_c}],11);\n"
    html += "map.fitBounds(BOUNDS);\n"
    html += tile_layer_js()
    html += scale_js()
    html += (
        f"L.rectangle([[BOX[0],BOX[1]],[BOX[2],BOX[3]]],"
        f"{{color:'#e11d48',weight:2,dashArray:'8 4',fill:true,fillColor:'#e11d48',fillOpacity:.04,renderer:cvs}})"
        f".addTo(map).bindTooltip('研究区域 lon[{vc.BOX_LON_MIN},{vc.BOX_LON_MAX}] lat[{vc.BOX_LAT_MIN},{vc.BOX_LAT_MAX}]');\n"
    )
    html += "let hovI=-1,tsL=TS_MIN,tsR=TS_MAX;\n"
    html += _pts_js(mode) + "\n"
    html += "const hidSet=new Set();\n"
    html += res_js
    html += "let resI=0;\n"
    html += "const grps=ALL_DATA.map(()=>L.layerGroup().addTo(map));\n"
    html += _hover_js(enable_hover) + "\n"
    html += (
        "(function(){\n"
        "  const el=document.getElementById('tl-dens'),N=80,span=TS_MAX-TS_MIN||1;\n"
        "  const bins=new Array(N).fill(0);\n"
        "  ALL_DATA.forEach(d=>d.pts.forEach(p=>{bins[Math.min(N-1,Math.floor((p[2]-TS_MIN)/span*N))]++;}));\n"
        "  const mx=Math.max(1,...bins);\n"
        "  el.innerHTML=bins.map(v=>`<div class='db' style='height:${Math.max(1,Math.round(v/mx*14))}px'></div>`).join('');\n"
        "})();\n"
        "const slL=document.getElementById('tl-L'),slR=document.getElementById('tl-R');\n"
        "const fillEl=document.getElementById('tl-fill');\n"
        "function syncFill(){const lp=slL.value/1000,rp=slR.value/1000;"
        "fillEl.style.left=(lp*100)+'%';fillEl.style.width=((rp-lp)*100)+'%';}\n"
        "function onRange(){\n"
        "  let lv=+slL.value,rv=+slR.value;\n"
        "  if(lv>rv){var t=lv;lv=rv;rv=t;slL.value=lv;slR.value=rv;}\n"
        "  tsL=TS_MIN+Math.round(lv/1000*(TS_MAX-TS_MIN));\n"
        "  tsR=TS_MIN+Math.round(rv/1000*(TS_MAX-TS_MIN));\n"
        "  syncFill();schedRender();\n"
        "}\n"
        "slL.addEventListener('input',onRange);slR.addEventListener('input',onRange);syncFill();\n"
        "let fpOpen=false;\n"
        "function toggleFP(){fpOpen=!fpOpen;document.getElementById('fp').classList.toggle('open',fpOpen);}\n"
        "function buildFP(){\n"
        "  document.getElementById('fp-list').innerHTML=ALL_DATA.map((d,i)=>{\n"
        "    const c=COLORS[i%COLORS.length];\n"
        "    return '<label class=\"fpr\" data-i=\"'+i+'\">'+\n"
        "      '<input class=\"fpc\" type=\"checkbox\" checked data-i=\"'+i+'\" onchange=\"fpChg('+i+',this.checked)\"/>'+\n"
        "      '<div class=\"fpd\" style=\"background:'+c+'\"></div>'+\n"
        "      '<span class=\"fpl\">'+String(d.id)+'</span></label>';\n"
        "  }).join('');fpCnt();\n"
        "}\n"
        "buildFP();\n"
        "function fpFilter(){\n"
        "  const q=document.getElementById('fp-q').value.toLowerCase();\n"
        "  document.querySelectorAll('.fpr').forEach(r=>{\n"
        "    r.style.display=r.querySelector('.fpl').textContent.toLowerCase().includes(q)?'':' none';\n"
        "  });\n"
        "}\n"
        "function fpChg(i,on){if(on)hidSet.delete(i);else hidSet.add(i);fpCnt();schedRender();}\n"
        "function fpAll(){hidSet.clear();document.querySelectorAll('.fpc').forEach(c=>c.checked=true);fpCnt();schedRender();}\n"
        "function fpNone(){ALL_DATA.forEach((_,i)=>hidSet.add(i));document.querySelectorAll('.fpc').forEach(c=>c.checked=false);fpCnt();schedRender();}\n"
        "function fpInv(){ALL_DATA.forEach((_,i)=>{if(hidSet.has(i))hidSet.delete(i);else hidSet.add(i);});document.querySelectorAll('.fpc').forEach(c=>c.checked=!c.checked);fpCnt();schedRender();}\n"
        "function fpCnt(){document.getElementById('fp-cnt').textContent='显示 '+(ALL_DATA.length-hidSet.size)+' / '+ALL_DATA.length+' 条';}\n"
        "function applyRes(pts){\n"
        "  const iv=RES_S[resI];if(iv<=0||pts.length<2)return pts;\n"
        "  const out=[pts[0]];let last=pts[0][2];\n"
        "  for(let k=1;k<pts.length-1;k++){if(pts[k][2]-last>=iv){out.push(pts[k]);last=pts[k][2];}}\n"
        "  out.push(pts[pts.length-1]);return out;\n"
        "}\n"
        "function fmt(ms){return new Date(ms).toISOString().replace('T',' ').slice(0,19)+' UTC';}\n"
        "const ctip=document.getElementById('ctip');\n"
        "function showTip(e,html){ctip.innerHTML=html;ctip.style.display='block';mvTip(e);}\n"
        "function mvTip(e){const ev=e.originalEvent||e;ctip.style.left=(ev.clientX+14)+'px';ctip.style.top=(ev.clientY-10)+'px';}\n"
        "function hideTip(){ctip.style.display='none';}\n"
        "map.on('mousemove',mvTip);\n"
        "let raf=null;\n"
        "function schedRender(){if(raf)cancelAnimationFrame(raf);raf=requestAnimationFrame(doRender);}\n"
        "function doRender(){\n"
        "  document.getElementById('tl-disp').textContent='🕐 '+fmt(tsL)+' → '+fmt(tsR);\n"
        "  render();\n"
        "}\n"
        "function render(){\n"
        "  let vis=0;\n"
        "  const span=tsR-tsL||1;\n"
        "  ALL_DATA.forEach((d,i)=>{\n"
        "    const g=grps[i];g.clearLayers();\n"
        "    if(hidSet.has(i))return;\n"
        "    const col=COLORS[i%COLORS.length],a=op(i);\n"
        "    let pts=applyRes(d.pts.filter(p=>p[2]>=tsL&&p[2]<=tsR));\n"
        "    if(!pts.length)return;\n"
        "    if(MODE==='scatter'){\n"
        "      pts.forEach(p=>{\n"
        "        const age=(tsR-p[2])/span;\n"
        "        L.circleMarker([p[0],p[1]],{\n"
        "          renderer:cvs,radius:3,color:col,fillColor:col,\n"
        "          fillOpacity:Math.max(.2,1-age*.6),weight:0,interactive:false\n"
        "        }).addTo(g);\n"
        "      });\n"
        "      vis+=pts.length;\n"
        "    }else{\n"
        "      if(pts.length<1)return;\n"
        "      vis+=pts.length;\n"
        "      const coords=pts.map(p=>[p[0],p[1]]);\n"
        "      if(pts.length>=2){\n"
        "        const pl=L.polyline(coords,{renderer:cvs,color:col,weight:2.5,opacity:.9*a,interactive:true});\n"
        "        pl.on('mouseover',e=>{hovI=i;schedRender();showTip(e,'🚢 '+d.id+'\\n'+pts.length+' 个点');});\n"
        "        pl.on('mouseout',()=>{hovI=-1;schedRender();hideTip();});\n"
        "        pl.addTo(g);\n"
        "        if(showPts){\n"
        "          pts.forEach(p=>L.circleMarker([p[0],p[1]],{\n"
        "            renderer:cvs,radius:2,color:col,fillColor:'#fff',\n"
        "            fillOpacity:.75*a,weight:1,opacity:a,interactive:false\n"
        "          }).addTo(g));\n"
        "          L.circleMarker(coords[0],{renderer:cvs,radius:5,color:'#16a34a',fillColor:'#16a34a',fillOpacity:a,weight:1.5,interactive:false}).addTo(g);\n"
        "          L.circleMarker(coords[coords.length-1],{renderer:cvs,radius:5,color:'#dc2626',fillColor:'#dc2626',fillOpacity:a,weight:1.5,interactive:false}).addTo(g);\n"
        "        }\n"
        "        const last=pts[pts.length-1];\n"
        "        const cm=L.circleMarker([last[0],last[1]],{\n"
        "          renderer:cvs,radius:6,color:'#f0f9ff',fillColor:col,fillOpacity:a,weight:2,interactive:true\n"
        "        });\n"
        "        cm.on('mouseover',e=>{hovI=i;schedRender();\n"
        "          showTip(e,'🚢 '+d.id+'\\nspd:'+(last[3]!=null?last[3].toFixed(1):'—')+'\\n'+fmt(last[2]));});\n"
        "        cm.on('mouseout',()=>{hovI=-1;schedRender();hideTip();});\n"
        "        cm.addTo(g);\n"
        "      }else{\n"
        "        L.circleMarker([pts[0][0],pts[0][1]],{renderer:cvs,radius:5,color:'#f0f9ff',fillColor:col,fillOpacity:a,weight:2}).addTo(g);\n"
        "      }\n"
        "    }\n"
        "  });\n"
        "  document.getElementById('tl-stats').textContent=vis+(MODE==='scatter'?' 个可见点':' 条可见航迹');\n"
        "}\n"
        "document.getElementById('tl-res').addEventListener('input',function(){\n"
        "  resI=+this.value;document.getElementById('res-v').textContent=RES_L[resI];schedRender();\n"
        "});\n"
    )
    html += draggable_js()
    html += (
        "makeDraggable(document.getElementById('layer-panel'),document.querySelector('#layer-panel h4'));\n"
        "makeDraggable(document.getElementById('scalebox'));\n"
        "schedRender();\n"
        "</script>\n</body>\n</html>"
    )
    return html


# ════════════════════════════════════════════════════════════
# 公开：从 DataFrame 序列化并写出 HTML 文件
# ════════════════════════════════════════════════════════════

def build(
    df_all:       pd.DataFrame,
    out_path:     str,
    title:        str,
    mode:         str  = "scatter",
    enable_hover: bool = True,
) -> None:
    """
    从 DataFrame 生成时间轴地图 HTML 并写出文件。

    参数
    ----
    df_all       : 含 vessel_id/track_id、lat、lon、timestamp、speed 的 DataFrame
    out_path     : 输出 HTML 路径
    title        : 页面标题
    mode         : 'scatter'（原始散点）| 'track'（最终航迹）
    enable_hover : False 关闭 hover 高亮（大数据时建议关闭）
    """
    id_col = "vessel_id" if mode == "scatter" else "track_id"
    ids    = df_all[id_col].unique().tolist()
    colors = palette(len(ids))
    data   = []
    for vid in ids:
        sub = df_all[df_all[id_col] == vid].sort_values("timestamp")
        sub = downsample(sub, vc.MAX_TRACK_POINTS)
        pts = [
            [round(float(r.lat), 6), round(float(r.lon), 6),
             int(r.timestamp),       round(float(r.get("speed", 0)), 2)]
            for _, r in sub.iterrows()
        ]
        data.append({"id": str(vid), "pts": pts})

    html = render(
        data_json    = json.dumps(data,   ensure_ascii=False),
        colors_json  = json.dumps(colors, ensure_ascii=False),
        mode         = mode,
        map_center   = vc.MAP_CENTER,
        ts_min       = int(df_all["timestamp"].min()),
        ts_max       = int(df_all["timestamp"].max()),
        title        = title,
        enable_hover = enable_hover,
    )
    save_html(out_path, html)
