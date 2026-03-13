"""
viz/anchorage.py
================
锚泊专项地图 HTML 生成器（独立 Leaflet，无时间轴）。

地图特性：
  - 气泡大小 ∝ 持续时间（sqrt 映射 [BUBBLE_RADIUS_MIN, BUBBLE_RADIUS_MAX]）
  - 颜色按时长分段（来自 config.BUBBLE_COLOR_BREAKS）
  - 侧边栏列表可点击跳转到对应锚泊点
  - 「显示轨迹点」开关（独立于气泡标记）
  - 底图图层切换面板 / n mile 比例尺 / 持续时间图例（均可拖动）

对外接口：
  build(events, out_path, title) → None
"""

import json
import math

from . import config as vc
from .io_utils import save_html
from .js_snippets import scale_css, tile_panel_css, scale_js, tile_layer_js, draggable_js


# ════════════════════════════════════════════════════════════
# 私有：气泡样式
# ════════════════════════════════════════════════════════════

def _bubble_color(dur_min: int) -> str:
    for threshold, color in vc.BUBBLE_COLOR_BREAKS:
        if threshold is None or dur_min < threshold:
            return color
    return vc.BUBBLE_COLOR_BREAKS[-1][1]


def _bubble_r(dur_min: int, d_max: int) -> float:
    span = vc.BUBBLE_RADIUS_MAX - vc.BUBBLE_RADIUS_MIN
    return vc.BUBBLE_RADIUS_MIN + span * math.sqrt(dur_min / max(d_max, 1))


# ════════════════════════════════════════════════════════════
# 私有：HTML 生成
# ════════════════════════════════════════════════════════════

def _build_html(events: list, title: str) -> str:
    if not events:
        return ""

    d_max        = max(e["dur_min"] for e in events) or 1
    lat_c, lon_c = vc.MAP_CENTER

    evs_json = json.dumps([{
        "vid":   e["vessel_id"],
        "lat":   e["lat"],
        "lon":   e["lon"],
        "start": e["ts_start"],
        "end":   e["ts_end"],
        "dur":   e["dur_min"],
        "r":     round(_bubble_r(e["dur_min"], d_max), 1),
        "color": _bubble_color(e["dur_min"]),
        "pts":   [[round(p[0], 6), round(p[1], 6)] for p in e["pts"][:200]],
    } for e in events], ensure_ascii=False)

    sc_css = scale_css()
    lp_css = tile_panel_css()

    # 颜色图例条目（从 config 动态生成）
    breaks = vc.BUBBLE_COLOR_BREAKS
    labels = ["< 2 小时", "2 – 6 小时", "6 – 12 小时", "> 12 小时"]
    sizes  = [12, 14, 18, 22]
    legend_rows = "".join(
        f'<div class="leg-row">'
        f'<div class="leg-circle" style="width:{sz}px;height:{sz}px;background:{clr}"></div>'
        f'<span class="leg-lbl">{lbl}</span></div>\n'
        for (_, clr), lbl, sz in zip(breaks, labels, sizes)
    )

    html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css"/>
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>
* {{ box-sizing:border-box; margin:0; padding:0; }}
body {{ font-family:'Courier New',monospace; background:#0f172a; color:#e2e8f0;
       height:100vh; display:flex; overflow:hidden; }}
#map {{ flex:1; }}
#sidebar {{
  width:240px; background:rgba(15,23,42,.97);
  border-left:1px solid rgba(148,163,184,.12);
  display:flex; flex-direction:column; overflow:hidden;
}}
#sidebar-header {{
  padding:12px 14px 8px; font-size:12px; color:#94a3b8;
  border-bottom:1px solid rgba(148,163,184,.1);
}}
#sidebar-header h3 {{ font-size:13px; color:#e2e8f0; margin-bottom:4px; }}
#ev-list {{ flex:1; overflow-y:auto; padding:6px 0; }}
.ev-item {{
  padding:7px 14px; cursor:pointer;
  border-left:3px solid transparent;
  transition:background .15s, border-color .15s;
}}
.ev-item:hover  {{ background:rgba(56,189,248,.08); border-color:#38bdf8; }}
.ev-item.active {{ background:rgba(56,189,248,.12); border-color:#38bdf8; }}
.ev-vid  {{ font-size:11px; color:#e2e8f0; font-weight:bold; }}
.ev-meta {{ font-size:10px; color:#64748b; margin-top:2px; }}
#anc-legend {{
  position:absolute; bottom:24px; left:12px; z-index:1000;
  background:rgba(15,23,42,.92); border:1px solid rgba(148,163,184,.14);
  border-radius:6px; padding:10px 14px; font-size:11px; cursor:move;
}}
#anc-legend h4 {{ color:#94a3b8; font-size:10px; margin-bottom:6px; letter-spacing:.05em; }}
.leg-row {{ display:flex; align-items:center; gap:8px; margin:4px 0; }}
.leg-circle {{ border-radius:50%; flex-shrink:0; }}
.leg-lbl {{ color:#cbd5e1; }}
#map-title {{
  position:absolute; top:12px; left:50%; transform:translateX(-50%);
  z-index:999; background:rgba(255,255,255,.93); padding:5px 18px;
  border-radius:4px; font-family:monospace; font-size:13px;
  box-shadow:0 2px 6px rgba(0,0,0,.16); pointer-events:none; color:#1e293b;
}}
{sc_css}
{lp_css}
</style>
</head>
<body>
<div id="map"></div>
<div id="map-title">{title}</div>
<div id="scalebox">
  <div class="sc-row">
    <span class="sc-lbl" id="sc-nm-lbl"></span>
    <div class="sc-bar" id="sc-nm"></div>
  </div>
</div>
<div id="layer-panel">
  <h4 class="drag-handle">底图图层 ⠿</h4>
  <div id="layer-list"></div>
</div>
<div id="anc-legend">
  <h4>持续时间</h4>
  {legend_rows}
  <div style="margin-top:8px;color:#475569;font-size:10px;">气泡大小 ∝ 持续时间</div>
</div>
<div id="sidebar">
  <div id="sidebar-header">
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:4px;">
      <h3>⚓ 锚泊事件列表</h3>
      <button id="pts-toggle"
        style="background:none;border:1px solid #38bdf8;border-radius:12px;
               color:#38bdf8;font-size:10px;padding:2px 8px;cursor:pointer;
               font-family:inherit;transition:background .15s,color .15s;"
        onclick="togglePts()">● 显示轨迹点</button>
    </div>
    <div id="ev-count"></div>
  </div>
  <div id="ev-list"></div>
</div>
<script>
const EVENTS = {evs_json};
const LAT_C={lat_c}, LON_C={lon_c};
const BOUNDS=[[{vc.LAT_MIN},{vc.LON_MIN}],[{vc.LAT_MAX},{vc.LON_MAX}]];
const BOX=[{vc.BOX_LAT_MIN},{vc.BOX_LON_MIN},{vc.BOX_LAT_MAX},{vc.BOX_LON_MAX}];
const map = L.map('map').setView([LAT_C,LON_C],11);
map.fitBounds(BOUNDS);
"""

    html += tile_layer_js()
    html += scale_js()
    html += draggable_js()
    html += f"""
makeDraggable(document.getElementById('layer-panel'),document.querySelector('#layer-panel h4'));
makeDraggable(document.getElementById('scalebox'));
makeDraggable(document.getElementById('anc-legend'));

L.rectangle([[BOX[0],BOX[1]],[BOX[2],BOX[3]]],
  {{color:'#e11d48',weight:1.5,dashArray:'6 3',fill:true,fillColor:'#e11d48',fillOpacity:.03}}).addTo(map);

function fmtTs(ms) {{
  return new Date(ms).toISOString().replace('T',' ').slice(0,16)+' UTC';
}}
function fmtDur(min) {{
  if(min<60) return min+'分钟';
  const h=Math.floor(min/60), m=min%60;
  return h+'小时'+(m?m+'分':'');
}}

let activeIdx=-1, showDots=false;
const markers=[], polylines=[], dotLayers=[];

function togglePts(){{
  showDots=!showDots;
  const btn=document.getElementById('pts-toggle');
  btn.style.background=showDots?'#38bdf8':'none';
  btn.style.color=showDots?'#0f172a':'#38bdf8';
  dotLayers.forEach(dl=>showDots?dl.addTo(map):dl.remove());
}}

EVENTS.forEach((ev,i)=>{{
  const pl=L.polyline(ev.pts,{{color:ev.color,weight:4,opacity:.6}});
  polylines.push(pl);
  const dlg=L.layerGroup();
  ev.pts.forEach(p=>L.circleMarker(p,{{radius:3,color:ev.color,
    fillColor:'#fff',fillOpacity:.8,weight:1}}).addTo(dlg));
  dotLayers.push(dlg);
  const cm=L.circleMarker([ev.lat,ev.lon],{{
    radius:ev.r, color:ev.color, weight:2,
    fillColor:ev.color, fillOpacity:.55,
  }});
  cm.bindPopup(`
    <div style="font-family:monospace;font-size:12px;min-width:200px;">
      <b>⚓ ${{ev.vid}}</b><br/>
      开始：${{fmtTs(ev.start)}}<br/>
      结束：${{fmtTs(ev.end)}}<br/>
      时长：<b>${{fmtDur(ev.dur)}}</b><br/>
      位置：${{ev.lat.toFixed(4)}}°N, ${{ev.lon.toFixed(4)}}°E
    </div>
  `);
  cm.on('click',()=>selectEvent(i));
  cm.on('mouseover',()=>cm.openTooltip());
  cm.bindTooltip(`⚓ ${{ev.vid}}  ${{fmtDur(ev.dur)}}`);
  cm.addTo(map);
  markers.push(cm);
}});

function selectEvent(i) {{
  if(activeIdx>=0) {{
    markers[activeIdx].setStyle({{fillOpacity:.55}});
    polylines[activeIdx].remove();
    document.querySelectorAll('.ev-item')[activeIdx].classList.remove('active');
  }}
  activeIdx=i;
  markers[i].setStyle({{fillOpacity:.9}});
  polylines[i].addTo(map);
  map.setView([EVENTS[i].lat,EVENTS[i].lon],13,{{animate:true}});
  const items=document.querySelectorAll('.ev-item');
  items[i].classList.add('active');
  items[i].scrollIntoView({{behavior:'smooth',block:'nearest'}});
}}

document.getElementById('ev-count').textContent=`共 ${{EVENTS.length}} 个锚泊事件`;
document.getElementById('ev-list').innerHTML=EVENTS.map((ev,i)=>
  `<div class="ev-item" data-i="${{i}}" onclick="selectEvent(${{i}})">
    <div class="ev-vid" style="color:${{ev.color}}">⚓ ${{ev.vid}}</div>
    <div class="ev-meta">${{fmtTs(ev.start)}}</div>
    <div class="ev-meta">时长：${{fmtDur(ev.dur)}}</div>
  </div>`
).join('');
</script>
</body>
</html>"""
    return html


# ════════════════════════════════════════════════════════════
# 公开接口
# ════════════════════════════════════════════════════════════

def build(events: list, out_path: str, title: str) -> None:
    """
    生成并写出锚泊专项地图 HTML。

    参数
    ----
    events   : data_utils.extract_stop_events() 返回的事件列表
    out_path : 输出 HTML 文件路径
    title    : 页面标题
    """
    html = _build_html(events, title)
    if html:
        save_html(out_path, html)
