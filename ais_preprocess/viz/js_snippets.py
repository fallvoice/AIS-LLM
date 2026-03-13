"""
viz/js_snippets.py — 可复用前端 JavaScript / CSS / HTML 片段
=============================================================
各函数均返回纯字符串，供 timeline.py / anchorage.py 拼接到 HTML 中。

CSS  : scale_css()、tile_panel_css()
HTML : scale_html()、tile_panel_html()
JS   : scale_js()、tile_layer_js()、draggable_js()
"""

from . import config as vc


# ── CSS ───────────────────────────────────────────────────────────────────

def scale_css() -> str:
    """n mile 比例尺 CSS（#scalebox 及子元素）。"""
    return (
        "#scalebox{position:absolute;bottom:108px;right:60px;z-index:900;"
        "display:flex;flex-direction:column;gap:3px;pointer-events:auto;align-items:flex-end;}"
        ".sc-row{display:flex;align-items:center;gap:4px;}"
        f".sc-bar{{height:5px;background:{vc.SCALE_COLOR};border:1.5px solid {vc.SCALE_COLOR};"
        "border-top:none;min-width:20px;transition:width .15s;}"
        ".sc-lbl{font-size:10px;font-family:monospace;color:#e2e8f0;"
        "text-shadow:0 1px 2px rgba(0,0,0,.8);white-space:nowrap;}"
    )


def tile_panel_css() -> str:
    """底图图层切换面板 CSS（#layer-panel 及子元素）。"""
    return (
        "#layer-panel{position:absolute;top:52px;right:12px;z-index:900;"
        "background:rgba(15,23,42,.92);border:1px solid rgba(148,163,184,.15);"
        "border-radius:6px;padding:7px 10px;font-size:11px;font-family:monospace;min-width:168px;}"
        "#layer-panel h4{font-size:10px;color:#64748b;letter-spacing:.06em;"
        "margin-bottom:6px;text-transform:uppercase;cursor:move;user-select:none;}"
        ".lyr-row{display:flex;align-items:center;gap:7px;padding:3px 0;cursor:pointer;}"
        ".lyr-row:hover .lyr-lbl{color:#e2e8f0;}"
        ".lyr-lbl{color:#94a3b8;transition:color .12s;white-space:nowrap;}"
        ".lyr-cb{width:13px;height:13px;accent-color:#38bdf8;cursor:pointer;flex-shrink:0;}"
        ".drag-handle{cursor:move;user-select:none;}"
    )


# ── HTML DOM ──────────────────────────────────────────────────────────────

def scale_html() -> str:
    """n mile 比例尺 DOM 片段（需配合 scale_css + scale_js）。"""
    return (
        "<div id='scalebox' class='drag-handle'>\n"
        "  <div class='sc-row'>"
        "<span class='sc-lbl' id='sc-nm-lbl'></span>"
        "<div class='sc-bar' id='sc-nm'></div>"
        "</div>\n"
        "</div>\n"
    )


def tile_panel_html() -> str:
    """底图图层切换面板 DOM 片段（需配合 tile_panel_css + tile_layer_js）。"""
    return (
        "<div id='layer-panel'>\n"
        "  <h4 class='drag-handle'>底图图层 ⠿</h4>\n"
        "  <div id='layer-list'></div>\n"
        "</div>\n"
    )


# ── JavaScript ────────────────────────────────────────────────────────────

def scale_js() -> str:
    """
    动态 n mile 比例尺 JS。
    · 依赖地图变量名 `map`
    · 依赖 DOM id: sc-nm、sc-nm-lbl
    · 始终以 n mile 为单位；< 1 时显示两位小数
    """
    target = vc.SCALE_TARGET_PX
    return (
        "// ── 动态 n mile 比例尺 ──\n"
        "function updateScale(){\n"
        "  const ctr=map.getCenter();\n"
        "  const latRad=ctr.lat*Math.PI/180;\n"
        f"  const mpp=(40075016.686*Math.cos(latRad))/(256*Math.pow(2,map.getZoom()));\n"
        f"  const targetW={target};\n"
        "  function niceNum(x){\n"
        "    const p=Math.pow(10,Math.floor(Math.log10(x)));\n"
        "    const f=x/p;\n"
        "    return f<1.5?p:(f<3?2*p:(f<7?5*p:10*p));\n"
        "  }\n"
        "  const rawNm=targetW*mpp/1852;\n"
        "  const niceNm=niceNum(rawNm);\n"
        "  const wNm=Math.round(niceNm*1852/mpp);\n"
        "  document.getElementById('sc-nm').style.width=wNm+'px';\n"
        "  document.getElementById('sc-nm-lbl').textContent=\n"
        "    niceNm>=1?niceNm+' n mile':niceNm.toFixed(2)+' n mile';\n"
        "}\n"
        "map.on('zoomend moveend',updateScale);\n"
        "updateScale();\n"
    )


def tile_layer_js() -> str:
    """
    底图图层定义 + 切换逻辑 JS。
    · 图层定义来自 viz/config.TILE_LAYERS
    · 默认图层为 DEFAULT_TILE_ID（即列表第一条）
    · 依赖地图变量名 `map`，DOM id `layer-list`
    """
    defs_js = ",\n  ".join(
        f"{{id:'{tid}',label:'{label}',url:'{url}',attr:'{attr}'}}"
        for tid, label, url, attr in vc.TILE_LAYERS
    )
    default_id = vc.DEFAULT_TILE_ID
    return (
        "// ── 底图图层定义 ──\n"
        f"const TILE_DEFS=[\n  {defs_js}\n];\n"
        f"let activeTileId='{default_id}';\n"
        f"let currentTile=L.tileLayer(TILE_DEFS.find(t=>t.id==='{default_id}').url,"
        f"{{attribution:TILE_DEFS.find(t=>t.id==='{default_id}').attr,maxZoom:19}}).addTo(map);\n"
        "// ── 图层切换面板 ──\n"
        "document.getElementById('layer-list').innerHTML=TILE_DEFS.map(t=>`\n"
        "  <label class='lyr-row'>\n"
        f"    <input class='lyr-cb' type='radio' name='lyr' value='${{t.id}}' ${{t.id==='{default_id}'?'checked':''}}\n"
        "      onchange='switchTile(\"${t.id}\")'>\n"
        "    <span class='lyr-lbl'>${t.label}</span>\n"
        "  </label>`).join('');\n"
        "function switchTile(id){\n"
        "  const def=TILE_DEFS.find(t=>t.id===id); if(!def) return;\n"
        "  map.removeLayer(currentTile);\n"
        "  currentTile=L.tileLayer(def.url,{attribution:def.attr,maxZoom:19}).addTo(map);\n"
        "  currentTile.bringToBack();\n"
        "  activeTileId=id;\n"
        "}\n"
    )


def draggable_js() -> str:
    """
    通用拖动函数 makeDraggable(el, handle)。
    拖动开始时切换为 left/top 绝对定位；INPUT/LABEL 不触发拖动。
    """
    return (
        "// ── 通用拖动函数 ──\n"
        "function makeDraggable(el,handle){\n"
        "  handle=handle||el;\n"
        "  handle.addEventListener('mousedown',function(e){\n"
        "    if(e.target.tagName==='INPUT'||e.target.tagName==='LABEL')return;\n"
        "    e.preventDefault();\n"
        "    const sx=e.clientX-el.offsetLeft,sy=e.clientY-el.offsetTop;\n"
        "    el.style.right='auto';el.style.bottom='auto';\n"
        "    function onMove(e){el.style.left=(e.clientX-sx)+'px';el.style.top=(e.clientY-sy)+'px';}\n"
        "    function onUp(){document.removeEventListener('mousemove',onMove);"
        "document.removeEventListener('mouseup',onUp);}\n"
        "    document.addEventListener('mousemove',onMove);\n"
        "    document.addEventListener('mouseup',onUp);\n"
        "  });\n"
        "}\n"
    )
