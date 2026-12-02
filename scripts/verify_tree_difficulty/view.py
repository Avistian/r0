"""Dependency-free local surface viewer; hover reveals retained mechanism values."""

import json


def surface_view(path, family, grid, response):
    payload = json.dumps({"grid": grid.tolist(), "response": response.tolist()}, allow_nan=False)
    html = """<!doctype html><meta charset="utf-8"><title>Tree mechanism response</title>
<style>body{font:18px system-ui;max-width:760px;margin:40px auto;background:#fafafa}
canvas{border:1px solid #444;width:528px;height:528px;image-rendering:pixelated}
output{display:block;margin:16px 0;font-family:monospace}</style>
<h1>FAMILY: noiseless response</h1>
<p>Both feature axes span −2 to 2; x increases right, y increases upward.
Colors scale from this surface's minimum (blue) to maximum (red).
The pure-noise conditional mean is zero; random labels are in the archive.</p>
<canvas width="33" height="33"></canvas><output>Hover for exact retained values</output>
<script>
const data=PAYLOAD, c=document.querySelector('canvas'), ctx=c.getContext('2d');
const low=Math.min(...data.response), high=Math.max(...data.response);
data.response.forEach((v,i)=>{const t=high===low?.5:(v-low)/(high-low);
ctx.fillStyle=`rgb(${Math.round(255*t)},80,${Math.round(255*(1-t))})`;
ctx.fillRect(i%33,32-Math.floor(i/33),1,1)});
c.onmousemove=e=>{const box=c.getBoundingClientRect();
const x=Math.min(32,Math.max(0,Math.floor((e.clientX-box.left)*33/box.width)));
const y=32-Math.min(32,Math.max(0,Math.floor((e.clientY-box.top)*33/box.height)));
const i=y*33+x;document.querySelector('output').textContent=
`x=${data.grid[i][0]}, y=${data.grid[i][1]}, f=${data.response[i]}; range=[${low},${high}]`};
</script>"""
    path.write_text(html.replace("FAMILY", family).replace("PAYLOAD", payload))
