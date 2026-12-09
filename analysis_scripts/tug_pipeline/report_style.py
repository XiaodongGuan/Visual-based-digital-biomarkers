"""Shared page style (tokens for both themes, fonts, tables, tooltip) for the hotasTUG HTML reports."""
HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&family=Source+Sans+3:ital,wght@0,400;0,600;1,400&family=Noto+Sans+SC:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light;
 --bg:#F4F7F8;--surface:#FFFFFF;--ink:#17242C;--ink-2:#4A5A64;--ink-3:#78858E;--line:#D8E0E5;--line-2:#EBF0F3;
 --accent:#0E6F8F;--accent-soft:#E2F0F5;--accent-ink:#0B5771;--warn-soft:#FBF1E6;--warn-ink:#8A4B12;
 --sit:#2a78d6;--s2s:#eb6834;--walk:#1baf7a;--turn:#eda100;--st2s:#e87ba4;--stand:#008300;
 --healthy:#2a78d6;--stroke:#e34948;--w:#86b6ef;--a:#1c5cab;--grid:#E4EAEE}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){color-scheme:dark;
 --bg:#0F161A;--surface:#182126;--ink:#E7EDF0;--ink-2:#B4C0C7;--ink-3:#7E8C95;--line:#2A3740;--line-2:#212D35;
 --accent:#5DB9D7;--accent-soft:#143641;--accent-ink:#8ED0E6;--warn-soft:#3A2A16;--warn-ink:#F0C48A;
 --sit:#3987e5;--s2s:#d95926;--walk:#199e70;--turn:#c98500;--st2s:#d55181;--stand:#008300;
 --healthy:#3987e5;--stroke:#e66767;--w:#86b6ef;--a:#3987e5;--grid:#243038}}
:root[data-theme="dark"]{color-scheme:dark;
 --bg:#0F161A;--surface:#182126;--ink:#E7EDF0;--ink-2:#B4C0C7;--ink-3:#7E8C95;--line:#2A3740;--line-2:#212D35;
 --accent:#5DB9D7;--accent-soft:#143641;--accent-ink:#8ED0E6;--warn-soft:#3A2A16;--warn-ink:#F0C48A;
 --sit:#3987e5;--s2s:#d95926;--walk:#199e70;--turn:#c98500;--st2s:#d55181;--stand:#008300;
 --healthy:#3987e5;--stroke:#e66767;--w:#86b6ef;--a:#3987e5;--grid:#243038}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Source Sans 3","Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;
 font-size:15.5px;line-height:1.55;padding-inline:20px;padding-block:32px 72px}
.wrap{max-width:1080px;margin:0 auto}
h1,h2,h3{font-family:"Source Serif 4","Noto Sans SC","PingFang SC",Georgia,serif;text-wrap:balance;margin:0}
h1{font-size:30px;line-height:1.2;font-weight:700}
h2{font-size:22px;font-weight:600;margin-top:8px}
h3{font-size:17px;font-weight:600;margin-top:20px}
.eyebrow{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--accent-ink);font-weight:600}
header.page{border-bottom:1px solid var(--line);padding-bottom:22px;margin-bottom:34px;display:grid;gap:10px}
header .sub{color:var(--ink-2);max-width:70ch}
header .meta{font-size:13px;color:var(--ink-3)}
section{margin-top:44px;display:grid;gap:14px}
p{margin:0;max-width:72ch}
p.en{color:var(--ink-2);font-size:14.5px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:24px}
@media (max-width:760px){.two{grid-template-columns:1fr}}
.tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:6px;background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:6px 10px;text-align:right;border-bottom:1px solid var(--line-2);white-space:nowrap}
th{font-weight:600;color:var(--ink-2);background:var(--surface);position:sticky;top:0}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:var(--surface)}
td.l,th.l{text-align:left}
tr.group td{background:var(--accent-soft);color:var(--accent-ink);font-weight:600;text-align:left}
td.mark{text-align:center;color:var(--ink-3)}
td.mark.on{color:var(--accent-ink);font-weight:600}
.delta-up{color:var(--accent-ink)} .delta-down{color:var(--warn-ink)}
.note{background:var(--warn-soft);color:var(--warn-ink);border-left:3px solid var(--warn-ink);padding:10px 14px;border-radius:4px;max-width:80ch}
.key{background:var(--accent-soft);border-left:3px solid var(--accent);padding:10px 14px;border-radius:4px;max-width:80ch}
figure{margin:0;background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:14px 16px}
figcaption{font-size:13px;color:var(--ink-3);margin-top:8px;max-width:80ch}
svg{width:100%;height:auto;display:block}
svg text{fill:var(--ink-2);font-family:"Source Sans 3","Noto Sans SC",system-ui,sans-serif;font-size:12px}
svg text.v{fill:var(--ink);font-variant-numeric:tabular-nums}
svg .grid{stroke:var(--grid);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--ink-2);margin-top:6px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:12px;height:12px;border-radius:2px;display:inline-block}
.bar{display:inline-block;height:9px;border-radius:0 3px 3px 0;vertical-align:middle;margin-right:6px}
details{border:1px solid var(--line);border-radius:6px;background:var(--surface);padding:8px 14px}
summary{cursor:pointer;font-weight:600;color:var(--accent-ink)}
details code{font-size:12.5px;line-height:1.7;word-break:break-word;color:var(--ink-2)}
.tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:12.5px;padding:6px 9px;border-radius:4px;max-width:320px;z-index:9;white-space:pre-line}
[data-tip]{cursor:default}
[data-tip]:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media (prefers-reduced-motion:no-preference){[data-tip]{transition:opacity .12s}}
ol,ul{margin:0;padding-left:22px;max-width:80ch} li{margin:4px 0}
.small{font-size:13px;color:var(--ink-3)}
</style>
"""

JS = """
<script>
(function(){var tip=document.createElement('div');tip.className='tip';tip.hidden=true;document.body.appendChild(tip);
document.addEventListener('mousemove',function(e){var t=e.target.closest&&e.target.closest('[data-tip]');if(!t){tip.hidden=true;return;}
tip.textContent=t.getAttribute('data-tip');tip.hidden=false;var x=e.clientX+14,y=e.clientY+14;
if(x+330>window.innerWidth)x=e.clientX-330;if(y+80>window.innerHeight)y=e.clientY-70;tip.style.left=x+'px';tip.style.top=y+'px';});
document.addEventListener('mouseleave',function(){tip.hidden=true;});})();
</script>
"""
