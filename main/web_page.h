// Trang web nhúng vào chip (served o GET /)
// - Camera live là phần chính, chiếm toàn bộ chiều ngang
// - Kết quả nhận diện hiện dưới dạng pill nổi trên video
// - Chi tiết debug (ảnh 28x28, lịch sử) gom vào nút "debug"
#pragma once

static const char INDEX_HTML[] = R"rawliteral(<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EMNIST OCR - ESP32-S3</title>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b1220;color:#e5e7eb;min-height:100vh;display:flex;flex-direction:column;align-items:center}
.stage{width:min(900px,100vw);padding:10px 8px 24px}
.head{display:flex;align-items:center;gap:8px;padding:2px 4px 10px;font-size:13px;color:#94b8d0}
.head b{font-size:15px;color:#e5e7eb;margin-right:4px}
.dot{width:9px;height:9px;border-radius:50%;background:#ef4444;flex:0 0 auto}
.dot.on{background:#34d399;box-shadow:0 0 8px #34d399}
.vidwrap{position:relative;border-radius:14px;overflow:hidden;background:#111827;border:1px solid #1f2937}
img.live{width:100%;display:block}
.roi{position:absolute;left:32.5%;top:26.66%;width:35%;height:46.66%;border:2px dashed rgba(34,211,238,.6);border-radius:10px;pointer-events:none}
.roi span{position:absolute;top:-20px;left:0;font-size:10px;color:#22d3ee;background:rgba(2,6,23,.6);padding:1px 7px;border-radius:6px}
.pill{position:absolute;left:50%;bottom:12px;transform:translateX(-50%);display:flex;align-items:center;gap:12px;background:rgba(2,6,23,.75);backdrop-filter:blur(6px);border:1px solid #334155;border-radius:16px;padding:8px 16px;max-width:92%}
.pl{font-size:46px;font-weight:900;color:#34d399;line-height:1;min-width:30px;text-align:center}
.pinfo{min-width:120px}
.bar{height:8px;background:#1e293b;border-radius:99px;overflow:hidden;margin-bottom:5px}
.bar i{display:block;height:100%;width:0;background:linear-gradient(90deg,#34d399,#22d3ee);transition:width .25s}
.meta{display:flex;justify-content:space-between;gap:10px;font-size:11px;color:#94a3b8}
.chips{display:flex;gap:7px;margin-top:10px;overflow-x:auto;padding-bottom:2px}
.chip{flex:0 0 auto;background:#111827;border:1px solid #1f2937;border-radius:9px;padding:5px 11px;font-weight:800}
.chip.new{border-color:#34d399;color:#34d399}
.pl.small{font-size:18px;min-width:0;max-width:46vw;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.line\boxed{margin-top:10px;background:#0f1b2f;border:1px solid #16324f;border-radius:12px;padding:10px 12px}
.linehead{display:flex;justify-content:space-between;gap:10px;font-size:11px;color:#94a3b8;margin-bottom:4px}
.linetext{font-size:30px;font-weight:800;color:#34d399;letter-spacing:2px;min-height:40px;word-break:break-all;line-height:1.25}
.linetext.empty{font-size:15px;font-weight:600;color:#64748b;letter-spacing:0}
.linebtns{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
.tbtn.on{border-color:#34d399;color:#34d399}
.tbtn.warn{border-color:#f59e0b;color:#f59e0b}
.tools{display:flex;gap:8px;margin-top:10px}
.tbtn{font:600 12px system-ui;color:#94a3b8;background:#111827;border:1px solid #1f2937;border-radius:9px;padding:6px 12px;cursor:pointer}
.tbtn:hover{color:#38bdf8;border-color:#334155}
.dbg{display:flex;gap:12px;align-items:flex-start;margin-top:10px;flex-wrap:wrap}
.dbg.hidden{display:none}
.dbgcard{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:10px;font-size:11px;color:#94a3b8;text-align:center}
canvas{display:block;background:#0b1220;border-radius:8px;image-rendering:pixelated;margin-bottom:6px}
.hint{display:flex;gap:10px;background:#0f1b2f;border:1px solid #16324f;color:#b7d8f2;font-size:12px;border-radius:10px;padding:9px 12px;line-height:1.6}
</style>
</head>
<body>
<div class="stage">
  <div class="head"><b>EMNIST OCR</b><span class="dot" id="dot"></span><span id="stat">đang kết nối…</span></div>

  <div class="vidwrap">
    <img class="live" id="view" alt="camera">
    <div class="roi" id="roi"><span id="roiLabel">vùng ngắm 112×112 — đặt chữ vào đây</span></div>
    <div class="pill">
      <div class="pl" id="pred">…</div>
      <div class="pinfo">
        <div class="bar"><i id="bar"></i></div>
        <div class="meta"><span id="conf">tin cay: —</span><span id="lat"></span></div>
      </div>
    </div>
  </div>

  <div class="linebox">
    <div class="linehead"><span>chuỗi nhận diện</span><span id="lineMeta">—</span></div>
    <div class="linetext empty" id="lineText">chưa có chữ trong khung…</div>
    <div class="linebtns">
      <button class="tbtn" id="capBtn">📸 Nhận diện (chụp)</button>
      <button class="tbtn" id="runBtn">▶ Live</button>
      <button class="tbtn" id="clrBtn">🧹 Xóa</button>
      <button class="tbtn" id="ocrBtn">↔ Chế độ: 1 dòng</button>
    </div>
  </div>

  <div class="chips" id="hist"></div>

  <div class="tools">
    <button class="tbtn" id="dbgBtn">🔍 debug model</button>
  </div>

  <div class="dbg hidden" id="dbg">
    <div class="dbgcard">
      <canvas id="mini" width="140" height="140"></canvas>
      ảnh 28×28 model nhìn thấy
    </div>
    <div class="dbgcard" style="text-align:left;flex:1 1 200px;min-width:190px">
      <div style="font-weight:700;margin-bottom:4px">/diag trạng thái</div>
      <pre id="diag" style="margin:0;font-size:11px;color:#8ef0c2;white-space:pre-wrap">–</pre>
    </div>
    <div class="dbgcard" style="text-align:left;flex:1 1 200px;min-width:190px">
      <div style="font-weight:700;margin-bottom:4px">chỉnh hướng 28×28 (bấm tới khi chữ đúng)</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px">
        <button class="tbtn" onclick="toggleO('h')">↔ lật ngang</button>
        <button class="tbtn" onclick="toggleO('v')">↕ lật dọc</button>
        <button class="tbtn" onclick="toggleO('r')">🔄 xoay 90°</button>
        <button class="tbtn" onclick="toggleO('c')">📷 lật camera</button>
      </div>
      <pre id="orient" style="margin:0;font-size:11px;color:#e2e8f0;white-space:pre-wrap">–</pre>
    </div>
    <div class="dbgcard" style="text-align:left;flex:1 1 200px;min-width:190px">
      <div style="font-weight:700;margin-bottom:4px">chế độ xử lý nét</div>
      <div style="display:flex;gap:6px;margin-bottom:6px">
        <button class="tbtn" onclick="setMode(0)">✍ viết tay</button>
        <button class="tbtn" onclick="setMode(1)">🖨 in từ Word</button>
        <button class="tbtn" id="flipIn" onclick="toggleFlipIn()">↔ lật đầu vào</button>
        <button class="tbtn" id="flipView" onclick="toggleFlipView()">↔ lật ảnh xem</button>
      </div>
      <div style="display:flex;gap:8px;align-items:center;margin-bottom:6px">
        <label style="font-size:10px;color:#94a3b8;width:72px">ngưỡng mực (ink)</label>
        <input type="range" id="inkSlider" min="50" max="110" step="5" style="flex:1">
        <span id="inkVal" style="width:28px;text-align:right;font-weight:700;color:#38bdf8">95</span>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <label style="font-size:10px;color:#94a3b8;width:72px">nét mảnh (thin)</label>
        <input type="range" id="thinSlider" min="10" max="90" step="5" style="flex:1">
        <span id="thinVal" style="width:28px;text-align:right;font-weight:700;color:#38bdf8">35</span>
      </div>
      <div style="font-size:10px;color:#94a3b8">viết tay = bỏ qua erode/dilate; in Word = tự động nếu nét mảnh</div>
    </div>
    <div class="hint">
      Viết chữ to, nét đậm, giấy sáng, đặt trong khung nét đứt.<br>
      Trang web tự cập nhật. Nếu không thấy hình camera: kiểm tra chip đã nạp code, cùng mạng WiFi, và mở bằng http:// (không phải https://).
    </div>
  </div>
</div>

<script>
const $=id=>document.getElementById(id);
const view=$("view"),pred=$("pred"),bar=$("bar"),conf=$("conf"),lat=$("lat"),
      dot=$("dot"),stat=$("stat"),hist=$("hist"),dbg=$("dbg"),
      lineText=$("lineText"),lineMeta=$("lineMeta"),
      cv=$("mini"),ctx=cv.getContext("2d");

$("dbgBtn").onclick=()=>dbg.classList.toggle("hidden");

const streamURL="http://"+location.hostname+":81/stream";
view.src=streamURL;
view.onload=()=>{stat.textContent="camera đang chạy";};
view.onerror=()=>{
  dot.classList.remove("on");
  stat.textContent="không có tín hiệu camera — thử lại…";
  setTimeout(()=>{view.src=streamURL+"?t="+Date.now();},2000);
};

ctx.fillStyle="#0b1220";ctx.fillRect(0,0,140,140);

let lastChar="";
let ocrMode=0,frozen=false,cfgTick=0; // trạng thái từ /config (đặt TRƯỚC poll)
const history=[];
function pushChip(c){
  const i=history.indexOf(c);
  if(i>=0)history.splice(i,1);
  history.unshift(c);
  if(history.length>12)history.pop();
  hist.innerHTML=history.map((h,idx)=>
    '<span class="chip'+(idx===0?" new":"")+'">'+h+"</span>").join("");
}

async function poll(){
  try{
    const r=await fetch("/result",{cache:"no-store"});
    if(!r.ok)throw new Error(r.status);
    const d=await r.json();
    dot.classList.add("on");

    if(d.img&&d.img.length===784){
      for(let y=0;y<28;y++)for(let x=0;x<28;x++){
        ctx.fillStyle=d.img[y*28+x]==="1"?"#38bdf8":"#0b1220";
        ctx.fillRect(x*5,y*5,5,5);
      }
    }

    if(d.ok&&(d.line||d.pred)){
      const s=d.line?d.text:d.pred;
      pred.textContent=s;
      pred.classList.toggle("small",!!d.line);
      const c=Math.max(0,Math.min(100,d.conf));
      bar.style.width=c+"%";
      conf.textContent="tin cậy "+c.toFixed(1)+"%";
      lat.textContent="infer "+d.infer_ms+"ms";
      if(!d.line&&d.pred!==lastChar){pushChip(d.pred);lastChar=d.pred;}
      lineText.textContent=s;
      lineText.classList.remove("empty");
      lineMeta.textContent=d.line
        ? (d.n+" ký tự · conf TB "+c.toFixed(1)+"% · infer "+d.infer_ms+"ms")
        : ("1 ký tự · conf "+c.toFixed(1)+"%");
    }else{
      pred.textContent="…";
      pred.classList.remove("small");
      bar.style.width="0%";
      conf.textContent="chờ nét mực…";
      lat.textContent="";
      lineText.textContent="chưa có chữ trong khung…";
      lineText.classList.add("empty");
      lineMeta.textContent="—";
    }
    // định kỳ đồng bộ trạng thái /config (ocr, frozen)
    if(++cfgTick>=10){cfgTick=0;loadConfig();}
  }catch(e){
    dot.classList.remove("on");
    stat.textContent="mất kết nối với chip";
  }
}
setInterval(poll,300);
poll();

// soi trạng thái /diag trong panel debug (mỗi 2s)
async function pollDiag(){
  if(dbg.classList.contains("hidden"))return;
  try{
    const r=await fetch("/diag",{cache:"no-store"});
    const d=await r.json();
    $("diag").textContent=JSON.stringify(d,null,1);
  }catch(e){$("diag").textContent="(/diag lỗi)";}
}
setInterval(pollDiag,2000);

// nút chỉnh hướng: GET /orient?toggle=... rồi hiện giá trị hiện tại
const ROTN=["không xoay","xoay 90° phải","xoay 180°","xoay 90° trái"];
async function toggleO(k){
  try{
    await fetch("/orient?toggle="+k);
    const d=await (await fetch("/orient")).json();
    $("orient").textContent=
      "lật ngang: "+(d.flip_h?"BẬT":"tắt")+"\n"+
      "lật dọc : "+(d.flip_v?"BẬT":"tắt")+"\n"+
      "xoay    : "+ROTN[d.rot]+"\n"+
      "camera  : "+(d.cam_hmirror?"180°":"bình thường");
  }catch(e){$("orient").textContent="(lỗi /orient)";}
}
toggleO("none"); // đổ giá trị hiện tại lúc mở debug

// điều chỉnh chế độ + ngưỡng qua /config
const modeBtns=[];
const inkSlider=$("inkSlider"),inkVal=$("inkVal");
const thinSlider=$("thinSlider"),thinVal=$("thinVal");
async function loadConfig(){
  try{
    const d=await (await fetch("/config",{cache:"no-store"})).json();
    inkSlider.value=d.thresh_ink;
    inkVal.textContent=d.thresh_ink;
    s_flip_in=d.hflip||0;
    thinSlider.value=d.thin_pct;
    thinVal.textContent=d.thin_pct;
    // trạng thái chế độ 1 chữ/1 dòng + đóng băng (chụp)
    ocrMode=d.ocr||0;
    frozen=!!d.frozen;
    $("ocrBtn").textContent=ocrMode===1?"↔ Chế độ: 1 dòng":"↔ Chế độ: 1 chữ";
    $("capBtn").classList.toggle("on",frozen);
    $("runBtn").classList.toggle("warn",frozen);
    updateRoi();
    // highlight nút mode + trạng thái lật đầu vào
    document.querySelectorAll('.dbgcard button.tbtn').forEach(b=>{
      if(b.id==='flipIn'){
        b.classList.toggle('new', d.hflip===1);
        b.textContent = d.hflip===1 ? '↔ lật đầu vào: BẬT' : '↔ lật đầu vào';
        return;
      }
      if(b.id==='flipView') return; // trạng thái local (lật ảnh xem) - giữ nguyên
      b.classList.remove('new');
      if((d.mode===0 && b.textContent.includes('viết tay')) ||
         (d.mode===1 && b.textContent.includes('từ Word'))) b.classList.add('new');
    });
  }catch(e){}
}
let s_flip_in=0;

// ===== Lật ảnh camera CHỈ khi xem (CSS, KHÔNG ảnh hưởng model) =====
// Mặc định BẬT: ảnh camera trên web bị lật ngang (viết "d" hiện "b") ->
// bấm nút này để sửa; trạng thái giữ qua localStorage.
let s_flip_view = localStorage.getItem("flipView") !== "0";
function applyFlipView(){
  view.style.transform = s_flip_view ? "scaleX(-1)" : "none";
  const b=$("flipView");
  b.classList.toggle("new", s_flip_view);
  b.textContent = s_flip_view ? "↔ lật ảnh xem: BẬT" : "↔ lật ảnh xem";
}
function toggleFlipView(){
  s_flip_view=!s_flip_view;
  localStorage.setItem("flipView", s_flip_view?"1":"0");
  applyFlipView();
}
applyFlipView();

// Đổi overlay khung nét đứt theo chế độ (LƯU í: khớp LINE_ROI_* trong config.h)
function updateRoi(){
  const roi=$("roi"),lab=$("roiLabel");
  if(ocrMode===1){
    // LINE_ROI: x=8 y=84 w=304 h=72 trên khung 320x240
    roi.style.left=(8/320*100)+"%";
    roi.style.top=(84/240*100)+"%";
    roi.style.width=(304/320*100)+"%";
    roi.style.height=(72/240*100)+"%";
    lab.textContent="dải dòng chữ 304×72 — viết 1 dòng vào đây";
  }else{
    roi.style.left="32.5%";
    roi.style.top="26.66%";
    roi.style.width="35%";
    roi.style.height="46.66%";
    lab.textContent="vùng ngắm 112×112 — đặt chữ vào đây";
  }
}

function toggleFlipIn(){
  fetch("/config?hflip="+(s_flip_in?0:1)).then(()=>loadConfig());
}
function setMode(m){
  fetch("/config?mode="+m).then(()=>loadConfig());
}
// nút dòng chữ: chụp / live / xóa / chuyển chế độ
$("capBtn").onclick=()=>fetch("/config?capture=1").then(()=>loadConfig());
$("runBtn").onclick=()=>fetch("/config?run=1").then(()=>loadConfig());
$("clrBtn").onclick=()=>fetch("/config?clear=1").then(()=>loadConfig());
$("ocrBtn").onclick=()=>fetch("/config?ocr="+(ocrMode===1?0:1)).then(()=>loadConfig());
inkSlider.oninput=()=>{
  inkVal.textContent=inkSlider.value;
  fetch("/config?ink="+inkSlider.value);
};
thinSlider.oninput=()=>{
  thinVal.textContent=thinSlider.value;
  fetch("/config?thin="+thinSlider.value);
};
loadConfig();
</script>
</body>
</html>)rawliteral";
