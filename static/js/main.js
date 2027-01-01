document.getElementById("btn").onclick = async () => {
  const no = document.getElementById("no").value;
  const r = await fetch("/api/stock?no=" + no);
  const d = await r.json();
  if(d.error){
  document.getElementById("result").innerHTML=`<p>${d.error}，請確認股號或股名</p>`;
  return;
}
  const cls = v => v > 0.5 ? "card good" : "card";
  const card=(label,sub,pct)=>`<div class="card">${label}<span>${pct??"-"}%</span><div class="bar"><i style="width:${pct??0}%"></i></div></div>`;
document.getElementById("result").innerHTML =
    `<h2>${d.name} ${d.stock_no} <span class="badge">${d.market}</span></h2>


<div class="cards"><div class="cards">${card("選股門檻","40日贏全市場",d.new_win_score_pct)}
${card("短線進攻","20日漲10%傾向",d.new_20d_score_pct)}
${card("波段進攻","40日漲20%傾向",d.new_40d_score_pct)}
${card("長線佈局","60日漲20%傾向",d.new_60d_score_pct)}</div>
    </div>
    <canvas id="kline" style="width:100%"></canvas>
    <p>${d.explain}</p>`;
    drawKline(d.stock_no);
};
document.getElementById("no").addEventListener("keydown", e => {
  if (e.key === "Enter") document.getElementById("btn").click();
});

fetch("/api/top").then(r=>r.json()).then(d=>{
  const names={strong:"選股門檻",new_20d_score:"短線進攻",new_40d_score:"波段進攻",new_60d_score:"長線佈局"};
  document.getElementById("top").innerHTML=Object.entries(d).map(([k,rows])=>
    `<section><h3>${names[k]}</h3><table>${rows.map(r=>`<tr><td>${r.stock_no} ${r.name??""}<span class="badge">${r.market}</span></td></tr>`).join("")}</table></section>`
).join("")
});

fetch("/api/market").then(r=>r.json()).then(m=>{
  const card=(t,v)=>`<div class="card">${t}<span>${v}</span></div>`;
  document.getElementById("market").innerHTML=
    `<h3>每日盤勢 ${m.date} 收盤</h3><div class="cards">`+
    card("加權指數",m.index_close.toLocaleString())+
    card("漲跌",`${m.index_change>0?"+":""}${m.index_change}`)+
    card("成交金額(億)",m.turnover_100m_twd.toLocaleString())+
    card("成交量(億股)",m.volume_100m_shares)+`</div>`;
});

function drawKline(no){
  fetch(`/api/kline?no=${no}`).then(r=>r.json()).then(rows=>{
    const c=document.getElementById("kline"); if(!c||!rows.length) return;
    const dpr=window.devicePixelRatio||1, W=c.clientWidth, H=340;
    c.width=W*dpr; c.height=H*dpr; c.style.height=H+"px";
    const x=c.getContext("2d"); x.scale(dpr,dpr);
    const L=8,R=W-58,T=26,B=H-86, hi=Math.max(...rows.map(r=>r.high)),
          lo=Math.min(...rows.map(r=>r.low)), pad=(hi-lo)*0.06;
    const Y=v=>T+(hi+pad-v)/(hi-lo+2*pad)*(B-T);
    const pw=(R-L)/rows.length, bw=Math.max(2,Math.min(9,pw*0.62));
    x.font="11px sans-serif";
    for(let i=0;i<=4;i++){
      const v=lo+(hi-lo)*i/4, y=Y(v);
      x.strokeStyle="#e7eaf2"; x.setLineDash([4,4]);
      x.beginPath(); x.moveTo(L,y); x.lineTo(R,y); x.stroke(); x.setLineDash([]);
      x.fillStyle="#888"; x.fillText(v.toFixed(v<100?1:0),R+6,y+4);
    }
    const ma=n=>rows.map((r,i)=>i<n-1?null:
      rows.slice(i-n+1,i+1).reduce((s,a)=>s+a.close,0)/n);
    const line=(vals,color)=>{x.strokeStyle=color;x.lineWidth=1.4;x.beginPath();
      vals.forEach((v,i)=>{if(v==null)return;
        const cx=L+i*pw+pw/2; i===0||vals[i-1]==null?x.moveTo(cx,Y(v)):x.lineTo(cx,Y(v));});
      x.stroke(); x.lineWidth=1;};
    const vmax=Math.max(...rows.map(r=>r.volume));
    rows.forEach((r,i)=>{
      const cx=L+i*pw+pw/2, up=r.close>=r.open;
      x.strokeStyle=x.fillStyle=up?"#d05739":"#1a9e6b";
      x.beginPath(); x.moveTo(cx,Y(r.high)); x.lineTo(cx,Y(r.low)); x.stroke();
      const t=Y(Math.max(r.open,r.close)), b=Y(Math.min(r.open,r.close));
      x.fillRect(cx-bw/2,t,bw,Math.max(1.2,b-t));
      x.globalAlpha=0.45;
      const vh=(r.volume/vmax)*52;
      x.fillRect(cx-bw/2,H-24-vh,bw,vh); x.globalAlpha=1;
    });
    line(ma(5),"#e8930c"); line(ma(20),"#2154ca");
    x.fillStyle="#e8930c"; x.fillText("MA5",L,14);
    x.fillStyle="#2154ca"; x.fillText("MA20",L+36,14);
    x.fillStyle="#888";
    x.fillText(rows[0].date,L,H-6);
    const last=rows.at(-1).date;
    x.fillText(last,R-x.measureText(last).width,H-6);
  });
}
