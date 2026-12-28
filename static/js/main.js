document.getElementById("btn").onclick = async () => {
  const no = document.getElementById("no").value;
  const r = await fetch("/api/stock?no=" + no);
  const d = await r.json();
  const cls = v => v > 0.5 ? "card good" : "card";
document.getElementById("result").innerHTML =
    `<h2>${d.name} ${d.stock_no}</h2>

 <div class="cards">
   <div class="card">短期<span>${d.short_score}</span></div>
   <div class="${cls(d.mid_score)}"}>中期<span>${d.mid_score}</span></div>
   <div class="card">達標<span>${d.target_score}</span></div>
    </div>
    <p>${d.explain}</p>`;
};
document.getElementById("no").addEventListener("keydown", e => {
  if (e.key === "Enter") document.getElementById("btn").click();
});