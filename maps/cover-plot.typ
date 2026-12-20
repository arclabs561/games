#let views = json("results/views.json")
#let palette = views.palette
#let ink = rgb("#101014")
#let gray = rgb("#303237")

#let plot(name, marks:(), width:259pt, labels:(), coords:none)={
  let points=if coords==none {views.maps.at(name).xy} else {coords}
  let xs=points.map(p=>p.first())
  let ys=points.map(p=>p.last())
  let x0=calc.min(..xs)
  let y1=calc.max(..ys)
  let radius=calc.min(3.1pt,width/95)
  let margin=if labels.len()>0 {17pt} else {8pt}
  let scale=(width - margin*2)/(calc.max(..xs)-x0)
  let pos(i)=((xs.at(i)-x0)*scale+margin,(y1 - ys.at(i))*scale+margin)
  align(center,block(width:width,height:(y1 - calc.min(..ys))*scale+2*margin, {
    for i in range(points.len()) {
      let (x,y)=pos(i)
      place(top+left,dx:x - radius,dy:y - radius,circle(radius:radius,fill:rgb(palette.at(i)),stroke:0.4pt+rgb("#646464")))
    }
    for key in marks {
      let i=views.names.position(s=>s==key)
      let (x,y)=pos(i)
      place(top+left,dx:x - 5pt,dy:y - 5pt,circle(radius:5pt,stroke:.9pt+ink))
      place(top+left,dx:x - 3pt,dy:y - 3pt,circle(radius:3pt,fill:rgb(palette.at(i)),stroke:.3pt+gray))
    }
    for (key,letter,dx,dy) in labels {
      let (x,y)=pos(views.names.position(s=>s==key))
      for stroke in (2pt+white,.65pt+ink) {
        place(top+left,dx:x,dy:y,line(end:(dx,dy),stroke:stroke))
      }
      place(top+left,dx:x+dx - 6pt,dy:y+dy - 6pt,
        circle(radius:6pt,fill:white,stroke:.6pt+ink,inset:0pt,
        align(center+horizon,text(size:8.5pt,weight:"bold",letter))))
    }
  }))
}
