// Colors and memberships come from the same physical books in both figures.
#let groups = json("results/sections.json")
#let cuts = json("results/dividers.json")
#let view = json("results/views.json")
#let by-name = view.names.zip(view.palette).to-dict()
#let map = groups.grid
#let letters = ("A","B","C","D","E","F")
#let tags = (21,12,8,38,73,65)
#let joined = json("results/neighbors.json").groups

#let regions(size: 20pt) = {
  let side = map.side
  let span = side * size
  block(width: span, height: span, {
    for (i, c) in map.palette.enumerate() {
      let x = calc.rem(i, side) * size
      let y = calc.floor(i / side) * size
      let n = map.occupancy.at(i)
      let label = if n > 0 {
        text(size: 9.5pt, fill: if map.dark.at(i) {white} else {black}, str(n))
      } else if tags.contains(i) {
        let group = tags.position(t=>t==i)
        assert.eq(map.labels.at(i),group)
        circle(radius:7.5pt,stroke:.55pt+black,fill:white,inset:0pt,
          align(center+horizon,text(size:9.5pt,weight:"bold",fill:black,letters.at(group))))
      }
      place(top + left, dx: x, dy: y,
        rect(width:size,height:size,fill:rgb(c),stroke:none,inset:0pt,align(center+horizon,label)))
    }
    for pen in (3.4pt + white, 1.4pt + black) {
      for (i, region) in map.labels.enumerate() {
        let col = calc.rem(i,side)
        let row = calc.floor(i / side)
        if col>0 and map.labels.at(i - 1)!=region {
          place(top+left,dx:col*size,dy:row*size,line(end:(0pt,size),stroke:pen))
        }
        if row>0 and map.labels.at(i - side)!=region {
          place(top+left,dx:col*size,dy:row*size,line(end:(size,0pt),stroke:pen))
        }
      }
    }
  })
}

#let case(rows, slots:39, size:5.6pt, height:18pt, marked:false) = {
  let cap = cuts.capacity
  let line-height = height + 3pt
  let w = slots * size
  block(width:w + 27pt,height:rows.len()*line-height,{
    for (j,books) in rows.enumerate() {
      let y = j*line-height
      place(top+left,dy:y,rect(width:size*cap,height:height,fill:rgb("#f4f3f1"),stroke:none))
      for (i,book) in books.enumerate() {
        place(top+left,dx:i*size,dy:y,rect(width:size,height:height,fill:rgb(by-name.at(book)),stroke:.3pt+rgb("#999999")))
      }
      if marked {
        let count=0
        for k in cuts.reordered.group_indices.at(j) {
          let members=joined.at(k).members
          assert.eq(books.slice(count,count+members.len()),members)
          if count>0 {
            for stroke in (2.1pt+white,.8pt+black) {
              place(top+left,dx:size*count,dy:y,line(end:(0pt,height),stroke:stroke))
            }
          }
          count+=members.len()
        }
        assert.eq(count,books.len())
      }
      let tag = if rows==groups.som.members {letters.at(j)+" "} else {""}
      place(top+left,dx:w + 4pt,dy:y,block(height:height,align(horizon,text(size:9.5pt,tag+str(books.len())))))
    }
    for stroke in (2.6pt+white,1pt+black) {
      place(top+left,dx:size*cap,line(end:(0pt,rows.len()*line-height - 2pt),stroke:stroke))
    }
  })
}
