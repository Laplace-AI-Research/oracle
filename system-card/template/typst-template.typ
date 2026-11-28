// Laplace Research System Card template. Reusable: set title, subtitle, version, status and site in the .qmd front matter.
#let navy = rgb("#02338A")
#let ink = rgb("#23262D")
#let muted = rgb("#5F646D")
#let quiet = rgb("#F5F5F3")
#let rule = rgb("#D6D7D3")
#let serif = "Newsreader 16pt"
#let sans = "Inter"
#let mono = "Geist Mono"

#let callout(body, title: none) = block(width: 100%, fill: quiet, inset: (x: 13pt, y: 11pt), radius: 2pt, breakable: false, {
  if title != none { text(font: sans, size: 8pt, weight: 600, fill: navy, upper(title)); v(4pt) }
  set text(size: 9.8pt)
  set par(justify: false)
  body
})
#let keyfacts(..pairs) = grid(columns: (auto, 1fr), column-gutter: 14pt, row-gutter: 7pt,
  ..pairs.pos().map(p => (text(font: sans, size: 7.8pt, weight: 600, fill: muted, upper(p.at(0))), text(size: 9.8pt, p.at(1)))).flatten())

#let laplace-card(title: none, subtitle: none, version: "1.0", status: none, site: "laplaceresearch.org", siteurl: none, coverline1: none, coverline2: none,
  institution: "Laplace Research", pubdate: none, keywords: (), description: none, doc) = {
  set document(title: title, author: institution, keywords: keywords, date: none)
  set text(font: sans, size: 10.5pt, fill: ink, lang: "en", region: "us", hyphenate: true, number-type: "lining")
  set par(justify: true, leading: 0.5em, spacing: 0.9em)
  show raw: set text(font: mono, size: 8.8pt)
  let siteurl = "https://" + site + "/"
  let sitelink = box(link(siteurl, site))
  show link: set text(fill: navy)
  show math.equation: set text(font: ("New Computer Modern Math",))

  // Headings
  set heading(numbering: "1.1")
  show heading: set block(sticky: true)
  show heading: set text(font: serif, fill: ink, weight: 500)
  show heading.where(level: 1): it => {
    block(above: 26pt, below: 14pt, sticky: true, {
      if it.numbering != none { text(font: sans, size: 9pt, weight: 600, fill: navy, counter(heading).display(it.numbering)); v(1pt) }
      text(size: 25pt, it.body)
    })
  }
  show heading.where(level: 2): set text(size: 14.5pt)
  show heading.where(level: 2): set block(above: 1.6em, below: 0.7em)
  show heading.where(level: 3): set text(font: sans, size: 10.5pt, weight: 600, fill: navy)
  show heading.where(level: 3): set block(above: 1.3em, below: 0.6em)

  // Tables and figures
  set table(stroke: (x, y) => (top: if y == 0 { 0.7pt + ink } else if y == 1 { 0.5pt + ink } else { 0.4pt + rule },
    bottom: 0.7pt + ink), inset: (x: 5pt, y: 4pt), fill: (x, y) => if y == 0 { quiet })
  show table: set text(font: sans, size: 9pt, number-type: "lining", number-width: "tabular")
  show table.cell.where(y: 0): set text(weight: 600)
  show figure: set block(breakable: false)
  show table: set align(left)
  show table: it => { show raw: set text(size: 7.4pt); it }
  show table: set par(justify: false)
  show table: set text(hyphenate: false)
  set bibliography(title: [References])
  show figure.where(kind: image): set figure(placement: auto)
  show figure.caption: it => block(width: 100%, align(left, text(font: sans, size: 9pt, fill: muted,
    [#text(weight: 600, fill: navy)[#it.supplement #context it.counter.display(it.numbering).]#h(4pt)#it.body])))
  set figure(gap: 8pt)
  show figure.where(kind: table): set figure.caption(position: top)

  // Cover
  page(margin: (x: 0.8in, top: 0.8in, bottom: 0.8in), header: none, footer: none, {
    image("assets/brand/laplace-lockup-color.svg", height: 0.3in, alt: "Laplace Research")
    v(1fr)
    text(font: sans, size: 9pt, weight: 600, fill: navy, upper("System Card"))
    v(14pt)
    set par(justify: false, leading: 0.16em)
    text(font: serif, size: 54pt, weight: 500, if coverline1 != none [#coverline1 \ #coverline2] else { title })
    v(22pt)
    if subtitle != none { par(leading: 0.4em, text(font: serif, size: 17pt, fill: muted, style: "italic", subtitle)) }
    v(1.3fr)
    line(length: 100%, stroke: 0.6pt + navy)
    v(9pt)
    set text(font: sans, size: 9pt, fill: ink)
    grid(columns: (1fr, auto), [#institution #h(8pt) #text(fill: muted)[Version #version#if status != none [ · #status]]], text(fill: navy, sitelink))
  })

  set page(paper: "us-letter", margin: (x: 0.8in, top: 0.8in, bottom: 0.75in),
    header: context {
      let pg = here().page()
      if pg > 1 {
        let on = query(heading.where(level: 1)).filter(h => h.location().page() == pg and h.location().position().y < 1.7in)
        let hs = query(heading.where(level: 1).before(here()))
        let cur = if on.len() > 0 { on.first().body } else if hs.len() > 0 { hs.last().body } else { [] }
        set text(font: sans, size: 8pt, fill: muted)
        grid(columns: (1fr, auto), [Laplace Oracle System Card#if status != none [ #h(6pt) #text(fill: navy)[#status]]], cur)
        v(-4pt); line(length: 100%, stroke: 0.4pt + rule)
      }
    },
    footer: context {
      set text(font: sans, size: 8pt, fill: muted)
      grid(columns: (1fr, auto), [Laplace Oracle System Card · Version #version · #sitelink], counter(page).display("1"))
    })
  doc
}
