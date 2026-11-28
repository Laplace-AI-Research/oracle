#show: laplace-card.with(
$if(title)$  title: [$title$],$endif$
$if(subtitle)$  subtitle: [$subtitle$],$endif$
$if(version)$  version: "$version$",$endif$
$if(status)$  status: "$status$",$endif$
$if(site)$  site: "$site$",$endif$
$if(coverline1)$  coverline1: [$coverline1$],$endif$
$if(coverline2)$  coverline2: [$coverline2$],$endif$
$if(institution)$  institution: "$institution$",$endif$
$if(pubdate)$  pubdate: "$pubdate$",$endif$
$if(keywords)$  keywords: ($for(keywords)$"$keywords$",$endfor$),$endif$
$if(description)$  description: "$description$",$endif$
)
