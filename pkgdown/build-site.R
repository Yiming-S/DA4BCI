# Run from the repository root. The verification file is copied from pkgdown/assets.
pkgdown::build_site(preview = FALSE)

# pkgdown includes every HTML file, including the error and verification pages.
# Keep its public page list, using directory URLs for the three index pages.
sitemap <- "docs/sitemap.xml"
doc <- xml2::read_xml(sitemap)
loc <- xml2::xml_find_all(doc, "//*[local-name()='loc']")
urls <- xml2::xml_text(loc)
urls <- urls[!grepl("/(404|google[[:xdigit:]]+)\\.html$", urls)]
urls <- sub("/index\\.html$", "/", urls)
home <- paste0(sub("/$", "", pkgdown::as_pkgdown(".")$meta$url), "/")
stopifnot(home %in% urls, all(startsWith(urls, home)))
urls <- c(home, setdiff(urls, home))
writeLines(c(
  "<urlset xmlns = 'http://www.sitemaps.org/schemas/sitemap/0.9'>",
  sprintf("<url><loc>%s</loc></url>", htmltools::htmlEscape(urls)),
  "</urlset>"
), sitemap)

# The navbar links to index.html. Mark the directory as the preferred homepage.
index <- "docs/index.html"
page <- xml2::read_html(index, options = c("RECOVER", "NOERROR", "NOWARNING"))
head_node <- xml2::xml_find_first(page, "//head")
xml2::xml_remove(xml2::xml_find_all(head_node, "./link[@rel='canonical']"))
xml2::xml_add_child(head_node, "link", rel = "canonical", href = home)
xml2::write_html(page, index, options = character())

# pkgdown uses the guide's heading as its title. Reuse the lead as its summary.
guide <- "docs/ALGORITHM_SELECTION_GUIDE.html"
page <- xml2::read_html(guide, options = c("RECOVER", "NOERROR", "NOWARNING"))
description <- xml2::xml_text(xml2::xml_find_first(page, "(//main//p)[1]"), trim = TRUE)
stopifnot(!is.na(description), nzchar(description))
head_node <- xml2::xml_find_first(page, "//head")
xml2::xml_remove(xml2::xml_find_all(head_node, "./meta[@name='description' or @property='og:description']"))
xml2::xml_add_child(head_node, "meta", name = "description", content = description)
xml2::xml_add_child(head_node, "meta", property = "og:description", content = description)
xml2::write_html(page, guide, options = character())
