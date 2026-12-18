"""Collecte des livres (Fondation Hindawi / safahat.org) -> data/raw/books.csv

Deux modes :
  1) folder : construit le CSV depuis des .txt rangés par thème
              data/raw/txt/<theme>/<livre>.txt   (mode le plus fiable)
  2) scrape : télécharge les livres d'un thème depuis safahat.org.
              Un livre = plusieurs pages (ex. /books/18683951/3.21/) : le script
              récupère la page du livre, suit chaque lien de chapitre, concatène le texte.
              !! Non testé sur le site réel : si rien n'est trouvé, ajustez
              LINK_PATTERN (liens vers les livres) et book_text() (extraction du texte).

Exemples :
  python src/collect_books.py --mode folder
  python src/collect_books.py --mode scrape --theme geographie_voyages \
         --listing-url "<URL de la page de liste du thème>" --max-books 30

Test sur un seul livre :
  python -c "import sys; sys.path.insert(0,'src'); import collect_books as c; \
  t,x=c.book_text('https://www.safahat.org/books/18683951/',1); print(t, len(x.split()))"
"""
import argparse, re, time
from pathlib import Path
import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

RAW = Path("data/raw")
CSV = RAW / "books.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (projet universitaire NLP USTHB)"}
LINK_PATTERN = re.compile(r"/books/\d+/?$")   # liens vers les livres : À ADAPTER si besoin


# ---------- Mode 1 : dossiers .txt ----------
def from_folder():
    rows = []
    txt_dir = RAW / "txt"
    if not txt_dir.exists():
        return rows
    for theme_dir in sorted(txt_dir.iterdir()):
        if not theme_dir.is_dir():
            continue
        for f in sorted(theme_dir.glob("*.txt")):
            rows.append(dict(title=f.stem, theme=theme_dir.name,
                             text=f.read_text(encoding="utf-8", errors="ignore")))
    return rows


# ---------- Mode 2 : scraping safahat.org ----------
def get(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    r.encoding = "utf-8"
    return BeautifulSoup(r.text, "html.parser")


def absolute(href, base):
    return href if href.startswith("http") else base + href


def section_links(book_url, soup):
    """Liens des chapitres d'un livre : /books/<id>/<x.y>/"""
    bid = re.search(r"/books/(\d+)", book_url).group(1)
    base = "/".join(book_url.split("/")[:3])
    pat = re.compile(rf"/books/{bid}/[\d.]+/?$")
    out = []
    for a in soup.find_all("a", href=True):
        if pat.search(a["href"]):
            u = absolute(a["href"], base)
            if u not in out:
                out.append(u)
    return out


def page_text(soup):
    """À ADAPTER : zone du texte dans une page de chapitre."""
    main = soup.find("main") or soup.find("article") or soup
    return "\n".join(p.get_text(" ", strip=True) for p in main.find_all("p"))


def book_text(book_url, delay=1.0):
    soup = get(book_url)
    title = soup.title.get_text(strip=True) if soup.title else book_url
    parts = [page_text(soup)]
    for u in section_links(book_url, soup):
        parts.append(page_text(get(u)))
        time.sleep(delay)
    return title, "\n".join(parts)


def scrape(theme, listing_url, max_books, delay=1.0):
    soup = get(listing_url)
    base = "/".join(listing_url.split("/")[:3])
    links = []
    for a in soup.find_all("a", href=True):
        if LINK_PATTERN.search(a["href"]):
            u = absolute(a["href"], base)
            if u not in links:
                links.append(u)
    print(f"{len(links)} livres trouvés sur la page de liste")
    rows = []
    for u in tqdm(links[:max_books], desc=theme):
        try:
            title, text = book_text(u, delay)
            if len(text.split()) > 500:
                rows.append(dict(title=title, theme=theme, text=text))
            else:
                print("Livre trop court ou vide, ignoré :", u)
        except Exception as e:
            print("Échec", u, e)
    return rows


# ---------- Programme principal ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["folder", "scrape"], default="folder")
    ap.add_argument("--theme")
    ap.add_argument("--listing-url")
    ap.add_argument("--max-books", type=int, default=30)
    a = ap.parse_args()

    if a.mode == "scrape" and not (a.theme and a.listing_url):
        raise SystemExit("Mode scrape : --theme et --listing-url sont obligatoires")

    rows = from_folder() if a.mode == "folder" else scrape(a.theme, a.listing_url, a.max_books)
    new = pd.DataFrame(rows)
    if new.empty:
        raise SystemExit("Aucun livre collecté : vérifiez data/raw/txt/<theme>/*.txt "
                         "ou les sélecteurs du mode scrape.")

    if a.mode == "scrape" and CSV.exists():          # ajoute au CSV existant
        old = pd.read_csv(CSV)
        if "theme" in old.columns:
            new = pd.concat([old.drop(columns=["book_id"]), new], ignore_index=True)
    new = new.drop_duplicates(subset=["title", "theme"]).reset_index(drop=True)
    new.insert(0, "book_id", range(len(new)))
    new.to_csv(CSV, index=False, encoding="utf-8-sig")
    print(new.groupby("theme").size())