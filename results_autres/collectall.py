"""
collect_all.py : collecte automatique du corpus Safahat (Hindawi)
Themes : romans et politique
- trouve les URLs des categories sur la page /books/ (detection par mot-cle arabe)
- recupere les identifiants des livres page par page (/2/, /3/, ...)
- telecharge les EPUB et les convertit en .txt
- ecrit corpus/<theme>/<id>.txt et corpus/index.csv

Installation (une fois) :
  pip install playwright ebooklib beautifulsoup4 lxml
  python -m playwright install chromium

Lancement :
  python collect_all.py
Le script peut etre relance : les livres deja telecharges sont ignores.
"""
import csv
import glob
import os
import re
import time

from bs4 import BeautifulSoup
from ebooklib import epub, ITEM_DOCUMENT
from playwright.sync_api import sync_playwright

# ----------------------------------------------------------------- CONFIG
BASE = "https://www.safahat.org"
EPUB_URL = "https://downloads.hindawi.org/books/{id}.epub"

# Pour chaque theme :
#   url      : laisser "" pour detection automatique. Si elle echoue, colle ici
#              l'URL de la categorie, ex. "https://www.safahat.org/books/categories/xxxx/"
#   keywords : mots arabes cherches dans le nom de la categorie
#   slug     : URL devinee si la detection echoue (a verifier)
#   min_words: les livres plus courts sont ignores (un recueil de poemes est court)
THEMES = {
    "romans": {
        "url": "",
        "keywords": ["رواية", "روايات", "الرواية", "الروايات"],
        "slug": "novels",
        "min_words": 5000,
    },
    "politique": {
        "url": "",
        "keywords": ["سياسة", "السياسة", "سياس"],
        "slug": "politics",
        "min_words": 5000,
    },
}

N_BOOKS = 25          # livres gardes par theme (minimum exige : 25)
WANTED_IDS = 80       # identifiants a collecter (marge pour les echecs / livres courts)
MAX_PAGES = 10
PAUSE = 1.0           # secondes entre deux telechargements


# ----------------------------------------------------------------- OUTILS
def book_ids_on_page(page):
    """Identifiants /books/<id>/ presents dans les liens de la page."""
    hrefs = page.eval_on_selector_all(
        "li.bookCover a", "els => els.map(e => e.getAttribute('href') || '')")
    ids = []
    for h in hrefs:
        m = re.fullmatch(r"/books/(\d+)/?", h)
        if m and m.group(1) not in ids:
            ids.append(m.group(1))
    return ids


def wait_for_books(page, timeout_s=180):
    """Attend que la liste des livres s'affiche.
    Si le site montre une verification anti-robot ('Un instant...'), on attend
    qu'elle se resolve ; si une case a cocher apparait, clique dessus a la main
    dans la fenetre Chromium."""
    warned = False
    for _ in range(timeout_s):
        try:
            if page.locator("li.bookCover a").count() > 0:
                page.wait_for_timeout(1000)
                return True
            title = page.title().lower()
        except Exception:
            title = ""
        if any(t in title for t in ("instant", "moment", "attention", "checking")):
            if not warned:
                print("  >> verification anti-robot detectee : attends quelques"
                      " secondes, ou coche la case dans la fenetre si elle apparait")
                warned = True
        page.wait_for_timeout(1000)
    return False


def list_categories(page):
    """Liste (nom, url) des categories trouvees dans la page /books/."""
    page.goto(f"{BASE}/books/", wait_until="domcontentloaded")
    page.wait_for_timeout(2500)
    cats = []
    for a in page.locator("a").all():
        href = a.get_attribute("href") or ""
        text = a.inner_text().strip()
        if "/categories/" in href and text:
            full = href if href.startswith("http") else BASE + href
            if full not in [c[1] for c in cats]:
                cats.append((text, full))
    print("\nCategories trouvees :")
    for text, full in cats:
        print("  ", repr(text[:30]), full)
    return cats


def find_category_url(cats, cfg):
    """Choisit l'URL d'un theme : URL manuelle, sinon mot-cle, sinon slug devine."""
    if cfg["url"]:
        return cfg["url"]
    # d'abord correspondance exacte, puis partielle
    for kw in cfg["keywords"]:
        for text, full in cats:
            if text.strip() in (kw, "ال" + kw):
                return full
    for kw in cfg["keywords"]:
        for text, full in cats:
            if kw in text:
                return full
    guess = f"{BASE}/books/categories/{cfg['slug']}/"
    print(f"   !! categorie non detectee, essai avec l'URL devinee : {guess}")
    return guess


def collect_ids(ctx, theme, url):
    base = url.rstrip("/") + "/"
    ids = []
    for n in range(1, MAX_PAGES + 1):
        u = base if n == 1 else f"{base}{n}/"
        page = ctx.new_page()                 # page neuve a chaque adresse
        try:
            page.goto(u, wait_until="domcontentloaded")
            wait_for_books(page)
            new = [i for i in book_ids_on_page(page) if i not in ids]
            print(f"  [{theme}] page {n} -> {len(new)} nouveaux ids")
            if not new:
                debug = f"debug_{theme}_page{n}.html"
                with open(debug, "w", encoding="utf-8") as f:
                    f.write(page.content())
                print(f"  titre de la page : {page.title()!r}")
                print(f"  taille du HTML   : {len(page.content())}")
                print(f"  (aucun id : HTML sauvegarde dans {debug})")
                break
            ids += new
        except Exception as e:
            print(f"  [{theme}] page {n} erreur : {str(e)[:80]}")
            break
        finally:
            page.close()
        if len(ids) >= WANTED_IDS:
            break
    return ids


def epub_to_text(path):
    book = epub.read_epub(path)
    parts = []
    for item in book.get_items_of_type(ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        parts.append(soup.get_text(" "))
    return "\n".join(parts)


def fetch_epub(ctx, book_id):
    """Retourne (octets, methode) ou (None, raison). Un EPUB est un zip : 'PK'."""
    url = EPUB_URL.format(id=book_id)
    reason = ""
    # Methode 1 : requete directe avec Referer
    try:
        r = ctx.request.get(url, headers={"Referer": f"{BASE}/books/{book_id}/"},
                            timeout=90000)
        if r.status == 200 and r.body()[:2] == b"PK":
            return r.body(), "requete"
        reason = f"requete HTTP {r.status}"
    except Exception as e:
        reason = f"requete {type(e).__name__}"
    # Methode 2 : telechargement par navigation (comme un clic sur le bouton EPUB)
    page = ctx.new_page()
    try:
        with page.expect_download(timeout=60000) as dl:
            try:
                page.goto(url)
            except Exception:
                pass                       # "Download is starting" : normal
        with open(dl.value.path(), "rb") as f:
            data = f.read()
        if data[:2] == b"PK":
            return data, "navigation"
        reason += " / navigation : fichier non EPUB"
    except Exception as e:
        reason += f" / navigation {type(e).__name__}"
    finally:
        page.close()
    return None, reason


def download_theme(ctx, theme, ids, min_words):
    os.makedirs(f"raw_epub/{theme}", exist_ok=True)
    os.makedirs(f"corpus/{theme}", exist_ok=True)
    done = len(glob.glob(f"corpus/{theme}/*.txt"))
    fails = 0
    for book_id in ids:
        if done >= N_BOOKS:
            break
        out = f"corpus/{theme}/{book_id}.txt"
        if os.path.exists(out):
            continue
        if glob.glob(f"corpus/*/{book_id}.txt"):
            print(f"  doublon {book_id} : deja present dans un autre theme, ignore")
            continue
        data, how = fetch_epub(ctx, book_id)
        if data is None:
            fails += 1
            print(f"  echec {book_id} : {how}")
            if fails >= 3:
                print("  !! 3 echecs de suite : arret pour ce theme."
                      " Envoie-moi ces messages.")
                break
            continue
        fails = 0
        path = f"raw_epub/{theme}/{book_id}.epub"
        with open(path, "wb") as f:
            f.write(data)
        try:
            text = epub_to_text(path)
        except Exception as e:
            print(f"  epub illisible {book_id} : {str(e)[:60]}")
            continue
        n_words = len(text.split())
        if n_words < min_words:
            print(f"  trop court {book_id} ({n_words} mots)")
            continue
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        done += 1
        print(f"  [{theme}] {done}/{N_BOOKS}  {book_id}  {n_words} mots")
        time.sleep(PAUSE)


def write_index():
    rows = []
    for theme in sorted(os.listdir("corpus")):
        if not os.path.isdir(f"corpus/{theme}"):
            continue
        for f in sorted(glob.glob(f"corpus/{theme}/*.txt")):
            book_id = os.path.splitext(os.path.basename(f))[0]
            n = len(open(f, encoding="utf-8").read().split())
            rows.append([theme, book_id, n, f"{BASE}/books/{book_id}/"])
    for name in ("corpus/index.csv", "corpus/index_new.csv"):
        try:
            with open(name, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["theme", "book_id", "words", "url"])
                w.writerows(rows)
            print("Index ecrit dans", name)
            break
        except PermissionError:
            print(f"!! {name} est ouvert dans un autre programme (Excel ?). Ferme-le.")
    return rows


# ----------------------------------------------------------------- MAIN
def main():
    os.makedirs("corpus", exist_ok=True)
    with sync_playwright() as p:
        # Vrai Chrome + profil memorise (les cookies de verification sont gardes)
        try:
            ctx = p.chromium.launch_persistent_context(
                "browser_profile", channel="chrome", headless=False,
                args=["--disable-blink-features=AutomationControlled"])
            print("Navigateur : Google Chrome")
        except Exception:
            ctx = p.chromium.launch_persistent_context(
                "browser_profile", headless=False,
                args=["--disable-blink-features=AutomationControlled"])
            print("Navigateur : Chromium (Chrome introuvable)")
        page = ctx.new_page()

        cats = list_categories(page)

        for theme, cfg in THEMES.items():
            url = find_category_url(cats, cfg)
            print(f"\n=== {theme} : {url}")
            ids = collect_ids(ctx, theme, url)
            print(f"  {len(ids)} identifiants collectes")
            download_theme(ctx, theme, ids, cfg["min_words"])
        ctx.close()

    rows = write_index()
    print("\n=== BILAN ===")
    for theme in sorted({r[0] for r in rows}):
        sel = [r for r in rows if r[0] == theme]
        print(f"{theme} : {len(sel)} livres, {sum(r[2] for r in sel)} mots")
        if len(sel) < N_BOOKS:
            print(f"   !! il manque {N_BOOKS - len(sel)} livres : relance le script"
                  " ou augmente MAX_PAGES / WANTED_IDS")


if __name__ == "__main__":
    main()