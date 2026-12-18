# Word2Vec – Classification thématique de livres arabes
```
pip install -r requirements.txt
python src/collect_books.py --mode folder     # ou --mode scrape (voir l'en-tête du script)
python src/preprocessing.py --chunk-size 300
python src/evaluation.py
```
Résultats dans `results/`.
