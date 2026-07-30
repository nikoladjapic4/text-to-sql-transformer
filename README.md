# Text-to-SQL Transformer (WikiSQL)

Prevođenje prirodnog jezika (engleski) u SQL upite, korišćenjem Transformer
enkoder-dekoder arhitekture implementirane u PyTorch-u.

Primer:
- Ulaz:  *"what is terrence ross nationality"*
- Izlaz: `select nationality from table where player = terrence ross`

## Rezultati (test skup, 15.878 primera)

| Metrika | Vrednost |
|---------|----------|
| BLEU | 65.97 |
| SQL Syntax Validity | 100.00% |
| Execution Accuracy | 19.79% |

## Struktura projekta

```
├── config.py         # konfiguracija (hiperparametri, putanje)
├── dataset.py        # ucitavanje WikiSQL, tokenizacija, schema injection
├── model.py          # Transformer enkoder-dekoder arhitektura
├── train.py          # trening petlja + evaluacija
├── evaluate.py       # BLEU, Syntax Validity, Execution Accuracy
├── infer.py          # inference (demonstracija)
├── plot_metrics.py   # crtanje grafika
├── Dokumentacija/    # izvestaj
├── Podaci/           # sample dataset (~10 primera)
└── Rezultati/        # grafici, metrike, predikcije
```

## Pokretanje

### Instalacija zavisnosti
```
pip install torch tokenizers datasets torchmetrics sqlparse
```

### Trening
```
python train.py
```
Rezultati (checkpointi, tokenizeri, metrike) se cuvaju u `output/`.

### Inference (demonstracija)
```
python infer.py "what is terrence ross nationality" --columns player no nationality position "years in toronto" "school/club team"
```

## Metod

- **Arhitektura:** Transformer enkoder-dekoder (6+6 blokova, 8 attention glava,
  dimenzija modela 128).
- **Tokenizacija:** dva odvojena WordLevel tokenizera (engleski i SQL).
- **Schema injection:** imena kolona se dodaju u ulaz preko [SEP] tokena.
- **Trening:** Adam, CrossEntropyLoss, teacher forcing, gradient clipping,
  30 epoha.
- **Dataset:** WikiSQL (train 56.355 / val 8.421 / test 15.878).

## Napomena

Istrenirani model (`best.pt`, ~148 MB) se ne cuva u repozitorijumu zbog
ogranicenja velicine na GitHub-u. Dobija se pokretanjem `train.py`.

## Reference

- Vaswani et al., *Attention is All You Need*, 2017.
- WikiSQL dataset: https://huggingface.co/datasets/Salesforce/wikisql
