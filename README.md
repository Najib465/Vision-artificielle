# Text Detection and Recognition in Images

Pipeline léger de détection et reconnaissance de texte (OpenCV EAST/MSER + Tesseract LSTM, CPU).

## Structure
- `projet_ocr.py` : pipeline principal (détection, reconnaissance, évaluation ICDAR 2015)
- `diagnostic_crops.py` : outil de diagnostic des recadrages envoyés à Tesseract
- `grille_etape2.py` : grille de réglages OCR (hauteur, psm, langue, whitelist)
- `main.tex` : rapport LaTeX (à compiler sur Overleaf)

## Données à télécharger séparément
- ICDAR 2015 Task 4.1 (images + GT) : voir `--preparer` dans `projet_ocr.py`
- Modèle EAST : `frozen_east_text_detection.pb` (~97 Mo, téléchargé automatiquement)
- `tessdata` : eng, osd, fra (dépôt `tesseract-ocr/tessdata`)

## Résultats (100 images ICDAR 2015)
| Configuration | CER | F bout-en-bout |
|---|---|---|
| EAST + Tesseract (gris, h=100) | 53,1 % | 21,6 % |
| MSER + Tesseract (gris) | 43,2 %* | 1,8 % |

\* CER calculé sur les ~20 zones localisées par MSER (rappel 3,8 %) : non comparable.
