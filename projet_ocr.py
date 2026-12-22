#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Projet Vision Artificielle - Sujet 2 : Text Detection and Recognition in Images

Pipeline (conforme au cahier des charges) :
  1. Prétraitement          : niveaux de gris, filtre gaussien, binarisation adaptative
  2. Extraction de features : localisation des zones de texte par EAST (réseau léger,
                              OpenCV dnn) ou MSER (méthode classique) + boîtes de texte
  3. Apprentissage          : modèle OCR pré-entraîné léger = Tesseract (CPU)
  4. Reconnaissance         : lecture des caractères alphanumériques dans chaque zone
  +  Évaluation sur ICDAR 2015 : IoU, précision, rappel, F-mesure, CER, WER

Utilisation :
  python projet_ocr.py french.jpg                          # une image (EAST par défaut)
  python projet_ocr.py french.jpg --methode mser           # détection classique MSER
  python projet_ocr.py --preparer ch4_test_images.zip Challenge4_Test_Task1_GT.zip
  python projet_ocr.py --dossier icdar/images --gt icdar/gt --max-images 30 --comparer
"""

import argparse
import csv
import glob
import os
import re
import shutil
import time
import unicodedata
import urllib.request
import zipfile

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

# --------------------------------------------------------------------------
# Configuration Tesseract
# --------------------------------------------------------------------------
CHEMIN_WINDOWS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(CHEMIN_WINDOWS):
    pytesseract.pytesseract.tesseract_cmd = CHEMIN_WINDOWS

# Dossier "tessdata" local (à côté du script) : évite d'avoir besoin des droits admin
_TD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tessdata")
if "TESSDATA_PREFIX" not in os.environ and os.path.exists(os.path.join(_TD, "fra.traineddata")):
    os.environ["TESSDATA_PREFIX"] = _TD

# ---- Parametres OCR reglables (utilises par la grille etape 2) ----
OCR_HAUTEUR_MIN = 100       # hauteur cible dans normaliser_zone (px) - retenu etape 2
OCR_PSM         = (7, 6)    # liste ordonnee de psm a essayer
OCR_WHITELIST   = None      # None ou chaine de caracteres autorises

EAST_URL = ("https://raw.githubusercontent.com/oyyd/frozen_east_text_detection.pb/"
            "master/frozen_east_text_detection.pb")


def choisir_langue():
    """Utilise français + anglais si le français est installé, sinon anglais seul."""
    try:
        dispo = pytesseract.get_languages(config="")
    except Exception:
        return "eng"
    if "fra" in dispo and "eng" in dispo:
        return "fra+eng"
    if "fra" in dispo:
        return "fra"
    print("[!] Données françaises de Tesseract absentes : lecture en anglais seul.")
    return "eng"


# ==========================================================================
# 1. PRÉTRAITEMENT
# ==========================================================================
def pretraiter(img, taille_flou=5, bloc=31, c=10):
    """Gris -> filtre gaussien (réduction du bruit) -> binarisation adaptative.

    Renvoie (gris, flou, binaire). La binarisation est appliquée à l'image entière.
    """
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    flou = cv2.GaussianBlur(gris, (taille_flou, taille_flou), 0)
    binaire = cv2.adaptiveThreshold(flou, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, bloc, c)
    return gris, flou, binaire


# ==========================================================================
# 2. EXTRACTION DE CARACTÉRISTIQUES : LOCALISATION DES ZONES DE TEXTE
# ==========================================================================
def detecter_mser(gris):
    """Localisation par MSER (Maximally Stable Extremal Regions).

    Principe :
      a) MSER trouve les régions d'intensité stable (les lettres en font partie).
         Il est lancé sur plusieurs versions de l'image (floue, CLAHE, brute) et
         avec deux sensibilités : les résultats sont réunis (robustesse au contraste).
      b) Filtrage géométrique (taille, rapport largeur/hauteur, remplissage) pour ne
         garder que des candidats "caractère", puis suppression des doublons.
      c) Regroupement des caractères voisins : hauteurs comparables, chevauchement
         vertical, écart horizontal borné (MSER manque parfois des lettres). Un groupe d'au moins 4 caractères forme
         une ligne de texte (cela élimine les régions isolées du décor).
      d) La boîte englobante de chaque groupe est la zone de texte.

    Renvoie (boites, candidats) ; une boîte = (x, y, w, h).
    """
    H, W = gris.shape[:2]
    flou = cv2.GaussianBlur(gris, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gris)
    passes = [(flou, 5), (flou, 2), (clahe, 5), (gris, 2)]

    brut = []
    for image, delta in passes:
        mser = cv2.MSER_create(delta, 30, int(0.02 * H * W))
        regions, _ = mser.detectRegions(image)
        for pts in regions:
            x, y, w, h = cv2.boundingRect(pts)
            if (h >= 8 and w >= 3 and h <= 0.15 * H and 0.1 <= w / float(h) <= 2.5
                    and len(pts) / float(w * h) >= 0.15):
                brut.append((x, y, w, h))

    # doublons (MSER produit des régions imbriquées pour une même lettre)
    brut.sort(key=lambda b: b[2] * b[3], reverse=True)
    candidats = []
    for b in brut:
        if all(iou(b, c) < 0.6 for c in candidats):
            candidats.append(b)
    n = len(candidats)
    if n < 4:
        return [], candidats

    # regroupement (union-find)
    parent = list(range(n))

    def racine(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        xi, yi, wi, hi = candidats[i]
        for j in range(i + 1, n):
            xj, yj, wj, hj = candidats[j]
            hmax, hmin = max(hi, hj), min(hi, hj)
            chev_v = min(yi + hi, yj + hj) - max(yi, yj)       # chevauchement vertical
            ecart = max(xi, xj) - min(xi + wi, xj + wj)        # écart horizontal
            if hmax / float(hmin) <= 2.2 and chev_v >= 0.6 * hmin and ecart <= 2.5 * hmax:
                parent[racine(i)] = racine(j)

    groupes = {}
    for i in range(n):
        groupes.setdefault(racine(i), []).append(candidats[i])

    groupes_ok = []
    for membres in groupes.values():
        if len(membres) < 4:
            continue
        x1 = min(m[0] for m in membres)
        y1 = min(m[1] for m in membres)
        x2 = max(m[0] + m[2] for m in membres)
        y2 = max(m[1] + m[3] for m in membres)
        h_med = float(np.median([m[3] for m in membres]))
        # une vraie ligne : nettement plus large que haute, et pas plus haute que
        # ~2 fois ses caractères (sinon c'est une chaîne de régions du décor)
        if (x2 - x1) >= 2.0 * (y2 - y1) and (y2 - y1) <= 2.2 * h_med:
            groupes_ok.append([x1, y1, x2, y2, h_med])

    # fusion des fragments d'une même ligne (même hauteur, alignés, proches)
    fusion = True
    while fusion:
        fusion = False
        for i in range(len(groupes_ok)):
            for j in range(i + 1, len(groupes_ok)):
                a, b = groupes_ok[i], groupes_ok[j]
                ha, hb = a[3] - a[1], b[3] - b[1]
                chev_v = min(a[3], b[3]) - max(a[1], b[1])
                ecart = max(a[0], b[0]) - min(a[2], b[2])
                if chev_v >= 0.7 * min(ha, hb) and ecart <= 3.0 * max(a[4], b[4]) \
                        and max(ha, hb) <= 1.6 * min(ha, hb):
                    groupes_ok[i] = [min(a[0], b[0]), min(a[1], b[1]),
                                     max(a[2], b[2]), max(a[3], b[3]),
                                     (a[4] + b[4]) / 2.0]
                    del groupes_ok[j]
                    fusion = True
                    break
            if fusion:
                break

    boites = [(g[0], g[1], g[2] - g[0], g[3] - g[1]) for g in groupes_ok]
    return fusionner_boites(boites), candidats


def iou(a, b):
    """Intersection sur Union de deux boîtes (x, y, w, h)."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def fusionner_boites(boites, seuil=0.3):
    """Supprime les doublons : fusionne les boîtes qui se recouvrent fortement."""
    boites = sorted(boites, key=lambda b: b[2] * b[3], reverse=True)
    gardees = []
    for b in boites:
        for i, g in enumerate(gardees):
            inter_x = max(0, min(b[0] + b[2], g[0] + g[2]) - max(b[0], g[0]))
            inter_y = max(0, min(b[1] + b[3], g[1] + g[3]) - max(b[1], g[1]))
            if inter_x * inter_y > seuil * min(b[2] * b[3], g[2] * g[3]):
                x1, y1 = min(b[0], g[0]), min(b[1], g[1])
                x2 = max(b[0] + b[2], g[0] + g[2])
                y2 = max(b[1] + b[3], g[1] + g[3])
                gardees[i] = (x1, y1, x2 - x1, y2 - y1)
                break
        else:
            gardees.append(b)
    # ordre de lecture : de haut en bas, puis de gauche à droite
    return sorted(gardees, key=lambda b: (b[1] // 20, b[0]))


_MODELES_EAST = {}


def assurer_modele_east(chemin):
    """Télécharge le modèle EAST (~97 Mo) s'il est absent."""
    if os.path.exists(chemin) and os.path.getsize(chemin) > 50_000_000:
        return
    print(f"Téléchargement du modèle EAST (~97 Mo) -> {chemin} ...")
    tmp = chemin + ".part"
    urllib.request.urlretrieve(EAST_URL, tmp)
    os.replace(tmp, chemin)
    print("Modèle EAST téléchargé.")


def detecter_east(img, chemin_modele, seuil=0.5, nms=0.4, taille=640):
    """Localisation par EAST (réseau pré-entraîné léger, via cv2.dnn).

    EAST prédit, pour chaque pixel, la probabilité "texte" et la géométrie (boîte
    orientée). L'image est redimensionnée à des dimensions multiples de 32, côté
    le plus long = `taille`. Renvoie une liste de quadrilatères (4 points).
    """
    assurer_modele_east(chemin_modele)
    if chemin_modele not in _MODELES_EAST:
        _MODELES_EAST[chemin_modele] = cv2.dnn.TextDetectionModel_EAST(chemin_modele)
    modele = _MODELES_EAST[chemin_modele]
    H, W = img.shape[:2]
    f = taille / float(max(H, W))
    w32 = max(32, int(round(W * f / 32.0)) * 32)
    h32 = max(32, int(round(H * f / 32.0)) * 32)
    modele.setConfidenceThreshold(seuil).setNMSThreshold(nms)
    modele.setInputParams(1.0, (w32, h32), (123.68, 116.78, 103.94), True)
    sommets, _ = modele.detect(img)
    return [np.array(s, dtype=np.float32).reshape(4, 2) for s in sommets]


def boite_vers_quad(b):
    x, y, w, h = b
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


def detecter(img, methode, east_model, east_taille):
    """Renvoie (quadrilatères, candidats MSER pour l'illustration)."""
    if methode == "east":
        return detecter_east(img, east_model, taille=east_taille), []
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    boites, candidats = detecter_mser(gris)
    return [boite_vers_quad(b) for b in boites], candidats


# ==========================================================================
# GÉOMÉTRIE : ordre des points, découpe, IoU polygonale
# ==========================================================================
def ordonner(q):
    """Ordonne 4 points : haut-gauche, haut-droit, bas-droit, bas-gauche."""
    q = np.asarray(q, dtype=np.float32).reshape(4, 2)
    s, d = q.sum(axis=1), np.diff(q, axis=1).ravel()
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]],
                    dtype=np.float32)


def elargir(q, ax=0.08, ay=0.15):
    """Agrandit légèrement un quadrilatère ordonné (marge autour du texte)."""
    tl, tr, br, bl = q
    wv, hv = ((tr - tl) + (br - bl)) / 2.0, ((bl - tl) + (br - tr)) / 2.0
    dx, dy = wv * ax, hv * ay
    return np.array([tl - dx - dy, tr + dx - dy, br + dx + dy, bl - dx + dy], dtype=np.float32)


def decouper_quad(source, q):
    """Redresse la zone (transformation de perspective) -> image rectangulaire."""
    tl, tr, br, bl = q
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if w < 5 or h < 5 or w > 5000 or h > 5000:
        return None
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(source, M, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def iou_quad(a, b):
    """IoU de deux polygones convexes (métrique ICDAR)."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 2)
    try:
        inter, _ = cv2.intersectConvexConvex(a, b)
        union = cv2.contourArea(a) + cv2.contourArea(b) - inter
        return float(inter / union) if union > 0 else 0.0
    except cv2.error:
        return 0.0


# ==========================================================================
# 3 + 4. OCR TESSERACT : RECONNAISSANCE DANS LES ZONES LOCALISÉES
# ==========================================================================
def nettoyer(texte):
    """Ne garde que les caractères alphanumériques (accents français inclus)."""
    texte = re.sub(r"[^0-9A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff\u0152\u0153]+", " ", texte)
    return " ".join(texte.split())


def normaliser_zone(zone):
    """Agrandit si trop petite, met le texte en sombre sur fond clair, ajoute un cadre.

    Heuristique d'inversion robuste : le fond est la valeur la PLUS FREQUENTE
    (mode de l'histogramme), pas la moyenne. On inverse si la mediane est plus
    claire que le mode (texte clair sur fond sombre).
    """
    if zone.ndim == 3:
        zone = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
    if zone.shape[0] < OCR_HAUTEUR_MIN:
        f = float(OCR_HAUTEUR_MIN) / zone.shape[0]
        zone = cv2.resize(zone, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    # mode = valeur la plus frequente = le fond
    hist = np.bincount(zone.ravel(), minlength=256)
    mode = int(np.argmax(hist))
    mediane = float(np.median(zone))
    if mediane > mode:                                        # texte plus clair que le fond
        zone = 255 - zone
    return cv2.copyMakeBorder(zone, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)


def reconnaitre(zone, langue):
    """Tesseract (moteur LSTM, CPU) sur une ligne/un mot. Renvoie (texte, confiance 0-100).

    Respecte les globals OCR_PSM et OCR_WHITELIST pour permettre la grille etape 2.
    """
    wl = f" -c tessedit_char_whitelist={OCR_WHITELIST}" if OCR_WHITELIST else ""
    for psm in OCR_PSM:
        d = pytesseract.image_to_data(zone, lang=langue, output_type=Output.DICT,
                                      config=f"--oem 1 --psm {psm}{wl}")
        mots = [(t, float(c)) for t, c in zip(d["text"], d["conf"])
                if t.strip() and float(c) >= 0]
        if mots:
            texte = nettoyer(" ".join(t for t, _ in mots))
            conf = sum(c for _, c in mots) / len(mots)
            if texte:
                return texte, conf
    return "", 0.0


def lire_zones(quads, gris, binaire, source, langue, conf_min):
    """Reconnaît le texte de chaque zone localisée. `source` : 'binaire' ou 'gris'."""
    src = binaire if source == "binaire" else gris
    lectures = []
    for q in quads:
        texte, conf = "", 0.0
        zone = decouper_quad(src, elargir(ordonner(q)))
        if zone is not None:
            texte, conf = reconnaitre(normaliser_zone(zone), langue)
        lectures.append({"quad": q, "texte": texte, "conf": conf,
                         "retenu": bool(texte) and conf >= conf_min and len(texte) >= 2})
    return lectures


def pipeline(img, methode="east", east_model="frozen_east_text_detection.pb",
             east_taille=640, source="binaire", conf_min=30, langue=None):
    """Exécute tout le pipeline sur une image. Renvoie un dictionnaire de résultats."""
    langue = langue or choisir_langue()
    gris, flou, binaire = pretraiter(img)
    quads, candidats = detecter(img, methode, east_model, east_taille)
    lectures = lire_zones(quads, gris, binaire, source, langue, conf_min)
    return {"gris": gris, "flou": flou, "binaire": binaire, "quads": quads,
            "candidats": candidats, "lectures": lectures}


# ==========================================================================
# SORTIES : IMAGES, CSV, FIGURE
# ==========================================================================
def sans_accents(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def dessiner(img, lectures):
    """Zones vertes (texte retenu) ou grises (rejeté), texte lu au-dessus."""
    out = img.copy()
    for i, l in enumerate(lectures, 1):
        pts = l["quad"].astype(np.int32).reshape(-1, 1, 2)
        couleur = (0, 200, 0) if l["retenu"] else (160, 160, 160)
        cv2.polylines(out, [pts], True, couleur, 2)
        x, y = int(l["quad"][:, 0].min()), int(l["quad"][:, 1].min())
        etiquette = f"{i}: {sans_accents(l['texte'])}" if l["retenu"] else str(i)
        cv2.putText(out, etiquette, (x, max(12, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return out


def sauver(nom, img, res, dossier, methode, afficher=False):
    os.makedirs(dossier, exist_ok=True)
    base = os.path.join(dossier, nom)
    cv2.imwrite(base + "_1_gris.jpg", res["gris"])
    cv2.imwrite(base + "_2_flou.jpg", res["flou"])
    cv2.imwrite(base + "_3_binaire.jpg", res["binaire"])
    final = dessiner(img, res["lectures"])
    cv2.imwrite(base + "_5_resultat.jpg", final)

    with open(base + "_resultats.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "x", "y", "largeur", "hauteur", "texte", "confiance", "retenu"])
        for i, l in enumerate(res["lectures"], 1):
            x, y, bw, bh = cv2.boundingRect(l["quad"].astype(np.int32))
            w.writerow([i, x, y, bw, bh, l["texte"], f"{l['conf']:.1f}", l["retenu"]])

    # figure récapitulative pour le rapport
    import matplotlib
    if not afficher:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    det = img.copy()
    for x, y, w, h in res["candidats"]:
        cv2.rectangle(det, (x, y), (x + w, y + h), (255, 120, 0), 1)
    for q in res["quads"]:
        cv2.polylines(det, [q.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 0), 2)
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    titre_det = ("2. MSER : candidats (bleu) et zones (vert)" if methode == "mser"
                 else "2. EAST : zones de texte détectées")
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    panneaux = [("Image originale", rgb(img), None),
                ("1. Gris + filtre gaussien", res["flou"], "gray"),
                ("1. Binarisation adaptative", res["binaire"], "gray"),
                (titre_det, rgb(det), None),
                ("3-4. Texte reconnu (Tesseract)", rgb(final), None)]
    for a, (titre, im, cmap) in zip(ax.ravel(), panneaux):
        a.imshow(im, cmap=cmap)
        a.set_title(titre, fontsize=10)
        a.axis("off")
    lignes = [f"{i}. {l['texte']}  ({l['conf']:.0f}%)" if l["retenu"] else f"{i}. (rejeté)"
              for i, l in enumerate(res["lectures"], 1)]
    ax[1, 2].text(0, 1, "\n".join(lignes[:18]) or "Aucun texte", va="top", fontsize=10,
                  family="monospace")
    ax[1, 2].set_title("Résultats (texte, confiance)", fontsize=10)
    plt.tight_layout()
    fig.savefig(base + "_figure.png", dpi=130)
    if afficher:
        plt.show()
    plt.close(fig)


# ==========================================================================
# BASE DE DONNÉES : préparation d'ICDAR 2015 (zips officiels)
# ==========================================================================
def preparer_icdar(zip_images, zip_gt, dest="icdar"):
    """Extrait les zips ICDAR 2015 dans dest/images et dest/gt (noms à plat).

    Test   : ch4_test_images.zip + Challenge4_Test_Task1_GT.zip
    Entraînement : ch4_training_images.zip + ch4_training_localization_transcription_gt.zip
    """
    d_img, d_gt = os.path.join(dest, "images"), os.path.join(dest, "gt")
    os.makedirs(d_img, exist_ok=True)
    os.makedirs(d_gt, exist_ok=True)
    n_img = n_gt = 0
    with zipfile.ZipFile(zip_images) as z:
        for info in z.infolist():
            nom = os.path.basename(info.filename)
            if nom.lower().endswith((".jpg", ".jpeg", ".png")):
                with z.open(info) as src, open(os.path.join(d_img, nom), "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n_img += 1
    with zipfile.ZipFile(zip_gt) as z:
        for info in z.infolist():
            nom = os.path.basename(info.filename)
            if nom.lower().endswith(".txt"):
                if not nom.startswith("gt_"):
                    nom = "gt_" + nom
                with z.open(info) as src, open(os.path.join(d_gt, nom), "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n_gt += 1
    print(f"{n_img} images -> {d_img}")
    print(f"{n_gt} fichiers de vérité terrain -> {d_gt}")


# ==========================================================================
# ÉVALUATION (format ICDAR 2015 : x1,y1,x2,y2,x3,y3,x4,y4,transcription)
# ==========================================================================
def lire_gt(chemin):
    verite = []
    with open(chemin, encoding="utf-8-sig", errors="ignore") as f:
        for ligne in f:
            p = ligne.strip().split(",", 8)
            if len(p) < 9:
                continue
            try:
                q = np.array(p[:8], dtype=np.float32).reshape(4, 2)
            except ValueError:
                continue
            verite.append({"quad": q, "texte": p[8].strip().strip('"'),
                           "ignorer": p[8].strip() == "###"})
    return verite


def levenshtein(a, b):
    prec = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cour = [i]
        for j, y in enumerate(b, 1):
            cour.append(min(prec[j] + 1, cour[j - 1] + 1, prec[j - 1] + (x != y)))
        prec = cour
    return prec[-1]


def apparier(quads, verite, seuil_iou=0.5):
    """Appariement glouton zone détectée <-> vérité terrain (IoU polygonale >= seuil).

    Renvoie {indice_prediction: indice_verite}.
    """
    pris, paires = set(), {}
    for i, q in enumerate(quads):
        meilleur, score = None, seuil_iou
        for k, g in enumerate(verite):
            if k in pris:
                continue
            s = iou_quad(q, g["quad"])
            if s >= score:
                meilleur, score = k, s
        if meilleur is not None:
            pris.add(meilleur)
            paires[i] = meilleur
    return paires


def norm_cmp(t):
    """Normalisation pour la comparaison : alphanumérique, minuscules, sans espaces."""
    return nettoyer(t).lower().replace(" ", "")


def f_mesure(vp, fp, fn):
    p = vp / (vp + fp) if vp + fp else 0.0
    r = vp / (vp + fn) if vp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def evaluer(dossier_img, dossier_gt, max_images, configs, east_model, east_taille,
            conf_min, sortie):
    """Évalue une ou plusieurs configurations (méthode, source) sur le jeu de données.

    DÉTECTION (par méthode)       : toutes les zones détectées vs vérité terrain, IoU>=0.5
    RECONNAISSANCE (par config.)  : CER/WER sur les zones correctement localisées
    BOUT EN BOUT (par config.)    : zone bien localisée ET texte exact
    """
    langue = choisir_langue()
    cle = lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p)]
    chemins = sorted(glob.glob(os.path.join(dossier_img, "*.*")), key=cle)
    chemins = [c for c in chemins if c.lower().endswith((".jpg", ".jpeg", ".png"))][:max_images]
    if not chemins:
        print(f"Aucune image trouvée dans {dossier_img}. "
              "Préparez d'abord le jeu de données (option --preparer).")
        return
    methodes = sorted({m for m, _ in configs})
    det = {m: dict(vp=0, fp=0, fn=0, t=0.0) for m in methodes}
    rec = {c: dict(err=0, nc=0, mots_ok=0, nm=0, e2e=0, retenus=0, t=0.0) for c in configs}
    nb_gt = nb_img = 0

    for n, ch in enumerate(chemins, 1):
        nom = os.path.splitext(os.path.basename(ch))[0]
        fichier_gt = os.path.join(dossier_gt, f"gt_{nom}.txt")
        img = cv2.imread(ch)
        if img is None or not os.path.exists(fichier_gt):
            continue
        nb_img += 1
        verite = lire_gt(fichier_gt)
        valides = sum(1 for g in verite if not g["ignorer"])
        nb_gt += valides
        gris, _, binaire = pretraiter(img)
        paires_m, quads_m = {}, {}
        for m in methodes:
            t0 = time.time()
            quads, _ = detecter(img, m, east_model, east_taille)
            det[m]["t"] += time.time() - t0
            paires = apparier(quads, verite)
            bonnes = [i for i, k in paires.items() if not verite[k]["ignorer"]]
            neutres = len(paires) - len(bonnes)
            det[m]["vp"] += len(bonnes)
            det[m]["fp"] += len(quads) - len(paires)
            det[m]["fn"] += valides - len(bonnes)
            paires_m[m], quads_m[m] = paires, quads
        for (m, s) in configs:
            t0 = time.time()
            lect = lire_zones(quads_m[m], gris, binaire, s, langue, conf_min)
            r = rec[(m, s)]
            r["t"] += time.time() - t0
            for i, k in paires_m[m].items():
                g = verite[k]
                if g["ignorer"]:
                    continue
                ref = norm_cmp(g["texte"])
                lu = norm_cmp(lect[i]["texte"]) if lect[i]["retenu"] else ""
                r["err"] += levenshtein(ref, lu)
                r["nc"] += max(1, len(ref))
                r["nm"] += 1
                r["mots_ok"] += int(ref == lu and ref != "")
                r["e2e"] += int(ref == lu and ref != "")
            ignores = {i for i, k in paires_m[m].items() if verite[k]["ignorer"]}
            r["retenus"] += sum(1 for i, l in enumerate(lect) if l["retenu"] and i not in ignores)
        print(f"[{n}/{len(chemins)}] {nom}", end="\r", flush=True)

    # ---------------- affichage et sauvegarde des tableaux ----------------
    lignes_md = [f"Images évaluées : {nb_img} | zones de texte (hors '###') : {nb_gt}", ""]
    lignes_md += ["| Détection | Précision | Rappel | F-mesure | Temps/image |",
                  "|---|---|---|---|---|"]
    for m in methodes:
        d = det[m]
        p, r_, f = f_mesure(d["vp"], d["fp"], d["fn"])
        lignes_md.append(f"| {m.upper()} | {p:.1%} | {r_:.1%} | {f:.1%} | "
                         f"{d['t'] / max(1, nb_img):.2f} s |")
    lignes_md += ["", "| Configuration | CER | WER | Bout-en-bout : Préc. | Rappel | F-mesure |",
                  "|---|---|---|---|---|---|"]
    for (m, s), r in rec.items():
        cer = r["err"] / r["nc"] if r["nc"] else 0.0
        wer = 1 - r["mots_ok"] / r["nm"] if r["nm"] else 1.0
        p = r["e2e"] / r["retenus"] if r["retenus"] else 0.0
        rr = r["e2e"] / nb_gt if nb_gt else 0.0
        f = 2 * p * rr / (p + rr) if p + rr else 0.0
        cer_t = f"{cer:.1%}" if r["nc"] else "n/a"
        wer_t = f"{wer:.1%}" if r["nm"] else "n/a"
        lignes_md.append(f"| {m.upper()} + Tesseract ({s}) | {cer_t} | {wer_t} | "
                         f"{p:.1%} | {rr:.1%} | {f:.1%} |")
    texte = "\n".join(lignes_md)
    print("\n\n===== RÉSULTATS =====\n" + texte)
    os.makedirs(sortie, exist_ok=True)
    with open(os.path.join(sortie, "comparaison.md"), "w", encoding="utf-8") as f:
        f.write(texte + "\n")
    print(f"\nTableau enregistré : {os.path.join(sortie, 'comparaison.md')}")
    print("(CER/WER : calculés sur les zones correctement localisées ; "
          "une zone localisée mais non lue compte comme une erreur totale.)")


# ==========================================================================
# PROGRAMME PRINCIPAL
# ==========================================================================
def main():
    ap = argparse.ArgumentParser(description="Détection et reconnaissance de texte")
    ap.add_argument("image", nargs="?", help="image à traiter")
    ap.add_argument("--preparer", nargs=2, metavar=("ZIP_IMAGES", "ZIP_GT"),
                    help="extrait ICDAR 2015 depuis les deux zips officiels dans ./icdar")
    ap.add_argument("--dossier", help="dossier d'images (mode évaluation, avec --gt)")
    ap.add_argument("--gt", help="dossier des vérités terrain ICDAR 2015 (gt_*.txt)")
    ap.add_argument("--max-images", type=int, default=30)
    ap.add_argument("--comparer", action="store_true",
                    help="évalue MSER/EAST x binaire/gris et produit le tableau final")
    ap.add_argument("--methode", choices=["mser", "east"], default="east")
    ap.add_argument("--east-model", default="frozen_east_text_detection.pb")
    ap.add_argument("--east-taille", type=int, default=640,
                    help="côté le plus long de l'image envoyée à EAST (multiple de 32 conseillé)")
    ap.add_argument("--source", choices=["binaire", "gris"], default="gris",
                    help="image dans laquelle on découpe les zones pour Tesseract")
    ap.add_argument("--conf-min", type=float, default=30,
                    help="confiance Tesseract minimale pour retenir une lecture")
    ap.add_argument("--sortie", default="sortie")
    ap.add_argument("--afficher", action="store_true", help="afficher la figure")
    a = ap.parse_args()

    if a.preparer:
        preparer_icdar(*a.preparer)
        return
    if a.dossier:
        if not a.gt:
            ap.error("--dossier nécessite --gt")
        configs = ([("mser", "binaire"), ("mser", "gris"), ("east", "binaire"), ("east", "gris")]
                   if a.comparer else [(a.methode, a.source)])
        evaluer(a.dossier, a.gt, a.max_images, configs, a.east_model, a.east_taille,
                a.conf_min, a.sortie)
        return
    if not a.image:
        ap.error("indiquez une image, ou --dossier et --gt, ou --preparer")

    img = cv2.imread(a.image)
    if img is None:
        raise FileNotFoundError(f"Image introuvable : {a.image}")
    res = pipeline(img, a.methode, a.east_model, a.east_taille, a.source, a.conf_min)
    nom = os.path.splitext(os.path.basename(a.image))[0]
    sauver(nom, img, res, a.sortie, a.methode, a.afficher)

    print(f"{len(res['quads'])} zones localisées ({a.methode.upper()}), "
          f"{sum(l['retenu'] for l in res['lectures'])} retenues :")
    for i, l in enumerate(res["lectures"], 1):
        etat = "OK   " if l["retenu"] else "rejet"
        print(f"  {i:>2}. [{etat}] {l['texte']!r:<32} confiance={l['conf']:.0f}%")
    print(f"Fichiers enregistrés dans le dossier : {a.sortie}/")


if __name__ == "__main__":
    main()
