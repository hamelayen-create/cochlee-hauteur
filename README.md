# Cochlée et hauteur : pourquoi on entend une note qui n'est pas dans le son, et ce que perd un implant cochléaire

[![tests](https://github.com/hamelayen-create/cochlee-hauteur/actions/workflows/tests.yml/badge.svg)](https://github.com/hamelayen-create/cochlee-hauteur/actions/workflows/tests.yml)

Jouez ensemble des sons à 600, 800, 1 000… 2 000 Hz : on entend une note à **200 Hz**, alors qu'aucune composante du son n'est à 200 Hz. Ce dépôt construit un modèle de l'oreille interne en NumPy pur et lui fait passer des expériences classiques de psychoacoustique :

- un **banc de filtres gammatone** sur l'échelle ERB, qui joue le rôle de la membrane basilaire ;
- des **cellules ciliées** : redressement, compression, perte du verrouillage de phase au-delà de 1 kHz ;
- une **autocorrélation sommaire** sur les fibres du nerf auditif, qui estime la hauteur.

On compare ensuite ce modèle aux estimateurs de hauteur du traitement du signal. Enfin, on simule un **implant cochléaire** pour voir ce qu'il transmet au cerveau.

## Résultats

### 1. La fondamentale absente

![Fondamentale absente](figures/01_fondamentale_absente.png)

Les harmoniques 3 à 10 d'un son à 200 Hz sont toutes espacées de 200 Hz. Le signal se répète donc toutes les 5 ms, même sans composante à 200 Hz. Dans le nerf auditif simulé, les fibres de toutes les fréquences déchargent en phase toutes les 5 ms. L'autocorrélation sommaire présente alors un pic à 5 ms, exactement au même endroit que pour le son complet. Le modèle entend **200,0 Hz**.

C'est aussi pourquoi on reconnaît une voix d'homme au téléphone : la bande 300-3400 Hz coupe sa fondamentale, vers 100-150 Hz, mais pas ses harmoniques.

### 2. Le glissement de hauteur : la règle de de Boer, retrouvée sans être programmée

![Glissement de hauteur](figures/02_glissement_hauteur.png)

On décale de Δf toutes les composantes d'un son à 1 400, 1 600 et 1 800 Hz. Elles restent espacées de 200 Hz, mais ne sont plus harmoniques. Les auditeurs entendent alors une hauteur qui **monte** d'environ Δf / 8 (Schouten, Ritsma et Cardozo, 1962). Le cerveau semble chercher la fondamentale qui « explique » le mieux la composante centrale, traitée comme une 8ᵉ harmonique.

Le modèle donne une pente de **0,128**, contre 0,125 pour la règle de de Boer, sans que cette règle soit écrite nulle part dans le code. Au-delà de Δf ≈ 110 Hz, sa réponse saute sur une autre branche, ce qui correspond à l'**ambiguïté** de hauteur rapportée par les auditeurs.

### 3. Harmoniques résolues et non résolues

![Résolution](figures/03_harmoniques_resolues.png)

La largeur des filtres cochléaires croît avec la fréquence (ERB ≈ 24,7 + 0,108 f). La cochlée sépare donc les premières harmoniques, puis les fusionne. Dans le profil d'excitation du modèle, le contraste pic-creux tombe sous 1 dB au-delà du **rang 5 à 8**, quelle que soit la fondamentale (100, 200 ou 400 Hz).

C'est le même ordre de grandeur que la limite psychophysique, rang 8 à 10 (Houtsma et Smurzynski, 1990). Au-delà, la hauteur ne peut venir que de la périodicité de l'enveloppe, un indice bien plus faible.

### 4. L'oreille modèle face aux algorithmes de traitement du signal

Sur 50 voyelles synthétiques par niveau de bruit (5 voyelles, f0 de 80 à 400 Hz), on compte les **erreurs grossières**, c'est-à-dire les estimations à plus de 20 % de la vraie f0 :

| Erreurs grossières à −5 dB | pleine bande | bande téléphonique |
|---|---|---|
| Autocorrélation du signal | 34 % | 42 % |
| YIN | 44 % | 54 % |
| Crible harmonique (spectral) | **2 %** | 36 % |
| **Cochlée + autocorrélation sommaire** | 26 % | **14 %** |

![Estimateurs](figures/04_estimateurs.png)

- En pleine bande, le crible harmonique est imbattable : il exploite toute la structure du spectre.
- Quand la fondamentale et les aigus sont coupés (bande téléphonique), le modèle d'oreille devient **le plus robuste**. Il fait 2 % d'erreurs à 0 dB contre 20 à 38 % pour les autres. Il combine l'information de nombreuses fibres et pondère chaque bande de fréquence par son activité, donc par son rapport signal sur bruit local.
- YIN, standard pour la parole propre, se dégrade vite dans le bruit blanc.

### 5. Implant cochléaire simulé : le timbre passe, la hauteur se perd

![Implant cochléaire](figures/05_implant_cochleaire.png)

Un implant cochléaire découpe le son en bandes, une par électrode, et ne transmet que l'**enveloppe** de chaque bande : la structure fine temporelle est perdue. On le simule avec un vocodeur à porteuses sinusoïdales (Shannon et coll., 1995), puis on fait passer au modèle deux tâches :

- reconnaître la voyelle, en comparant le profil d'excitation à des gabarits appris sur d'autres f0 ;
- estimer la hauteur à un demi-ton près.

| | voyelle reconnue | hauteur juste à ½ ton |
|---|---|---|
| Oreille normale | 98 % | 100 % |
| 4 électrodes | 88 % | 12 % |
| 22 électrodes | 90 % | 14 % |
| 22 électrodes, enveloppe jusqu'à 400 Hz | 90 % | 18 % |

Les voyelles restent reconnues à près de 90 % dès 4 électrodes : leur identité tient dans l'enveloppe spectrale. La hauteur, elle, est **perdue**. Ajouter des électrodes n'y change rien, car elle est codée par la structure temporelle fine, que l'implant ne transmet pas. Transmettre l'enveloppe jusqu'à 400 Hz n'aide qu'un peu, et seulement pour les voix graves : 20 à 33 % de réussite sous 200 Hz.

C'est ce que vivent les porteurs d'implant : ils comprennent la parole, mais distinguent mal les mélodies, les voix d'homme et de femme, ou l'intonation d'une question. Les stratégies de codage qui tentent de transmettre la structure fine (fine-structure processing) sont un sujet actif de recherche en neurotechnologie.

## Limites

- Le modèle de cellule ciliée est fonctionnel : il n'y a ni adaptation, ni décharges aléatoires, ni fibres à seuils différents. Des modèles comme celui de Zilany et coll. (2014) sont bien plus fidèles.
- Les voyelles sont synthétiques (source-filtre, trois formants). Une évaluation sur des corpus réels de parole avec f0 de référence (PTDB-TUG, Keele) serait l'étape suivante.
- Le vocodeur est une simulation *acoustique* de l'implant. Il ne modélise ni la diffusion du courant entre électrodes, ni la stimulation par impulsions, ni la survie des neurones.
- Tous les filtres sont appliqués dans le domaine fréquentiel, à phase nulle, sauf les gammatones, qui sont causaux.

## Reproduire

```bash
pip install -r requirements.txt   # numpy, matplotlib, pytest : pas de scipy
python -m pytest -q               # 13 tests, < 1 s
python run_all.py                 # figures/ et results.json, ~75 s
```

```
coch/cochlea.py    échelle ERB, filtres gammatone, cellules ciliées, filtres de Butterworth par FFT
coch/pitch.py      autocorrélation sommaire, YIN, crible harmonique, autocorrélation simple
coch/stimuli.py    sons complexes, voyelles source-filtre, bruit, bande téléphonique, vocodeur d'implant
run_all.py         les cinq expériences et leurs figures
```

Les tests vérifient notamment :

- que la largeur de bande équivalente de chaque gammatone vaut bien l'ERB, à 2 % près ;
- la tonotopie ;
- la fondamentale absente et la règle de de Boer ;
- les quatre estimateurs sur des voyelles propres ;
- que le vocodeur supprime la fondamentale.

## À maîtriser : questions d'entretien

1. **Pourquoi la hauteur n'est-elle pas « la fréquence la plus basse » ?** Ce que l'on perçoit, c'est la **périodicité** du son. Un son périodique de période T a la même hauteur 1/T avec ou sans composante à 1/T. Mathématiquement, c'est le plus grand diviseur commun approximatif des fréquences présentes.
2. **Modèle spectral ou temporel ?** Le crible harmonique cherche la f0 dont les multiples tombent sur les pics du spectre. L'autocorrélation cherche le délai auquel le signal se ressemble. Pour un signal stationnaire, les deux sont liés par le théorème de Wiener-Khintchine : l'autocorrélation est la transformée de Fourier inverse du spectre de puissance. Ils divergent quand la cochlée intervient (harmoniques non résolues, compression, redressement).
3. **Pourquoi des filtres gammatone et l'échelle ERB ?** Le gammatone d'ordre 4 approche la réponse impulsionnelle mesurée des fibres du nerf auditif. L'ERB vient de mesures de masquage chez l'humain. L'espacement régulier en ERB reproduit la distribution des fréquences caractéristiques le long de la membrane basilaire, la carte de Greenwood.
4. **Qu'est-ce qu'une erreur d'octave, et comment l'éviter ?** Un signal de période T est aussi périodique de période 2T, 3T… L'autocorrélation a donc des pics à tous ces délais. YIN prend le premier creux sous un seuil. Ici, une fenêtre exp(−τ / 20 ms) favorise les petits délais, ce qui modélise la mémoire limitée du comparateur neuronal.
5. **Pourquoi un implant ne transmet-il pas la hauteur ?** Chaque électrode excite une large population de neurones, et le stimulus suit l'enveloppe à une cadence fixe. Le codage par place est trop grossier (12 à 22 électrodes pour toute la cochlée), et le codage temporel est limité à environ 300 Hz. Les indices de hauteur des harmoniques résolues et du verrouillage de phase disparaissent.
6. **Le lien avec les marchés ?** L'autocorrélation et le spectre servent aussi à détecter des cycles dans des séries financières. Les problèmes sont les mêmes : fenêtre finie, biais vers les petits délais, confusion entre une période et ses multiples, bruit. Le banc de filtres ERB est un cousin de la transformée en ondelettes : une résolution relative constante, sauf aux basses fréquences.

## Références

- Licklider, J. C. R. (1951). A duplex theory of pitch perception. *Experientia*.
- Schouten, J. F., Ritsma, R. J., Cardozo, B. L. (1962). Pitch of the residue. *Journal of the Acoustical Society of America*.
- Hermes, D. J. (1988). Measurement of pitch by subharmonic summation. *JASA*.
- Glasberg, B. R., Moore, B. C. J. (1990). Derivation of auditory filter shapes from notched-noise data. *Hearing Research*.
- Houtsma, A. J. M., Smurzynski, J. (1990). Pitch identification and discrimination for complex tones with many harmonics. *JASA*.
- Patterson, R. D., et al. (1992). Complex sounds and auditory images. *Auditory Physiology and Perception*.
- Shannon, R. V., et al. (1995). Speech recognition with primarily temporal cues. *Science*.
- Meddis, R., O'Mard, L. (1997). A unitary model of pitch perception. *JASA*.
- de Cheveigné, A., Kawahara, H. (2002). YIN, a fundamental frequency estimator for speech and music. *JASA*.
- Zilany, M. S. A., Bruce, I. C., Carney, L. H. (2014). Updated parameters and expanded simulation options for a model of the auditory periphery. *JASA*.

## Licence

MIT.
