# Étude numérique des oscillations radiales d'une étoile à neutrons
## Présentation du projet
Ce projet vise à étudier les oscillations radiales d'une étoile à neutrons à travers la résolution d'un système d'équations spatio-temporelles couplées, décrivant l'évolution de trois grandeurs physiques :

- La densité : rho(xi,t)
- La vitesse radiale : v(xi,t)
- Le rayon de l'étoile : R(t)

Pour réaliser cette étude, deux programmes Python complémentaires ont été développés : l'un consacré à la résolution numérique des équations, l'autre à l'analyse et à la représentation graphique des résultats.
Aucun fichier de données externe n'est nécessaire au lancement du projet, en dehors de l'installation des bibliothèques Python utilisées.

## 1. Résolution_EDO.py
### Description
Ce programme assure :
- La définition des fonctions décrivant les équations du modèle.
- La résolution spatiale par une méthode spectrale.
- L'intégration temporelle des équations couplées.
- L'enregistrement des résultats dans des fichiers de données annexes.

Les fonctions, les étapes de calcul et les opérations nécessaires sont documentées directement dans le code.

### Utilisation
Simulation sans perturbation :
- Sélectionner la configuration sans perturbation à l'aide de la variable `perturbation`.
- Exécuter le programme.

Simulation avec perturbation :
- Sélectionner la configuration avec perturbation.
- Adapter les paramètres numériques `N`, `A` et `H` en activant ou désactivant les lignes commentées correspondantes.
- Selon l'étude souhaitée, choisir une valeur unique ou plusieurs valeurs dans les listes de paramètres.
- Exécuter le programme pour générer et enregistrer les résultats.

## 2. Affichage_graphique.py
### Description
Ce programme est consacré à l'exploitation des résultats numériques. Il regroupe :
- Le chargement des données enregistrées.
- Les fonctions nécessaires à l'analyse des grandeurs physiques.
- Les différentes représentations graphiques permettant de caractériser les oscillations de l'étoile à neutron.

Chaque représentation est accompagnée de commentaires précisant son objectif et son intérêt dans l'analyse.

### Utilisation
Choix de la configuration :
- Adapter la variable `perturbation` selon que l'étude porte sur une simulation avec ou sans perturbation.

Étude sans perturbation :
- Pour les représentations spatio-temporelles, désactiver les instructions `fill_between`.
- Sélectionner les grandeurs adaptées dans la section consacrée à leur initialisation.

Analyse des signaux :
- Pour étudier une amplitude à la fois, utiliser la boucle `for a in A_val` plutôt que `for a in A_values`.

Affichage des résultats :
- Aucune autre modification n'est nécessaire.
- Les graphiques sont générés et affichés à l'issue de l'exécution du programme.

## Remarques
Les deux programmes sont complémentaires : `Résolution_EDO.py` produit les données numériques, tandis que `Affichage_graphique.py` permet de les analyser et de les visualiser.
Il est recommandé de consulter les commentaires présents dans chaque fichier afin de comprendre les paramètres utilisés, les différentes méthodes numériques et l'interprétation des représentations graphiques.
