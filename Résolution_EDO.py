# Bibliothèque
import numpy as np 
import matplotlib.pyplot as plt
from timeit import default_timer as timer

# Résolution des EDO # 

#==============================================================
# Equation Spatio-temporelle Méthode spectrale et Tchebychev
#==============================================================

#=========================================
# Construction des fonctions de Tchebychev
#=========================================

def cheb_diff_matrix_coeff_space(N):
    """
    Construction de la matrice de dérivation spectrale de Tchebychev
    dans l'espace des coefficients.

    Paramètres
    ----------
    N : int > Nombre de coefficients spectraux utilisés pour représenter la fonction.

    Retour
    ------
    D_coeff : ndarray, shape (N, N) > Matrice de dérivation dans l'espace des coefficients.

    """
    # Traitement du cas particulier N = 1
    # Une fonction représentée uniquement par T_0 est constante.
    if N == 1:
        return np.array([[0.0]])

    # Initialisation de la matrice de dérivation
    D_coeff = np.zeros((N, N))

    # Calcul du coefficient de plus haut ordre non nul, la dérivation diminue le degré polynomial d'une unité.
    # On initialise donc la relation pour k = N-2.
    if N >= 2:
        D_coeff[N - 2, N - 1] = 2.0 * (N - 1)

    # Construction des autres lignes par récurrence
    for k in range(N - 3, -1, -1):

        # Coefficient de normalisation propre à l'ordre k
        c_k = 2.0 if k == 0 else 1.0

        # Contribution directe du coefficient a_{k+1}
        D_coeff[k, k + 1] = 2.0 * (k + 1) / c_k

        # Contribution des coefficients de dérivation d'ordre supérieur obtenus lors des itérations précédentes.
        if k + 2 < N:
            D_coeff[k, k + 2 :] = D_coeff[k + 2, k + 2 :] / c_k

    return D_coeff


def cheb_transform(f):
    """
    Calcul des coefficients spectraux de Tchebychev à partir
    des valeurs d'une fonction aux points Chebyshev-Gauss-Lobatto.

    Paramètres
    ----------
    f : ndarray, shape (N,) > Valeurs de la fonction aux points de collocation.

    Retour
    ------
    a : ndarray, shape (N,) >bCoefficients du développement en polynômes de Tchebychev.

    """
    # Récupération du nombre de points
    # Ancienne convention avec inversion :
    #f_flipped = f[::-1]
    #N = f_flipped.size

    # Convention actuelle sans inversion
    N = f.size

    # Définition du degré polynomial maximal
    n = N - 1

    # Construction de l'extension symétrique puis calcul des coefficients par transformée de Fourier.
    # Ancienne expression :
    #a = np.fft.fft(np.concatenate([f_flipped, f_flipped[n - 1 : 0 : -1]]))[:N].real / n

    a = np.fft.fft(np.concatenate([f, f[n - 1 : 0 : -1]]))[:N].real / n

    # Normalisation des coefficients extrêmes
    a[0] /= 2.0
    a[n] /= 2.0

    return a


def icheb_transform(a):
    """
    Reconstruction des valeurs nodales d'une fonction à partir
    de ses coefficients spectraux de Tchebychev.

    Paramètres
    ----------
    a : ndarray, shape (N,) > Coefficients spectraux de Tchebychev.

    Retour
    ------
    f : ndarray, shape (N,) > Valeurs reconstruites de la fonction aux points CGL.

    """
    # Récupération du nombre de coefficients
    N = a.size
    n = N - 1

    # Copie des coefficients
    # Cela évite de modifier directement le tableau initial.
    c = a.copy()

    # Rétablissement de la normalisation des coefficients extrêmes.
    c[0] *= 2.0
    c[n] *= 2.0

    # Reconstruction des valeurs par FFT inverse
    f = np.fft.ifft(np.concatenate([c, c[n - 1 : 0 : -1]])).real * n

    # Ancienne convention :
    #return f[:N][::-1]

    return f[:N]

def cheb_spectral_division_by_x_cf(fx):
    """
    Calcul des coefficients spectraux de g(x) = f(x)/x
    à partir des coefficients de Tchebychev de f(x).

    Paramètres
    ----------
    fx : ndarray, shape (N,) > Coefficients spectraux de la fonction impaire f(x).

    Retour
    ------
    b : ndarray, shape (N,) > Coefficients spectraux du quotient pair g(x).

    """
    # Récupération du nombre de coefficients
    N = fx.size

    # Initialisation des coefficients du quotient
    b = np.zeros_like(fx)

    # Recherche du plus grand indice impair
    max_k = N - 1

    max_odd = max_k if (max_k % 2 == 1) else max_k - 1

    # Détermination du plus grand indice pair, pour la représentation du quotient
    max_even_for_g = max_odd + 1

    # Limitation à la taille du tableau spectral
    max_even_for_g = min(max_even_for_g, N - 1)

    # Construction de la liste des indices pairs
    even_indices = np.arange(0, max_even_for_g + 1, 2)
    n_even = len(even_indices)

    # Traitement du cas où aucun coefficient pair ne peut être représenté.
    if n_even == 0:
        return np.zeros_like(fx)

    # Initialisation de la récurrence descendante à partir du plus grand coefficient impair disponible.
    j_last = max_odd

    b[j_last - 1] = 2.0 * fx[j_last]

    # Calcul des coefficients pairs intermédiaires : 
    for j in range(j_last - 2, 2, -2):
        b[j - 1] = 2.0 * fx[j] - b[j + 1]

    # ÉCalcul du coefficient constant b_0 :
    if N > 2:
        b[0] = fx[1] - 0.5 * b[2]

    else:
        # Cas d'un développement limité à T_0 et T_1
        b[0] = fx[1]

    return b


def cheb_spectral_division_by_x(fx):
    """
    Calcul spectral du quotient g(x) = f(x)/x
    aux points de collocation de Tchebychev.

    Paramètres
    ----------
    fx : array_like, shape (N,) > Valeurs nodales de la fonction impaire f(x).

    Retour
    ------
    gx : ndarray, shape (N,) > Valeurs du quotient aux points de collocation.

    """
    # Conversion des données en tableau NumPy
    fx = np.asarray(fx)

    # Calcul des coefficients spectraux de f(x)
    a = cheb_transform(fx)

    # Calcul des coefficients du quotient f(x)/x
    b = cheb_spectral_division_by_x_cf(a)

    # Reconstruction du quotient sur la grille spatiale
    gx = icheb_transform(b)

    return gx

def integrate_cheb(f, N):
    """
    Intégration numérique d'une fonction représentée
    aux points de collocation de Tchebychev.

    Paramètres
    ----------
    f : ndarray, shape (N,)     > Valeurs de la fonction à intégrer aux points de collocation CGL.
    N : int                     > Nombre de points de collocation.

    Retour
    ------
    integral : float > Approximation de l'intégrale de f(x) sur l'intervalle [-1,1].
    
    """
    # Traitement du cas particulier N = 1
    if N == 1:
        return 0.0

    # Calcul des coefficients spectraux
    a = cheb_transform(f)

    # Initialisation de l'intégrale
    integral = 0.0

    # Contribution du polynôme constant T_0
    integral += 2.0 * a[0]

    # Contributions des polynômes d'ordre pair, ceux impairs ont une intégrale nul pour une borne symétrique
    for k in range(2, N, 2):
        integral += 2.0 * a[k] / (1.0 - k**2)

    return integral


#=========================================
# Fonctions initiales
#=========================================

#=========================================
# Fonctions d'évolution physique
#=========================================

def F_spatiotemp_continuite_spec(rho, v, R, xi, t,Dc):
    """
    Calcul de l'équation de continuité pour obtenir l'évolution de rho en fonction du temps

    Paramètres
    ----------
    rho : ndarray, shape (N,)   > Profil spatial de densité à l'instant considéré.
    v : ndarray, shape (N,)     > Profil spatial de vitesse radiale.
    R : float                   > Rayon stellaire à l'instant considéré.
    xi : ndarray, shape (N,)    > Coordonnées spatiales normalisées.
    t : float                   > Instant considéré par le solveur temporel.
    Dc : ndarray, shape (N, N)  > Matrice de dérivation dans l'espace des coefficients de Tchebychev.

    Retour
    ------
    L : ndarray, shape (N,) > Dérivée temporelle de la densité aux différents points spatiaux.

    """
    # Initialisation du tableau résultat
    L = np.zeros(len(rho))

    # Calcul de la vitesse d'évolution du rayon
    dRdt = F_geometrique_spec(v)

    # Calcul dérivation 
    L = dRdt/R * xi * icheb_transform(Dc@cheb_transform(rho)) - 1/R * icheb_transform(Dc@cheb_transform(rho*v)) - 2/R *cheb_spectral_division_by_x(rho*v)

    return L

def F_spatiotemp_euler_spec(rho, v, R, xi, t, Dc):
    """
    Calcul de l'équation de continuité pour obtenir l'évolution de rho en fonction du temps

    Paramètres
    ----------
    rho : ndarray, shape (N,)   > Profil spatial de densité.
    v : ndarray, shape (N,)     > Profil spatial de vitesse radiale.
    R : float                   > Rayon stellaire à l'instant considéré.
    xi : ndarray, shape (N,)    > Coordonnées spatiales normalisées.
    t : float                   > Instant considéré par le solveur temporel.
    Dc : ndarray, shape (N, N)  > Matrice de dérivation dans l'espace des coefficients de Tchebychev.

    Retour
    ------
    L : ndarray, shape (N,) > Dérivée temporelle de la vitesse radiale aux différents points spatiaux.

    """
    # Initialisation du tableau résultat
    L = np.zeros(len(v))

    # Étape 2 : calcul de la vitesse d'évolution du rayon
    dRdt = F_geometrique_spec(v)

    # Calcul dérivation
    L = dRdt/R * xi *icheb_transform(Dc@cheb_transform(v)) - v/R* icheb_transform(Dc@cheb_transform(v)) - gamma*((K_num)/(R))*(rho*rho0)**(gamma-2)*icheb_transform(Dc@cheb_transform(rho)) -1/R* icheb_transform(Dc@cheb_transform(U0_eq_num))

    return L

def F_geometrique_spec(v):
    """
    Calcul pour obtenir l'évolution de R en fonction du temps 

    Paramètres
    ----------
    v : ndarray, shape (N,) > Profil spatial de vitesse radiale.

    Retour
    ------
    L : float > Dérivée temporelle du rayon stellaire.

    """
    # Récupération de la vitesse à la surface
    L = v[0]  # La surface xi = 1 correspond à l'indice 0

    return L

def F_spatiotemp_poisson_spec(rho, R, U, Dc):
    """
    Calcul de l'équation pour déterminer le potentiel à chaque temps hors de l'approximation de Cowling

    Cette équation devra être résolue spatialement à chaque instant de la simulation afin de déterminer le potentiel
    gravitationnel associé à la distribution de densité.

    Paramètres
    ----------
    rho : ndarray, shape (N,)   > Profil spatial de densité à l'instant considéré.
    R : float                   > Rayon stellaire à l'instant considéré.
    U : ndarray, shape (N,)     > Profil du potentiel gravitationnel. Son rôle exact dans la résolution reste à définir.
    Dc : ndarray, shape (N, N)  > Matrice de dérivation dans l'espace des coefficients de Tchebychev.

    Retour
    ------
    À définir 

    """

    # Equation spatiale à résoudre
    # d2U/dxi2 + 2/xi*dU/dxi = (4*pi*G*r0**2) * R**2 * rho (à résoudre)

    pass

#=========================================
# Fonction Globale
#=========================================

#=========================================
# Fonctions globales du système couplé
#=========================================


def F_global_continuite(t, Y,xi):
    """
    Fonction intermédiaire permettant d'évaluer l'évolution temporelle de la densité

    Paramètres
    ----------
    t : float                   > Instant auquel le système est évalué.
    Y : list                    > État global contenant les grandeurs (rho, v, R).
    xi : ndarray, shape (N,)    > Grille spatiale normalisée.

    Retour
    ------
    ndarray, shape (N,) > Dérivée temporelle du profil de densité.

    """
    # Extraction des grandeurs physiques
    rho, v, R = Y

    return F_spatiotemp_continuite_spec(rho, v, R, xi, t, Dc)

def F_global_euler(t, Y, xi):
    """
    Fonction intermédiaire permettant d'évaluer l'évolution temporelle de la vitesse

    Paramètres
    ----------
    t : float                   > Instant auquel l'intégrateur temporel évalue le système.
    Y : list                    > État global du système contenant (rho, v, R).
    xi : ndarray, shape (N,)    > Grille spatiale normalisée.

    Retour
    ------
    ndarray, shape (N,) > Dérivée temporelle du champ de vitesse radiale.

    """
    # Extraction des grandeurs physiques
    rho, v, R = Y

    return F_spatiotemp_euler_spec(rho, v, R, xi, t, Dc)

def F_global_geometrique(t,Y):
    """
    Fonction intermédiaire permettant d'évaluer l'évolution
    temporelle du rayon stellaire.

    Paramètres
    ----------
    t : float           > Instant auquel le système est évalué.
    Y : list            > État global contenant (rho, v, R).

    Retour
    ------
    float > Dérivée temporelle du rayon stellaire.

    """
    # Extraction du profil de vitesse
    _ , v , _ = Y

    return F_geometrique_spec(v)

def F_global_poisson(t, Y):
    """
    Fonction intermédiaire permettant de déterminer le potention hors de l'approximation de Cowling

    Paramètres
    ----------
    t : float           > Instant considéré.
    Y : list            > État global du système (à adapter avec la résolution)

    Retour
    ------
    À définir lors de l'implémentation.

    """
    # Récupération des grandeurs nécessaires
    # À définir lors de l'implémentation.

    pass

#===================================
# Résolution Temporelle
#===================================

#=========================================
# Initialisation Runge-Kutta 4
#=========================================

def RK4_spatiotemp_base(f,Y,t,xi,h):
    """
    Réalisation d'un pas d'intégration temporelle par la méthode
    de Runge-Kutta d'ordre 4 (RK4). Cette fonction permet de faire évoluer simultanément
    les trois grandeurs du système. 

    Paramètres
    ----------
    f : function                > Fonction ou ensemble de fonctions décrivant les dérivées temporelles du système couplé.
    Y : list                    > État global du système à l'instant t 
    t : float                   > Instant courant de la simulation.
    xi : ndarray, shape (N,)    > Grille spatiale normalisée.
    h : float                   > Pas d'intégration temporelle.

    Retour
    ------
    Y_next : list   > Nouvel état du système après un pas RK4 
    t_next : float  > Nouvel instant 

    """
    ## Evalutation des dérivées k 
    # Ordre 1
    k1_rho = f[0](t,Y,xi)
    k1_v = f[1](t,Y,xi)
    k1_R = f[2](t,Y)

    # Ordre 2
    Y_temp_1 = [Y[0] + (h*k1_rho)/2, Y[1] + (h*k1_v)/2, Y[2] + (h*k1_R)/2]
    
    k2_rho = f[0](t+h/2,Y_temp_1,xi)
    k2_v = f[1](t+h/2,Y_temp_1,xi)
    k2_R = f[2](t+h/2,Y_temp_1)

    # Ordre 3
    Y_temp_2 = [Y[0] + (h*k2_rho)/2, Y[1] + (h*k2_v)/2, Y[2] + (h*k2_R)/2]
    
    k3_rho = f[0](t+h/2,Y_temp_2,xi)
    k3_v = f[1](t+h/2,Y_temp_2,xi)
    k3_R = f[2](t+h/2,Y_temp_2)

    # Ordre 4
    Y_temp_3 = [Y[0] + (h*k3_rho), Y[1] + (h*k3_v), Y[2] + (h*k3_R)]
   
    k4_rho = f[0](t+h,Y_temp_3,xi)
    k4_v = f[1](t+h,Y_temp_3,xi)
    k4_R = f[2](t+h,Y_temp_3)

    # Combinaison des 4 ordres
    Y_next_rho = Y[0] + (h/6)*(k1_rho +2*k2_rho+ 2*k3_rho + k4_rho)
    Y_next_v = Y[1] + (h/6)*(k1_v +2*k2_v+ 2*k3_v + k4_v)
    Y_next_R = Y[2] + (h/6)*(k1_R +2*k2_R+ 2*k3_R + k4_R)

    # Reconstruction de l'état suivant
    Y_next = [Y_next_rho, Y_next_v, Y_next_R]

    # Mise à jour de l'instant temporel
    t_next = t+h

    return Y_next, t_next

def RK4_spatiotemp_boucle(f, Y_init, xi, h):
    """
    Initialisation du système couplé par la méthode RK4. 
    Cette fonction utilise RK4 pour construire les premiers états nécessaires au démarrage de l'intégrateur AB3.

    Paramètres
    ----------
    f : function                > Fonction décrivant l'évolution temporelle du système couplé.
    Y_init : list               > État initial du système 
    xi : ndarray, shape (N,)    > Grille spatiale normalisée.
    h : float                   > Pas temporel utilisé pour l'intégration.

    Retour
    ------
    Y_approx_l : list   > Liste contenant les trois premiers états
    t : float           > Instant atteint par la boucle RK4.

    """
    # Initialisation de l'archivage
    Y_approx_l = [] 

    # Initialisation du temps
    t = 0

    # Copie de la structure contenant l'état initial
    Y = Y_init.copy()

    # Construction des premiers états
    for _ in range(3):
        # Archivage des trois composantes de l'état courant
        Y_approx_l.append([Y[0].copy(),Y[1].copy(),Y[2]])

        # Calcul du nouvel état par RK4
        Y_next,t = RK4_spatiotemp_base(f,Y,t,xi,h)

        # Mise à jour de l'état global
        Y = Y_next

    return Y_approx_l, t
    
#=========================================
# Adam-Bashforth ordre 3
#=========================================

def AB3_spatiotemp_base(f, Y_init,xi, h):
    """
    Résolution temporelle du système couplé par la méthode Adams-Bashforth d'ordre trois (AB3),
    jusqu'à un temps max d'étude

    Paramètres
    ----------
    f : function                > Fonction décrivant les dérivées temporelles du système couplé.
    Y_init : list               > Conditions initiales des trois grandeurs :
    xi : ndarray, shape (N,)    > Grille spatiale normalisée.
    h : float                   > Pas d'intégration temporelle.

    Retour
    ------
    res : list > Liste contenant les états archivés pendant la simulation.
    t : float > Instant atteint à la fin de l'intégration.

    """
    # Construction des premiers états du système nécessaires pour le démarrage d'AB3.
    Y_rk, t = RK4_spatiotemp_boucle(f,Y_init,xi,h)

    # Extraction des trois états initiaux
    Y0, Y1, Y2 = Y_rk

    # Définition des instants correspondants
    t0, t1, t2 = 0*h, 1*h, 2*h

    ## Initialisation des dérivées
    # F0
    F0_rho = f[0](t0, Y0,xi)
    F0_v = f[1](t0, Y0,xi)
    F0_R = f[2](t0, Y0)

    # F1
    F1_rho = f[0](t1, Y1,xi)
    F1_v = f[1](t1, Y1,xi)
    F1_R = f[2](t1, Y1)

    # F2
    F2_rho = f[0](t2, Y2,xi)
    F2_v = f[1](t2, Y2,xi)
    F2_R = f[2](t2, Y2)

    # L'intégration d'AB3 commence à l'ordre 2
    Y = [Y2[0].copy(), Y2[1].copy(), Y2[2].copy()]

    # Instant initial de l'intégration AB3
    t = 2*h

    # Compteur des itérations AB3
    n = 0

    # Permet de voir si la simulation fonctionne ou pas
    print(np.max(np.abs(F0_v)))
    print(np.max(np.abs(F1_v)))
    print(np.max(np.abs(F2_v)))

    ## Initialisation de l'archivage
    # Conservation des trois états obtenus par RK4
    res = [Y0,Y1,Y2]

    # Récupération de nos valeurs - démarrage
    print(f'--- Début de la simulation ---')

    # La boucle se poursuit jusqu'au temps maximal de simulation, en unité de code
    while t < t_num :
        # Affichage de déroulement de la simulation 
        if n%100000 == 0 :
            print(f"Temps de simulation virtuelle t = {t} s et nombre d'itération à {n}")

        # Application d'AB3 aux trois grandeurs du système pour l'état suivant
        Y_next_rho = Y[0] + h*(23*F2_rho - 16*F1_rho + 5*F0_rho)/12
        Y_next_v = Y[1] + h*(23*F2_v - 16*F1_v + 5*F0_v)/12
        Y_next_R = Y[2] + h*(23*F2_R - 16*F1_R + 5*F0_R)/12

        # Reconstruction de l'état global
        Y_next = [Y_next_rho, Y_next_v, Y_next_R]

        res.append([Y_next_rho.copy(), Y_next_v.copy(), Y_next_R.copy()]) # tabs copiés afin d'éviter la perturbation des états suivants

        # Calcul de l'instant suivant
        t_next = t + h

        # Mise à jour du compteur
        n += 1

        # Décalage des dérivées pour le fonctionnement d'AB3 (selon sa définition d'étude)
        F0_rho, F0_v, F0_R = F1_rho, F1_v, F1_R
        F1_rho, F1_v, F1_R= F2_rho, F2_v, F2_R
        F2_rho, F2_v, F2_R= f[0](t_next, Y_next,xi), f[1](t_next, Y_next,xi), f[2](t_next, Y_next)

        # Nouvel état de référence pour le suivant
        Y, t = Y_next, t_next

    # Affichage de l'instant final virtuel et du nombre total d'itérations AB3 effectuées.
    print(f"-- Temps de simulation virtuelle final t = {t} s et nombre d'itération finale à {n} --")

    return res, t   

#=========================================
# Étude du système
#=========================================

if __name__ == "__main__":

    #============================================================
    # Aspect important sur les grandeurs numériques et physiques
    #=============================================================

    # Les grandeurs physiques sont exprimées dans le Système international (SI).
    # Elles servent à construire les unités de référence utilisées pour adimensionner les équations.
    #
    # Une grandeur physique X_phys est représentée numériquement par :
    # X_num = X_phys / X_ref
    #
    # La grandeur X_num est donc sans dimension. (unité de code)
    #
    # Les grandeurs de référence permettent ensuite de retrouver les valeurs physiques (voir programme Affichage):
    # X_phys = X_num * X_ref

    ## Constantes physiques générales ## 
    c = 3e8             # m.s-1 - vitesse de la lumière
    gamma = 2           # Exposant polytropique, correspondant à n = 1
    Ms = 1.98e30        # kg - masse du Soleil
    M_ns_moy = 1.4*Ms   # kg - masse stellaire caractéristique

    #================================================
    # Grandeurs de référence physique et numérique
    #================================================
    
    ## Densité
    # rho_phys =        # Grandeur physique étudiée
    rho0_ref = 1.66e17  # kg.m^-3 - densité de référence
    rho0 = 1            # Facteur de référence dans les équations adimensionnées

    # Conversion en unité de code :
    # rho_num = rho_phys/rho0_ref

    ## Vitesse
    # v_phys =  # Grandeur physique étudiée
    v0_ref = c  # m.s-1 - vitesse de référence
    v0 = 1      # Facteur de référence dans les équations adimensionnées

    # Conversion en unité de code :
    # v_num = v_phys/v0_ref

    ## Rayon
    # R_phys =      # Grandeur physique étudiée
    R0_ref = 10e3   # m - rayon de référence
    R0 = 1          # Facteur de référence dans les équations adimensionnées

    # Conversion en unité de code :
    # R_num = R_phys/R0_ref

    ## Potentiel gravitationnel
    # U_phys =
    U0_ref = v0_ref**2  # Même dimension que v**2
    U0 = 1              # Facteur de référence dans les équations adimensionnées

    # Unité de code :
    # U_num = U_phys/U0_ref

    ## Temps 
    t_phys_max = 12e-3  # s - Durée physique maximale de la simulation
    t0_ref = 33e-6      # R0_ref/v0_ref | s - temps de référence
    t0 = 1              # Facteur de référence dans les équations adimensionnées

    # Conversion en unité de code
    t_num = t_phys_max/t0_ref

    #=========================================
    # Paramètres physiques adimensionnés
    #=========================================

    K_phys = 4.5e-3 # m5.kg^-1.s^-2 - Constante polytropique
    K_num = K_phys / (v0_ref**2/rho0_ref)

    G_phys = 6.67e-11 # m3.kg^-1.s^-2 - Constante gravitationnelle
    G_num = G_phys / (1/(rho0_ref*t0_ref**2))

    rho_c_phys = 1.9891e18 # kg/m-3 - Densité centrale physique du modèle
    rho_c_num = rho_c_phys/rho0_ref

    # Paramètre temporel et géométrique
    r0_num = np.sqrt((np.pi*K_num)/(2*G_num)) # Rayon d'équilibre du modèle polytropique | unité de code

    #=========================================
    # Résolutions spatiales et temporelles
    #=========================================

    ## Amplitude pour la vitesse initiales 
    # A_values = [0.0005, 0.0001, 0.001, 0.005,0.01]
    A_values = [0.0001]

    ## Spatiales
    N = [10,20,30,33,40] # Nombre de points de grille
    # N = [33]

    # Construction des grilles de Tchebychev
    Xi = [np.cos(np.pi*np.arange(n)/(n-1)) for n in N]

    # Indices associés aux différentes résolutions
    ii = np.arange(0,len(N),1)

    ## Temporelles
    H = [0.01, 0.005, 0.002, 0.001,0.0005] # Liste des pas temporels étudiés en unités de code.
    # H = [0.001]

    #============================================
    # Mise en marche de la simulation numérique
    #============================================

    start_tot = timer() # temps total de la simulation

    ## Résolution spatiale
    for a in A_values :
        print(f'--- Simulation pour A = {a} ---')

        for (xi,n) in zip(Xi,N):

            print(f"--- Simulation pour N = {n} ---")

            # Construction du rayon spatial associé à chaque point de la grille normalisée.
            r = xi*r0_num # coordonnée radiale initiale

            # Grandeur à l'état d'équilibre
            rho_eq_num = rho_c_num*np.sinc(r/r0_num)
            U0_eq_num = -2*K_num*rho_c_num*(1+np.sinc(r/r0_num))

            # Conditions initiales des grandeurs
            v_init = a*xi                       # 0  m.s-1
            rho_init = rho_eq_num
            R_init = r0_num # Rayon initial en unités de code

            # Configuration de l'étude
            perturbation = "avec"
            # approximation = "sans"

            # Conditions initiales (en unité de code) du système couplé
            rho_init_list = rho_init
            v_init_list = np.ones(n)*v_init              # np.ones(n)*(r/r0_num)*1e-4 > 1e-4 * xi avec A = 1e-4
            R_init_list = R_init

            # Construction de l'état global initial
            Y = [rho_init_list,v_init_list,R_init_list]

            # Fonction d'évolution des grandeurs d'études
            f = [F_global_continuite, F_global_euler, F_global_geometrique]

            # Matrice de dérivation dans l'espace des coefficients de Tchebychev.
            Dc = cheb_diff_matrix_coeff_space(n)


            ## Résolution temporelle
            for h in H:
                print(f'--- Début de simulation pour h = {h} --- ')

                # Obtention de nos grandeurs d'études
                res_grandeur,t = AB3_spatiotemp_base(f,Y,xi,h)

                # Extraction des grandeurs évolutives
                rho_evolution = np.array([Yg[0] for Yg in res_grandeur])
                v_evolution = np.array([Yg[1] for Yg in res_grandeur])
                R_evolution = np.array([Yg[2] for Yg in res_grandeur])

                # Nombre d'états effectivement archivés.
                nb_iteration = len(rho_evolution)

                # Plage temporelle pour l'archivage
                t_evolution = np.linspace(0,t,nb_iteration)

                #=========================
                # Archivage des grandeurs
                #=========================

                np.savez_compressed(f"Récupération des données d'études nouv {perturbation} perturbation, pour h = {h}, N = {n} et A = {a}.npz",
                            rho = rho_evolution,
                            v = v_evolution,
                            R = R_evolution,
                            t = t_evolution,
                            xi = xi,
                            )

                print()


    ## Fin de l'étude numérique
    end_tot = timer()

    t_min = int((end_tot-start_tot)//60)
    t_sec = int(((end_tot-start_tot)/60-t_min)*60)
    print(f'=== La totalité de la simulation a duré pendant {t_min} min et {t_sec} s ===') 

    #========================================================================
    # Représentation grahique sur un autre fichier (Affichage graphique.py)
    #========================================================================

    #========================================
    # Questions possibles
    #========================================

    
