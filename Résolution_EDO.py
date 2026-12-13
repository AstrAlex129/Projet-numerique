#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 15:51:06 2026

@author: skraburskia
"""

# Bibliothèque
import numpy as np 
import matplotlib.pyplot as plt
from timeit import default_timer as timer
from matplotlib.animation import FuncAnimation


#=========================================
# Equation Spatio-temporelle Méthode spectrale et Tchebychev
#=========================================

# On conserve les fonctions mais il faudra modifier leur structure interne 
# en remplaçant les dérivées spatiales par les polynômes de Tchebychev et 
# pour l'étude spatiale. Concernant l'étude temporelle on utilisera Crank-Nickolson 
# Ainsi que des méthodes spectrales. La convergence se fera plus rapidement que dans 
# le cas classique


#=========================================
# Construction des fonctions de Tchebychev
#=========================================

def cheb_diff_matrix(N):
    """Generate the Chebyshev Differentiation Matrix D_N on [-1, 1] (CGL points)."""
    if N == 1:
        return np.array([[0.0]])

    n = N - 1
    i = np.arange(n + 1)
    x = np.cos(
        np.pi * i / n
    )  # Modified: Changed to natural left-to-right layout (-1 to 1)

    c = np.ones(n + 1)
    c[0] = 2.0
    c[n] = 2.0

    D = np.zeros((N, N))

    for i_idx in range(N):
        for j_idx in range(N):
            if i_idx != j_idx:
                D[i_idx, j_idx] = (
                    (c[i_idx] / c[j_idx])
                    * ((-1) ** (i_idx + j_idx))
                    / (x[i_idx] - x[j_idx])
                )
            else:
                if (
                    i_idx == 0
                ):  # Modified: x = -1 is now at index 0, so the sign flips to negative
                    D[i_idx, j_idx] = (2.0 * n**2 + 1.0) / 6.0
                elif (
                    i_idx == n
                ):  # Modified: x = 1 is now at index n, so the sign flips to positive
                    D[i_idx, j_idx] = -(2.0 * n**2 + 1.0) / 6.0
                else:
                    D[i_idx, j_idx] = -x[i_idx] / (2.0 * (1.0 - x[i_idx] ** 2))

    return D


def cheb_transform(f): 
    """
    Compute Chebyshev coefficients (a_k) from grid values (f) at CGL points.
    Uses the Discrete Cosine Transform type I (DCT-I).
    """
    # avec flip
    f_flipped = f[::-1]  # Modified: Reverses left-to-right array to the standard layout expected by DCT-I
    N = f_flipped.size
    # sans le flip
    #N = f.size
    n = N - 1
    # DCT-I is proportional to the CGL transform
    a = np.fft.fft(np.concatenate([f_flipped, f_flipped[n - 1 : 0 : -1]]))[:N].real / n
    #a = np.fft.fft(np.concatenate([f, f[n - 1 : 0 : -1]]))[:N].real / n
    a[0] /= 2.0
    a[n] /= 2.0
    return a


def icheb_transform(a): 
    """
    Compute grid values (f) from Chebyshev coefficients (a_k).
    Uses the Inverse Discrete Cosine Transform type I (IDCT-I).
    """
    N = a.size
    n = N - 1
    c = a.copy()
    c[0] *= 2.0
    c[n] *= 2.0
    # IDCT-I is used for the inverse transform
    f = np.fft.ifft(np.concatenate([c, c[n - 1 : 0 : -1]])).real * n
    return f[:N][::-1]  # Modified: Reverses output back to match the left-to-right grid layout
    #return f[:N]

def cheb_spectral_division_by_x_cf(fx):
    N = fx.size

    # We know f is odd, so ideally a[even] ~ 0. We only use the odd ones.
    # g will be even, so its Cheb coefficients b[k] will be non-zero only for even k.
    b = np.zeros_like(fx)

    # Maximum even index in b (for g)
    # We only need up to the highest odd index of a.
    max_k = N - 1
    # highest odd index in a:
    max_odd = max_k if (max_k % 2 == 1) else max_k - 1
    # corresponding highest even index in b for g:
    max_even_for_g = max_odd + 1  # because x*T_{2m} produces T_{2m+1} and T_{2m-1}

    # Clip to array size
    max_even_for_g = min(max_even_for_g, N - 1)

    # We'll solve for even indices: b[0], b[2], b[4], ..., b[max_even_for_g]
    # From the relations:
    #   a_1 = b_0 + 0.5 b_2
    #   a_3 = 0.5 b_2 + 0.5 b_4
    #   a_5 = 0.5 b_4 + 0.5 b_6
    #   ...
    #
    # This is a simple forward recurrence if we start from the top (largest indices)
    # and work backwards. We'll set the last b_even = 2 * a_last_odd, then go down.

    # Work in terms of "even index" list:
    even_indices = np.arange(0, max_even_for_g + 1, 2)
    n_even = len(even_indices)

    if n_even == 0:
        # Degenerate case: no room to represent an even function; return zeros.
        return np.zeros_like(fx)

    # Start from the highest odd index a_j; its equation is:
    #   a_j = 0.5 * b_{j-1} + 0.5 * b_{j+1}
    # but there is no b_{j+1} (out of range), so we use the simplified boundary:
    #   a_j ≈ 0.5 * b_{j-1}  =>  b_{j-1} = 2 * a_j
    j_last = max_odd
    b[j_last - 1] = 2.0 * fx[j_last]

    # Now sweep down odd modes: for odd j = max_odd-2, ..., 3
    # using:
    #   a_j = 0.5 * b_{j-1} + 0.5 * b_{j+1}  =>  b_{j-1} = 2 * a_j - b_{j+1}
    for j in range(j_last - 2, 2, -2):
        b[j - 1] = 2.0 * fx[j] - b[j + 1]

    # Finally handle j = 1 (a_1 = b_0 + 0.5 b_2):
    if N > 2:
        b[0] = fx[1] - 0.5 * b[2]
    else:
        # If we only have T_0 and T_1, then f(x) = a_1 T_1, so g(x)=a_1 T_0
        b[0] = fx[1]

    return b


def cheb_spectral_division_by_x(fx):
    """
    Given values fx of an odd function f(x) on a Chebyshev grid on [-1,1],
    return values of g(x) = f(x)/x on the same grid using Chebyshev
    spectral operations only.

    Parameters
    ----------
    fx : array_like, shape (N,)
        Values of f(x) at the Chebyshev collocation points.
        f is assumed odd: f(-x) = -f(x), so f(0) = 0.
    cheb_transform : callable
        a = cheb_transform(fx), returns Chebyshev coefficients a_k
        such that f(x) = sum_{k=0}^{N-1} a_k T_k(x).
    icheb_transform : callable
        fx = icheb_transform(a), inverse transform from Chebyshev
        coefficients to grid values on the same Chebyshev grid.

    Returns
    -------
    gx : ndarray, shape (N,)
        Values of g(x) = f(x)/x on the same Chebyshev grid.
    """

    fx = np.asarray(fx)
    # 1. Chebyshev coefficients of f
    a = cheb_transform(fx)  # a[0..N-1]

    # 2. Division in coef space
    b = cheb_spectral_division_by_x_cf(a)

    # 3. Inverse transform: g(x) from Chebyshev coefficients b_k
    gx = icheb_transform(b)

    return gx


#=========================================
# Fonctions initiales
#=========================================

def F_spatiotemp_continuite_spec(rho, v, R, xi, t,D): 
    """ 
    Implémente la fonction totale de l'équation de continuité suite à la transition physique -> numérique.
    Permet de déterminer l'évolution de rho, via les méthodes spectrales

    Args : 
        rho (list) : Densité de l'étoile à neutron.
        v (list) : Vitesse d'oscillation (ou du déplacement interne).
        R (float) : Rayon évolutif physique de l'étoile à neutron.
        xi (list) : [Définition] représente r/R(t).
        t (list) : Temps d'étude.
        D (list[list]) : Matrice de dérivation
    
    Returns :
        list : (L) - L est l'expression numérique de la fonction destinées
    """    
    # Initialisation des tableaux
    S = np.zeros(len(rho)) # terme source de la fonction - initialisation 
    F = np.zeros(len(rho)) # terme principal de la fonction - initialisation
    L = np.zeros(len(rho)) # terme total souhaité - initialisation

    dRdt = F_geometrique_spec(v)

    ## Avec cheb
    # Obtention des termes tel que L = F + S 
    #S = (xi*rho)*(dRdt) - (2*v0*v)/(R)*cheb_spectral_division_by_x(rho) - (rho*v0)/R *icheb_transform(D@cheb_transform(v))
    #F = -(v*v0)/(R) * icheb_transform(D@cheb_transform(rho))

    ## Sans cheb
    S = (xi*rho)*(dRdt) - (2*v0*v)/(R)*cheb_spectral_division_by_x(rho) - (rho*v0)/R *D@v
    F = -(v*v0)/(R) * D@rho
    
    
    L = F + S

    return L

def F_spatiotemp_euler_spec(rho, v, R, xi, t, D): 
    """ 
    Implémente la fonction totale de l'équation d'Euler suite à la transition physique -> numérique.
    Permet de déterminer l'évolution de v, via les méthodes spectrales
    
    Args : 
        rho (list) : Densité de l'étoile à neutron.
        v (list) : Vitesse d'oscillation (ou du déplacement interne).
        R (float) : Rayon évolutif physique de l'étoile à neutron.
        xi (list) : [Définition] représente r/R(t).
        t (list) : Temps d'étude.
        D (list[list]) : Matrice de dérivation 
        
    Returns :
        list : (L) - L est l'expression numérique de la fonction destinées
    """     
    # Initialisation des tableaux
    S = np.zeros(len(v))    # terme source de la fonction - initialisation
    F = np.zeros(len(v))    # terme principal de la fonction - initialisation
    L = np.zeros(len(v))    # terme finale souhaité - initialisation

    dRdt = F_geometrique_spec(v)

    ## Avec cheb
    #T_press = -(gamma)/(v0*R)* icheb_transform(D@cheb_transform(rho)) * K_num *(rho*rho0)**(gamma-2)
    #T_grav = - 1/(v0*R)*icheb_transform(D@cheb_transform(U0_eq_num))

    # Obtention des termes tel que L = F + S 
    #S = T_press + T_grav + xi*v * (dRdt) 
    #F = -(v0*v)/(R)*icheb_transform(D@cheb_transform(v))

    ## Sans cheb
    T_press = -(gamma)/(v0*R)* D@rho * K_num *(rho*rho0)**(gamma-2)
    T_grav = - 1/(v0*R)*D@U0_eq_num

    # Obtention des termes tel que L = F + S 
    S = T_press + T_grav + xi*v * (dRdt) 
    F = -(v0*v)/(R)*D@v
    
    L = F + S

    return L

def F_geometrique_spec(v) : # correspond à la dernière valeur de v tel que v va être un float (revoir)
    """
    Implémente la fonction géométrique nécessaire pour l'obtention de R(t).

    Args :
        v (list) : vitesse d'oscillation

    Returns :
        float : (L) - dR/dt
    """

    L = v[-1] # v impaire, avec l'inversion des valeurs on a v[-1] en -xi, donc v[0] en xi 

    return L

def F_spatiotemp_poisson_spec(rho, R, U, D): # Faire plus tard. Pour l'instant U = U_eq
    """
    Implémente la fonction totale de Poisson suite à la transition physique -> numérique.
    Permet d'obtenir l'évolution de U.

    Args :
        rho (list) : Densité de l'étoile à neutron.
        R (list) : Rayon physique de l'étoile à neutron.
        U (list) : Potentiel associé
        D (list[list]) : Matrice de dérivation
     
    Returns :
        list : (L) - L est l'expression numérique de la fonction destinées
    """
    pass

#=========================================
# Fonction Globale
#=========================================

def F_global_euler(t, Y):
    """ 
    Fonction intermédiaire pour calculer la fonction globale d'Euler.

    Args :
        t (list) : Temps de simulation
        Y(list[list]) : Tableau contenant les valeurs d'études - initiales ou à un instant donné 
    
    Returns :
        function : (F_spatiotemp_euler) - Permet de calculer la fonction global et d'obtenir son return 
    """
    rho, v, R = Y
    return F_spatiotemp_euler_spec(rho, v, R, xi, t, D)

def F_global_continuite(t, Y):
    """ 
    Fonction intermédiaire pour calculer la fonction globale de continuité.
    
    Args :
        t (list) : Temps de simulation.
        Y(list[list]) : Tableau contenant les valeurs d'études - initiales ou à un instant donné.
        
    Returns :
        function : (F_spatiotemp_continuite) - Permet de calculer la fonction global et d'obtenir son return 
    """
    rho, v, R = Y 
    return F_spatiotemp_continuite_spec(rho, v, R, xi, t, D)

def F_global_geometrique(t,Y):
    """ 
    Fonction intermédiaire pour calculer la fonction globale géométrique.
        
    Args :
        t (list) : Temps de simulation
        Y(list[list]) : Tableau contenant les valeurs d'études - initiales ou à un instant donné
        R_prec (float) : Rayon instantannée du 'palier' précédent 
            
    Returns :
        function : (F_geometrique) - Permet de calculer la fonction global et d'obtenir son return 
    """
    _ , v , _ = Y
    return F_geometrique_spec(v)

def F_global_poisson(t, Y):
    """ 
    Fonction intermédiaire pour calculer la fonction globale géométrique.
            
    Args :
        t (list) : Temps de simulation
        Y(list[list]) : Tableau contenant les valeurs d'études - initiales ou à un instant donné
                
    Returns :
        func : (F_spatiotemp_poisson) - Permet de calculer la fonction global et d'obtenir son return 
    """
    pass

#===================================
# Résolution Temporelle
#===================================

#=========================================
# Initialisation Runge-Kutta 4
#=========================================

def RK4_spatiotemp_base(f,Y,t,h): # pour chaque grandeur (faire manuellement)
    """ 
    Evolution des différents paramètres via un algorithme RK4 d'une fonction vectorisée.
    Permet d'obtenir la valeur suivante, de chaque grandeur.

    Args :
        f (func) : Fonction associant la valeur étudiée souhaitée
        Y (list[list]) : Tableau contenant les valeurs d'études - initiales ou à un instant donné
        t (list) : Temps utilisé pour la simulation 
        h (float) : Pas de temps 
    
    Returns :
        tuples : (Y_next, t_next) - Y_next est le tableau des CI pour l'étape d'après de chaque grandeur, idem pour t_next 
    """
    ## Evolution simultanée
    # Expression manuelle de chaque constante selon chaque ordre.
    # Permet d'obtenir une étude simultannée via les équations couplées.
    
    # Etapes principales pour le RK4
    # Ordre 1
    k1_rho = f[0](t,Y)
    k1_v = f[1](t,Y)
    k1_R = f[2](t,Y)
    # k1_U = f[3](t,Y)

    # Ordre 2
    Y_temp_1 = [Y[0] + (h*k1_rho)/2, Y[1] + (h*k1_v)/2, Y[2] + (h*k1_R)/2]
    # Y_temp_1 = [Y[0] + (h*k1_rho)/2, Y[1] + (h*k1_v)/2, Y[2] + (h*k1_R)/2,Y[3] + (h*k1_U)/2 ]

    k2_rho = f[0](t+h/2,Y_temp_1)
    k2_v = f[1](t+h/2,Y_temp_1)
    k2_R = f[2](t+h/2,Y_temp_1)
    # k2_U = f[3](t+h/2,Y_temp_1)

    # Ordre 3
    Y_temp_2 = [Y[0] + (h*k2_rho)/2, Y[1] + (h*k2_v)/2, Y[2] + (h*k2_R)/2]
    # Y_temp_2 = [Y[0] + (h*k2_rho)/2, Y[1] + (h*k2_v)/2, Y[2] + (h*k2_R)/2, Y[3] + (h*k2_U)/2]

    k3_rho = f[0](t+h/2,Y_temp_2)
    k3_v = f[1](t+h/2,Y_temp_2)
    k3_R = f[2](t+h/2,Y_temp_2)
    # k3_U = f[3](t+h/2,Y_temp_2)

    # Ordre 4
    Y_temp_3 = [Y[0] + (h*k3_rho), Y[1] + (h*k3_v), Y[2] + (h*k3_R)]
    # Y_temp_3 = [Y[0] + (h*k3_rho), Y[1] + (h*k3_v), Y[2] + (h*k3_R),Y[3] + (h*k3_U)]
    

    k4_rho = f[0](t+h,Y_temp_3)
    k4_v = f[1](t+h,Y_temp_3)
    k4_R = f[2](t+h,Y_temp_3)
    # k4_U = f[3](t+h,Y_temp_3) 

    # Obtention de l'évolution couplé de chaque variable selon l'évolution
    Y_next_rho = Y[0] + (h/6)*(k1_rho +2*k2_rho+ 2*k3_rho + k4_rho)
    Y_next_v = Y[1] + (h/6)*(k1_v +2*k2_v+ 2*k3_v + k4_v)
    Y_next_R = Y[2] + (h/6)*(k1_R +2*k2_R+ 2*k3_R + k4_R)
    # Y_next_U = Y[3] + (h/6)*(k1_U +2*k2_U+ 2*k3_U + k4_U)

    Y_next = [Y_next_rho, Y_next_v, Y_next_R]
    # Y_next = [Y_next_rho, Y_next_v, Y_next_R, Y_next_U]
    t_next = t+h

    return Y_next, t_next ## revoir l'implémentation de Y et l'utilisation future de Y_next comportant trois Y. Dois-je utiliser chaque Y pour chaque grandeur ou le tout pour chaque ?

def RK4_spatiotemp_boucle(f, Y_init, h): # pour une grandeur 
    """ 
    Evolution des différents paramètres via un algorithme RK4 d'une fonction vectorisée.
    Permet d'obtenir les 3 premières valeurs, de chaque grandeur, selon le paramètre souhaité 
    
    Args :
        f (func) : Fonction associant la valeur étudiée souhaitée
        Y (list[list]) : Tableau contenant les valeurs d'études - initiales ou à un instant donné
        h (float) : Pas de temps 
        
    Returns :
        tuples : (Y_approx_l, t) - Y_approx_l est le tableau globale de chaque grandeur évolutive, t est le temps associé à la simulation 
    """
    Y_approx_l = [] # liste simple

    t = 0
    
    Y=Y_init.copy()
    
    for _ in range(3):
        Y_approx_l.append([Y[0].copy(),Y[1].copy(),Y[2]])  # ajouter chaque composante de variable individuellement mais pour "un seul" élément
        # Y_approx_l.append([Y[0].copy(),Y[1].copy(),Y[2],Y[3].copy()])
        Y_next,t = RK4_spatiotemp_base(f,Y,t,h)
        Y = Y_next
    
    return Y_approx_l, t 
    
#=========================================
# Adam-Bashforth ordre 3
#=========================================   
  
def AB3_spatiotemp_base(f, Y_init , h): # Pour une grandeur 
    """
    Evolution de chaque grandeur et obtention des valeurs souhaitées selon la fonction ou grandeur de référence (pour obtenir sa propre évolution)

    Args :
        f (func) : Fonction de référence.
        Y_init (list) : Liste des paramètres initiaux de référence.
        h (float) : Pas de temps.
        N (int) : Nombre d'itération de simulation

    Returns :
        list[list] : (res) - res est l'ensemble des valeurs de grandeurs obtenu pour l'étude d'une valeur de référence
    """  
    Y_rk, t = RK4_spatiotemp_boucle(f,Y_init,h)
    Y0, Y1, Y2 = Y_rk
    t0, t1, t2 = 0*h, 1*h, 2*h
    
    # Obtention des primaires
    #F0
    F0_rho = f[0](t0, Y0)
    F0_v = f[1](t0, Y0)
    F0_R = f[2](t0, Y0)
    # F0_U = f[3](t0, Y0)

    #F1
    F1_rho = f[0](t1, Y1)
    F1_v = f[1](t1, Y1)
    F1_R = f[2](t1, Y1)
    # F1_U = f[3](t1, Y1)

    #F2
    F2_rho = f[0](t2, Y2)
    F2_v = f[1](t2, Y2)
    F2_R = f[2](t2, Y2)
    # F2_U = f[3](t2, Y2)

    # Démarrage à n = 2, et paramètres 
    Y = [Y2[0].copy(), Y2[1].copy(), Y2[2].copy()]
    # Y = [Y2[0].copy(), Y2[1].copy(), Y2[2].copy(), Y2[3].copy()]
    t = 2*h
    n = 0

    #print(np.max(np.abs(F0_v)))
    #print(np.max(np.abs(F1_v)))
    #print(np.max(np.abs(F2_v)))

    res = [Y0,Y1,Y2] # evolution de la taille de la liste
    
    # Récupération des valeurs

    print(f'--- Début de la simulation ---')

    while t < t_num  : # choisir un N et un tmax =12ms pour un contrôle des deux valeurs indépendemment à convertir en unité de code via la variable initile choisie 

        if n%100000 == 0 :
            print(f"Temps de simulation virtuelle t = {t} s et nombre d'itération à {n}")

        Y_next_rho = Y[0] + h*(23*F2_rho - 16*F1_rho + 5*F0_rho)/12
        Y_next_v = Y[1] + h*(23*F2_v   - 16*F1_v   + 5*F0_v)/12
        Y_next_R = Y[2] + h*(23*F2_R   - 16*F1_R   + 5*F0_R)/12
        # Y_next_U = Y[3] + h*(23*F2_U   - 16*F1_U   + 5*F0_U)/12

        Y_next = [Y_next_rho, Y_next_v, Y_next_R]
        # Y_next = [Y_next_rho, Y_next_v, Y_next_R, Y_next_U]

        if n%1000 == 0 :
            res.append([Y_next_rho.copy(), Y_next_v.copy(), Y_next_R.copy()])
            # res.append([Y_next_rho.copy(), Y_next_v.copy(), Y_next_R.copy(),Y_next_U.copy()])

        t_next = t + h
        n += 1

        # mise à jour pour le prochain pas
        F0_rho, F0_v, F0_R = F1_rho, F1_v, F1_R
        F1_rho, F1_v, F1_R= F2_rho, F2_v, F2_R 
        F2_rho, F2_v, F2_R= f[0](t_next, Y_next), f[1](t_next, Y_next), f[2](t_next, Y_next)

        # F0_rho, F0_v, F0_R, F0_U = F1_rho, F1_v, F1_R, F1_U
        # F1_rho, F1_v, F1_R, F1_U = F2_rho, F2_v, F2_R, F2_U 
        # F2_rho, F2_v, F2_R, F2_U= f[0](t_next, Y_next), f[1](t_next, Y_next), f[2](t_next, Y_next),f[3](t_next, Y_next) 
        
        Y, t = Y_next, t_next

    print(f"Temps de simulation virtuelle final t = {t} s et nombre d'itération finale à {n}")
    
    return res, t   

#=========================================
# Mise en place des sphères représentatives
#=========================================

# def sphere_numerique(R_fixe):
#     """
#     Représentation d'une sphère fixe numérique (sans le plot ou avec, à voir) via les grandeurs utilisées.
#     Permet de mettre en évidence l'étude futur de l'oscillation.

#     Args :
#         R_fixe (float) : Rayon de la sphère fixe.
#         theta (list) : Paramètre descriptif (et non calculé) pour la création de la sphère [0,pi]
#         phi (list) : idem mais [0,2pi]

#     Returns :
#         tuple(float) : (x,y,z) - permet de fournir les éléments nécessaire pour la création de la sphère fixe (si pas de plot), ou de l'afficher directement. 
#     """
#     # Variable d'affichage initialisation [à voir si c'est utile]
#     x_tab_fixe = np.zeros(N)
#     y_tab_fixe = np.zeros(N)
#     z_tab_fixe = np.zeros(N)

#     # Variable d'affichage évolution
#     x_tab_fixe = R_fixe*np.sin(theta)*np.cos(phi)
#     y_tab_fixe = R_fixe*np.sin(theta)*np.sin(phi)
#     z_tab_fixe = R_fixe*np.cos(theta)

#     return (x_tab_fixe, y_tab_fixe, z_tab_fixe)

# def sphere_physique_osc(frame): # affichage de l'oscillation intégrée 
#     """
#     Permet de représenter l'évolution de la sphère physique en temps réel avec oscillation

#     Args :
#         R (list) : Rayon de la sphère au cours de l'évolution. Représentation itérative.
#         theta (list) : Paramètre descriptif (et non calculé) pour la création de la sphère [0,pi].
#         phi (list) : idem mais [0,2pi].

#     Returns :
#         plot : retourne directement l'oscillation animée
#     """
#     # Préparation Affichage
#     R_max = max(np.max(np.abs(x_fixe)),np.max(np.abs(y_fixe)),np.max(np.abs(z_fixe)))    
    
#     # Affichage des sphères fixe et mobile avec 'Réinitialisation' de l'affichage à chaque plot    
#     ax1.clear()

#     # Valeur occurence
#     R = R_evolution[frame]
#     R_affichage = (R_evolution[0]+ 1000*(R-R_evolution[0]))*R0_ref # afin d'amplifier l'affichage

#     x_osc = R_affichage*np.sin(theta)*np.cos(phi)
#     y_osc = R_affichage*np.sin(theta)*np.sin(phi)
#     z_osc = R_affichage*np.cos(theta)

#     # sphère fixe
#     ax1.plot_wireframe(x_fixe,y_fixe,z_fixe,color='green',alpha=0.1,label='sphère numérique - fixe')

#     # sphère oscillante
#     ax1.plot_wireframe(x_osc,y_osc,z_osc,color='orange',alpha=0.5,label="sphère physique - oscillante, affichage d'un facteur 1000")
    
#     # bornes fixes
#     ax1.set_xlim(-R_max*1.2, R_max*1.2)
#     ax1.set_ylim(-R_max*1.2, R_max*1.2)
#     ax1.set_zlim(-R_max*1.2, R_max*1.2)
    
#     # même rapport d'aspect
#     ax1.set_box_aspect([1,1,1])
    
#     ax1.set_title("Affichage des sphères numérique et physique de notre étoile à neutron")
    
#     ax1.set_xlabel("X (m)")
#     ax1.set_ylabel("Y (m)")
#     ax1.set_zlabel("Z (m)")
    
#     ax1.grid(True)
#     ax1.legend(loc='best')

#     return []
    

#=========================================
# Etude du système
#=========================================
    
if __name__ == "__main__" :
    
    ### Mise en place des variables d'études ###

    ## ========
    # Afin de pouvoir correspondre au changement de variable et d'obtenir 
    # une équation addimentionnée, il faut que v0, rho_0... valent tous 1
    # On souhaite que l'unité dépende de v0, rho_0...
    # c'est pourquoi on 'remplace' ces valeurs par 1 puisque grandeur barre = grandeur/grandeur_0
    # Dans tous les cas, les valeurs _0 seront simplifiées
    ## ========

    ### Différenciation entre valeur physique et valeur numérique utilisé pour le programme (utilisation en unité de code) ###

    ## Grandeurs independantes ## 
    c = 3e8                         # m.s-1         - vitesse de la lumière
    gamma = 2                       # 1             - [facteur à définir]
    Ms = 1.98e30                    # kg            - masse du soleil 
    M_ns_moy = 1.4*Ms               # kg            - masse moyenne de l'étoile à neutron suposée constante
    
    ### Valeur des grandeurs d'études ###

    ## rho ##
    # rho_phys =            # c'est la valeur que l'on veut étudier l'évolution   
    rho0_ref = 1.66e17      # kg.m^-3 densité du neutron paramètre de référence ? 
    rho0 = 1                # Dans les équations 
    # rho_num = rho_phys/rho0_ref # c'est la variable dans les équations, que l'on 'change' pour la variable d'étude. C'est pourquoi on 'enlève' les var0 (ou plutôt on les mets à 1)

    ## v ##
    # v_phys =              # c'est la valeur que l'on veut étudier l'évolution 
    v0_ref = c              # m.s-1, vitesse de la lumière dans le vide 
    v0 = 1                  # Dans les équations
    # v_num = v_phys/v0_ref

    ## R ##
    # R_phys =              # c'est la valeur que l'on veut étudier l'évolution 
    R0_ref = 10e3           # m, rayon de l'étoile à neutron
    R0 = 1                  # dans les équations 
    # R_num = R_phys/R0_ref 

    ## U ##
    # U_phys =
    # U0_ref =
    U0 = 1
    # U_num = U_phys/U0_ref

    ## t ##
    t_phys_max = 12e-3      # temps max d'étude en s 
    t0_ref = 33e-6          # R0_ref/v0_ref  
    t0 = 1
    t_num = t_phys_max/t0_ref

    ## Paramètre élémentaires ##
    dxi = 1e-6      # Pas de [grandeur]
    dt = 1e-3      # Pas de temps # penser à l'erreur |(m(t)-m(0))/m(0)|
    # Attention à la condition CFL c*(dt/dx) > cst 

    ### Grandeur numérique ###
    K_phys = 4.25e-3                     # m5.kg^-1.s^-2 - [facteur à défini] # convertir en unité de code
    K_num = K_phys / (v0_ref**2/rho0_ref) # unité de code, variable à utiliser dans les équations

    G_phys = 6.67e-11                    # m3.kg^-1.s^-2 - constante de gravitation # convertir en unité de code
    G_num = G_phys / (1/(rho0_ref*t0_ref**2)) # unité de code, variable à utiliser dans les équation
    
    rho_c_phys = 1.9891e18  # kg/m-3 - densité de l'étoile à neutron à l'équilibre                     
    rho_c_num = rho_c_phys/rho0_ref # conversion en unité de code, variable à utiliser dans le code 

    ## Itération ## 
    N = 33 # itération max 
    n_occ = int(t_phys_max/dt) # taille de la matrice finale # utiliser le reshape, mais avant recomprendre comme les données passe de 0 à une valeur au cours de la simulation
    
    ## xi ##
    xi = np.cos(np.pi*np.arange(N)/(N-1))
        
    # Grandeur numérique remplacement
    r0_num = np.sqrt((np.pi*K_num)/(2*G_num)) # m - rayon numérique initiale   r0 ou Req 
    r = xi*r0_num # R0 tester sa signification lors des runs

    ### Valeur à l'équilibre ### 
    rho_eq_num = rho_c_num*np.sinc(r/r0_num)
    U0_eq_num = -2*K_num*rho_c_num*(1+np.sinc(r/r0_num))

    ### Valeur initiale ###
    v_init = 0 # m.s-1
    rho_init = rho_eq_num
    R_init = r0_num # m 
    # U_init = # à modifier  

    ## différencier variable physique (rho0 = 1e17) et variable numérique (rho0 = 1)

    # Variables d'algorithme 
    h = dt # s durée donc cohérence avec l'oscillation des étoiles minutes, heures... ? 

    ## Initialisation des tableaux initiales
    perturbation = "avec"
    cheb = "sans"
    # approximation = "sans"

    rho_init_list = rho_init
    v_init_list = np.ones(N)*(r/r0_num)*1e-4
    R_init_list = R_init # float 
    # U_list_init = U_init

    

    Y = [rho_init_list,v_init_list,R_init_list] # ne pas utiliser de np.array si tous les éléments ne sont pas du même type ni de la même taille
    # Y = [rho_init_list,v_init_list,R_init_list, U_list_init]
    f = [F_global_continuite, F_global_euler, F_global_geometrique]
    # f = [F_global_continuite, F_global_euler, F_global_geometrique, F_global_poisson]

    # création des varaiblels dans un fichier, avec zeros ou ligne par liogne 

    ### Mise en place de l'étude ###

    ## Matrice de dérivation, méthode spectrale
    D = cheb_diff_matrix(N)

    ## Obtention des valeurs recherchées

    start = timer()
    res_grandeur,t = AB3_spatiotemp_base(f,Y,h)
    end = timer()

    print(f'La simulation a durée, en temps réel, {end-start} s')

    rho_evolution = np.array([Yg[0] for Yg in res_grandeur]) 
    v_evolution = np.array([Yg[1] for Yg in res_grandeur]) 
    R_evolution = np.array([Yg[2] for Yg in res_grandeur]) 
    # U_evolution = np.array([Yg[3] for Yg in res_grandeur])

    nb_iteration = len(rho_evolution)
    t_evolution = np.linspace(0,t*1e3,nb_iteration) # ms

    #========================================
    # Conservation des données (cf. Archives)
    #========================================

    np.savez_compressed(f"Récupération des données d'études {perturbation} perturbation {cheb} cheb.npz",
                rho = rho_evolution,
                v = v_evolution,
                R = R_evolution,
                t = t_evolution,
                xi = xi
                )
    
    # np.savez_compressed(f"Récupération des données d'études {perturbation} perturbation {cheb} cheb {approximation} approximation.npz",
    #          rho = rho_evolution,
    #          v = v_evolution,
    #          R = R_evolution,
    #          U = U_evolution,
    #          t = t_evolution,
    #          xi = xi
    #          )

    #========================================
    # Test Résolution Problème
    #========================================

    # En attente de test   

    #========================================
    # Représentation grahique sur un autre fichier (Affichage graphique.py)
    #========================================
    
    """

    # Variable repère sphérique
    theta = np.linspace(0,np.pi,N) # rad
    phi = np.linspace(0,2*np.pi,N) # rad
    phi, theta = np.meshgrid(phi, theta)

    valeurs_sph_fixes = sphere_numerique(R0_ref) # Coordonnées de la sphère fixe
    x_fixe, y_fixe, z_fixe = valeurs_sph_fixes[0], valeurs_sph_fixes[1], valeurs_sph_fixes[2]
        
    # Affichage

    fig = plt.figure(dpi=100, figsize=(7,8))
    ax1 = fig.add_subplot(111, projection='3d')

    oscillation = FuncAnimation(fig,sphere_physique_osc,frames=len(R_evolution),interval=30)
    
    # ax1.plot_wireframe(x_fixe,y_fixe,z_fixe,color='green',alpha=0.1,label='sphère numérique - fixe')
    # ax1.plot_wireframe(x_osc[-1],y_osc[-1],z_osc[-1],color='orange',alpha=0.5,label='sphère physique - oscillante')

    plt.show()

    #========================================
    # Affichage des différentes grandeurs calculées par rapport au temps
    #========================================
    # variables étudiées en unité de code, convertir en valeur réelle dans l'affichage

    t_tab = t_evolution*t0_ref

    #===================
    # Etude de rho
    #===================

    rho_centre = [rho[N//2]*rho0_ref for rho in rho_evolution]
    rho_surface = [rho[-1]*rho0_ref for rho in rho_evolution]
    rho_moyenne = [np.mean(rho*rho0_ref) for rho in rho_evolution]
    # rho_mat = np.array(rho_evolution)

    fig = plt.figure(dpi=100, figsize=(11,5))
    
    ax2_1 = fig.add_subplot()
    ax2_1.plot(t_tab,rho_centre,'-',color='red',label=r'$\rho(\xi=0,t)$')
    ax2_1.plot(t_tab,rho_surface,'-',color='blue',label=r'$\rho(\xi=1,t)$')
    ax2_1.plot(t_tab,rho_moyenne,'-',color='cyan',label=r'$\langle\rho\rangle(t)$')
    ax2_1.set_xlabel("temps $t$ en $ms$")
    ax2_1.set_ylabel(r"$\rho$ en $kg.m^{-3}$")
    ax2_1.legend(loc='best')
    ax2_1.grid(True)
    ax2_1.set_title(f"Evolution de rho au fil du temps \n lors de l'oscillation de l'étoile à neutron ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")
    
    plt.savefig(f"Etude de rho à l'équilibre, {perturbation} perturbation ({cheb} cheb) pour N = {nb_iteration}.pdf")   
    
    #===================
    # Etude de v
    #===================

    v_centre = [v[N//2]*c for v in v_evolution]
    v_surface = [v[-1]*c for v in v_evolution]
    v_moyenne = [np.mean(v*c) for v in v_evolution]

    fig = plt.figure(dpi=100, figsize=(11,5))
        
    ax3_1 = fig.add_subplot()
    ax3_1.plot(t_tab,np.array(v_centre)*1e-3,'-',color='red',label=r'$v(\xi=0,t)$')
    ax3_1.plot(t_tab,np.array(v_surface)*1e-3,'-',color='blue',label=r'$v(\xi=1,t)$')
    ax3_1.plot(t_tab,np.array(v_moyenne)*1e-3,'-',color='cyan',label=r'$\langle v\rangle(t)$')
    ax3_1.set_xlabel("temps $t$ en $ms$")
    ax3_1.set_ylabel("$v$ en $m.ms^{-1}$") # utile de la mettre en m.ms-1 ? 
    ax3_1.legend(loc='best')
    ax3_1.grid(True)
    ax3_1.set_title(f"Evolution de v au fil du temps \n lors de l'oscillation de l'étoile à neutron ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")
    plt.savefig(f"Etude de v à l'équilibre, {perturbation} perturbation ({cheb} cheb) pour N = {nb_iteration}.pdf")
    

    #===================
    # Etude de R
    #===================
    R_moyenne = [np.mean(R*R0_ref) for R in R_evolution]
    # R_mat = np.array(R_evolution)

    fig = plt.figure(dpi=100, figsize=(11,5))

    ax4 = fig.add_subplot()
    ax4.plot(t_tab, R_moyenne, '-', color = 'cyan', label = "$R(t)$")
    ax4.set_xlabel("temps $t$ en $ms$")
    ax4.set_ylabel("$R$ en $m$")
    ax4.legend(loc='best')
    ax4.grid(True)
    ax4.set_title(f"Evolution de R au fil du temps \n lors de l'oscillation de l'étoile à neutron ({perturbation} perturbation ({cheb} cheb), N={nb_iteration})")
    plt.savefig(f"Etude de R à l'équilibre, {perturbation} perturbation ({cheb} cheb) pour N = {nb_iteration}.pdf")

    #========================================
    # Etude de la fréquence du signal
    #========================================
    # Propagation du son dans l'étoile 
    #t_son_moy = np.sqrt(gamma*K_num*rho_moyenne**(gamma-1)*c**2)/R_moyenne
    #f_son_moy = 1/t_son_moy


    
    
    plt.tight_layout()
    plt.show()
    """

    #========================================
    # Questions possibles
    #========================================

    
