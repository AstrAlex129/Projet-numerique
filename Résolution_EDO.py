#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 15:51:06 2026

@author: skraburskia
"""

# Bibliothèque
import numpy as np 
import matplotlib.pyplot as plt

'''
#=========================================
# Equation Spatio-temporelle Hors méthode spectrale et Tchebychev
#=========================================

#=========================================
# Fonctions initiales
#=========================================

def F_spatiotemp_continuite(rho, w, R, xi, t): 
    """ 
    Implémente la fonction totale de l'équation de continuité suite à la transition physique -> numérique.
    Permet de déterminer l'évolution de rho.

    Args : 
        rho (list) : Densité de l'étoile à neutron.
        v (list) : Vitesse d'oscillation (ou du déplacement interne).
        w (list) : Paramètre numérique v(r,t)/r
        R (list) : Rayon évolutif physique de l'étoile à neutron.
        xi (list) : [Définition] représente r/R(t).
        t (list) : Temps d'étude.
    
    Returns :
        list : (L) - L est l'expression numérique de la fonction destinées
    """    
    # Initialisation des tableaux
    S = np.zeros(len(rho)) # terme source de la fonction - initialisation 
    F = np.zeros(len(rho)) # terme principal de la fonction - initialisation
    L = np.zeros(len(rho)) # terme total souhaité - initialisation

    ## Version v , xi ##
    # Obtention des termes tel que L = F + S 
    # S[1:-1] = xi[1:-1]*rho[1:-1]*((R[2:]-R[:-2])/(2*dt)) - (2*R0*rho[1:-1]*v[1:-1])/(xi[1:-1]*R[1:-1]*t0) - (rho[1:-1]*R0)/(t0*R[1:-1])*((v[2:]-v[:-2])/(2*dxi))
    # F[1:-1] = -(v[1:-1]*R0)/(t0*R[1:-1]) * (rho[2:]-rho[:-2])/(2*dxi)
    
    # L[1:-1] = F[1:-1] + S[1:-1]

    ## Version w , xi ## v0 = w0*r0 ? 
    S[1:-1] = -2*(rho[1:-1]*w[1:-1]*w0*R0)/xi[1:-1] + rho[1:-1]*(-w0*R0*(((w[2:]-w[:-2])/(2*dxi))*xi[1:-1]+w[1:-1])+xi[1:-1]*((R[2:]-R[:-2])/(2*dt)))
    F[1:-1] = -w[1:-1]*w0*R0*xi[1:-1]*((rho[2:]-rho[:-2])/(2*dxi))
    
    L[1:-1] = F[1:-1] + S[1:-1]

    return L

def F_spatiotemp_euler(rho, w, R, xi, t): 
    """ 
    Implémente la fonction totale de l'équation d'Euler suite à la transition physique -> numérique.
    Permet de déterminer l'évolution de v.
    
    Args : 
        rho (list) : Densité de l'étoile à neutron.
        v (list) : Vitesse d'oscillation (ou du déplacement interne).
        w (list) : Paramètre numérique v(r,t)/r
        R (list) : Rayon évolutif physique de l'étoile à neutron.
        xi (list) : [Définition] représente r/R(t).
        t (list) : Temps d'étude.
        
    Returns :
        list : (L) - L est l'expression numérique de la fonction destinées
    """     
    # Initialisation des tableaux
    S = np.zeros(len(w))    # terme source de la fonction - initialisation
    F = np.zeros(len(w))    # terme principal de la fonction - initialisation
    L = np.zeros(len(w))    # terme finale souhaité - initialisation

    ### Version v, xi ###
    
    # Obtention des termes tel que L = F + S 
    # S[1:-1] = -(gamma*K**2*(rho[1:-1]*rho0)**(gamma-1))/(rho[1:-1]*R[1:-1]) * ((rho[2:] - rho[:-2])/(2*dxi)) - (rho[1:-1]*rho0)/R[1:-1] *((U0_eq[2:] - U0_eq[:-2])/(2*dxi)) + (rho[1:-1]*rho0*R0*xi[1:-1]*v[1:-1])/t0 * ((R[2:] - R[:-2])/(2*dt)) 
    # F[1:-1] = -(rho[1:-1]*rho0*R0**2*v[1:-1])/(t0**2*R[1:-1])*((v[2:] - v[:-2])/(2*dxi))
    
    # L[1:-1] = (F[1:-1] + S[1:-1])*(rho[1:-1]*rho0*(R0/t0))

    ### Version w, xi ###
    S[1:-1] = -gamma/(xi[1:-1]*R[1:-1]**2*R0*w0)*K**2*(rho[1:-1]*rho0)**(gamma-2)*((rho[2:]-rho[:-2])/(2*dxi))-w[1:-1]**2*R0*w0 - 1/(xi[1:-1]*w0*R0*R[1:-1]**2)*((U0_eq[2:]-U0_eq[:-2])/(2*dxi)) + w[1:-1]*(xi[1:-1]-1/R[1:-1])*((R[2:]-R[:-2])/(2*dt))
    F[1:-1] = -w[1:-1]*R0*w0*xi[1:-1]*((w[2:]-w[:-2])/(2*dxi))

    L[1:-1] = F[1:-1] + S[1:-1]
    
    return L

def F_geometrique(w, xi, R) : # correspond à la dernière valeur de v tel que v va être un float
    """
    Implémente la fonction géométrique nécessaire pour l'obtention de R(t).

    Args :
        w (list) : [A définir] v/(xi*R) 
        xi (list) : idem
        R (list) : Rayon évolutif de l'étoile à neutron

    Returns :
        list : (L) - dR/dt
    """
    L = np.zeros(N)
    ## Version v ##
    # R_inst = R_prec + v_inst[-1]*dt

    ## Version w ##
    L[1:-1] = w[1:-1]*w0*xi[1:-1]*R[1:-1]*t0
    return L

def F_spatiotemp_poisson(rho, R, U): # Faire plus tard. Pour l'instant U = U_eq
    """
    Implémente la fonction totale de Poisson suite à la transition physique -> numérique.
    Permet d'obtenir l'évolution de U.

    Args :
        rho (list) : Densité de l'étoile à neutron.
        R (list) : Rayon physique de l'étoile à neutron.
        U (list) : Potentiel associé
     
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
    rho, w, R = Y
    return F_spatiotemp_euler(rho, w, R, xi, t)

def F_global_continuite(t, Y):
    """ 
    Fonction intermédiaire pour calculer la fonction globale de continuité.
    
    Args :
        t (list) : Temps de simulation.
        Y(list[list]) : Tableau contenant les valeurs d'études - initiales ou à un instant donné.
        
    Returns :
        function : (F_spatiotemp_continuite) - Permet de calculer la fonction global et d'obtenir son return 
    """
    rho, w, R = Y 
    return F_spatiotemp_continuite(rho, w, R, xi, t)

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
    _ , w , R = Y
    return F_geometrique(w, xi,R)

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

#=========================================
# Initialisation Runge-Kutta 3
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
    k1_w = f[1](t,Y)
    k1_R = f[2](t,Y)

    # Ordre 2
    Y_temp_1 = [Y[0] + (h*k1_rho)/2, Y[1] + (h*k1_w)/2, Y[2] + (h*k1_R)/2]
    # Y_temp_1 = [Y[0] + (h*k1_rho)/2, Y[1] + (h*k1_v)/2]  

    k2_rho = f[0](t+h/2,Y_temp_1)
    k2_w = f[1](t+h/2,Y_temp_1)
    k2_R = f[2](t+h/2,Y_temp_1)

    # Ordre 3
    Y_temp_2 = [Y[0] + (h*k2_rho)/2, Y[1] + (h*k2_w)/2, Y[2] + (h*k2_R)/2]
    # Y_temp_2 = [Y[0] + (h*k2_rho)/2, Y[1] + (h*k2_v)/2]

    k3_rho = f[0](t+h/2,Y_temp_2)
    k3_w = f[1](t+h/2,Y_temp_2)
    k3_R = f[2](t+h/2,Y_temp_2)

    # Ordre 4
    Y_temp_3 = [Y[0] + (h*k3_rho), Y[1] + (h*k3_w), Y[2] + (h*k3_R)]
    # Y_temp_3 = [Y[0] + (h*k3_rho), Y[1] + (h*k3_v)]

    k4_rho = f[0](t+h,Y_temp_3)
    k4_w = f[1](t+h,Y_temp_3)
    k4_R = f[2](t+h,Y_temp_3) 

    # Obtention de l'évolution couplé de chaque variable selon l'évolution
    Y_next_rho = Y[0] + (h/6)*(k1_rho +2*k2_rho+ 2*k3_rho + k4_rho)
    Y_next_w = Y[1] + (h/6)*(k1_w +2*k2_w+ 2*k3_w + k4_w)
    Y_next_R = Y[2] + (h/6)*(k1_R +2*k2_R+ 2*k3_R + k4_R)

    Y_next = [Y_next_rho, Y_next_w, Y_next_R]
    # Y_next = [Y_next_rho, Y_next_v]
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
        # Y_approx_l.append([Y[0].copy(),Y[1].copy()])
        Y_approx_l.append([Y[0].copy(),Y[1].copy(),Y[2].copy()]) # ajouter chaque composante de variable individuellement mais pour "un seul" élément
        Y_next,t = RK4_spatiotemp_base(f,Y,t,h)
        Y = Y_next
    
    return Y_approx_l, t 
    
#=========================================
# Adam-Bashforth ordre 3
#=========================================   
    
def AB3_spatiotemp_base(f, Y_init , h, N): # Pour une grandeur 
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
    F0_w = f[1](t0, Y0)
    F0_R = f[2](t0, Y0)

    #F1
    F1_rho = f[0](t1, Y1)
    F1_w = f[1](t1, Y1)
    F1_R = f[2](t1, Y1)

    #F2
    F2_rho = f[0](t2, Y2)
    F2_w = f[1](t2, Y2)
    F2_R = f[2](t2, Y2)

    # Démarrage à n = 2, et paramètres 
    Y = [Y2[0].copy(), Y2[1].copy(), Y2[2].copy()]
    # Y = [Y2[0].copy(), Y2[1].copy()]
    t = 2*h


    res = [Y0,Y1,Y2]
    
    # Récupération des valeurs | Problématique sur l'utilisation du temps (ou pas)
    for _ in range(2,N):
        Y_next_rho = Y[0] + h*(23*F2_rho - 16*F1_rho + 5*F0_rho)/12
        Y_next_w = Y[1] + h*(23*F2_w   - 16*F1_w   + 5*F0_w)/12
        Y_next_R = Y[2] + h*(23*F2_R   - 16*F1_R   + 5*F0_R)/12

        Y_next = [Y_next_rho, Y_next_w, Y_next_R]
        # Y_next = [Y_next_rho, Y_next_v]

        res.append([Y_next_rho.copy(), Y_next_w.copy(), Y_next_R.copy()])
        # res.append([Y_next_rho.copy(), Y_next_v.copy()])
        t_next = t + h

        # mise à jour pour le prochain pas
        F0_rho, F0_w, F0_R = F1_rho, F1_w, F1_R
        F1_rho, F1_w, F1_R= F2_rho, F2_w, F2_R 
        F2_rho, F2_w, F2_R= f[0](t_next, Y_next), f[1](t_next, Y_next), f[2](t_next, Y_next)

        # F0_rho, F0_v = F1_rho, F1_v
        # F1_rho, F1_v = F2_rho, F2_v 
        # F2_rho, F2_v = f[0](t_next, Y_next), f[1](t_next, Y_next)
        Y, t = Y_next, t_next
    
    return res, t

'''
#=========================================
# Mise en place des sphères représentatives
#=========================================

def sphere_numerique(R_fixe,theta,phi):
    """
    Représentation d'une sphère fixe numérique (sans le plot ou avec, à voir) via les grandeurs utilisées.
    Permet de mettre en évidence l'étude futur de l'oscillation.

    Args :
        R_fixe (float) : Rayon de la sphère fixe.
        theta (list) : Paramètre descriptif (et non calculé) pour la création de la sphère [0,pi]
        phi (list) : idem mais [0,2pi]

    Returns :
        tuple(float) : (x,y,z) - permet de fournir les éléments nécessaire pour la création de la sphère fixe (si pas de plot), ou de l'afficher directement. 
    """
    # Variable d'affichage initialisation [à voir si c'est utile]
    x_tab_fixe = np.zeros(N)
    y_tab_fixe = np.zeros(N)
    z_tab_fixe = np.zeros(N)

    # Variable d'affichage évolution
    x_tab_fixe = R_fixe*np.sin(theta)*np.cos(phi)
    y_tab_fixe = R_fixe*np.sin(theta)*np.sin(phi)
    z_tab_fixe = R_fixe*np.cos(theta)

    return (x_tab_fixe, y_tab_fixe, z_tab_fixe)

def sphere_physique(R,theta,phi):
    """
    Représentation d'une sphère oscillante physique (sans le plot ou avec, à voir) via les grandeurs utilisées.
    Permet de mettre en évidence l'étude futur de l'oscillation en 'temps réel'.

    Args :
        R (list) : Rayon de la sphère au cours de l'évolution. Représentation itérative.
        theta (list) : Paramètre descriptif (et non calculé) pour la création de la sphère [0,pi].
        phi (list) : idem mais [0,2pi].

    Returns :
        list : () - permet de fournir les éléments nécessaire pour la création de la sphère (si pas de plot), ou de l'afficher directement.
    """
    # Variable d'affichage initialisation [à voir si c'est utile]
    x_mat = np.zeros((N,N))
    y_mat = np.zeros((N,N))
    z_mat = np.zeros((N,N))

    # Variable d'affichage évolution 
    for n in range (N):
        x_mat[n,:] = R[n]*np.sin(theta)*np.cos(phi)
        y_mat[n,:] = R[n]*np.sin(theta)*np.sin(phi)
        z_mat[n,:] = R[n]*np.cos(theta)

        # ou 
        # x_mat[n,:] = R[n]*np.sin(theta[:])*np.cos(phi[:])
        # y_mat[n,:] = R[n]*np.sin(theta[:])*np.sin(phi[:])
        # z_mat[n,:] = R[n]*np.cos(theta[:])

    return (x_mat, y_mat, z_mat)

#=========================================
# Equation Spatio-temporelle Méthode spectrale et Tchebychev
#=========================================
 
# On conserve les fonctions mais il faudra modifier leur structure interne 
# en remplaçant les dérivées spatiales par les polynômes de Tchebychev et 
# pour l'étude spatiale. Concernant l'étude temporelle on utilisera Crank-Nickolson 
# Ainsi que des méthodes spectrales. La convergence se fera plus rapidement que dans 
# le cas classique


#=========================================
# Construction de la matice de Tchebychev
#=========================================

def cheb_mat(N): # vérifier la fonction avec une fonction connue avant de lancer le programme
    """ 
    Implémente la fonction totale de l'équation de continuité suite à la transition physique -> numérique.
    Permet de déterminer l'évolution de rho.
    
    Args : 
        N(int) : Nombre d'itération
        
    Returns :
        list[list] : (D) - D est la matrice de Tchebychev pour les dérivées spatiales
    """  
    # Initialisation de la matrice  
    D = np.zeros((N,N))

    # Création de la matrice
    ligne, colonne = D.shape
    c = np.ones(N)
    c[0] , c[-1] = 2, 2
    for i in range (ligne): # optimiser avec le slicing (plus tard)
        xi = np.cos(np.pi*i/N)
        for j in range (colonne):
            xj = np.cos(np.pi*j/N)
            if i != j :
                D[i,j] = (c[i]/c[j])*((-1)**(i+j)/(xi-xj))
            elif i == j and 1 <= i <= N-2:
                D[i,j] = - xi/(2*(1-xi**2))
            elif i==j and i==0 :
                D[i,j] = (2*N**2+1)/6
            else :
                D[i,j] = -(2*N**2+1)/6
    return D

#=========================================
# Fonctions initiales
#=========================================

def F_spatiotemp_continuite_spec(rho, w, R, xi, t): 
    """ 
    Implémente la fonction totale de l'équation de continuité suite à la transition physique -> numérique.
    Permet de déterminer l'évolution de rho.

    Args : 
        rho (list) : Densité de l'étoile à neutron.
        v (list) : Vitesse d'oscillation (ou du déplacement interne).
        w (list) : Paramètre numérique v(r,t)/r
        R (list) : Rayon évolutif physique de l'étoile à neutron.
        xi (list) : [Définition] représente r/R(t).
        t (list) : Temps d'étude.
    
    Returns :
        list : (L) - L est l'expression numérique de la fonction destinées
    """    
    # Initialisation des tableaux
    S = np.zeros(len(rho)) # terme source de la fonction - initialisation 
    F = np.zeros(len(rho)) # terme principal de la fonction - initialisation
    L = np.zeros(len(rho)) # terme total souhaité - initialisation

    ## Version w , xi ## v0 = w0*r0 ? 
    S[1:-1] = -2*(rho[1:-1]*w[1:-1]*w0*R0)/xi[1:-1] + rho[1:-1]*(-w0*R0*((D[1:-1,1:-1]@w[1:-1])*xi[1:-1]+w[1:-1])+xi[1:-1]*((R[2:]-R[:-2])/(2*dt)))
    F[1:-1] = -w[1:-1]*w0*R0*xi[1:-1]*(D[1:-1,1:-1]@rho[1:-1])
    
    L[1:-1] = F[1:-1] + S[1:-1]

    return L

def F_spatiotemp_euler_spec(rho, w, R, xi, t): 
    """ 
    Implémente la fonction totale de l'équation d'Euler suite à la transition physique -> numérique.
    Permet de déterminer l'évolution de v.
    
    Args : 
        rho (list) : Densité de l'étoile à neutron.
        v (list) : Vitesse d'oscillation (ou du déplacement interne).
        w (list) : Paramètre numérique v(r,t)/r
        R (list) : Rayon évolutif physique de l'étoile à neutron.
        xi (list) : [Définition] représente r/R(t).
        t (list) : Temps d'étude.
        
    Returns :
        list : (L) - L est l'expression numérique de la fonction destinées
    """     
    # Initialisation des tableaux
    S = np.zeros(len(w))    # terme source de la fonction - initialisation
    F = np.zeros(len(w))    # terme principal de la fonction - initialisation
    L = np.zeros(len(w))    # terme finale souhaité - initialisation

    ### Version v, xi ###
    
    # Obtention des termes tel que L = F + S 
    # S[1:-1] = -(gamma*K**2*(rho[1:-1]*rho0)**(gamma-1))/(rho[1:-1]*R[1:-1]) * ((rho[2:] - rho[:-2])/(2*dxi)) - (rho[1:-1]*rho0)/R[1:-1] *((U0_eq[2:] - U0_eq[:-2])/(2*dxi)) + (rho[1:-1]*rho0*R0*xi[1:-1]*v[1:-1])/t0 * ((R[2:] - R[:-2])/(2*dt)) 
    # F[1:-1] = -(rho[1:-1]*rho0*R0**2*v[1:-1])/(t0**2*R[1:-1])*((v[2:] - v[:-2])/(2*dxi))
    
    # L[1:-1] = (F[1:-1] + S[1:-1])*(rho[1:-1]*rho0*(R0/t0))

    ### Version w, xi ###
    S[1:-1] = -gamma/(xi[1:-1]*R[1:-1]**2*R0*w0)*K**2*(rho[1:-1]*rho0)**(gamma-2)*(D[1:-1,1:-1]@rho[1:-1])-w[1:-1]**2*R0*w0 - 1/(xi[1:-1]*w0*R0*R[1:-1]**2)*(D[1:-1,1:-1]@U0_eq[1:-1]) + w[1:-1]*(xi[1:-1]-1/R[1:-1])*((R[2:]-R[:-2])/(2*dt))
    F[1:-1] = -w[1:-1]*R0*w0*xi[1:-1]*(D[1:-1,1:-1]@w[1:-1])

    L[1:-1] = F[1:-1] + S[1:-1]
    
    return L

def F_geometrique(w, xi, R) : # correspond à la dernière valeur de v tel que v va être un float
    """
    Implémente la fonction géométrique nécessaire pour l'obtention de R(t).

    Args :
        w (list) : [A définir] v/(xi*R) 
        xi (list) : idem
        R (list) : Rayon évolutif de l'étoile à neutron

    Returns :
        list : (L) - dR/dt
    """
    L = np.zeros(N)
    ## Version v ##
    # R_inst = R_prec + v_inst[-1]*dt

    ## Version w ##
    L[1:-1] = w[1:-1]*w0*xi[1:-1]*R[1:-1]*t0
    return L

def F_spatiotemp_poisson(rho, R, U): # Faire plus tard. Pour l'instant U = U_eq
    """
    Implémente la fonction totale de Poisson suite à la transition physique -> numérique.
    Permet d'obtenir l'évolution de U.

    Args :
        rho (list) : Densité de l'étoile à neutron.
        R (list) : Rayon physique de l'étoile à neutron.
        U (list) : Potentiel associé
     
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
    rho, w, R = Y
    return F_spatiotemp_euler_spec(rho, w, R, xi, t)

def F_global_continuite(t, Y):
    """ 
    Fonction intermédiaire pour calculer la fonction globale de continuité.
    
    Args :
        t (list) : Temps de simulation.
        Y(list[list]) : Tableau contenant les valeurs d'études - initiales ou à un instant donné.
        
    Returns :
        function : (F_spatiotemp_continuite) - Permet de calculer la fonction global et d'obtenir son return 
    """
    rho, w, R = Y 
    return F_spatiotemp_continuite_spec(rho, w, R, xi, t)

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
    _ , w , R = Y
    return F_geometrique(w, xi,R)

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

def Crank_Nicolson(f,Y,epsilon = 1e-10): # attention, faire pour chaque grandeur
    t = h
    Y_n = Y

    res = [Y_n]

    for _ in range (N):

        Y_prec_rho = Y_n[0]
        Y_prec_w = Y_n[1]
        Y_prec_R = Y_n[2]

        f0_rho = f[0](t,Y_n)
        f0_w = f[1](t,Y_n)
        f0_R = f[2](t,Y_n)

        # Utilisation de Euler explicite
        Y_estim_rho = Y_prec_rho + dt*f0_rho 
        Y_estim_w = Y_prec_w + dt*f0_w
        Y_estim_R = Y_prec_R + dt*f0_R

        erreur = 1

        while erreur > epsilon :

            Y_estim = [Y_estim_rho, Y_estim_w, Y_estim_R]

            f_pred_rho = f[0](t + h,Y_estim)
            f_pred_w = f[1](t + h,Y_estim)
            f_pred_R = f[2](t + h,Y_estim)
            
            Y_corr_rho = Y_prec_rho + dt/2*(f0_rho + f_pred_rho)
            Y_corr_w = Y_prec_w + dt/2*(f0_w + f_pred_w)
            Y_corr_R = Y_prec_R + dt/2*(f0_R + f_pred_R)

            Y_corr = [Y_corr_rho, Y_corr_w, Y_corr_R]
            
            erreur = max(np.max(np.abs(Y_corr_rho-Y_estim_rho)),np.max(np.abs(Y_corr_w-Y_estim_w)),np.max(np.abs(Y_corr_R-Y_estim_R)))

            Y_estim_rho = Y_corr_rho
            Y_estim_w = Y_corr_w
            Y_estim_R = Y_corr_R

        Y_next = Y_corr

        Y_n = Y_next
        t += h

        res.append([Y_corr_rho.copy(), Y_corr_w.copy(), Y_corr_R.copy()])

    return res, t    
    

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
        
    # Grandeurs
    c = 3e8                         # m.s-1         - vitesse de la lumière
    gamma = 2                       # 1             - [facteur à définir]
    K = 4.25e-3                     # m5.kg^-1.s^-2 - [facteur à défini]
    G = 6.67e-11                    # m3.kg^-1.s^-2 - constante de gravitation
    Ms = 1.98e30                    # kg            - masse du soleil 
    M_ns_moy = 1.4*Ms               # kg            - masse moyenne de l'étoile à neutron suposée constante
    
    # Variables initiales
    v0 = c                      # m.s^-1        - vitesse initiale de l'oscillation
    rho0 = 1 # 1.66e17              # kg.m^-3       - densité initiale de l'étoile à neutron 
    # U0 = v0**2                    # m2^s-1        - Potentiel initial 
    R0 = 10e3                   # m             - rayon initial de l'étoile à neutron 
    t0 = R0/v0                      # s             - temps initial d'étude
    xi0 = 1/R0                      # à vérifier (m^-1) # initialiser correctement

    N = 1000 # Nb d'itération
    xi = np.linspace(0,1,N) # 1 
        
    # Paramètres élémentaires    
    dxi = 1e-6    # Pas de [Paramètre]
    dt = 1e-6     # Pas de temps

    # Grandeur numérique remplacement
    tau = np.random.uniform() # 1
    sigma = np.linspace(0,1,N) # non utilisé, conservation de xi puisque xi = sqrt(sigma)
    r = xi*R0

    # Variables à l'équilibre
    rho_c = 1.9891e18                                       # kg/m-3 - densité de l'étoile à neutron à l'équilibre                     
    r0 = np.sqrt((np.pi*K)/(2*G))                           # m - rayon numérique initiale    
    rho0_eq = rho_c*np.sinc(np.pi*(r/r0))
    U0_eq = -2*K*rho_c*(1+np.sinc(np.pi*(r/r0)))
    w0 = v0/r0 

    # Variables d'algorithme 
    h = tau*dt # durée donc cohérence avec l'oscillation des étoiles minutes, heures... ? 

    ## Initialisation des tableaux initiales
    rho0_list = rho0_eq
    w0_list = np.zeros(N) # pas de perturbation 
    R0_list = R0*np.ones(N)

    Y = np.array([rho0_list,w0_list,R0_list])
    f = [F_global_continuite, F_global_euler, F_global_geometrique]

    D = cheb_mat(N)

    ### Mise en place de l'étude ###

    ## Obtention des valeurs recherchées

    res_grandeur,t = Crank_Nicolson(f,Y)

    rho_evolution = [Yg[0] for Yg in res_grandeur] 
    w_evolution = [Yg[1] for Yg in res_grandeur] 
    R_evolution = [Yg[2] for Yg in res_grandeur] 

    # print(np.max(np.abs(F_spatiotemp_continuite(rho0_list, w0_list, R0_list, xi, 0))))
    # print(np.max(np.abs(F_spatiotemp_euler(rho0_list, w0_list, R0_list, xi, 0))))

    t_evolution = np.arange(0,t,N)

    ## Paramètre pour les sphères représentatives pour la représentation graphique
    
    
    # Variable repère sphérique
    theta = np.arange(0,np.pi,N) # rad
    phi = np.arange(0,2*np.pi,N) # rad
    # phi, theta = np.meshgrid(phi, theta)

    valeurs_sph_fixes = sphere_numerique(R0, theta, phi) # Coordonnées de la sphère fixe
    valeurs_sph_oscillantes = sphere_physique(R_evolution, theta, phi) # Coordonnées de la sphère oscillante 

    x_fixe, y_fixe, z_fixe = valeurs_sph_fixes[0], valeurs_sph_fixes[1], valeurs_sph_fixes[2]
    x_osc, y_osc, z_osc = valeurs_sph_oscillantes[0], valeurs_sph_oscillantes[1], valeurs_sph_oscillantes[2]

    ## Représentation graphique
    
    fig = plt.figure(dpi=100, figsize=(10,10))

    '''
    # Affichage des sphères fixe et mobile
    ax1 = fig.add_subplot(111, projection='3d')
    ax1.plot_wireframe(x_fixe, y_fixe, z_fixe, color='green', alpha=0.1, label = 'sphère numérique - fixe')
    ax1.plot_wireframe(x_osc, y_osc, z_osc, color='orange', alpha=0.1, label = 'sphère physique - oscillante')

    ax1.set_title("Affichage des sphères numérique et physique de notre étoile à neutron")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc='best')
    ax1.grid(True)
    '''
    # Affichage des différentes grandeurs calculées par rapport au temps
    ax2 = fig.add_subplot(1,3,1)
    ax2.plot(t_evolution, rho_evolution, '-', color = 'blue', label = "$rho (t)$")
    ax2.set_xlabel("temps $t$ en $s$")
    ax2.set_ylabel("$\\rho$ en $kg.m^{-3}$")
    ax2.legend(loc='best')
    ax2.grid(True)
    ax2.set_title("Evolution des grandeurs au fil du temps \n lors de l'oscillation de l'étoile à neutron")

    ax3 = fig.add_subplot(1,3,2)
    ax3.plot(t_evolution, w_evolution, '-', color = 'purple', label = "$w(t)$")
    ax3.set_xlabel("temps $t$ en $s$")
    ax3.set_ylabel("$w$ en $.s^{-1}$")
    ax3.legend(loc='best')
    ax3.grid(True)

    ax4 = fig.add_subplot(1,3,3)
    ax4.plot(t_evolution, R_evolution, '-', color = 'cyan', label = "$R(t)$")
    ax4.set_xlabel("temps $t$ en $s$")
    ax4.set_ylabel("$R$ en $m$")
    ax4.legend(loc='best')
    ax4.grid(True)

    

    # plt.tight_layout()
    # plt.show()
    
