# Bibliothèque
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.signal import find_peaks

#=========================================
# Fonctions spectrales utiles
#=========================================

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

def integrate_cheb(f, N):
    """
    Intégration numérique d'une fonction définie sur les points de collocation de Tchebychev.

    Paramètres
    ----------
    f : ndarray, shape (N,)     > Valeurs  s de la fonction à intégrer.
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

    # Contributions des polynômes d'ordre pair, les contributions impaires sont nulles sur [-1,1].
    for k in range(2, N, 2):
        integral += 2.0 * a[k] / (1.0 - k**2)

    return integral

def Masse(xi,rho,R):
    """
    Construction de l'intégrande utilisé pour calculer
    la masse totale de l'étoile.

    Paramètres
    ----------
    xi : ndarray, shape (N,)    > Coordonnées spatiales normalisées.
    rho : ndarray, shape (N,)   > Profil spatial de densité.
    R : float                   > Rayon stellaire à l'instant considéré.

    Retour
    ------
    ndarray, shape (N,) > Intégrande de la masse sur [-1,1].

    """
    return 2*np.pi*rho*R**3*xi**2

def erreur_masse(h, n):
    """
    Calcul de l'erreur relative de conservation de masse pour une simulation numérique donnée.
    Les grandeurs sont converties en unités physiques avant le calcul de la masse.

    Paramètres
    ----------
    h : float   > Pas temporel utilisé dans la simulation.
    n : int     > Nombre de points spatiaux de Tchebychev.

    Retour
    ------
    N : int             > Nombre de points spatiaux récupéré dans le fichier.
    t_data : ndarray    > Tableau des instants en secondes.
    M_err : ndarray     > Evolution temporelle de l'erreur relative de masse.
    M_err_moy : float   > Erreur relative moyenne sur la durée étudiée.
    M_err_max : float   > Erreur relative maximale sur la durée étudiée.

    """
    # Récupération des données
    fichier = (f"Récupération des données d'études nouv {perturbation} perturbation, pour h = {h} et N = {n}.npz")

    # Assimilation des données 
    with np.load(fichier) as data:
        rho_evolution_code = np.array(data["rho"])
        R_evolution_code = np.array(data["R"])
        t_evolution_code = np.array(data["t"])
        xi = np.array(data["xi"])

    # Conversion en unités physiques
    rho_data = rho_evolution_code * rho0_ref
    R_data = R_evolution_code * R0_ref
    t_data = t_evolution_code * t0_ref

    # Nombre de points spatiaux
    N = len(xi)

    # Nombre d'instants
    nt = len(t_data)

    # Évolution de la masse
    M = np.array([integrate_cheb(Masse(xi, rho_data[i], R_data[i]),N) for i in range(nt)])

    ## Paramètres permettent d'étudier la précision de la conservation de masse lorsque les paramètres de h et N sont modifiés.
    # Erreur relative
    M_err = np.abs((M - M[0]) / M[0])

    # Erreur moyenne
    M_err_moy = np.mean(M_err)

    # Erreur maximale
    M_err_max = np.max(M_err)

    return N, t_data, M_err, M_err_moy, M_err_max

#========================================
# Etude graphique des données archivées 
#========================================

if __name__ == "__main__" :

    #========================================
    # Grandeur nécessaires
    #========================================

    c = 3e8                         # m.s-1 - vitesse de la lumière
    gamma = 2                       # 1 - facteur polytropique

    rho0_ref = 1.66e17      # kg.m^-3 - densité du neutron paramètre de référence ? 
    v0_ref = c              # m.s-1 - vitesse de la lumière dans le vide 
    R0_ref = 10e3           # m - rayon de l'étoile à neutron
    t0_ref = 33e-6          # R0_ref/v0_ref  

    t_phys_max = 12e-3          # s - temps max d'étude
    t_num = t_phys_max/t0_ref   # unité de code

    K_phys = 4.5e-3                         # m5.kg^-1.s^-2 - constante polytropique
    K_num = K_phys / (v0_ref**2/rho0_ref)   # unité de code - variable à utiliser dans les équations

    G_phys = 6.67e-11                           # m3.kg^-1.s^-2 - constante de gravitation
    G_num = G_phys / (1/(rho0_ref*t0_ref**2))   # unité de code, variable à utiliser dans les équation

    rho_c_phys = 1.9891e18              # kg/m-3 - densité de l'étoile à neutron à l'équilibre                     
    rho_c_num = rho_c_phys/rho0_ref     # unité de code

    #========================================
    # Récupération des données propre
    #========================================

    perturbation = "avec"

    # Valeurs réellement utilisées dans tes simulations 
    h_values = [0.01, 0.005, 0.002, 0.001,0.0005] # s

    # Indices correspondant aux différentes grilles xi
    N_values = [10,20,30,33,40]

    # Valeurs des différentes amplitudes
    A_values = [0.0001, 0.0005, 0.005,0.01] 

    # Pas temporel conservé pour l'étude spatiale
    h_fixe = 0.001 

    # Indice de la grille conservée pour l'étude temporelle
    n_fixe = 33

    # Amplitude conservée pour l'étude des grandeurs 
    A_fixe = 0.0001

    # titre graphique répétitif
    titre_etude_A = f"(h = {h_fixe}, N = {n_fixe}, A = {A_values})"
    titre_etude = f"(h = {h_fixe}, N = {n_fixe}, A = {A_fixe})"

    #========================================
    # Convergence temporelle, fixation de N (v)
    #========================================

    # Étudier l'influence du pas temporel h sur la précision de la conservation de la masse stellaire.
    # L'erreur relative maximale est définie par : epsilon_M(h) = max_t |(M(t)-M(0))/M(0)|
    # Une diminution de cette erreur lorsque h diminue constitue un indicateur de convergence temporelle.

    # Initialisation du tableau des erreurs
    erreur_h = []

    # Récupération des erreurs de masse pour chaque valeur du pas temporel.
    # Archivage et calcule de la variation relative de masse.
    for h in h_values:
        N, t_data, M_err, M_err_moy, M_err_max = erreur_masse(h, n_fixe)
        erreur_h.append(M_err_max)

    erreur_h = np.array(erreur_h)
    h_array = np.array(h_values)


    # Sélection des valeurs strictement positives | Le logarithme n'est pas défini pour une valeur nulle ou négative.
    mask = (h_array > 0) & (erreur_h > 0) # nécessaire pour l'ajustement log-log

    # Détermination de l'ordre de convergence observé.
    # Si l'erreur suit une loi de puissance : epsilon_M(h) = C*h**p
    # alors : log10(epsilon_M) = p*log10(h) + log10(C)
    pente, origine = np.polyfit(np.log10(h_array[mask]),np.log10(erreur_h[mask]),1)

    ## Affichage
    fig = plt.figure(dpi = 100,figsize=(9, 5))
    ax = fig.add_subplot()

    # Une éventuelle loi de puissance apparaît sous la forme d'une droite.
    ax.loglog(h_array,erreur_h,"o-",label="Erreur maximale")
    ax.loglog(h_array[mask],10**origine * h_array[mask]**pente,"--",label=f"Ajustement : pente = {pente:.2f}")
    ax.set_xlabel("Pas temporel $h (s)$", fontsize= 14)
    ax.set_ylabel("Erreur relative maximale sur la masse", fontsize= 14)
    ax.set_title("Mise en avant de la convergence temporelle",fontsize= 15)
    ax.legend(loc='best')
    ax.grid(True, which = 'major', linewidth = 1)

    plt.savefig("Convergence temporelle.pdf")


    #======================================
    # Convergence spatiale, fixation de h (v)
    #======================================

    # Étudier l'influence du nombre de points spatiaux N sur la précision de la conservation de masse.
    # Cette étude permet d'évaluer l'efficacité de la discrétisation spectrale de Tchebychev.

    # Initialisation des tableaux
    N_list = []
    erreur_N = []

    # Calcul de l'erreur de conservation de masse pour chaque résolution spatiale.
    for n in N_values:
        N, t_data, M_err, M_err_moy, M_err_max = erreur_masse(h_fixe, n)

        N_list.append(N)
        erreur_N.append(M_err_max)

    N_array = np.array(N_list)
    erreur_N = np.array(erreur_N)


    # Classement des résultats par nombre croissant de points spatiaux.
    indices = np.argsort(N_array) # reliure des points dans l'ordre de leur étude

    N_array = N_array[indices]
    erreur_N = erreur_N[indices]

    ## Affichage
    fig_ = plt.figure(dpi = 100,figsize=(9, 5))
    ax_ = fig_.add_subplot()

    # Représentation semi-logarithmique.
    # Si l'erreur suit approximativement : epsilon_M(N) = C*exp(-alpha*N)
    # alors son logarithme varie linéairement avec N.
    # Une décroissance rapide est recherchée,suivie éventuellement d'un plancher numérique.
    ax_.semilogy(N_array,erreur_N,"o-",label="Erreur maximale")
    ax_.set_xlabel("Nombre de points spatiaux $N$", fontsize= 14)
    ax_.set_ylabel("Erreur relative maximale sur la masse", fontsize= 14)
    ax_.set_title("Convergence spatiale",fontsize= 15)
    ax_.grid(True, which="major")
    ax_.legend()

    plt.savefig("Convergence spaciale.pdf")

    #==============================================
    # Préparation pour la représentation graphique
    #==============================================
    # Mise en place de boucle pour chaque représentation avec la comparaison entre les différentes amplitudes

    # Récupération des grandeurs sans perturbation
    fichier = f"Récupération des données d'études nouv sans perturbation, pour h = {h_fixe}, N = {n_fixe} et A = 0.npz"
    
    with np.load(fichier) as data:
        rho_evolution_code = np.array(data["rho"])
        v_evolution_code = np.array(data["v"])
        R_evolution_code = np.array(data["R"])
        t_evolution_code = np.array(data["t"])
        xi = np.array(data["xi"])

    # Conversion en unités physiques
    rho = rho_evolution_code*rho0_ref
    v = v_evolution_code*c
    R = R_evolution_code*R0_ref
    t = t_evolution_code*t0_ref

    # Récupération des valeurs archivées selon les différentes valeurs de A dans un dictionnaire avec perturbation
    resultats_listA = []

    for A in A_values :
        fichier = f"Récupération des données d'études nouv {perturbation} perturbation, pour h = {h_fixe}, N = {n_fixe} et A = {A}.npz"

        with np.load(fichier) as data:
            rho_evolution_code = np.array(data["rho"])
            v_evolution_code = np.array(data["v"])
            R_evolution_code = np.array(data["R"])
            t_evolution_code = np.array(data["t"])
            xi = np.array(data["xi"])

        # Conversion en unités physiques
        rho_data = rho_evolution_code*rho0_ref
        v_data = v_evolution_code*c
        R_data = R_evolution_code*R0_ref
        t_data = t_evolution_code*t0_ref

        # Conservation des résultats
        resultats_listA.append({"A": A,"rho": rho_data,"v": v_data,"R": R_data,"t" : t_data,"xi": xi})

    t_data_listA = [resultats_listA[i]["t"] for i in range(len(A_values))]
    t_data = resultats_listA[A_values.index(A_fixe)]["t"]

    nt = len(resultats_listA[0]["rho"])

    ## Données déterminées via la récupération ##
    # Unité de code
    r0_num = np.sqrt((np.pi*K_num)/(2*G_num))
    r = xi*r0_num 
    rho_eq_num = rho_c_num*np.sinc(r/r0_num)

    # Physique
    r0_phys = np.sqrt((np.pi*K_phys)/(2*G_phys))
    r_phys = xi*r0_phys 
    rho_eq_phys = rho_c_phys*np.sinc(r_phys/r0_phys)

    #=====================================================
    # Mise en place des différentes grandeurs nécessaires
    #=====================================================

    #-----------
    # rho(xi,t) 
    #-----------

    # Étudier la réponse de la densité stellaire à une perturbation initiale et caractériser les oscillations radiales.

    # le profil de rho(xi,t) permet d'étudier :
    # - le comportement du cœur ;
    # - la structure spatiale des perturbations ;
    # - leur évolution temporelle ;
    # - leur amplitude relative.
    
    rho_centre_listA = [resultats_listA[i]["rho"][:,n_fixe//2] for i in range(len(A_values))]                      # Densité centrale 
    rho_centre = resultats_listA[A_values.index(A_fixe)]["rho"][:,n_fixe//2]
    rhocentre = rho[:,n_fixe//2]
                                             
    rho_surface_listA = [resultats_listA[i]["rho"][:,-1] for i in range(len(A_values))]                            # Densité à la surface 
    rho_surface = resultats_listA[A_values.index(A_fixe)]["rho"][:,-1]
    
    rho_moy_listA = [np.mean(resultats_listA[i]["rho"][j]) for i in range(len(A_values)) for j in range(nt)]       # Moyenne des valeurs de densité à chaque instant
    rho_moy = [np.mean(resultats_listA[A_values.index(A_fixe)]["rho"][j]) for j in range(nt)]
    
    rho_mat_listA = [resultats_listA[i]["rho"] for i in range(len(A_values))]                                      # Tableau complet des profils spatio-temporels.
    rho_mat = resultats_listA[A_values.index(A_fixe)]["rho"]

    #---------
    # v(xi,t) 
    #---------

    # Étudier les mouvements radiaux de la matière à l'intérieur de l'étoile à neutrons.
    
    # Le champ de vitesse v(xi,t) permet de caractériser :
    # - le sens du déplacement de la matière ;
    # - l'alternance entre expansion et contraction ;
    # - la répartition spatiale des mouvements ;
    # - les éventuels déphasages entre les couches stellaires ;
    # - l'amplitude des oscillations radiales.
    
    v_centre_listA = [resultats_listA[i]["v"][:,n_fixe//2] for i in range(len(A_values))]                     # Vitesse au centre de l'étoile.
    v_centre = resultats_listA[A_values.index(A_fixe)]["v"][:,n_fixe//2]
        
    v_surface_listA = [resultats_listA[i]["v"][:,0] for i in range(len(A_values))]                            # Vitesse radiale à la surface physique de l'étoile.
    v_surface = resultats_listA[A_values.index(A_fixe)]["v"][:,1]
    vsurface = v[:,1]
        
    v_moy_listA = [np.mean(resultats_listA[i]["v"][j]) for i in range(len(A_values)) for j in range(nt)]       # Moyenne des valeurs  s de vitesse à chaque instant.
    v_moy = [np.mean(resultats_listA[A_values.index(A_fixe)]["v"][j]) for j in range(nt)]
        
    v_mat_listA = [resultats_listA[i]["v"] for i in range(len(A_values))]                                      # Tableau complet des vitesses spatio-temporelles.
    v_mat = resultats_listA[A_values.index(A_fixe)]["v"]

    #------
    # R(t) 
    #------

    # Etudier l'évolution temporelle du rayon de l'étoile afin de caractériser ses oscillations radiales globales.
        
    # L'étude de R(t) permet :
    # - de visualiser les phases d'expansion et de contraction ;
    # - de mesurer l'amplitude des variations du rayon ;
    # - d'étudier la périodicité des oscillations ;
    # - de rechercher une éventuelle dérive temporelle ;
    # - de comparer les oscillations globales avec les variations de densité centrale.
    
    R_mat_listA = [resultats_listA[i]["R"] for i in range(len(A_values))] # Tableau complet des rayons de l'étoile
    R_mat = resultats_listA[A_values.index(A_fixe)]["R"]

    #=========================================
    # Conservation de la masse
    #=========================================

    # Calcul de la masse totale à chaque instant
    M = np.array([integrate_cheb(Masse(xi, rho_mat[i], R_mat[i]),n_fixe)for i in range(nt)])

    # Erreur relative par rapport à la masse initiale
    M_err = np.abs((M - M[0]) / M[0])

    # Erreur relative moyenne
    M_err_moy = np.mean(M_err)

    # Erreur relative maximale
    M_err_max = np.max(M_err)

    ## Affichage
    fig = plt.figure(dpi=100, figsize=(11,5))
    ax = fig.add_subplot()

    ax.plot(t_data*1e3,M_err,color='blue',label=r'$M_{err}(t)$')
    ax.axhline(M_err_moy,color='red',linestyle='--',label=fr'$M_{{err,moy}} = {M_err_moy:.3e}$')
    ax.set_xlabel("Temps $t$ en ms", fontsize = 14)
    ax.set_ylabel("Erreur relative sur la masse", fontsize = 14)
    ax.set_title(f"Conservation de la masse\n{titre_etude}",fontsize= 15)
    ax.legend(loc='best', shadow = True)
    ax.grid(True)

    plt.savefig("Conservation de la masse.pdf")

    plt.tight_layout()

    #================================================
    # Evolution temporelle de nos grandeurs d'études (v)
    #================================================

    #------- Pour différentes Amplitudes -------#

    #-----------
    # rho(xi,t) (v) 
    #-----------

    # Observer la réponse du coeur de l'étoile au cours des oscillations radiales.
    # Une augmentation de la densité centrale par rapport à sa valeur initiale indique une compression du coeur.
    # Une diminution indique un gonflement du coeur.

    # Ce graphique permet notamment d'étudier :
    # - la périodicité des oscillations ;
    # - leurs amplitudes ;
    # - les phases de compression et de dilatation ;
    # - l'éventuelle croissance ou décroissance des variations.

    ## Affichage 
    fig1_1A = plt.figure(dpi=100, figsize=(11,5)) 

    legend = [Patch(facecolor = 'cyan', label = 'Sur-pression'), Patch(facecolor='red', label = 'Sous-pression')] 
                                
    for a in A_values : 
        mask = rho_centre_listA[A_values.index(a)][0]

        ax1_1A = fig1_1A.add_subplot(len(A_values)//2,2,A_values.index(a)+1)

        ax1_1A.plot(t_data_listA[A_values.index(a)]*1e3,rho_centre_listA[A_values.index(a)],'-',color = 'black',alpha = 0.5,label=fr'$\rho(\xi=0,t), A = {a}$')
        ax1_1A.fill_between(t_data_listA[A_values.index(a)]*1e3,rho_centre_listA[A_values.index(a)],mask,where=(rho_centre_listA[A_values.index(a)]>mask),color = 'cyan', label = 'sur-pression',alpha = 0.7, interpolate=True)
        ax1_1A.fill_between(t_data_listA[A_values.index(a)]*1e3,rho_centre_listA[A_values.index(a)],mask,where=(rho_centre_listA[A_values.index(a)]<mask), color ='red', label = 'sous-pression',alpha = 0.7, interpolate = True)
        ax1_1A.legend(loc='best', shadow = True)
        ax1_1A.grid(True,linewidth = 0.5)
    
    fig1_1A.suptitle(f"Evolution de $\\rho(\\xi=0,t)$ selon différentes Amplitudes \n {titre_etude_A}", fontsize= 14)
    fig1_1A.supxlabel("temps $t$ en $ms$", fontsize= 14)
    fig1_1A.supylabel(r"$\rho$ en $kg.m^{-3}$", fontsize= 14)
    #fig1_1A.legend(handles=legend,loc=(0.36,0.83),fontsize=10,framealpha=0.9,ncol=2, shadow=True) 
     
    
    plt.savefig(f"Evolution de rho_centre à différentes Amplitudes.pdf")

    plt.tight_layout(rect = [0,0,1,0.95])

    #---------
    # v(xi,t) (v)
    #---------

    # Étudier le mouvement radial de la surface stellaire.]
    
    # v_surface > 0 : déplacement vers l'extérieur ;
    # v_surface < 0 : déplacement vers l'intérieur ;
    # v_surface = 0 : vitesse instantanée nulle.
    
    # Le changement de signe de la vitesse traduit l'alternance des mouvements d'expansion et de contraction de l'étoile.
    
    # Ce graphique permet :
    # - de visualiser la périodicité du mouvement ;
    # - de mesurer les amplitudes de vitesse ;
    # - de rechercher une évolution de ces amplitudes ;
    # - de comparer la vitesse avec la dérivée du rayon.

    ## Affichage
    fig1_2A = plt.figure(dpi=100, figsize=(11,5))

    legend1_2A = [Patch(facecolor = 'cyan', label = '$v > 0$ : Dilatation'), Patch(facecolor = 'red', label ='$v < 0$ : Contraction')]

    for a in A_values :

        ax1_2 = fig1_2A.add_subplot(len(A_values)//2,2,A_values.index(a)+1)

        ax1_2.plot(t_data_listA[A_values.index(a)]*1e3,v_surface_listA[A_values.index(a)]*1e-3,'-',color='black', alpha=0.5,label=fr'$v(\xi=1,t), A = {a}$')
        ax1_2.fill_between(t_data_listA[A_values.index(a)]*1e3,v_surface_listA[A_values.index(a)]*1e-3,0, where=(v_surface_listA[A_values.index(a)]>0),color='cyan', alpha = 0.6, interpolate = True)
        ax1_2.fill_between(t_data_listA[A_values.index(a)]*1e3,v_surface_listA[A_values.index(a)]*1e-3,0, where=(v_surface_listA[A_values.index(a)]<0), color = 'red',alpha = 0.6, interpolate = True)
        ax1_2.legend(loc='best', shadow = True)
        ax1_2.grid(True, linewidth = 0.5)
    
    fig1_2A.suptitle(f"Evolution de $v(\\xi = 1,t)$ selon différentes Amplitudes\n({titre_etude_A})",fontsize= 14)
    fig1_2A.supxlabel("temps $t$ en $ms$", fontsize= 14)
    fig1_2A.supylabel(r"$v$ en $km.s^{-1}$", fontsize= 14)
    fig1_2A.legend(handles = legend1_2A, loc = (0.36,0.83), fontsize = 10,framealpha = 0.9, ncol = 2, shadow = True)

    plt.savefig(f"Evolution de v(xi,t) selon différentes Amplitudes.pdf")

    plt.tight_layout(rect = [0,0,1,0.95])

    #------
    # R(t) (v) 
    #------

    # Représente directement les variations du rayon stellaire au cours de la simulation.
    
    # Le graphique permet de distinguer :
    # - une oscillation autour d'un rayon moyen ;
    # - une éventuelle augmentation ou diminution d'amplitude ;
    # - la présence possible de plusieurs composantes oscillatoires dans le signal.

    ## Affichage
    fig1_3A = plt.figure(dpi=100, figsize=(11,5))

    legend1_3A = [Patch(facecolor = 'cyan', label = "Dilatation", edgecolor= 'black'), Patch(facecolor = 'red', label = "Contraction")]
    
    for a in A_values :
        ax1_3A = fig1_3A.add_subplot(len(A_values)//2,2,A_values.index(a)+1)

        mask = R_mat_listA[A_values.index(a)][0]*1e-3

        ax1_3A.plot(t_data_listA[A_values.index(a)]*1e3, R_mat_listA[A_values.index(a)]*1e-3, '-', color = 'black', alpha = 0.5, label = f"$R(t), A = {a}$")
        ax1_3A.fill_between(t_data_listA[A_values.index(a)]*1e3,R_mat_listA[A_values.index(a)]*1e-3,mask,where=(R_mat_listA[A_values.index(a)]*1e-3>mask),color = 'cyan', alpha = 0.8, interpolate=True)
        ax1_3A.fill_between(t_data_listA[A_values.index(a)]*1e3,R_mat_listA[A_values.index(a)]*1e-3,mask,where=(R_mat_listA[A_values.index(a)]*1e-3<mask), color ='red', alpha = 0.8, interpolate = True)   
        ax1_3A.legend(loc='best', shadow = True)
        ax1_3A.grid(True, linewidth = 0.5)

    fig1_3A.suptitle(f"Evolution de $R(t)$ selon différentes Amplitudes \n {titre_etude_A}",fontsize= 14)
    fig1_3A.supxlabel("temps $t$ en $ms$", fontsize= 14)
    fig1_3A.supylabel("$R$ en $km$", fontsize= 14)
    fig1_3A.legend(handles = legend1_3A, loc = (0.37,0.83), fontsize = 10, framealpha = 0.9, ncol = 2, shadow = True)


    plt.savefig(f"Evolution de R(t) selon différentes Amplitudes.pdf")

    plt.tight_layout(rect=[0,0,1,0.95])
     

    #------- Pour une Amplitude (A_fixe) -------#

    #-----------
    # rho(xi,t) (v)
    #-----------

    ## Affichage 
    fig1 = plt.figure(dpi=100, figsize=(11,5))  
                         
    mask = rho_centre[0]
    
    ax1_1 = fig1.add_subplot()
    
    ax1_1.plot(t_data*1e3,rho_centre,'-',color = 'black',alpha = 0.5,label=fr'$\rho(\xi=0,t), A = {A_fixe}$')
    ax1_1.set_xlabel("temps $t$ en $ms$", fontsize= 14)
    ax1_1.set_ylabel(r"$\rho$ en $kg.m^{-3}$", fontsize= 14)
    ax1_1.fill_between(t_data*1e3,rho_centre,mask,where=(rho_centre>mask),color = 'red', alpha = 0.8, label = 'Contraction', interpolate=True)
    ax1_1.fill_between(t_data*1e3,rho_centre,mask,where=(rho_centre<mask), color ='cyan', alpha = 0.8, label = 'Dilatation', interpolate = True)
    ax1_1.grid(True)
    ax1_1.legend(loc='best', shadow = True)
    ax1_1.set_title(f"Evolution de $\\rho(\\xi = 0,t)$ \n {titre_etude}",fontsize= 15)

    plt.savefig(f"Evolution spatio-temporelle de rho.pdf")

    #---------
    # v(xi,t) (v)
    #---------

    ## Affichage 
    fig1_2 = plt.figure(dpi=100, figsize=(11,5)) 
    ax1_2 = fig1_2.add_subplot()
    
    ax1_2.plot(t_data*1e3,v_surface*1e-3,'-',color='black', alpha=0.5,label=fr'$v(\xi=1,t), A = {A_fixe}$')
    ax1_2.fill_between(t_data*1e3,v_surface*1e-3,0, where=(v_surface>0),color='cyan', alpha = 0.8, interpolate = True,label='dilatation')
    ax1_2.fill_between(t_data*1e3,v_surface*1e-3,0, where=(v_surface<0), color = 'red',alpha = 0.8, interpolate = True,label='contraction')
    ax1_2.set_xlabel("temps $t$ en $ms$", fontsize= 14)
    ax1_2.set_ylabel(r"$v$ en $km.s^{-1}$", fontsize= 14)
    ax1_2.legend(loc='best', shadow = True)
    ax1_2.set_title(f"Evolution de $v(\\xi=1,t)$ \n {titre_etude}",fontsize= 15)
    ax1_2.grid(True)

    plt.savefig(f"Evolution spatio-temporelle de v.pdf")

    #------
    # R(t) (v)
    #------

    ## Affichage
    fig1_3 = plt.figure(dpi=100, figsize=(11,5)) 
    ax1_3 = fig1_3.add_subplot()

    mask = R_mat[0]*1e-3
    
    ax1_3.plot(t_data*1e3, R_mat*1e-3, '-', color = 'black', alpha = 0.5, label = f"$R(t), A = {A_fixe}$")
    ax1_3.set_xlabel("temps $t$ en $ms$", fontsize= 14)
    ax1_3.set_ylabel("$R$ en $km$", fontsize= 14)
    ax1_3.fill_between(t_data*1e3,R_mat*1e-3,mask,where=(R_mat*1e-3>mask),color = 'cyan', alpha = 0.8, label = 'Dilatation', interpolate=True)
    ax1_3.fill_between(t_data*1e3,R_mat*1e-3,mask,where=(R_mat*1e-3<mask), color ='red', alpha = 0.8, label = 'Contraction', interpolate = True)   
    ax1_3.legend(loc='best', shadow = True)
    ax1_3.grid(True)
    ax1_3.set_title(f"Evolution de $R(t)$ \n {titre_etude}",fontsize= 15)
    
    plt.savefig(f"Evolution temporelle de R.pdf")

    plt.tight_layout()
     

    #==============================
    # Profils spatiaux-temporelles (v)
    #==============================

    #-----------
    # rho(xi,t) (v)
    #-----------

    # Étudier comment les perturbations de densité sont réparties à l'intérieur de l'étoile.
    # Contrairement à la densité totale, la perturbation permet de rendre visibles les faibles variations associées aux oscillations.
    
    # Cette représentation permet notamment :
    # - de localiser les zones de surdensité ;
    # - de localiser les zones de sous-densité ;
    # - d'observer les changements de signe ;
    # - d'examiner la structure spatiale des oscillations.

    # Calcul de la perturbation de densité
    delta_rho = rho_mat - rho_mat[0,:]

    # Définition de la période dominante via le doc / l'étude spectrale 
    t0 = t_data[0]
    T = 1/4670

    # Sélection des instants correspondant à différentes phases d'une période :
    temps_profil = [t0,t0 + T/4,t0 + T/2,t0 + 3*T/4,t0 + T]

    # Recherche des indices temporels les plus proches des instants sélectionnés
    T_ind = [np.argmin(np.abs(t_data - t)) for t in temps_profil]

    couleur = plt.cm.viridis(np.linspace(0, 1, len(T_ind))) # pour l'affichage

    ## Affichage
    fig2_1 = plt.figure(dpi=100, figsize=(11,5))
    ax2_1 = fig2_1.add_subplot()

    # Représentation des profils spatiaux pour les différents instants.
    for (t_i, colors) in zip(T_ind, couleur):

      # Profil de densité totale, conservé comme alternative car précise uniquement la variation proche de l'équilibre donc pas d'observation concrète
      # ax2_2.plot(xi,rho_mat[t_i, ;],'o-',color=colors,label=fr"$\rho(\xi,t={t_data[t_i]*1e3:.3f}\,\mathrm{{ms}})$")

      # Profil de perturbation de densité (delta rho)
      # Les valeurs positives correspondent à une surdensité et les valeurs négatives à une sous-densité par rapport au profil initial.
      ax2_1.plot(xi,delta_rho[t_i, :],'o-',color=colors,label=fr"$\delta\rho(\xi,t={t_data[t_i]*1e3:.3f}\,\mathrm{{ms}})$")

    ax2_1.set_xlabel(r"$\xi$", fontsize= 14)
    ax2_1.set_ylabel(r"$\delta\rho$ en $kg.m^{-3}$", fontsize= 14)
    ax2_1.legend(loc='best', shadow = True)
    ax2_1.grid(True)
    ax2_1.set_title(f"Profils de $\\delta \\rho(\\xi,t)$ \n{titre_etude}",fontsize= 15)

    plt.savefig(f"Profil de delta rho(xi,t).pdf")

     

    #---------
    # v(xi,t) (v)
    #---------

    # Étudier la répartition des mouvements radiaux à l'intérieur de l'étoile.
    # Contrairement à la vitesse de surface, cette représentation renseigne sur l'ensemble du champ de vitesse v(xi,t).

    # Elle permet :
    # - de comparer le mouvement des couches stellaires ;
    # - de localiser les régions où la vitesse s'annule ;
    # - d'étudier les changements de signe et d'amplitude.
    
    # Calcul de la variation de vitesse relativement au profil initial.
    # Cette grandeur mesure la modification du mouvement depuis le début de la simulation.
    delta_v = v_mat - v_mat[0, :]

    # La fréquence utilisée est ici fixée à 4650 Hz. Pour l'étude sous différentes phases nous avons besoin d'une période valable
    t0 = t_data[0]
    T = 1/4650

    # Sélection de plusieurs instants correspondant à différentes phases d'une période.
    temps_profil = [t0,t0 + T/4,t0 + T/2,t0 + 3*T/4,t0 + T]

    # Récupération des indices temporels les plus proches des instants choisis.
    T_ind = [np.argmin(np.abs(t_data - t))for t in temps_profil]

    couleur = plt.cm.viridis(np.linspace(0, 1, len(T_ind))) # pour différencier les pics

    ## Vitesse totale ## 
    # Représente directement le champ de vitesse radial à différents instants.
    
    ## Affichage ##
    fig2_2 = plt.figure(dpi=100, figsize=(11,5))
    ax2_21 = fig2_2.add_subplot()

    for (t_i, colours) in zip(T_ind, couleur):
        ax2_21.plot(xi,v_mat[t_i, :],'o-',color=colours,label=fr"$v(\xi,t={t_data[t_i]*1e3:.3f}\,\mathrm{{ms}})$")

    ax2_21.set_xlabel(r"$\xi$", fontsize= 14)
    ax2_21.set_ylabel(r"$v$ ($\mathrm{m\,s^{-1}}$)", fontsize= 14)
    ax2_21.legend(loc='best', shadow = True)
    ax2_21.grid(True)
    ax2_21.set_title(f"Profils spatiaux de vitesse\n{titre_etude}",fontsize= 15)
    plt.savefig(f"Profil des vitesses totales.pdf")

    ## Variation de vitesse ## (complémentaire)
    # Met en évidence les modifications du champ de vitesse depuis la perturbation initiale. (comparaison à temps t et 0)

    ## Affichage
    fig2_22 = plt.figure(dpi=100, figsize=(11,5))
    ax2_22 = fig2_22.add_subplot()

    # Représentation des variations spatiales de vitesse
    for (t_i, colours) in zip(T_ind, couleur):
        ax2_22.plot(xi,delta_v[t_i, :],'o-',color=colours,label=fr"$\delta v(\xi,t={t_data[t_i]*1e3:.3f}\,\mathrm{{ms}})$")

    ax2_22.set_xlabel(r"$\xi$", fontsize= 14)
    ax2_22.set_ylabel(r"$\delta v$ ($\mathrm{m\,s^{-1}}$)", fontsize= 14)
    ax2_22.legend(loc='best', shadow = True)
    ax2_22.grid(True)
    ax2_22.set_title(f"Perturbations spatiales de vitesse\n{titre_etude}",fontsize= 15)

    plt.savefig(f"Profil des variations de vitesse.pdf")

    plt.tight_layout()
     

    #====================================
    # Carte de chaleur des perturbations (v)
    #====================================

    #-----------------
    # delta rho(xi,t) (v)
    #-----------------

    # Représenter simultanément la dépendance spatiale et temporelle des perturbations de densité.
    
    # Cette représentation permet de visualiser :
    # - la répétition des oscillations ;
    # - les régions où la densité augmente ou diminue ;
    # - les éventuels déphasages spatiaux ;
    # - la persistance ou l'évolution des motifs temporels.
    
    # Une alternance régulière de bandes colorées peut indiquer un comportement oscillatoire périodique.

    delta_rho = rho_mat - rho_eq_phys

    fig3_1= plt.figure(dpi=100, figsize=(11,5))
    ax3_1 = fig3_1.add_subplot()

    # Construction de la carte de chaleur.
    # La transposition .T permet d'adapter la matrice aux axes de pcolormesh.
    # La palette divergente (RdBu_r) distingue les perturbations positives et négatives.
    im_rho = ax3_1.pcolormesh(t_data[::100]*1e3,xi,delta_rho[::100].T,cmap='RdBu_r',shading='auto')

    # Elle indique l'amplitude physique des perturbations de densité en kg.m^-3.
    fig3_1.colorbar(im_rho,ax=ax3_1,label=r'$\delta\rho$ en $kg.m^{-3}$')

    # Légende qualitatif pour décrire le graphe
    legende = [Patch(facecolor='red', label=r'$\delta\rho > 0$ : Surdensité'),Patch(facecolor='blue', label=r'$\delta\rho < 0$ : Sous-densité'),Patch(facecolor='white', edgecolor='black',label=r'$\delta\rho \approx 0$ : Équilibre')]

    ax3_1.legend(handles=legende,loc='upper left',fontsize=10,framealpha=0.9, shadow = True)
    ax3_1.set_xlim(0,1) # Pour une meilleur observation 
    ax3_1.set_xlabel("$t$ en $ms$", fontsize= 14)
    ax3_1.set_ylim(0,1)
    ax3_1.set_ylabel(r"$\xi$", fontsize= 14)
    ax3_1.grid(True)
    ax3_1.set_title(f"Carte de chaleur de $\\delta\\rho(\\xi,t)$ \n{titre_etude}",fontsize= 15)

    plt.savefig(f"Carte de chaleur de delta rho.pdf")
    
    #---------
    # v(xi,t) (v)
    #---------

    # Représenter simultanément les variations spatiales et temporelles du champ de vitesse radial.
    
    # Cette représentation permet :
    # - d'observer l'alternance des mouvements radiaux ;
    # - de comparer le mouvement des différentes couches ;
    # - d'identifier les régions où la vitesse est importante ;
    # - de rechercher des déphasages spatiaux ;
    # - de visualiser la répétition des oscillations.
    
    # Le champ de vitesse étant impair, la partie négative de la grille présente des signes opposés.
    # Pour faciliter l'interprétation physique, seule la partie xi >= 0 est affichée.

    ## Affichage
    fig3_2= plt.figure(dpi=100, figsize=(11,5))
    ax3_2 = fig3_2.add_subplot()

    # Construction de la carte de chaleur.
    im_v = ax3_2.pcolormesh(t_data[::100]*1e3, xi,v_mat[::100].T,cmap='RdBu_r',shading='auto') 
    
    # Barre de couleur
    fig3_2.colorbar(im_v,ax =ax3_2, label='$v$ en $m.s^{-1}$')

    # Légende spécifique
    legende = [Patch(facecolor='blue', label=r'$ v > 0$ : Dilatation'),Patch(facecolor='red', label=r'$v < 0$ : Contraction'),Patch(facecolor='white', edgecolor='black',label=r'$v \approx 0$ : Équilibre')]

    ax3_2.legend(handles=legende,loc='upper left',fontsize=10,framealpha=0.9, shadow = True)
    ax3_2.set_xlim(0, 1) # permet de mieux distinguer les variations
    ax3_2.set_ylim(0, 1) # centre > surface
    ax3_2.set_xlabel("$t$ en $ms$", fontsize= 14)
    ax3_2.set_ylabel(r'$\xi$', fontsize= 14)
    ax3_2.grid(True)
    ax3_2.set_title(f"Carte de chaleur de $v(\\xi,t)$ \n {titre_etude}",fontsize= 15)

    plt.savefig(f"Carte de chaleur de v(xi,t).pdf")

    plt.tight_layout()
     

    #========================================================
    # Perturbation relative de densité centrale (uniquement) (v)
    #========================================================

    # Quantifier les variations de densité centrale indépendamment de l'échelle absolue de densité (via sa normalisation).
    
    # Elle permet de mesurer :
    # - l'amplitude relative des oscillations du coeur ;
    # - leur signe ;
    # - leur périodicité ;
    # - leur évolution au cours du temps.
    
    # Ce graphique contient une information proche de celle de la densité centrale physique, mais sous une forme normalisée.

    # Identification du point central de la grille spatiale.
    i_centre = np.argmin(np.abs(xi))

    # Extraction de la densité centrale à chaque instant.
    rho_c_t = rho_mat[:, i_centre]

    # Calcul de la perturbation relative signée.
    delta_rho_c = (rho_c_t - rho_c_phys) / rho_c_phys

    ## Affichage
    fig4 = plt.figure(dpi=100, figsize=(11,5))
    ax4_1 = fig4.add_subplot()

    ax4_1.plot(t_data*1e3,delta_rho_c,label=r'$\frac{\rho(0,t)-\rho_c}{\rho_c}$')
    ax4_1.axhline(0, color='black', linestyle='--', linewidth=0.8) # ligne d'équilibre
    ax4_1.set_xlabel("Temps $t$ en $ms$", fontsize= 14)
    ax4_1.set_ylabel("Perturbation relative centrale", fontsize= 14)
    ax4_1.legend(loc='best', shadow = True)
    ax4_1.grid(True)
    ax4_1.set_title(f"Évolution relative de la densité centrale\n{titre_etude}",fontsize= 15)

    plt.savefig(f"Evolution de la densité centrale.pdf")
   
    #=========================================================================
    # Amplitude relative maximale des perturbations de rho(xi,t) (uniquement) (v)
    #=========================================================================

    # Quantifier la plus grande perturbation de densité présente dans l'étoile à chaque instant.
    # Contrairement à la perturbation centrale, cette grandeur prend en compte l'ensemble des positions spatiales.
    
    # Elle est définie par : epsilon_rho(t) = max_xi |rho(xi,t)-rho_eq(xi)| / rho_c
    
    # Elle peut : 
    # - mesurer l'intensité maximale des perturbations ;
    # - comparer différentes simulations ;
    # - étudier l'évolution des amplitudes ;
    # - rechercher une croissance ou un amortissement.

    # Calcul de la perturbation de densité par rapport au profil d'équilibre.
    delta_rho = rho_mat - rho_eq_phys

    # Calcul de l'amplitude relative maximale.
    # axis=1 indique que le maximum est recherché sur les positions spatiales pour chaque instant.
    err = np.max(np.abs(delta_rho),axis=1) / rho_c_phys

    ## Affichage
    fig4_2 = plt.figure(dpi=100, figsize=(11,5))
    ax4_2 = fig4_2.add_subplot()

    ax4_2.plot(t_data*1e3,err,label=r'$\frac{\max_{\xi}|\rho-\rho_{\mathrm{eq}}|}{\rho_c}$')
    ax4_2.set_xlabel("Temps $t$ en $ms$", fontsize= 14)
    ax4_2.set_ylabel("Amplitude relative maximale", fontsize= 14)
    ax4_2.legend(loc='best', shadow = True)
    ax4_2.grid(True)
    ax4_2.set_title(f"Amplitude maximale des perturbations de densité\n{titre_etude}",fontsize= 15)

    plt.savefig(f"Amplitude max delta rho.pdf")

    plt.tight_layout()
     

    #====================================
    # Histogrammes statistiques (Annexe) (v)
    #====================================

    #-----------
    # rho(xi,t) (v)
    #-----------

    # Étudier la distribution des valeurs prises par la densité centrale pendant la simulation.

    # Il permet :
    # - d'observer les valeurs les plus fréquentes ;
    # - d'étudier la symétrie de la distribution ;
    # - d'identifier les régions de densité dans lesquelles le système passe le plus de temps.
    
    # Cette représentation est facultative (cf annexe)

    ## Affichage
    fig5 = plt.figure(dpi=100, figsize=(11,5))
    ax5_1 = fig5.add_subplot()

    ax5_1.hist(rho_centre,bins='auto',color='green',edgecolor='black',label=r'Distribution de $\rho_c(t)$')
    ax5_1.set_xlabel(r'$\rho_c$ en $kg\,m^{-3}$', fontsize= 14)
    ax5_1.set_ylabel("Nombre d'échantillons temporels", fontsize= 14)
    ax5_1.set_title(f"Distribution des valeurs de densité centrale\n{titre_etude}",fontsize= 15)
    ax5_1.legend(loc='best', shadow = True)
    ax5_1.grid(False)

    plt.savefig(f"Histogramme de rho_centre.pdf")

    #---------
    # v(xi,t) (v)
    #---------

    # Étudier la distribution des valeurs prises par la vitesse radiale de surface.
    
    # Cette représentation permet :
    # - de comparer la fréquence d'apparition des vitesses positives et négatives ;
    # - d'étudier la symétrie de la distribution ;
    # - d'identifier les plages de vitesses les plus fréquemment échantillonnées ;
    # - de caractériser la répartition des amplitudes.

    ## Affichage
    fig5_2 = plt.figure(dpi=100, figsize=(11,5))
    ax5_2 = fig5_2.add_subplot()

    ax5_2.hist(v_surface,bins = 'auto',color='green',edgecolor = 'black',label ='Distribution de $v$')
    ax5_2.set_xlabel("$v$ en $m.s^{-1}$", fontsize= 14)
    ax5_2.set_ylabel("Nombre d'échantillons temporels", fontsize= 14)
    ax5_2.legend(loc='best', shadow = True)
    ax5_2.grid(False)
    ax5_2.set_title(f"Distribution des vitesses radiales de surface\n{titre_etude}",fontsize= 15)

    plt.savefig(f"Histogramme de v_surf.pdf")

    plt.tight_layout()
     

    #============================================================================
    # Comparaison des perturbations relatives du rayon et de la densité centrale (v)
    #============================================================================

    # Étudier la relation entre les variations globales du rayon et les variations de densité au centre.
    # Lors d'une contraction globale : R diminue et la densité centrale tend à augmenter.
    # Lors d'une expansion globale : R augmente et la densité centrale tend à diminuer.
    
    # Dans le cas d'une oscillation radiale homologue, la conservation de masse conduit approximativement à :
    # delta_rho_c/rho_c ≈ -3*delta_R/R
    
    # Cette relation traduit une opposition de phase entre les variations du rayon et celles de la densité.#
    # L'utilisation des perturbations relatives permet de comparer deux grandeurs physiques différentes sur une même échelle sans dimension.

    ## Perturbation relative du rayon ##
    delta_R = (R_mat - R_mat[0]) / R_mat[0]

    ## Perturbation relative de densité centrale ##
    delta_rho_c = (rho_centre - rho_c_phys) / rho_c_phys

    ## Affichage
    fig6 = plt.figure(dpi=100, figsize=(11,5))
    ax6 = fig6.add_subplot()

    ax6.plot(t_data*1e3,delta_R,color='cyan',label=r'$\Delta R/R_0$')
    ax6.plot(t_data*1e3,delta_rho_c,color='red',label=r'$\delta\rho_c/\rho_{c,0}$')
    ax6.axhline(0, color='black', linestyle='--', linewidth=0.8) # correspond à l'absence de perturbation 
    ax6.set_xlabel("$t$ en $ms$", fontsize= 14)
    ax6.set_ylabel("Perturbations relatives", fontsize= 14)
    ax6.set_title(f"Comparaison des perturbations relatives entre $\\delta \\rho$ et $\\Delta R$ \n {titre_etude}",fontsize= 15)
    ax6.legend(loc='best', shadow = True)
    ax6.grid(True)

    plt.savefig(f"Comparaison des perturbations relatives entre rho et R.pdf")
    
    plt.tight_layout()

    # plt.show()
    
    #============================================================================================
    # Analyse spectrale des différents signaux physiques selon différentes amplitudes initiales
    #============================================================================================

    # Objectif :
    # Représenter quatre figures indépendantes :
    # - Rayon
    # - Vitesse de surface
    # - Densité centrale
    # - Vitesse moyenne du son

    # Chaque figure contient quatre sous-graphes
    # correspondant aux différentes amplitudes A.


    ## Identification des signaux ##

    signal_com = ["R","Rho","V"]

    unites = {"R": "m","V": r"m.s$^{-1}$","Rho": r"kg.m$^{-3}$"}

    titres = {"R": "Rayon","V": "Vitesse de surface","Rho": "Densité centrale"}


    #====================================================
    # Boucle sur les différentes grandeurs physiques
    #====================================================

    for s_com in signal_com:

        #------------------------------------
        # Préparation de la figure spectrale
        #------------------------------------

        figg = plt.figure(dpi=100, figsize=(12,9))

        figg.suptitle(f"Étude spectrale : {titres[s_com]}",fontsize=16,fontweight='bold')

        # Initialisation de la liste des fréquences dominantes
        fpropre = []


        #====================================================
        # Boucle sur les différentes amplitudes
        #====================================================

        A_val = [0.0001]

        for i, a in enumerate(A_val):

            #------------------------------------
            # Construction des signaux temporels
            #------------------------------------

            # Rayon
            signal_R = np.array(R_mat_listA[i],dtype=float,copy=True)
            signal_R -= np.mean(signal_R)

            # Vitesse de surface
            signal_V = np.array(v_surface_listA[i],dtype=float,copy=True)
            signal_V -= np.mean(signal_V)

            # Densité centrale
            signal_Rho = np.array(rho_centre_listA[i],dtype=float,copy=True)
            signal_Rho -= np.mean(signal_Rho)

            #------------------------------------
            # Sélection du signal étudié
            #------------------------------------

            signaux = {"R": signal_R, "Rho" : signal_Rho, "V" : signal_V}

            s = signaux[s_com]

            #------------------------------------
            # Échantillonnage temporel
            #------------------------------------

            t_data = np.array(t_data_listA[i])
            dt = np.diff(t_data)
            dt_son = dt[0]

            Fs = 1/dt_son

            #------------------------------------
            # Vérification du signal
            #------------------------------------

            # Permet d'afficher les graphes, malgré des erreurs numériques
            if not np.all(np.isfinite(s)):
                print(f"A = {a} : signal contenant NaN ou Inf")
                continue

            if np.ptp(s) == 0:
                print(f"A = {a} : signal constant")
                continue

            #------------------------------------
            # Transformée de Fourier
            #------------------------------------

            fft_vals = np.fft.rfft(s)

            freqs = np.fft.rfftfreq(len(s),dt_son)

            # Conservation des fréquences positives
            mask = freqs > 0

            freqs_positivs = freqs[mask]

            magnitude_positivs = (2*np.abs(fft_vals[mask])/len(s))

            #------------------------------------
            # Fréquence dominante
            #------------------------------------

            indice_max = np.argmax(magnitude_positivs)

            frequence_dominante = (freqs_positivs[indice_max])

            fpropre.append((a, frequence_dominante))

            print(f"{s_com}, A = {a:.1e} : "f"f = {frequence_dominante*1e-3:.3f} kHz")


            #------------------------------------
            # Recherche des pics secondaires
            #------------------------------------

            indices_pics, proprietes = find_peaks(magnitude_positivs,prominence=np.max(magnitude_positivs)*0.01)

            # Classement par amplitude décroissante
            indices_pics = indices_pics[np.argsort(magnitude_positivs[indices_pics])[::-1]]

            # Conservation des quatre pics principaux
            indices_pics = indices_pics[:4]

            couleur = ['red','orange','green','blue']

            frequences_pics = (freqs_positivs[indices_pics])
            amplitudes_pics = (magnitude_positivs[indices_pics])


            #====================================
            # Représentation graphique
            #====================================

            ax = figg.add_subplot()

            ax.plot(freqs_positivs*1e-3,magnitude_positivs,color='blue',label=f"A = {a:.1e}")

            # Représentation des pics
            for freq_pic, ampl_pic, couleurs in zip(frequences_pics,amplitudes_pics,couleur):
                ax.plot(freq_pic*1e-3,ampl_pic,'o',color=couleurs,label=f"f = {freq_pic*1e-3:.3f} kHz")

            ax.set_title(f"Amplitude A = {a:.1e}",fontsize= 15)
            ax.set_xlim(0,25)
            ax.set_yscale('log')
            ax.grid(True,which="both",linestyle="-")
            ax.legend(loc='best', shadow = True)

            figg.supxlabel("Fréquence (kHz)")
            figg.supylabel(f"Amplitude ({unites[s_com]})")

        plt.tight_layout(rect=[0,0,1,0.95])

        plt.savefig(f"Spectres_{s_com}_selon_A={a}.pdf")
    
    plt.show()











