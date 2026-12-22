# Bibliothèque
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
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

#=========================================
# Mise en place des sphères représentatives
#=========================================

def sphere_numerique(R_fixe):
    """
    Construction des coordonnées cartésiennes d'une sphère de rayon constant. 
    Elle servira de référence pour comparer le rayon d'équilibre à celui de l'étoile oscillante.

    Paramètres
    ----------
    R_fixe : float > Rayon constant de la sphère de référence.

    Retour
    ------
    tuple > Coordonnées cartésiennes

    """
    # Initialisation des variables d'affichages 
    x_tab_fixe = np.zeros(n_fixe)
    y_tab_fixe = np.zeros(n_fixe)
    z_tab_fixe = np.zeros(n_fixe)

    # Obtention des variables d'affichages évolutives
    x_tab_fixe = R_fixe*np.sin(theta)*np.cos(phi)
    y_tab_fixe = R_fixe*np.sin(theta)*np.sin(phi)
    z_tab_fixe = R_fixe*np.cos(theta)

    return (x_tab_fixe, y_tab_fixe, z_tab_fixe)

def sphere_physique_osc(frame): 
    """
    Construction d'une image de l'animation représentant l'oscillation radiale de l'étoile.

    Paramètres
    ----------
    frame : int > Indice temporel correspondant à l'image de l'animation à afficher.

    Retour
    ------
    list > Liste vide utilisée comme valeur de retour de la fonction d'animation.

    """
    # Préparation Affichage
    R_max = max(np.max(np.abs(x_fixe)),np.max(np.abs(y_fixe)),np.max(np.abs(z_fixe)))
    
    # Affichage des sphères fixe et mobile avec 'Réinitialisation' de l'affichage à chaque plot    
    ax1.clear()

    # Valeur occurence
    R = R_mat[frame]
    R_affichage = (R_mat[0]+ 1000*(R-R_mat[0]))*R0_ref # afin d'amplifier l'affichage pour rendre les oscillations visibles

    x_osc = R_affichage*np.sin(theta)*np.cos(phi)
    y_osc = R_affichage*np.sin(theta)*np.sin(phi)
    z_osc = R_affichage*np.cos(theta)

    # sphère fixe
    ax1.plot_wireframe(x_fixe,y_fixe,z_fixe,color='green',alpha=0.1,label='sphère numérique - fixe')

    # sphère oscillante
    ax1.plot_wireframe(x_osc,y_osc,z_osc,color='orange',alpha=0.5,label="sphère physique - oscillante")
    
    # bornes fixes, conservation d'une échelle identique entre chaque image
    ax1.set_xlim(-R_max*1.2, R_max*1.2)
    ax1.set_ylim(-R_max*1.2, R_max*1.2)
    ax1.set_zlim(-R_max*1.2, R_max*1.2)
    
    ax1.set_box_aspect([1,1,1]) # Permet de conserver une taille adéquate de graphe
    ax1.set_title(f"Affichage des sphères numérique et physique de notre étoile à neutron \n {titre_etude}")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.grid(True)
    ax1.legend(loc='best')

    return []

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
    h_values = [0.01, 0.005, 0.002, 0.001,0.0005]

    # Indices correspondant aux différentes grilles xi
    N_values = [10,20,30,33,40]

    # Valeurs des différentes amplitudes
    A_values = [0.0005, 0.0001, 0.001, 0.005,0.01]

    # Pas temporel conservé pour l'étude spatiale
    h_fixe = 0.001

    # Indice de la grille conservée pour l'étude temporelle
    n_fixe = 33

    # Amplitude conservée pour l'étude des grandeurs 
    A_fixe = 0.0001

    #=========================================
    # Convergence temporelle, fixation de N
    #=========================================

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
    ax.set_xlabel("Pas temporel h")
    ax.set_ylabel("Erreur relative maximale sur la masse")
    ax.set_title("Mise en avant de la convergence temporelle")
    ax.legend(loc='best')
    ax.grid(True)

    plt.savefig("Convergence temporelle.pdf")

    #=========================================
    # Convergence spatiale, fixation de h
    #=========================================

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
    fig_= plt.figure(figsize=(9, 5))
    ax_ = fig_.add_subplot()

    # Représentation semi-logarithmique.
    # Si l'erreur suit approximativement : epsilon_M(N) = C*exp(-alpha*N)
    # alors son logarithme varie linéairement avec N.
    # Une décroissance rapide est recherchée,suivie éventuellement d'un plancher numérique.
    ax_.semilogy(N_array,erreur_N,"o-",label="Erreur maximale")
    ax_.set_xlabel("Nombre de points spatiaux N")
    ax_.set_ylabel("Erreur relative maximale sur la masse")
    ax_.set_title("Convergence spatiale")
    ax_.grid(True, which="both")
    ax_.legend()
    plt.savefig("Convergence spatiale")

    plt.show()

    #==============================================
    # Préparation pour la représentation graphique
    #==============================================
    # Mise en place de boucle pour chaque représentation avec la comparaison entre les différentes amplitudes

    # Récupération des valeurs archivées selon les différentes valeurs de A dans un dictionnaire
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
    t_data = resultats_listA[A_values.index(0.0001)]["t"]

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

    #==========================================================
    # Affichage des différentes grandeurs calculées et étudiée
    #==========================================================

    # titre graphique répétitif
    titre_etude_A = f"({perturbation} perturbation, h = {h_fixe}, N = {n_fixe}, A = {A_values})"
    titre_etude = f"({perturbation} perturbation, h = {h_fixe}, N = {n_fixe}, A = {A_fixe})"

    #=========================================
    # Étude de la densité rho
    #=========================================

    # Étudier la réponse de la densité stellaire à une perturbation initiale et caractériser les oscillations radiales.

    # le profil de rho(xi,t) permet d'étudier :
    # - le comportement du cœur ;
    # - la structure spatiale des perturbations ;
    # - leur évolution temporelle ;
    # - leur amplitude relative.

    ## Extraction des grandeurs de rho nécessaires
    
    rho_centre_listA = [resultats_listA[i]["rho"][:,n_fixe//2] for i in range(len(A_values))]                      # Densité centrale 
    rho_centre = resultats_listA[A_values.index(A_fixe)]["rho"][:,n_fixe//2]
                                             
    rho_surface_listA = [resultats_listA[i]["rho"][:,-1] for i in range(len(A_values))]                            # Densité à la surface 
    rho_surface = resultats_listA[A_values.index(A_fixe)]["rho"][:,-1]
    
    rho_moy_listA = [np.mean(resultats_listA[i]["rho"][j]) for i in range(len(A_values)) for j in range(nt)]       # Moyenne des valeurs de densité à chaque instant
    rho_moy = [np.mean(resultats_listA[A_values.index(A_fixe)]["rho"][j]) for j in range(nt)]
    
    rho_mat_listA = [resultats_listA[i]["rho"] for i in range(len(A_values))]                                      # Tableau complet des profils spatio-temporels.
    rho_mat = resultats_listA[A_values.index(A_fixe)]["rho"]

    #------------------------------------------------
    # Evolution temporelle de la densité centrale
    #------------------------------------------------

    # Observer la réponse du coeur de l'étoile au cours des oscillations radiales.
    # Une augmentation de la densité centrale par rapport à sa valeur initiale indique une compression du coeur.
    # Une diminution indique un gonflement du coeur.

    # Ce graphique permet notamment d'étudier :
    # - la périodicité des oscillations ;
    # - leurs amplitudes ;
    # - les phases de compression et de dilatation ;
    # - l'éventuelle croissance ou décroissance des variations.

    ## Affichage
    fig2_1 = plt.figure(dpi=100, figsize=(11,5))  
                                
    for a in A_values : 
        mask = rho_centre_listA[A_values.index(a)][0]

        ax2_1 = fig2_1.add_subplot(len(A_values)//2 + 1,2,A_values.index(a)+1)
        # Évolution temporelle de la densité centrale
        ax2_1.plot(t_data_listA[A_values.index(a)]*1e3,rho_centre_listA[A_values.index(a)],'-',color = 'black',alpha = 0.5,label=fr'$\rho(\xi=0,t), A = {a}$')
        ax2_1.set_xlabel("temps $t$ en $ms$")
        ax2_1.set_ylabel(r"$\rho$ en $kg.m^{-3}$")
        ax2_1.fill_between(t_data_listA[A_values.index(a)]*1e3,rho_centre_listA[A_values.index(a)],mask,where=(rho_centre_listA[A_values.index(a)]>mask),color = 'red', alpha = 0.8, label = 'Contraction', interpolate=True)
        ax2_1.fill_between(t_data_listA[A_values.index(a)]*1e3,rho_centre_listA[A_values.index(a)],mask,where=(rho_centre_listA[A_values.index(a)]<mask), color ='cyan', alpha = 0.8, label = 'Gonflement', interpolate = True)
        ax2_1.grid(True)
        ax2_1.legend(loc='best')
    
    fig2_1.suptitle(f"Evolution de rho au fil du temps selon différentes amplitudes lors de l'oscillation de l'étoile à neutron \n {titre_etude_A}", fontsize = 13)
    
    # plt.savefig(f"evolution de rho(t) [diff Amplitude] ({titre_etude}).pdf")

    plt.tight_layout()
    plt.show()

    #-----------------------------------------------
    # Profils spatiaux des perturbations de densité
    #-----------------------------------------------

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
    fig2_2 = plt.figure(dpi=100, figsize=(11,5))
    ax2_2 = fig2_2.add_subplot()

    # Représentation des profils spatiaux pour les différents instants.
    for (t_i, colors) in zip(T_ind, couleur):

      # Profil de densité totale, conservé comme alternative car précise uniquement la variation proche de l'équilibre donc pas d'observation concrète
      # ax2_2.plot(xi,rho_mat[t_i, ;],'o-',color=colors,label=fr"$\rho(\xi,t={t_data[t_i]*1e3:.3f}\,\mathrm{{ms}})$")

      # Profil de perturbation de densité (delta rho)
      # Les valeurs positives correspondent à une surdensité et les valeurs négatives à une sous-densité par rapport au profil initial.
      ax2_2.plot(xi,delta_rho[t_i, :],'o-',color=colors,label=fr"$\delta\rho(\xi,t={t_data[t_i]*1e3:.3f}\,\mathrm{{ms}})$")

    ax2_2.set_xlabel(r"$\xi$")
    ax2_2.set_ylabel(r"$\delta\rho$ en $kg.m^{-3}$")
    ax2_2.legend(loc='best')
    ax2_2.grid(True)
    ax2_2.set_title(f"Évolution des perturbations spatiales de densité\n{titre_etude}")

    plt.savefig(f"Profil de rho(t) ({titre_etude}).pdf")
    plt.tight_layout()
    plt.show()

    #-----------------------------------------------------------
    # Carte de chaleur des perturbations de densité (delta rho)
    #-----------------------------------------------------------

    # Représenter simultanément la dépendance spatiale et temporelle des perturbations de densité.
    
    # Cette représentation permet de visualiser :
    # - la répétition des oscillations ;
    # - les régions où la densité augmente ou diminue ;
    # - les éventuels déphasages spatiaux ;
    # - la persistance ou l'évolution des motifs temporels.
    
    # Une alternance régulière de bandes colorées peut indiquer un comportement oscillatoire périodique.

    fig2_3 = plt.figure(dpi=100, figsize=(11,5))
    ax2_3 = fig2_3.add_subplot()

    # Construction de la carte de chaleur.
    # La transposition .T permet d'adapter la matrice aux axes de pcolormesh.
    # La palette divergente (RdBu_r) distingue les perturbations positives et négatives.
    im_rho = ax2_3.pcolormesh(t_data[::100]*1e3,xi,delta_rho[::100].T,cmap='RdBu_r',shading='auto')

    # Elle indique l'amplitude physique des perturbations de densité en kg.m^-3.
    fig2_3.colorbar(im_rho,ax=ax2_3,label=r'$\delta\rho$ ($kg.m^{-3}$)')

    # Légende qualitatif pour décrire le graphe
    legende = [Patch(facecolor='red', label=r'$\delta\rho > 0$ : Surdensité'),Patch(facecolor='blue', label=r'$\delta\rho < 0$ : Sous-densité'),Patch(facecolor='white', edgecolor='black',label=r'$\delta\rho \approx 0$ : Équilibre')]

    ax2_3.legend(handles=legende,loc='upper left',fontsize=10,framealpha=0.9)
    ax2_3.set_xlim(0,1) # Pour une meilleur observation 
    ax2_3.set_xlabel("Temps (ms)")
    ax2_3.set_ylim(0,1)
    ax2_3.set_ylabel(r"$\xi$")
    ax2_3.grid(True)
    ax2_3.set_title(f"Évolution spatio-temporelle des perturbations de densité\n{titre_etude}")
    plt.savefig(f"Carte de chaleur de rho ({titre_etude}).pdf")
    plt.tight_layout()
    plt.show()

    #-------------------------------------------
    # Perturbation relative de densité centrale
    #-------------------------------------------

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
    fig2_4 = plt.figure(dpi=100, figsize=(11,5))
    ax2_4 = fig2_4.add_subplot()

    ax2_4.plot(t_data*1e3,delta_rho_c,label=r'$\frac{\rho(0,t)-\rho_c}{\rho_c}$')
    ax2_4.axhline(0, color='black', linestyle='--', linewidth=0.8) # ligne d'équilibre
    ax2_4.set_xlabel("Temps $t$ (ms)")
    ax2_4.set_ylabel("Perturbation relative centrale")
    ax2_4.legend(loc='best')
    ax2_4.grid(True)
    ax2_4.set_title(f"Évolution relative de la densité centrale\n{titre_etude}")
    plt.savefig(f'Perturbation relative de rho_centre ({titre_etude}).pdf')

    #-----------------------------------------------
    # Amplitude relative maximale des perturbations
    #-----------------------------------------------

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
    fig2_5 = plt.figure(dpi=100, figsize=(11,5))
    ax2_5 = fig2_5.add_subplot()

    ax2_5.plot(t_data*1e3,err,label=r'$\frac{\max_\xi|\rho-\rho_{\mathrm{eq}}|}{\rho_c}$')
    ax2_5.set_xlabel("Temps $t$ (ms)")
    ax2_5.set_ylabel("Amplitude relative maximale")
    ax2_5.legend(loc='best')
    ax2_5.grid(True)
    ax2_5.set_title(f"Amplitude maximale des perturbations de densité\n{titre_etude}")

    plt.savefig(f"Amplitude max delta rho ({titre_etude}).pdf")
    plt.tight_layout()
    plt.show()

    #------------------------------------
    # Histogramme de la densité centrale
    #------------------------------------

    # Étudier la distribution des valeurs prises par la densité centrale pendant la simulation.

    # Il permet :
    # - d'observer les valeurs les plus fréquentes ;
    # - d'étudier la symétrie de la distribution ;
    # - d'identifier les régions de densité dans lesquelles le système passe le plus de temps.
    
    # Cette représentation est facultative (cf annexe)

    ## Affichage
    fig2_6 = plt.figure(dpi=100, figsize=(11,5))
    ax2_6 = fig2_6.add_subplot()

    ax2_6.hist(rho_centre,bins='auto',color='green',edgecolor='black',label=r'Distribution de $\rho_c(t)$')
    ax2_6.set_xlabel(r'$\rho_c$ ($kg\,m^{-3}$)')
    ax2_6.set_ylabel("Nombre d'échantillons temporels")
    ax2_6.set_title(f"Distribution des valeurs de densité centrale\n{titre_etude}")
    ax2_6.legend(loc='best')

    plt.savefig(f"Histogramme rho_centre ({titre_etude}).pdf")
    plt.tight_layout()
    plt.show()

    #=========================================
    # Étude de la vitesse radiale v
    #=========================================

    # Étudier les mouvements radiaux de la matière à l'intérieur de l'étoile à neutrons.

    # Le champ de vitesse v(xi,t) permet de caractériser :
    # - le sens du déplacement de la matière ;
    # - l'alternance entre expansion et contraction ;
    # - la répartition spatiale des mouvements ;
    # - les éventuels déphasages entre les couches stellaires ;
    # - l'amplitude des oscillations radiales.

    # Extraction des grandeurs nécessaires
    v_centre_listA = [resultats_listA[i]["v"][:,n_fixe//2] for i in range(len(A_values))]                     # Vitesse au centre de l'étoile.
    v_centre = resultats_listA[A_values.index(A_fixe)]["v"][:,n_fixe//2]
    
    v_surface_listA = [resultats_listA[i]["v"][:,0] for i in range(len(A_values))]                            # Vitesse radiale à la surface physique de l'étoile.
    v_surface = resultats_listA[A_values.index(A_fixe)]["v"][:,0]
    
    v_moy_listA = [np.mean(resultats_listA[i]["v"][j]) for i in range(len(A_values)) for j in range(nt)]       # Moyenne des valeurs  s de vitesse à chaque instant.
    v_moy = [np.mean(resultats_listA[A_values.index(A_fixe)]["v"][j]) for j in range(nt)]
    
    v_mat_listA = [resultats_listA[i]["v"] for i in range(len(A_values))]                                      # Tableau complet des vitesses spatio-temporelles.
    v_mat = resultats_listA[A_values.index(A_fixe)]["v"]

    #-----------------------------------------------
    # Evolution temporelle de la vitesse de surface
    #-----------------------------------------------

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
    fig3_1 = plt.figure(dpi=100, figsize=(11,5))

    for a in A_values :

        ax3_1 = fig3_1.add_subplot(len(A_values)//2+1,2,A_values.index(a)+1)

        ax3_1.plot(t_data_listA[A_values.index(a)]*1e3,v_surface_listA[A_values.index(a)]*1e-3,'-',color='black', alpha=0.5,label=fr'$v(\xi=1,t), A = {a}$')
        ax3_1.fill_between(t_data_listA[A_values.index(a)]*1e3,v_surface_listA[A_values.index(a)]*1e-3,0, where=(v_surface_listA[A_values.index(a)]>0),color='cyan', alpha = 0.8, interpolate = True,label='dilatation')
        ax3_1.fill_between(t_data_listA[A_values.index(a)]*1e3,v_surface_listA[A_values.index(a)]*1e-3,0, where=(v_surface_listA[A_values.index(a)]<0), color = 'red',alpha = 0.8, interpolate = True,label='contraction')
        ax3_1.set_xlabel("temps $t$ en $ms$")
        ax3_1.set_ylabel(r"$v$ en $km.s^{-1}$")
        ax3_1.legend(loc='best')
        ax3_1.grid(True)
    
    fig3_1.suptitle(f"Evolution de v au fil du temps \n lors de l'oscillation de l'étoile à neutron {titre_etude_A}")

    # plt.savefig(f"Evolution de v(t) ({titre_etude}).pdf")
    plt.tight_layout()
    plt.show()

    #---------------------------------------------------
    # Profils spatiaux de vitesse à différents instants
    #---------------------------------------------------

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
    fig3_21 = plt.figure(dpi=100, figsize=(11,5))
    ax3_21 = fig3_21.add_subplot()

    for (t_i, colours) in zip(T_ind, couleur):
        ax3_21.plot(xi,v_mat[t_i, :],'o-',color=colours,label=fr"$v(\xi,t={t_data[t_i]*1e3:.3f}\,\mathrm{{ms}})$")

    ax3_21.set_xlabel(r"$\xi$")
    ax3_21.set_ylabel(r"$v$ ($\mathrm{m\,s^{-1}}$)")
    ax3_21.legend(loc='best')
    ax3_21.grid(True)
    ax3_21.set_title(f"Profils spatiaux de vitesse\n{titre_etude}")
    plt.savefig(f"Profil des vitesses totales ({titre_etude}).pdf")

    ## Variation de vitesse ## (complémentaire)
    # Met en évidence les modifications du champ de vitesse depuis la perturbation initiale. (comparaison à temps t et 0)

    ## Affichage
    fig3_22 = plt.figure(dpi=100, figsize=(11,5))
    ax3_22 = fig3_22.add_subplot()

    # Représentation des variations spatiales de vitesse
    for (t_i, colours) in zip(T_ind, couleur):
        ax3_22.plot(xi,delta_v[t_i, :],'o-',color=colours,label=fr"$\delta v(\xi,t={t_data[t_i]*1e3:.3f}\,\mathrm{{ms}})$")

    ax3_22.set_xlabel(r"$\xi$")
    ax3_22.set_ylabel(r"$\delta v$ ($\mathrm{m\,s^{-1}}$)")
    ax3_22.legend(loc='best')
    ax3_22.grid(True)
    ax3_22.set_title(f"Perturbations spatiales de vitesse\n{titre_etude}")

    plt.savefig(f"Profil des variations de vitesse ({titre_etude}).pdf")
    plt.tight_layout()
    plt.show()

    #---------------------------------------
    # Carte de chaleur du champ de vitesse
    #---------------------------------------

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
    fig3_3 = plt.figure(dpi=100, figsize=(11,5))
    ax3_3 = fig3_3.add_subplot()

    # Construction de la carte de chaleur.
    im_v = ax3_3.pcolormesh(t_data[::100]*1e3, xi,v_mat[::100].T,cmap='RdBu_r',shading='auto') 
    
    # Barre de couleur
    fig3_3.colorbar(im_v,ax =ax3_3, label=r'$ v (m.s^{-1})$')

    # Légende spécifique
    legende = [Patch(facecolor='red', label=r'$ v > 0$ : Dilatation'),Patch(facecolor='blue', label=r'$v < 0$ : Contraction'),Patch(facecolor='white', edgecolor='black',label=r'$v \approx 0$ : Équilibre')]

    ax3_3.legend(handles=legende,loc='upper left',fontsize=10,framealpha=0.9)
    ax3_3.set_xlim(0, 1) # permet de mieux distinguer les variations
    ax3_3.set_ylim(0, 1) # centre > surface
    ax3_3.set_xlabel("temps en $ms$")
    ax3_3.set_ylabel(r'$\xi$')
    ax3_3.grid(True)
    ax3_3.set_title(f"Etude du comportement oscillatoire de l'étoile à neutron via v \n {titre_etude}")

    plt.savefig(f"Carte de chaleur de v ({titre_etude}).pdf")
    plt.tight_layout()
    plt.show()

    #-----------------------------------------------------
    # Histogramme des vitesses de surface (facultatif)
    #-----------------------------------------------------

    # Étudier la distribution des valeurs prises par la vitesse radiale de surface.
    
    # Cette représentation permet :
    # - de comparer la fréquence d'apparition des vitesses positives et négatives ;
    # - d'étudier la symétrie de la distribution ;
    # - d'identifier les plages de vitesses les plus fréquemment échantillonnées ;
    # - de caractériser la répartition des amplitudes.

    ## Affichage
    fig3_4 = plt.figure(dpi=100, figsize=(11,5))
    ax3_4 = fig3_4.add_subplot()

    ax3_4.hist(v_surface,bins = 'auto',color='green',edgecolor = 'black',label ='Distribution de $v$')
    ax3_4.set_xlabel("$v$ en $m.s^{-1}$")
    ax3_4.set_ylabel("Nombre d'échantillons temporels")
    ax3_4.legend(loc='best')
    ax3_4.grid()
    ax3_4.set_title(f"Distribution des vitesses radiales de surface\n{titre_etude}")

    plt.savefig(f"Histogramme des vitesses surfaciques ({titre_etude}).pdf")
    plt.tight_layout()
    plt.show()

    #===============================
    # Etude du rayon stellaire R(t)
    #===============================

    # Etudier l'évolution temporelle du rayon de l'étoile afin de caractériser ses oscillations radiales globales.
    
    # L'étude de R(t) permet :
    # - de visualiser les phases d'expansion et de contraction ;
    # - de mesurer l'amplitude des variations du rayon ;
    # - d'étudier la périodicité des oscillations ;
    # - de rechercher une éventuelle dérive temporelle ;
    # - de comparer les oscillations globales avec les variations de densité centrale.

    ## Extraction des grandeurs nécessaires
    R_mat_listA = [resultats_listA[i]["R"] for i in range(len(A_values))] # Tableau complet des rayons de l'étoile
    R_mat = resultats_listA[A_values.index(A_fixe)]["R"]

    #----------------------------------
    # Evolution temporelle du rayon
    #----------------------------------

    # Représente directement les variations du rayon stellaire au cours de la simulation.
    
    # Le graphique permet de distinguer :
    # - une oscillation autour d'un rayon moyen ;
    # - une éventuelle augmentation ou diminution d'amplitude ;
    # - la présence possible de plusieurs composantes oscillatoires dans le signal.

    # ## Affichage

    fig4_1 = plt.figure(dpi=100, figsize=(11,5))
    
    for a in A_values :

        ax4_1 = fig4_1.add_subplot(len(A_values)//2 + 1,2,A_values.index(a)+1)

        ax4_1.plot(t_data_listA[A_values.index(a)]*1e3, R_mat_listA[A_values.index(a)]*1e-3, '-', color = 'blue', label = f"$R(t), A = {a}$")
        ax4_1.set_xlabel("temps $t$ en $ms$")
        ax4_1.set_ylabel("$R$ en $km$")
        ax4_1.legend(loc='best')
        ax4_1.grid(True)

    # plt.savefig(f"Evolution du rayon de l'étoile ({titre_etude}).pdf")
    fig4_1.suptitle(f"Evolution de R au fil du temps \n lors de l'oscillation de l'étoile à neutron {titre_etude_A}")
    plt.tight_layout()
    plt.show()

    #-----------------------------------------------
    # Simulation de l'étoile oscillante 
    #-----------------------------------------------

    # Représente de manière visuelle l'oscillation de l'étoile via les valeurs de R calculée
    # Les variations ont été amplifiés afin de pouvoir être perceptible 
    # Comparaison avec une sphère fixe pour étudier son comportement 

    # Variable repère sphérique pour construire la sphère
    theta = np.linspace(0,np.pi,n_fixe) # rad
    phi = np.linspace(0,2*np.pi,n_fixe) # rad
    phi, theta = np.meshgrid(phi, theta)
    
    # Récupération des valeurs de la sphère fixes
    valeurs_sph_fixes = sphere_numerique(R_mat[0]*R0_ref) # Coordonnées de la sphère fixe
    x_fixe, y_fixe, z_fixe = valeurs_sph_fixes[0], valeurs_sph_fixes[1], valeurs_sph_fixes[2]
           
    ## Affichage simulation 
    fig1 = plt.figure(dpi=100, figsize=(7,8))
    ax1 = fig1.add_subplot(111, projection='3d')

    ## Simulation animée de l'oscillation de l'étoile
    oscillation = FuncAnimation(fig1,sphere_physique_osc,frames=len(R_mat),interval=30)

    plt.savefig(f"Simulation de l'oscillation de l'étoile à neutron ({titre_etude}).pdf")
    plt.tight_layout()
    plt.show()

    #----------------------------------------------------------------------------
    # Comparaison des perturbations relatives du rayon et de la densité centrale
    #----------------------------------------------------------------------------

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
    fig4_2 = plt.figure(dpi=100, figsize=(11,5))
    ax4_2 = fig4_2.add_subplot()

    ax4_2.plot(t_data*1e3,delta_R,color='cyan',label=r'$\Delta R/R_0$')
    ax4_2.plot(t_data*1e3,delta_rho_c,color='red',label=r'$\delta\rho_c/\rho_c$')
    ax4_2.axhline(0, color='black', linestyle='--', linewidth=0.8) # correspond à l'absence de perturbation 
    ax4_2.set_xlabel("Temps (ms)")
    ax4_2.set_ylabel("Perturbations relatives")
    ax4_2.legend(loc='best')
    ax4_2.grid(True)

    plt.savefig(f"Comparaison des perturbations relatives ({titre_etude}).pdf")
    plt.tight_layout()
    plt.show()
    
    #====================================================
    # Analyse spectrale des différents signaux physiques
    #====================================================

    # Étudier les fréquences présentes dans les oscillations de l'étoile à neutrons à l'aide de la transformée de Fourier discrète (FFT).

    # L'analyse fréquentielle permet notamment :
    # - d'identifier les fréquences dominantes ;
    # - de rechercher des pics secondaires ;
    # - de comparer les fréquences entre plusieurs observables ;
    
    ## Construction des signaux temporels ##
    # Avant la FFT, la valeur moyenne de chaque signal est soustraite.
    # Cette opération permet de supprimer la composante constante du signal, associée à la fréquence f = 0.
    # Nous conservons ainsi principalement les variations temporelles liées aux oscillations.

    # Rayon
    signal_R = np.array(R_mat)
    signal_R -= np.mean(R_mat)

    # Vitesse de surface
    signal_V = np.array(v_surface)
    signal_V -= np.mean(v_surface)

    # Densité centrale
    signal_Rho = np.array(rho_centre)
    signal_Rho -= np.mean(rho_centre)

    # Vitesse du son moyen
    # La vitesse du son est reliée à l'équation d'état polytropique par :
    # c_s² = dp/drho = gamma*K*rho**(gamma-1)
    # Cette grandeur caractérise la propagation des perturbations de pression dans le fluide.
    v_son_moy = np.sqrt(gamma*K_phys*np.array(rho_moy)**(gamma-1)*c**2)

    # Construction du signal temporel
    signal_Vson = np.array(v_son_moy)

    # Suppression de sa valeur moyenne
    signal_Vson -= np.mean(v_son_moy)

    ## Regroupement des signaux ##
    signal = np.array([signal_R, signal_V, signal_Rho, signal_Vson])
    # signal = np.array([signal_R])
    signal_com = ["R","V","Rho","Vson"]
    # signal_com = ["R"]
    unites = {"R": "m","V": r"m.s$^{-1}$","Rho": r"kg.m$^{-3}$","Vson": r"m.s$^{-1}$"}

    ## Echantillonage ##
    # Détermination du pas temporel entre les deux premiers instants archivés.
    dt_son = t_data[1]-t_data[0]

    # Fréquence d'échantillonnage
    Fs = 1/dt_son

    # Initialisation de la liste des fréquences dominantes.
    fpropre = []

    #====================================
    # Préparation de la figure spectrale
    #====================================

    # Représenter les quatre spectres dans une même figure afin de comparer leurs structures fréquentielles.
    # Chaque signal possède son propre sous-graphe, car les amplitudes physiques ont des unités et des ordres de grandeur différents.

    # Mise en place de l'affichage
    figg = plt.figure(dpi = 100, figsize=(10,8))
    figg.suptitle("Etude spectral de différents types de signaux",fontsize=16, fontweight ='bold')
    figg.text(0.50, 0.90,"Analyse spectrale",ha='center',fontsize=13)

    #------------------------------------
    # Analyse spectrale de chaque signal
    #------------------------------------

    # Chaque itération de la boucle correspond à l'analyse d'une grandeur physique.
    # La même méthode FFT est appliquée successivement aux quatre signaux.

    for (s,s_com) in zip(signal,signal_com) :

        # Identification du signal étudié
        print(f"étude du spectre fréquentiel du signal de {s_com}(t)")

        ## Transformée de Fourier discrète (permet de déterminer les fréquences dans le mouvement oscillatoire) ##
        fft_vals = np.fft.fft(s)

        # Construction des fréquences associées aux coefficients de Fourier.
        freqs = np.fft.fftfreq(len(s), dt_son)

        # Conservation des fréquences positives

        # Pour un signal réel, les composantes de fréquences négatives sont redondantes avec celles des fréquences positives.
        # Nous conservons uniquement les fréquences strictement positives pour l'analyse.
        mask = freqs > 0

        freqs_positivs = freqs[mask]

        # Amplitude spectrale
        # Le facteur 2 permet de tenir compte des composantes négatives supprimées.
        # La division par len(s) normalise le spectre par le nombre d'échantillons temporels.
        magnitude_positivs = (2*np.abs(fft_vals[mask])/len(s))

        #-------------------------------------
        # Recherche de la fréquence dominante
        #-------------------------------------

        # Cette fréquence caractérise la composante dominante du signal.
        # Elle constitue un candidat à une fréquence propre, sans nécessairement correspondre au mode fondamental.

        # Recherche de l'indice de l'amplitude maximale
        indice_max = np.argmax(magnitude_positivs)

        # Récupération de la fréquence correspondante
        frequence_dominante = freqs_positivs[indice_max]

        # Archivage de la fréquence dominante pour permettre une comparaison ultérieure entre les différentes grandeurs.
        fpropre.append(frequence_dominante)

        #------------------
        # Pics secondaires
        #------------------

        # Identifier plusieurs composantes fréquentielles significatives dans le spectre.
        
        # La fonction find_peaks() recherche les maxima locaux.
        # Le paramètre prominence permet de sélectionner les pics suffisamment marqués par rapport à leur environnement spectral.
        # Le seuil retenu correspond ici à 1 % de l'amplitude maximale du spectre.

        indices_pics, proprietes = find_peaks(magnitude_positivs,prominence=np.max(magnitude_positivs)*0.01)

        # Classement des pics détectés. (décroissant puis leur ordre d'appartition)
        indices_pics = np.sort(indices_pics[np.argsort(magnitude_positivs[indices_pics])[::-1]])

        # Conserver les quatre plus importants
        indices_pics = indices_pics[:4]
        couleur = ['red', 'orange', 'green', 'blue'] # nécessaire pour le repérage

        # Récupération des fréquences des pics
        frequences_pics = freqs_positivs[indices_pics]

        # Récupération de leurs amplitudes
        amplitudes_pics = magnitude_positivs[indices_pics]

        ## Représentation graphique des spectres
        # Permet de visualiser les amplitudes des différentes composantes fréquentielles du signal.

        ax = figg.add_subplot(len(signal)//2,2,1+(signal_com.index(s_com)))
        ax.plot(freqs_positivs*1e-3, magnitude_positivs, color = 'blue', label = f"signal de {s_com}(t)")
    
        for (freq_pics,ampl_pic,couleurs) in zip(frequences_pics, amplitudes_pics,couleur): # représentation des pics
            ax.plot(freq_pics*1e-3,ampl_pic,'o',color = couleurs, label = f'f = {freq_pics*1e-3:.3} kHz')

        ax.set_xlabel("Fréquence (kHz)")    
        ax.set_xlim(0,25) # limite l'observation de certaines fréquences
        ax.set_ylabel(f"Amplitude ({unites[s_com]})")
        ax.set_yscale('log')
        ax.grid(True,which="both", axis="both", linestyle="-")
        ax.legend(loc='best')

    plt.savefig(f"Représentation spectrales de diff signaux ({titre_etude}).pdf")    
    plt.tight_layout(rect=[0,0,1,0.95]) # position des graphes spécfiques pour les titres

    plt.show()

#===========
# Questions
#===========










