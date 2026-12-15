# Bibliothèque
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import quad

#=========================================
# Mise en place des sphères représentatives
#=========================================

def sphere_numerique(R_fixe):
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

def sphere_physique_osc(frame): # affichage de l'oscillation intégrée 
    """
    Permet de représenter l'évolution de la sphère physique en temps réel avec oscillation

    Args :
        R (list) : Rayon de la sphère au cours de l'évolution. Représentation itérative.
        theta (list) : Paramètre descriptif (et non calculé) pour la création de la sphère [0,pi].
        phi (list) : idem mais [0,2pi].

    Returns :
        plot : retourne directement l'oscillation animée
    """
    # Préparation Affichage
    R_max = max(np.max(np.abs(x_fixe)),np.max(np.abs(y_fixe)),np.max(np.abs(z_fixe)))    
    
    # Affichage des sphères fixe et mobile avec 'Réinitialisation' de l'affichage à chaque plot    
    ax1.clear()

    # Valeur occurence
    R = R_evolution[frame]
    R_affichage = (R_evolution[0]+ 1000*(R-R_evolution[0]))*R0_ref # afin d'amplifier l'affichage

    x_osc = R_affichage*np.sin(theta)*np.cos(phi)
    y_osc = R_affichage*np.sin(theta)*np.sin(phi)
    z_osc = R_affichage*np.cos(theta)

    # sphère fixe
    ax1.plot_wireframe(x_fixe,y_fixe,z_fixe,color='green',alpha=0.1,label='sphère numérique - fixe')

    # sphère oscillante
    ax1.plot_wireframe(x_osc,y_osc,z_osc,color='orange',alpha=0.5,label="sphère physique - oscillante, affichage d'un facteur 1000")
    
    # bornes fixes
    ax1.set_xlim(-R_max*1.2, R_max*1.2)
    ax1.set_ylim(-R_max*1.2, R_max*1.2)
    ax1.set_zlim(-R_max*1.2, R_max*1.2)
    
    # même rapport d'aspect
    ax1.set_box_aspect([1,1,1])
    
    ax1.set_title("Affichage des sphères numérique et physique de notre étoile à neutron")
    
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    
    ax1.grid(True)
    ax1.legend(loc='best')

    return []

def Masse(xi,rho,R):
    return 4*np.pi*rho*R**3*xi**2

#========================================
# Etude graphique des données archivées 
#========================================

if __name__ == "__main__" :

    #========================================
    # Grandeur nécessaires
    #========================================

    c = 3e8                         # m.s-1         - vitesse de la lumière
    gamma = 2                       # 1             - [facteur à définir]

    rho0_ref = 1.66e17      # kg.m^-3 densité du neutron paramètre de référence ? 
    v0_ref = c              # m.s-1, vitesse de la lumière dans le vide 
    R0_ref = 10e3           # m, rayon de l'étoile à neutron
    t0_ref = 33e-6          # R0_ref/v0_ref  

    t_phys_max = 12e-3
    t_num = t_phys_max/t0_ref

    K_phys = 4.25e-3                     # m5.kg^-1.s^-2 - [facteur à défini] # convertir en unité de code
    K_num = K_phys / (v0_ref**2/rho0_ref) # unité de code, variable à utiliser dans les équations

    G_phys = 6.67e-11                    # m3.kg^-1.s^-2 - constante de gravitation # convertir en unité de code
    G_num = G_phys / (1/(rho0_ref*t0_ref**2)) # unité de code, variable à utiliser dans les équation

    rho_c_phys = 1.9891e18  # kg/m-3 - densité de l'étoile à neutron à l'équilibre                     
    rho_c_num = rho_c_phys/rho0_ref

    N = 33 # itération max 

    #========================================
    # Récupération des données 
    #========================================
    perturbation = "sans"
    cheb = "avec"

    it = 0 # à voir avec le programme précédent
    h = 1e-3 # idem 

    fichier = f"Récupération des données d'études {perturbation} perturbation {cheb} cheb s avec h = {h} et xi = xi[{it}].npz"
    data = np.load(fichier)

    rho_evolution = data["rho"]
    v_evolution = data["v"]
    R_evolution = data["R"]
    t_evolution = data["t"]
    # U_evolution = data["U"]
    xi = data["xi"]
    h = data["h"]

    nb_iteration = len(rho_evolution)

    ## Données déterminées via la récupération ##
    r0_num = np.sqrt((np.pi*K_num)/(2*G_num))
    r = xi*r0_num # R0 tester sa signification lors des runs
    rho_eq_num = rho_c_num*np.sinc(r/r0_num)

    #========================================
    # Représentation graphique
    #========================================
    
    # Variable repère sphérique
    theta = np.linspace(0,np.pi,N) # rad
    phi = np.linspace(0,2*np.pi,N) # rad
    phi, theta = np.meshgrid(phi, theta)

    valeurs_sph_fixes = sphere_numerique(R0_ref) # Coordonnées de la sphère fixe
    x_fixe, y_fixe, z_fixe = valeurs_sph_fixes[0], valeurs_sph_fixes[1], valeurs_sph_fixes[2]
        
    # Affichage

    fig1 = plt.figure(dpi=100, figsize=(7,8))
    ax1 = fig1.add_subplot(111, projection='3d')

    oscillation = FuncAnimation(fig1,sphere_physique_osc,frames=len(R_evolution),interval=30)
    
    # ax1.plot_wireframe(x_fixe,y_fixe,z_fixe,color='green',alpha=0.1,label='sphère numérique - fixe')
    # ax1.plot_wireframe(x_osc[-1],y_osc[-1],z_osc[-1],color='orange',alpha=0.5,label='sphère physique - oscillante')

    # plt.show()

    #====================================================================
    # Affichage des différentes grandeurs calculées par rapport au temps
    #====================================================================
    # variables étudiées en unité de code, convertir en valeur réelle dans l'affichage

    t_tab = t_evolution*t0_ref

    #===================
    # Conservation de grandeur
    #===================

    ## Masse ## 
    M,_ = quad(Masse,0,1)

    fig = plt.figure(dpi=100, figsize=(11,5))
    ax = fig.add_subplot()

    ax.plot(t_tab, (M[t_tab]-M[0])/M[0], label = r'$M_{err}$')
    ax.set_xlabel('temps en $s$')
    ax.set_ylabel('Masse erreur')
    ax.legend(loc='best')
    ax.set_title("Mise en évidence de la conservation de la masse")
    ax.grid(True)

    #===================
    # Etude de rho
    #===================

    rho_centre = [rho[N//2]*rho0_ref for rho in rho_evolution]
    rho_surface = [rho[-1]*rho0_ref for rho in rho_evolution]
    rho_moyenne = [np.mean(rho*rho0_ref) for rho in rho_evolution]
    rho_mat = np.array(rho_evolution)*rho0_ref


    fig2 = plt.figure(dpi=100, figsize=(11,5))

    ## Test de variable ##
    # ax2_1.plot(t_tab,rho_surface,'-',color='blue',label=r'$\rho(\xi=1,t)$')
    # ax2_1.plot(t_tab,rho_moyenne,'-',color='cyan',label=r'$\langle\rho\rangle(t)$')

    ### Densité centrale (comment réagi le coeur : contraction rho_c augment, gonfle : diminue) ###
    ax2_1 = fig2.add_subplot()

    ax2_1.plot(t_tab,rho_centre,'-',color='red',label=r'$\rho(\xi=0,t)$')
    ax2_1.set_xlabel("temps $t$ en $ms$")
    ax2_1.set_ylabel(r"$\rho$ en $kg.m^{-3}$")
    ax2_1.legend(loc='best')
    ax2_1.grid(True)
    ax2_1.set_title(f"Evolution de rho au fil du temps \n lors de l'oscillation de l'étoile à neutron ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")

    # plt.savefig(f"[A voir] ({cheb} cheb) pour N = {nb_iteration}.pdf")
    
    ### Etude du profil de rho selon plusieurs temps (Animation ?) ###
    ax2_2 = fig2.add_subplot()

    T = [0, int(t_num)/6, int(t_num)/4, int(t_num)/2, int(t_num)]
    for t in T : 
        ax2_2.plot(t_tab, rho_mat[T,:],'o-',color = plt.cm.viridis(len(T)/T.index(t)),label = f"$\\rho(\\xi,t)$")
    
    ax2_2.set_xlabel("temps $t$ en $ms$")
    ax2_2.set_ylabel(r"$\rho$ en $kg.m^{-3}$")
    ax2_2.legend(loc='best')
    ax2_2.grid(True)
    ax2_2.set_title(f"Etude de différent profil de rho pour comprendre son comportement \n ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")
    
    # plt.savefig(f"[A voir] ({cheb} cheb) pour N = {nb_iteration}.pdf")   

    ### Distribution de la densité dans l'étoile (étude du comportement de l'oscillation : stable / turbulent) avec imshow ### -> revoir l'aspect total
    ax2_3 = fig2.add_subplot()

    x_min, x_max = t_tab[0], t_tab[-1]
    y_min, y_max = xi[0], xi[-1]
    extent = [x_min,x_max,y_min,y_max]

    im_rho = ax2_2.imshow(rho_mat, extent=extent, origine = 'lower', cmap = 'viridis', aspect ='auto')
    ax2_3.colorbar(im_rho)

    ax2_3.legend(loc='best')
    ax2_3.grid(True)
    ax2_3.set_title(f"Etude du comportement oscillatoire de l'étoile à neutron via rho \n ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")

    # plt.savefig(f"[A voir] ({cheb} cheb) pour N = {nb_iteration}.pdf")

    ### Etude de l'erreur de mesure avec rho_eq (évolution des erreurs) ### 
    err = rho_mat - rho_eq_num

    ax2_4 = fig2.add_subplot()

    ax2_4.plot(t_tab,err, label = 'Validation numérique')
    ax2_4.set_xlabel("temps $t$ en $ms$")
    ax2_4.set_ylabel(r"$\rho$ en $kg.m^{-3}$")
    ax2_4.legend(loc='best')
    ax2_4.grid(True)
    ax2_4.set_title(f"Détermination de la validation numérique \n ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")
    
    # plt.savefig(f"[A voir] ({cheb} cheb) pour N = {nb_iteration}.pdf")
    
    #### Diagramme Statistique #### 
    ### Histogramme des densités ###
    ax2_5 = fig2.add_subplot()

    ax2_5.hist(rho_mat ,bins = 'auto',label ='à voir')
    ax2_5.set_xlabel(r"$\rho$ en $kg.m^{-3}$")
    ax2_5.set_ylabel("Pic du variabilité")
    ax2_5.legend(loc='best')
    ax2_5.grid()
    ax2_5.set_title(f"Mise en évidence des pics de variabilités / oscillations via rho \n ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")

    # plt.savefig(f"[A voir] ({cheb} cheb) pour N = {nb_iteration}.pdf")

    ### écart-type spatial avec np.std(rho_mat) (intensité de l'oscillation) ###
    sigma_rho = np.std(rho_mat)

    ax2_6 = fig2.add_subplot()

    ax2_6.plot(t_tab,sigma_rho,'-',color='red',label=r'$\\sigma(\rho_{core})$')
    ax2_6.set_xlabel("temps $t$ en $ms$")
    ax2_6.set_ylabel(r"$\rho$ en $kg.m^{-3}$")
    ax2_6.legend(loc='best')
    ax2_6.grid(True)
    ax2_6.set_title(f"Mise en avant de l'intensité de l'oscillation via rho \n ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")
    
    # plt.savefig(f"[A voir] ({cheb} cheb) pour N = {nb_iteration}.pdf")    

    #===================
    # Etude de v
    #===================

    v_centre = np.array([v[N//2]*c for v in v_evolution])
    v_surface = np.array([v[-1]*c for v in v_evolution])
    v_moyenne = np.array([np.mean(v*c) for v in v_evolution])
    v_mat = np.array(v_evolution)*c

    
    fig3 = plt.figure(dpi=100, figsize=(11,5))

    ## Test de variable ##
    # ax3_1.plot(t_tab,(v_centre)*1e-3,'-',color='red',label=r'$v(\xi=0,t)$')
    # ax3_1.plot(t_tab,v_moyenne*1e-3,'-',color='cyan',label=r'$\langle v\rangle(t)$')

    ### Etude de la vitesse visible par l'observateur : si v>0 alors l'étoile se dilate, si v<0 alors l'étoile se contracte | Afficher des fillbetween (revoir utilisation) ###
    ax3_1 = fig3.add_subplot()

    ax3_1.plot(t_tab,v_surface*1e-3,'-',color='blue',label=r'$v(\xi=1,t)$')
    ax3_1.fill_between(t_tab,v_surface, where=(v_surface>0),color='blue', alpha = 0.8, interpolate = True)
    ax3_1.fill_between(t_tab,v_surface, where=(v_surface<0), color = 'red',alpha = 0.8, interpolate = True)
    ax3_1.set_xlabel("temps $t$ en $ms$")
    ax3_1.set_ylabel("$v$ en $m.ms^{-1}$") # utile de la mettre en m.ms-1 ? 
    ax3_1.legend(loc='best')
    ax3_1.grid(True)
    ax3_1.set_title(f"Evolution de v au fil du temps \n lors de l'oscillation de l'étoile à neutron ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")

    #plt.savefig(f"Etude de v à l'équilibre, {perturbation} perturbation ({cheb} cheb) pour N = {nb_iteration}.pdf")

    ### Etude de la distribution de vitesse pour observer le comportement de l'oscillation ###
    ax3_2 = fig3.add_subplot()

    im_v = ax3_2.imshow(v_mat,extent = extent, origin = 'lower', cmap = 'viridis', aspect = 'auto')
    ax3_2.colorbar(im_v)

    ax3_2.legend(loc='best')
    ax3_2.grid(True)
    ax3_2.set_title(f"Etude du comportement oscillatoire de l'étoile à neutron via v \n ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")

    # plt.savefig(f"[A voir] ({cheb} cheb) pour N = {nb_iteration}.pdf")

    ### Etude du profil de v à différent temps ###
    ax3_3 = fig3.add_subplot()

    for t in T:
        ax3_3.plot(t_tab, rho_mat[T,:],'o-',color = plt.cm.viridis(len(T)/T.index(t)),label = f"$\\rho(\\xi,t)$")
    
    ax3_3.set_xlabel("temps $t$ en $ms$")
    ax3_3.set_ylabel("$v$ en $m.ms^{-1}$")
    ax3_3.legend(loc='best')
    ax3_3.grid(True)
    ax3_3.set_title(f"Etude de différent profil de v pour comprendre son comportement \n ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")

    # plt.savefig(f"[A voir] ({cheb} cheb) pour N = {nb_iteration}.pdf")    

    ### Histogramme des vitesses pour déterminer les pics de variation ###
    ax3_4 = fig3.add_subplot()

    ax3_4.hist(v_mat ,bins = 'auto',label ='à voir')
    ax3_4.set_xlabel("$v$ en $m.ms^{-1}$")
    ax3_4.set_ylabel("Pic du variabilité")
    ax3_4.legend(loc='best')
    ax3_4.grid()
    ax3_4.set_title(f"Mise en évidence des pics de variabilités / oscillations via v \n ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")
    

    ### Ecart type pour observer l'intensité des oscillations ###
    sigma_v = np.std(rho_mat)
    
    ax3_5 = fig3.add_subplot()
    
    ax3_5.plot(t_tab,sigma_v,'-',color='red',label=r'$\\sigma(v_{core})$')
    ax3_5.set_xlabel("temps $t$ en $ms$")
    ax3_5.set_ylabel("$v$ en $m.ms^{-1}$")
    ax3_5.legend(loc='best')
    ax3_5.grid(True)
    ax3_5.set_title(f"Mise en avant de l'intensité de l'oscillation via v \n ({perturbation} perturbation ({cheb} cheb), N = {nb_iteration})")
        
    # plt.savefig(f"[A voir] ({cheb} cheb) pour N = {nb_iteration}.pdf")

    #===================
    # Etude de R
    #===================
    R_moyenne = [np.mean(R*R0_ref) for R in R_evolution]
    # R_mat = np.array(R_evolution) * R0_ref

    
    fig4 = plt.figure(dpi=100, figsize=(11,5))

    ### Variation du rayon durant l'oscillation ###
    ax4_1 = fig4.add_subplot()

    ax4_1.plot(t_tab, R_moyenne, '-', color = 'cyan', label = "$R(t)$")
    ax4_1.set_xlabel("temps $t$ en $ms$")
    ax4_1.set_ylabel("$R$ en $m$")
    ax4_1.legend(loc='best')
    ax4_1.grid(True)
    ax4_1.set_title(f"Evolution de R au fil du temps \n lors de l'oscillation de l'étoile à neutron ({perturbation} perturbation ({cheb} cheb), N={nb_iteration})")
    
    # plt.savefig(f"Etude de R à l'équilibre, {perturbation} perturbation ({cheb} cheb) pour N = {nb_iteration}.pdf")

    ### Superpostion avec l'étude temporelle de rho (R_max = rho_min si tout se passe bien) ###
    fig4_2 = plt.figure(dpi=100, figsize=(11,5))
    ax4_21 = fig4_2.add_subplot()

    ax4_21.plot(t_tab, R_moyenne, '-', color = 'cyan', label = "$R(t)$")
    ax4_21.set_xlabel("temps en $s$")
    ax4_21.set_ylabel("$R$ en $m$")
    ax4_21.tick_params(axis='y')
    
    ax4_22 = ax4_21.twinx()
    
    ax4_22.plot(t_tab,rho_centre,'-',color='red',label=r'$\rho(\xi=0,t)$')
    ax4_22.set_ylabel(r"$\rho$ en $kg.m^{-3}$")
    ax4_22.tick_params(axis='y')

    fig4_2.suptitle(r"Superpostion de l'évolution de $R(t)$ et $\rho(t)$")
    ax4_21.legend(loc='upper left')
    ax4_22.legend(loc='upper right')

    # plt.savefig(f"({perturbation} perturbation ({cheb} cheb) pour N = {nb_iteration}).pdf")

    # plt.show()
    
    #====================================================================
    # Affichage spectral de différents types de signaux
    #====================================================================

    
    #========================================
    # Type de signal étudier
    #========================================
    # Rayon de l'étoile 
    signal_R = np.array(R_evolution*R0_ref)
    signal_R -= np.mean(R_evolution*R0_ref) # pour ne faire apparaître que les oscillations

    # Vitesse en surface de l'étoile
    signal_V = np.array(v_surface)
    signal_V -= np.mean(v_surface)

    # Densité au centre de l'étoile
    signal_Rho = np.array(rho_centre)
    signal_Rho -= np.mean(rho_centre)

    # Vitesse du son interne de l'étoile
    v_son_moy = np.sqrt(gamma*K_num*np.array(rho_moyenne)**(gamma-1)*c**2)
    signal_Vson = np.array(v_son_moy)
    signal_Vson -= np.mean(v_son_moy)

    signal = np.array([signal_R, signal_V, signal_Rho, signal_Vson])
    signal_com = ["R","V","Rho","Vson"]

    #========================================
    # Etude de la fréquence du signal
    #========================================
    t_tab = t_evolution*t0_ref # tableau du temps d'étude
    dt_son = t_tab[1]-t_tab[0]
    Fs = 1/dt_son # fréquence d'échantillonnage donc, via le pas de temps
    fpropre = []

    figg = plt.figure(dpi = 100, figsize=(10,8))
    figg.suptitle("Etude spectral de différents types de signaux",fontsize=16, fontweight ='bold')
    
    figg.text(0.25, 0.90,"Grandeurs physiques",ha='center',fontsize=13)
    figg.text(0.75, 0.90,"Analyse spectrale",ha='center',fontsize=13)

    for (s,s_com) in zip(signal,signal_com) :
        print(f"étude du spectre fréquentiel du signal de {s_com}(t)")

        # Mise en place du FFT
        fft_vals = np.fft.fft(s)
        freqs = np.fft.fftfreq(nb_iteration, dt_son)

        # Conservation des fréquences positives
        mask = freqs > 0 # condition interne sur une liste ultérieure, on garde les fréquences positives puisque le signal est réel (on évite les doublons avec les fréquences négatives)
        freqs_positivs = freqs[mask]

        magnitude_positivs = np.abs(fft_vals[mask]) # Pour déterminer les fréquences présentes / ou les modes oscillants
        phase_positivs = np.angle(fft_vals[mask]) # déterminer l'instant où l'oscillation commence 

        indice_max = np.argmax(magnitude_positivs) # pour les tableaux, obtenir l'indice du max
        frequence_propre = freqs_positivs[indice_max]

        fpropre.append(frequence_propre)

        # Tracés
        ax = figg.add_subplot(4,2,1+(2*signal_com.index(s_com)))
        ax.plot(freqs_positivs, magnitude_positivs, color = 'blue', label = f"signal de {s_com}(t)")
        ax.plot(frequence_propre,magnitude_positivs[indice_max], 'o', color = 'red', label = f'fpropre = {frequence_propre:.3}')
        # ax.set_title(f"Spectre fréquentiel en Amplitude \n de {s_com}(t) ")
        ax.set_xlabel("Fréquence (Hz)")
        ax.set_ylabel("Amplitude")
        ax.legend(loc='best')

        #axx = figg.add_subplot(4,2,2+(2*signal_com.index(s_com)))
        #axx.plot(freqs_positivs, phase_positivs, color = 'green', label = f"signal de {s_com}(t)")
        ##axx.set_title(f"Spectre fréquentiel de Phase \n de {s_com}(t)")
        #axx.set_xlabel("Fréquence (Hz)")
        #axx.set_ylabel("Phase")
        #axx.legend(loc='best')

    

    print(f"la fréquence propre est de {np.mean(fpropre)} Hz")

    plt.savefig("Représentation spectrale du signal de différents signaux")

    plt.tight_layout(rect=[0,0,1,0.95]) # redéfini l'affichage en mode rectanlge [gauche, bas, droite, haut]
    plt.show()  
    

    #====================================================================
    # Affichage possible pour l'étude des grandeurs
    #====================================================================
    # Validation numérique : 
    # évolution des erreurs -> max|rho-rho_eq| par exemple, de même pour les autres
    # La conservation de la masse ie : (M(t)-M(0))/M(0) (niveau de fiabilité du schéma)
    # Conservation de l'énergie (idem, on apprend de plus s'il y a eu rajout ou retrait d'énergie)
    #
    # Analyse physique des oscillations :
    # Rayon (savoir si l'étoile oscille, le comportement de son amplitude, son mouvement) ; Vitesse de surface (équivaut à ce que l'on observe : oscillations; changement de signe (+ expand, - contraction), déphasage) ; Densité centrale (comment réagi le coeur : contraction rho_c augment, gonfle : diminue) ; si rho_c varie mais <rho> non alors masse conservée
    # Superposition du rayon et de la densité centrale (normalement R_max = rho_min)
    # 
    # Analyse spatiale :
    # Carte de chaleur avec plt.imshow(rho_mat) idem pour v (comment les oscillations se propagent)
    # Profil à différent temps -> rho(t=0); rho(t=T/4); ... idem pour v (comment la forme de l'étoile se déforme)
    #
    # Analyse fréquentielle : 
    # déjà fait
    # 
    #
    # Diagrammes statistiques
    # histogramme des densités, vitesses ; écart-type spatial avec np.std(rho_mat) (intensité de l'oscillation)
    # 
    # Animation :
    # De la sphère -> déjà fait
    # Des profils -> rho(xi,t) se déformant dans le temps 
    # 
    # Prof :
    # mesure l'erreur sur la variation de la masse de l'étoile, puis affiche l'erreur en fonction de la valeur de h en log-log; mesure la pente; conclus. (variation du pas)
    # idem mais variation du nombre de grille












