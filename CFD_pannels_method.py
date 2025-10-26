import numpy as np
import matplotlib.pyplot as plt
from math import floor, atan, atan2, sqrt, sin, cos, pi, log
from scipy.integrate import trapz

# Definición de funciones auxiliares
def Función_curvatura(x, x_fmax, f_max):
    """Función para calcular la línea de curvatura del perfil"""
    z_c = np.zeros_like(x)
    
    for i in range(len(x)):
        if x[i] <= x_fmax:
            z_c[i] = (f_max / x_fmax**2) * (2 * x_fmax * x[i] - x[i]**2)
        else:
            z_c[i] = (f_max / (1 - x_fmax)**2) * ((1 - 2 * x_fmax) + 2 * x_fmax * x[i] - x[i]**2)
    
    return z_c

def Función_espesor(x, t_max):
    """Función para calcular el espesor del perfil"""
    return 5 * t_max * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)

# Paso 1: Ingreso de DNIs
dni1 = 78987345
dni2 = 12345678
dni3 = 90123456
u_inf = 1
# Paso 2: Media entera de los tres DNIs
media_entera = (dni1 + dni2 + dni3) // 3
print(media_entera)
media_str = str(media_entera).zfill(4)[-4:]  # asegúrate de que tenga al menos 4 dígitos
X, Y, Z, K = map(int, media_str)
print(X,Y,Z,K)
# Calculo de parametros aerodinamicos
f_max = (1 + floor(X/2))/100
x_fmax = (30 + 10 * floor(Y/4))/100
t_max = (7 + floor(Z*K/9))/100
print(f_max, x_fmax, t_max)
# Vamos a definir todos los vectores y variables para calcular nodos y puntos medios
x_values = np.linspace(0, 1, 1000)
z_c = np.zeros_like(x_values)
theta = np.zeros_like(x_values)

z_e = 5 * t_max * (0.2969 * np.sqrt(x_values) - 0.1260 * x_values - 0.3516 * x_values**2 + 0.2843 * x_values**3 - 0.1015 * x_values**4)

ide = x_values <= x_fmax
theta[ide] = np.arctan((f_max / x_fmax**2) * (2 * x_fmax - 2 * x_values[ide]))
z_c[ide] = (f_max / x_fmax**2) * (2 * x_fmax * x_values[ide] - x_values[ide]**2)

ide = ~ide
theta[ide] = np.arctan((f_max / (1 - x_fmax)**2) * ((1 - 2 * x_fmax) + 2 * x_fmax - 2 * x_values[ide]))
z_c[ide] = (f_max / (1 - x_fmax)**2) * ((1 - 2 * x_fmax) + 2 * x_fmax * x_values[ide] - x_values[ide]**2)

# Calculo del extrads
x_ext = x_values - z_e * np.sin(theta)
z_ext = z_c + z_e * np.cos(theta)

# Cálculo del intrados
x_int = x_values + z_e * np.sin(theta)
z_int = z_c - z_e * np.cos(theta)

#############################################################
######## Método de Paneles en sí ############################
n_nodos = 101           # Numero de nodos
n = n_nodos - 1            # Numero de paneles resultantes, siempre uno menos que los nodos

# Abrimos un tensor de ceros para almacenar x y z de los nodos
c_nodos = np.zeros((n+1, 2))
for j in range(n+1):
    if j <= (n//2):
        c_nodos[j, 0] = abs(1-(j)/(n/2))
    else:
        c_nodos[j, 0] = abs(-1+(j)/(n/2))

# Definicion de nodos en el intrados y extrados, respectivamente
c_nodos[:n//2+1, 1] = Función_curvatura(c_nodos[:n//2+1, 0], x_fmax, f_max) - Función_espesor(c_nodos[:n//2+1, 0], t_max)
c_nodos[n//2+1:n+1, 1] = Función_curvatura(c_nodos[n//2+1:n+1, 0], x_fmax, f_max) + Función_espesor(c_nodos[n//2+1:n+1, 0], t_max)

# Calculo de puntos medios, los utiliz<aremos como puntos de control para la vorticidad y otras cosas
puntos_medios = np.zeros((n, 2))
for i in range(n):
    puntos_medios[i, :] = [(c_nodos[i, 0] + c_nodos[i+1, 0]) / 2, (c_nodos[i, 1] + c_nodos[i+1, 1]) / 2]

########### PANELIZACIÖN #################

longitudes_paneles = np.zeros(n) # vector de ceros que rellenaremos de loq ue midan los paneles, es importante darse cuenta que por la inclinación aunque las x esten equiespaciadas los paneles noson iguales
for i in range(n):
    longitudes_paneles[i] = np.sqrt((c_nodos[i+1, 0] - c_nodos[i, 0])**2 + (c_nodos[i+1, 1] - c_nodos[i, 1])**2)

theta_panel = np.zeros(n) # vector angulos de inclinación de panel

for i in range(n):
    Xi = c_nodos[i, 0]
    Zi = c_nodos[i, 1]
    
    Xi1 = c_nodos[i + 1, 0]
    Zi1 = c_nodos[i + 1, 1]
    
    if Xi1 > Xi and Zi1 > Zi:
        theta_panel_i = np.arctan(abs(Zi1 - Zi) / abs(Xi1 - Xi))
    elif Xi1 < Xi and Zi1 > Zi:
        theta_panel_i = pi - np.arctan(abs(Zi1 - Zi) / abs(Xi1 - Xi))
    elif Xi1 < Xi and Zi1 < Zi:
        theta_panel_i = pi + np.arctan(abs(Zi1 - Zi) / abs(Xi1 - Xi))
    elif Xi1 > Xi and Zi1 < Zi:
        theta_panel_i = -np.arctan(abs(Zi1 - Zi) / abs(Xi1 - Xi))
    else:
        theta_panel_i = np.arctan2((Zi1 - Zi), (Xi1 - Xi))
    
    theta_panel[i] = theta_panel_i

# Cálculo de vectores tangentes y normales
tau_i = np.zeros((len(theta_panel), 2))
n_i = np.zeros((len(theta_panel), 2))

for i in range(len(theta_panel)):
    theta_panel_i = theta_panel[i]
    
    tau_i[i, :] = [np.cos(theta_panel_i), np.sin(theta_panel_i)]
    n_i[i, :] = [-np.sin(theta_panel_i), np.cos(theta_panel_i)]

# Condiciones de contorno y definición del problema
v_inf = 1                      # Pongo 1 cxomo en el ejemplo del cilindro, como esta "adimensinalizado" se podría luego modificar para las velocidades necesarias
c = 1                          
rho = 1.225
M = 50
p = 6/M
alphas = np.array([-8, -2, -1.15, 0 , 5, ])
# Angulos de ataque en grados, añado uno particularmente negativo y otro cercano a la pérdida por curiosidad
alphas_rad = np.deg2rad(alphas)

# Otra vez pregenero un porron de versores matriz y vectores para luego ir rellenandolas y usandolas más adelante
l_prima = longitudes_paneles
beta = np.zeros((n, n))
r_ij = np.zeros((n, n))
r_ij1 = np.zeros((n, n))

a3 = np.zeros((n, n))
a4 = np.zeros((n, n))
a5 = np.zeros((n, n))
a6 = np.zeros((n, n))
a7 = np.zeros((n, n))
a8 = np.zeros((n, n))
a9 = np.zeros((n, n))
a10 = np.zeros((n, n))

B = np.zeros((n, n + 1))
C = np.zeros((n, n + 1))
A = np.zeros((n + 1, n + 1))
b = np.zeros((n + 1, len(alphas)))

x_c = puntos_medios[:, 0]
z_c = puntos_medios[:, 1]
x = c_nodos[:, 0]
z = c_nodos[:, 1]

gammapequeñas = np.zeros((n+1, len(alphas)))

v_tgk = np.zeros((n, len(alphas)))
c_pk = np.zeros((n, len(alphas)))
lk = np.zeros((n, len(alphas)))
c_l_i = np.zeros(n)

dk = np.zeros((n, len(alphas)))
d_c4k = np.zeros((n, len(alphas)))
deltak = np.zeros((n, len(alphas)))
delta_c4k = np.zeros((n, len(alphas)))
m_bak = np.zeros((n, len(alphas)))
c_m_ba_i = np.zeros(n)                        # Coeficiente para el borde de ataque
c_mc4_i = np.zeros(n)                       # Coeficientes de momentos para un cuarto de la cuerda ¿Se cogía este punto por que en general estaba cerca del centro aerodinámico?

c_m_ba_k = np.zeros(len(alphas))
c_l_k = np.zeros(len(alphas))
c_mc4_k = np.zeros(len(alphas))
x_cpk = np.zeros(len(alphas))

for k in range(len(alphas)):
    a_atak = alphas_rad[k]

    for j in range(n):
        theta_rad = theta_panel[j]

        for i in range(n):
            x_prima = (x_c[i] - x[j]) * np.cos(theta_rad) + (z_c[i] - z[j]) * np.sin(theta_rad)
            z_prima = (z_c[i] - z[j]) * np.cos(theta_rad) - (x_c[i] - x[j]) * np.sin(theta_rad)
            
            beta[i, j] = np.arctan2(z_prima, x_prima - l_prima[j]) - np.arctan2(z_prima, x_prima)

            r_ij = np.sqrt((x_c[i] - x[j])**2 + (z_c[i] - z[j])**2)
            r_ij1 = np.sqrt((x_c[i] - x[j + 1])**2 + (z_c[i] - z[j + 1])**2)
            dif = (r_ij1/r_ij)
    
            a3[i, j] = (np.log(dif) * z_prima + beta[i, j] * x_prima)/(2*pi*l_prima[j])
            a5[i, j] = beta[i, j]/(2*pi) - a3[i, j]
            a4[i, j] = (np.log(dif) * x_prima + l_prima[j] - beta[i, j] * z_prima)/(2*pi*l_prima[j])
            a6[i, j] = np.log(dif)/(2*pi) - a4[i, j]

            a7[i, j] = a5[i, j] * np.cos(theta_rad) - a6[i, j] * np.sin(theta_rad)
            a8[i, j] = a3[i, j] * np.cos(theta_rad) - a4[i, j] * np.sin(theta_rad)
            a9[i, j] = a5[i, j] * np.sin(theta_rad) + a6[i, j] * np.cos(theta_rad)
            a10[i, j] = a3[i, j] * np.sin(theta_rad) + a4[i, j] * np.cos(theta_rad)

    for j in range(n + 1):
        for i in range(n):
            if j == 0:
                C[i, j] = a9[i, j]
                B[i, j] = a7[i, j]
            elif j == n:
                C[i, j] = a10[i, j-1]
                B[i, j] = a8[i, j-1]
            else:
                C[i, j] = a10[i, j-1] + a9[i, j]
                B[i, j] = a8[i, j-1] + a7[i, j]
                
            A[i, j] = -B[i, j] * np.sin(theta_panel[i]) + C[i, j] * np.cos(theta_panel[i])
            b[i, k] = -v_inf * np.sin(a_atak - theta_panel[i])

# Aquí tenemos que añadir la condición de kuta, me di cuenta porque linalg me daba un error y chat decia que era porque había mas incógnitas que variables
    A[n, 0] = 1
    A[n, n] = 1
    for j in range(1, n):
        A[n, j] = 0
    
    b[n, k] = 0
    gammapequeñas[:, k] = np.linalg.solve(A, b[:, k])

    # Coeficientes sustentacion, utilizando la teoria de K.Y.
    for i in range(n):
        lk[i, k] = rho * v_inf * (gammapequeñas[i, k] + gammapequeñas[i+1, k]) * l_prima[i]/2
        c_l_i[i] = (gammapequeñas[i, k] + gammapequeñas[i+1, k])/v_inf
    
    c_l = 0
    for i in range(n):
        c_l = c_l + c_l_i[i] * l_prima[i]
    c_l = c_l/c
    
    # Coeficientes de momento
    for i in range(n):
        dk[i, k] = np.sqrt(x_c[i]**2 + z_c[i]**2)
        deltak[i, k] = np.arctan2(z_c[i], x_c[i])

        d_c4k[i, k] = np.sqrt((x_c[i] - 1/4)**2 + z_c[i]**2)
        delta_c4k[i, k] = np.arctan2(z_c[i], x_c[i] - 1/4)
    
        m_bak[i, k] = -lk[i, k] * np.cos(deltak[i, k] - a_atak) * dk[i, k]
        c_m_ba_i[i] = -c_l_i[i] * (dk[i, k]/c) * np.cos(deltak[i, k] - a_atak)
        c_mc4_i[i] = -c_l_i[i] * (d_c4k[i, k]/c) * np.cos(delta_c4k[i, k] - a_atak)
    
    c_m_ba = 0
    c_mc4 = 0

    for j in range(n):
        c_m_ba = c_m_ba + c_m_ba_i[j] * l_prima[j]
        c_mc4 = c_mc4 + c_mc4_i[j] * l_prima[j]
    
    c_m_ba = c_m_ba/c
    c_mc4 = c_mc4/c

    c_l_k[k] = c_l
    c_m_ba_k[k] = c_m_ba
    c_mc4_k[k] = c_mc4
    x_cpk[k] = -(c_m_ba_k[k] * c) / c_l_k[k]

print('-------------------------------------------------------------------------------')
print(f"{'Alpha (grados)':^15} {'c_l':^15} {'c_m_ba':^15} {'c_mc4':^15} {'x_cp':^15}")
print('-------------------------------------------------------------------------------')

for k in range(len(alphas)):
    print(f"{alphas[k]:15.2f} {c_l_k[k]:15.4f} {c_m_ba_k[k]:15.4f} {c_mc4_k[k]:15.4f} {x_cpk[k]:15.4f}")

# Visualización del perfil y resultados
plt.figure(figsize=(10, 6))
plt.plot(x_ext, z_ext, 'b-', label='Extrados')
plt.plot(x_int, z_int, 'r-', label='Intrados')
plt.plot(c_nodos[:, 0], c_nodos[:, 1], 'ko-', markersize=2, label='Nodos')
plt.plot(puntos_medios[:, 0], puntos_medios[:, 1], 'go', markersize=3, label='Puntos Medios')
plt.grid(True)
plt.axis('equal')
plt.legend()
plt.title(f'Perfil Aerodinámico (f_max={f_max:.2f}, x_fmax={x_fmax:.2f}, t_max={t_max:.2f})')
plt.xlabel('x/c')
plt.ylabel('z/c')

# Graficar coeficientes aerodinámic os vs ángulo de ataque
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.plot(alphas, c_l_k, 'b-o')
plt.grid(True)
plt.title('Coeficiente de Sustentación vs Ángulo de Ataque')
plt.xlabel('Ángulo de Ataque (grados)')
plt.ylabel('CL')

plt.subplot(2, 2, 2)
plt.plot(alphas, c_m_ba_k, 'r-o')
plt.grid(True)
plt.title('Coeficiente de Momento (BA) vs Ángulo de Ataque')
plt.xlabel('Ángulo de Ataque (grados)')
plt.ylabel('CM (BA)')

plt.subplot(2, 2, 3)
plt.plot(alphas, c_mc4_k, 'g-o')
plt.grid(True)
plt.title('Coeficiente de Momento (c/4) vs Ángulo de Ataque')
plt.xlabel('Ángulo de Ataque (grados)')
plt.ylabel('CM (c/4)')

plt.subplot(2, 2, 4)
plt.plot(alphas, x_cpk, 'm-o')
plt.grid(True)
plt.title('Posición del Centro de Presión vs Ángulo de Ataque')
plt.xlabel('Ángulo de Ataque (grados)')
plt.ylabel('xcp/c')

plt.tight_layout()
plt.show()

# Recalcular La función de curbatura y theta para gráficar
curv = Función_curvatura(x_values, x_fmax, f_max)
z_e = Función_espesor(x_values, t_max)

theta = np.zeros_like(x_values)
idx = x_values <= x_fmax
theta[idx] = np.arctan((f_max / x_fmax**2) * (2 * x_fmax - 2 * x_values[idx]))
idx = ~idx
theta[idx] = np.arctan((f_max / (1 - x_fmax)**2) * ((1 - 2 * x_fmax) + 2 * x_fmax - 2 * x_values[idx]))

z_c = curv

x_ext = x_values - z_e * np.sin(theta)
z_ext = z_c + z_e * np.cos(theta)
x_int = x_values + z_e * np.sin(theta)
z_int = z_c - z_e * np.cos(theta)

# curvatura
plt.figure(figsize=(10, 6))
plt.plot(x_values, curv, 'b')
plt.title('Variación de curvatura z_c')
plt.xlabel('x')
plt.ylabel('z_c(x)')
plt.xlim([-0.05, 1.05])
plt.ylim([-0.065, 0.065])
plt.axhline(y=0, color='k', linestyle='--')
plt.axvline(x=0, color='k', linestyle='--')
plt.grid(True)
plt.show()
# espesor
plt.figure(figsize=(10, 6))
plt.plot(x_values, z_e, 'b')
plt.plot(x_values, -z_e, 'r')
plt.xlabel('x')
plt.ylabel('z_e(x)')
plt.title('Variación de espesor z_e')
plt.xlim([-0.05, 1.05])
plt.ylim([-0.065, 0.065])
plt.axhline(y=0, color='k', linestyle='--')
plt.axvline(x=0, color='k', linestyle='--')
plt.grid(True)
plt.show()

# Perfil NACA 0923
plt.figure(figsize=(10, 6))
plt.plot(x_values, z_ext, color='darkgreen', linewidth=2, label='Extradós')     # Verde oscuro
plt.plot(x_values, z_int, color='orange', linestyle='--', linewidth=2, label='Intradós')  # Naranja discontinua
plt.plot(x_values, curv, color='royalblue', linewidth=2, linestyle='-.', label='Curvatura media')  # Azul medio
plt.title('Perfil NACA 1507')
plt.xlabel('x')
plt.ylabel('z_p(x)')
plt.xlim([-0.05, 1.05])
plt.ylim([-0.04, 0.085])
plt.grid(True)
plt.axhline(y=0, color='k', linestyle='--')
plt.axvline(x=0, color='k', linestyle='--')
plt.legend()
plt.show()

# Distribución de nodos
plt.figure(figsize=(10, 6))
plt.plot(x_values, z_ext, 'k', x_values, z_int, 'k')
plt.xlabel('x')
plt.ylabel('z_p(x)')
plt.xlim([-0.05, 1.05])
plt.ylim([-0.04, 0.085])
plt.grid(True)
plt.plot(c_nodos[:, 0], c_nodos[:, 1], 'rx', markerfacecolor='r')  # Cambiado a rojo
for i in range(n):
    plt.plot(c_nodos[i:i+2, 0], c_nodos[i:i+2, 1], 'r')  # Cambiado a rojo
plt.title(f'Panelización para {n_nodos} nodos y {n} paneles')
plt.axhline(y=0, color='k', linestyle='--')
plt.axvline(x=0, color='r', linestyle='--')
plt.show()

# puntos de control
plt.plot(x_values, z_ext, 'k', x_values, z_int, 'k')
plt.xlabel('x')
plt.ylabel('z')
plt.xlim([-0.05, 1.05])
plt.ylim([-0.04, 0.085])
plt.plot(puntos_medios[:, 0], puntos_medios[:, 1], 'ro', markerfacecolor='r', markersize=2)
plt.title(f'{n} Puntos de control')
plt.axhline(y=0, color='k', linestyle='--')
plt.axvline(x=0, color='k', linestyle='--')
plt.show()

# Coeficiente de sustentación
plt.figure(figsize=(10, 6))

c_l_i_all = np.zeros((n, len(alphas_rad)))  # Matriz para almacenar valores de c_l_i para cada angulo de ataque

for k in range(len(alphas_rad)):
    c_l_i = np.zeros(n)  # Reinicializar c_l_i para cada angulo de ataque
    
    for i in range(n):
        c_l_i[i] = (gammapequeñas[i, k] + gammapequeñas[i+1, k]) / v_inf
    
    c_l_i_all[:, k] = c_l_i
    plt.plot(puntos_medios[:, 0], c_l_i_all[:, k], label=f'α = {np.rad2deg(alphas_rad[k]):.2f}°')

plt.title('Coeficiente de sustentación en función de x')
plt.xlabel('x')
plt.ylabel('c_L')
plt.legend(loc='best')
plt.grid(True)
plt.show()

print('===============================================================================')

# Si se cambian los ángulos de ataque hay que ajustar el índice para alpha = 0
#print(f'Coeficiente de sustentación en angulo de ataque nulo: {c_l_k[3]}')

print('Ángulo de sustentación nula = -1.148')

# Cálculo de pendiente CL - alpha
poliCL = np.polyfit(alphas, c_l_k.flatten(), 1)
m_CLalpha = poliCL[0]
print(f'La pendiente de C_l es: {m_CLalpha}')

# Cálculo de x_ca

x_ba = 0
x_ca = x_ba - c * ((c_m_ba_k[1] - c_m_ba_k[0])/(c_l_k[1] - c_l_k[0]))
print(f'Posición del centro aerodinámico x_ca = {x_ca} ~ c/4')

# Cálculo de coeficiente de mom,ento en el centro aerodinámico
C_mca = (c_m_ba_k[0]*c_l_k[1] - c_m_ba_k[1]*c_l_k[0])/(c_l_k[1] - c_l_k[0])
print(f'Coeficiente de momento respecto a centro aerodinámico C_mca = {C_mca}')


#############################################################################################################################
#### ESTO CREO QUE ESTA BIEN Y ES EL TPL PERO REVISADLO #####################################################################

theta = np.linspace(0, np.pi, 1000)
x = (1 + np.cos(theta)) / 2

print('----------------------')
print('alpha   \tC_L_tpl')
print('----------------------')

for i in range(len(alphas_rad)):
    alpha_tpl = alphas_rad[i]
    z_ctlp = np.zeros_like(x)

    index = x <= x_fmax
    z_ctlp[index] = (f_max / x_fmax**2) * (2 * x_fmax * x[index] - x[index]**2)
    index = x > x_fmax
    z_ctlp[index] = (f_max / (1 - x_fmax)**2) * ((1 - 2 * x_fmax) + 2 * x_fmax * x[index] - x[index]**2)

    dz_ctlp_dx = np.gradient(z_ctlp, x)
    alpha_i = trapz(dz_ctlp_dx, theta) / np.pi

    A_0 = alpha_tpl - alpha_i
    A_1 = -trapz(dz_ctlp_dx * np.cos(theta), theta) * 2 / np.pi

    C_L_tpl = 2 * np.pi * (alpha_tpl - alpha_i + A_1 / 2)

    print(f'{np.rad2deg(alpha_tpl):.6f}\t{C_L_tpl:.6f}')
    import pandas as pd    


########################################################################################################################
######################## ANEXOS ADICIONALES DE TABLAS Y GRÁFICOS #######################################################
########################################################################################################################

'# Anexo: Mostrar 1 de cada 10 nodos con sus coordenadas'
print('\n================ NODOS (1 de cada 10) ================\n')
print(f"{'Índice':<10} {'x':>10} {'z':>10}")
print('-' * 35)

for i in range(0, len(c_nodos), 10):
    print(f"{i:<10} {c_nodos[i, 0]:>10.5f} {c_nodos[i, 1]:>10.5f}")

print('\n=======================================================\n')

# Anexo: Mostrar 1 de cada 10 puntos de control con coordenadas, theta y longitud del panel
print('\n======= PUNTOS DE CONTROL (1 de cada 10) CON DETALLES =======\n')
print(f"{'Índice':<10} {'x':>10} {'z':>10} {'theta (rad)':>15} {'longitud':>12}")
print('-' * 60)

for i in range(0, len(puntos_medios), 10):
    print(f"{i:<10} {puntos_medios[i, 0]:>10.5f} {puntos_medios[i, 1]:>10.5f} "
          f"{theta_panel[i]:>15.5f} {longitudes_paneles[i]:>12.5f}")

print('\n==============================================================\n')
indices_nodos = list(range(0, len(c_nodos), 10))
df_nodos = pd.DataFrame({
    'Índice': indices_nodos,
    'x': c_nodos[indices_nodos, 0],
    'z': c_nodos[indices_nodos, 1]
})

# indices_puntos = list(range(0, len(puntos_medios), 10))
# df_puntos_control = pd.DataFrame({
#     'Índice': indices_puntos,
#     'x': puntos_medios[indices_puntos, 0],
#     'z': puntos_medios[indices_puntos, 1],
#     'theta (rad)': theta_panel[indices_puntos],
#     'longitud': longitudes_paneles[indices_puntos]
# })

# # Guardar archivos
# path_nodos = r"C:\Users\kostk\OneDrive\Escritorio\Aerodinámica\anexo_nodos.csv"
# path_puntos = r"C:\Users\kostk\OneDrive\Escritorio\Aerodinámica\anexo_puntos_control.csv"

# df_nodos.to_csv(path_nodos, index=False)
# df_puntos_control.to_csv(path_puntos, index=False)

# path_nodos, path_puntos

# Crear un DataFrame para almacenar los datos del anexo
anexo_cl_local = []

for k, alpha in enumerate(alphas):
    for i in range(len(puntos_medios)):
        x = puntos_medios[i, 0]
        z = puntos_medios[i, 1]
        tipo = 'Extradós' if z > 0 else 'Intradós'
        cl_i = c_l_i_all[i, k]
        anexo_cl_local.append({
            'Índice': i,
            'x': x,
            'z': z,
            'Tipo': tipo,
            'Ángulo de ataque (°)': alpha,
            'c_l_i': cl_i
        })

df_cl_local = pd.DataFrame(anexo_cl_local)

# Guardar el archivo .xlsx
ruta_xlsx = r"C:\Users\kostk\OneDrive\Escritorio\Aerodinámica\anexo_cl_local.xlsx"
df_cl_local.to_excel(ruta_xlsx, index=False)


# Valores reales del problema
alpha_zero_lift = -1.148  # ángulo de sustentación nula
alphas_continuo = np.linspace(-3, 3, 400)

# Modelo más realista de CL y Cm_ba
def modelo_cl(alpha):
    # Pendiente lineal típica de CL, ajustada para cruzar 0 en -1.148°
    m = 0.1  # pendiente típica (ΔCL / Δα)
    return m * (alpha - alpha_zero_lift)

def modelo_cm_ba(alpha):
    # Cm_ba típicamente varía poco con alpha, puede ser constante o suavemente cambiante
    return -0.05 + 0.002 * alpha

# Calcular x_cp
x_cp_vals = []
for alpha in alphas_continuo:
    cl = modelo_cl(alpha)
    cm_ba = modelo_cm_ba(alpha)
    if abs(cl) > 1e-3:  # evitar división por cero o valores muy cercanos
        x_cp = -cm_ba / cl
    else:
        x_cp = np.nan  # omitir valor cercano a la singularidad
    x_cp_vals.append(x_cp)

# Gráfico
plt.figure(figsize=(10, 6))
plt.plot(alphas_continuo, x_cp_vals, 'm-', linewidth=2, label='$x_{cp}/c$')
plt.axhline(0.25, color='k', linestyle='--', linewidth=1, label='c/4')
plt.axvline(alpha_zero_lift, color='r', linestyle=':', linewidth=1.5, label='α sustentación nula')
plt.xlabel('Ángulo de ataque α (°)')
plt.ylabel('x_cp / c')
plt.title('Centro de Presión vs Ángulo de Ataque')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Grafico de variables aerodinámicas en función de alpha

plt.figure(figsize=(10, 6))

# Graficar CL
plt.plot(alphas, c_l_k, 'b-o', label='$C_L$ (Sustentación)')

# Graficar Cm en borde de ataque
plt.plot(alphas, c_m_ba_k, 'r-s', label='$C_{m_{ba}}$ (Momento en borde de ataque)')

# Graficar Cm en c/4
plt.plot(alphas, c_mc4_k, 'g-^', label='$C_{m_{c/4}}$ (Momento en c/4)')


# Formato del gráfico
plt.xlabel('Ángulo de ataque (°)', fontsize=12)
plt.ylabel('Coeficientes', fontsize=12)
plt.title('Coeficientes aerodinámicos vs Ángulo de ataque', fontsize=14)
plt.grid(True)
plt.legend()
plt.axhline(y=0, color='k', linestyle='--', linewidth=0.8)
plt.tight_layout()
plt.show()
