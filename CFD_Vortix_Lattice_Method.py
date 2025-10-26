import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# === Definicin de funciones para el desarrollo posterior ===

def generar_paneles(span, chord_root, slope_ba, slope_025, slope_075, slope_te, twist_tip_deg, n_panels_span, distribution_mode):
    if distribution_mode == 1:
        y_coords = np.linspace(0, span / 2, n_panels_span + 1)
    elif distribution_mode == 2:
        theta = np.linspace(np.pi / 2, 0, n_panels_span + 1)
        y_coords = (span / 2) * np.cos(theta)
        y_coords[0] = 0
    elif distribution_mode == 3:
        theta = np.linspace(np.pi, 0, n_panels_span + 1)
        y_coords = (span / 4) * np.cos(theta) + span / 4
        y_coords[0] = 0
    else:
        print("Distribucin inválida. Se usará malla equiespaciada.")
        y_coords = np.linspace(0, span / 2, n_panels_span + 1)

    x_ba = y_coords * slope_ba
    x_te = y_coords * slope_te + chord_root
    x_025 = y_coords * slope_025 + 0.25 * chord_root
    x_075 = y_coords * slope_075 + 0.75 * chord_root

    x_ctrl = 0.5 * (x_075[1:] + x_075[:-1])
    y_ctrl = 0.5 * (y_coords[1:] + y_coords[:-1])
    c_panel = 0.5 * ((x_te[1:] + x_te[:-1]) - (x_ba[1:] + x_ba[:-1]))
    b_panel = y_coords[1:] - y_coords[:-1]
    S_panel = c_panel * b_panel
    eps_panel = np.deg2rad(twist_tip_deg) * y_ctrl * 2 / span

    X1 = x_025[:-1]
    X2 = x_025[1:]
    Y1 = y_coords[:-1]
    Y2 = y_coords[1:]

    # Reflejar para crear ala completa
    x_ctrl_full = np.concatenate([x_ctrl, x_ctrl[::-1]])
    y_ctrl_full = np.concatenate([y_ctrl, -y_ctrl[::-1]])
    X1_full = np.concatenate([X1, X2[::-1]])
    X2_full = np.concatenate([X2, X1[::-1]])
    Y1_full = np.concatenate([Y1, -Y2[::-1]])
    Y2_full = np.concatenate([Y2, -Y1[::-1]])

    return x_ba, x_te, x_025, x_075, y_coords, x_ctrl_full, y_ctrl_full, c_panel, b_panel, S_panel, eps_panel, X1_full, X2_full, Y1_full, Y2_full


def calcular_coeficientes(angle_attack_deg, n_panels_span, x_ctrl, y_ctrl, x1, x2, y1, y2,
                          chord_panel, area_panel, twist_local, slope_34c, surface_area,
                          x_ac, chord_aero_mean):
    alpha = np.deg2rad(angle_attack_deg)
    influence_matrix = np.zeros((n_panels_span, 2 * n_panels_span))

    for j in range(n_panels_span):
        for i in range(2 * n_panels_span):
            a = x_ctrl[j] - x1[i]
            b = y_ctrl[j] - y1[i]
            c = x_ctrl[j] - x2[i]
            d = y_ctrl[j] - y2[i]
            e = np.sqrt(a**2 + b**2)
            f = np.sqrt(c**2 + d**2)
            g = x2[i] - x1[i]
            h = y2[i] - y1[i]
            k = (g * a + h * b) / e - (g * c + h * d) / f
            l = -(1 + a / e) / b + (1 + c / f) / d
            influence_matrix[j, i] = k / (4 * np.pi * (a * d - c * b)) + l / (4 * np.pi)

    system_matrix = influence_matrix[:, :n_panels_span] + influence_matrix[:, n_panels_span:][:, ::-1]
    rhs = -(alpha + twist_local - slope_34c)
    gamma = np.linalg.solve(system_matrix, rhs)

    cl_local = 2 * gamma / chord_panel
    cl_total = 2 * np.sum(cl_local * area_panel) / surface_area

    x_025_panel = 0.5 * (x1[:n_panels_span] + x2[:n_panels_span])
    cm0_y = -cl_local * x_025_panel / chord_aero_mean
    cm0_total = 2 * np.sum(cm0_y * area_panel) / surface_area
    cm_ac = cm0_total + cl_total * x_ac / chord_aero_mean

    w_induced = np.zeros(n_panels_span)
    for j in range(n_panels_span):
        for i in range(n_panels_span - 1):
            delta_gamma = gamma[i] - gamma[i + 1]
            w_right = 1 / (2 * np.pi * (y_ctrl[j] - y2[i]))
            w_left = -1 / (2 * np.pi * (y_ctrl[j] - y1[2 * n_panels_span - i - 1]))
            w_induced[j] += delta_gamma * (w_right + w_left)
        delta_gamma = gamma[n_panels_span - 1]
        w_right = 1 / (2 * np.pi * (y_ctrl[j] - y2[n_panels_span - 1]))
        w_left = -1 / (2 * np.pi * (y_ctrl[j] - y1[n_panels_span]))
        w_induced[j] += delta_gamma * (w_right + w_left)

    cdi_local = -cl_local * w_induced / 2
    cdi_total = 2 * np.sum(cdi_local * area_panel) / surface_area

    return cl_local, cl_total, cm0_y, cm0_total, cm_ac, cdi_local, cdi_total


def ejecutar_VLM(aspect_ratio, surface_area, taper_ratio, sweep_quarter_deg,
                 twist_tip_deg, slope_34c, n_panels_span, distribution_mode, angle_attack_deg):
    span = np.sqrt(aspect_ratio * surface_area)
    chord_avg = surface_area / span
    chord_root = 2 * chord_avg / (1 + taper_ratio)
    chord_tip = taper_ratio * chord_root
    chord_aero_mean = (2 / 3) * chord_root * (1 + taper_ratio + taper_ratio**2) / (1 + taper_ratio)

    y_ac = (span / 6) * (1 + 2 * taper_ratio) / (1 + taper_ratio)
    x_ac = 0.25 * chord_root + np.tan(np.radians(sweep_quarter_deg)) * y_ac

    # Coordenadas clave
    point_root_ba = np.array([0, 0])
    point_root_075 = np.array([0.75 * chord_root, 0])
    point_root_te = np.array([chord_root, 0])
    point_tip_025 = np.array([0.25 * chord_root + span / 2 * np.tan(np.radians(sweep_quarter_deg)), span / 2])
    point_tip_ba = point_tip_025 - np.array([0.25 * chord_tip, 0])
    point_tip_075 = point_tip_025 + np.array([0.5 * chord_tip, 0])
    point_tip_te = point_tip_025 + np.array([0.75 * chord_tip, 0])

    slope_ba = (point_tip_ba[0] - point_root_ba[0]) / (point_tip_ba[1] - point_root_ba[1])
    slope_025 = np.tan(np.radians(sweep_quarter_deg))
    slope_075 = (point_tip_075[0] - point_root_075[0]) / (point_tip_075[1] - point_root_075[1])
    slope_te = (point_tip_te[0] - point_root_te[0]) / (point_tip_te[1] - point_root_te[1])

    # Generar malla
    _, _, _, _, _, x_ctrl, y_ctrl, chord_panel, _, area_panel, twist_local, x1, x2, y1, y2 = generar_paneles(
        span, chord_root, slope_ba, slope_025, slope_075, slope_te, twist_tip_deg, n_panels_span, distribution_mode)

    # Calcular coeficientes
    _, cl_total, _, _, _, _, cd_total = calcular_coeficientes(
        angle_attack_deg, n_panels_span, x_ctrl, y_ctrl, x1, x2, y1, y2,
        chord_panel, area_panel, twist_local, slope_34c, surface_area, x_ac, chord_aero_mean)

    return cl_total, cd_total


# === Parámetros aerodinámicos del ala ===
A = 10              # Relacin de aspecto (b^2 / S)
S_total = 1.0                # Superficie del ala [m^2]
taper_ratio = 0.6    # Estrechamiento (lambda = c_tip / c_root)
sweep_angle_deg = 18      # Flecha en grados (Lambda, en el cuarto de cuerda)
twist_tip_deg = -4           # Torsin en la punta del ala [Â°]

# === Datos del perfil NACA 1507 ===
curvature_max = 0.01
x_curv_max = 0.5
dz_dx_34c = (2 * curvature_max * (x_curv_max - 0.75)) / (1 - x_curv_max)**2  # Pendiente línea media en 3/4c

# === Cálculos geométricos ===
span = np.sqrt(A * S_total)                 # Envergadura total del ala
chord_avg = S_total / span                  # Cuerda geométrica media
chord_root = 2 * chord_avg / (1 + taper_ratio)  # Cuerda en raíz (y = 0)
chord_tip = taper_ratio * chord_root        # Cuerda en punta (y = b/2)

# Cuerda aerodinámica media (cam)
cam = (2 / 3) * chord_root * (1 + taper_ratio + taper_ratio**2) / (1 + taper_ratio)

# Centro aerodinámico
y_ac = (span / 6) * (1 + 2 * taper_ratio) / (1 + taper_ratio)
x_ac = 0.25 * chord_root + np.tan(np.radians(sweep_angle_deg)) * y_ac

# === Coordenadas de puntos clave del ala ===
# En la raíz
P_BA_root = np.array([0, 0])                         # Borde de ataque
P_025_root = np.array([0.25 * chord_root, 0])        # Línea 1/4 cuerda
P_075_root = np.array([0.75 * chord_root, 0])        # Línea 3/4 cuerda
P_TE_root = np.array([chord_root, 0])                # Borde de salida

# En la punta
x_quarter_tip = 0.25 * chord_root + (span / 2) * np.tan(np.radians(sweep_angle_deg))
P_025_tip = np.array([x_quarter_tip, span / 2])
P_BA_tip = P_025_tip - np.array([0.25 * chord_tip, 0])
P_075_tip = P_025_tip + np.array([0.5 * chord_tip, 0])
P_TE_tip = P_025_tip + np.array([0.75 * chord_tip, 0])

# === Pendientes de las líneas de referencia ===
slope_BA = (P_BA_tip[0] - P_BA_root[0]) / (P_BA_tip[1] - P_BA_root[1])
slope_025 = np.tan(np.radians(sweep_angle_deg))
slope_075 = (P_075_tip[0] - P_075_root[0]) / (P_075_tip[1] - P_075_root[1])
slope_TE = (P_TE_tip[0] - P_TE_root[0]) / (P_TE_tip[1] - P_TE_root[1])

# === Discretización en paneles ===
n_panels_span = 20     # Paneles en la envergadura (semiala)
n_panels_chord = 1     # Paneles en la cuerda (aunque el enunciado usa 1, aquí pueden usarse más)
distribution_mode = 3  # 1 = uniforme, 2 = coseno en punta, 3 = coseno en raíz y punta

# La funcin `generar_paneles` se encargará de devolver la malla VLM
(x_ba, x_te, x_025, x_075, y_coords,
 x_ctrl, y_ctrl, chord_panel, b_panel,
 area_panel, twist_local, X1, X2, Y1, Y2) = generar_paneles(
     span, chord_root, slope_BA, slope_025, slope_075, slope_TE,
     twist_tip_deg, n_panels_span, distribution_mode)

# === Cálculos aerodinámicos ===

# Definir ángulos de ataque
angle_attack_list = np.linspace(-8, 8, 5)
n_cases = len(angle_attack_list)

# Inicialización de arrays de resultados
cl_distribution = np.zeros((n_cases, n_panels_span))
cm0_distribution = np.zeros_like(cl_distribution)
cdi_distribution = np.zeros_like(cl_distribution)

cl_total_array = np.zeros(n_cases)
cm0_total_array = np.zeros(n_cases)
cm_ac_array = np.zeros(n_cases)
cd_total_array = np.zeros(n_cases)

# Evaluacin aerodinámica para cada ángulo de ataque
for i, alpha in enumerate(angle_attack_list):
    (cl_distribution[i], cl_total_array[i],
     cm0_distribution[i], cm0_total_array[i],
     cm_ac_array[i], cdi_distribution[i],
     cd_total_array[i]) = calcular_coeficientes(
        alpha, n_panels_span, x_ctrl, y_ctrl, X1, X2, Y1, Y2,
        chord_panel, area_panel, twist_local, dz_dx_34c,
        S_total, x_ac, cam)

# Ajuste lineal CL vs alpha (en radianes)
coeffs = np.polyfit(np.radians(angle_attack_list), cl_total_array, 1)
dCL_dalpha = coeffs[0]
CL_at_0 = coeffs[1]
alpha_zero_lift = -np.degrees(CL_at_0 / dCL_dalpha)
alpha_for_CL1 = np.degrees((1 - CL_at_0) / dCL_dalpha)

# Distribuciones básica y adicional unitaria
cl_base, *_ = calcular_coeficientes(
    alpha_zero_lift, n_panels_span, x_ctrl, y_ctrl, X1, X2, Y1, Y2,
    chord_panel, area_panel, twist_local, dz_dx_34c, S_total, x_ac, cam)

cl_CL1, *_ = calcular_coeficientes(
    alpha_for_CL1, n_panels_span, x_ctrl, y_ctrl, X1, X2, Y1, Y2,
    chord_panel, area_panel, twist_local, dz_dx_34c, S_total, x_ac, cam)

cl_additional_unit = cl_CL1 - cl_base

# === Influencias del tipo de panelizacin y de la geometría ===

aspect_ratio = A
sweep_quarter_deg = sweep_angle_deg


# Panelización: influencia del nmero de paneles y tipo de distribucin
panel_counts = np.arange(5, 51)  # De 5 a 50 paneles
cl_equi = np.zeros_like(panel_counts, dtype=float)
cl_cos = np.zeros_like(panel_counts, dtype=float)
cl_cos2 = np.zeros_like(panel_counts, dtype=float)

for i, ny in enumerate(panel_counts):
    cl_equi[i], _ = ejecutar_VLM(aspect_ratio, S_total, taper_ratio, sweep_quarter_deg,
                                 twist_tip_deg, dz_dx_34c, ny, 1, 5)
    cl_cos[i], _ = ejecutar_VLM(aspect_ratio, S_total, taper_ratio, sweep_quarter_deg,
                                twist_tip_deg, dz_dx_34c, ny, 2, 5)
    cl_cos2[i], _ = ejecutar_VLM(aspect_ratio, S_total, taper_ratio, sweep_quarter_deg,
                                 twist_tip_deg, dz_dx_34c, ny, 3, 5)

# Geometría: influencia de A, lambda y flecha
n_geom = 50
aspect_ratios = np.linspace(6, 20, n_geom)
taper_ratios = np.linspace(0.2, 0.8, n_geom)
sweep_angles = np.linspace(0, 45, n_geom)

cl_A = np.zeros(n_geom)
cd_A = np.zeros(n_geom)
cl_lambda = np.zeros(n_geom)
cd_lambda = np.zeros(n_geom)
cl_sweep = np.zeros(n_geom)
cd_sweep = np.zeros(n_geom)

for i in range(n_geom):
    cl_A[i], cd_A[i] = ejecutar_VLM(aspect_ratios[i], S_total, taper_ratio, sweep_quarter_deg,
                                    twist_tip_deg, dz_dx_34c, n_panels_span, distribution_mode, 5)
    cl_lambda[i], cd_lambda[i] = ejecutar_VLM(aspect_ratio, S_total, taper_ratios[i], sweep_quarter_deg,
                                              twist_tip_deg, dz_dx_34c, n_panels_span, distribution_mode, 5)
    cl_sweep[i], cd_sweep[i] = ejecutar_VLM(aspect_ratio, S_total, taper_ratio, sweep_angles[i],
                                            twist_tip_deg, dz_dx_34c, n_panels_span, distribution_mode, 5)
  
 ## === === GRAFICAS === ===   
    
# === Dibujar el ala ===
fig, ax = plt.subplots(figsize=(6, 6))

# Borde de ataque y salida
ax.plot(y_coords, x_ba, '-ok', label='Borde de ataque')
ax.plot(y_coords, x_te, '-ok', label='Borde de salida')

# Líneas 1/4 y 3/4 de cuerda
ax.plot(y_coords, x_025, '--ok', label='1/4 cuerda')
ax.plot(y_coords, x_075, '--ok', label='3/4 cuerda')

# Paneles verticales
for j in range(len(y_coords)):
    ax.plot([y_coords[j], y_coords[j]], [x_ba[j], x_te[j]], '-k', linewidth=0.5)

# Centro aerodinámico
ax.plot(y_ac, x_ac, 'or', label='Centro aerodinámico')

# Puntos de control (solo semiala derecha)
ax.plot(y_ctrl[:n_panels_span], x_ctrl[:n_panels_span], '*b', label='Puntos de control')

# Ajustes finales
ax.set_xlabel('$Y$')
ax.set_ylabel('$X$', rotation=0)
ax.set_xlim([0, span / 2])
ax.set_ylim([0, P_TE_tip[0]])  # Asegrate de que P_TE_tip está definido en tu entorno
ax.set_aspect('equal')
ax.invert_yaxis()
ax.legend()
plt.tight_layout()
plt.savefig("malla_paneles_ala.pdf")
plt.show()

# === Dibujar el ala completa (ambas semialas) ===
fig, ax = plt.subplots(figsize=(6, 6))

# Parte derecha (original)
ax.plot(y_coords, x_ba, '-ok')
ax.plot(y_coords, x_te, '-o', label='Borde de salida')
ax.plot(y_coords, x_025, '--ok')
ax.plot(y_coords, x_075, '--ok')
for j in range(len(y_coords)):
    ax.plot([y_coords[j], y_coords[j]], [x_ba[j], x_te[j]], '-k', linewidth=0.5)

# Parte izquierda (simétrica)
ax.plot(-y_coords, x_ba, '-ok',label='Borde de ataque')
ax.plot(-y_coords, x_te, '-o')
ax.plot(-y_coords, x_025, '--ok')
ax.plot(-y_coords, x_075, '--ok')
for j in range(len(y_coords)):
    ax.plot([-y_coords[j], -y_coords[j]], [x_ba[j], x_te[j]], '-k', linewidth=0.5)

# Ajustes finales
ax.set_xlabel('$Y$')
ax.set_ylabel('$X$', rotation=0)
ax.set_xlim([-span / 2, span / 2])
ax.set_ylim([0, P_TE_tip[0]])
ax.set_aspect('equal')
ax.invert_yaxis()
ax.legend()
plt.tight_layout()
plt.savefig("malla_paneles_ala_completa.pdf")
plt.show()

# === C_l vs y para diferentes ángulos de ataque ===

for i, alpha in enumerate(angle_attack_list):
    fig, ax = plt.subplots(figsize=(4, 3))

    ax.plot(y_ctrl[:n_panels_span], cl_distribution[i], '-ok', linewidth=1.5, markersize=2)

    ax.grid(True)
    ax.set_xlabel('$Y$')
    ax.set_ylabel('$C_l$', rotation=0)
    ax.set_xlim([0, span / 2])
    ax.set_title(f'$C_l$ vs $Y$ para $\\alpha$ = {alpha:.0f}$^\\circ$')

    ax.set_aspect('auto')
    ax.tick_params(labelsize=12)
    plt.tight_layout()

    # === Guardar figura con nombre específico ===
    sign = 'p' if alpha > 0 else 'm' if alpha < 0 else '0'
    angle_str = f"{sign}{abs(int(alpha))}" if alpha != 0 else "0"
    filename = f"Cl_{angle_str}.pdf"
    plt.savefig(filename)
    plt.close()
    
# Definir y_ctrl_right para evitar errores
y_ctrl_right = y_ctrl[:n_panels_span]

# === Comparacin de C_l(y) para todos los ángulos de ataque ===
fig, ax = plt.subplots(figsize=(6, 4))

for i, alpha in enumerate(angle_attack_list):
    ax.plot(y_ctrl_right, cl_distribution[i], label=f'$\\alpha = {alpha:.0f}^\\circ$')

ax.grid(True)
ax.set_xlabel('$Y$')
ax.set_ylabel('$C_l$', rotation=0)
ax.set_xlim([0, span / 2])
ax.set_title('Distribucin $C_l(y)$ para distintos ángulos de ataque')
ax.legend()
ax.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig("Cl_vs_y_comparacion_todos_alpha.pdf")
plt.show()

# === Gráfico CL vs alpha con ajuste lineal ===

fig, ax = plt.subplots(figsize=(6, 4))

# Datos: CL obtenido con VLM
ax.plot(angle_attack_list, cl_total_array, 'ok', label='V.L.M.')

# Ajuste lineal: CL = CL_0 + dCL/da * alpha
alpha_radians = np.radians(angle_attack_list)
cl_fit = dCL_dalpha * alpha_radians + CL_at_0
ax.plot(angle_attack_list, cl_fit, '-k', label=r'$C_L = C_{L,0} + \frac{dC_L}{d\alpha}\alpha$')

# Estética del gráfico
ax.set_xlabel(r'$\alpha\ (^\circ)$')
ax.set_ylabel(r'$C_L$', rotation=0)
ax.set_xlim([-10, 10])
ax.grid(True)
ax.legend()
ax.set_title(r'Comparacin $C_L$ vs $\alpha$: VLM vs ajuste lineal')
plt.tight_layout()
plt.savefig("CL_vs_alpha_ajuste_lineal.pdf")
plt.show()

# === Gráfico C_lb y C_la ===
# (c_lb es la distribucin básica de sustentacin y cla la distribucin adicional unitaria  )
fig, ax = plt.subplots(figsize=(6, 4))

# Distribuciones básica y adicional unitaria
ax.plot(y_ctrl_right, cl_base, '-ok', label=r'$C_{lb}$')
ax.plot(y_ctrl_right, cl_additional_unit, '--ok', label=r'$C_{la}$')

# Estética
ax.set_xlim([0, span / 2])
ax.set_ylim([-0.2, 1.2])
ax.set_xlabel('$Y$')
ax.set_ylabel('$C_l$', rotation=0)
ax.grid(True)
ax.legend(loc='best')
ax.set_title(r'Distribuciones $C_{lb}$ y $C_{la}$')
plt.tight_layout()
plt.savefig("Cl_basica_adicional.pdf")
plt.show()

# === Gráficas individuales de C_diT vs Y para cada ángulo de ataque ===

for i, alpha in enumerate(angle_attack_list):
    fig, ax = plt.subplots(figsize=(4, 3))

    ax.plot(y_ctrl_right, cdi_distribution[i], '-ok', linewidth=1.5, markersize=2)

    ax.grid(True)
    ax.set_xlabel('$Y$')
    ax.set_ylabel('$C_{di}$', rotation=0)
    ax.set_xlim([0, span / 2])
    ax.set_title(f'$C_{{di}}$ vs $Y$ para $\\alpha$ = {alpha:.0f}$^\\circ$')

    ax.set_aspect('auto')
    ax.tick_params(labelsize=12)
    plt.tight_layout()

    # === Guardar figura con nombre específico ===
    sign = 'p' if alpha > 0 else 'm' if alpha < 0 else '0'
    angle_str = f"{sign}{abs(int(alpha))}" if alpha != 0 else "0"
    filename = f"Cdi_{angle_str}.pdf"
    plt.savefig(filename)
    plt.close()
#Definir cm0(coeficiente de momento de cabeceo en la raiz) y cma(coeficiente de momento de cabeceo en el centro aerodin)
# === Inicializar arrays para momentos aerodinámicos ===
n_cases = len(angle_attack_list)
cm0y_array = np.zeros(n_cases)
cma_array = np.zeros(n_cases)

# === Calcular C_M0Y y C_MA para cada ángulo de ataque ===
for i, alpha in enumerate(angle_attack_list):
    (_, _, _, cm0y_array[i], cma_array[i], _, _) = calcular_coeficientes( angle_attack_list[i], n_panels_span, x_ctrl, y_ctrl, X1, X2, Y1, Y2, chord_panel, area_panel, twist_local, dz_dx_34c, S_total, x_ac, cam)

# === Gráfico CM0Y vs alpha ===

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(angle_attack_list, cm0y_array, '-.ok')
ax.set_xlabel(r'$\alpha\ (^\circ)$')
ax.set_ylabel(r'$C_{M,0Y}$', rotation=0)
ax.set_xlim([-10, 10])
ax.grid(True)
ax.set_title(r'$C_{M,0Y}$ vs $\alpha$')
plt.tight_layout()
plt.savefig("CM0Y_vs_alpha.pdf")
plt.show()

# === Gráfico CMA vs alpha ===

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(angle_attack_list, cma_array, '-.ok')
ax.set_xlabel(r'$\alpha\ (^\circ)$')
ax.set_ylabel(r'$C_{M,CA}$', rotation=0)
ax.set_xlim([-10, 10])
ax.grid(True)
ax.set_title(r'$C_{M,CA}$ vs $\alpha$')
plt.tight_layout()
plt.savefig("CMA_vs_alpha.pdf")
plt.show()

# === Gráfico CL vs Ny para diferentes modos de distribucin ===

# Cálculos adicionales 
n_panels_list = np.arange(5, 51)  # De 5 a 50 paneles

cl_equi_array = np.zeros_like(n_panels_list, dtype=float)
cl_cos_array = np.zeros_like(n_panels_list, dtype=float)
cl_cos2_array = np.zeros_like(n_panels_list, dtype=float)

for i, Ny in enumerate(n_panels_list):
    cl_equi_array[i], _ = ejecutar_VLM(A, S_total, taper_ratio, sweep_angle_deg, twist_tip_deg, dz_dx_34c, Ny, 1, 5)
    cl_cos_array[i], _ = ejecutar_VLM(A, S_total, taper_ratio, sweep_angle_deg, twist_tip_deg, dz_dx_34c, Ny, 2, 5)
    cl_cos2_array[i], _ = ejecutar_VLM(A, S_total, taper_ratio, sweep_angle_deg, twist_tip_deg, dz_dx_34c, Ny, 3, 5)
aspect_ratio_list = np.linspace(6, 20, 50)

cl_vs_A = np.zeros_like(aspect_ratio_list)
cdi_vs_A = np.zeros_like(aspect_ratio_list)

for i, A_i in enumerate(aspect_ratio_list):
    cl_vs_A[i], cdi_vs_A[i] = ejecutar_VLM(A_i, S_total, taper_ratio, sweep_angle_deg, twist_tip_deg, dz_dx_34c, n_panels_span, distribution_mode, 5)

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(n_panels_list, cl_equi_array, '-ok', label='Equiespaciada')
ax.plot(n_panels_list, cl_cos_array, '-s', color='black', label='Cosenoidal en Tip')
ax.plot(n_panels_list, cl_cos2_array, '-*', color='black', label='Cosenoidal en Tip y Root')

ax.set_xlabel('$N_y$')
ax.set_ylabel('$C_L$', rotation=0)
ax.set_xlim([n_panels_list[0], n_panels_list[-1]])
ax.grid(True)
ax.legend(loc='best', fontsize=10)
ax.set_title(r'Convergencia de $C_L$ con $N_y$ para $\alpha = 5^\circ$')
plt.tight_layout()
plt.savefig("CL_vs_Ny.pdf")
plt.show()


# === Gráfico CL y CDi vs A (Relacin de aspecto) ===

# Cálculos adicionales
taper_ratio_list = np.linspace(0.2, 0.8, 50)
cl_vs_lambda = np.zeros_like(taper_ratio_list)
cdi_vs_lambda = np.zeros_like(taper_ratio_list)

for i, lambda_i in enumerate(taper_ratio_list):
    cl_vs_lambda[i], cdi_vs_lambda[i] = ejecutar_VLM(A, S_total, lambda_i, sweep_angle_deg,
                                            twist_tip_deg, dz_dx_34c, n_panels_span, distribution_mode, 5)

sweep_angle_list = np.linspace(0, 45, 50)
cl_vs_sweep = np.zeros_like(sweep_angle_list)
cdi_vs_sweep = np.zeros_like(sweep_angle_list)

for i, sweep_i in enumerate(sweep_angle_list):
    cl_vs_sweep[i], cdi_vs_sweep[i] = ejecutar_VLM(A, S_total, taper_ratio, sweep_i,
                                          twist_tip_deg, dz_dx_34c, n_panels_span, distribution_mode, 5)


fig, ax1 = plt.subplots(figsize=(6, 4))
color1 = 'black'
color2 = 'gray'

ax1.set_xlabel('$A$')
ax1.set_ylabel('$C_L$', color=color1, rotation=0)
ax1.plot(aspect_ratio_list, cl_vs_A, '-', color=color1, label='$C_L$')
ax1.tick_params(axis='y', labelcolor=color1)

ax2 = ax1.twinx()
ax2.set_ylabel('$C_{Di}$', color=color2, rotation=0)
ax2.plot(aspect_ratio_list, cdi_vs_A, '--', color=color2, label='$C_{Di}$')
ax2.tick_params(axis='y', labelcolor=color2)

fig.legend(loc='upper left', bbox_to_anchor=(0.15, 0.85), fontsize=10)
ax1.set_xlim([aspect_ratio_list[0], aspect_ratio_list[-1]])
ax1.grid(True)
plt.title(r'$C_L$ y $C_{Di}$ vs Relacin de aspecto $A$ para $\alpha = 5^\circ$')
plt.tight_layout()
plt.savefig("CL_CDi_vs_A.pdf")
plt.show()

# === Gráfico CL y CDi vs lambda (estrechamiento) con leyenda corregida ===

fig, ax1 = plt.subplots(figsize=(6, 4))
color1 = 'black'
color2 = 'gray'

ax1.set_xlabel(r'$\lambda$')
ax1.set_ylabel(r'$C_L$', color=color1, rotation=0)
line1, = ax1.plot(taper_ratio_list, cl_vs_lambda, '-', color=color1, label='$C_L$')
ax1.tick_params(axis='y', labelcolor=color1)

ax2 = ax1.twinx()
ax2.set_ylabel(r'$C_{Di}$', color=color2, rotation=0)
line2, = ax2.plot(taper_ratio_list, cdi_vs_lambda, '--', color=color2, label='$C_{Di}$')
ax2.tick_params(axis='y', labelcolor=color2)

# Combinar leyendas de ambos ejes
fig.legend(handles=[line1, line2], labels=['$C_L$', '$C_{Di}$'], loc='upper right', fontsize=10)

ax1.set_xlim([taper_ratio_list[0], taper_ratio_list[-1]])
ax1.grid(True)
plt.title(r'$C_L$ y $C_{Di}$ vs estrechamiento $\lambda$')
plt.tight_layout()
plt.savefig("CL_CDi_vs_lambda.pdf")
plt.show()



# === Gráfico CL y CDi vs Lambda (flecha) ===

fig, ax1 = plt.subplots(figsize=(6, 4))
color1 = 'black'
color2 = 'gray'

ax1.set_xlabel(r'$\Lambda_{1/4}$ ($^\circ$)')
ax1.set_ylabel(r'$C_L$', color=color1, rotation=0)
ax1.plot(sweep_angle_list, cl_vs_sweep, '-', color=color1, label='$C_L$')
ax1.tick_params(axis='y', labelcolor=color1)

ax2 = ax1.twinx()
ax2.set_ylabel(r'$C_{Di}$', color=color2, rotation=0)
ax2.plot(sweep_angle_list, cdi_vs_sweep, '--', color=color2, label='$C_{Di}$')
ax2.tick_params(axis='y', labelcolor=color2)

fig.legend(handles=[line1, line2], labels=['$C_L$', '$C_{Di}$'], loc='upper right', fontsize=10)
ax1.set_xlim([sweep_angle_list[0], sweep_angle_list[-1]])
ax1.grid(True)
plt.title(r'$C_L$ y $C_{Di}$ vs flecha $\Lambda_{1/4}$')
plt.tight_layout()
plt.savefig("CL_CDi_vs_sweep.pdf")
plt.show()

# === Guardar resultados en archivo de texto (Python) ===
# === Calcular arrays de CL y CDi para todos los ángulos de ataque ===

n_alphas = len(angle_attack_list)
cl_total_array = np.zeros(n_alphas)
cdi_total_array = np.zeros(n_alphas)

for i in range(n_alphas):
    (_, cl_total_array[i], _, _, _, _, cdi_total_array[i]) = calcular_coeficientes(
        angle_attack_list[i],
        n_panels_span,
        x_ctrl,
        y_ctrl,
        X1,
        X2,
        Y1,
        Y2,
        chord_panel,
        area_panel,
        twist_local,
        dz_dx_34c,
        S_total,
        x_ac,
        cam
    )

# === Ajuste lineal de CL vs alpha (en radianes) ===
coef_polyfit = np.polyfit(np.radians(angle_attack_list), cl_total_array, 1)
dcl_da = coef_polyfit[0]  # pendiente
cl_0 = coef_polyfit[1]    # CL cuando alpha = 0
alpha_zero_lift = -np.degrees(cl_0 / dcl_da)  # ángulo para CL = 0

with open("resultados_vlm.txt", "w", encoding="utf-8") as results:
    results.write("------------RESULTADOS------------\n\n")

    results.write(f"Estrechamiento = {taper_ratio:.4f}\n")
    results.write(f"Alargamiento = {A:.4f}\n")
    results.write(f"Flecha = {sweep_angle_deg:.4f}º\n")
    results.write(f"Torsin = {twist_tip_deg:.4f}º\n")
    results.write(f"N_y = {n_panels_span}\n")
    results.write("NACA 1507\n\n")

    results.write(f"Pendiente en 3c/4 = {slope_075:.4f}\n")
    results.write(f"Envergadura alar = {span:.4f} m\n")
    results.write(f"Cuerda geom. media = {chord_avg:.4f} m\n")
    results.write(f"Cuerda en y=0 = {chord_root:.4f} m\n")
    results.write(f"Cuerda en y=b = {chord_tip:.4f} m\n")
    results.write(f"Cuerda media aerodinámica = {cam:.4f} m\n")
    results.write(f"X centro aero. = {x_ac:.4f} m\n")
    results.write(f"Y centro aero. = {y_ac:.4f} m\n\n")

    results.write("CL para distintos AoA:\n")
    for alpha, cl_val in zip(angle_attack_list, cl_total_array):
        results.write(f"AoA = {alpha:.0f}º -> CL = {cl_val:.4f}\n")
    results.write("\n")

    results.write(f"dCL/da = {dcl_da:.4f}\n")
    results.write(f"CL(a=0) = {cl_0:.4f}\n")
    results.write(f"a(CL=0) = {alpha_zero_lift:.4f}º\n\n")

    results.write("CDi para distintos AoA:\n")
    for alpha, cdi_val in zip(angle_attack_list, cdi_total_array):
        results.write(f"AoA = {alpha:.0f}º -> CDi = {cdi_val:.4f}\n")
# === EXTRA ===

def generar_perfil_naca_1507(n_puntos=50):
    """
    Genera coordenadas (x, y) del perfil NACA 1507 con distribucin cosenoidal.
    Devuelve arrays X, Y_superior, Y_inferior normalizados (cuerda = 1).
    """
    # Parámetros del perfil
    m = 0.01   # curvatura máxima (1%)
    p = 0.5    # posicin de curvatura máxima (50%)
    t = 0.07   # espesor máximo (7%)

    # Distribucin cosenoidal de puntos en cuerda
    beta = np.linspace(0, np.pi, n_puntos)
    x = 0.5 * (1 - np.cos(beta))  # x va de 0 a 1, más denso en bordes

    # Línea de curvatura media (yc) y su derivada (dyc_dx)
    yc = np.where(
        x < p,
        m / p**2 * (2 * p * x - x**2),
        m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2)
    )
    dyc_dx = np.where(
        x < p,
        2 * m / p**2 * (p - x),
        2 * m / (1 - p)**2 * (p - x)
    )
    theta = np.arctan(dyc_dx)

    # Espesor
    yt = 5 * t * (
        0.2969 * np.sqrt(x) -
        0.1260 * x -
        0.3516 * x**2 +
        0.2843 * x**3 -
        0.1015 * x**4
    )

    # Coordenadas del perfil
    x_superior = x - yt * np.sin(theta)
    y_superior = yc + yt * np.cos(theta)
    x_inferior = x + yt * np.sin(theta)
    y_inferior = yc - yt * np.cos(theta)

    return x, y_superior, y_inferior, x_superior, x_inferior

# Corregir la mitad izquierda para que sea simétrica respecto al eje Y

def generar_costillas_ala_naca_flecha_simetrica(span, chord_root, chord_tip, sweep_angle_deg, twist_tip_deg, n_costillas=21):
    """
    Genera costillas del ala con perfil NACA 1507, aplicando flecha en el borde de ataque.
    La mitad izquierda se genera por simetría respecto a la mitad derecha.
    """
    # Perfil base
    x_ref, y_sup, y_inf, x_sup, x_inf = generar_perfil_naca_1507(n_puntos=100)
    x_profile = np.concatenate([x_inf[::-1], x_sup])
    z_profile = np.concatenate([y_inf[::-1], y_sup])

    # Estaciones de semiala (solo derecha)
    y_half = np.linspace(0, span / 2, n_costillas)

    perfiles_3d = []

    for y in y_half:
        eta = y / (span / 2)
        cuerda_local = chord_root + (chord_tip - chord_root) * eta
        torsion_local = twist_tip_deg * eta

        x_borde_ataque = np.tan(np.radians(sweep_angle_deg)) * y

        # Escalado
        x_scaled = cuerda_local * x_profile
        z_scaled = cuerda_local * z_profile

        # Rotacin
        theta = np.radians(torsion_local)
        x_rot = x_scaled * np.cos(theta) + z_scaled * np.sin(theta)
        z_rot = -x_scaled * np.sin(theta) + z_scaled * np.cos(theta)

        # Desplazamiento: colocar borde de ataque en su posicin
        x_translated = x_rot - np.min(x_scaled) + x_borde_ataque
        y_coords = np.full_like(x_translated, y)

        # Perfil derecho
        perfil_dcha = np.vstack((x_translated, y_coords, z_rot)).T
        perfiles_3d.append(perfil_dcha)

        # Perfil izquierdo (simetría respecto al eje Y)
        perfil_izda = np.vstack((x_translated, -y_coords, z_rot)).T
        perfiles_3d.append(perfil_izda)

    return perfiles_3d
# === Parámetros del ala ===
ny = 20
# === Derivados ===
span = np.sqrt(A * S_total)                     # Envergadura total
chord_avg = S_total / span                      # Cuerda media geométrica
chord_root = 2 * chord_avg / (1 + taper_ratio)       # Cuerda raíz
choord_tip = taper_ratio * chord_root                        # Cuerda punta
Lambda = sweep_angle_deg                     # Renombrar para consistencia
epsilon = twist_tip_deg                      # Renombrar para consistencia
n_costillas = ny + 1
# Generar con simetría
perfiles_3d_sim = generar_costillas_ala_naca_flecha_simetrica(
    span,
    chord_root,
    chord_tip,
    sweep_angle_deg=Lambda,
    twist_tip_deg=epsilon,
    n_costillas=n_costillas
)

# Visualizacin 3D
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')

for perfil in perfiles_3d_sim:
    ax.plot(perfil[:, 0], perfil[:, 1], perfil[:, 2], color='royalblue', linewidth=1.2)

ax.set_xlabel('X (cuerda)')
ax.set_ylabel('Y (envergadura)')
ax.set_zlabel('Z (espesor)')
ax.set_title('Ala 3D NACA 1507 con flecha y simetría completa')
ax.view_init(elev=30, azim=-135)
ax.set_box_aspect([1.5, span, 0.15])
plt.tight_layout()
plt.show()

# === Anexo: tabla de C_l(y) para diferentes ángulos de ataque ===
 
data = {"Y (m)": y_ctrl[:ny]}

for i, alpha in enumerate(angle_attack_list):
    cl_values = cl_distribution[i]  # Usa los valores reales de cl_distribution
    data[f"C_l (α={alpha}°)"] = cl_values

df_cl_y = pd.DataFrame(data)
print(df_cl_y)
df_cl_y.to_excel("Anexo_Cl_y.xlsx", index=False)


# === Anexo: TABLA: Distribución básica y adicional unitaria (C_L = 1) ===

tabla_basica_adicional = pd.DataFrame({
    "Y (m)": y_ctrl_right,
    "C_lb(y)": cl_base,
    "C_la(y)": cl_additional_unit
})
tabla_basica_adicional.to_excel("Anexo_C_lb_C_la.xlsx", index=False)

# === GRÁFICA opcional de comprobación para C_L = 1 ===
# === C_l(y) = C_lb(y) + C_la(y)*C_L   con  C_L = 1 ===

cl_predicho_CL1 = cl_base + cl_additional_unit  # debería coincidir con cl_CL1

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(y_ctrl_right, cl_CL1,          'or',  label=r'$C_l(y)\,(\mathrm{VLM\;CL{=}1})$')
ax.plot(y_ctrl_right, cl_predicho_CL1, '--k', label=r'$C_{lb}+C_{la}\,C_L\;(C_L{=}1)$')

ax.set_xlabel('$Y$')
ax.set_ylabel('$C_l$', rotation=0)
ax.set_xlim([0, span/2])
ax.grid(True)
ax.legend(loc='best')
ax.set_title(r'Verificación $C_l(y)=C_{lb}+C_{la}C_L$ para $C_L=1$')
plt.tight_layout()
plt.savefig("Verificacion_CL1.pdf")
plt.show()

# === Anexo: tabla de C_di(y) para los mismos ángulos de ataque ===

data_cdi = {"Y (m)": y_ctrl_right}
for i, alpha in enumerate(angle_attack_list):
    data_cdi[f"C_di (α={alpha}°)"] = cdi_distribution[i]

df_cdi_y = pd.DataFrame(data_cdi)
df_cdi_y.to_excel("Anexo_C_di_y.xlsx", index=False)

# === Gráfico CDi vs alpha ===
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(angle_attack_list, cdi_total_array, '-.ok')
ax.set_xlabel(r'$\alpha\ (^\circ)$')
ax.set_ylabel(r'$C_{Di}$', rotation=0)
ax.set_xlim([-10, 10])
ax.grid(True)
ax.set_title(r'$C_{Di}$ vs $\alpha$')
plt.tight_layout()
plt.savefig("CDi_vs_alpha.pdf")
plt.show()

# === Tabla: C_Di total en función de alpha ===

df_cdi_alpha = pd.DataFrame({
    "Alpha (deg)": angle_attack_list,
    "C_Di": cdi_total_array
})
print(df_cdi_alpha)
df_cdi_alpha.to_excel("Anexo_CDi_vs_alpha.xlsx", index=False)